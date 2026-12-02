"""CPU contracts for the opt-in SGLD -> C-arm landmark query adapter.

The tests pin the three runtime requirements:

* switch off is a byte-for-byte query pass-through;
* switch on uses confirmed/positive SGLD phrases while keeping the C-arm
  landmark order, roles and phrases;
* every parse/validation/conversion failure returns the original queries.

A manager-level test drives the real query entry and proves the SGLD query is
the one passed to the existing instance grounder, then resets the Episode to
prove no query cache leaks across Episodes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lightnav.instruction import (
    CompiledQueries,
    PerceptionTask,
    decompose_instruction,
)
from lightnav.memory.conceptgraphs_lite import (
    CameraIntrinsics,
    ObjectNode,
    ObservedFromEdge,
    Pose3D,
    RGBDFrame,
    SpatialEvidence,
    ViewpointNode,
)
from lightnav.memory.instruction_landmarks import (
    InstructionLandmark,
    InstructionLandmarks,
    parse_instruction_landmarks,
)
from lightnav.memory.l3_instance_grounder import InstanceGroundingResult
from lightnav.memory.local_graph_config import LocalGraphConfig
from lightnav.memory.manager import MemoryManager
from lightnav.memory.sgld_query_adapter import (
    _mapping_score,
    adapt_landmark_queries,
)
from lightnav.memory.spatial_l3_config import SpatialL3Config
from lightnav.memory.v3_schemas import canonical_evidence_key

SCENE = "scene"
EPISODE = "episode"

INSTRUCTION_1012 = (
    "walk away from sink, turn left, walk towards foot of bed, "
    "exit through doorway on left, turn right and step down "
    "two stairs and stop."
)
INSTRUCTION_1080 = (
    "Go forward toward the windows. Go toward the the far couch, "
    "Stop next to the couch, in front of the windows."
)
INSTRUCTION_168 = (
    "Walk through double doors into the house. "
    "Continue around the dining table and through the entry way "
    "to the next room. Walk up to the couch and armchairs "
    "surrounding a coffee table."
)


def test_disabled_adapter_is_a_pure_passthrough_without_sgld_call() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)
    calls = []

    def _must_not_run(_text: str):
        calls.append(_text)
        raise AssertionError("SGLD must not be called when the switch is off")

    result = adapt_landmark_queries(
        instruction, original, enabled=False, decompose=_must_not_run,
    )

    assert calls == []
    assert result.landmarks is original
    assert result.diagnostic["sgld_enabled"] is False
    assert result.diagnostic["sgld_parse_calls"] == 0
    assert result.diagnostic["original_landmark_queries"] == [
        landmark.grounding_query for landmark in original.landmarks
    ]
    assert result.diagnostic["effective_landmark_queries"] == (
        result.diagnostic["original_landmark_queries"]
    )


def test_real_instruction_uses_sgld_query_and_keeps_order_roles_phrases() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)
    result = adapt_landmark_queries(instruction, original, enabled=True)

    assert result.diagnostic["fallback_reason"] is None
    assert result.diagnostic["sgld_enabled"] is True
    assert result.diagnostic["sgld_parse_calls"] == 1
    assert result.diagnostic["sgld_landmark_queries"] == [
        "sink", "bed", "doorway", "two stairs",
    ]
    # "foot of bed" is anchored by SGLD's bed phrase; "two stairs" keeps its
    # source-grounded attribute instead of being reduced to "stairs".
    assert result.diagnostic["effective_landmark_queries"] == [
        "sink", "bed", "doorway", "two stairs",
    ]
    assert result.diagnostic["original_landmark_queries"] != (
        result.diagnostic["effective_landmark_queries"]
    )
    assert result.diagnostic["sgld_applied_query_count"] == 1

    # The C-arm ordered landmark list is unchanged: same count, same roles,
    # same phrases and same order.  Only the query string changed.
    assert len(result.landmarks.landmarks) == len(original.landmarks)
    assert [
        (item.landmark_order, item.navigation_role, item.target_phrase)
        for item in result.landmarks.landmarks
    ] == [
        (item.landmark_order, item.navigation_role, item.target_phrase)
        for item in original.landmarks
    ]
    assert result.landmarks.landmarks[1].grounding_query == "bed"
    assert result.landmarks.landmarks[1].grounding_query_span == (53, 56)


def test_relation_verb_attribute_is_not_used_as_an_object_query() -> None:
    instruction = "Go to the surrounding chairs."
    original = parse_instruction_landmarks(instruction)
    result = adapt_landmark_queries(instruction, original, enabled=True)

    assert result.diagnostic["sgld_landmark_queries"] == ["chairs"]
    assert result.diagnostic["effective_landmark_queries"] == ["chairs"]
    assert all(
        "surrounding" not in query
        for query in result.diagnostic["effective_landmark_queries"]
    )

    # A genuine colour attribute is still preserved on the phrase.
    instruction = "Go to the brown chair."
    original = parse_instruction_landmarks(instruction)
    result = adapt_landmark_queries(instruction, original, enabled=True)
    assert result.diagnostic["sgld_landmark_queries"] == ["brown chair"]
    assert result.diagnostic["effective_landmark_queries"] == ["brown chair"]
    assert result.diagnostic["fallback_reason"] == "no_query_change"


def test_wide_target_span_cannot_steal_a_reference_query() -> None:
    landmark = InstructionLandmark(
        index=0,
        role="target",
        target_phrase="far couch, Stop next to the couch, in front of the windows",
        target_object="far couch",
        target_span=(49, 107),
        action_phrase=None,
        action_span=None,
        reference_phrase=None,
        reference_objects=(),
        reference_span=None,
        phrase_span=(49, 107),
        grounding_query="far couch, Stop next to the couch, in front of the windows",
    )

    # The reference text lives inside the wide couch span, but a windows
    # phrase must not rewrite the couch landmark.
    assert _mapping_score((100, 107), "windows", landmark) is None
    assert _mapping_score((49, 58), "couch", landmark) is not None


def test_unmatched_sgld_queries_leave_the_original_list_untouched() -> None:
    instruction = INSTRUCTION_1012
    couch = InstructionLandmark(
        index=0,
        role="target",
        target_phrase="couch",
        target_object="couch",
        target_span=(0, 5),
        action_phrase=None,
        action_span=None,
        reference_phrase=None,
        reference_objects=(),
        reference_span=None,
        phrase_span=(0, 5),
        grounding_query="couch",
    )
    original = InstructionLandmarks(
        instruction=instruction, landmarks=(couch,), source="test",
    )

    result = adapt_landmark_queries(instruction, original, enabled=True)

    assert result.diagnostic["fallback_reason"] == "no_safe_query_conversion"
    assert result.landmarks is original
    assert result.diagnostic["sgld_query_count"] == 4
    assert result.diagnostic["sgld_mapped_query_count"] == 0
    assert result.diagnostic["sgld_unmapped_query_count"] == 4


def test_parse_failure_falls_back_to_the_original_c_arm_queries() -> None:
    instruction = INSTRUCTION_168
    original = parse_instruction_landmarks(instruction)
    result = adapt_landmark_queries(instruction, original, enabled=True)

    assert result.diagnostic["fallback_reason"] == "sgld_parse_error"
    assert result.diagnostic["sgld_error"].startswith("SchemaError:")
    assert result.diagnostic["sgld_parse_calls"] == 1
    assert result.landmarks is original
    assert result.diagnostic["effective_landmark_queries"] == [
        landmark.grounding_query for landmark in original.landmarks
    ]


def test_sgld_still_runs_once_when_the_c_arm_parser_finds_no_landmark() -> None:
    instruction = "Walk out of the room."
    original = parse_instruction_landmarks(instruction)
    assert original.landmarks == ()

    result = adapt_landmark_queries(instruction, original, enabled=True)

    assert result.diagnostic["sgld_parse_calls"] == 1
    assert result.diagnostic["sgld_landmark_queries"] == ["room"]
    assert result.diagnostic["sgld_query_count"] == 1
    assert result.diagnostic["sgld_unmapped_query_count"] == 1
    assert result.diagnostic["fallback_reason"] == "no_original_landmarks"
    assert result.landmarks is original


def test_backend_exception_falls_back_without_raising() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)

    def _raising(_text: str):
        raise RuntimeError("backend exploded")

    result = adapt_landmark_queries(
        instruction, original, enabled=True, decompose=_raising,
    )

    assert result.diagnostic["fallback_reason"] == "sgld_parse_error"
    assert result.diagnostic["sgld_error"] == "RuntimeError: backend exploded"
    assert result.landmarks is original


def test_invalid_compiled_query_falls_back_to_the_original_queries() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)
    parse = decompose_instruction(instruction)
    bad = CompiledQueries(
        raw_instruction=instruction,
        tasks=(PerceptionTask(
            task_id="task_1",
            task_type="object_query",
            query_text="",
            source_span=(0, 5),
            query_span=(0, 5),
            landmark_ids=("lm_1",),
        ),),
        source_schema_version=parse.schema_version,
    )

    result = adapt_landmark_queries(
        instruction,
        original,
        enabled=True,
        compile_queries_fn=lambda _parse: bad,
    )

    assert result.diagnostic["fallback_reason"] == "sgld_validation_error"
    assert result.diagnostic["sgld_error"]
    assert result.landmarks is original


def test_sgld_that_changes_the_instruction_falls_back() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)
    parse = decompose_instruction(instruction)

    result = adapt_landmark_queries(
        instruction,
        original,
        enabled=True,
        decompose=lambda _text: replace(
            parse, raw_instruction=instruction + " ",
        ),
    )

    assert result.diagnostic["fallback_reason"] == "sgld_instruction_mismatch"
    assert result.landmarks is original


def test_empty_compiled_queries_fall_back_to_the_original_queries() -> None:
    instruction = INSTRUCTION_1012
    original = parse_instruction_landmarks(instruction)

    def _empty_compiler(parse):
        return CompiledQueries(
            raw_instruction=parse.raw_instruction,
            tasks=(),
            source_schema_version=parse.schema_version,
        )

    result = adapt_landmark_queries(
        instruction, original, enabled=True, compile_queries_fn=_empty_compiler,
    )

    assert result.diagnostic["fallback_reason"] == "no_sgld_queries"
    assert result.diagnostic["sgld_landmark_queries"] == []
    assert result.landmarks is original


class _SegExtractor:
    def reset_episode(self, episode_id: str, instruction: str) -> None:
        pass

    def close_episode(self) -> None:
        pass


class _RecordingGrounder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def select(self, *, instruction, object_map, sidecar, step, episode_id):
        self.queries.append(instruction)
        return InstanceGroundingResult(
            selected_object_id=None,
            selected_index=None,
            proposals=(),
            top1_top2_gap=None,
            latency_ms=0.0,
            checkpoint="stub",
            checkpoint_sha256="stub",
            refusal_reason="grounding_error",
            error="stubbed refusal",
        )


def _frame() -> RGBDFrame:
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    intrinsics = CameraIntrinsics(2.0, 2.0, 1.5, 1.5, 4, 4)
    pose = Pose3D((0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    return RGBDFrame(rgb, np.full((4, 4), 2.0), intrinsics, pose, pose)


def _manager(instruction: str, grounder, *, enabled: bool) -> MemoryManager:
    manager = MemoryManager(
        strategy="hierarchical",
        local_graph_config=LocalGraphConfig(enabled=True, max_landmarks=2),
        spatial_l3_config=SpatialL3Config(
            mode="geometry_on_demand", seg_model_path="/fake/seg.pt",
            min_injection_confidence=0.5, rgb_sidecar_enabled=True,
            instance_grounder_enabled=True,
            grounder_checkpoint="/fake/official_student.pt",
            grounder_device="cpu",
            grounder_selection_mode="eligible",
            grounder_landmark_queries=True,
            grounder_geometry_fallback=True,
            grounder_ordered_landmark_memory=True,
        ),
        spatial_extractor=_SegExtractor(), clip_encoder=None,
        prompt_mode="l1_original_only", instance_grounder=grounder,
        instruction_decomposition_enabled=enabled,
    )
    manager.reset_episode(EPISODE, instruction, scene_id=SCENE)
    return manager


def _fill_map(manager: MemoryManager) -> None:
    object_map = manager.spatial_map
    assert object_map is not None
    frame = _frame()
    object_id = "object-couch"
    evidence_id = canonical_evidence_key(SCENE, EPISODE, 0, "l3_seg_1_0")
    viewpoint_id = '["scene","episode",0,1]'
    object_map.viewpoints[viewpoint_id] = ViewpointNode(
        viewpoint_id, SCENE, EPISODE, 0, 1, frame.agent_pose,
        frame.camera_pose,
    )
    object_map.evidence[evidence_id] = SpatialEvidence(
        evidence_id, SCENE, EPISODE, 0, 1, "couch", 0.9,
        "unit-test", 8, 8, "observed",
    )
    object_map.edges.append(ObservedFromEdge(
        object_id, viewpoint_id, evidence_id,
    ))
    object_map.objects[object_id] = ObjectNode(
        object_id, "couch", (2.0, 0.0, 2.0),
        ((1.5, -0.5, 1.5), (2.5, 0.5, 2.5)),
        1, [evidence_id], "observed", np.zeros((4, 3)),
    )
    manager.last_spatial_frame = frame


def _query(manager: MemoryManager, instruction: str):
    return manager.get_geometry_on_demand_context(
        step=2, instruction=instruction, l1_status="no_candidates",
        max_chars=4000,
    )


def test_sgld_query_reaches_the_existing_grounder_and_resets_per_episode() -> None:
    grounder = _RecordingGrounder()
    manager = _manager(INSTRUCTION_1080, grounder, enabled=True)
    _fill_map(manager)

    _query(manager, INSTRUCTION_1080)
    assert grounder.queries
    assert "couch" in grounder.queries
    assert (
        "far couch, Stop next to the couch, in front of the windows"
        not in grounder.queries
    )
    # A second L3 query must reuse the Episode cache; SGLD is not called per
    # query.
    _query(manager, INSTRUCTION_1080)
    diagnostic = manager.last_l3_query_diagnostic
    assert diagnostic["sgld_enabled"] is True
    assert diagnostic["sgld_parse_calls"] == 1
    assert diagnostic["original_landmark_queries"][1].startswith("far couch")
    assert diagnostic["sgld_landmark_queries"] == ["windows", "couch"]
    assert diagnostic["effective_landmark_queries"][1] == "couch"
    assert diagnostic["fallback_reason"] is None

    # The runner closes the policy before writing results; the last Episode's
    # diagnostic must still be readable then.
    manager.close_episode()
    assert manager.instruction_decomposition_diagnostics()[
        "effective_landmark_queries"
    ][1] == "couch"

    # Reset with a different instruction: no query or diagnostic from the
    # previous Episode may survive.
    grounder.queries.clear()
    manager.reset_episode(EPISODE, INSTRUCTION_1012, scene_id=SCENE)
    assert [
        landmark.grounding_query
        for landmark in manager.instruction_landmarks.landmarks
    ] == ["sink", "bed", "doorway", "two stairs"]
    assert all(
        "couch" not in query
        for query in manager.last_instruction_decomposition_diagnostic[
            "effective_landmark_queries"
        ]
    )
    assert manager.last_instruction_decomposition_diagnostic[
        "original_landmark_queries"
    ] == ["sink", "foot of bed", "doorway", "two stairs"]
    assert manager.last_instruction_decomposition_diagnostic[
        "effective_landmark_queries"
    ] == ["sink", "bed", "doorway", "two stairs"]
    assert manager.last_instruction_decomposition_diagnostic[
        "sgld_parse_calls"
    ] == 1
    assert manager.instruction_decomposition_result is not None
    assert manager.instruction_decomposition_result.parse is not None


def test_switch_off_keeps_the_original_grounder_queries() -> None:
    grounder = _RecordingGrounder()
    manager = _manager(INSTRUCTION_1080, grounder, enabled=False)
    _fill_map(manager)

    _query(manager, INSTRUCTION_1080)
    assert grounder.queries == [
        "windows",
        "far couch, Stop next to the couch, in front of the windows",
        "windows",
    ]
    diagnostic = manager.last_l3_query_diagnostic
    assert diagnostic["sgld_enabled"] is False
    assert diagnostic["sgld_parse_calls"] == 0
    assert diagnostic["effective_landmark_queries"] == (
        diagnostic["original_landmark_queries"]
    )
