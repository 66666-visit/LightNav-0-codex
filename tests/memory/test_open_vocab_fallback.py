"""CPU-only tests for the on-demand Open-Vocabulary Fallback (C+OVF).

Every detector here is a fake.  These tests exercise the real C/L1/L3 prompt
construction, the real final-token audit adapter, and the real Episode/reset
lifecycle, but they never load ultralytics, CLIP, Habitat or model weights.
"""

from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from lightnav.habitat.policy import TrajVocabVLNCEPolicy
from lightnav.habitat.prompt_artifacts import (
    OVF_FIELDS,
    build_prompt_protocol,
    ovf_diagnostic_fields,
    prompt_diagnostic_row,
)
from lightnav.habitat.runner import MemoryConfig
from lightnav.inference.policies import NavigationPolicy
from lightnav.memory.history_admission import HistoryAdmissionGate
from lightnav.memory.local_graph_config import LocalGraphConfig
from lightnav.memory.manager import MemoryManager
from lightnav.memory.memory_writer import MockSceneExtractor
from lightnav.memory.open_vocab_fallback import (
    OpenVocabDetection,
    OpenVocabFallback,
    OpenVocabFallbackConfig,
    YoloWorldDetector,
    extract_open_vocab_queries,
    preflight_open_vocab_assets,
)
from lightnav.memory.schemas import DetectedObject, SceneExtraction
from lightnav.memory.spatial_l3_config import SpatialL3Config


@pytest.fixture(autouse=True)
def _small_video(monkeypatch):
    monkeypatch.setattr(
        NavigationPolicy, "_convert_frame",
        lambda self, frame: torch.full((3, 4, 4), float(frame[0, 0, 0])),
    )


class _Engine:
    """One inference step; by default the final audit recovers every record."""

    def __init__(self, *, audit_visible: bool = True) -> None:
        self.bundle = SimpleNamespace(
            video_size=(4, 4), video_fps=4, num_history_frames=2,
            pool_enable=False, pool_spatial=1, pool_mode="avg",
            slowfast_tiers=None, predict_horizon=1, action_method="flat",
        )
        self.backend = "hf"
        self.samples: list[dict] = []
        self.last_input_diagnostic: dict | None = None
        self.last_prompt_chars = 0
        self.audit_visible = audit_visible
        self.generate_calls = 0

    def reset_episode_state(self) -> None:
        pass

    def generate(self, sample: dict) -> tuple[str, float]:
        self.generate_calls += 1
        prompt = sample["conversations"][0]["value"]
        trace = sample.get("_rgm_trace", {})
        memory_text = trace.get("memory_text", "")
        visible = bool(self.audit_visible and memory_text and memory_text in prompt)
        self.samples.append(sample)
        self.last_input_diagnostic = {
            "final_token_count": len(prompt),
            "memory_text_present_in_final_tokens": visible,
            "model_visible_evidence_ids": [
                evidence_id for record in trace.get("accepted_records", [])
                for evidence_id in record["evidence_ids"]
            ] if visible else [],
        }
        self.last_prompt_chars = len(prompt)
        return "<traj_1>", 1.0


class _TokenEngine(_Engine):
    """Engine exposing a deliberately tiny measured token budget."""

    class _Tokenizer:
        def encode(self, text: str, add_special_tokens: bool = False):
            assert add_special_tokens is False
            return text.split()

    class _DataProcessor:
        def __init__(self, base_tokens: int) -> None:
            self.base_tokens = base_tokens
            self.model_max_length = None
            self.tokenizer = _TokenEngine._Tokenizer()

        def process_sample(
            self, sample, add_generation_prompt=False, validate_video_shapes=False,
        ):
            ids = torch.zeros(self.base_tokens, dtype=torch.long)
            labels = torch.full((self.base_tokens,), -100, dtype=torch.long)
            return {"input_ids": ids, "labels": labels}

    def __init__(self, *, base_tokens: int = 58) -> None:
        super().__init__()
        data_processor = self._DataProcessor(base_tokens)
        self.bundle = SimpleNamespace(
            video_size=(4, 4), video_fps=4, num_history_frames=2,
            pool_enable=False, pool_spatial=1, pool_mode="avg",
            slowfast_tiers=None, predict_horizon=1, action_method="flat",
            max_seq_len=64, data_processor=data_processor,
            tokenizer=self._Tokenizer(), model=None,
            device=torch.device("cpu"),
        )
        self.max_new_tokens = 4


class _Detector:
    def __init__(self, detections=(), *, error: Exception | None = None) -> None:
        self.detections = list(detections)
        self.error = error
        self.set_calls: list[tuple[str, ...]] = []
        self.detect_calls: list[tuple[np.ndarray, tuple[str, ...]]] = []

    def set_queries(self, queries) -> None:
        self.set_calls.append(tuple(queries))

    def detect(self, rgb, queries):
        self.detect_calls.append((np.asarray(rgb).copy(), tuple(queries)))
        if self.error is not None:
            raise self.error
        return list(self.detections)


def _model_path(tmp_path: Path) -> str:
    path = tmp_path / "yolov8s-worldv2.pt"
    path.write_bytes(b"fake-detector-weights")
    return str(path)


def _c_spatial_l3(**overrides) -> SpatialL3Config:
    values = dict(
        mode="geometry_on_demand",
        seg_model_path="/tmp/yolo11n-seg.pt",
        rgb_sidecar_enabled=True,
        instance_grounder_enabled=True,
        grounder_checkpoint="/tmp/grounder.pt",
        grounder_config="/tmp/grounder.yaml",
        grounder_bert_vocab_path="/tmp/vocab.txt",
        grounder_landmark_queries=True,
        grounder_geometry_fallback=True,
        grounder_ordered_landmark_memory=True,
        grounder_selection_mode="eligible",
        include_missing_landmark_placeholders=False,
        preserve_original_spatial_fact=False,
        history_admission_mode="once_per_object",
    )
    values.update(overrides)
    return SpatialL3Config(**values)


def _empty_extractor() -> MockSceneExtractor:
    return MockSceneExtractor({})


def _chair_extractor() -> MockSceneExtractor:
    return MockSceneExtractor({
        0: SceneExtraction(
            objects=["chair"],
            detections=[DetectedObject("chair", 0.95, (0.0, 0.0, 8.0, 8.0))],
            confidence=0.95, source="fake_l1",
        ),
    })


def _make_policy(
    tmp_path: Path,
    instruction: str,
    *,
    detections=(),
    detector_error: Exception | None = None,
    extractor=None,
    every_n_steps: int = 5,
    enabled: bool = True,
    admission_mode: str = "off",
    engine=None,
    disable_ovf_object: bool = False,
):
    detector = _Detector(detections, error=detector_error)
    fallback = None
    if disable_ovf_object:
        def _forbidden_factory(config):
            raise AssertionError("disabled OVF must not construct a detector")

        fallback = OpenVocabFallback(
            OpenVocabFallbackConfig(enabled=False),
            detector_factory=_forbidden_factory,
        )
    elif enabled:
        fallback = OpenVocabFallback(
            OpenVocabFallbackConfig(
                enabled=True, model_path=_model_path(tmp_path),
                every_n_steps=every_n_steps, confidence=0.25,
            ),
            detector_factory=lambda config: detector,
        )
    manager = MemoryManager(
        extractor=extractor if extractor is not None else _empty_extractor(),
        strategy="hierarchical",
        local_graph_config=LocalGraphConfig(enabled=True),
        spatial_l3_config=SpatialL3Config(
            mode="off",
            history_admission_mode=admission_mode,
        ),
        prompt_mode="l1_original_only",
        open_vocab_fallback=fallback,
    )
    engine = engine if engine is not None else _Engine()
    centroids = np.zeros((3, 10, 3), dtype=np.float32)
    centroids[1, :, 0] = 0.25
    policy = TrajVocabVLNCEPolicy(
        engine, centroids, dt=1.0, lin_vel_range=(0.0, 0.3),
        ang_vel_range=(-30.0, 30.0), num_history_frames=2,
        memory_enabled=True, memory_manager=manager,
    )
    policy.reset(
        {"instruction": {"text": instruction}},
        memory_episode_id="episode-625", memory_scene_id="scene-test",
    )
    return policy, manager, engine, detector


def _obs() -> dict:
    return {"rgb": np.zeros((8, 8, 3), dtype=np.uint8)}


def _ovf(policy) -> dict:
    diagnostic = policy.last_memory_diagnostic or {}
    value = diagnostic.get("ovf")
    assert isinstance(value, dict)
    return value


def _base_prompt(instruction: str) -> str:
    return (
        "Imagine you are a robot programmed for navigation tasks. You have been "
        "given a sequence of observations <video>. Your assigned task is: "
        f"<navigation_task>{instruction}</navigation_task>. You may be in the "
        "beginning, middle or end of the task. Predict your future trajectory as "
        "a single trajectory id token. "
    )


# ---------------------------------------------------------------------------
# Query extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instruction, expected",
    [
        ("Go straight past the gray plaque and stop in the room.", "gray plaque"),
        ("Walk to the red carpet and stop.", "red carpet"),
        ("Walk toward the rectangular table covered in red cloth.",
         "rectangular table covered in red cloth"),
        ("Go to the bed with gray comforter and then to the double doors.",
         "bed with gray comforter"),
        ("Go through the double doors and wait in the hallway.", "double doors"),
    ],
)
def test_queries_are_verbatim_and_preserve_visual_attributes(
    instruction: str, expected: str,
) -> None:
    query_set = extract_open_vocab_queries(instruction)
    assert expected in query_set.queries
    assert all(query in instruction for query in query_set.queries)


def test_relative_spatial_and_order_concepts_are_not_detector_classes() -> None:
    query_set = extract_open_vocab_queries(
        "Take a left at the second doorway and go to the red carpet."
    )
    assert "left" not in query_set.queries
    assert "second doorway" not in query_set.queries
    assert "doorway" in query_set.queries
    assert "red carpet" in query_set.queries
    assert all(
        token not in {"left", "right", "second", "far"}
        for query in query_set.queries for token in query.split()
    )


def test_query_limit_is_enforced_and_recorded() -> None:
    query_set = extract_open_vocab_queries(
        "Go to the red carpet and then the double doors and the gray plaque.",
        max_queries=1,
    )
    assert len(query_set.queries) == 1
    assert any(
        item["reason"] == "query_limit" for item in query_set.rejected
    )


def test_text_on_a_sign_is_not_an_object_query() -> None:
    query_set = extract_open_vocab_queries(
        "Go to the gray plaque that says SALA XVI and stop."
    )
    assert "gray plaque" in query_set.queries
    assert not any("SALA" in query for query in query_set.queries)
    assert any(
        item["reason"] == "textual_content_not_physical_object"
        for item in query_set.rejected
    )


def test_unparseable_instruction_keeps_a_diagnostic() -> None:
    query_set = extract_open_vocab_queries("go straight")
    assert query_set.queries == ()
    assert query_set.rejected
    assert query_set.source == "no_landmark_fallback"


#: Full four-Episode diagnostic instructions.  They are test inputs only; the
#: algorithm never sees an Episode ID, scene ID or these fixed strings.
_DIAGNOSTIC_625 = (
    "Wall through the room to the next set of doors. You will see a gray plaque "
    'saying "SALA XVI" on the floor to your left. If you don\'t, you went the '
    "wrong way. Turn around and go the correct way."
)
_DIAGNOSTIC_1697 = (
    "Walk through the room without the red carpet and through the next door into "
    "the room where there is a red carpet path again. Turn right on the patha nd "
    "continue on the path and stop in the next doorway, next to a rectangular "
    "table covered in red cloth."
)
_DIAGNOSTIC_573 = (
    "Walk past the refrigerator and out of the kitchen.  Enter the second bedroom "
    "on the right.  Stop near the foot of the bed with a gray comforter."
)
_DIAGNOSTIC_1250 = (
    "Exit the dining room through the double doors on the far right. Stop outside "
    "the doors and wait."
)


def test_negation_does_not_cross_landmarks() -> None:
    hallway = extract_open_vocab_queries("No red carpet in the hallway.")
    assert "hallway" in hallway.queries
    assert "red carpet" not in hallway.queries
    assert "red carpet" in [item["query"] for item in hallway.negated]
    assert all(item["query"] != "hallway" for item in hallway.negated)

    door = extract_open_vocab_queries(
        "Walk past the door without a handle to the red carpet."
    )
    assert "red carpet" in door.queries
    assert [item["query"] for item in door.negated] == ["handle"]

    two_rooms = extract_open_vocab_queries(
        "Walk through the room without the red carpet into the room with the "
        "red carpet."
    )
    assert two_rooms.queries.count("red carpet") == 1
    positive = next(
        item for item in two_rooms.accepted if item["query"] == "red carpet"
    )
    assert positive["span"][0] > two_rooms.negated[0]["span"][0]


def test_coordinated_negation_is_kept_and_recorded_as_ambiguous() -> None:
    query_set = extract_open_vocab_queries(
        "Walk through the room without the red carpet and the blue rug."
    )
    assert "blue rug" in query_set.queries
    assert "blue rug" not in [item["query"] for item in query_set.negated]
    assert any(
        item["query"] == "blue rug"
        and item["reason"] == "negation_scope_ambiguous"
        for item in query_set.ambiguities
    )


def test_function_words_do_not_delete_content_nouns_or_modifiers() -> None:
    trash_can = extract_open_vocab_queries("go to the trash can")
    assert "trash can" in trash_can.queries
    garbage_can = extract_open_vocab_queries("the garbage can by the door")
    assert {"garbage can", "door"} <= set(garbage_can.queries)
    only_door = extract_open_vocab_queries("Walk to the only door.")
    assert only_door.queries == ("door",)
    very_large = extract_open_vocab_queries("Walk to the very large table.")
    assert {"large table", "table"} <= set(very_large.queries)
    sofa = extract_open_vocab_queries(
        "Go to the room where the sofa is and stop near the lamp."
    )
    assert {"sofa", "lamp"} <= set(sofa.queries)
    bathroom = extract_open_vocab_queries(
        "the bathroom is at the end of the corridor"
    )
    assert {"bathroom", "corridor"} <= set(bathroom.queries)


def test_text_recovery_is_attributed_to_its_own_target() -> None:
    sign = extract_open_vocab_queries(
        "Walk to the sign on the wall saying EXIT."
    )
    assert "sign on the wall" in sign.queries
    assert len(sign.text_constraints) == 1
    assert sign.text_constraints[0]["physical_query"] == "sign on the wall"
    assert sign.text_constraints[0]["text"] == "EXIT"

    wall = extract_open_vocab_queries("Walk to the wall marked with paint.")
    assert "wall" in wall.queries
    assert wall.text_constraints == ()
    assert any(
        item["reason"] == "physical_attribute_prefix"
        and item["recovered_query"] == "wall"
        for item in wall.rejected
    )

    now = extract_open_vocab_queries("Find the sign reading EXIT now.")
    assert "sign" in now.queries
    assert "now" not in now.queries
    assert now.text_constraints[0]["text"] == "EXIT"


def test_bare_final_target_orders_before_combined_attribute() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_573)
    assert query_set.queries[:2] == ("bed", "bed with a gray comforter")
    painting = extract_open_vocab_queries(
        "Walk toward the painting on the wall."
    )
    assert painting.queries[:2] == ("painting", "painting on the wall")


def test_area_architecture_and_plural_only_heads_are_preserved() -> None:
    area = extract_open_vocab_queries(
        "Walk to the dining area next to the kitchen."
    )
    assert {"dining area", "kitchen"} <= set(area.queries)
    assert not any(
        item["query"] == "dining area" and item["reason"] == "non_entity_noun"
        for item in area.rejected
    )
    shorts = extract_open_vocab_queries("Walk to the shorts.")
    assert shorts.queries == ("shorts",)
    pants = extract_open_vocab_queries("Walk to the pants.")
    assert pants.queries == ("pants",)


def test_max_queries_is_clamped_to_the_eight_query_cap() -> None:
    instruction = (
        "Walk past the red carpet, turn left at the wooden table, continue "
        "through the hallway, enter the kitchen, and stop near the gray "
        "comforter on the bed."
    )
    query_set = extract_open_vocab_queries(instruction, max_queries=12)
    assert len(query_set.queries) <= 8


def test_625_text_plaque_recovers_the_physical_entity_and_keeps_text_unverified() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_625)
    assert "gray plaque" in query_set.queries
    # "Wall" is a legal architectural noun and a possible instruction typo; the
    # extractor neither deletes it nor invents the "Walk" correction.
    assert "Wall" in query_set.queries
    assert "Walk" not in query_set.queries
    assert len(query_set.queries) <= 8
    for forbidden in ("SALA", "will see", "wrong way", "correct way", "don't"):
        assert all(forbidden.casefold() not in query.casefold()
                   for query in query_set.queries)
    constraint = next(
        item for item in query_set.text_constraints
        if item["text"] == "SALA XVI"
    )
    assert constraint["verified"] is False
    assert constraint["ocr"] is False
    assert constraint["physical_query"] == "gray plaque"
    recovered = next(
        item for item in query_set.rejected
        if item["query"].startswith("gray plaque saying")
    )
    assert recovered["recovered_query"] == "gray plaque"
    assert recovered["reason"] == "textual_content_not_physical_object"


def test_1697_negation_is_occurrence_local_and_attributes_keep_budget() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_1697)
    required = {"rectangular table", "red cloth", "red carpet", "door"}
    assert required <= set(query_set.queries)
    assert query_set.queries.count("red carpet") == 1
    assert len(query_set.queries) <= 8
    negated = [item for item in query_set.negated if item["query"] == "red carpet"]
    assert len(negated) == 1
    assert negated[0]["cue"] == "without"
    accepted = next(
        item for item in query_set.accepted
        if item["query"] == "red carpet"
    )
    # The accepted occurrence is the later positive one, not the first span.
    assert accepted["span"][0] > negated[0]["span"][0]
    for forbidden in ("room where", "is", "patha nd", "path", "room without"):
        assert forbidden not in query_set.queries
    assert any(
        item["query"] == "patha nd" and item["reason"] == "fragment"
        for item in query_set.rejected
    )


def test_573_target_and_attribute_keep_budget_and_add_one_head_fallback() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_573)
    assert {"bed", "gray comforter", "comforter"} <= set(query_set.queries)
    assert len(query_set.queries) <= 8
    priorities = {
        item["query"]: item["priority"] for item in query_set.accepted
    }
    assert priorities["bed"] == 1
    assert priorities["gray comforter"] == 2
    assert priorities["comforter"] == 5
    comforter_fallbacks = [
        item for item in query_set.accepted
        if item["priority"] == 5 and item["query"] == "comforter"
    ]
    assert len(comforter_fallbacks) == 1


def test_1250_keeps_door_landmarks_and_adds_one_singular_door() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_1250)
    assert {"double doors", "doors", "door"} <= set(query_set.queries)
    assert len(query_set.queries) <= 8
    assert "far" not in query_set.queries
    assert all("far" not in item["query"] for item in query_set.accepted)
    door_fallbacks = [
        item for item in query_set.accepted
        if item["query"] == "door" and item["priority"] == 5
    ]
    assert len(door_fallbacks) == 1


@pytest.mark.parametrize(
    "instruction, required, forbidden",
    [
        ("Walk down the hallway.", ("hallway",), ()),
        (
            "Walk toward the painting on the wall.",
            ("painting", "wall"),
            (),
        ),
        ("Enter the bedroom.", ("bedroom",), ()),
        ("Find the kitchen counter.", ("kitchen counter", "counter"), ()),
        ("Find the sign saying EXIT and stop.", ("sign",), ("EXIT",)),
        ("Find the sign saying EXIT and stop.", (), ("EXIT",)),
        (
            "Walk along the hallway, past the wall and the ceiling, onto the "
            "floor, into the corridor.",
            ("hallway", "wall", "ceiling", "floor", "corridor"),
            (),
        ),
        ("Walk to the dining room.", ("dining room",), ("room",)),
        ("Enter the bathroom.", ("bathroom",), ()),
        ("Walk to the reading room.", ("reading room",), ()),
        ("Walk to the notice board.", ("notice board", "board"), ()),
        ("Walk to the marked door.", ("marked door", "door"), ()),
        ("Walk to the entry way.", ("entry way",), ()),
        ("Walk down the hall way.", ("hall way",), ()),
        ("Walk to the stair way.", ("stair way",), ()),
        ("Walk to the TV.", ("TV",), ()),
    ],
)
def test_unseen_generic_instructions_keep_legal_landmarks(
    instruction: str, required: tuple[str, ...], forbidden: tuple[str, ...],
) -> None:
    query_set = extract_open_vocab_queries(instruction)
    assert set(required) <= set(query_set.queries)
    assert len(query_set.queries) <= 8
    for phrase in forbidden:
        assert phrase not in query_set.queries


def test_sign_text_is_recovered_but_never_injected_as_a_detector_class() -> None:
    query_set = extract_open_vocab_queries(
        "Find the sign saying EXIT and stop."
    )
    assert query_set.queries == ("sign",)
    assert query_set.text_constraints
    constraint = query_set.text_constraints[0]
    assert constraint["text"] == "EXIT"
    assert constraint["verified"] is False
    assert constraint["ocr"] is False
    assert not any("EXIT" in query for query in query_set.queries)
    apostrophe = extract_open_vocab_queries(
        'Go to the sign saying "DON\'T ENTER".'
    )
    assert apostrophe.queries == ("sign",)
    assert apostrophe.text_constraints[0]["text"] == "DON'T ENTER"


def test_uppercase_or_digit_text_is_not_truncated_without_a_text_marker() -> None:
    without_marker = extract_open_vocab_queries("Walk to the SALA XVI sign.")
    assert without_marker.queries == ()
    assert any(
        item["reason"] == "textual_content_not_physical_object"
        for item in without_marker.rejected
    )
    numeric = extract_open_vocab_queries("Find the red 5 door.")
    assert numeric.queries == ()
    assert any(
        item["reason"] == "textual_content_not_physical_object"
        for item in numeric.rejected
    )


def test_local_negation_does_not_delete_a_later_positive_landmark() -> None:
    instruction = (
        "Walk through the room without the red carpet, then find the red carpet "
        "in the next room."
    )
    query_set = extract_open_vocab_queries(instruction)
    assert query_set.queries.count("red carpet") == 1
    assert [item["query"] for item in query_set.negated] == ["red carpet"]
    accepted = next(
        item for item in query_set.accepted
        if item["query"] == "red carpet"
    )
    assert accepted["span"][0] == instruction.rindex("red carpet")


def test_ambiguous_negation_keeps_the_candidate_and_records_the_diagnostic() -> None:
    query_set = extract_open_vocab_queries(
        "Do not enter the room with the red carpet."
    )
    assert "red carpet" in query_set.queries
    assert query_set.negated == ()
    assert query_set.ambiguities
    assert query_set.ambiguities[0]["query"] == "red carpet"
    assert query_set.ambiguities[0]["cue"] == "not"
    assert query_set.ambiguities[0]["reason"] == "negation_scope_ambiguous"


def test_head_fallback_is_bounded_and_never_outranks_a_primary_landmark() -> None:
    doors = extract_open_vocab_queries("Walk to the double doors.")
    assert doors.queries == ("double doors", "door")
    assert len([
        item for item in doors.accepted if item["priority"] == 5
    ]) == 1
    glass = extract_open_vocab_queries("Walk to the glass.")
    assert glass.queries == ("glass",)  # never "glas"
    for phrase in ("knives", "buses", "clothes"):
        query_set = extract_open_vocab_queries(f"Walk to the {phrase}.")
        assert query_set.queries == (phrase,)
        assert all("knive" != item["query"] for item in query_set.accepted)
    assert all(
        item["derivation"] in {"head_noun", "head_noun_singular", "singular"}
        for item in doors.accepted
        if item["priority"] == 5
    )


def test_target_preserving_budget_rejects_fallbacks_before_primary_landmarks() -> None:
    instruction = (
        "Walk past the red carpet, turn left at the wooden table, continue "
        "through the hallway, enter the kitchen, and stop near the gray "
        "comforter on the bed."
    )
    query_set = extract_open_vocab_queries(instruction, max_queries=4)
    assert query_set.queries == (
        "kitchen", "gray comforter", "bed", "red carpet",
    )
    assert all(item["priority"] <= 4 for item in query_set.accepted)
    assert all(
        item["reason"] != "query_limit" or item["priority"] == 5
        for item in query_set.rejected
        if item["query"] in {"comforter", "carpet", "table"}
    )


def test_duplicate_drops_keep_the_higher_priority_occurrence() -> None:
    query_set = extract_open_vocab_queries(_DIAGNOSTIC_573)
    dropped = [
        item for item in query_set.rejected
        if item["query"] == "gray comforter"
        and item["reason"] == "duplicate_query"
    ]
    assert dropped
    assert all(item["kept_priority"] == 2 for item in dropped)
    accepted = next(
        item for item in query_set.accepted
        if item["query"] == "gray comforter"
    )
    assert accepted["priority"] == 2


def test_tpqs_diagnostics_reach_the_runtime_and_flat_prompt_rows(tmp_path: Path) -> None:
    policy, _, engine, _ = _make_policy(
        tmp_path, _DIAGNOSTIC_625,
        detections=[OpenVocabDetection(
            "gray plaque", "gray plaque", 0.9, (1, 1, 7, 7),
        )],
    )
    policy.act(_obs(), {})
    assert engine.generate_calls == 1
    ovf = _ovf(policy)
    assert "gray plaque" in ovf["ovf_queries"]
    assert ovf["ovf_query_details"]
    assert ovf["ovf_unverified_text_constraints"][0]["text"] == "SALA XVI"
    row = prompt_diagnostic_row(
        policy.last_memory_diagnostic, episode_id="ep", habitat_episode_id="625",
        scene_id="scene",
    )
    assert row["ovf_query_details"][0]["query"] == ovf["ovf_queries"][0]
    assert row["ovf_unverified_text_constraints"][0]["text"] == "SALA XVI"


def test_negation_diagnostics_reach_runtime_for_the_positive_occurrence(
    tmp_path: Path,
) -> None:
    policy, _, _, _ = _make_policy(
        tmp_path, _DIAGNOSTIC_1697,
        detections=[OpenVocabDetection(
            "red carpet", "red carpet", 0.8, (2, 2, 6, 6),
        )],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert "red carpet" in ovf["ovf_queries"]
    assert ovf["ovf_negated_queries"]
    assert ovf["ovf_negated_queries"][0]["query"] == "red carpet"
    assert ovf["ovf_negated_queries"][0]["cue"] == "without"
    assert ovf["ovf_actual_injection"] is True


# ---------------------------------------------------------------------------
# Configuration and dependency isolation
# ---------------------------------------------------------------------------


def test_ovf_defaults_to_off() -> None:
    memory = MemoryConfig()
    assert memory.ovf_enabled is False
    assert memory.ovf_device == "cpu"
    assert memory.ovf_model_path == ""


def test_enabled_ovf_requires_the_c_arm_and_a_model_path() -> None:
    with pytest.raises(ValueError, match="l1_original_only"):
        MemoryConfig(
            enabled=True, strategy="hierarchical",
            local_graph=LocalGraphConfig(enabled=True),
            prompt_mode="l1_organized_only",
            ovf_enabled=True, ovf_model_path="/tmp/world.pt",
        )
    with pytest.raises(ValueError, match="ovf_model_path"):
        MemoryConfig(
            enabled=True, strategy="hierarchical",
            local_graph=LocalGraphConfig(enabled=True),
            prompt_mode="l1_original_only", ovf_enabled=True,
        )


def test_enabled_ovf_requires_the_full_c_l3_gate(tmp_path: Path) -> None:
    common = dict(
        enabled=True, strategy="hierarchical", extractor="yolo11",
        extractor_model_path="/tmp/yolo11n.pt",
        local_graph=LocalGraphConfig(enabled=True),
        prompt_mode="l1_original_only", ovf_enabled=True,
        ovf_model_path=_model_path(tmp_path), ovf_device="cpu",
    )
    with pytest.raises(ValueError, match="geometry_on_demand"):
        MemoryConfig(**common)
    with pytest.raises(ValueError, match="once_per_object"):
        MemoryConfig(
            **common,
            spatial_l3=_c_spatial_l3(history_admission_mode="off"),
        )


def test_missing_model_file_raises_at_startup(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="YOLO-World"):
        preflight_open_vocab_assets(OpenVocabFallbackConfig(
            enabled=True, model_path=str(tmp_path / "missing.pt"),
        ))
    with pytest.raises(FileNotFoundError, match="YOLO-World"):
        OpenVocabFallback(OpenVocabFallbackConfig(
            enabled=True, model_path=str(tmp_path / "missing.pt"),
        ))
    with pytest.raises(ValueError, match="max_queries"):
        OpenVocabFallbackConfig(enabled=False, max_queries=9)


def test_disabled_ovf_never_imports_yolo_world_or_clip(
    tmp_path: Path, monkeypatch,
) -> None:
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "clip" or name.startswith("ultralytics"):
            raise AssertionError(f"disabled OVF imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    policy, _, engine, detector = _make_policy(
        tmp_path, "find the red carpet", disable_ovf_object=True,
    )
    policy.act(_obs(), {})
    assert detector.detect_calls == []
    assert detector.set_calls == []
    assert policy.last_memory_text == ""
    assert _base_prompt("find the red carpet") in engine.samples[-1]["conversations"][0]["value"]


def test_disabled_ovf_prompt_and_memory_are_byte_identical_to_original_c(
    tmp_path: Path,
) -> None:
    baseline, _, baseline_engine, _ = _make_policy(
        tmp_path, "find the red carpet", enabled=False,
    )
    baseline.act(_obs(), {})
    disabled, _, disabled_engine, _ = _make_policy(
        tmp_path, "find the red carpet", disable_ovf_object=True,
    )
    disabled.act(_obs(), {})
    assert baseline.last_memory_text == disabled.last_memory_text == ""
    assert (
        baseline_engine.samples[-1]["conversations"]
        == disabled_engine.samples[-1]["conversations"]
    )


# ---------------------------------------------------------------------------
# Trigger conditions and Episode state
# ---------------------------------------------------------------------------


def test_c_group_memory_suppresses_ovf(tmp_path: Path) -> None:
    policy, _, engine, detector = _make_policy(
        tmp_path, "find the chair",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.9, (1, 1, 7, 7))],
        extractor=_chair_extractor(),
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_triggered"] is False
    assert ovf["ovf_skip_reason"] == "c_group_memory_present"
    assert detector.detect_calls == []
    prompt = engine.samples[-1]["conversations"][0]["value"]
    assert "Current RGB: instruction landmark chair" in prompt

    baseline, _, baseline_engine, _ = _make_policy(
        tmp_path, "find the chair", enabled=False, extractor=_chair_extractor(),
    )
    baseline.act(_obs(), {})
    assert policy.last_memory_text == baseline.last_memory_text
    assert prompt == baseline_engine.samples[-1]["conversations"][0]["value"]


def test_any_c_group_context_suppresses_ovf_before_detection(tmp_path: Path) -> None:
    detector = _Detector([OpenVocabDetection("red carpet", "red carpet", 0.9, (1, 1, 7, 7))])
    fallback = OpenVocabFallback(
        OpenVocabFallbackConfig(
            enabled=True, model_path=_model_path(tmp_path), every_n_steps=5,
        ),
        detector_factory=lambda config: detector,
    )
    fallback.reset_episode(
        episode_id="e", scene_id="s", instruction="find the red carpet",
    )
    context, diagnostic = fallback.evaluate(
        step=0, instruction="find the red carpet", rgb=_obs()["rgb"],
        c_group_context_present=True, c_group_has_candidate=False,
        l1_status="no_candidates",
    )
    assert context is None
    assert diagnostic["ovf_skip_reason"] == "c_group_memory_present"
    assert detector.detect_calls == []


@pytest.mark.parametrize(
    "candidate,status,l3_count,l3_budget",
    [
        (True, "built", 0, False),
        (False, "budget_excluded", 0, False),
        (False, "reactivation_suppressed", 0, False),
        (False, "no_candidates", 1, False),
        (False, "no_candidates", 0, True),
    ],
)
def test_a_c_group_candidate_or_budget_exclusion_suppresses_ovf(
    tmp_path: Path, candidate: bool, status: str, l3_count: int,
    l3_budget: bool,
) -> None:
    detector = _Detector([OpenVocabDetection("red carpet", "red carpet", 0.9, (1, 1, 7, 7))])
    fallback = OpenVocabFallback(
        OpenVocabFallbackConfig(
            enabled=True, model_path=_model_path(tmp_path), every_n_steps=5,
        ),
        detector_factory=lambda config: detector,
    )
    fallback.reset_episode(
        episode_id="e", scene_id="s", instruction="find the red carpet",
    )
    context, diagnostic = fallback.evaluate(
        step=0, instruction="find the red carpet", rgb=_obs()["rgb"],
        c_group_context_present=False, c_group_has_candidate=candidate,
        l1_status=status, l3_candidate_count=l3_count,
        l3_prompt_budget_excluded=l3_budget,
    )
    assert context is None
    assert diagnostic["ovf_skip_reason"] == "c_group_candidate_budget_excluded"
    assert detector.detect_calls == []


def test_suppressed_duplicate_l3_query_does_not_invite_ovf(tmp_path: Path) -> None:
    detector = _Detector([OpenVocabDetection("red carpet", "red carpet", 0.9, (1, 1, 7, 7))])
    fallback = OpenVocabFallback(
        OpenVocabFallbackConfig(
            enabled=True, model_path=_model_path(tmp_path), every_n_steps=5,
        ),
        detector_factory=lambda config: detector,
    )
    fallback.reset_episode(
        episode_id="e", scene_id="s", instruction="find the red carpet",
    )
    context, diagnostic = fallback.evaluate(
        step=0, instruction="find the red carpet", rgb=_obs()["rgb"],
        c_group_context_present=False, c_group_has_candidate=False,
        l1_status="no_candidates",
        l3_skipped_reason="map_unchanged_since_last_query",
    )
    assert context is None
    assert diagnostic["ovf_skip_reason"] == "l3_query_suppressed_unchanged_map"
    assert diagnostic["ovf_l3_skipped_reason"] == "map_unchanged_since_last_query"
    assert detector.detect_calls == []


def test_ovf_triggers_only_with_an_empty_complete_c_group(tmp_path: Path) -> None:
    policy, _, engine, detector = _make_policy(
        tmp_path, "find the red carpet",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_triggered"] is True
    assert ovf["ovf_skip_reason"] is None
    assert ovf["ovf_candidate_formed"] is True
    assert ovf["ovf_actual_injection"] is True
    assert ovf["ovf_selected_query"] == "red carpet"
    assert ovf["ovf_selected_confidence"] == pytest.approx(0.8)
    assert ovf["ovf_selected_bbox"] == [2.0, 2.0, 6.0, 6.0]
    assert ovf["ovf_evidence_id"].startswith("ovf-current-rgb:")
    assert len(detector.detect_calls) == 1
    prompt = engine.samples[-1]["conversations"][0]["value"]
    assert prompt.count("[Navigation Memory]") == 1
    assert "Current RGB: instruction landmark red carpet in the center" in prompt
    assert "0.8" not in prompt and "confidence" not in prompt


def test_non_schedule_step_does_not_call_the_detector(tmp_path: Path) -> None:
    policy, _, _, detector = _make_policy(
        tmp_path, "find the red carpet", every_n_steps=5,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    assert _ovf(policy)["ovf_actual_injection"] is True
    policy.act(_obs(), {})
    assert _ovf(policy)["ovf_skip_reason"] == "not_scheduled"
    assert len(detector.detect_calls) == 1


def test_no_legal_query_does_not_call_the_detector(tmp_path: Path) -> None:
    policy, _, engine, detector = _make_policy(
        tmp_path, "go straight",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    assert _ovf(policy)["ovf_skip_reason"] == "no_valid_queries"
    assert detector.detect_calls == []
    assert engine.samples[-1]["conversations"][0]["value"] == _base_prompt("go straight")


def test_query_encoding_happens_once_per_episode(tmp_path: Path) -> None:
    policy, _, _, detector = _make_policy(
        tmp_path, "find the red carpet", every_n_steps=1,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    policy.act(_obs(), {})
    policy.act(_obs(), {})
    assert detector.set_calls == [("red carpet", "carpet")]
    assert len(detector.detect_calls) == 3


def test_episode_reset_replaces_queries_and_clears_the_candidate(tmp_path: Path) -> None:
    policy, manager, _, detector = _make_policy(
        tmp_path, "find the red carpet", every_n_steps=1,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    first_evidence = _ovf(policy)["ovf_evidence_id"]
    assert first_evidence
    policy.reset(
        {"instruction": {"text": "go through the double doors"}},
        memory_episode_id="episode-2", memory_scene_id="scene-test",
    )
    assert detector.set_calls[-1] == ("double doors", "door")
    assert "red carpet" not in detector.set_calls[-1]
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_episode_id"] == "episode-2"
    assert ovf["ovf_queries"] == ["double doors", "door"]
    assert ovf["ovf_evidence_id"] != first_evidence
    assert manager.working.state.episode_id == "episode-2"


# ---------------------------------------------------------------------------
# Detection validation, failure handling and evidence truthfulness
# ---------------------------------------------------------------------------


def test_empty_detection_restores_the_original_c_prompt(tmp_path: Path) -> None:
    policy, _, engine, detector = _make_policy(
        tmp_path, "find the red carpet", detections=[],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_triggered"] is True
    assert ovf["ovf_skip_reason"] == "no_detection"
    assert ovf["ovf_actual_injection"] is False
    assert policy.last_memory_text == ""
    assert engine.samples[-1]["conversations"][0]["value"] == _base_prompt(
        "find the red carpet"
    )


def test_detection_selection_stays_confidence_first_not_query_priority(
    tmp_path: Path,
) -> None:
    policy, _, _, _ = _make_policy(
        tmp_path, "Walk to the red carpet and the double doors.",
        detections=[
            OpenVocabDetection("double doors", "double doors", 0.55, (1, 1, 7, 7)),
            OpenVocabDetection("red carpet", "red carpet", 0.80, (1, 1, 7, 7)),
            OpenVocabDetection("door", "door", 0.95, (1, 1, 7, 7)),
        ],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_selected_query"] == "door"
    assert ovf["ovf_selected_confidence"] == pytest.approx(0.95)
    assert "low_confidence" not in str(ovf)


def test_invalid_bbox_low_confidence_and_wrong_label_are_rejected(
    tmp_path: Path,
) -> None:
    policy, _, engine, _ = _make_policy(
        tmp_path, "find the red carpet",
        detections=[
            OpenVocabDetection("red carpet", "red carpet", 0.10, (2, 2, 6, 6)),
            OpenVocabDetection("red carpet", "red carpet", 0.90, (5, 5, 5, 6)),
            OpenVocabDetection("red carpet", "chair", 0.95, (2, 2, 6, 6)),
            OpenVocabDetection("red carpet", "red carpet", 0.90, (-1, 2, 6, 6)),
        ],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_triggered"] is True
    assert ovf["ovf_detection_count"] == 4
    assert ovf["ovf_valid_detection_count"] == 0
    assert ovf["ovf_skip_reason"] == "no_valid_detection"
    assert ovf["ovf_candidate_formed"] is False
    assert engine.samples[-1]["conversations"][0]["value"] == _base_prompt(
        "find the red carpet"
    )


def test_detection_error_keeps_c_group_behaviour(tmp_path: Path) -> None:
    policy, _, engine, _ = _make_policy(
        tmp_path, "find the red carpet",
        detector_error=RuntimeError("fake inference failure"),
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_triggered"] is True
    assert ovf["ovf_skip_reason"] == "detection_error"
    assert "fake inference failure" in ovf["ovf_error"]
    assert ovf["ovf_actual_injection"] is False
    assert policy.last_memory_text == ""
    assert engine.generate_calls == 1


def test_ovf_never_claims_ocr(tmp_path: Path) -> None:
    policy, _, _, _ = _make_policy(
        tmp_path, "go to the gray plaque that says SALA XVI",
        detections=[OpenVocabDetection("gray plaque", "gray plaque", 0.9, (1, 1, 7, 7))],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_selected_query"] == "gray plaque"
    assert "SALA" not in ovf["ovf_candidate_text"]
    assert "read" not in ovf["ovf_candidate_text"].casefold()
    assert ovf["ovf_queries"] == ["gray plaque", "plaque"]


def test_ovf_does_not_write_l3_or_mint_an_l1_evidence_id(tmp_path: Path) -> None:
    policy, manager, _, _ = _make_policy(
        tmp_path, "find the red carpet",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    evidence_id = _ovf(policy)["ovf_evidence_id"]
    assert evidence_id.startswith("ovf-current-rgb:")
    assert manager.spatial_map is None
    assert manager.v3_store is not None
    assert manager.v3_store.get_evidence(evidence_id) is None


def test_ovf_does_not_touch_the_once_per_object_adopted_set(tmp_path: Path) -> None:
    policy, manager, _, _ = _make_policy(
        tmp_path, "find the red carpet",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    # The production C+OVF arm keeps the C launcher's once_per_object gate.  Set
    # the gate directly here because this CPU test uses spatial mode off.
    manager.history_admission_gate = HistoryAdmissionGate("once_per_object")
    manager.history_admission_gate.reset_episode(
        "scene-test", "episode-625", 0,
    )
    manager.history_admission_gate.begin_step(0)
    manager.history_admission_gate.admit([("chair-1", ["ev-chair"])], step=0)
    manager.history_admission_gate.confirm(["ev-chair"], step=0)
    before = manager.history_admission_gate.adopted_object_ids
    assert before == frozenset({"chair-1"})
    policy.act(_obs(), {})
    assert manager.history_admission_gate.adopted_object_ids == before
    assert _ovf(policy)["ovf_evidence_id"] not in (
        manager.history_admission_gate.adopted_object_ids
    )


def test_ovf_adds_one_navigation_memory_block_only(tmp_path: Path) -> None:
    policy, _, engine, _ = _make_policy(
        tmp_path, "find the red carpet",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    prompt = engine.samples[-1]["conversations"][0]["value"]
    assert prompt.count("[Navigation Memory]") == 1
    assert prompt.count("Current RGB:") == 1


# ---------------------------------------------------------------------------
# Token budget and final Prompt audit
# ---------------------------------------------------------------------------


def test_ovf_candidate_cannot_break_the_measured_token_budget(tmp_path: Path) -> None:
    engine = _TokenEngine(base_tokens=58)  # 64 - 58 - 4 - 1 = 1 available token
    policy, _, _, _ = _make_policy(
        tmp_path, "find the red carpet", engine=engine,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_candidate_formed"] is True
    assert ovf["ovf_actual_injection"] is False
    assert ovf["ovf_skip_reason"] == "candidate_not_in_final_prompt"
    assert policy.last_memory_text == ""
    assert engine.samples[-1]["conversations"][0]["value"] == _base_prompt(
        "find the red carpet"
    )


def test_actual_injection_requires_the_final_token_audit(tmp_path: Path) -> None:
    engine = _Engine(audit_visible=False)
    policy, _, _, _ = _make_policy(
        tmp_path, "find the red carpet", engine=engine,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    ovf = _ovf(policy)
    assert ovf["ovf_candidate_formed"] is True
    assert ovf["ovf_actual_injection"] is False
    assert ovf["ovf_skip_reason"] == "candidate_not_in_final_prompt"
    assert policy.last_memory_text


def test_ovf_builds_one_model_input_only(tmp_path: Path) -> None:
    engine = _Engine()
    policy, _, _, _ = _make_policy(
        tmp_path, "find the red carpet", engine=engine,
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    assert engine.generate_calls == 1
    assert len(engine.samples) == 1


def test_no_episode_or_instruction_is_hardcoded_in_the_algorithm() -> None:
    source = Path(
        "src/lightnav/memory/open_vocab_fallback.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("625", "1697", "573", "1250", "SALA"):
        assert forbidden not in source
    assert "if episode_id ==" not in source
    assert "if scene_id ==" not in source


def test_ovf_protocol_and_diagnostic_fields_are_explicit(tmp_path: Path) -> None:
    policy, _, _, _ = _make_policy(
        tmp_path, "find the red carpet",
        detections=[OpenVocabDetection("red carpet", "red carpet", 0.8, (2, 2, 6, 6))],
    )
    policy.act(_obs(), {})
    memory = MemoryConfig(
        enabled=True, strategy="hierarchical", extractor="yolo11",
        extractor_model_path="/tmp/yolo11n.pt",
        local_graph=LocalGraphConfig(enabled=True),
        spatial_l3=_c_spatial_l3(),
        prompt_mode="l1_original_only", ovf_enabled=True,
        ovf_model_path=_model_path(tmp_path), ovf_device="cpu",
    )
    protocol = build_prompt_protocol(memory)
    assert protocol["layer_activation"]["open_vocab_fallback"] == (
        "current_rgb_only_after_c_group_empty"
    )
    assert protocol["budget"]["open_vocab_fallback"]["device"] == "cpu"
    row = prompt_diagnostic_row(
        policy.last_memory_diagnostic, episode_id="ep", habitat_episode_id="625",
        scene_id="scene",
    )
    for field in OVF_FIELDS:
        assert field in row
    assert "ovf_candidate_formed" in row
    assert "ovf_c_group_context_present" in row
    assert "ovf_l3_skipped_reason" in row
    assert "ovf_query_details" in row
    assert "ovf_negated_queries" in row
    assert "ovf_unverified_text_constraints" in row
    assert "ovf_query_ambiguities" in row
    assert row["ovf_enabled"] is True
    assert row["ovf_triggered"] is True
    assert row["ovf_actual_injection"] is True
    assert row["ovf_candidate_text"].startswith("[Navigation Memory]")
    # A disabled arm reports the same stable fields without claiming OVF ran.
    defaults = ovf_diagnostic_fields({})
    assert defaults["ovf_enabled"] is False
    assert defaults["ovf_actual_injection"] is False


def test_probe_script_data_flow_with_a_mock_detector(tmp_path: Path) -> None:
    from lightnav.memory import open_vocab_fallback as ovf_module

    script_path = Path("scripts/probe_open_vocab_landmarks.py")
    spec = importlib.util.spec_from_file_location("probe_ovf", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    image_dir = tmp_path / "rgb"
    image_dir.mkdir()
    for index in range(2):
        Image.fromarray(
            np.full((8, 8, 3), index * 20, dtype=np.uint8)
        ).save(image_dir / f"step_{index:04d}.png")

    class _ProbeDetector:
        def __init__(self, config) -> None:
            self.config = config
            self.queries: tuple[str, ...] = ()

        def set_queries(self, queries) -> None:
            self.queries = tuple(queries)

        def detect(self, rgb, queries):
            return [ovf_module.OpenVocabDetection(
                "red carpet", "red carpet", 0.77,
                (1.0, 1.0, float(rgb.shape[1] - 1), float(rgb.shape[0] - 1)),
            )]

    module.YoloWorldDetector = _ProbeDetector
    output = tmp_path / "probe.jsonl"
    visualization = tmp_path / "viz"
    exit_code = module.main([
        "--image-dir", str(image_dir),
        "--instruction", "find the red carpet",
        "--model-path", _model_path(tmp_path),
        "--output-jsonl", str(output),
        "--visualize-dir", str(visualization),
    ])
    assert exit_code == 0
    rows = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["queries"] == ["red carpet", "carpet"]
    assert rows[0]["accepted_queries"][0]["query"] == "red carpet"
    assert rows[0]["negated_queries"] == []
    assert rows[0]["unverified_text_constraints"] == []
    assert rows[0]["ambiguous_queries"] == []
    assert rows[0]["detections"][0]["label"] == "red carpet"
    assert rows[0]["detections"][0]["confidence"] == pytest.approx(0.77)
    assert rows[0]["detections"][0]["ocr_text"] is None
    assert len(list(visualization.glob("*.png"))) == 2


# ---------------------------------------------------------------------------
# Ultralytics result adapter (fake model, no ultralytics import)
# ---------------------------------------------------------------------------


class _FakeWorldModel:
    task = "detect"

    def __init__(self) -> None:
        self.classes: list[str] | None = None
        self.names = {0: "red carpet", 1: "double doors"}

    def set_classes(self, classes) -> None:
        self.classes = list(classes)
        self.names = dict(enumerate(classes))

    def predict(self, source, device, conf, verbose, save):
        assert source.shape[2] == 3
        boxes = SimpleNamespace(
            cls=np.array([0.0]),
            conf=np.array([0.75]),
            xyxy=np.array([[1.0, 2.0, 5.0, 6.0]]),
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


def test_yolo_world_adapter_parses_real_result_shapes(tmp_path: Path) -> None:
    model = _FakeWorldModel()
    config = OpenVocabFallbackConfig(
        enabled=True, model_path=_model_path(tmp_path), every_n_steps=5,
    )
    detector = YoloWorldDetector(config, model_factory=lambda path: model)
    detections = detector.detect(
        np.zeros((8, 8, 3), dtype=np.uint8), ["red carpet", "double doors"],
    )
    assert model.classes == ["red carpet", "double doors"]
    assert len(detections) == 1
    assert detections[0].query == "red carpet"
    assert detections[0].label == "red carpet"
    assert detections[0].confidence == pytest.approx(0.75)
    assert detections[0].bbox_xyxy == (1.0, 2.0, 5.0, 6.0)
    # The RGB frame is flipped to the BGR view Ultralytics expects.
    assert detector.model_path.name == "yolov8s-worldv2.pt"
