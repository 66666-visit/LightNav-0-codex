"""Round 2 + 3: deterministic query compilation contracts.

The compiler is the only place that decides what may become a perception query.
These tests pin its refusal rules: no region, surface, attribute, negation,
closed-class word or uncertain noun may be promoted to an object query.
"""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

from lightnav.instruction import (
    LandmarkDecomposer,
    QueryCompiler,
    SchemaError,
    compile_queries,
    invalid_object_query_count,
)

INSTRUCTIONS = {
    "625": (
        "Wall through the room to the next set of doors. You will see a gray "
        'plaque saying "SALA XVI" on the floor to your left. If you don\'t, you '
        "went the wrong way. Turn around and go the correct way."
    ),
    "1697": (
        "Walk through the room without the red carpet and through the next "
        "door into the room where there is a red carpet path again. Turn right "
        "on the patha nd continue on the path and stop in the next doorway, "
        "next to a rectangular table covered in red cloth."
    ),
    "573": (
        "Walk past the refrigerator and out of the kitchen. Enter the second "
        "bedroom on the right. Stop near the foot of the bed with a gray "
        "comforter."
    ),
    "1250": (
        "Exit the dining room through the double doors on the far right. Stop "
        "outside the doors and wait."
    ),
}

EXPECTED_OBJECT_QUERIES = {
    "625": ["doors", "plaque"],
    "1697": ["door", "doorway", "table"],
    "573": ["refrigerator", "bed"],
    "1250": ["doors"],
}


def _compiled(episode: str):
    parse = LandmarkDecomposer().decompose(INSTRUCTIONS[episode])
    return parse, QueryCompiler().compile(parse)


class _Backend:
    name = "fake-compiler"

    def __init__(self, mentions):
        self._mentions = mentions

    def propose(self, instruction: str):
        return {"mentions": self._mentions}


@pytest.mark.parametrize("episode", sorted(INSTRUCTIONS))
def test_object_query_set_matches_the_gold_standard(episode: str) -> None:
    _, compiled = _compiled(episode)
    assert compiled.validate() == []
    heads = [task.query_text.casefold() for task in compiled.object_queries]
    assert heads == EXPECTED_OBJECT_QUERIES[episode]
    assert invalid_object_query_count(compiled) == 0


@pytest.mark.parametrize("episode", sorted(INSTRUCTIONS))
def test_every_query_is_source_grounded(episode: str) -> None:
    parse, compiled = _compiled(episode)
    raw = parse.raw_instruction
    for task in compiled.tasks:
        query_start, query_end = task.query_span
        if raw[query_start:query_end] != task.query_text:
            assert any(
                normalization.source_span == task.query_span
                and normalization.normalized_text == task.query_text
                for normalization in task.normalizations
            )
        source_start, source_end = task.source_span
        assert raw[source_start:source_end] == parse.landmark_by_id(
            task.landmark_ids[0]
        ).source_text
        for attribute in task.attributes:
            start, end = attribute.source_span
            assert source_start <= start < end <= source_end


def test_rooms_are_region_cues_not_object_queries() -> None:
    _, compiled = _compiled("573")
    region_texts = {task.query_text for task in compiled.region_cues}
    assert region_texts == {"kitchen", "second bedroom"}
    assert all(
        task.query_text not in region_texts for task in compiled.object_queries
    )
    _, compiled_1250 = _compiled("1250")
    assert [t.query_text for t in compiled_1250.region_cues] == ["dining room"]
    assert all(
        task.query_text != "dining room"
        for task in compiled_1250.object_queries
    )


def test_path_is_a_route_cue_not_an_object_query() -> None:
    _, compiled = _compiled("1697")
    assert [task.query_text for task in compiled.path_cues] == [
        "red carpet path"
    ]
    assert all(
        "path" not in task.query_text.casefold()
        for task in compiled.object_queries
    )


def test_ocr_text_is_reported_separately_from_queries() -> None:
    parse, compiled = _compiled("625")
    assert [ocr.text for ocr in parse.ocr_texts] == ["SALA XVI"]
    assert [ocr.text for ocr in compiled.ocr_texts] == ["SALA XVI"]
    assert all(
        "SALA XVI" not in task.query_text for task in compiled.tasks
    )


def test_negated_landmark_is_never_a_positive_query() -> None:
    parse, compiled = _compiled("1697")
    carpet = next(
        landmark for landmark in parse.ordered_landmarks
        if landmark.head_noun == "carpet"
    )
    assert carpet.polarity == "negative"
    assert all(
        carpet.landmark_id not in task.landmark_ids
        for task in compiled.object_queries
    )
    assert all(
        "carpet" not in task.query_text.casefold()
        for task in compiled.object_queries
    )
    assert [constraint.landmark_id for constraint in compiled.negative_constraints] == [
        carpet.landmark_id
    ]
    room = parse.landmark_by_id(
        compiled.negative_constraints[0].subject_id
    )
    assert room is not None and room.landmark_type == "region"


def test_attribute_entity_and_covering_are_rejected_as_queries() -> None:
    parse, compiled = _compiled("1697")
    cloth = next(
        landmark for landmark in parse.ordered_landmarks
        if landmark.head_noun == "cloth"
    )
    reasons = {
        candidate.landmark_id: candidate.reason
        for candidate in compiled.rejected_candidates
        if candidate.stage == "compiler"
    }
    assert reasons.get(cloth.landmark_id) == "attribute_of_host"

    parse_573, compiled_573 = _compiled("573")
    comforter = next(
        landmark for landmark in parse_573.ordered_landmarks
        if landmark.head_noun == "comforter"
    )
    reasons_573 = {
        candidate.landmark_id: candidate.reason
        for candidate in compiled_573.rejected_candidates
        if candidate.stage == "compiler"
    }
    assert reasons_573.get(comforter.landmark_id) == "attribute_of_host"
    assert all(
        "comforter" not in task.query_text.casefold()
        for task in compiled_573.object_queries
    )


def test_attributes_stay_separate_from_the_query_text() -> None:
    parse, compiled = _compiled("625")
    plaque = next(
        task for task in compiled.object_queries if task.query_text == "plaque"
    )
    assert plaque.attributes
    assert [(attribute.kind, attribute.text) for attribute in plaque.attributes] == [
        ("color", "gray")
    ]
    assert "gray" not in plaque.query_text
    table = next(
        task for task in _compiled("1697")[1].object_queries
        if task.query_text == "table"
    )
    assert [(attribute.kind, attribute.text) for attribute in table.attributes] == [
        ("appearance", "rectangular")
    ]


def test_spatial_relation_is_context_not_an_object_query() -> None:
    _, compiled = _compiled("625")
    plaque = next(
        task for task in compiled.object_queries if task.query_text == "plaque"
    )
    relation_types = {relation.relation_type for relation in plaque.relations}
    assert "locative" in relation_types
    assert "direction" in relation_types
    assert any(
        relation.relation_type == "locative"
        and relation.anchor_text == "floor"
        for relation in plaque.relations
    )
    assert all(
        task.query_text != "floor" for task in compiled.object_queries
    )


def test_covering_relation_context_reaches_the_table_task() -> None:
    _, compiled = _compiled("1697")
    table = next(
        task for task in compiled.object_queries if task.query_text == "table"
    )
    covered = next(
        relation for relation in table.relations
        if relation.relation_type == "covered_with"
    )
    assert covered.anchor_text == "red cloth"
    assert covered.anchor_span == (242, 251)


@pytest.mark.parametrize("episode", sorted(INSTRUCTIONS))
def test_every_rejection_has_a_reason_and_a_source(episode: str) -> None:
    parse, compiled = _compiled(episode)
    for candidate in compiled.rejected_candidates:
        assert candidate.reason
        if candidate.source_span is not None:
            start, end = candidate.source_span
            assert parse.raw_instruction[start:end] == candidate.text


def test_forbidden_words_never_reach_an_object_query() -> None:
    _, compiled = _compiled("625")
    forbidden = ("wall", "will see", "wrong way", "correct way", "floor")
    assert all(
        bad not in task.query_text.casefold()
        for bad in forbidden
        for task in compiled.object_queries
    )
    _, compiled_1697 = _compiled("1697")
    for bad in ("room where", "patha nd", "is", "far", "red cloth", "red carpet"):
        assert all(
            bad not in task.query_text.casefold()
            for task in compiled_1697.object_queries
        )


def test_repeated_target_is_one_detector_query() -> None:
    parse = LandmarkDecomposer().decompose(
        "Go to the couch, then continue to the couch and stop."
    )
    compiled = compile_queries(parse)
    couch_queries = [
        task for task in compiled.object_queries
        if task.query_text.casefold() == "couch"
    ]
    assert len(couch_queries) == 1
    assert len(couch_queries[0].landmark_ids) == 2


def test_uncertain_noun_is_not_forced_into_a_query() -> None:
    parse = LandmarkDecomposer().decompose("Walk to the frobnicator.")
    compiled = compile_queries(parse)
    assert compiled.object_queries == ()
    assert compiled.unresolved
    reasons = {candidate.reason for candidate in compiled.rejected_candidates}
    assert "uncertain_status" in reasons
    assert invalid_object_query_count(compiled) == 0


def test_backend_action_phrase_is_rejected() -> None:
    parse = LandmarkDecomposer(_Backend([{"text": "will see"}])).decompose(
        INSTRUCTIONS["625"]
    )
    compiled = compile_queries(parse)
    assert compiled.object_queries == ()
    reasons = {candidate.reason for candidate in compiled.rejected_candidates}
    assert "closed_class_word" in reasons


def test_backend_spatial_phrase_is_rejected() -> None:
    parse = LandmarkDecomposer(_Backend([{"text": "far right"}])).decompose(
        INSTRUCTIONS["1250"]
    )
    compiled = compile_queries(parse)
    assert compiled.object_queries == ()
    reasons = {candidate.reason for candidate in compiled.rejected_candidates}
    assert "spatial_relation_word" in reasons


def test_backend_room_where_stays_a_region_cue() -> None:
    parse = LandmarkDecomposer(
        _Backend([{"text": "room where", "head_noun": "room"}])
    ).decompose(INSTRUCTIONS["1697"])
    compiled = compile_queries(parse)
    assert all(
        "room where" not in task.query_text.casefold()
        for task in compiled.object_queries
    )
    assert any(
        task.task_type == "region_cue" for task in compiled.tasks
    )


def test_compiler_refuses_an_invalid_parse() -> None:
    parse = LandmarkDecomposer().decompose("Walk to the table.")
    broken = replace(
        parse.ordered_landmarks[0], source_text="not in the instruction"
    )
    bad = replace(parse, ordered_landmarks=(broken,))
    with pytest.raises(SchemaError):
        QueryCompiler().compile(bad)


def test_compiled_document_is_json_serializable() -> None:
    _, compiled = _compiled("1697")
    payload = json.loads(compiled.to_json())
    assert payload["raw_instruction"] == INSTRUCTIONS["1697"]
    assert payload["object_queries"]
    assert payload["negative_constraints"]
    assert payload["rejected_candidates"]


def test_new_modules_do_not_import_the_navigation_runtime() -> None:
    """File-level isolation from the C arm and from any model/network stack."""

    package = Path(__file__).resolve().parents[2] / "src" / "lightnav" / "instruction"
    forbidden_roots = {
        "lightnav.memory", "lightnav.habitat", "lightnav.inference",
        "lightnav.serving", "lightnav.cli", "torch", "transformers",
        "habitat_sim", "habitat", "openai", "requests", "urllib", "socket",
        "http", "zmq", "ultralytics", "open_clip", "cv2", "numpy",
    }
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                full = ".".join(name.split(".")[:2])
                assert root not in forbidden_roots, f"{path.name} imports {name}"
                assert full not in forbidden_roots, f"{path.name} imports {name}"
