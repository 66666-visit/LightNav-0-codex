"""Round 2 + 3: instruction decomposition on the real Episodes and adversarial text.

All tests are CPU-only.  They pin the four real failure instructions, the
pluggable backend contract, and the failure modes that motivated SGLD.
"""

from __future__ import annotations

import pytest

from lightnav.instruction import (
    CallableBackend,
    InstructionParseCache,
    LandmarkDecomposer,
    parse_backend_json,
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


def _parse(episode: str):
    return LandmarkDecomposer().decompose(INSTRUCTIONS[episode])


class _Backend:
    name = "fake"

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def propose(self, instruction: str):
        self.calls += 1
        return self.output


class _BrokenBackend:
    name = "broken"

    def propose(self, instruction: str):
        raise RuntimeError("model exploded")


@pytest.mark.parametrize("episode", sorted(INSTRUCTIONS))
def test_four_episodes_are_schema_valid_and_span_grounded(episode: str) -> None:
    parsed = _parse(episode)
    assert parsed.validate() == []
    assert parsed.raw_instruction == INSTRUCTIONS[episode]
    for landmark in parsed.ordered_landmarks:
        start, end = landmark.source_span
        assert parsed.raw_instruction[start:end] == landmark.source_text
        head_start, head_end = landmark.head_span
        assert parsed.raw_instruction[head_start:head_end].casefold() == (
            landmark.head_noun.casefold()
        )


def test_wall_is_not_a_landmark() -> None:
    parsed = _parse("625")
    heads = {landmark.head_noun.casefold() for landmark in parsed.ordered_landmarks}
    assert "wall" not in heads
    assert all("wall" not in lm.source_text.casefold() for lm in parsed.ordered_landmarks)
    rejected = {candidate.text.casefold(): candidate.reason for candidate in parsed.rejected_candidates}
    assert rejected.get("wall") == "asr_motion_word"
    assert any(
        normalization.raw_text == "Wall"
        and normalization.normalized_text == "walk"
        for normalization in parsed.normalizations
    )


def test_will_see_wrong_way_and_correct_way_are_never_landmarks() -> None:
    parsed = _parse("625")
    texts = {landmark.source_text.casefold() for landmark in parsed.ordered_landmarks}
    for forbidden in ("will see", "wrong way", "correct way"):
        assert forbidden not in texts
    reasons = {candidate.text.casefold(): candidate.reason for candidate in parsed.rejected_candidates}
    assert reasons["wrong way"] == "direction_correction_phrase"
    assert reasons["correct way"] == "direction_correction_phrase"


def test_room_where_and_is_and_far_are_not_landmarks() -> None:
    parsed = _parse("1697")
    heads = {landmark.head_noun.casefold() for landmark in parsed.ordered_landmarks}
    texts = {landmark.source_text.casefold() for landmark in parsed.ordered_landmarks}
    assert "is" not in heads
    assert "far" not in heads
    assert "room where" not in texts
    for landmark in parsed.ordered_landmarks:
        assert landmark.head_noun.casefold() not in {"is", "far"}


def test_patha_nd_is_repaired_without_a_synthetic_landmark() -> None:
    parsed = _parse("1697")
    assert all("patha" not in lm.source_text.casefold() for lm in parsed.ordered_landmarks)
    repair = [
        normalization for normalization in parsed.normalizations
        if normalization.raw_text == "patha nd"
    ]
    assert len(repair) == 1
    assert repair[0].normalized_text == "path and"
    assert repair[0].reason == "glued_connectives_split"
    assert repair[0].source_span == (143, 151)
    path = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "path")
    assert path.source_text == "red carpet path"
    assert path.source_span == (102, 117)
    assert [mention.source_span for mention in path.mentions] == [
        (143, 147), (168, 172),
    ]


def test_ocr_text_is_independent_and_not_a_landmark() -> None:
    parsed = _parse("625")
    assert [ocr.text for ocr in parsed.ocr_texts] == ["SALA XVI"]
    assert parsed.ocr_texts[0].source_span == (83, 91)
    assert all(
        "SALA" not in landmark.source_text
        for landmark in parsed.ordered_landmarks
    )


def test_gray_plaque_attribute_and_spatial_relations() -> None:
    parsed = _parse("625")
    plaque = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "plaque")
    assert any(
        attribute.kind == "color" and attribute.text == "gray"
        for attribute in plaque.attributes
    )
    relations = {(relation.relation_type, relation.preposition) for relation in parsed.relations}
    assert ("locative", "on") in relations
    assert ("direction", "to") in relations
    assert any(
        relation.relation_type == "direction" and relation.value == "left"
        for relation in parsed.relations
    )


def test_conditional_correction_keeps_its_antecedent_and_actions() -> None:
    parsed = _parse("625")
    correction = next(
        constraint for constraint in parsed.constraints
        if constraint.kind == "conditional_correction"
    )
    plaque = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "plaque")
    assert correction.subject_id == plaque.landmark_id
    assert correction.condition_text.startswith("If you don't")
    assert correction.status == "inferred_anaphora"
    actions = " ".join(action.text.casefold() for action in correction.actions)
    assert "turn around" in actions
    assert any("go" in action.text.casefold() for action in correction.actions)


def test_negative_red_carpet_is_a_constraint_not_a_target() -> None:
    parsed = _parse("1697")
    carpet = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "carpet")
    assert carpet.polarity == "negative"
    assert carpet.role == "constraint"
    constraint = next(
        constraint for constraint in parsed.constraints
        if constraint.kind == "negative_condition"
    )
    room = parsed.landmark_by_id(constraint.subject_id)
    assert room is not None and room.landmark_type == "region"


def test_table_attribute_and_covering_relation() -> None:
    parsed = _parse("1697")
    table = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "table")
    cloth = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "cloth")
    assert any(
        attribute.kind == "appearance" and attribute.text == "rectangular"
        for attribute in table.attributes
    )
    assert cloth.landmark_type == "attribute_entity"
    covering = next(
        relation for relation in parsed.relations
        if relation.relation_type == "covered_with"
    )
    assert covering.subject_id == table.landmark_id
    assert covering.object_id == cloth.landmark_id


def test_comforter_is_an_attribute_of_the_bed() -> None:
    parsed = _parse("573")
    bed = next(lm for lm in parsed.ordered_landmarks if lm.head_noun == "bed")
    comforter = next(
        lm for lm in parsed.ordered_landmarks if lm.head_noun == "comforter"
    )
    assert comforter.landmark_type == "attribute_entity"
    assert comforter.role == "attribute"
    relation = next(
        relation for relation in parsed.relations
        if relation.object_id == comforter.landmark_id
    )
    assert relation.relation_type == "has_component"
    assert relation.subject_id == bed.landmark_id


def test_foot_of_bed_is_a_relation_value_not_an_object() -> None:
    parsed = _parse("573")
    proximity = next(
        relation for relation in parsed.relations
        if relation.relation_type == "proximity"
    )
    assert proximity.value == "foot"
    assert proximity.preposition == "near"
    assert all(lm.head_noun != "foot" for lm in parsed.ordered_landmarks)


def test_sequence_order_matches_the_instruction() -> None:
    parsed = _parse("573")
    target_heads = [
        lm.head_noun for lm in parsed.ordered_landmarks
        if lm.landmark_type in {"object", "region"}
    ]
    assert target_heads == ["refrigerator", "kitchen", "bedroom", "bed"]
    assert [lm.sequence_index for lm in parsed.ordered_landmarks] == list(
        range(1, len(parsed.ordered_landmarks) + 1)
    )


def test_stop_conditions_target_the_right_landmark() -> None:
    expected = {"573": "bed", "1250": "doors", "1697": "doorway"}
    for episode, head in expected.items():
        parsed = _parse(episode)
        assert parsed.stop_condition.present is True
        target = parsed.landmark_by_id(parsed.stop_condition.target_id)
        assert target is not None and target.head_noun == head
        assert parsed.stop_condition.source_text
        assert parsed.raw_instruction[
            parsed.stop_condition.source_span[0]:
            parsed.stop_condition.source_span[1]
        ] == parsed.stop_condition.source_text
    assert _parse("625").stop_condition.present is False


def test_coreference_keeps_one_entity_for_a_repeated_mention() -> None:
    parsed = _parse("1250")
    doors = [lm for lm in parsed.ordered_landmarks if lm.head_noun == "doors"]
    assert len(doors) == 1
    assert [mention.text for mention in doors[0].mentions] == ["doors"]
    assert doors[0].mentions[0].source_span == (81, 86)


@pytest.mark.parametrize("episode", sorted(INSTRUCTIONS))
def test_decomposer_never_changes_the_instruction(episode: str) -> None:
    parsed = _parse(episode)
    assert parsed.raw_instruction == INSTRUCTIONS[episode]
    assert len(parsed.segments) >= 1
    for segment in parsed.segments:
        assert parsed.raw_instruction[
            segment.source_span[0]:segment.source_span[1]
        ] == segment.text


def test_fake_backend_json_with_code_fence_is_accepted() -> None:
    backend = _Backend(
        '```json\n{"mentions": [{"text": "table", "landmark_type": "object"}]}\n```'
    )
    parsed = LandmarkDecomposer(backend).decompose("Walk to the wooden table.")
    assert [lm.source_text for lm in parsed.ordered_landmarks] == ["table"]
    assert backend.calls == 1


def test_backend_phrase_without_source_never_becomes_a_landmark() -> None:
    backend = _Backend({"mentions": [{"text": "purple elephant"}]})
    parsed = LandmarkDecomposer(backend).decompose("Walk to the wooden table.")
    assert all(
        landmark.head_noun != "elephant" for landmark in parsed.ordered_landmarks
    )
    rejected = [
        candidate for candidate in parsed.rejected_candidates
        if candidate.text == "purple elephant"
    ]
    assert len(rejected) == 1
    assert rejected[0].source_span is None
    assert rejected[0].reason == "backend_span_not_found"
    assert parsed.validate() == []


def test_backend_partial_answer_is_not_silently_augmented() -> None:
    backend = _Backend({"mentions": [{"text": "table"}]})
    parsed = LandmarkDecomposer(backend).decompose(
        "Walk past the refrigerator and stop at the table."
    )
    assert [lm.source_text for lm in parsed.ordered_landmarks] == ["table"]


def test_backend_failure_falls_back_safely() -> None:
    parsed = LandmarkDecomposer(_BrokenBackend()).decompose(
        "Walk past the refrigerator and stop at the table."
    )
    assert parsed.backend == "rule_based_fallback"
    assert {lm.head_noun for lm in parsed.ordered_landmarks} == {
        "refrigerator", "table",
    }
    assert any("backend_failed_fallback" in warning for warning in parsed.warnings)


def test_invalid_backend_type_becomes_uncertain() -> None:
    backend = _Backend({"mentions": [
        {"text": "table"},
        {"text": "chair", "landmark_type": "spaceship"},
    ]})
    parsed = LandmarkDecomposer(backend).decompose(
        "Walk to the wooden table and the red chair."
    )
    statuses = {
        landmark.head_noun: landmark.status
        for landmark in parsed.ordered_landmarks
    }
    assert statuses["table"] == "confirmed"
    assert statuses["chair"] == "uncertain"


def test_instruction_parse_cache_calls_the_backend_once() -> None:
    backend = _Backend({"mentions": [{"text": "table"}]})
    cache = InstructionParseCache(LandmarkDecomposer(backend))
    first = cache.parse("Walk to the table.")
    second = cache.parse("Walk to the table.")
    assert first is second
    assert backend.calls == 1
    assert cache.misses == 1 and cache.hits == 1


def test_spelling_repair_keeps_the_original_span() -> None:
    parsed = LandmarkDecomposer().decompose("Walk past the refridgerator.")
    landmark = parsed.ordered_landmarks[0]
    assert landmark.source_text == "refridgerator"
    assert landmark.normalized_phrase == "refrigerator"
    assert landmark.head_noun == "refrigerator"
    assert landmark.normalizations[0].raw_text == "refridgerator"
    assert landmark.normalizations[0].normalized_text == "refrigerator"


def test_unknown_noun_stays_uncertain() -> None:
    parsed = LandmarkDecomposer().decompose("Walk to the frobnicator.")
    assert parsed.ordered_landmarks
    assert parsed.ordered_landmarks[0].status == "uncertain"
    assert parsed.ordered_landmarks[0].landmark_type == "unknown"


def test_no_clear_target_yields_no_object_landmark() -> None:
    parsed = LandmarkDecomposer().decompose("Enter the room.")
    assert [lm.landmark_type for lm in parsed.ordered_landmarks] == ["region"]
    assert not [
        lm for lm in parsed.ordered_landmarks if lm.landmark_type == "object"
    ]


def test_action_only_sentence_yields_no_landmark() -> None:
    parsed = LandmarkDecomposer().decompose("Turn around and go the correct way.")
    assert parsed.ordered_landmarks == ()
    reasons = {candidate.reason for candidate in parsed.rejected_candidates}
    assert "direction_correction_phrase" in reasons


def test_same_object_negative_and_positive_are_kept_apart() -> None:
    parsed = LandmarkDecomposer().decompose(
        "Walk through the room without the red rug and stop on the red rug."
    )
    rugs = [lm for lm in parsed.ordered_landmarks if lm.head_noun == "rug"]
    assert len(rugs) == 2
    assert {rug.polarity for rug in rugs} == {"negative", "positive"}


def test_colour_attribute_is_bound_to_the_right_object() -> None:
    parsed = LandmarkDecomposer().decompose(
        "Pass the red chair and stop next to the blue table."
    )
    by_head = {
        landmark.head_noun: landmark for landmark in parsed.ordered_landmarks
    }
    assert [a.text for a in by_head["chair"].attributes] == ["red"]
    assert [a.text for a in by_head["table"].attributes] == ["blue"]


def test_multiple_spatial_relations_are_preserved() -> None:
    parsed = LandmarkDecomposer().decompose(
        "Stop on the mat next to the double doors in the hallway."
    )
    prepositions = {relation.preposition for relation in parsed.relations}
    assert {"on", "next to", "in"} <= prepositions
    assert all(
        relation.preposition not in {"left", "right", "far"}
        for relation in parsed.relations
    )


def test_empty_instruction_is_a_valid_empty_parse() -> None:
    parsed = LandmarkDecomposer().decompose("   ")
    assert parsed.ordered_landmarks == ()
    assert parsed.warnings == ("empty_instruction",)
    assert parsed.validate() == []


def test_non_string_instruction_is_rejected() -> None:
    with pytest.raises(TypeError):
        LandmarkDecomposer().decompose(None)  # type: ignore[arg-type]


def test_parse_backend_json_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_backend_json("no json here")
    with pytest.raises(ValueError):
        parse_backend_json("")


def test_callable_backend_adapter_accepts_a_mapping() -> None:
    backend = CallableBackend(
        lambda text: {"mentions": [{"text": "table"}]},
        name="callable-test",
    )
    parsed = LandmarkDecomposer(backend).decompose("Walk to the table.")
    assert parsed.backend == "callable-test"
    assert [lm.source_text for lm in parsed.ordered_landmarks] == ["table"]


def test_region_spelling_repair_stays_a_region_cue() -> None:
    from lightnav.instruction import compile_queries

    parsed = LandmarkDecomposer().decompose("Walk into the bedrom.")
    landmark = parsed.ordered_landmarks[0]
    assert landmark.source_text == "bedrom"
    assert landmark.normalized_phrase == "bedroom"
    assert landmark.landmark_type == "region"
    assert landmark.normalizations
    compiled = compile_queries(parsed)
    assert [task.task_type for task in compiled.tasks] == ["region_cue"]
    assert compiled.tasks[0].query_text == "bedroom"
    assert compiled.tasks[0].query_span == (14, 20)
    assert compiled.validate() == []


def test_backend_cannot_retype_a_known_object_as_a_region() -> None:
    backend = _Backend({"mentions": [{"text": "table", "landmark_type": "region"}]})
    parsed = LandmarkDecomposer(backend).decompose("Walk to the table.")
    assert parsed.ordered_landmarks[0].landmark_type == "object"


def test_trailing_stop_targets_an_object_not_its_attribute() -> None:
    parsed = LandmarkDecomposer().decompose(
        "Walk to the bed with a gray comforter and stop."
    )
    target = parsed.landmark_by_id(parsed.stop_condition.target_id)
    assert target is not None
    assert target.head_noun == "bed"
    assert target.role == "stop_target"
    comforter = next(
        lm for lm in parsed.ordered_landmarks if lm.head_noun == "comforter"
    )
    assert comforter.role == "attribute"


def test_quoted_ocr_text_cannot_create_a_relation() -> None:
    parsed = LandmarkDecomposer().decompose(
        'Walk to the door with a sign saying "LEFT OF ROOM".'
    )
    assert [ocr.text for ocr in parsed.ocr_texts] == ["LEFT OF ROOM"]
    assert all(
        relation.relation_type != "direction" for relation in parsed.relations
    )
