"""Round 1: schema, source-span and JSON contracts for SGLD.

No GPU, no model, no Habitat: these tests construct and mutate parse documents
directly and prove that an unverifiable text slice cannot survive validation.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from lightnav.instruction import (
    InstructionParse,
    LandmarkDecomposer,
    RejectedCandidate,
    SchemaError,
    validate_parse,
)

INSTRUCTION = (
    "Walk past the red chair and stop near the wooden table with a gray cloth."
)


def _parse() -> InstructionParse:
    parsed = LandmarkDecomposer().decompose(INSTRUCTION)
    assert parsed.validate() == []
    return parsed


def test_json_roundtrip_preserves_every_field() -> None:
    parsed = _parse()
    payload = parsed.to_json()
    reloaded = InstructionParse.from_json(payload)
    assert reloaded.to_dict() == parsed.to_dict()
    assert reloaded.raw_instruction == INSTRUCTION
    assert reloaded.schema_version == parsed.schema_version


def test_raw_instruction_is_never_modified() -> None:
    parsed = _parse()
    assert parsed.to_dict()["raw_instruction"] == INSTRUCTION
    assert InstructionParse.from_json(parsed.to_json()).raw_instruction == INSTRUCTION


def test_every_landmark_and_attribute_span_is_exact() -> None:
    parsed = _parse()
    assert parsed.ordered_landmarks
    for landmark in parsed.ordered_landmarks:
        start, end = landmark.source_span
        assert parsed.raw_instruction[start:end] == landmark.source_text
        for attribute in landmark.attributes:
            a_start, a_end = attribute.source_span
            assert parsed.raw_instruction[a_start:a_end] == attribute.text
            assert start <= a_start < a_end <= end


def test_source_span_mismatch_is_rejected() -> None:
    parsed = _parse()
    landmark = parsed.ordered_landmarks[0]
    broken = replace(landmark, source_text="unrelated phrase")
    bad = replace(parsed, ordered_landmarks=(broken,))
    issues = validate_parse(bad)
    assert any("source_span" in issue for issue in issues)
    with pytest.raises(SchemaError):
        InstructionParse.from_dict(bad.to_dict())


def test_attribute_span_outside_landmark_is_rejected() -> None:
    parsed = _parse()
    landmark = next(lm for lm in parsed.ordered_landmarks if lm.attributes)
    attribute = replace(landmark.attributes[0], source_span=(0, 1))
    broken = replace(landmark, attributes=(attribute,))
    bad = replace(parsed, ordered_landmarks=(broken,))
    assert any("inside the landmark span" in issue for issue in validate_parse(bad))


def test_sequence_index_and_order_are_enforced() -> None:
    parsed = _parse()
    assert len(parsed.ordered_landmarks) >= 2
    reordered = tuple(reversed(parsed.ordered_landmarks))
    bad = replace(parsed, ordered_landmarks=reordered)
    assert any("sorted by source span" in issue for issue in validate_parse(bad))
    first = replace(parsed.ordered_landmarks[0], sequence_index=9)
    bad_index = replace(
        parsed,
        ordered_landmarks=(first,) + parsed.ordered_landmarks[1:],
    )
    assert any("sequence_index" in issue for issue in validate_parse(bad_index))


def test_invalid_enum_values_are_rejected() -> None:
    parsed = _parse()
    landmark = parsed.ordered_landmarks[0]
    bad_polarity = replace(parsed, ordered_landmarks=(
        replace(landmark, polarity="neutral"),
    ) + parsed.ordered_landmarks[1:])
    assert any("polarity" in issue for issue in validate_parse(bad_polarity))
    bad_status = replace(parsed, ordered_landmarks=(
        replace(landmark, status="guessed"),
    ) + parsed.ordered_landmarks[1:])
    assert any("status" in issue for issue in validate_parse(bad_status))


def test_normalized_phrase_requires_a_reasoned_record() -> None:
    parsed = _parse()
    landmark = parsed.ordered_landmarks[0]
    normalized = replace(landmark, normalized_phrase="something else")
    bad = replace(parsed, ordered_landmarks=(
        normalized,
    ) + parsed.ordered_landmarks[1:])
    assert any("normalization" in issue for issue in validate_parse(bad))
    spaced = "Walk to the windw."
    corrected = LandmarkDecomposer().decompose(spaced).ordered_landmarks[0]
    assert corrected.normalized_phrase == "window"
    assert corrected.source_text == "windw"
    assert corrected.normalizations
    assert not validate_parse(
        InstructionParse.from_json(
            LandmarkDecomposer().decompose(spaced).to_json()
        )
    )


def test_unsourced_rejection_is_only_allowed_for_a_backend_phrase() -> None:
    parsed = _parse()
    unsourced = RejectedCandidate(
        text="purple elephant",
        source_span=None,
        reason="backend_span_not_found",
        stage="backend",
    )
    assert not validate_parse(replace(
        parsed, rejected_candidates=parsed.rejected_candidates + (unsourced,),
    ))
    undocumented = replace(unsourced, stage="compiler", reason="unknown_type")
    assert validate_parse(replace(
        parsed, rejected_candidates=parsed.rejected_candidates + (undocumented,),
    ))


def test_rejected_candidate_span_must_match_its_text() -> None:
    parsed = _parse()
    bad = RejectedCandidate(
        text="chair",
        source_span=(0, 5),
        reason="surface_relation_anchor",
    )
    issues = validate_parse(replace(
        parsed, rejected_candidates=(bad,),
    ))
    assert any("source_span" in issue for issue in issues)


def test_invalid_json_raises_schema_error() -> None:
    with pytest.raises(SchemaError):
        InstructionParse.from_json("{not json")
    with pytest.raises(SchemaError):
        InstructionParse.from_dict({"raw_instruction": 3})


def test_missing_head_normalization_is_rejected() -> None:
    parsed = LandmarkDecomposer().decompose("Walk to the windw.")
    landmark = parsed.ordered_landmarks[0]
    stripped = replace(landmark, normalizations=())
    bad = replace(parsed, ordered_landmarks=(stripped,))
    assert any("head_span" in issue for issue in validate_parse(bad))


def test_parse_json_is_plain_serializable() -> None:
    parsed = _parse()
    payload = json.loads(parsed.to_json())
    assert payload["raw_instruction"] == INSTRUCTION
    assert isinstance(payload["ordered_landmarks"], list)
    assert payload["stop_condition"]["present"] is True
