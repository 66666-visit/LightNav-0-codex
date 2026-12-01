"""Structured schema for Span-Grounded Landmark Decomposition (SGLD).

The schema is deliberately self-contained and dependency free.  Its single hard
invariant is that the original instruction is never rewritten: every piece of
text stored here is an exact slice of ``raw_instruction`` identified by a
``(start, end)`` character span.  Validation re-slices the raw string, so a
landmark, attribute, relation or constraint whose text does not reproduce its
span cannot be constructed from JSON.

This module is an *offline* analysis layer.  It imports nothing from the
navigation runtime, never talks to a model or a network, and is not injected
into the LightNav prompt or action path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "sgld-1.0"

Span = tuple[int, int]
Intervals = Sequence[Span]

LANDMARK_TYPES: frozenset[str] = frozenset({
    "object",
    "region",
    "path",
    "surface",
    "attribute_entity",
    "ocr_text",
    "unknown",
})
LANDMARK_ROLES: frozenset[str] = frozenset({
    "target",
    "source",
    "passage",
    "reference",
    "verification",
    "stop_target",
    "constraint",
    "attribute",
})
LANDMARK_STATUSES: frozenset[str] = frozenset({
    "confirmed",
    "uncertain",
    "rejected",
})
POLARITIES: frozenset[str] = frozenset({"positive", "negative"})
RELATION_TYPES: frozenset[str] = frozenset({
    "locative",
    "source",
    "passage",
    "destination",
    "direction",
    "proximity",
    "containment",
    "has_component",
    "covered_with",
    "negative_condition",
})
CONSTRAINT_KINDS: frozenset[str] = frozenset({
    "negative_condition",
    "conditional_correction",
})
SEGMENT_KINDS: frozenset[str] = frozenset({"sentence"})


class SchemaError(ValueError):
    """Raised when a parse document violates the SGLD schema."""


def _as_span(value: Any, field_name: str) -> Span:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        start, end = value
        if isinstance(start, int) and isinstance(end, int):
            return (start, end)
    raise SchemaError(f"{field_name} must be a [start, end] pair of integers")


def _as_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"{field_name} must be a string")
    return value


def _as_tuple(value: Any, field_name: str) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise SchemaError(f"{field_name} must be a sequence")
    return tuple(value)


def _check_span(
    raw: str, span: Span, expected_text: str, field_name: str,
) -> str | None:
    start, end = span
    if start < 0 or end <= start or end > len(raw):
        return f"{field_name} span {span} is out of bounds for {len(raw)} chars"
    if raw[start:end] != expected_text:
        return (
            f"{field_name} span {span} resolves to {raw[start:end]!r}, "
            f"not {expected_text!r}"
        )
    return None


@dataclass(frozen=True)
class Attribute:
    """One attribute, always bound to its own exact source span."""

    text: str
    kind: str
    source_span: Span

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "kind": self.kind,
            "source_span": list(self.source_span),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Attribute:
        return cls(
            text=_as_str(data.get("text"), "attribute.text"),
            kind=_as_str(data.get("kind"), "attribute.kind"),
            source_span=_as_span(data.get("source_span"), "attribute.source_span"),
        )


@dataclass(frozen=True)
class Mention:
    """A repeated surface mention of an already-recorded landmark."""

    text: str
    source_span: Span

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "source_span": list(self.source_span)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Mention:
        return cls(
            text=_as_str(data.get("text"), "mention.text"),
            source_span=_as_span(data.get("source_span"), "mention.source_span"),
        )


@dataclass(frozen=True)
class Normalization:
    """A recorded spelling/segmentation correction.

    The correction lives only in ``normalized_text``; ``source_span`` and
    ``raw_text`` keep the untouched original wording.
    """

    source_span: Span
    raw_text: str
    normalized_text: str
    reason: str
    stage: str = "decomposer"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_span": list(self.source_span),
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "reason": self.reason,
            "stage": self.stage,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Normalization:
        return cls(
            source_span=_as_span(data.get("source_span"), "normalization.source_span"),
            raw_text=_as_str(data.get("raw_text"), "normalization.raw_text"),
            normalized_text=_as_str(
                data.get("normalized_text"), "normalization.normalized_text"
            ),
            reason=_as_str(data.get("reason"), "normalization.reason"),
            stage=_as_str(data.get("stage", "decomposer"), "normalization.stage"),
        )


@dataclass(frozen=True)
class EntityRef:
    """A relation endpoint that is deliberately not a landmark.

    Surfaces (``on the floor``) and covering materials (``red cloth``) keep an
    explicit source span so a relation is traceable without promoting them to
    an object query.
    """

    text: str
    entity_type: str
    source_span: Span
    head_noun: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "source_span": list(self.source_span),
            "head_noun": self.head_noun,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EntityRef:
        return cls(
            text=_as_str(data.get("text"), "entity.text"),
            entity_type=_as_str(data.get("entity_type"), "entity.entity_type"),
            source_span=_as_span(data.get("source_span"), "entity.source_span"),
            head_noun=_as_str(data.get("head_noun"), "entity.head_noun"),
        )


@dataclass(frozen=True)
class Relation:
    """A spatial/structural relation between two identified entities."""

    relation_id: str
    relation_type: str
    source_span: Span
    source_text: str
    preposition: str
    subject_id: str | None = None
    object_id: str | None = None
    subject_entity: EntityRef | None = None
    object_entity: EntityRef | None = None
    value: str | None = None
    status: str = "confirmed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "relation_type": self.relation_type,
            "source_span": list(self.source_span),
            "source_text": self.source_text,
            "preposition": self.preposition,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "subject_entity": (
                self.subject_entity.to_dict() if self.subject_entity else None
            ),
            "object_entity": (
                self.object_entity.to_dict() if self.object_entity else None
            ),
            "value": self.value,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Relation:
        subject_entity = data.get("subject_entity")
        object_entity = data.get("object_entity")
        return cls(
            relation_id=_as_str(data.get("relation_id"), "relation.relation_id"),
            relation_type=_as_str(
                data.get("relation_type"), "relation.relation_type"
            ),
            source_span=_as_span(data.get("source_span"), "relation.source_span"),
            source_text=_as_str(data.get("source_text"), "relation.source_text"),
            preposition=_as_str(data.get("preposition"), "relation.preposition"),
            subject_id=data.get("subject_id"),
            object_id=data.get("object_id"),
            subject_entity=(
                EntityRef.from_dict(subject_entity)
                if isinstance(subject_entity, Mapping) else None
            ),
            object_entity=(
                EntityRef.from_dict(object_entity)
                if isinstance(object_entity, Mapping) else None
            ),
            value=data.get("value"),
            status=_as_str(data.get("status", "confirmed"), "relation.status"),
        )


@dataclass(frozen=True)
class Action:
    """A verbatim action phrase attached to a constraint or stop condition."""

    text: str
    source_span: Span

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "source_span": list(self.source_span)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Action:
        return cls(
            text=_as_str(data.get("text"), "action.text"),
            source_span=_as_span(data.get("source_span"), "action.source_span"),
        )


@dataclass(frozen=True)
class Constraint:
    constraint_id: str
    kind: str
    source_span: Span
    source_text: str
    subject_id: str | None = None
    target_id: str | None = None
    condition_span: Span | None = None
    condition_text: str | None = None
    consequence_span: Span | None = None
    consequence_text: str | None = None
    correction_span: Span | None = None
    correction_text: str | None = None
    actions: tuple[Action, ...] = ()
    status: str = "confirmed"
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind,
            "source_span": list(self.source_span),
            "source_text": self.source_text,
            "subject_id": self.subject_id,
            "target_id": self.target_id,
            "condition_span": (
                list(self.condition_span) if self.condition_span else None
            ),
            "condition_text": self.condition_text,
            "consequence_span": (
                list(self.consequence_span) if self.consequence_span else None
            ),
            "consequence_text": self.consequence_text,
            "correction_span": (
                list(self.correction_span) if self.correction_span else None
            ),
            "correction_text": self.correction_text,
            "actions": [action.to_dict() for action in self.actions],
            "status": self.status,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Constraint:
        condition_span = data.get("condition_span")
        consequence_span = data.get("consequence_span")
        correction_span = data.get("correction_span")
        return cls(
            constraint_id=_as_str(
                data.get("constraint_id"), "constraint.constraint_id"
            ),
            kind=_as_str(data.get("kind"), "constraint.kind"),
            source_span=_as_span(
                data.get("source_span"), "constraint.source_span"
            ),
            source_text=_as_str(data.get("source_text"), "constraint.source_text"),
            subject_id=data.get("subject_id"),
            target_id=data.get("target_id"),
            condition_span=(
                _as_span(condition_span, "constraint.condition_span")
                if condition_span is not None else None
            ),
            condition_text=data.get("condition_text"),
            consequence_span=(
                _as_span(consequence_span, "constraint.consequence_span")
                if consequence_span is not None else None
            ),
            consequence_text=data.get("consequence_text"),
            correction_span=(
                _as_span(correction_span, "constraint.correction_span")
                if correction_span is not None else None
            ),
            correction_text=data.get("correction_text"),
            actions=tuple(
                Action.from_dict(item)
                for item in _as_tuple(data.get("actions"), "constraint.actions")
            ),
            status=_as_str(data.get("status", "confirmed"), "constraint.status"),
            notes=tuple(
                _as_str(item, "constraint.notes[]")
                for item in _as_tuple(data.get("notes"), "constraint.notes")
            ),
        )


@dataclass(frozen=True)
class Segment:
    segment_id: str
    source_span: Span
    text: str
    kind: str = "sentence"
    has_stop: bool = False
    has_constraint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "source_span": list(self.source_span),
            "text": self.text,
            "kind": self.kind,
            "has_stop": self.has_stop,
            "has_constraint": self.has_constraint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Segment:
        return cls(
            segment_id=_as_str(data.get("segment_id"), "segment.segment_id"),
            source_span=_as_span(data.get("source_span"), "segment.source_span"),
            text=_as_str(data.get("text"), "segment.text"),
            kind=_as_str(data.get("kind", "sentence"), "segment.kind"),
            has_stop=bool(data.get("has_stop", False)),
            has_constraint=bool(data.get("has_constraint", False)),
        )


@dataclass(frozen=True)
class StopCondition:
    present: bool
    source_span: Span | None = None
    source_text: str | None = None
    target_id: str | None = None
    relation_ids: tuple[str, ...] = ()
    actions: tuple[Action, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "source_span": (
                list(self.source_span) if self.source_span else None
            ),
            "source_text": self.source_text,
            "target_id": self.target_id,
            "relation_ids": list(self.relation_ids),
            "actions": [action.to_dict() for action in self.actions],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StopCondition:
        source_span = data.get("source_span")
        return cls(
            present=bool(data.get("present", False)),
            source_span=(
                _as_span(source_span, "stop_condition.source_span")
                if source_span is not None else None
            ),
            source_text=data.get("source_text"),
            target_id=data.get("target_id"),
            relation_ids=tuple(
                _as_str(item, "stop_condition.relation_ids[]")
                for item in _as_tuple(
                    data.get("relation_ids"), "stop_condition.relation_ids"
                )
            ),
            actions=tuple(
                Action.from_dict(item)
                for item in _as_tuple(
                    data.get("actions"), "stop_condition.actions"
                )
            ),
            notes=tuple(
                _as_str(item, "stop_condition.notes[]")
                for item in _as_tuple(data.get("notes"), "stop_condition.notes")
            ),
        )


@dataclass(frozen=True)
class RejectedCandidate:
    text: str
    source_span: Span | None
    reason: str
    detail: str = ""
    stage: str = "decomposer"
    landmark_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_span": (
                list(self.source_span) if self.source_span is not None else None
            ),
            "reason": self.reason,
            "detail": self.detail,
            "stage": self.stage,
            "landmark_id": self.landmark_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RejectedCandidate:
        return cls(
            text=_as_str(data.get("text"), "rejected.text"),
            source_span=(
                _as_span(data.get("source_span"), "rejected.source_span")
                if data.get("source_span") is not None else None
            ),
            reason=_as_str(data.get("reason"), "rejected.reason"),
            detail=_as_str(data.get("detail", ""), "rejected.detail"),
            stage=_as_str(data.get("stage", "decomposer"), "rejected.stage"),
            landmark_id=data.get("landmark_id"),
        )


@dataclass(frozen=True)
class OcrText:
    text: str
    source_span: Span
    source: str = "quoted_literal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_span": list(self.source_span),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcrText:
        return cls(
            text=_as_str(data.get("text"), "ocr.text"),
            source_span=_as_span(data.get("source_span"), "ocr.source_span"),
            source=_as_str(data.get("source", "quoted_literal"), "ocr.source"),
        )


@dataclass(frozen=True)
class Landmark:
    landmark_id: str
    source_span: Span
    source_text: str
    normalized_phrase: str
    head_noun: str
    head_span: Span
    landmark_type: str
    role: str
    polarity: str
    sequence_index: int
    attributes: tuple[Attribute, ...] = ()
    relations: tuple[str, ...] = ()
    mentions: tuple[Mention, ...] = ()
    normalizations: tuple[Normalization, ...] = ()
    confidence: float = 1.0
    status: str = "confirmed"
    coreference_of: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "landmark_id": self.landmark_id,
            "source_span": list(self.source_span),
            "source_text": self.source_text,
            "normalized_phrase": self.normalized_phrase,
            "head_noun": self.head_noun,
            "head_span": list(self.head_span),
            "landmark_type": self.landmark_type,
            "role": self.role,
            "polarity": self.polarity,
            "sequence_index": self.sequence_index,
            "attributes": [attribute.to_dict() for attribute in self.attributes],
            "relations": list(self.relations),
            "mentions": [mention.to_dict() for mention in self.mentions],
            "normalizations": [
                normalization.to_dict() for normalization in self.normalizations
            ],
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "coreference_of": self.coreference_of,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Landmark:
        return cls(
            landmark_id=_as_str(data.get("landmark_id"), "landmark.landmark_id"),
            source_span=_as_span(data.get("source_span"), "landmark.source_span"),
            source_text=_as_str(data.get("source_text"), "landmark.source_text"),
            normalized_phrase=_as_str(
                data.get("normalized_phrase"), "landmark.normalized_phrase"
            ),
            head_noun=_as_str(data.get("head_noun"), "landmark.head_noun"),
            head_span=_as_span(data.get("head_span"), "landmark.head_span"),
            landmark_type=_as_str(
                data.get("landmark_type"), "landmark.landmark_type"
            ),
            role=_as_str(data.get("role"), "landmark.role"),
            polarity=_as_str(data.get("polarity"), "landmark.polarity"),
            sequence_index=int(data.get("sequence_index", 0)),
            attributes=tuple(
                Attribute.from_dict(item)
                for item in _as_tuple(data.get("attributes"), "landmark.attributes")
            ),
            relations=tuple(
                _as_str(item, "landmark.relations[]")
                for item in _as_tuple(data.get("relations"), "landmark.relations")
            ),
            mentions=tuple(
                Mention.from_dict(item)
                for item in _as_tuple(data.get("mentions"), "landmark.mentions")
            ),
            normalizations=tuple(
                Normalization.from_dict(item)
                for item in _as_tuple(
                    data.get("normalizations"), "landmark.normalizations"
                )
            ),
            confidence=float(data.get("confidence", 1.0)),
            status=_as_str(data.get("status", "confirmed"), "landmark.status"),
            coreference_of=data.get("coreference_of"),
            notes=tuple(
                _as_str(item, "landmark.notes[]")
                for item in _as_tuple(data.get("notes"), "landmark.notes")
            ),
        )


@dataclass(frozen=True)
class InstructionParse:
    """The complete, validated decomposition of one navigation instruction."""

    raw_instruction: str
    backend: str
    segments: tuple[Segment, ...]
    ordered_landmarks: tuple[Landmark, ...]
    constraints: tuple[Constraint, ...] = ()
    relations: tuple[Relation, ...] = ()
    stop_condition: StopCondition = field(
        default_factory=lambda: StopCondition(present=False)
    )
    ocr_texts: tuple[OcrText, ...] = ()
    actions: tuple[Action, ...] = ()
    rejected_candidates: tuple[RejectedCandidate, ...] = ()
    normalizations: tuple[Normalization, ...] = ()
    warnings: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    @property
    def landmarks(self) -> tuple[Landmark, ...]:
        return self.ordered_landmarks

    def landmark_by_id(self, landmark_id: str) -> Landmark | None:
        for landmark in self.ordered_landmarks:
            if landmark.landmark_id == landmark_id:
                return landmark
        return None

    def relation_by_id(self, relation_id: str) -> Relation | None:
        for relation in self.relations:
            if relation.relation_id == relation_id:
                return relation
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "raw_instruction": self.raw_instruction,
            "backend": self.backend,
            "segments": [segment.to_dict() for segment in self.segments],
            "ordered_landmarks": [
                landmark.to_dict() for landmark in self.ordered_landmarks
            ],
            "constraints": [
                constraint.to_dict() for constraint in self.constraints
            ],
            "relations": [relation.to_dict() for relation in self.relations],
            "stop_condition": self.stop_condition.to_dict(),
            "ocr_texts": [ocr.to_dict() for ocr in self.ocr_texts],
            "actions": [action.to_dict() for action in self.actions],
            "rejected_candidates": [
                candidate.to_dict() for candidate in self.rejected_candidates
            ],
            "normalizations": [
                normalization.to_dict() for normalization in self.normalizations
            ],
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def validate(self) -> list[str]:
        return validate_parse(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InstructionParse:
        if not isinstance(data, Mapping):
            raise SchemaError("parse document must be a mapping")
        raw = _as_str(data.get("raw_instruction"), "raw_instruction")
        parse = cls(
            raw_instruction=raw,
            backend=_as_str(data.get("backend", ""), "backend"),
            segments=tuple(
                Segment.from_dict(item)
                for item in _as_tuple(data.get("segments"), "segments")
            ),
            ordered_landmarks=tuple(
                Landmark.from_dict(item)
                for item in _as_tuple(
                    data.get("ordered_landmarks"), "ordered_landmarks"
                )
            ),
            constraints=tuple(
                Constraint.from_dict(item)
                for item in _as_tuple(data.get("constraints"), "constraints")
            ),
            relations=tuple(
                Relation.from_dict(item)
                for item in _as_tuple(data.get("relations"), "relations")
            ),
            stop_condition=StopCondition.from_dict(
                data.get("stop_condition") or {"present": False}
            ),
            ocr_texts=tuple(
                OcrText.from_dict(item)
                for item in _as_tuple(data.get("ocr_texts"), "ocr_texts")
            ),
            actions=tuple(
                Action.from_dict(item)
                for item in _as_tuple(data.get("actions"), "actions")
            ),
            rejected_candidates=tuple(
                RejectedCandidate.from_dict(item)
                for item in _as_tuple(
                    data.get("rejected_candidates"), "rejected_candidates"
                )
            ),
            normalizations=tuple(
                Normalization.from_dict(item)
                for item in _as_tuple(data.get("normalizations"), "normalizations")
            ),
            warnings=tuple(
                _as_str(item, "warnings[]")
                for item in _as_tuple(data.get("warnings"), "warnings")
            ),
            schema_version=_as_str(
                data.get("schema_version", ""), "schema_version"
            ),
        )
        issues = validate_parse(parse)
        if issues:
            raise SchemaError("; ".join(issues[:10]))
        return parse

    @classmethod
    def from_json(cls, payload: str) -> InstructionParse:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:  # pragma: no cover - thin wrapper
            raise SchemaError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(data)


def _validate_landmark(
    raw: str, landmark: Landmark, issues: list[str],
) -> None:
    name = f"landmark[{landmark.landmark_id}]"
    issue = _check_span(
        raw, landmark.source_span, landmark.source_text, f"{name}.source_span"
    )
    if issue:
        issues.append(issue)
    head_start, head_end = landmark.head_span
    if (
        head_start < 0
        or head_end <= head_start
        or head_end > len(raw)
        or not (landmark.source_span[0] <= head_start
                and head_end <= landmark.source_span[1])
    ):
        issues.append(f"{name}.head_span must be inside the landmark span")
    elif raw[head_start:head_end] != landmark.head_noun:
        explained = any(
            normalization.source_span == landmark.head_span
            and normalization.normalized_text == landmark.head_noun
            for normalization in landmark.normalizations
        )
        if not explained:
            issues.append(
                f"{name}.head_span resolves to {raw[head_start:head_end]!r}, "
                f"not {landmark.head_noun!r} and no normalization explains it"
            )
    if not landmark.normalized_phrase.strip():
        issues.append(f"{name}.normalized_phrase must not be empty")
    if landmark.landmark_type not in LANDMARK_TYPES:
        issues.append(
            f"{name}.landmark_type {landmark.landmark_type!r} is not allowed"
        )
    if landmark.role not in LANDMARK_ROLES:
        issues.append(f"{name}.role {landmark.role!r} is not allowed")
    if landmark.status not in LANDMARK_STATUSES:
        issues.append(f"{name}.status {landmark.status!r} is not allowed")
    if landmark.polarity not in POLARITIES:
        issues.append(f"{name}.polarity {landmark.polarity!r} is not allowed")
    if not 0.0 <= landmark.confidence <= 1.0:
        issues.append(f"{name}.confidence must be within [0, 1]")
    if landmark.sequence_index < 1:
        issues.append(f"{name}.sequence_index must be >= 1")
    if (
        landmark.normalized_phrase != landmark.source_text
        and not landmark.normalizations
    ):
        issues.append(
            f"{name}.normalized_phrase differs from source_text without a "
            "recorded normalization"
        )
    for index, attribute in enumerate(landmark.attributes):
        attr_name = f"{name}.attributes[{index}]"
        issue = _check_span(
            raw, attribute.source_span, attribute.text, f"{attr_name}.source_span"
        )
        if issue:
            issues.append(issue)
        start, end = attribute.source_span
        l_start, l_end = landmark.source_span
        if not (l_start <= start and end <= l_end):
            issues.append(f"{attr_name} span must be inside the landmark span")
        if not attribute.kind:
            issues.append(f"{attr_name}.kind must not be empty")
    for index, mention in enumerate(landmark.mentions):
        issue = _check_span(
            raw,
            mention.source_span,
            mention.text,
            f"{name}.mentions[{index}].source_span",
        )
        if issue:
            issues.append(issue)
    for index, normalization in enumerate(landmark.normalizations):
        n_name = f"{name}.normalizations[{index}]"
        issue = _check_span(
            raw,
            normalization.source_span,
            normalization.raw_text,
            f"{n_name}.source_span",
        )
        if issue:
            issues.append(issue)
        if not normalization.normalized_text.strip():
            issues.append(f"{n_name}.normalized_text must not be empty")
        if not normalization.reason:
            issues.append(f"{n_name}.reason must not be empty")


def validate_parse(parse: InstructionParse) -> list[str]:
    """Return every schema violation; an empty list means valid."""

    issues: list[str] = []
    raw = parse.raw_instruction
    if not isinstance(raw, str):
        return ["raw_instruction must be a string"]
    if parse.schema_version != SCHEMA_VERSION:
        issues.append(
            f"schema_version {parse.schema_version!r} != {SCHEMA_VERSION!r}"
        )
    if not isinstance(parse.backend, str) or not parse.backend:
        issues.append("backend must be a nonempty string")

    landmark_ids: list[str] = []
    previous_start = -1
    for index, landmark in enumerate(parse.ordered_landmarks, start=1):
        _validate_landmark(raw, landmark, issues)
        if landmark.landmark_id in landmark_ids:
            issues.append(f"duplicate landmark_id {landmark.landmark_id!r}")
        landmark_ids.append(landmark.landmark_id)
        if landmark.sequence_index != index:
            issues.append(
                f"landmark[{landmark.landmark_id}].sequence_index "
                f"{landmark.sequence_index} != {index}"
            )
        if landmark.source_span[0] < previous_start:
            issues.append("ordered_landmarks must be sorted by source span")
        previous_start = landmark.source_span[0]
        if landmark.coreference_of is not None and (
            landmark.coreference_of not in {
                other.landmark_id for other in parse.ordered_landmarks
            }
        ):
            issues.append(
                f"landmark[{landmark.landmark_id}].coreference_of references "
                "an unknown landmark"
            )
    known = set(landmark_ids)
    if len(known) != len(landmark_ids):
        issues.append("landmark ids must be unique")

    relation_ids: list[str] = []
    for index, relation in enumerate(parse.relations):
        name = f"relation[{relation.relation_id or index}]"
        if not relation.relation_id:
            issues.append(f"{name} must have an id")
        if relation.relation_id in relation_ids:
            issues.append(f"duplicate relation_id {relation.relation_id!r}")
        relation_ids.append(relation.relation_id)
        if relation.relation_type not in RELATION_TYPES:
            issues.append(
                f"{name}.relation_type {relation.relation_type!r} is not allowed"
            )
        if not relation.preposition:
            issues.append(f"{name}.preposition must not be empty")
        issue = _check_span(
            raw, relation.source_span, relation.source_text,
            f"{name}.source_span",
        )
        if issue:
            issues.append(issue)
        if relation.subject_id is not None and relation.subject_id not in known:
            issues.append(f"{name}.subject_id references an unknown landmark")
        if relation.object_id is not None and relation.object_id not in known:
            issues.append(f"{name}.object_id references an unknown landmark")
        if (
            relation.subject_id is None
            and relation.object_id is None
            and relation.subject_entity is None
            and relation.object_entity is None
        ):
            issues.append(f"{name} must reference a landmark or an entity")
        for endpoint_name, entity in (
            ("subject_entity", relation.subject_entity),
            ("object_entity", relation.object_entity),
        ):
            if entity is None:
                continue
            issue = _check_span(
                raw, entity.source_span, entity.text,
                f"{name}.{endpoint_name}.source_span",
            )
            if issue:
                issues.append(issue)

    for index, constraint in enumerate(parse.constraints):
        name = f"constraint[{constraint.constraint_id or index}]"
        if not constraint.constraint_id:
            issues.append(f"{name} must have an id")
        if constraint.kind not in CONSTRAINT_KINDS:
            issues.append(
                f"{name}.kind {constraint.kind!r} is not allowed"
            )
        issue = _check_span(
            raw, constraint.source_span, constraint.source_text,
            f"{name}.source_span",
        )
        if issue:
            issues.append(issue)
        for ref_name, ref in (
            ("subject_id", constraint.subject_id),
            ("target_id", constraint.target_id),
        ):
            if ref is not None and ref not in known:
                issues.append(f"{name}.{ref_name} references an unknown landmark")
        for span, text, suffix in (
            (constraint.condition_span, constraint.condition_text, "condition"),
            (constraint.consequence_span, constraint.consequence_text, "consequence"),
            (constraint.correction_span, constraint.correction_text, "correction"),
        ):
            if span is None:
                continue
            if text is None:
                issues.append(f"{name}.{suffix}_text is required with a span")
                continue
            issue = _check_span(raw, span, text, f"{name}.{suffix}_span")
            if issue:
                issues.append(issue)
        for action_index, action in enumerate(constraint.actions):
            issue = _check_span(
                raw, action.source_span, action.text,
                f"{name}.actions[{action_index}].source_span",
            )
            if issue:
                issues.append(issue)

    stop = parse.stop_condition
    if stop.present:
        if stop.source_span is None or stop.source_text is None:
            issues.append("stop_condition must carry a source span and text")
        else:
            issue = _check_span(
                raw, stop.source_span, stop.source_text,
                "stop_condition.source_span",
            )
            if issue:
                issues.append(issue)
        if stop.target_id is not None and stop.target_id not in known:
            issues.append("stop_condition.target_id references an unknown landmark")
        for relation_id in stop.relation_ids:
            if relation_id not in relation_ids:
                issues.append(
                    f"stop_condition references unknown relation {relation_id!r}"
                )
        for action_index, action in enumerate(stop.actions):
            issue = _check_span(
                raw, action.source_span, action.text,
                f"stop_condition.actions[{action_index}].source_span",
            )
            if issue:
                issues.append(issue)
    elif stop.target_id is not None:
        issues.append("absent stop_condition must not carry a target")

    for index, segment in enumerate(parse.segments):
        name = f"segment[{index}]"
        if segment.kind not in SEGMENT_KINDS:
            issues.append(f"{name}.kind {segment.kind!r} is not allowed")
        issue = _check_span(
            raw, segment.source_span, segment.text, f"{name}.source_span"
        )
        if issue:
            issues.append(issue)

    for index, action in enumerate(parse.actions):
        issue = _check_span(
            raw, action.source_span, action.text, f"actions[{index}].source_span"
        )
        if issue:
            issues.append(issue)
        if not action.text.strip():
            issues.append(f"actions[{index}] must not be empty")

    for index, ocr in enumerate(parse.ocr_texts):
        issue = _check_span(
            raw, ocr.source_span, ocr.text, f"ocr_texts[{index}].source_span"
        )
        if issue:
            issues.append(issue)
        if not ocr.text.strip():
            issues.append(f"ocr_texts[{index}] must not be empty")

    for index, candidate in enumerate(parse.rejected_candidates):
        name = f"rejected_candidates[{index}]"
        if candidate.source_span is None:
            if candidate.stage != "backend" or candidate.reason != "backend_span_not_found":
                issues.append(
                    f"{name} may omit its span only for a backend phrase that "
                    "does not occur in the instruction"
                )
        else:
            issue = _check_span(
                raw, candidate.source_span, candidate.text, f"{name}.source_span"
            )
            if issue:
                issues.append(issue)
        if not candidate.reason:
            issues.append(f"{name}.reason must not be empty")
        if candidate.landmark_id is not None and candidate.landmark_id not in known:
            issues.append(f"{name}.landmark_id references an unknown landmark")

    for index, normalization in enumerate(parse.normalizations):
        name = f"normalizations[{index}]"
        issue = _check_span(
            raw, normalization.source_span, normalization.raw_text,
            f"{name}.source_span",
        )
        if issue:
            issues.append(issue)
        if not normalization.normalized_text.strip():
            issues.append(f"{name}.normalized_text must not be empty")
        if not normalization.reason:
            issues.append(f"{name}.reason must not be empty")

    if not all(isinstance(warning, str) for warning in parse.warnings):
        issues.append("warnings must be strings")
    return issues


__all__ = [
    "SCHEMA_VERSION",
    "LANDMARK_TYPES",
    "LANDMARK_ROLES",
    "LANDMARK_STATUSES",
    "POLARITIES",
    "RELATION_TYPES",
    "CONSTRAINT_KINDS",
    "SEGMENT_KINDS",
    "SchemaError",
    "Span",
    "Attribute",
    "Mention",
    "Normalization",
    "EntityRef",
    "Relation",
    "Action",
    "Constraint",
    "Segment",
    "StopCondition",
    "RejectedCandidate",
    "OcrText",
    "Landmark",
    "InstructionParse",
    "validate_parse",
]
