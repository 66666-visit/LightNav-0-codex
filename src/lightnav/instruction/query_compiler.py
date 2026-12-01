"""Deterministic compiler from an SGLD parse to perception queries.

The compiler is intentionally conservative.  It only emits an object query for
a landmark that has an explicit source span, is a confirmed physical object,
carries positive polarity and is not an attribute/covering of another object.
Everything it refuses is written to ``rejected_candidates`` together with a
reason code, so a refusal is auditable instead of silent.

The compiler never adds a synonym, never lowers a phrase to a different object,
and never turns a region, a surface, a spatial relation or a negation into an
object query.  OCR text is returned separately from every query list.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from lightnav.instruction.schema import (
    Attribute,
    InstructionParse,
    Normalization,
    OcrText,
    RejectedCandidate,
    SchemaError,
    Span,
)

QUERY_SCHEMA_VERSION = "sgld-queries-1.0"

TASK_TYPES: frozenset[str] = frozenset({
    "object_query",
    "region_cue",
    "path_cue",
})

REJECTION_REASONS: frozenset[str] = frozenset({
    "action_word",
    "attribute_of_host",
    "connective",
    "direction_correction_phrase",
    "duplicate_query",
    "generic_noun",
    "negative_polarity",
    "not_source_grounded",
    "overlapping_mention",
    "pronoun",
    "region_cue",
    "spatial_relation_word",
    "surface_relation_anchor",
    "temporal_word",
    "uncertain_status",
    "unknown_type",
    "closed_class_word",
    "backend_span_not_found",
    "backend_invalid_type",
    "backend_invalid_status",
    "backend_invalid_polarity",
    "asr_motion_word",
    "glued_connectives_split",
    "unknown_head_noun",
})

#: Words that may never be the whole object query.  Rule 7 of the design.
_ACTION_WORDS = frozenset({
    "walk", "walks", "walking", "go", "goes", "going", "went", "head",
    "heads", "heading", "move", "moves", "moving", "turn", "turns", "turning",
    "proceed", "travel", "navigate", "enter", "enters", "entering", "leave",
    "leaves", "leaving", "exit", "exits", "exiting", "approach", "reach",
    "stop", "stops", "stopping", "continue", "continues", "continuing",
    "follow", "cross", "climb", "take", "look", "face", "stand", "wait",
    "waits", "waiting", "arrive", "start", "run", "drive", "step", "keep",
    "come", "bring", "lead", "veer", "hike", "ascend", "descend", "push",
    "pull", "open", "close", "use", "scoot", "see", "sees", "saw", "seen",
    "saying", "says", "said", "notice", "spot", "find", "locate", "read",
})
_CONNECTIVE_WORDS = frozenset({
    "and", "or", "but", "so", "then", "if", "unless", "until", "when",
    "while", "where", "which", "who", "whom", "whose", "what", "how", "that",
    "as", "because", "after", "before", "once", "also", "however",
    "otherwise",
})
_TEMPORAL_WORDS = frozenset({
    "again", "now", "later", "still", "then", "once", "after", "before",
})
_SPATIAL_WORDS = frozenset({
    "left", "right", "front", "back", "rear", "top", "bottom", "side",
    "edge", "corner", "middle", "center", "centre", "end", "inside",
    "outside", "upstairs", "downstairs", "forward", "backward", "ahead",
    "straight", "far", "near", "nearby",
})
_PRONOUNS = frozenset({
    "i", "me", "you", "he", "she", "it", "we", "us", "they", "them",
    "there", "here", "something", "anything", "someone", "anyone",
})
_DIRECTION_CORRECTION_WORDS = frozenset({
    "wrong", "correct", "way", "around", "backtrack",
})
_GENERIC_WORDS = frozenset({
    "thing", "things", "place", "spot", "one",
})
_CLOSED_CLASS_WORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "is", "are", "was",
    "were", "be", "been", "being", "am", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "do", "does", "did", "don't",
    "doesn't", "didn't", "have", "has", "had", "of", "to", "in", "on", "at",
    "with", "without", "for", "from", "by", "as",
})


@dataclass(frozen=True)
class TaskRelation:
    relation_type: str
    preposition: str
    source_span: Span
    source_text: str
    anchor_id: str | None = None
    anchor_text: str | None = None
    anchor_span: Span | None = None
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_type": self.relation_type,
            "preposition": self.preposition,
            "source_span": list(self.source_span),
            "source_text": self.source_text,
            "anchor_id": self.anchor_id,
            "anchor_text": self.anchor_text,
            "anchor_span": list(self.anchor_span) if self.anchor_span else None,
            "value": self.value,
        }


@dataclass(frozen=True)
class PerceptionTask:
    task_id: str
    task_type: str
    query_text: str
    source_span: Span
    query_span: Span
    landmark_ids: tuple[str, ...]
    attributes: tuple[Attribute, ...] = ()
    relations: tuple[TaskRelation, ...] = ()
    status: str = "confirmed"
    query_text_source_exact: bool = True
    normalizations: tuple[Normalization, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "query_text": self.query_text,
            "source_span": list(self.source_span),
            "query_span": list(self.query_span),
            "landmark_ids": list(self.landmark_ids),
            "attributes": [attribute.to_dict() for attribute in self.attributes],
            "relations": [relation.to_dict() for relation in self.relations],
            "status": self.status,
            "query_text_source_exact": self.query_text_source_exact,
            "normalizations": [
                normalization.to_dict()
                for normalization in self.normalizations
            ],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class NegativeConstraint:
    landmark_id: str
    text: str
    source_span: Span
    subject_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "landmark_id": self.landmark_id,
            "text": self.text,
            "source_span": list(self.source_span),
            "subject_id": self.subject_id,
        }


@dataclass(frozen=True)
class CompiledQueries:
    raw_instruction: str
    tasks: tuple[PerceptionTask, ...]
    ocr_texts: tuple[OcrText, ...] = ()
    negative_constraints: tuple[NegativeConstraint, ...] = ()
    rejected_candidates: tuple[RejectedCandidate, ...] = ()
    unresolved: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    source_schema_version: str = ""
    schema_version: str = QUERY_SCHEMA_VERSION

    @property
    def object_queries(self) -> tuple[PerceptionTask, ...]:
        return tuple(task for task in self.tasks if task.task_type == "object_query")

    @property
    def region_cues(self) -> tuple[PerceptionTask, ...]:
        return tuple(task for task in self.tasks if task.task_type == "region_cue")

    @property
    def path_cues(self) -> tuple[PerceptionTask, ...]:
        return tuple(task for task in self.tasks if task.task_type == "path_cue")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_schema_version": self.source_schema_version,
            "raw_instruction": self.raw_instruction,
            "tasks": [task.to_dict() for task in self.tasks],
            "object_queries": [
                task.to_dict() for task in self.object_queries
            ],
            "region_cues": [task.to_dict() for task in self.region_cues],
            "path_cues": [task.to_dict() for task in self.path_cues],
            "ocr_texts": [ocr.to_dict() for ocr in self.ocr_texts],
            "negative_constraints": [
                constraint.to_dict() for constraint in self.negative_constraints
            ],
            "rejected_candidates": [
                candidate.to_dict() for candidate in self.rejected_candidates
            ],
            "unresolved": list(self.unresolved),
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def validate(self) -> list[str]:
        return validate_compiled(self)


def _reason_for_word(word: str) -> str | None:
    """Reject a query phrase if any of its words is closed-class.

    A backend can propose a multi-word phrase such as ``will see``; checking the
    whole string only would miss it, so every token is audited.
    """

    for token in word.replace("-", " ").split():
        value = token.casefold().strip(",.;:")
        if value in _ACTION_WORDS:
            return "action_word"
        if value in _CONNECTIVE_WORDS:
            return "connective"
        if value in _TEMPORAL_WORDS:
            return "temporal_word"
        if value in _DIRECTION_CORRECTION_WORDS:
            return "direction_correction_phrase"
        if value in _SPATIAL_WORDS:
            return "spatial_relation_word"
        if value in _PRONOUNS:
            return "pronoun"
        if value in _GENERIC_WORDS:
            return "generic_noun"
        if value in _CLOSED_CLASS_WORDS:
            return "closed_class_word"
    return None


def _task_relations(
    parse: InstructionParse, landmark_id: str,
) -> tuple[TaskRelation, ...]:
    tasks: list[TaskRelation] = []
    for relation in parse.relations:
        if relation.subject_id != landmark_id and relation.object_id != landmark_id:
            continue
        anchor_id: str | None = None
        anchor_text: str | None = None
        anchor_span: Span | None = None
        if relation.subject_id == landmark_id:
            other = relation.object_id
            entity = relation.object_entity
        else:
            other = relation.subject_id
            entity = relation.subject_entity
        if other is not None:
            anchor_landmark = parse.landmark_by_id(other)
            anchor_id = other
            if anchor_landmark is not None:
                anchor_text = anchor_landmark.source_text
                anchor_span = anchor_landmark.source_span
        elif entity is not None:
            anchor_text = entity.text
            anchor_span = entity.source_span
        tasks.append(TaskRelation(
            relation_type=relation.relation_type,
            preposition=relation.preposition,
            source_span=relation.source_span,
            source_text=relation.source_text,
            anchor_id=anchor_id,
            anchor_text=anchor_text,
            anchor_span=anchor_span,
            value=relation.value,
        ))
    return tuple(tasks)


def _reject(
    landmark_id: str | None,
    text: str,
    span: Span,
    reason: str,
    detail: str,
) -> RejectedCandidate:
    return RejectedCandidate(
        text=text,
        source_span=span,
        reason=reason,
        detail=detail,
        stage="compiler",
        landmark_id=landmark_id,
    )


def _task(
    task_type: str,
    query_text: str,
    source_span: Span,
    query_span: Span,
    landmark: Any,
    parse: InstructionParse,
    *,
    exact: bool = True,
    normalizations: tuple[Normalization, ...] = (),
    notes: tuple[str, ...] = (),
) -> PerceptionTask:
    return PerceptionTask(
        task_id="",
        task_type=task_type,
        query_text=query_text,
        source_span=source_span,
        query_span=query_span,
        landmark_ids=(landmark.landmark_id,),
        attributes=landmark.attributes,
        relations=_task_relations(parse, landmark.landmark_id),
        status="confirmed",
        query_text_source_exact=exact,
        normalizations=normalizations,
        notes=notes,
    )


class QueryCompiler:
    """Compile a validated :class:`InstructionParse` into perception tasks."""

    def compile(self, parse: InstructionParse) -> CompiledQueries:
        if not isinstance(parse, InstructionParse):
            raise TypeError("parse must be an InstructionParse")
        issues = parse.validate()
        if issues:
            raise SchemaError(
                "cannot compile an invalid parse: " + "; ".join(issues[:10])
            )
        raw = parse.raw_instruction
        tasks: list[PerceptionTask] = []
        rejected: list[RejectedCandidate] = list(parse.rejected_candidates)
        negative: list[NegativeConstraint] = []
        unresolved: list[str] = []
        warnings: list[str] = list(parse.warnings)

        for landmark in parse.ordered_landmarks:
            if (
                landmark.landmark_type == "attribute_entity"
                or landmark.role == "attribute"
            ):
                rejected.append(_reject(
                    landmark.landmark_id,
                    landmark.source_text,
                    landmark.source_span,
                    "attribute_of_host",
                    "an attribute/covering of another object is never queried "
                    "as a standalone object",
                ))
                continue
            if landmark.polarity == "negative":
                subject_id = None
                for relation in parse.relations:
                    if (
                        relation.relation_type == "negative_condition"
                        and relation.object_id == landmark.landmark_id
                    ):
                        subject_id = relation.subject_id
                        break
                negative.append(NegativeConstraint(
                    landmark_id=landmark.landmark_id,
                    text=landmark.source_text,
                    source_span=landmark.source_span,
                    subject_id=subject_id,
                ))
                rejected.append(_reject(
                    landmark.landmark_id,
                    landmark.source_text,
                    landmark.source_span,
                    "negative_polarity",
                    "a negated landmark is a constraint, never a positive target",
                ))
                continue
            if landmark.status == "uncertain":
                unresolved.append(landmark.landmark_id)
                rejected.append(_reject(
                    landmark.landmark_id,
                    landmark.source_text,
                    landmark.source_span,
                    "uncertain_status",
                    "uncertain content is kept unresolved instead of forced "
                    "into a query",
                ))
                continue
            if landmark.landmark_type == "region":
                tasks.append(_task(
                    "region_cue",
                    landmark.normalized_phrase,
                    landmark.source_span,
                    landmark.source_span,
                    landmark,
                    parse,
                    exact=landmark.normalized_phrase == landmark.source_text,
                    normalizations=landmark.normalizations,
                    notes=("room/area is a region cue, not an object query",),
                ))
                continue
            if landmark.landmark_type == "path":
                tasks.append(_task(
                    "path_cue",
                    landmark.normalized_phrase,
                    landmark.source_span,
                    landmark.source_span,
                    landmark,
                    parse,
                    exact=landmark.normalized_phrase == landmark.source_text,
                    normalizations=landmark.normalizations,
                    notes=("path is a route cue, not a standalone object query",),
                ))
                continue
            if landmark.landmark_type == "surface":
                rejected.append(_reject(
                    landmark.landmark_id,
                    landmark.source_text,
                    landmark.source_span,
                    "surface_relation_anchor",
                    "surfaces only anchor a spatial relation",
                ))
                continue
            if landmark.landmark_type != "object":
                rejected.append(_reject(
                    landmark.landmark_id,
                    landmark.source_text,
                    landmark.source_span,
                    "unknown_type",
                    f"landmark type {landmark.landmark_type!r} cannot be queried",
                ))
                continue

            raw_head = raw[landmark.head_span[0]:landmark.head_span[1]]
            if raw_head.casefold() == landmark.head_noun.casefold():
                query_text = raw_head
                normalizations: tuple[Normalization, ...] = ()
                exact = True
            else:
                matching = tuple(
                    normalization for normalization in landmark.normalizations
                    if normalization.normalized_text.casefold()
                    == landmark.head_noun.casefold()
                )
                if not matching:
                    rejected.append(_reject(
                        landmark.landmark_id,
                        landmark.source_text,
                        landmark.source_span,
                        "not_source_grounded",
                        "query text is neither a raw slice nor a recorded "
                        "normalization",
                    ))
                    continue
                query_text = landmark.head_noun
                normalizations = matching
                exact = False
            denial = _reason_for_word(query_text)
            if denial is not None:
                rejected.append(_reject(
                    landmark.landmark_id,
                    query_text,
                    landmark.head_span,
                    denial,
                    "closed-class/action/direction word is not an object query",
                ))
                continue
            tasks.append(_task(
                "object_query",
                query_text,
                landmark.source_span,
                landmark.head_span,
                landmark,
                parse,
                exact=exact,
                normalizations=normalizations,
            ))

        # Merge identical detector queries; regions stay one task per landmark.
        merged: list[PerceptionTask] = []
        index_by_key: dict[tuple[str, str], int] = {}
        for task in tasks:
            if task.task_type == "region_cue":
                merged.append(task)
                continue
            key = (task.task_type, task.query_text.casefold())
            position = index_by_key.get(key)
            if position is None:
                index_by_key[key] = len(merged)
                merged.append(task)
                continue
            existing = merged[position]
            landmark_ids = tuple(dict.fromkeys(
                existing.landmark_ids + task.landmark_ids
            ))
            attributes = tuple(dict.fromkeys(
                existing.attributes + task.attributes
            ))
            relations = tuple(dict.fromkeys(
                existing.relations + task.relations
            ))
            warnings.append(
                f"query_merged:{task.query_text}->{','.join(landmark_ids)}"
            )
            merged[position] = PerceptionTask(
                task_id=existing.task_id,
                task_type=existing.task_type,
                query_text=existing.query_text,
                source_span=existing.source_span,
                query_span=existing.query_span,
                landmark_ids=landmark_ids,
                attributes=attributes,
                relations=relations,
                status=existing.status,
                query_text_source_exact=existing.query_text_source_exact,
                normalizations=existing.normalizations,
                notes=tuple(dict.fromkeys(
                    existing.notes + ("merged duplicate detector query",)
                )),
            )

        numbered = tuple(
            PerceptionTask(
                task_id=f"task_{index}",
                task_type=task.task_type,
                query_text=task.query_text,
                source_span=task.source_span,
                query_span=task.query_span,
                landmark_ids=task.landmark_ids,
                attributes=task.attributes,
                relations=task.relations,
                status=task.status,
                query_text_source_exact=task.query_text_source_exact,
                normalizations=task.normalizations,
                notes=task.notes,
            )
            for index, task in enumerate(merged, start=1)
        )
        compiled = CompiledQueries(
            raw_instruction=raw,
            tasks=numbered,
            ocr_texts=parse.ocr_texts,
            negative_constraints=tuple(negative),
            rejected_candidates=tuple(rejected),
            unresolved=tuple(unresolved),
            warnings=tuple(dict.fromkeys(warnings)),
            source_schema_version=parse.schema_version,
        )
        issues = validate_compiled(compiled)
        if issues:
            raise SchemaError(
                "compiler produced invalid queries: " + "; ".join(issues[:10])
            )
        return compiled


def validate_compiled(compiled: CompiledQueries) -> list[str]:
    """Return every compiler-contract violation; empty means valid."""

    issues: list[str] = []
    raw = compiled.raw_instruction
    if compiled.schema_version != QUERY_SCHEMA_VERSION:
        issues.append("compiled schema_version mismatch")
    task_ids: set[str] = set()
    for task in compiled.tasks:
        if task.task_id in task_ids:
            issues.append(f"duplicate task_id {task.task_id!r}")
        task_ids.add(task.task_id)
        if task.task_type not in TASK_TYPES:
            issues.append(f"task {task.task_id}: unknown type {task.task_type!r}")
        if not task.query_text.strip():
            issues.append(f"task {task.task_id}: empty query text")
        q_start, q_end = task.query_span
        if not (0 <= q_start < q_end <= len(raw)):
            issues.append(f"task {task.task_id}: query span out of bounds")
        elif raw[q_start:q_end] != task.query_text:
            explained = any(
                q_start <= normalization.source_span[0]
                and normalization.source_span[1] <= q_end
                and normalization.normalized_text.casefold()
                in task.query_text.casefold()
                for normalization in task.normalizations
            )
            if not explained:
                issues.append(
                    f"task {task.task_id}: query text is not the source slice "
                    "and no normalization explains it"
                )
        s_start, s_end = task.source_span
        if not (0 <= s_start < s_end <= len(raw)):
            issues.append(f"task {task.task_id}: source span out of bounds")
        if not task.landmark_ids:
            issues.append(f"task {task.task_id}: no landmark id")
        for attribute in task.attributes:
            a_start, a_end = attribute.source_span
            if not (s_start <= a_start < a_end <= s_end):
                issues.append(
                    f"task {task.task_id}: attribute {attribute.text!r} span "
                    "is outside the landmark span"
                )
        if task.task_type == "object_query":
            if task.status != "confirmed":
                issues.append(
                    f"task {task.task_id}: object query must be confirmed"
                )
            denial = _reason_for_word(task.query_text)
            if denial is not None:
                issues.append(
                    f"task {task.task_id}: {task.query_text!r} is a {denial}"
                )
    for constraint in compiled.negative_constraints:
        if not constraint.landmark_id:
            issues.append("negative constraint without a landmark id")
        c_start, c_end = constraint.source_span
        if raw[c_start:c_end] != constraint.text:
            issues.append(
                f"negative constraint {constraint.landmark_id}: span mismatch"
            )
    for candidate in compiled.rejected_candidates:
        if not candidate.reason:
            issues.append(f"rejected candidate {candidate.text!r} has no reason")
        if candidate.source_span is not None:
            c_start, c_end = candidate.source_span
            if not (0 <= c_start < c_end <= len(raw)):
                issues.append(
                    f"rejected candidate {candidate.text!r} span out of bounds"
                )
            elif raw[c_start:c_end] != candidate.text:
                issues.append(
                    f"rejected candidate {candidate.text!r} span mismatch"
                )
    for ocr in compiled.ocr_texts:
        o_start, o_end = ocr.source_span
        if raw[o_start:o_end] != ocr.text:
            issues.append(f"OCR text {ocr.text!r} span mismatch")
    return issues


def invalid_object_query_count(compiled: CompiledQueries) -> int:
    """Count object queries that violate the design contract.

    A valid object query is source-grounded, confirmed, positive and not a
    region/attribute/negation in disguise.  The acceptance gate requires zero.
    """

    invalid = 0
    negative_ids = {
        constraint.landmark_id for constraint in compiled.negative_constraints
    }
    for task in compiled.object_queries:
        reason = _reason_for_word(task.query_text)
        if (
            reason is not None
            or task.status != "confirmed"
            or any(
                landmark_id in negative_ids for landmark_id in task.landmark_ids
            )
        ):
            invalid += 1
            continue
        raw = compiled.raw_instruction
        start, end = task.query_span
        if raw[start:end] != task.query_text and not task.normalizations:
            invalid += 1
    return invalid


def compile_queries(parse: InstructionParse) -> CompiledQueries:
    """Convenience wrapper around :class:`QueryCompiler`."""

    return QueryCompiler().compile(parse)


__all__ = [
    "QUERY_SCHEMA_VERSION",
    "TASK_TYPES",
    "REJECTION_REASONS",
    "CompiledQueries",
    "NegativeConstraint",
    "PerceptionTask",
    "QueryCompiler",
    "TaskRelation",
    "compile_queries",
    "invalid_object_query_count",
    "validate_compiled",
]
