"""Thin SGLD adapter for the C-arm landmark query strings.

The C arm parses one navigation instruction into ordered
:class:`~lightnav.memory.instruction_landmarks.InstructionLandmark` records and
sends every ``grounding_query`` to ViL3DRel.  This module is an *optional*
source for those query strings: it runs SGLD once per Episode, keeps the C-arm
landmark list (order, role, phrase and references) exactly as parsed, and only
rewrites a landmark's ``grounding_query`` when SGLD produced a confirmed,
positive, source-grounded query anchored on the same text span.

It deliberately does not:

* replace the original instruction passed to LightNav/ViL3DRel;
* add, remove or reorder C-arm landmarks (the existing ordered landmark memory
  keeps its own order/role management);
* turn a spatial relation, an action, a path cue, an OCR string or a negative
  constraint into an object query;
* touch L1/L3 query budgets, selection thresholds, retrieval frequency, the
  Prompt, action decoding or STOP;
* claim a target was observed.  This module only proposes query text; the
  existing grounder still has to select a real ObjectNode/Evidence.

Any parse error, empty result, invalid query or unsafe conversion returns the
original C-arm landmark list unchanged.  The returned diagnostic always records
both query lists so the caller can prove whether SGLD affected the effective
queries.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

from lightnav.instruction import (
    CompiledQueries,
    InstructionParse,
    PerceptionTask,
    compile_queries,
    decompose_instruction,
)
from lightnav.instruction.query_compiler import (
    _reason_for_word as _compiler_query_rejection,
)
from lightnav.memory.instruction_landmarks import (
    _RELATION_VERBS as _SGLD_RELATION_VERBS,
)
from lightnav.memory.instruction_landmarks import (
    _RELATION_WORDS as _SGLD_RELATION_WORDS,
)
from lightnav.memory.instruction_landmarks import (
    InstructionLandmark,
    InstructionLandmarks,
)

logger = logging.getLogger(__name__)

#: SGLD task types that describe a physical object/region mention.  Region cues
#: are accepted because the existing C-arm query path already queried regions;
#: path cues are not, because a route is not a grounding target.
_QUERY_TASK_TYPES = frozenset({"object_query", "region_cue"})
_TOKEN_RE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class SGLDQueryAdaptation:
    """Result of one Episode-level SGLD query adaptation."""

    landmarks: InstructionLandmarks
    diagnostic: dict[str, Any]
    parse: InstructionParse | None = None
    compiled: CompiledQueries | None = None


def _landmark_queries(landmarks: InstructionLandmarks) -> list[str]:
    return [landmark.grounding_query for landmark in landmarks.landmarks]


def _base_diagnostic(
    original: InstructionLandmarks, *, enabled: bool,
) -> dict[str, Any]:
    queries = _landmark_queries(original)
    return {
        "sgld_enabled": enabled,
        "sgld_parse_calls": 0,
        "original_landmark_queries": queries,
        "sgld_landmark_queries": [],
        "effective_landmark_queries": list(queries),
        "fallback_reason": None,
        "sgld_query_count": 0,
        "sgld_mapped_query_count": 0,
        "sgld_applied_query_count": 0,
        "sgld_unmapped_query_count": 0,
    }


def _fallback(
    original: InstructionLandmarks,
    diagnostic: dict[str, Any],
    reason: str,
    *,
    error: str | None = None,
    parse: InstructionParse | None = None,
    compiled: CompiledQueries | None = None,
) -> SGLDQueryAdaptation:
    diagnostic["fallback_reason"] = reason
    diagnostic["effective_landmark_queries"] = _landmark_queries(original)
    if error is not None:
        diagnostic["sgld_error"] = error
    return SGLDQueryAdaptation(
        landmarks=original,
        diagnostic=diagnostic,
        parse=parse,
        compiled=compiled,
    )


def _span_length(span: tuple[int, int]) -> int:
    return max(0, span[1] - span[0])


def _overlap(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def _all_content_covered(
    text: str, start: int, spans: Iterable[tuple[int, int]],
) -> bool:
    """True when every alphanumeric character is inside one of ``spans``.

    This is how an attribute-preserving phrase is accepted: the SGLD mention
    may include the head noun and its recorded attributes, but any extra
    content word (``surrounding``, ``stop``, an OCR fragment) makes the phrase
    unsafe and the compiler's head-only query is used instead.
    """
    if not text:
        return False
    covered = [False] * len(text)
    for span_start, span_end in spans:
        for position in range(
            max(span_start, start), min(span_end, start + len(text)),
        ):
            covered[position - start] = True
    return all(
        not character.isalnum() or covered[index]
        for index, character in enumerate(text)
    )


def _safe_query_phrase(
    instruction: str,
    parse: InstructionParse,
    task: PerceptionTask,
) -> tuple[str, tuple[int, int]] | None:
    """Return one source-grounded SGLD phrase and its span, or ``None``.

    The compiler already rejects relations/actions/OCR/negatives from
    ``object_query``.  This function adds the adapter-side checks needed to
    preserve attributes without including relation or action text:

    * the task must be confirmed, positive and an object/region cue;
    * every span must be a literal slice of the original instruction;
    * the phrase is the SGLD landmark text only when every content word is the
      head noun or a recorded attribute.  Otherwise the compiler's validated
      head-only ``query_text`` is used.
    """
    if task.task_type not in _QUERY_TASK_TYPES or task.status != "confirmed":
        return None
    if not task.landmark_ids:
        return None
    landmark = parse.landmark_by_id(task.landmark_ids[0])
    if landmark is None:
        return None
    if landmark.polarity != "positive" or landmark.status != "confirmed":
        return None
    if landmark.landmark_type not in {"object", "region"}:
        return None

    source_start, source_end = task.source_span
    query_start, query_end = task.query_span
    if not (0 <= source_start < source_end <= len(instruction)):
        return None
    if not (0 <= query_start < query_end <= len(instruction)):
        return None
    if instruction[source_start:source_end] != landmark.source_text:
        return None
    if instruction[query_start:query_end] != task.query_text:
        return None
    if not task.query_text.strip() or not landmark.source_text.strip():
        return None

    # Prefer the complete mention (head + attributes) only when no relation,
    # action or occluded word is hiding inside it.  The compiler checks the
    # head-only ``query_text``; the adapter must apply the same closed-class
    # audit to attributes before they enter the longer phrase.
    if _compiler_query_rejection(landmark.source_text) is not None:
        return task.query_text, (query_start, query_end)
    unsafe_spans = [
        action.source_span for action in parse.actions
    ] + [
        ocr.source_span for ocr in parse.ocr_texts
    ]
    head_and_attributes = [landmark.head_span]
    for attribute in landmark.attributes:
        if _compiler_query_rejection(attribute.text) is not None:
            return task.query_text, (query_start, query_end)
        if any(
            token.casefold() in _SGLD_RELATION_VERBS
            or token.casefold() in _SGLD_RELATION_WORDS
            for token in attribute.text.replace("-", " ").split()
        ):
            return task.query_text, (query_start, query_end)
        if any(
            _overlap(attribute.source_span, span)
            for span in unsafe_spans
        ):
            return task.query_text, (query_start, query_end)
        head_and_attributes.append(attribute.source_span)
    if _all_content_covered(
        landmark.source_text, source_start, head_and_attributes,
    ):
        return landmark.source_text, (source_start, source_end)
    return task.query_text, (query_start, query_end)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(
        token.casefold() for token in _TOKEN_RE.findall(text)
    )


def _phrase_compatible(phrase: str, landmark: InstructionLandmark) -> bool:
    """True when the SGLD phrase names the C-arm landmark, not just its span.

    A wide C-arm target span can include a reference phrase ("far couch ...
    in front of the windows").  Raw span overlap alone would then let the
    ``windows`` query rewrite the couch landmark.  Require the content tokens
    to be a subset in one direction before any overlap can map.
    """
    phrase_tokens = _tokens(phrase)
    object_tokens = _tokens(landmark.target_object)
    if not phrase_tokens or not object_tokens:
        return False
    return (
        phrase_tokens <= object_tokens
        or object_tokens <= phrase_tokens
    )


def _mapping_score(
    task_span: tuple[int, int],
    phrase: str,
    landmark: InstructionLandmark,
) -> tuple[int, int, int] | None:
    """Score one SGLD query against one C-arm landmark; ``None`` means no match."""
    if not _phrase_compatible(phrase, landmark):
        return None
    overlap = _overlap(task_span, landmark.target_span)
    if overlap:
        exact = int(task_span == landmark.target_span)
        difference = abs(
            _span_length(task_span) - _span_length(landmark.target_span)
        )
        return (3 + exact, overlap, -difference)
    if phrase.casefold() == landmark.target_object.casefold():
        return (1, len(phrase), 0)
    if phrase.casefold() == landmark.target_phrase.casefold():
        return (1, len(phrase), 0)
    return None


def _choose_assignments(
    candidates: list[tuple[PerceptionTask, str, tuple[int, int]]],
    original_landmarks: tuple[InstructionLandmark, ...],
) -> dict[int, tuple[str, tuple[int, int], PerceptionTask]]:
    """One best SGLD query per original C-arm landmark.

    The C-arm landmark list is never extended.  A query with no safe anchor is
    left unconverted, and the original C-arm query remains in place.
    """
    assignments: dict[int, tuple[str, tuple[int, int], PerceptionTask]] = {}
    scores: dict[int, tuple[int, int, int]] = {}
    for task, phrase, span in candidates:
        best_index: int | None = None
        best_score: tuple[int, int, int] | None = None
        for index, landmark in enumerate(original_landmarks):
            score = _mapping_score(span, phrase, landmark)
            if score is None:
                continue
            if best_score is None or score > best_score:
                best_index = index
                best_score = score
        if best_index is None or best_score is None:
            continue
        previous = scores.get(best_index)
        if previous is not None and previous >= best_score:
            continue
        scores[best_index] = best_score
        assignments[best_index] = (phrase, span, task)
    return assignments


def adapt_landmark_queries(
    instruction: str,
    original: InstructionLandmarks,
    *,
    enabled: bool = True,
    decompose: Callable[[str], InstructionParse] = decompose_instruction,
    compile_queries_fn: Callable[[InstructionParse], CompiledQueries] = (
        compile_queries
    ),
) -> SGLDQueryAdaptation:
    """Run SGLD once and adapt the C-arm landmark query strings.

    ``enabled=False`` is a pure pass-through: no SGLD call is made and the
    returned landmarks are the original object unchanged.
    """
    diagnostic = _base_diagnostic(original, enabled=enabled)
    if not enabled:
        return SGLDQueryAdaptation(landmarks=original, diagnostic=diagnostic)

    if not isinstance(instruction, str) or not instruction.strip():
        return _fallback(original, diagnostic, "empty_instruction")
    if original.instruction != instruction:
        return _fallback(
            original, diagnostic, "original_instruction_mismatch",
        )

    diagnostic["sgld_parse_calls"] = 1
    try:
        parse = decompose(instruction)
        if not isinstance(parse, InstructionParse):
            return _fallback(
                original, diagnostic, "invalid_sgld_parse",
                error=f"unexpected parse type {type(parse).__name__}",
            )
        compiled = compile_queries_fn(parse)
        if not isinstance(compiled, CompiledQueries):
            return _fallback(
                original, diagnostic, "invalid_sgld_compile",
                error=f"unexpected compiled type {type(compiled).__name__}",
                parse=parse,
            )
        if (
            parse.raw_instruction != instruction
            or compiled.raw_instruction != instruction
        ):
            return _fallback(
                original, diagnostic, "sgld_instruction_mismatch",
                error="SGLD changed the original instruction",
                parse=parse,
                compiled=compiled,
            )
    except Exception as exc:  # noqa: BLE001 - SGLD must never break navigation
        logger.warning(
            "instruction decomposition failed; keeping the original C-arm "
            "landmark queries: %s", exc,
        )
        return _fallback(
            original, diagnostic, "sgld_parse_error",
            error=f"{type(exc).__name__}: {exc}",
        )

    try:
        issues = list(parse.validate()) + list(compiled.validate())
    except Exception as exc:  # noqa: BLE001 - validation must never break nav
        return _fallback(
            original, diagnostic, "sgld_validation_error",
            error=f"{type(exc).__name__}: {exc}",
            parse=parse,
            compiled=compiled,
        )
    if issues:
        return _fallback(
            original, diagnostic, "sgld_validation_error",
            error="; ".join(issues[:5]),
            parse=parse,
            compiled=compiled,
        )

    try:
        candidates: list[tuple[PerceptionTask, str, tuple[int, int]]] = []
        rejected: list[dict[str, Any]] = []
        for task in compiled.tasks:
            if task.task_type not in _QUERY_TASK_TYPES:
                continue
            safe = _safe_query_phrase(instruction, parse, task)
            if safe is None:
                rejected.append({
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "query_text": task.query_text,
                    "reason": "unsafe_query_conversion",
                })
                continue
            phrase, span = safe
            candidates.append((task, phrase, span))

        diagnostic["sgld_landmark_queries"] = [
            phrase for _task, phrase, _span in candidates
        ]
        # The compiler keeps attributes separate from ``query_text``.  Record
        # them so the audit can show that source attributes were neither
        # invented nor silently turned into object categories.
        diagnostic["sgld_landmark_attributes"] = [
            [attribute.text for attribute in task.attributes]
            for task, _phrase, _span in candidates
        ]
        diagnostic["sgld_rejected_queries"] = rejected
    except Exception as exc:  # noqa: BLE001 - conversion must never break nav
        return _fallback(
            original, diagnostic, "sgld_conversion_error",
            error=f"{type(exc).__name__}: {exc}",
            parse=parse,
            compiled=compiled,
        )

    diagnostic["sgld_query_count"] = len(candidates)
    if not candidates:
        return _fallback(
            original, diagnostic, "no_sgld_queries",
            parse=parse,
            compiled=compiled,
        )
    if not original.landmarks:
        diagnostic["sgld_unmapped_query_count"] = len(candidates)
        return _fallback(
            original, diagnostic, "no_original_landmarks",
            parse=parse,
            compiled=compiled,
        )

    try:
        assignments = _choose_assignments(candidates, original.landmarks)
    except Exception as exc:  # noqa: BLE001 - conversion must never break nav
        return _fallback(
            original, diagnostic, "sgld_conversion_error",
            error=f"{type(exc).__name__}: {exc}",
            parse=parse,
            compiled=compiled,
        )
    if not assignments:
        diagnostic["sgld_unmapped_query_count"] = len(candidates)
        return _fallback(
            original, diagnostic, "no_safe_query_conversion",
            parse=parse,
            compiled=compiled,
        )

    updated: list[InstructionLandmark] = []
    changed = 0
    for index, landmark in enumerate(original.landmarks):
        assignment = assignments.get(index)
        if assignment is None:
            updated.append(landmark)
            continue
        phrase, span, _task = assignment
        if phrase == landmark.grounding_query:
            # The query string is unchanged; do not rewrite the landmark or
            # count this as an SGLD-applied query.
            updated.append(landmark)
            continue
        changed += 1
        updated.append(replace(
            landmark,
            grounding_query=phrase,
            grounding_query_span=span,
        ))

    diagnostic["sgld_mapped_query_count"] = len(assignments)
    diagnostic["sgld_applied_query_count"] = changed
    diagnostic["sgld_unmapped_query_count"] = len(candidates) - len(assignments)

    if changed == 0:
        return _fallback(
            original, diagnostic, "no_query_change",
            parse=parse,
            compiled=compiled,
        )

    adapted = InstructionLandmarks(
        instruction=original.instruction,
        landmarks=tuple(updated),
        source="sgld_query_adapter",
        parser=original.parser,
    )
    diagnostic["effective_landmark_queries"] = _landmark_queries(adapted)
    return SGLDQueryAdaptation(
        landmarks=adapted,
        diagnostic=diagnostic,
        parse=parse,
        compiled=compiled,
    )


__all__ = ["SGLDQueryAdaptation", "adapt_landmark_queries"]
