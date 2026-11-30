"""On-demand open-vocabulary fallback for the frozen Local Graph (C) arm.

The C arm already turns instruction landmarks that the fixed YOLO11 detector
can see into a current-RGB ``[Navigation Memory]`` card.  Some instructions use
open-vocabulary landmarks (``gray plaque``, ``red carpet``, ``double doors``)
that the fixed class vocabulary cannot cover.  This module adds exactly one
piece of evidence when, and only when, the complete original C path produced no
usable Prompt context:

* parse the original instruction once per Episode with the existing
  deterministic ``instruction_landmarks`` parser;
* validate a bounded set of verbatim queries (no relative-direction or ordinal
  concepts, no action/conjunction/negation-only phrases);
* run a local YOLO-World detector on the current RGB frame at the existing
  ``memory_extract_every_n_steps`` schedule;
* describe the single best real detection in the existing L1 card style.

It never constructs an L3 object, never mints an L1 Evidence ID, never writes
the spatial map, never uses OCR, and never runs a second model input build.
The original C path remains authoritative: a C-group context, even one that is
later rejected by the final Prompt audit, suppresses OVF for that Step.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from lightnav.memory.instruction_landmarks import (
    _CONJUNCTIONS,
    _DETERMINERS,
    _OBJECT_MODIFIERS,
    _PREPOSITIONS,
    _SPATIAL_NOUNS,
    _VERBS,
    parse_instruction_landmarks,
)
from lightnav.memory.local_graph_fusion import _camera_sector, _plain_label
from lightnav.memory.schemas import LayerMemoryItem, MemoryContext, ObservationEvidence

logger = logging.getLogger(__name__)

HEADER = "[Navigation Memory]"
MAX_QUERIES = 8
_SOURCE = "yolo_world_open_vocab"
_QUERY_TOKEN_RE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)
#: Words that may sit between the object head and an adjacent attribute span.
_ATTRIBUTE_GAP_WORDS = frozenset({
    "with", "covered", "in", "on", "of", "that", "has", "have", "having",
})
#: Trailing participles/connectors are grammar, not part of the object name.
_TRAILING_CONNECTOR_WORDS = frozenset({
    "covered", "surrounded", "made", "painted", "decorated", "lined",
    "filled", "with", "in", "on", "of", "that", "which", "has", "have",
    "having", "and", "or", "again",
})
_RELATIVE_OR_ORDER_WORDS = _SPATIAL_NOUNS | _OBJECT_MODIFIERS
_NEGATIONS = frozenset({"not", "no", "never", "without"})
_NEGATION_CUES = frozenset({
    "not", "no", "never", "without", "none", "neither", "nor", "cannot",
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont",
    "cant", "couldnt", "shouldnt", "wouldnt",
})
#: Explicit "this text is printed on the object" introductions.  A phrase that
#: contains one may be split into a physical prefix plus an unverified text
#: constraint; characters are never removed without such a marker.
_TEXT_MARKER_RE = re.compile(
    r"\b(saying|says|say|reads|read|reading|written|labeled|labelled|marked)\b",
    re.IGNORECASE,
)
#: Closed-class words that cannot carry a physical-object query on their own.
_FUNCTION_WORDS = frozenset({
    "am", "is", "are", "was", "were", "be", "been", "being",
    "will", "would", "shall", "should", "could", "may", "might",
    "must", "do", "does", "did", "done", "doing", "has", "have", "had",
    "having", "where", "which", "who", "whom", "whose", "what", "how",
    "why", "if", "because", "though", "although", "unless", "while", "when",
    "just", "really", "very", "also", "too", "only", "even", "there", "here",
    "now", "today", "later", "soon", "already", "still",
})
#: Observation verbs; standalone forms are commands, not detector classes.
_OBSERVATION_VERBS = frozenset({
    "see", "sees", "seen", "seeing", "notice", "notices", "noticed",
    "saying", "says", "say", "reads", "read", "reading", "written",
    "labeled", "labelled", "marked", "writing", "writes",
})
#: Speech/reading verbs are verbs even inside a multi-word parser run.  The
#: remaining observation words can also be physical modifiers ("notice board",
#: "reading room", "marked door"), so only their standalone form is rejected.
_SPEECH_VERBS = frozenset({
    "say", "says", "saying", "reads", "read", "see", "sees", "seen", "seeing",
})
#: Bare route/abstract nouns are not physical objects a detector can localize.
_ROUTE_NOUNS = frozenset({"path", "way", "route"})
#: Modifiers that make "way" a route description rather than a physical
#: compound such as "entry way", "hall way" or "stair way".
_ROUTE_QUALIFIERS = frozenset({
    "correct", "wrong", "right", "left", "shortest", "fastest", "longest",
    "short", "long", "same", "other", "proper", "best", "good", "quick",
    "quickest", "direct", "easiest", "only",
})
#: Generic nouns that need a physical head elsewhere in the phrase.
_GENERIC_NON_ENTITY_NOUNS = frozenset({
    "set", "sets", "thing", "things", "stuff", "object", "objects", "item", "items",
    "place", "places", "spot", "spots", "one", "ones",
})
#: Only these two-letter tokens are accepted as physical labels; every other
#: two-letter token without a grammatical role is treated as a fragment.
_SHORT_ENTITY_WORDS = frozenset({"tv", "pc", "ac"})
_MODAL_WORDS = frozenset({
    "can", "may", "might", "must", "will", "would", "shall", "should", "could",
})
_NEGATION_SCOPE_WORDS = 8
#: Leading modifiers can be glued to a physical phrase by the parser.
_LEADING_MODIFIER_WORDS = frozenset({
    "only", "just", "really", "very", "also", "too", "even",
})
#: A copula after a legal physical prefix is grammar, not the object name.
_COPULA_WORDS = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
})
#: Plural-only heads: a naive suffix strip would create a non-word.
_PLURAL_ONLY_HEADS = frozenset({
    "shorts", "pants", "trousers", "scissors", "pliers", "tongs", "clothes",
})
_MAX_QUERY_CHARS = 64
_MAX_QUERY_WORDS = 12


@dataclass(frozen=True)
class OpenVocabFallbackConfig:
    """The minimum OVF configuration; schedule and threshold reuse C-group values."""

    enabled: bool = False
    model_path: str = ""
    device: str = "cpu"
    every_n_steps: int = 5
    confidence: float = 0.25
    max_queries: int = MAX_QUERIES

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("ovf enabled must be a boolean")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("ovf device must be a nonempty string")
        if not isinstance(self.every_n_steps, int) or self.every_n_steps < 1:
            raise ValueError("ovf every_n_steps must be a positive integer")
        if (
            not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0.0 < float(self.confidence) <= 1.0
        ):
            raise ValueError("ovf confidence must be finite and in (0, 1]")
        if (
            not isinstance(self.max_queries, int)
            or not 1 <= self.max_queries <= MAX_QUERIES
        ):
            raise ValueError(
                f"ovf max_queries must be an integer in [1, {MAX_QUERIES}]"
            )
        if self.enabled and (not isinstance(self.model_path, str) or not self.model_path):
            raise ValueError("ovf model_path is required when OVF is enabled")


@dataclass(frozen=True)
class OpenVocabDetection:
    """One real detector output; no OCR, distance or world coordinate is added."""

    query: str
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class OpenVocabCandidate:
    """The one current-RGB evidence item allowed for a Step."""

    query: str
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    sector: str
    evidence_id: str
    text: str
    context: MemoryContext


class OpenVocabDetector(Protocol):
    """Minimal detector interface used by the fallback and its CPU tests."""

    def set_queries(self, queries: Sequence[str]) -> None:
        """Set and cache the Episode's open-vocabulary query embeddings."""

    def detect(
        self, rgb: np.ndarray, queries: Sequence[str],
    ) -> Sequence[OpenVocabDetection]:
        """Return detections for one HWC uint8 RGB frame."""


@dataclass(frozen=True)
class OpenVocabQuerySet:
    """Bounded queries and the audit trail of every source occurrence."""

    queries: tuple[str, ...]
    rejected: tuple[dict[str, Any], ...]
    source: str
    accepted: tuple[dict[str, Any], ...] = ()
    negated: tuple[dict[str, Any], ...] = ()
    text_constraints: tuple[dict[str, Any], ...] = ()
    ambiguities: tuple[dict[str, Any], ...] = ()


def _clean_phrase(value: str) -> str:
    """Drop edge punctuation and trailing grammar without inventing text."""
    phrase = " ".join(str(value).strip().split())
    phrase = phrase.strip(" \t\r\n.,;:!?\"'()[]{}")
    words = phrase.split()
    while words and words[-1].casefold() in _TRAILING_CONNECTOR_WORDS:
        words.pop()
    phrase = " ".join(words).strip(" \t\r\n.,;:!?\"'()[]{}")
    return phrase


def _query_words(phrase: str) -> list[str]:
    return [match.group(0).casefold() for match in _QUERY_TOKEN_RE.finditer(phrase)]


def _strip_leading_determiners(phrase: str) -> str:
    """Drop leading ``the/a/an`` from a recovered phrase, never from its head."""
    words = list(_QUERY_TOKEN_RE.finditer(phrase))
    while len(words) > 1 and words[0].group(0).casefold() in _DETERMINERS:
        phrase = phrase[words[0].end():].lstrip()
        words = list(_QUERY_TOKEN_RE.finditer(phrase))
    return phrase


def _leading_modifier_prefix(phrase: str) -> str | None:
    """Strip leading intensifiers/adverbs from a physical phrase."""
    candidate = _strip_leading_determiners(phrase)
    words = list(_QUERY_TOKEN_RE.finditer(candidate))
    changed = False
    while words and words[0].group(0).casefold() in _LEADING_MODIFIER_WORDS:
        candidate = candidate[words[0].end():].lstrip()
        words = list(_QUERY_TOKEN_RE.finditer(candidate))
        changed = True
    if not changed or not candidate:
        return None
    return _strip_leading_determiners(_clean_phrase(candidate))


def _copula_prefix(phrase: str) -> str | None:
    """Return the legal physical prefix before a copula/auxiliary."""
    words = list(_QUERY_TOKEN_RE.finditer(phrase))
    for index, word in enumerate(words):
        if word.group(0).casefold() not in _COPULA_WORDS:
            continue
        if index == 0:
            return None
        prefix = _strip_leading_determiners(
            _clean_phrase(phrase[:word.start()])
        )
        return prefix or None
    return None


def _legality_reason(phrase: str, instruction: str) -> str | None:
    """Return a rejection reason, or ``None`` for a legal verbatim object query.

    The filter is intentionally lexical and closed-class.  It rejects phrases
    that cannot denote a physical object (actions, function words, fragments,
    route descriptions, relative order concepts, printed text) but it does not
    carry a list of valid object categories, so architectural landmarks such as
    ``room``, ``hallway``, ``wall``, ``floor`` and ``ceiling`` stay legal.
    """
    if not phrase:
        return "empty_query"
    if phrase not in instruction:
        return "not_verbatim_instruction_span"
    if len(phrase) > _MAX_QUERY_CHARS:
        return "query_too_long"
    raw_words = [match.group(0) for match in _QUERY_TOKEN_RE.finditer(phrase)]
    words = [word.casefold() for word in raw_words]
    if not words:
        return "no_object_content"
    if len(words) > _MAX_QUERY_WORDS:
        return "too_many_words"
    if len(words) > 1 and words[0] in _SPEECH_VERBS and _TEXT_MARKER_RE.search(phrase):
        return "textual_content_not_physical_object"
    if any(word in _VERBS or word in _SPEECH_VERBS for word in words):
        return "action_word"
    if len(words) == 1 and words[0] in _OBSERVATION_VERBS:
        return "action_word"
    if len(words) == 1 and words[0] in _MODAL_WORDS:
        return "function_word"
    if (
        len(words) > 1
        and words[0] in _MODAL_WORDS
        and (
            words[1] in _VERBS
            or words[1] in _SPEECH_VERBS
            or words[1] in _COPULA_WORDS
        )
    ):
        return "function_word"
    if any(word in _CONJUNCTIONS for word in words):
        return "conjunction"
    if any(word in _NEGATIONS or word in _NEGATION_CUES for word in words):
        return "negation"
    if any(word in _FUNCTION_WORDS for word in words):
        return "function_word"
    if any(word in _GENERIC_NON_ENTITY_NOUNS for word in words):
        return "non_entity_noun"
    if words[-1] in _ROUTE_NOUNS:
        if words[-1] == "way" and len(words) > 1:
            prefix_words = words[:-1]
            if not all(
                word in _ROUTE_QUALIFIERS
                or word in _FUNCTION_WORDS
                or word in _DETERMINERS
                or word in _PREPOSITIONS
                for word in prefix_words
            ):
                # "entry way", "hall way", "stair way" are physical compounds,
                # not a route ("the correct way").  Unknown heads are kept
                # conservatively instead of being rejected as route text.
                return None
        return "route_description"
    if any(word in _RELATIVE_OR_ORDER_WORDS for word in words):
        return "relative_spatial_or_order_concept"
    if any(any(char.isdigit() for char in word) for word in words):
        return "textual_content_not_physical_object"
    if any(
        len(word) >= 2
        and word.isupper()
        and word.casefold() not in _SHORT_ENTITY_WORDS
        for word in raw_words
    ):
        # All-uppercase tokens are text on a sign, not a detector class;
        # YOLO-World has no reliable OCR and must not imply that it read it.
        # Acronym-only visual labels are rejected conservatively as well.
        return "textual_content_not_physical_object"
    if any(word in _PREPOSITIONS for word in words[:1] + words[-1:]):
        return "relation_not_object"
    if all(
        word in _DETERMINERS or word in _PREPOSITIONS or word in _FUNCTION_WORDS
        for word in words
    ):
        return "no_object_content"
    if not any(len(word) >= 2 and word.isalpha() for word in words):
        return "no_object_content"
    for word in words:
        if (
            len(word) == 1
            and word not in _DETERMINERS
            and word not in _PREPOSITIONS
            and word not in _CONJUNCTIONS
            and word not in _FUNCTION_WORDS
        ):
            return "fragment"
        if (
            len(word) == 2
            and word not in _SHORT_ENTITY_WORDS
            and word not in _DETERMINERS
            and word not in _PREPOSITIONS
            and word not in _CONJUNCTIONS
            and word not in _FUNCTION_WORDS
        ):
            # "patha nd", "teh" fragments: a short unknown token cannot be the
            # only evidence that a noun is a legal detector class.
            return "fragment"
    return None


def _attribute_gap(gap: str) -> bool:
    """A short connector-only gap can join a head noun and its attribute span."""
    if not gap.strip():
        return True
    if any(char in gap for char in ",;.!?()[]{}"):
        return False
    words = _query_words(gap)
    return bool(words) and all(word in _ATTRIBUTE_GAP_WORDS for word in words)


def _combined_attribute_phrase(
    instruction: str, landmark: Any,
) -> str | None:
    """Join the parsed head noun to adjacent reference attributes, verbatim."""
    base_span = (
        getattr(landmark, "target_object_span", None)
        or getattr(landmark, "target_span", None)
    )
    reference_spans = tuple(getattr(landmark, "reference_spans", ()) or ())
    if base_span is None or not reference_spans:
        return None
    start, end = int(base_span[0]), int(base_span[1])
    joined = False
    for span in sorted(reference_spans, key=lambda item: item[0]):
        ref_start, ref_end = int(span[0]), int(span[1])
        if ref_start < end:
            continue
        if not _attribute_gap(instruction[end:ref_start]):
            break
        end = ref_end
        joined = True
    if not joined:
        return None
    return instruction[start:end]


@dataclass
class _QuerySource:
    """One parser-derived occurrence before legality, negation and de-duplication."""

    phrase: str
    source_phrase: str
    span: tuple[int, int]
    landmark_order: int
    navigation_role: str
    role: str
    group: str
    kind: str
    target_eligible: bool
    derivation: str


@dataclass
class _QueryCandidate:
    """One legal query occurrence; priority is assigned after target recovery."""

    query: str
    source_phrase: str
    span: tuple[int, int]
    landmark_order: int
    navigation_role: str
    role: str
    group: str
    kind: str
    target_eligible: bool
    derivation: str
    priority: int = 0
    source_priority: int = 0


_PRIORITY_FINAL_TARGET = 1
_PRIORITY_FINAL_REFERENCE = 2
_PRIORITY_FINAL_FALLBACK = 3
_PRIORITY_INTERMEDIATE = 4
_PRIORITY_HEAD_FALLBACK = 5
_PRIORITY_LABELS = {
    _PRIORITY_FINAL_TARGET: "final_target",
    _PRIORITY_FINAL_REFERENCE: "final_target_reference_or_attribute",
    _PRIORITY_FINAL_FALLBACK: "conservative_final_fallback",
    _PRIORITY_INTERMEDIATE: "intermediate_landmark",
    _PRIORITY_HEAD_FALLBACK: "head_or_singular_fallback",
}
_KIND_RANK = {"target": 0, "combined": 1, "reference": 2, "recovered": 3, "fallback": 4}
_GENERIC_REGION_NOUNS = frozenset({"room", "house", "home"})


def _phrase_span_in(
    instruction: str, span: tuple[int, int], phrase: str,
) -> tuple[int, int]:
    """Locate the legal phrase inside a parser reference span, if possible."""
    start, end = int(span[0]), int(span[1])
    found = instruction.find(phrase, start, end)
    if found >= 0:
        return found, found + len(phrase)
    # Do not search before ``start``: that could attach this occurrence's
    # negation or priority to an earlier mention of the same phrase.
    # Never search past the source occurrence; a later mention must not lend
    # its span (and therefore its negation/priority) to this one.
    return start, start + len(phrase)


def _record_rejection(
    rejected: list[dict[str, Any]],
    rejected_seen: set[tuple[Any, ...]],
    *,
    query: str,
    reason: str,
    span: tuple[int, int],
    **extra: Any,
) -> None:
    item: dict[str, Any] = {
        "query": query,
        "reason": reason,
        "span": [int(span[0]), int(span[1])],
    }
    item.update(extra)
    key = (query, reason, int(span[0]), int(span[1]))
    if key in rejected_seen:
        return
    rejected_seen.add(key)
    rejected.append(item)


def _negation_scope(
    instruction: str, span: tuple[int, int],
    landmark_spans: Sequence[tuple[int, int]] = (),
) -> dict[str, Any] | None:
    """Return the local negation cue that governs this exact occurrence.

    Scope ends at punctuation, a clause connector, an intervening verb, or an
    earlier parser landmark (the cue already attached to that object).  This
    deliberately stays narrow: only a verb-blocked cue is recorded as
    ambiguous; scope that clearly ended is not widened.
    """
    start = int(span[0])
    boundary = max(instruction.rfind(char, 0, start) for char in ".!?;,")
    segment = instruction[boundary + 1:start]
    tokens = list(_QUERY_TOKEN_RE.finditer(segment))
    cue_index = None
    cue_word = ""
    for index in range(len(tokens) - 1, -1, -1):
        word = tokens[index].group(0).casefold().replace("'", "")
        if word in _NEGATION_CUES:
            cue_index = index
            cue_word = word
            break
    if cue_index is not None:
        between = [
            token.group(0).casefold()
            for token in tokens[cue_index + 1:]
        ]
        blocked_by_verb = any(
            word in _VERBS or word in _OBSERVATION_VERBS
            for word in between
        )
        blocked_by_connector = any(
            word in _CONJUNCTIONS for word in between
        )
        cue = tokens[cue_index]
        scope = {
            "cue": cue_word,
            "cue_span": [boundary + 1 + cue.start(), boundary + 1 + cue.end()],
        }
        if len(between) <= _NEGATION_SCOPE_WORDS:
            if blocked_by_verb or blocked_by_connector:
                # A verb can make the cue govern a whole clause ("do not enter
                # the room with the red carpet"); a conjunction can coordinate
                # a negated list.  Both are ambiguous, so keep the candidate
                # and record why the filter did not act.
                return {
                    **scope,
                    "negated": False,
                    "ambiguous": True,
                    "blocked": True,
                    "between_words": len(between),
                }
            cue_end = boundary + 1 + cue.end()
            earlier_landmark = any(
                cue_end <= int(span_start)
                and int(span_end) <= start
                for span_start, span_end in landmark_spans
            )
            if not earlier_landmark:
                return {**scope, "negated": True}
            # "No red carpet in the hallway": the cue already attached to the
            # earlier landmark, so it does not govern this one.
            return None
    # "the red carpet is not here": a simple postposed copula is unambiguous.
    tail = instruction[int(span[1]):int(span[1]) + 40]
    tail_tokens = list(_QUERY_TOKEN_RE.finditer(tail))[:2]
    if tail_tokens:
        first = tail_tokens[0].group(0).casefold().replace("'", "")
        if first in {"isnt", "arent", "wasnt", "werent", "dont", "doesnt", "didnt"}:
            return {
                "cue": first,
                "cue_span": [
                    int(span[1]) + tail_tokens[0].start(),
                    int(span[1]) + tail_tokens[0].end(),
                ],
                "negated": True,
            }
    if len(tail_tokens) == 2:
        first = tail_tokens[0].group(0).casefold().replace("'", "")
        second = tail_tokens[1].group(0).casefold().replace("'", "")
        if (
            first in {"is", "are", "was", "were"}
            and second in _NEGATION_CUES
        ):
            return {
                "cue": second,
                "cue_span": [
                    int(span[1]) + tail_tokens[1].start(),
                    int(span[1]) + tail_tokens[1].end(),
                ],
                "negated": True,
            }
    return None


def _text_recovery(
    instruction: str, span: tuple[int, int],
) -> tuple[str, tuple[int, int], dict[str, Any]] | None:
    """Split ``physical object saying "TEXT"`` without claiming OCR.

    Only an explicit text-introduction marker authorizes the split; uppercase
    words or digits elsewhere are not truncated.  The printed text is returned
    as an unverified constraint, never as a detector class.
    """
    start, end = int(span[0]), int(span[1])
    window_end = min(len(instruction), end + 80)
    window = instruction[start:window_end]
    # The marker must occur inside the parser's own span.  A later sentence may
    # describe a different object and must not authorize truncating this one.
    marker = _TEXT_MARKER_RE.search(instruction[start:end])
    if marker is None:
        return None
    prefix = _strip_leading_determiners(
        _clean_phrase(window[:marker.start()])
    )
    if not prefix:
        return None
    prefix_offset = window.find(prefix)
    if prefix_offset < 0:
        prefix_offset = 0
    suffix = window[marker.end():]
    suffix_tokens = list(_QUERY_TOKEN_RE.finditer(suffix))
    if (
        suffix_tokens
        and marker.group(0).casefold() in {"marked", "labeled", "labelled", "written"}
        and suffix_tokens[0].group(0).casefold() in {
            "with", "on", "by", "in", "using", "for", "at",
        }
    ):
        # "wall marked with paint" is a physical attribute, not printed text.
        return (
            prefix,
            (start + prefix_offset, start + prefix_offset + len(prefix)),
            {
                "text": "",
                "marker": marker.group(0),
                "source_phrase": prefix,
                "text_marker_phrase": window[:marker.end()].strip(),
                "span": [start + marker.end(), start + marker.end()],
                "verified": False,
                "ocr": False,
            },
        )
    quoted = re.search(r"""["“”]([^"“”]{1,64})["“”]""", suffix)
    if quoted is not None:
        text = quoted.group(1).strip()
        text_offset = marker.end() + quoted.start(1)
    else:
        raw = re.split(r"[.!?;,]", suffix, maxsplit=1)[0]
        raw = re.split(
            r"\b(?:and|then|or|but|stop|wait|turn|go|walk|continue|proceed|"
            r"on|in|at|by|near|with|to|of|for|from|now|today|later|soon|"
            r"again|already|still)\b",
            raw, maxsplit=1, flags=re.IGNORECASE,
        )[0]
        text = _clean_phrase(raw)
        text_offset = marker.end()
        if text:
            found = suffix.find(text)
            if found >= 0:
                text_offset += found
    constraint: dict[str, Any] = {
        "text": text,
        "marker": marker.group(0),
        "source_phrase": prefix,
        "text_marker_phrase": window[:marker.end()].strip(),
        "span": [start + text_offset, start + text_offset + len(text)],
        "verified": False,
        "ocr": False,
    }
    return (
        prefix,
        (start + prefix_offset, start + prefix_offset + len(prefix)),
        constraint,
    )


def _route_recovery(phrase: str) -> str | None:
    """Recover ``red carpet path`` -> ``red carpet`` when the head is a route."""
    matches = list(_QUERY_TOKEN_RE.finditer(phrase))
    if len(matches) < 2:
        return None
    if matches[-1].group(0).casefold() not in _ROUTE_NOUNS:
        return None
    prefix = _strip_leading_determiners(
        _clean_phrase(phrase[:matches[-1].start()])
    )
    if len(_query_words(prefix)) < 2:
        return None
    return prefix


def _singularize(word: str) -> str:
    """Apply only explicit English plural -> singular morphology."""
    lower = word.casefold()
    if not lower.isalpha():
        return word
    if lower in _PLURAL_ONLY_HEADS:
        return word
    if lower.endswith("ies") and len(lower) > 4:
        return f"{word[:-3]}y"
    if lower.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if (
        lower.endswith("s")
        and len(lower) > 3
        and not lower.endswith(("ss", "us", "is", "as", "os", "ses", "ves", "thes"))
    ):
        # The excluded endings include irregular or ambiguous plurals
        # (houses, knives, clothes) where a naive suffix strip would mint a
        # non-word.  A plural head remains a legal detector label by itself.
        return word[:-1]
    return word


def _head_fallback(phrase: str) -> tuple[str, str] | None:
    """Return at most one head/singular query for a legal physical entity."""
    matches = list(_QUERY_TOKEN_RE.finditer(phrase))
    if not matches:
        return None
    words = [match.group(0) for match in matches]
    head = words[-1]
    head_lower = head.casefold()
    if (
        head_lower in _FUNCTION_WORDS
        or head_lower in _VERBS
        or head_lower in _OBSERVATION_VERBS
        or head_lower in _CONJUNCTIONS
        or head_lower in _PREPOSITIONS
        or head_lower in _DETERMINERS
        or head_lower in _GENERIC_NON_ENTITY_NOUNS
        or head_lower in _GENERIC_REGION_NOUNS
        or head_lower in _ROUTE_NOUNS
        or head_lower in _RELATIVE_OR_ORDER_WORDS
    ):
        return None
    if len(words) == 1:
        singular = _singularize(head)
        if singular.casefold() == phrase.casefold():
            return None
        return singular, "singular"
    singular = _singularize(head)
    derivation = "head_noun" if singular.casefold() == head.casefold() else "head_noun_singular"
    query = singular
    if len(query) < 3 and query.casefold() not in _SHORT_ENTITY_WORDS:
        return None
    if query.casefold() == phrase.casefold():
        return None
    return query, derivation


def _candidate_sources(
    instruction: str, parsed: Any,
) -> list[_QuerySource]:
    """Build parser-derived occurrences before any filtering or de-duplication."""
    ordered = parsed.ordered_landmarks
    final_landmark = next(
        (landmark for landmark in reversed(ordered)
         if landmark.navigation_role == "final"),
        None,
    )
    sources: list[_QuerySource] = []
    for landmark in ordered:
        base_span = (
            getattr(landmark, "target_object_span", None)
            or landmark.target_span
        )
        start, end = int(base_span[0]), int(base_span[1])
        is_final = (
            final_landmark is not None
            and landmark.landmark_order == final_landmark.landmark_order
        )
        hosted_by_final = (
            final_landmark is not None
            and landmark.host_index == final_landmark.index
        )
        target_group = (
            "final_target" if is_final
            else "final_reference" if hosted_by_final
            else "other"
        )
        reference_group = (
            "final_reference" if (is_final or hosted_by_final) else "other"
        )
        combined = _combined_attribute_phrase(instruction, landmark)
        if combined:
            sources.append(_QuerySource(
                phrase=combined,
                source_phrase=combined,
                span=(start, start + len(combined)),
                landmark_order=landmark.landmark_order,
                navigation_role=landmark.navigation_role,
                role=landmark.role,
                group=target_group,
                kind="combined",
                target_eligible=landmark.role == "target",
                derivation="attribute_combination",
            ))
        target = _clean_phrase(landmark.target_object)
        if target:
            sources.append(_QuerySource(
                phrase=target,
                source_phrase=landmark.target_object,
                span=(start, end),
                landmark_order=landmark.landmark_order,
                navigation_role=landmark.navigation_role,
                role=landmark.role,
                group=target_group,
                kind="target",
                target_eligible=landmark.role == "target",
                derivation="parser_target",
            ))
        references = tuple(getattr(landmark, "reference_objects", ()) or ())
        reference_spans = tuple(
            getattr(landmark, "reference_spans", ()) or ()
        )
        for index, raw_reference in enumerate(references):
            cleaned = _clean_phrase(raw_reference)
            if not cleaned:
                continue
            span = (
                reference_spans[index]
                if index < len(reference_spans)
                else (start, end)
            )
            sources.append(_QuerySource(
                phrase=cleaned,
                source_phrase=raw_reference,
                span=_phrase_span_in(instruction, span, cleaned),
                landmark_order=landmark.landmark_order,
                navigation_role=landmark.navigation_role,
                role=landmark.role,
                group=reference_group,
                kind="reference",
                target_eligible=False,
                derivation="parser_reference",
            ))
    return sources


def _accepted_detail(candidate: _QueryCandidate) -> dict[str, Any]:
    return {
        "query": candidate.query,
        "source_phrase": candidate.source_phrase,
        "derivation": candidate.derivation,
        "priority": candidate.priority,
        "priority_label": _PRIORITY_LABELS[candidate.priority],
        "navigation_role": candidate.navigation_role,
        "landmark_order": candidate.landmark_order,
        "span": [int(candidate.span[0]), int(candidate.span[1])],
    }


def _normalize_source(
    source: _QuerySource,
    instruction: str,
    *,
    accepted: list[_QueryCandidate],
    rejected: list[dict[str, Any]],
    rejected_seen: set[tuple[Any, ...]],
    negated: list[dict[str, Any]],
    text_constraints: list[dict[str, Any]],
    ambiguities: list[dict[str, Any]],
    landmark_spans: Sequence[tuple[int, int]],
) -> None:
    phrase = _clean_phrase(source.phrase)
    if not phrase:
        _record_rejection(
            rejected, rejected_seen,
            query=phrase, reason="empty_query", span=source.span,
            source_phrase=source.source_phrase,
        )
        return
    negation = _negation_scope(instruction, source.span, landmark_spans)
    if negation is not None and not negation.get("negated"):
        item = {
            "query": phrase,
            "source_phrase": source.source_phrase,
            "span": [int(source.span[0]), int(source.span[1])],
            "cue": negation["cue"],
            "cue_span": negation["cue_span"],
            "reason": "negation_scope_ambiguous",
            "blocked": bool(negation.get("blocked")),
            "between_words": int(negation.get("between_words", 0)),
        }
        if item not in ambiguities:
            ambiguities.append(item)
    if negation is not None and negation.get("negated"):
        item = {
            "query": phrase,
            "source_phrase": source.source_phrase,
            "reason": "local_negation_scope",
            "span": [int(source.span[0]), int(source.span[1])],
            "cue": negation["cue"],
            "cue_span": negation["cue_span"],
        }
        if item not in negated:
            negated.append(item)
        _record_rejection(
            rejected, rejected_seen,
            query=phrase, reason="local_negation_scope", span=source.span,
            cue=negation["cue"], cue_span=negation["cue_span"],
            source_phrase=source.source_phrase,
        )
        return

    reason = _legality_reason(phrase, instruction)
    recovered = (
        _text_recovery(instruction, source.span)
        if source.role == "target" and source.kind in {"target", "combined"}
        else None
    )
    if recovered is not None:
        prefix, prefix_span, constraint = recovered
        if _legality_reason(prefix, instruction) is None:
            has_text = bool(constraint.get("text"))
            original_reason = (
                "textual_content_not_physical_object" if has_text
                else "physical_attribute_prefix"
            )
            derivation = "text_prefix" if has_text else "physical_attribute_prefix"
            _record_rejection(
                rejected, rejected_seen,
                query=phrase, reason=original_reason,
                span=source.span,
                source_phrase=source.source_phrase,
                recovered_query=prefix, derivation=derivation,
            )
            constraint = dict(constraint)
            constraint["physical_query"] = prefix
            if has_text and constraint not in text_constraints:
                text_constraints.append(constraint)
            accepted.append(_QueryCandidate(
                query=prefix,
                source_phrase=source.source_phrase,
                span=prefix_span,
                landmark_order=source.landmark_order,
                navigation_role=source.navigation_role,
                role=source.role,
                group=source.group,
                kind=source.kind,
                target_eligible=source.target_eligible,
                derivation=derivation,
            ))
            return
        _record_rejection(
            rejected, rejected_seen,
            query=phrase,
            reason=(
                "textual_content_not_physical_object"
                if constraint.get("text")
                else "physical_attribute_prefix"
            ),
            span=source.span,
            source_phrase=source.source_phrase,
            recovered_query=None,
        )
        return

    if reason is None:
        accepted.append(_QueryCandidate(
            query=phrase,
            source_phrase=source.source_phrase,
            span=source.span,
            landmark_order=source.landmark_order,
            navigation_role=source.navigation_role,
            role=source.role,
            group=source.group,
            kind=source.kind,
            target_eligible=source.target_eligible,
            derivation=source.derivation,
        ))
        return

    if reason == "route_description":
        prefix = _route_recovery(phrase)
        if prefix is not None:
            prefix_span = _phrase_span_in(instruction, source.span, prefix)
            if _legality_reason(prefix, instruction) is None:
                _record_rejection(
                    rejected, rejected_seen,
                    query=phrase, reason=reason, span=source.span,
                    source_phrase=source.source_phrase,
                    recovered_query=prefix, derivation="route_prefix",
                )
                accepted.append(_QueryCandidate(
                    query=prefix,
                    source_phrase=source.source_phrase,
                    span=prefix_span,
                    landmark_order=source.landmark_order,
                    navigation_role=source.navigation_role,
                    role=source.role,
                    group=source.group,
                    kind=source.kind,
                    target_eligible=source.target_eligible,
                    derivation="route_prefix",
                ))
                return

    if reason == "function_word":
        for helper, derivation in (
            (_leading_modifier_prefix, "leading_modifier_prefix"),
            (_copula_prefix, "copula_prefix"),
        ):
            prefix = helper(phrase)
            if prefix is None or _legality_reason(prefix, instruction) is not None:
                continue
            _record_rejection(
                rejected, rejected_seen,
                query=phrase, reason=reason, span=source.span,
                source_phrase=source.source_phrase,
                recovered_query=prefix, derivation=derivation,
            )
            accepted.append(_QueryCandidate(
                query=prefix,
                source_phrase=source.source_phrase,
                span=_phrase_span_in(instruction, source.span, prefix),
                landmark_order=source.landmark_order,
                navigation_role=source.navigation_role,
                role=source.role,
                group=source.group,
                kind=source.kind,
                target_eligible=source.target_eligible,
                derivation=derivation,
            ))
            return

    _record_rejection(
        rejected, rejected_seen,
        query=phrase, reason=reason, span=source.span,
        source_phrase=source.source_phrase,
    )


def extract_open_vocab_queries(
    instruction: str, *, max_queries: int = MAX_QUERIES,
) -> OpenVocabQuerySet:
    """Extract bounded, target-preserving OVF queries from one instruction.

    The existing landmark parser supplies occurrences and roles.  This function
    then applies occurrence-local negation, recovers physical prefixes from
    explicit text descriptions, rejects non-entity phrases, assigns the
    target-preserving budget priority, and only then de-duplicates and caps the
    final list.  It never changes detection ranking or performs a second model
    call.
    """
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")
    if not isinstance(max_queries, int) or max_queries < 1:
        raise ValueError("max_queries must be a positive integer")
    max_queries = min(max_queries, MAX_QUERIES)
    parsed = parse_instruction_landmarks(instruction)
    sources = _candidate_sources(instruction, parsed)
    landmark_spans: list[tuple[int, int]] = []
    for landmark in parsed.ordered_landmarks:
        base_span = (
            getattr(landmark, "target_object_span", None)
            or landmark.target_span
        )
        landmark_spans.append((int(base_span[0]), int(base_span[1])))
    accepted: list[_QueryCandidate] = []
    rejected: list[dict[str, Any]] = []
    rejected_seen: set[tuple[Any, ...]] = set()
    negated: list[dict[str, Any]] = []
    text_constraints: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []
    for source in sources:
        _normalize_source(
            source, instruction,
            accepted=accepted, rejected=rejected, rejected_seen=rejected_seen,
            negated=negated, text_constraints=text_constraints,
            ambiguities=ambiguities, landmark_spans=landmark_spans,
        )

    ordered = parsed.ordered_landmarks
    final_landmark = next(
        (landmark for landmark in reversed(ordered)
         if landmark.navigation_role == "final"),
        None,
    )
    if not any(candidate.group == "final_target" for candidate in accepted):
        # The parser's ``final`` flag is only a last-target heuristic.  If that
        # group has no legal physical entity (for example a bare "path"), keep
        # the nearest preceding legal target as a conservative fallback instead
        # of promoting an arbitrary object or the route word itself.
        final_order = (
            final_landmark.landmark_order if final_landmark is not None else None
        )
        fallback_candidates = [
            candidate for candidate in accepted
            if candidate.target_eligible
            and candidate.group == "other"
            and (final_order is None or candidate.landmark_order < final_order)
        ]
        if fallback_candidates:
            fallback_order = max(
                candidate.landmark_order for candidate in fallback_candidates
            )
            for candidate in accepted:
                if (
                    candidate.target_eligible
                    and candidate.group == "other"
                    and candidate.landmark_order == fallback_order
                ):
                    candidate.group = "final_fallback"

    group_priority = {
        "final_target": _PRIORITY_FINAL_TARGET,
        "final_reference": _PRIORITY_FINAL_REFERENCE,
        "final_fallback": _PRIORITY_FINAL_FALLBACK,
        "other": _PRIORITY_INTERMEDIATE,
        "head_fallback": _PRIORITY_HEAD_FALLBACK,
    }
    for candidate in accepted:
        candidate.priority = group_priority[candidate.group]
        candidate.source_priority = candidate.priority

    primary = list(accepted)
    for candidate in primary:
        fallback = _head_fallback(candidate.query)
        if fallback is None:
            continue
        fallback_query, derivation = fallback
        if fallback_query.casefold() not in instruction.casefold():
            continue
        accepted.append(_QueryCandidate(
            query=fallback_query,
            source_phrase=candidate.query,
            span=candidate.span,
            landmark_order=candidate.landmark_order,
            navigation_role=candidate.navigation_role,
            role=candidate.role,
            group="head_fallback",
            kind="fallback",
            target_eligible=False,
            derivation=derivation,
            priority=_PRIORITY_HEAD_FALLBACK,
            source_priority=candidate.priority,
        ))

    accepted.sort(key=lambda candidate: (
        candidate.priority,
        candidate.source_priority,
        candidate.landmark_order,
        candidate.span[0],
        _KIND_RANK.get(candidate.kind, 9),
        candidate.query.casefold(),
    ))
    selected: list[_QueryCandidate] = []
    seen: dict[str, _QueryCandidate] = {}
    for candidate in accepted:
        normalized = candidate.query.casefold()
        if normalized in seen:
            kept = seen[normalized]
            _record_rejection(
                rejected, rejected_seen,
                query=candidate.query, reason="duplicate_query",
                span=candidate.span,
                source_phrase=candidate.source_phrase,
                kept_query=kept.query,
                kept_priority=kept.priority,
                derivation=candidate.derivation,
            )
            continue
        if len(selected) >= max_queries:
            _record_rejection(
                rejected, rejected_seen,
                query=candidate.query, reason="query_limit",
                span=candidate.span,
                source_phrase=candidate.source_phrase,
                priority=candidate.priority,
                derivation=candidate.derivation,
            )
            continue
        seen[normalized] = candidate
        selected.append(candidate)
    if not parsed.landmarks:
        rejected.append({"query": "", "reason": "no_parsed_landmarks"})
    return OpenVocabQuerySet(
        queries=tuple(candidate.query for candidate in selected),
        rejected=tuple(rejected),
        source=parsed.source,
        accepted=tuple(_accepted_detail(candidate) for candidate in selected),
        negated=tuple(negated),
        text_constraints=tuple(text_constraints),
        ambiguities=tuple(ambiguities),
    )

def _preflight_yolo_world_assets(model_path: Path) -> None:
    """Fail before YOLO-World can auto-install CLIP or download text weights."""
    if importlib.util.find_spec("ultralytics") is None:
        raise RuntimeError(
            "OVF requires the optional ultralytics package; install the project's "
            "yolo11 extra in the preparation environment"
        )
    if importlib.util.find_spec("clip") is None:
        raise RuntimeError(
            "OVF requires the CLIP text-encoder package used by YOLO-World "
            "(ultralytics would otherwise auto-install git+https://github.com/"
            "ultralytics/CLIP.git at set_classes()); install it explicitly and retry"
        )
    try:
        import clip  # noqa: F401 - pre-import prevents the auto-install branch
    except Exception as exc:  # noqa: BLE001 - report the exact preparation failure
        raise RuntimeError(f"OVF could not import the local CLIP package: {exc}") from exc
    try:
        from ultralytics import YOLOWorld
    except ImportError as exc:
        raise RuntimeError(
            "OVF requires an ultralytics version that exposes YOLOWorld"
        ) from exc
    if not callable(getattr(YOLOWorld, "set_classes", None)):
        raise RuntimeError("the installed YOLOWorld class has no set_classes()")
    try:
        from ultralytics.utils import WEIGHTS_DIR
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"OVF could not locate the ultralytics weights directory: {exc}") from exc
    clip_weight = Path(WEIGHTS_DIR) / "clip" / "ViT-B-32.pt"
    if not clip_weight.is_file():
        raise RuntimeError(
            "OVF needs the YOLO-World CLIP ViT-B/32 text-encoder weight already on "
            f"disk (expected {clip_weight}); no download is attempted by LightNav"
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"local YOLO-World weights not found: {model_path}")


def preflight_open_vocab_assets(config: OpenVocabFallbackConfig) -> None:
    """Validate local OVF assets before any navigation engine is loaded.

    This performs no model construction, no CLIP encoding and no download.  It
    is safe to call from the evaluation startup path.
    """
    if not config.enabled:
        return
    path = Path(config.model_path).expanduser()
    if path.suffix.lower() != ".pt":
        raise ValueError(f"YOLO-World model must be a local .pt file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"local YOLO-World weights not found: {path}")
    _preflight_yolo_world_assets(path)


class YoloWorldDetector:
    """Thin local-only adapter around Ultralytics ``YOLOWorld``.

    Ultralytics interprets NumPy inputs as BGR, so the caller's RGB frame is
    converted transiently, exactly as the existing YOLO11 extractor does.  The
    image is never saved or retained.
    """

    def __init__(
        self,
        config: OpenVocabFallbackConfig,
        *,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        path = Path(config.model_path).expanduser()
        if path.suffix.lower() != ".pt":
            raise ValueError(f"YOLO-World model must be a local .pt file: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"local YOLO-World weights not found: {path}")
        if model_factory is None:
            _preflight_yolo_world_assets(path)
            try:
                from ultralytics import YOLOWorld
            except ImportError as exc:
                raise RuntimeError(
                    "OVF requires the optional ultralytics package"
                ) from exc
            model_factory = YOLOWorld
        self.model_path = path
        self.device = config.device
        self.confidence = float(config.confidence)
        self._model = model_factory(str(path))
        task = getattr(self._model, "task", "detect")
        if task != "detect":
            raise RuntimeError(f"YOLO-World model must have detection task, got {task!r}")
        if not callable(getattr(self._model, "set_classes", None)):
            raise RuntimeError("YOLO-World model does not expose set_classes()")
        self._queries: tuple[str, ...] = ()

    def set_queries(self, queries: Sequence[str]) -> None:
        normalized = tuple(str(query) for query in queries)
        if normalized == self._queries:
            return
        self._model.set_classes(list(normalized))
        self._queries = normalized

    def detect(
        self, rgb: np.ndarray, queries: Sequence[str],
    ) -> Sequence[OpenVocabDetection]:
        active = tuple(str(query) for query in queries)
        if active != self._queries:
            self.set_queries(active)
        bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
        results = self._model.predict(
            source=bgr, device=self.device, conf=self.confidence,
            verbose=False, save=False,
        )
        return self._parse_results(results, active)

    def _parse_results(
        self, results: Any, queries: Sequence[str],
    ) -> list[OpenVocabDetection]:
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        classes = self._as_list(boxes.cls)
        confidences = self._as_list(boxes.conf)
        if len(classes) != len(confidences):
            raise ValueError("YOLO-World result has mismatched class/confidence counts")
        raw_xyxy = getattr(boxes, "xyxy", None)
        if raw_xyxy is None:
            raise ValueError("YOLO-World result has no boxes")
        coordinates = self._as_list(raw_xyxy)
        if len(coordinates) != len(classes):
            raise ValueError("YOLO-World result has mismatched box counts")
        names = getattr(result, "names", None)
        if names is None:
            names = getattr(self._model, "names", None)
        lookup = {str(query).casefold(): str(query) for query in queries}
        detections: list[OpenVocabDetection] = []
        for index, (class_value, confidence_value) in enumerate(
            zip(classes, confidences)
        ):
            class_number = float(class_value)
            score = float(confidence_value)
            if (
                not math.isfinite(class_number) or not class_number.is_integer()
                or not math.isfinite(score) or not self.confidence <= score <= 1.0
            ):
                continue
            class_id = int(class_number)
            if isinstance(names, Mapping):
                raw_label = names.get(class_id)
            elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                raw_label = names[class_id]
            elif 0 <= class_id < len(queries):
                raw_label = queries[class_id]
            else:
                raw_label = None
            if not isinstance(raw_label, str) or not raw_label.strip():
                continue
            canonical = lookup.get(raw_label.strip().casefold())
            if canonical is None:
                continue
            values = coordinates[index]
            if len(values) != 4:
                continue
            coords = tuple(float(value) for value in values)
            if not all(math.isfinite(value) for value in coords):
                continue
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            detections.append(OpenVocabDetection(
                query=canonical, label=raw_label.strip(), confidence=score,
                bbox_xyxy=coords,
            ))
        return detections

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        return list(value)


def _valid_rgb(rgb: object) -> tuple[np.ndarray | None, int, int]:
    try:
        array = np.asarray(rgb)
    except Exception:  # noqa: BLE001 - an invalid frame keeps the C behaviour
        return None, 0, 0
    if (
        array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8
        or array.shape[0] < 1 or array.shape[1] < 1
    ):
        return None, 0, 0
    return array, int(array.shape[1]), int(array.shape[0])


def _default_diagnostic(config: OpenVocabFallbackConfig, *, step: int | None) -> dict[str, Any]:
    return {
        "ovf_enabled": bool(config.enabled),
        "ovf_triggered": False,
        "ovf_skip_reason": None,
        "ovf_queries": [],
        "ovf_query_details": [],
        "ovf_rejected_queries": [],
        "ovf_negated_queries": [],
        "ovf_unverified_text_constraints": [],
        "ovf_query_ambiguities": [],
        "ovf_query_source": None,
        "ovf_detection_count": 0,
        "ovf_valid_detection_count": 0,
        "ovf_candidate_formed": False,
        "ovf_selected_query": None,
        "ovf_selected_confidence": None,
        "ovf_selected_bbox": None,
        "ovf_evidence_id": None,
        "ovf_candidate_text": None,
        "ovf_actual_injection": False,
        "ovf_inference_latency_ms": None,
        "ovf_error": None,
        "ovf_step": step,
        "ovf_episode_id": None,
        "ovf_scene_id": None,
        "ovf_rollout_idx": None,
        "ovf_model_path": config.model_path,
        "ovf_device": config.device,
        "ovf_confidence_threshold": config.confidence,
        "ovf_every_n_steps": config.every_n_steps,
        "ovf_max_queries": config.max_queries,
        "ovf_c_group_context_present": False,
        "ovf_c_group_has_candidate": False,
        "ovf_l1_status": None,
        "ovf_l3_candidate_count": 0,
        "ovf_l3_prompt_budget_excluded": False,
        "ovf_l3_skipped_reason": None,
    }


class OpenVocabFallback:
    """Episode-scoped on-demand YOLO-World fallback; disabled by default."""

    def __init__(
        self,
        config: OpenVocabFallbackConfig,
        *,
        detector_factory: Callable[[OpenVocabFallbackConfig], OpenVocabDetector] | None = None,
    ) -> None:
        if not isinstance(config, OpenVocabFallbackConfig):
            raise TypeError("config must be OpenVocabFallbackConfig")
        self.config = config
        self.detector: OpenVocabDetector | None = None
        self._queries: tuple[str, ...] = ()
        self._query_details: tuple[dict[str, Any], ...] = ()
        self._rejected: tuple[dict[str, Any], ...] = ()
        self._negated: tuple[dict[str, Any], ...] = ()
        self._text_constraints: tuple[dict[str, Any], ...] = ()
        self._ambiguities: tuple[dict[str, Any], ...] = ()
        self._query_source: str | None = None
        self._episode_id: str | None = None
        self._scene_id: str | None = None
        self._instruction = ""
        self._rollout_idx = 0
        self._candidate: OpenVocabCandidate | None = None
        self._last_diagnostic = _default_diagnostic(config, step=None)
        if not config.enabled:
            return
        path = Path(config.model_path).expanduser()
        if path.suffix.lower() != ".pt":
            raise ValueError(f"YOLO-World model must be a local .pt file: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"local YOLO-World weights not found: {path}")
        detector = (
            detector_factory(config) if detector_factory is not None
            else YoloWorldDetector(config)
        )
        if not callable(getattr(detector, "set_queries", None)) or not callable(
            getattr(detector, "detect", None)
        ):
            raise TypeError("OVF detector must provide set_queries() and detect()")
        self.detector = detector

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def last_diagnostic(self) -> dict[str, Any]:
        return dict(self._last_diagnostic)

    def reset_episode(
        self,
        *,
        episode_id: str,
        instruction: str,
        scene_id: str | None = None,
        rollout_idx: int = 0,
    ) -> None:
        """Parse and encode the Episode's queries exactly once."""
        self.close_episode()
        self._episode_id = str(episode_id)
        self._scene_id = str(scene_id) if scene_id is not None else str(episode_id)
        self._rollout_idx = int(rollout_idx)
        self._instruction = instruction if isinstance(instruction, str) else ""
        if not self.config.enabled:
            self._last_diagnostic = _default_diagnostic(self.config, step=None)
            self._last_diagnostic.update({
                "ovf_episode_id": self._episode_id,
                "ovf_scene_id": self._scene_id,
                "ovf_rollout_idx": self._rollout_idx,
            })
            return
        query_set = extract_open_vocab_queries(
            self._instruction, max_queries=self.config.max_queries,
        )
        self._queries = query_set.queries
        self._query_details = query_set.accepted
        self._rejected = query_set.rejected
        self._negated = query_set.negated
        self._text_constraints = query_set.text_constraints
        self._ambiguities = query_set.ambiguities
        self._query_source = query_set.source
        self._last_diagnostic = _default_diagnostic(self.config, step=None)
        self._last_diagnostic.update({
            "ovf_episode_id": self._episode_id,
            "ovf_scene_id": self._scene_id,
            "ovf_rollout_idx": self._rollout_idx,
            "ovf_queries": list(self._queries),
            "ovf_query_details": [dict(item) for item in self._query_details],
            "ovf_rejected_queries": [dict(item) for item in self._rejected],
            "ovf_negated_queries": [dict(item) for item in self._negated],
            "ovf_unverified_text_constraints": [
                dict(item) for item in self._text_constraints
            ],
            "ovf_query_ambiguities": [
                dict(item) for item in self._ambiguities
            ],
            "ovf_query_source": self._query_source,
        })
        if self.config.enabled and self._queries and self.detector is not None:
            try:
                self.detector.set_queries(self._queries)
            except Exception as exc:  # noqa: BLE001 - setup must fail before any Step
                raise RuntimeError(
                    "OVF query encoding failed at Episode setup; refusing to run a "
                    f"silently non-OVF arm: {type(exc).__name__}: {exc}"
                ) from exc

    def close_episode(self) -> None:
        """Clear queries and the candidate cache so no text crosses Episodes."""
        self._queries = ()
        self._query_details = ()
        self._rejected = ()
        self._negated = ()
        self._text_constraints = ()
        self._ambiguities = ()
        self._query_source = None
        self._episode_id = None
        self._scene_id = None
        self._instruction = ""
        self._rollout_idx = 0
        self._candidate = None
        self._last_diagnostic = _default_diagnostic(self.config, step=None)

    def begin_step(self, step: int) -> None:
        """Reset the per-Step candidate/diagnostic without re-encoding queries."""
        self._candidate = None
        self._last_diagnostic = _default_diagnostic(self.config, step=step)
        self._last_diagnostic.update({
            "ovf_episode_id": self._episode_id,
            "ovf_scene_id": self._scene_id,
            "ovf_rollout_idx": self._rollout_idx,
            "ovf_queries": list(self._queries),
            "ovf_query_details": [dict(item) for item in self._query_details],
            "ovf_rejected_queries": [dict(item) for item in self._rejected],
            "ovf_negated_queries": [dict(item) for item in self._negated],
            "ovf_unverified_text_constraints": [
                dict(item) for item in self._text_constraints
            ],
            "ovf_query_ambiguities": [
                dict(item) for item in self._ambiguities
            ],
            "ovf_query_source": self._query_source,
            "ovf_skip_reason": "not_evaluated" if self.config.enabled else None,
        })

    def evaluate(
        self,
        *,
        step: int,
        instruction: str,
        rgb: object,
        c_group_context_present: bool,
        c_group_has_candidate: bool,
        l1_status: str | None,
        l3_candidate_count: int = 0,
        l3_prompt_budget_excluded: bool = False,
        l3_skipped_reason: str | None = None,
    ) -> tuple[MemoryContext | None, dict[str, Any]]:
        """Return an OVF context only after the full C path has failed.

        Every return path keeps the original C Prompt when this method returns
        ``None``.  Detection failures are recorded and never escape.
        """
        self.begin_step(step)
        diagnostic = self._last_diagnostic
        diagnostic.update({
            "ovf_c_group_context_present": bool(c_group_context_present),
            "ovf_c_group_has_candidate": bool(c_group_has_candidate),
            "ovf_l1_status": l1_status,
            "ovf_l3_candidate_count": int(l3_candidate_count or 0),
            "ovf_l3_prompt_budget_excluded": bool(l3_prompt_budget_excluded),
            "ovf_l3_skipped_reason": l3_skipped_reason,
        })
        if not self.config.enabled:
            return self._skip("disabled")
        if c_group_context_present:
            return self._skip("c_group_memory_present")
        if c_group_has_candidate:
            return self._skip("c_group_candidate_budget_excluded")
        if l1_status in {"budget_excluded", "reactivation_suppressed"}:
            return self._skip("c_group_candidate_budget_excluded")
        if l3_candidate_count > 0 or l3_prompt_budget_excluded:
            return self._skip("c_group_candidate_budget_excluded")
        if l3_skipped_reason == "map_unchanged_since_last_query":
            # The L3 controller deliberately reuses the previous query.  A
            # suppressed duplicate is not an empty L3 map, so do not let OVF
            # replace existing L3 memory.
            return self._skip("l3_query_suppressed_unchanged_map")
        if l1_status != "no_candidates":
            # Do not let OVF mask an L1 path that never ran (or an unknown
            # builder status).  The C arm's explicit empty status is required.
            return self._skip("l1_not_explicitly_empty")
        if int(step) < 0:
            return self._skip("invalid_step")
        if not self._scheduled(step):
            return self._skip("not_scheduled")
        if not self._queries:
            return self._skip("no_valid_queries")
        if self.detector is None:
            return self._skip("detector_unavailable")
        if instruction != self._instruction:
            diagnostic["ovf_error"] = "instruction differs from the Episode reset"
            return self._skip("episode_instruction_mismatch")
        array, width, height = _valid_rgb(rgb)
        if array is None:
            return self._skip("invalid_rgb")

        diagnostic["ovf_triggered"] = True
        started = perf_counter()
        try:
            detections = self.detector.detect(array, self._queries)
        except Exception as exc:  # noqa: BLE001 - per-frame failure keeps C behaviour
            diagnostic["ovf_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "OVF detection failed at step=%s model=%s device=%s: %s",
                step, self.config.model_path, self.config.device, exc,
                exc_info=True,
            )
            return self._skip("detection_error")
        finally:
            diagnostic["ovf_inference_latency_ms"] = (
                perf_counter() - started
            ) * 1000.0
        raw = list(detections) if detections is not None else []
        diagnostic["ovf_detection_count"] = len(raw)
        valid: list[OpenVocabDetection] = []
        for detection in raw:
            validated = self._validate_detection(
                detection, width=width, height=height,
            )
            if validated is not None:
                valid.append(validated)
        diagnostic["ovf_valid_detection_count"] = len(valid)
        if not raw:
            return self._skip("no_detection")
        if not valid:
            return self._skip("no_valid_detection")

        query_order = {query: index for index, query in enumerate(self._queries)}
        selected = sorted(
            valid,
            key=lambda item: (
                -item.confidence,
                query_order.get(item.query, len(query_order)),
                item.bbox_xyxy,
                item.label.casefold(),
            ),
        )[0]
        candidate = self._build_candidate(
            selected, step=step, width=width,
        )
        if candidate is None:
            return self._skip("sector_unavailable")
        self._candidate = candidate
        diagnostic.update({
            "ovf_skip_reason": None,
            "ovf_candidate_formed": True,
            "ovf_selected_query": candidate.query,
            "ovf_selected_confidence": candidate.confidence,
            "ovf_selected_bbox": list(candidate.bbox_xyxy),
            "ovf_evidence_id": candidate.evidence_id,
            "ovf_candidate_text": candidate.context.text,
        })
        return candidate.context, dict(diagnostic)

    def finalize_injection(self, visible_evidence_ids: Sequence[str]) -> dict[str, Any]:
        """Confirm actual OVF Prompt visibility from the existing final audit."""
        diagnostic = dict(self._last_diagnostic)
        candidate = self._candidate
        visible = {str(value) for value in visible_evidence_ids}
        injected = bool(candidate is not None and candidate.evidence_id in visible)
        diagnostic["ovf_actual_injection"] = injected
        if candidate is not None and not injected:
            diagnostic["ovf_skip_reason"] = "candidate_not_in_final_prompt"
        self._last_diagnostic = diagnostic
        return dict(diagnostic)

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostic)

    def _scheduled(self, step: int) -> bool:
        return step >= 0 and step % self.config.every_n_steps == 0

    def _skip(self, reason: str) -> tuple[None, dict[str, Any]]:
        self._last_diagnostic["ovf_skip_reason"] = reason
        return None, dict(self._last_diagnostic)

    def _validate_detection(
        self, detection: object, *, width: int, height: int,
    ) -> OpenVocabDetection | None:
        try:
            query = str(getattr(detection, "query"))
            label = str(getattr(detection, "label"))
            confidence = float(getattr(detection, "confidence"))
            bbox = getattr(detection, "bbox_xyxy")
        except (AttributeError, TypeError, ValueError):
            return None
        canonical = next(
            (value for value in self._queries if value.casefold() == query.casefold()),
            None,
        )
        if canonical is None:
            return None
        if not label.strip() or label.strip().casefold() != canonical.casefold():
            return None
        if (
            not math.isfinite(confidence)
            or not self.config.confidence <= confidence <= 1.0
        ):
            return None
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            return None
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            return None
        return OpenVocabDetection(
            query=canonical, label=label.strip(), confidence=confidence,
            bbox_xyxy=(x1, y1, x2, y2),
        )

    def _build_candidate(
        self, detection: OpenVocabDetection, *, step: int, width: int,
    ) -> OpenVocabCandidate | None:
        sector = _camera_sector(detection.bbox_xyxy, width)
        if sector is None:
            return None
        label = _plain_label(detection.label)
        if not label:
            return None
        direction = f" in the {sector} of the current view"
        line = (
            f"Current RGB: instruction landmark {label}{direction} "
            "(detected; passage unknown)."
        )
        text = f"{HEADER}\n{line}"
        payload = json.dumps({
            "episode_id": self._episode_id,
            "scene_id": self._scene_id,
            "rollout_idx": self._rollout_idx,
            "step": int(step),
            "query": detection.query,
            "bbox": list(detection.bbox_xyxy),
            "confidence": detection.confidence,
        }, sort_keys=True, separators=(",", ":"))
        digest = sha256(payload.encode("utf-8")).hexdigest()[:16]
        evidence_id = f"ovf-current-rgb:{self._episode_id}:{int(step)}:{digest}"
        provenance = {
            "source": _SOURCE,
            "model_path": str(self.config.model_path),
            "device": self.config.device,
            "episode_id": self._episode_id,
            "scene_id": self._scene_id,
            "rollout_idx": self._rollout_idx,
            "step": int(step),
            "query": detection.query,
            "bbox": list(detection.bbox_xyxy),
            "confidence": detection.confidence,
            "evidence_id": evidence_id,
            "ocr_text": None,
        }
        item = LayerMemoryItem(
            layer="short",
            kind="open_vocab_current_landmark",
            description=line,
            step_id=int(step),
            confidence=detection.confidence,
            source=_SOURCE,
            evidence_refs=[ObservationEvidence(
                event_id=evidence_id, step_id=int(step), label=label,
                confidence=detection.confidence, source=_SOURCE,
            )],
            label=label,
            metadata={
                "evidence_ids": [evidence_id],
                "serialized_text": escape(line, quote=False),
                "provenance": [provenance],
                "role": "current",
                "current_view_sector": sector,
                "ovf": True,
                "query": detection.query,
                "bbox_xyxy": list(detection.bbox_xyxy),
                "detector_confidence": detection.confidence,
            },
        )
        context = MemoryContext(text=text, layer_items=[item])
        return OpenVocabCandidate(
            query=detection.query, label=label, confidence=detection.confidence,
            bbox_xyxy=detection.bbox_xyxy, sector=sector,
            evidence_id=evidence_id, text=text, context=context,
        )


__all__ = [
    "HEADER",
    "MAX_QUERIES",
    "OpenVocabCandidate",
    "OpenVocabDetection",
    "OpenVocabDetector",
    "OpenVocabFallback",
    "OpenVocabFallbackConfig",
    "OpenVocabQuerySet",
    "YoloWorldDetector",
    "extract_open_vocab_queries",
    "preflight_open_vocab_assets",
]
