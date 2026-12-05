"""Deterministic, instruction-only adaptive prompt enhancement (P2 suffix slot).

This module analyzes a single raw navigation instruction and optionally builds
concise plain-text guidance to place in the P2 suffix slot (after the task
progress sentence and before the trajectory output contract sentence).

Hard invariants:
- Input is strictly ``instruction: str`` and ``mode: str`` (never episode_id,
  scene_id, success labels, GT paths, coordinates, or visual observations).
- Deterministic CPU-only execution: zero external APIs, zero extra models,
  zero RNG calls, zero PyTorch thread mutations.
- Original ``<navigation_task>{task}</navigation_task>`` and Memory
  ``instruction_landmarks`` inputs are never modified.
- Semantic Guard enforces verbatim span grounding, action-landmark role
  preservation, exact stop spatial prepositions (never rewriting ``near``,
  ``outside``, ``inside``, ``beside`` to ``next to``), conditional/negation
  safety, and a strict 35-token hard cap (target 15-25 tokens).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

#: Supported experiment modes (E0-E5 + E4-Selective).
INSTRUCTION_ENHANCEMENT_MODES: tuple[str, ...] = (
    "off",                        # E0: original F6 C baseline
    "static_uniform",             # E1: historical B-group uniform static guidance
    "adaptive_seq",               # E2: Rule-SEQ only
    "adaptive_spatial",           # E3: Rule-SPATIAL only
    "adaptive_spatial_selective", # E4-Selective: gated Rule-SPATIAL (accept E3 verbatim or F6 fallback)
    "adaptive_stop",              # E4: Rule-STOP only
    "adaptive_full",              # E5: full adaptive (1-2 non-redundant cues)
)

#: Exact historical B-group static guidance (byte-for-byte match to A_vs_B.patch).
STATIC_UNIFORM_GUIDANCE: str = (
    "Stop and wait when the destination is next to you, not when it first appears ahead; "
    "do not walk past it."
)

#: Target and hard token limits for adaptive guidance text.
TARGET_MAX_GUIDANCE_TOKENS: int = 25
HARD_MAX_GUIDANCE_TOKENS: int = 35

_FORBIDDEN_CHARS = frozenset({"<", ">", "{", "}", "\n", "\r", "\x00"})

# -- Lexicons (strictly closed-class / linguistic, never scene/episode-specific) --

_SENTENCE_SPLIT_RE = re.compile(r"[^.!?;]+[.!?;]?")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
_APPROX_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

_CONDITIONAL_PATTERNS = (
    re.compile(r"\bif\b", re.IGNORECASE),
    re.compile(r"\bunless\b", re.IGNORECASE),
    re.compile(r"\botherwise\b", re.IGNORECASE),
    re.compile(r"\bwrong\s+way\b", re.IGNORECASE),
    re.compile(r"\bcorrect\s+way\b", re.IGNORECASE),
    re.compile(r"\bin\s+case\b", re.IGNORECASE),
)

_CHECK_CLAUSE_PATTERNS = (
    re.compile(r"^\s*you\s+(?:will|should|can|may)\s+(?:see|find|notice|pass)\b", re.IGNORECASE),
    re.compile(r"^\s*there\s+(?:is|are|will\s+be|should\s+be)\b", re.IGNORECASE),
    re.compile(r"^\s*make\s+sure\b", re.IGNORECASE),
    re.compile(r"^\s*look\s+for\b", re.IGNORECASE),
)

_NEGATION_SPAN_RE = re.compile(
    r"\b(?P<neg>(?:without|not|never|do\s+not|don't|avoid)\s+"
    r"(?:the\s+|a\s+|an\s+|any\s+|going\s+|entering\s+|turning\s+)?"
    r"[A-Za-z0-9][A-Za-z0-9' -]{1,42}?)"
    r"(?=\s+(?:and|then|to|into|through|until|where|which|that|before|after)\b|[,.;!?]|$)",
    re.IGNORECASE,
)

# Multi-word stop/spatial prepositions ordered longest-first.
_ADJACENCY_STOP_PREPS: tuple[str, ...] = (
    "right next to",
    "directly next to",
    "right beside",
    "next to",
    "beside",
)
_PROXIMITY_STOP_PREPS: tuple[str, ...] = (
    "close to",
    "near to",
    "near",
    "by",
)
_EXTREMITY_STOP_PREPS: tuple[str, ...] = (
    "at the top of",
    "at the bottom of",
    "at the foot of",
    "at the end of",
    "at the edge of",
    "at the corner of",
    "at the entrance of",
    "at the entrance to",
    "at the base of",
    "in the middle of",
    "in the center of",
    "in the centre of",
    "on top of",
)
_BOUNDARY_STOP_PREPS: tuple[str, ...] = (
    "in front of",
    "in back of",
    "across from",
    "outside of",
    "inside of",
    "to the left of",
    "to the right of",
    "on the left of",
    "on the right of",
    "on the left side of",
    "on the right side of",
    "between",
    "outside",
    "inside",
    "behind",
    "underneath",
    "under",
    "facing",
    "at",
    "in",
    "on",
)

_ALL_STOP_PREPS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            *((prep, "adjacency") for prep in _ADJACENCY_STOP_PREPS),
            *((prep, "proximity") for prep in _PROXIMITY_STOP_PREPS),
            *((prep, "extremity") for prep in _EXTREMITY_STOP_PREPS),
            *((prep, "boundary") for prep in _BOUNDARY_STOP_PREPS),
        ],
        key=lambda item: (-len(item[0].split()), -len(item[0])),
    )
)

_STOP_VERB_RE = re.compile(
    r"\b(?P<verb>stop|wait|stand|stay|pause|halt|end)\b",
    re.IGNORECASE,
)
_BARE_STOP_CLAUSE_RE = re.compile(
    r"^\s*(?:and\s+|then\s+)?(?:stop|wait|stand|stay|pause)(?:\s+(?:here|there))?\s*[.,;!?]*\s*$",
    re.IGNORECASE,
)

# Clause-leading action patterns for splitting compound sentences only when a real action follows.
_ACTION_LEAD_WORDS = (
    r"walk|go|head|move|turn|veer|bear|make\s+a|take\s+a|proceed|continue|keep|"
    r"enter|exit|leave|pass|cross|climb|ascend|descend|follow|approach|reach|"
    r"stop|wait|stand|stay|pause|step|face|look|if|you\s+will|you\s+should|there\s+is"
)
_CLAUSE_CONJ_RE = re.compile(
    rf"(?:,\s*|\s+)(?:and\s+then|then|and|until|once|after|before)\s+(?=(?:{_ACTION_LEAD_WORDS})\b)",
    re.IGNORECASE,
)
_COMMA_ACTION_RE = re.compile(
    rf",\s+(?=(?:{_ACTION_LEAD_WORDS})\b)",
    re.IGNORECASE,
)

_TRANSIT_ACTION_RE = re.compile(
    r"^\s*(?P<action>"
    r"(?:walk|go|head|move|proceed|continue|keep\s+walking|keep\s+going|step)\s+"
    r"(?:straight\s+(?:ahead|forward|through|past|down|up)|"
    r"past|through|out\s+of|into|onto|up|down|across|around|along|toward|towards|to|straight|forward)"
    r"|(?:exit|leave|enter|pass\s+through|pass|cross|climb|ascend|descend|follow|approach|reach)"
    r")\b",
    re.IGNORECASE,
)

_TURN_ACTION_RE = re.compile(
    r"^\s*(?P<action>"
    r"(?:turn|veer|bear|go|walk|head)\s+(?:sharp\s+|slight\s+|slightly\s+)?(?:left|right|around)"
    r"|(?:make|take)\s+(?:a\s+)?(?:sharp\s+|slight\s+|hard\s+|first\s+|second\s+)?(?:left|right)"
    r")\b",
    re.IGNORECASE,
)

# Spatial / attribute disambiguation markers inside a target or landmark phrase.
_DISAMBIG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "relative_clause",
        re.compile(
            r"\b(?:that|which)\s+is\s+(?:next\s+to|beside|near|in\s+front\s+of|behind|"
            r"between|on|in|at|under|by|across\s+from|to\s+the\s+left\s+of|to\s+the\s+right\s+of)\s+"
            r"[^.,;!?]{2,48}",
            re.IGNORECASE,
        ),
    ),
    (
        "attribute_clause",
        re.compile(
            r"\b(?:"
            r"(?:with|covered\s+in|holding|next\s+to|beside|in\s+front\s+of|behind|"
            r"between|across\s+from|to\s+the\s+(?:left|right)\s+of|"
            r"at\s+the\s+(?:foot|top|bottom|end)\s+of)\s+[^.,;!?]{2,48}"
            r"|on\s+the\s+(?:wall|floor|ceiling|far\s+left|far\s+right|left\s+side|right\s+side|left|right)\b"
            r"|to\s+the\s+(?:left|right)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "ordinal_or_side",
        re.compile(
            r"\b(?:first|second|third|fourth|last|far\s+left|far\s+right|"
            r"leftmost|rightmost|nearest|closest|furthest)\s+[A-Za-z][A-Za-z -]{1,36}",
            re.IGNORECASE,
        ),
    ),
)

_DANGLING_PRONOUN_RE = re.compile(
    r"^(?:it|them|this|that|here|there|one|ones)$",
    re.IGNORECASE,
)

# Common typos that break reliable clause-level parsing (e.g. "patha nd", "Wall through").
_SUSPICIOUS_START_TYPO_RE = re.compile(r"^\s*wall\s+(?:through|past|into|up|down|to|straight)\b", re.IGNORECASE)
_SUSPICIOUS_SPLIT_TYPO_RE = re.compile(r"\b[a-z]+a\s+nd\b", re.IGNORECASE)


@dataclass(frozen=True)
class ClauseAnalysis:
    """One ordered clause segmented from the raw navigation instruction."""

    index: int
    text: str
    start: int
    end: int
    action_kind: str  # stop | turn | transit | check | conditional | other
    action_phrase: str | None
    is_conditional: bool
    is_check_clause: bool
    has_negation: bool
    negation_span: str | None
    stop_prep: str | None
    stop_prep_kind: str | None  # adjacency | proximity | boundary | extremity | None
    stop_target: str | None
    disambiguation_span: str | None
    disambiguation_kind: str | None
    stage_summary: str | None


@dataclass(frozen=True)
class InstructionStructure:
    """Semantic structure extracted strictly from the raw instruction text."""

    raw_instruction: str
    word_count: int
    clauses: tuple[ClauseAnalysis, ...]
    ordered_stages: tuple[dict[str, Any], ...]
    spatial_constraints: tuple[dict[str, Any], ...]
    negation_constraints: tuple[str, ...]
    final_stop: dict[str, Any] | None
    has_conditional_branch: bool
    parse_reliable: bool
    unreliable_reason: str | None
    is_simple: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_count": self.word_count,
            "clause_count": len(self.clauses),
            "ordered_stages": list(self.ordered_stages),
            "spatial_constraints": list(self.spatial_constraints),
            "negation_constraints": list(self.negation_constraints),
            "final_stop": dict(self.final_stop) if self.final_stop is not None else None,
            "has_conditional_branch": self.has_conditional_branch,
            "parse_reliable": self.parse_reliable,
            "unreliable_reason": self.unreliable_reason,
            "is_simple": self.is_simple,
        }


@dataclass(frozen=True)
class SelectiveSpatialGateDecision:
    """Deterministic audit record for E4-Selective gating over an E3 candidate."""

    accepted: bool
    e3_candidate_guidance: str
    e3_candidate_tokens: int
    selected_spatial_constraint: dict[str, Any] | None
    clause_index: int | None
    role: str | None
    kind: str | None
    gate_checks: dict[str, bool]
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "e3_candidate_guidance": self.e3_candidate_guidance,
            "e3_candidate_tokens": self.e3_candidate_tokens,
            "selected_spatial_constraint": (
                dict(self.selected_spatial_constraint)
                if self.selected_spatial_constraint is not None
                else None
            ),
            "clause_index": self.clause_index,
            "role": self.role,
            "kind": self.kind,
            "gate_checks": dict(self.gate_checks),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class InstructionEnhancementResult:
    """Output of one episode-level instruction enhancement call."""

    mode: str
    original_instruction: str
    guidance: str
    triggered_rules: tuple[str, ...]
    fallback_reason: str | None
    guidance_tokens: int
    token_count_source: str
    guard_passed: bool
    structure: InstructionStructure
    selective_gate: SelectiveSpatialGateDecision | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "original_instruction": self.original_instruction,
            "guidance": self.guidance,
            "triggered_rules": list(self.triggered_rules),
            "fallback_reason": self.fallback_reason,
            "guidance_tokens": self.guidance_tokens,
            "token_count_source": self.token_count_source,
            "guard_passed": self.guard_passed,
            "structure": self.structure.to_dict(),
        }
        if self.selective_gate is not None:
            payload["selective_gate"] = self.selective_gate.to_dict()
        return payload


def estimate_token_count(text: str) -> int:
    """Conservative offline token estimator when no real tokenizer is provided."""
    if not text or not text.strip():
        return 0
    return len(_APPROX_TOKEN_RE.findall(text))


def _resolve_token_counter(
    token_counter: Callable[[str], int] | None,
) -> tuple[Callable[[str], int], str]:
    if token_counter is not None:
        return token_counter, "tokenizer"
    return estimate_token_count, "approx_subword"


def _clean_phrase(text: str) -> str:
    return " ".join(text.strip(" \t\n\r.,;:!?").split())


def _split_clauses_with_spans(raw: str) -> list[tuple[str, int, int]]:
    """Split instruction into ordered clauses while preserving exact source offsets."""
    clauses: list[tuple[str, int, int]] = []
    for sent_match in _SENTENCE_SPLIT_RE.finditer(raw):
        sent_text = sent_match.group(0)
        sent_start = sent_match.start()
        if not sent_text.strip(" \t\n\r.,;:!?"):
            continue
        # Find clause split points inside the sentence.
        split_points: list[tuple[int, int]] = []
        for pattern in (_CLAUSE_CONJ_RE, _COMMA_ACTION_RE):
            for match in pattern.finditer(sent_text):
                split_points.append((match.start(), match.end()))
        split_points.sort()
        # Deduplicate overlapping split points.
        merged_splits: list[tuple[int, int]] = []
        for s_pos, e_pos in split_points:
            if merged_splits and s_pos < merged_splits[-1][1]:
                continue
            merged_splits.append((s_pos, e_pos))

        cursor = 0
        for s_pos, e_pos in merged_splits:
            chunk = sent_text[cursor:s_pos]
            if chunk.strip(" \t\n\r.,;:!?"):
                lead_trim = len(chunk) - len(chunk.lstrip())
                trail_trim = len(chunk.rstrip())
                clauses.append((
                    chunk[lead_trim:trail_trim],
                    sent_start + cursor + lead_trim,
                    sent_start + cursor + trail_trim,
                ))
            cursor = e_pos
        tail = sent_text[cursor:]
        if tail.strip(" \t\n\r.,;:!?"):
            lead_trim = len(tail) - len(tail.lstrip())
            trail_trim = len(tail.rstrip())
            clauses.append((
                tail[lead_trim:trail_trim],
                sent_start + cursor + lead_trim,
                sent_start + cursor + trail_trim,
            ))
    return clauses


def _extract_stop_condition(clause_text: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Return (stop_verb, verbatim_prep, prep_kind, verbatim_target) for a stop clause."""
    verb_match = _STOP_VERB_RE.search(clause_text)
    if verb_match is None:
        return None, None, None, None
    verb = verb_match.group("verb")
    after_verb = clause_text[verb_match.end():].strip(" \t\n\r.,;:!?")
    if not after_verb:
        return verb, None, None, None

    # Allow optional modifier "just" / "right" before preposition.
    for prep, prep_kind in _ALL_STOP_PREPS:
        pattern = re.compile(
            rf"^(?:(?:just|right|directly)\s+)?(?P<prep>{re.escape(prep)})\s+(?P<target>.+)$",
            re.IGNORECASE,
        )
        m = pattern.match(after_verb)
        if m is not None:
            verbatim_prep = _clean_phrase(m.group("prep"))
            target = _clean_phrase(m.group("target"))
            # Trim trailing bare "and wait" / "and stop" if attached.
            target = re.sub(
                r"\s+(?:and\s+)?(?:wait|stop|stand|stay)(?:\s+(?:here|there))?$",
                "",
                target,
                flags=re.IGNORECASE,
            ).strip(" ,.;:!?")
            if target and not _DANGLING_PRONOUN_RE.match(target):
                return verb, verbatim_prep, prep_kind, target
    return verb, None, None, None


def _extract_disambiguation(text: str) -> tuple[str | None, str | None]:
    """Return (verbatim_disambiguation_span, kind) if the phrase has spatial/attribute disambiguation."""
    for kind, pattern in _DISAMBIG_PATTERNS:
        m = pattern.search(text)
        if m is not None:
            span = _clean_phrase(m.group(0))
            if span and len(_WORD_RE.findall(span)) >= 2:
                return span, kind
    return None, None


def _lowercase_lead(text: str) -> str:
    """Lowercase the first character of a clause when embedded mid-sentence (preserve acronyms)."""
    if len(text) >= 2 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def _build_stage_summary(clause_text: str, action_kind: str) -> str | None:
    """Return a concise verbatim clause summary for an unconditional route stage."""
    cleaned = _clean_phrase(clause_text)
    if not cleaned:
        return None
    words = _WORD_RE.findall(cleaned)
    if not words:
        return None
    # Reject clauses that are too long to summarize verbatim cleanly without truncation.
    if len(words) <= 12:
        return cleaned
    # Try keeping just the leading action + first landmark phrase if unambiguous.
    if action_kind in {"transit", "turn"}:
        short = re.split(r"\b(?:where|which|that)\b", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
        short = _clean_phrase(short)
        if 2 <= len(_WORD_RE.findall(short)) <= 10:
            return short
    return None


def analyze_instruction(raw_instruction: str) -> InstructionStructure:
    """Analyze one raw navigation instruction deterministically (no external state)."""
    raw = raw_instruction if isinstance(raw_instruction, str) else ""
    words = _WORD_RE.findall(raw)
    word_count = len(words)

    if not raw.strip() or word_count == 0:
        return InstructionStructure(
            raw_instruction=raw,
            word_count=0,
            clauses=(),
            ordered_stages=(),
            spatial_constraints=(),
            negation_constraints=(),
            final_stop=None,
            has_conditional_branch=False,
            parse_reliable=False,
            unreliable_reason="empty_instruction",
            is_simple=True,
        )

    raw_clauses = _split_clauses_with_spans(raw)
    has_conditional_branch = any(p.search(raw) for p in _CONDITIONAL_PATTERNS)
    has_typo_risk = bool(
        _SUSPICIOUS_START_TYPO_RE.search(raw) or _SUSPICIOUS_SPLIT_TYPO_RE.search(raw)
    )

    analyzed: list[ClauseAnalysis] = []
    negation_constraints: list[str] = []

    for idx, (ctext, cstart, cend) in enumerate(raw_clauses):
        cleaned = _clean_phrase(ctext)
        is_cond = any(p.search(cleaned) for p in _CONDITIONAL_PATTERNS)
        is_check = any(p.search(cleaned) for p in _CHECK_CLAUSE_PATTERNS)
        neg_match = _NEGATION_SPAN_RE.search(cleaned)
        has_neg = neg_match is not None
        neg_span = _clean_phrase(neg_match.group("neg")) if neg_match is not None else None
        if neg_span:
            negation_constraints.append(neg_span)

        stop_prep, stop_prep_kind, stop_target = (None, None, None)
        action_phrase: str | None = None
        action_kind = "other"

        if is_cond:
            action_kind = "conditional"
        elif is_check:
            action_kind = "check"
        else:
            sv, sp, spk, st = _extract_stop_condition(cleaned)
            # Only treat as stop clause when stop verb appears near the clause start
            # (or as a bare stop clause) so "before you stop" isn't misread.
            if sv is not None and (
                _BARE_STOP_CLAUSE_RE.match(cleaned)
                or re.match(rf"^(?:then\s+)?{re.escape(sv)}\b", cleaned, re.IGNORECASE)
            ):
                action_kind = "stop"
                action_phrase = sv
                stop_prep, stop_prep_kind, stop_target = sp, spk, st
            else:
                turn_m = _TURN_ACTION_RE.match(cleaned)
                transit_m = _TRANSIT_ACTION_RE.match(cleaned)
                if turn_m is not None:
                    action_kind = "turn"
                    action_phrase = _clean_phrase(turn_m.group("action"))
                elif transit_m is not None:
                    action_kind = "transit"
                    action_phrase = _clean_phrase(transit_m.group("action"))

        disambig_span, disambig_kind = _extract_disambiguation(
            stop_target if stop_target else cleaned
        )
        stage_summary = (
            _build_stage_summary(cleaned, action_kind)
            if action_kind in {"transit", "turn"} and not is_cond and not is_check and not has_neg
            else None
        )
        analyzed.append(
            ClauseAnalysis(
                index=idx,
                text=cleaned,
                start=cstart,
                end=cend,
                action_kind=action_kind,
                action_phrase=action_phrase,
                is_conditional=is_cond,
                is_check_clause=is_check,
                has_negation=has_neg,
                negation_span=neg_span,
                stop_prep=stop_prep,
                stop_prep_kind=stop_prep_kind,
                stop_target=stop_target,
                disambiguation_span=disambig_span,
                disambiguation_kind=disambig_kind,
                stage_summary=stage_summary,
            )
        )

    # Identify the terminal non-bare-stop clause (trailing bare "and wait"/"and stop" merges
    # its stop intent onto the immediately preceding stop clause without demoting it).
    effective_last_idx = len(analyzed) - 1
    while effective_last_idx > 0 and _BARE_STOP_CLAUSE_RE.match(analyzed[effective_last_idx].text):
        effective_last_idx -= 1

    final_stop: dict[str, Any] | None = None
    if effective_last_idx >= 0:
        last_clause = analyzed[effective_last_idx]
        if (
            last_clause.action_kind == "stop"
            and not last_clause.is_conditional
            and not last_clause.is_check_clause
            and not last_clause.has_negation
            and last_clause.stop_prep is not None
            and last_clause.stop_prep_kind is not None
            and last_clause.stop_target is not None
        ):
            final_stop = {
                "clause_index": last_clause.index,
                "action": last_clause.action_phrase,
                "prep": last_clause.stop_prep,
                "prep_kind": last_clause.stop_prep_kind,
                "target": last_clause.stop_target,
                "start": last_clause.start,
                "end": last_clause.end,
            }

    # Collect strictly unconditional, non-check, non-negated ordered route stages.
    ordered_stages: list[dict[str, Any]] = []
    for clause in analyzed:
        if clause.index == (final_stop["clause_index"] if final_stop else -1):
            ordered_stages.append({
                "role": "final",
                "clause_index": clause.index,
                "text": f"{final_stop['prep']} {final_stop['target']}",
                "start": clause.start,
                "end": clause.end,
            })
            continue
        if (
            clause.action_kind in {"transit", "turn"}
            and not clause.is_conditional
            and not clause.is_check_clause
            and not clause.has_negation
            and clause.stage_summary is not None
        ):
            ordered_stages.append({
                "role": "turn_anchor" if clause.action_kind == "turn" else "intermediate",
                "clause_index": clause.index,
                "text": clause.stage_summary,
                "start": clause.start,
                "end": clause.end,
            })

    # Collect spatial / attribute disambiguation constraints (excluding conditional/check clauses).
    spatial_constraints: list[dict[str, Any]] = []
    for clause in analyzed:
        if clause.is_conditional or clause.is_check_clause or clause.has_negation:
            continue
        if clause.disambiguation_span is not None:
            role = (
                "final"
                if final_stop is not None and clause.index == final_stop["clause_index"]
                else "intermediate"
            )
            spatial_constraints.append({
                "clause_index": clause.index,
                "role": role,
                "kind": clause.disambiguation_kind,
                "span": clause.disambiguation_span,
                "target": clause.stop_target if role == "final" else clause.stage_summary,
                "start": clause.start,
                "end": clause.end,
            })

    # Reliability assessment: conservative fallback on conditional branching or severe parse hazards.
    parse_reliable = True
    unreliable_reason: str | None = None
    if has_conditional_branch:
        parse_reliable = False
        unreliable_reason = "conditional_branching_preserved"
    elif has_typo_risk and final_stop is None:
        parse_reliable = False
        unreliable_reason = "malformed_instruction_preserved"
    elif any(c.is_check_clause for c in analyzed) and final_stop is None:
        parse_reliable = False
        unreliable_reason = "check_clause_without_explicit_stop"
    elif any(
        c.has_negation and final_stop is not None and c.index == final_stop["clause_index"]
        for c in analyzed
    ):
        parse_reliable = False
        unreliable_reason = "negated_final_clause_preserved"

    # Simple pass-through gate: short unambiguous instructions without spatial disambiguation/negation.
    intermediate_count = sum(1 for s in ordered_stages if s["role"] != "final")
    is_simple = bool(
        parse_reliable
        and len(spatial_constraints) == 0
        and len(negation_constraints) == 0
        and (
            (word_count <= 8 and intermediate_count <= 1 and final_stop is None)
            or (word_count <= 10 and intermediate_count <= 2 and final_stop is None and len(analyzed) <= 2)
            or (word_count <= 8 and intermediate_count == 0)
        )
    )

    return InstructionStructure(
        raw_instruction=raw,
        word_count=word_count,
        clauses=tuple(analyzed),
        ordered_stages=tuple(ordered_stages),
        spatial_constraints=tuple(spatial_constraints),
        negation_constraints=tuple(negation_constraints),
        final_stop=final_stop,
        has_conditional_branch=has_conditional_branch,
        parse_reliable=parse_reliable,
        unreliable_reason=unreliable_reason,
        is_simple=is_simple,
    )


def _contains_verbatim_ci(haystack: str, needle: str) -> bool:
    """Case-insensitive whitespace-normalized substring check."""
    norm_h = " ".join(haystack.casefold().split())
    norm_n = " ".join(needle.casefold().split())
    return bool(norm_n) and norm_n in norm_h


def _build_stop_sentence(structure: InstructionStructure) -> tuple[str | None, list[str]]:
    """Build Rule-STOP sentence preserving exact verbatim stop preposition and target."""
    stop = structure.final_stop
    if stop is None:
        return None, []
    prep = str(stop["prep"])
    prep_kind = str(stop["prep_kind"])
    target = str(stop["target"])
    has_prior_travel = any(s["role"] != "final" for s in structure.ordered_stages)
    grounded = [prep, target]

    if prep_kind == "adjacency":
        # Only add overshoot caution when there is a prior approach path AND strict adjacency.
        if has_prior_travel:
            sentence = (
                f"Stop only when {prep} {target}, not while it is still ahead; "
                "do not walk past it."
            )
        else:
            sentence = f"Stop only when you reach the spot {prep} {target}."
        return sentence, grounded
    if prep_kind == "proximity":
        # Preserve near / close to / by verbatim; never rewrite to next to or force not past it.
        return f"Stop only once you are {prep} {target}.", grounded
    if prep_kind == "extremity":
        return f"Finish reaching the spot {prep} {target} before stopping.", grounded
    # Boundary / enclosure (outside, inside, in, at, in front of, between, etc.).
    return f"Stop once you are positioned {prep} {target}.", grounded


def _build_seq_sentence(structure: InstructionStructure) -> tuple[str | None, list[str]]:
    """Build Rule-SEQ sentence strictly preserving source order and action-landmark bindings."""
    # Never run Rule-SEQ if any clause has negation (to avoid dropping a negative path condition).
    if structure.negation_constraints:
        return None, []
    stages = [s for s in structure.ordered_stages if s.get("text")]
    if len(stages) < 2:
        return None, []
    # Require strictly increasing source spans.
    starts = [int(s["start"]) for s in stages]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        return None, []

    intermediates = [s for s in stages if s["role"] != "final"]
    finals = [s for s in stages if s["role"] == "final"]
    if not intermediates:
        return None, []

    if finals:
        final_stage = finals[-1]
        if len(intermediates) == 1:
            s1 = str(intermediates[0]["text"])
            sf = str(final_stage["text"])
            return f"Follow in order: first {_lowercase_lead(s1)}, then stop {sf}.", [s1, sf]
        # Keep first and last intermediate stages to stay within 15-25 tokens.
        s1 = str(intermediates[0]["text"])
        s2 = str(intermediates[-1]["text"])
        sf = str(final_stage["text"])
        return (
            f"Follow in order: {_lowercase_lead(s1)}, then {_lowercase_lead(s2)}, then stop {sf}.",
            [s1, s2, sf],
        )

    # Multi-stage route without explicit final stop clause: keep exact first -> last order.
    s1 = str(intermediates[0]["text"])
    s2 = str(intermediates[-1]["text"])
    return f"Follow in order: first {_lowercase_lead(s1)}, then {_lowercase_lead(s2)}.", [s1, s2]


# -- E4-Selective: frozen linguistic gate patterns (instruction-only, no IDs/labels) --

# Explicit egocentric lateral side modifier: "to the left", "on the far right", "to the left of <NP>".
_SELECTIVE_EGO_SIDE_RE = re.compile(
    r"^(?:to|on)\s+the\s+(?:far\s+)?(?P<dir>left|right)(?:\s+side)?"
    r"(?:\s+of\s+(?P<ref>[A-Za-z0-9][A-Za-z0-9' -]{1,36}))?$",
    re.IGNORECASE,
)

# Explicit egocentric landmark-orientation anchor: "With <NP> to/on your left/right (side)".
_SELECTIVE_EGO_ANCHOR_RE = re.compile(
    r"^with\s+(?P<ref>[A-Za-z0-9][A-Za-z0-9' -]{1,40})\s+(?:to|on)\s+your\s+"
    r"(?P<dir>left|right)(?:\s+side)?$",
    re.IGNORECASE,
)

# Cross-constituent / subordinate clause boundary words that must not be spliced inside a span.
_SELECTIVE_CROSS_CONSTITUENT_RE = re.compile(
    r"\b(?:into|onto|past|through|until|before|after|when|while|then|"
    r"where|which|that|stop|wait|stand|stay)\b",
    re.IGNORECASE,
)

# Ungrammatical stacked prepositions / split typos indicating unreliable clause syntax.
_SELECTIVE_MALFORMED_PREP_RE = re.compile(
    r"\b(?:of|to|in|on|at|from|by)\s+(?:the\s+)?(?:towards|toward|into|onto)\b",
    re.IGNORECASE,
)

# Dangling deictic / pronominal referent after "of" (e.g. "of it", "of this point").
_SELECTIVE_DANGLING_REF_RE = re.compile(
    r"^(?:it|them|this|that|here|there|one|ones)(?:\s+(?:point|one|side|way))?$",
    re.IGNORECASE,
)

# Subordinate temporal markers that defer a lateral cue until after a prior traversal.
_SELECTIVE_TEMPORAL_SUBORD_RE = re.compile(
    r"\b(?:until|before|after|when|while)\b",
    re.IGNORECASE,
)

# Explicit egocentric motion/turn direction tokens inside a clause.
_SELECTIVE_MOTION_DIR_RE = re.compile(
    r"\b(?:"
    r"(?:turn|veer|bear|go|walk|head|move|step|keep)\s+(?:a\s+)?(?:sharp\s+|slight\s+|slightly\s+|hard\s+)?(?P<d1>left|right)"
    r"|(?:make|take)\s+(?:a\s+|the\s+)?(?:sharp\s+|slight\s+|hard\s+|first\s+|second\s+|next\s+)?(?P<d2>left|right)"
    r"|(?:to|on)\s+the\s+(?:far\s+)?(?P<d3>left|right)"
    r"|(?:to|on)\s+your\s+(?:immediate\s+)?(?P<d4>left|right)"
    r")\b",
    re.IGNORECASE,
)


def select_e3_spatial_constraint(structure: InstructionStructure) -> dict[str, Any] | None:
    """Return the exact spatial/negation constraint selected by E3 ``adaptive_spatial``."""
    if structure.negation_constraints:
        neg_clause = next((c for c in structure.clauses if c.has_negation), None)
        final_spatial = [c for c in structure.spatial_constraints if c["role"] == "final"]
        target = (
            str(structure.final_stop["target"])
            if (final_spatial and structure.final_stop is not None)
            else None
        )
        return {
            "clause_index": neg_clause.index if neg_clause is not None else None,
            "role": "negation",
            "kind": "negation",
            "span": structure.negation_constraints[0],
            "target": target,
            "start": neg_clause.start if neg_clause is not None else None,
            "end": neg_clause.end if neg_clause is not None else None,
        }
    if not structure.spatial_constraints:
        return None
    final_spatial = [c for c in structure.spatial_constraints if c["role"] == "final"]
    chosen = final_spatial[0] if final_spatial else structure.spatial_constraints[0]
    return dict(chosen)


def _extract_clause_motion_directions(clause_text: str) -> set[str]:
    """Return egocentric motion/turn directions in a clause, excluding 'With <NP> on/to your side' anchors."""
    cleaned = _SELECTIVE_EGO_ANCHOR_RE.sub("", _clean_phrase(clause_text))
    dirs: set[str] = set()
    for match in _SELECTIVE_MOTION_DIR_RE.finditer(cleaned):
        for group_name in ("d1", "d2", "d3", "d4"):
            val = match.group(group_name)
            if val:
                dirs.add(val.lower())
    return dirs


def evaluate_selective_spatial_gate(
    *,
    raw_instruction: str,
    structure: InstructionStructure,
    e3_result: InstructionEnhancementResult,
    max_tokens: int = HARD_MAX_GUIDANCE_TOKENS,
) -> SelectiveSpatialGateDecision:
    """Evaluate the frozen E4-Selective gate on an already-built E3 adaptive_spatial candidate.

    Strictly operates on raw_instruction, E3's parsed structure, E3's candidate result,
    and token budget cap. Never reads episode_id, scene_id, labels, or evaluation metrics.
    """
    chosen = select_e3_spatial_constraint(structure)
    cidx: int | None = (
        int(chosen["clause_index"])
        if chosen is not None and chosen.get("clause_index") is not None
        else None
    )
    role: str | None = str(chosen["role"]) if chosen is not None and chosen.get("role") is not None else None
    kind: str | None = str(chosen["kind"]) if chosen is not None and chosen.get("kind") is not None else None
    span: str = _clean_phrase(str(chosen.get("span") or "")) if chosen is not None else ""

    rejection_reasons: list[str] = []

    # 1. Existing parser reliability & non-simple instruction check.
    parse_reliable_ok = bool(
        structure.parse_reliable
        and not structure.has_conditional_branch
        and not structure.is_simple
    )
    if not parse_reliable_ok:
        if structure.unreliable_reason:
            rejection_reasons.append(structure.unreliable_reason)
        elif structure.has_conditional_branch:
            rejection_reasons.append("conditional_branching_preserved")
        elif structure.is_simple:
            rejection_reasons.append("simple_instruction_passthrough")
        else:
            rejection_reasons.append("unreliable_parse")

    # 2. Existing E3 semantic guard & hard token budget check.
    e3_guard_and_budget_ok = bool(
        e3_result.guard_passed
        and bool(e3_result.guidance)
        and e3_result.guidance_tokens <= max_tokens
    )
    if not e3_guard_and_budget_ok:
        if e3_result.fallback_reason:
            if e3_result.fallback_reason not in rejection_reasons:
                rejection_reasons.append(e3_result.fallback_reason)
        elif e3_result.guidance_tokens > max_tokens:
            rejection_reasons.append(f"guidance_exceeds_hard_token_cap:{e3_result.guidance_tokens}>{max_tokens}")
        else:
            rejection_reasons.append("no_e3_candidate_guidance")

    # 3. Selected constraint must be intermediate (not final target spotlight, not negation).
    not_final_or_negation_ok = bool(
        chosen is not None
        and role == "intermediate"
        and not structure.negation_constraints
    )
    if not not_final_or_negation_ok:
        if structure.negation_constraints or role == "negation":
            rejection_reasons.append("negation_constraint_not_selected")
        elif role == "final":
            rejection_reasons.append("final_target_emphasis_rejected")
        else:
            rejection_reasons.append("no_intermediate_spatial_constraint")

    # 4. Selected constraint must occur early in the instruction (clause_index <= 1).
    early_clause_ok = bool(cidx is not None and 0 <= cidx <= 1 and cidx < len(structure.clauses))
    if not early_clause_ok:
        rejection_reasons.append(
            f"late_clause_index_rejected:{cidx}" if cidx is not None else "missing_clause_index"
        )

    # 5. Selected constraint must be an explicit egocentric lateral or orientation reference.
    side_match = _SELECTIVE_EGO_SIDE_RE.match(span) if span else None
    anchor_match = _SELECTIVE_EGO_ANCHOR_RE.match(span) if span else None
    is_anchor = anchor_match is not None
    ego_match = anchor_match if is_anchor else side_match
    egocentric_ref_ok = bool(
        chosen is not None
        and kind == "attribute_clause"
        and ego_match is not None
    )
    if not egocentric_ref_ok:
        rejection_reasons.append("non_egocentric_or_non_lateral_constraint")

    # 6. No truncation, malformed syntax, quotes, cross-constituent cut, or dangling reference.
    clause = structure.clauses[cidx] if (cidx is not None and 0 <= cidx < len(structure.clauses)) else None
    ref_obj = _clean_phrase(ego_match.group("ref") or "") if (ego_match is not None and ego_match.group("ref")) else ""
    dangling_ref = bool(ref_obj and _SELECTIVE_DANGLING_REF_RE.match(ref_obj))
    cross_constituent = bool(span and _SELECTIVE_CROSS_CONSTITUENT_RE.search(span))
    has_quotes = bool(span and ("'" in span or '"' in span))
    malformed_clause = bool(
        clause is not None
        and (
            _SELECTIVE_MALFORMED_PREP_RE.search(clause.text)
            or _SUSPICIOUS_SPLIT_TYPO_RE.search(clause.text)
            or _SUSPICIOUS_START_TYPO_RE.search(clause.text)
        )
    )
    no_truncation_or_dangling_ok = bool(
        bool(span)
        and not dangling_ref
        and not cross_constituent
        and not has_quotes
        and not malformed_clause
    )
    if not no_truncation_or_dangling_ok:
        if dangling_ref:
            rejection_reasons.append("dangling_spatial_reference")
        if cross_constituent:
            rejection_reasons.append("cross_constituent_span_truncation")
        if has_quotes:
            rejection_reasons.append("quoted_text_span_rejected")
        if malformed_clause:
            rejection_reasons.append("malformed_clause_syntax")
        if not span:
            rejection_reasons.append("empty_spatial_span")

    # 7. Action binding & stage/reference-aware semantic scope check.
    #    Note: instructions containing both left and right are NOT blindly rejected;
    #    we evaluate action role, reference-frame vs motion direction, and clause stage.
    action_binding_and_scope_ok = True
    if clause is None:
        action_binding_and_scope_ok = False
        rejection_reasons.append("missing_selected_clause")
    else:
        if clause.is_conditional or clause.is_check_clause or clause.has_negation:
            action_binding_and_scope_ok = False
            rejection_reasons.append("unsafe_clause_modality")

        # Bare lateral side modifiers (without With-anchor) require an active motion/turn clause.
        if side_match is not None and clause.action_kind not in {"transit", "turn"}:
            action_binding_and_scope_ok = False
            rejection_reasons.append(f"non_action_clause_binding:{clause.action_kind}")

        # Reject if the selected span sits inside a subordinate temporal tail ("until/before/after ...").
        if span:
            low_clause = clause.text.casefold()
            low_span = span.casefold()
            span_pos = low_clause.find(low_span)
            if span_pos > 0 and _SELECTIVE_TEMPORAL_SUBORD_RE.search(low_clause[:span_pos]):
                action_binding_and_scope_ok = False
                rejection_reasons.append("subordinate_temporal_scope_conflict")

        # Stage- and action-aware direction consistency (only when span has a clear left/right polarity).
        span_dir = ego_match.group("dir").lower() if ego_match is not None else None
        if span_dir is not None:
            opposite = "right" if span_dir == "left" else "left"
            # (a) Prior clause (j < cidx) has an explicit opposite motion/turn direction.
            prior_motion_dirs: set[str] = set()
            for prev_clause in structure.clauses[:cidx]:
                if prev_clause.is_conditional or prev_clause.is_check_clause:
                    continue
                prior_motion_dirs.update(_extract_clause_motion_directions(prev_clause.text))
            if opposite in prior_motion_dirs:
                action_binding_and_scope_ok = False
                rejection_reasons.append("prior_stage_opposite_direction_conflict")

            # (b) Same clause contains an explicit opposite motion/turn direction.
            same_clause_motion_dirs = _extract_clause_motion_directions(clause.text)
            if opposite in same_clause_motion_dirs:
                action_binding_and_scope_ok = False
                rejection_reasons.append("same_clause_action_direction_conflict")

    # 8. Verbatim E3 guidance grounding sanity check (never modifies E3 text; rejects on mismatch).
    verbatim_e3_ok = bool(
        e3_result.guidance
        and span
        and _contains_verbatim_ci(raw_instruction, span)
        and _contains_verbatim_ci(e3_result.guidance, span)
    )
    if not verbatim_e3_ok:
        rejection_reasons.append("e3_guidance_span_mismatch")

    gate_checks = {
        "parse_reliable": parse_reliable_ok,
        "e3_guard_and_budget_ok": e3_guard_and_budget_ok,
        "not_final_or_negation": not_final_or_negation_ok,
        "early_clause_index": early_clause_ok,
        "egocentric_lateral_or_orientation_ref": egocentric_ref_ok,
        "no_truncation_typo_or_dangling_ref": no_truncation_or_dangling_ok,
        "valid_action_binding_and_no_scope_conflict": action_binding_and_scope_ok,
        "verbatim_e3_span_grounding": verbatim_e3_ok,
    }
    accepted = all(gate_checks.values())
    return SelectiveSpatialGateDecision(
        accepted=accepted,
        e3_candidate_guidance=e3_result.guidance,
        e3_candidate_tokens=e3_result.guidance_tokens,
        selected_spatial_constraint=chosen,
        clause_index=cidx,
        role=role,
        kind=kind,
        gate_checks=gate_checks,
        rejection_reasons=() if accepted else tuple(rejection_reasons),
    )


def _build_spatial_sentence(structure: InstructionStructure) -> tuple[str | None, list[str]]:
    """Build Rule-SPATIAL sentence preserving verbatim disambiguation and negation spans."""
    if structure.negation_constraints:
        neg = structure.negation_constraints[0]
        # If there is also a final disambiguated target, keep both compactly if within budget.
        final_spatial = [c for c in structure.spatial_constraints if c["role"] == "final"]
        if final_spatial and structure.final_stop is not None:
            target = str(structure.final_stop["target"])
            return (
                f"Respect {neg} and identify the exact target {target}.",
                [neg, target],
            )
        return f"Respect the path condition {neg}.", [neg]

    if not structure.spatial_constraints:
        return None, []
    # Prefer the final target's spatial disambiguation; otherwise the first intermediate one.
    final_spatial = [c for c in structure.spatial_constraints if c["role"] == "final"]
    chosen = final_spatial[0] if final_spatial else structure.spatial_constraints[0]
    span = str(chosen["span"])
    target = chosen.get("target")
    if chosen["role"] == "final" and isinstance(target, str) and target:
        return f"Identify the exact destination: {target}.", [target, span]
    return f"Attend closely to the spatial detail: {span}.", [span]


def _build_adaptive_full_candidates(
    structure: InstructionStructure,
) -> list[tuple[str, tuple[str, ...], list[str]]]:
    """Return prioritized, non-redundant candidate enhancements for E5 (adaptive_full).

    Each candidate is ``(guidance_text, triggered_rules, grounded_spans)``.
    Candidates are ordered from most informative (1-2 combined non-redundant cues)
    to single-cue fallbacks so the token budget guard can select the cleanest fit
    within 15-25 target / 35 hard tokens without mechanical 3-rule concatenation.
    """
    candidates: list[tuple[str, tuple[str, ...], list[str]]] = []

    stop = structure.final_stop
    intermediates = [s for s in structure.ordered_stages if s["role"] != "final"]
    final_spatial = [c for c in structure.spatial_constraints if c["role"] == "final"]
    inter_spatial = [c for c in structure.spatial_constraints if c["role"] != "final"]
    has_neg = bool(structure.negation_constraints)

    # 1) Negation + Stop (e.g., "room without the red carpet ... stop in the next doorway...")
    if has_neg and stop is not None:
        neg = structure.negation_constraints[0]
        prep = str(stop["prep"])
        prep_kind = str(stop["prep_kind"])
        target = str(stop["target"])
        if prep_kind == "adjacency":
            merged = f"Respect {neg}; stop only when {prep} {target}."
        elif prep_kind == "proximity":
            merged = f"Respect {neg}; stop once {prep} {target}."
        elif prep_kind == "extremity":
            merged = f"Respect {neg}; reach {prep} {target} before stopping."
        else:
            merged = f"Respect {neg}; stop once positioned {prep} {target}."
        candidates.append((merged, ("SPATIAL", "STOP"), [neg, prep, target]))

    # 2) Multi-stage SEQ + STOP (deduplicated: intermediate anchor(s) + exact final stop target,
    #    which naturally includes any spatial disambiguation already inside the final target).
    if not has_neg and intermediates and stop is not None:
        prep = str(stop["prep"])
        prep_kind = str(stop["prep_kind"])
        target = str(stop["target"])
        # Pick the single most informative intermediate anchor (prefer spatially disambiguated
        # intermediate stage such as "second bedroom on the right", else first stage).
        anchor_stage = str(intermediates[0]["text"])
        anchor_is_first = True
        if inter_spatial:
            inter_idx = inter_spatial[0]["clause_index"]
            matched = [s for s in intermediates if s["clause_index"] == inter_idx]
            if matched:
                anchor_stage = str(matched[0]["text"])
                anchor_is_first = matched[0]["clause_index"] == intermediates[0]["clause_index"]
        if len(intermediates) == 2 and not inter_spatial:
            pair = f"{_lowercase_lead(str(intermediates[0]['text']))} and {_lowercase_lead(str(intermediates[1]['text']))}"
            anchor_spans = [str(intermediates[0]["text"]), str(intermediates[1]["text"])]
            anchor_phrase = pair
            anchor_is_first = True
        else:
            anchor_spans = [anchor_stage]
            anchor_phrase = _lowercase_lead(anchor_stage)

        lead = f"First {anchor_phrase}" if anchor_is_first else f"Follow in order to {anchor_phrase}"
        rules = ("SEQ", "SPATIAL", "STOP") if (final_spatial or inter_spatial) else ("SEQ", "STOP")
        if prep_kind == "adjacency":
            text = (
                f"{lead}, then stop only when {prep} {target}; "
                "do not walk past it."
            )
            candidates.append((text, rules, [*anchor_spans, prep, target]))
            # Compact variant preserving order + exact adjacency target within 15-25 tokens.
            short_text = (
                f"Follow the route in order; stop only when {prep} {target}, "
                "not while ahead."
            )
            candidates.append((short_text, rules, [prep, target]))
        elif prep_kind == "proximity":
            text = f"{lead}, then stop once {prep} {target}."
            candidates.append((text, rules, [*anchor_spans, prep, target]))
        elif prep_kind == "extremity":
            text = f"{lead}, then reach {prep} {target} before stopping."
            candidates.append((text, rules, [*anchor_spans, prep, target]))
        else:
            text = f"{lead}, then stop once positioned {prep} {target}."
            candidates.append((text, rules, [*anchor_spans, prep, target]))

    # 3) Single-cue fallbacks in priority order: STOP > SPATIAL > SEQ.
    stop_sent, stop_spans = _build_stop_sentence(structure)
    if stop_sent is not None:
        stop_rules = ("SPATIAL", "STOP") if final_spatial else ("STOP",)
        candidates.append((stop_sent, stop_rules, stop_spans))

    spatial_sent, spatial_spans = _build_spatial_sentence(structure)
    if spatial_sent is not None:
        candidates.append((spatial_sent, ("SPATIAL",), spatial_spans))

    seq_sent, seq_spans = _build_seq_sentence(structure)
    if seq_sent is not None:
        candidates.append((seq_sent, ("SEQ",), seq_spans))

    return candidates


def validate_semantic_guard(
    *,
    raw_instruction: str,
    structure: InstructionStructure,
    guidance: str,
    triggered_rules: tuple[str, ...],
    grounded_spans: list[str],
    token_count: int,
    max_tokens: int = HARD_MAX_GUIDANCE_TOKENS,
) -> tuple[bool, str | None]:
    """Verify semantic, structural, tag, and token-budget invariants for one guidance string."""
    if not guidance:
        return True, None
    if any(ch in guidance for ch in _FORBIDDEN_CHARS):
        return False, "forbidden_characters_in_guidance"
    if token_count > max_tokens:
        return False, f"guidance_exceeds_hard_token_cap:{token_count}>{max_tokens}"

    # 1. Groundedness: every extracted span must exist verbatim in raw_instruction.
    for span in grounded_spans:
        if not _contains_verbatim_ci(raw_instruction, span):
            return False, f"ungrounded_span:{span}"

    # 2. Conditional safety: never emit adaptive guidance on conditional-branching instructions.
    if structure.has_conditional_branch and triggered_rules != ("STATIC_UNIFORM",):
        return False, "conditional_branching_preserved"

    # 3. Stop spatial fidelity (for adaptive rules involving STOP).
    if "STOP" in triggered_rules:
        stop = structure.final_stop
        if stop is None:
            return False, "stop_rule_without_final_stop"
        prep = str(stop["prep"]).casefold()
        prep_kind = str(stop["prep_kind"])
        low_g = guidance.casefold()
        # Exact original preposition must appear in guidance.
        if prep not in low_g:
            return False, f"stop_preposition_mutated:{prep}"
        # Never rewrite non-next-to relations into "next to".
        if "next to" not in prep and "next to" in low_g and "next to" not in str(stop["target"]).casefold():
            return False, "preposition_rewritten_to_next_to"
        # Never attach "not past it" / "walk past it" unless adjacency + prior travel stages exist.
        has_prior_travel = any(s["role"] != "final" for s in structure.ordered_stages)
        if ("past it" in low_g) and not (prep_kind == "adjacency" and has_prior_travel):
            return False, "unconditional_not_past_it_forbidden"

    # 4. Negation preservation: if the instruction contains a negation constraint and guidance
    #    references the negated noun phrase without keeping the negation word, reject.
    for neg_span in structure.negation_constraints:
        neg_parts = neg_span.split(None, 1)
        if len(neg_parts) == 2:
            neg_body = neg_parts[1].strip()
            if (
                len(neg_body) >= 4
                and _contains_verbatim_ci(guidance, neg_body)
                and not _contains_verbatim_ci(guidance, neg_span)
            ):
                return False, f"negation_dropped:{neg_span}"

    return True, None


def enhance_instruction(
    instruction: str,
    mode: str = "off",
    *,
    token_counter: Callable[[str], int] | None = None,
    max_tokens: int = HARD_MAX_GUIDANCE_TOKENS,
) -> InstructionEnhancementResult:
    """Build P2 suffix guidance from a single raw navigation instruction.

    Strictly blind to Episode ID, Scene ID, evaluation outcomes, GT paths, and
    visual observations.
    """
    if mode not in INSTRUCTION_ENHANCEMENT_MODES:
        raise ValueError(
            f"instruction_enhancement_mode must be one of {INSTRUCTION_ENHANCEMENT_MODES}, "
            f"got {mode!r}"
        )
    raw = instruction if isinstance(instruction, str) else ""
    counter, counter_source = _resolve_token_counter(token_counter)

    if mode == "off":
        # Fast path: zero parsing overhead when disabled.
        empty_struct = InstructionStructure(
            raw_instruction=raw,
            word_count=len(_WORD_RE.findall(raw)),
            clauses=(),
            ordered_stages=(),
            spatial_constraints=(),
            negation_constraints=(),
            final_stop=None,
            has_conditional_branch=False,
            parse_reliable=True,
            unreliable_reason=None,
            is_simple=False,
        )
        return InstructionEnhancementResult(
            mode="off",
            original_instruction=raw,
            guidance="",
            triggered_rules=(),
            fallback_reason=None,
            guidance_tokens=0,
            token_count_source=counter_source,
            guard_passed=True,
            structure=empty_struct,
        )

    if mode == "adaptive_spatial_selective":
        # Reuse the exact E3 adaptive_spatial parser, candidate generator, template,
        # semantic guard, and 35-token hard cap; apply only the frozen selective gate.
        e3_result = enhance_instruction(
            raw,
            "adaptive_spatial",
            token_counter=token_counter,
            max_tokens=max_tokens,
        )
        gate = evaluate_selective_spatial_gate(
            raw_instruction=raw,
            structure=e3_result.structure,
            e3_result=e3_result,
            max_tokens=max_tokens,
        )
        if gate.accepted:
            return InstructionEnhancementResult(
                mode=mode,
                original_instruction=raw,
                guidance=e3_result.guidance,
                triggered_rules=("SPATIAL_SELECTIVE",),
                fallback_reason=None,
                guidance_tokens=e3_result.guidance_tokens,
                token_count_source=e3_result.token_count_source,
                guard_passed=True,
                structure=e3_result.structure,
                selective_gate=gate,
            )
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance="",
            triggered_rules=("SELECTIVE_FALLBACK",),
            fallback_reason=(
                gate.rejection_reasons[0]
                if gate.rejection_reasons
                else "selective_gate_rejected"
            ),
            guidance_tokens=0,
            token_count_source=e3_result.token_count_source,
            guard_passed=e3_result.guard_passed,
            structure=e3_result.structure,
            selective_gate=gate,
        )

    structure = analyze_instruction(raw)

    if mode == "static_uniform":
        tokens = int(counter(STATIC_UNIFORM_GUIDANCE))
        ok, reason = validate_semantic_guard(
            raw_instruction=raw,
            structure=structure,
            guidance=STATIC_UNIFORM_GUIDANCE,
            triggered_rules=("STATIC_UNIFORM",),
            grounded_spans=[],
            token_count=tokens,
            max_tokens=max_tokens,
        )
        if not ok:
            return InstructionEnhancementResult(
                mode=mode,
                original_instruction=raw,
                guidance="",
                triggered_rules=("FALLBACK",),
                fallback_reason=reason,
                guidance_tokens=0,
                token_count_source=counter_source,
                guard_passed=False,
                structure=structure,
            )
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance=STATIC_UNIFORM_GUIDANCE,
            triggered_rules=("STATIC_UNIFORM",),
            fallback_reason=None,
            guidance_tokens=tokens,
            token_count_source=counter_source,
            guard_passed=True,
            structure=structure,
        )

    # Adaptive modes: reliability and simple pass-through gates first.
    if not structure.parse_reliable:
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance="",
            triggered_rules=("FALLBACK",),
            fallback_reason=structure.unreliable_reason or "unreliable_parse",
            guidance_tokens=0,
            token_count_source=counter_source,
            guard_passed=True,
            structure=structure,
        )

    if structure.is_simple:
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance="",
            triggered_rules=("NONE_SIMPLE",),
            fallback_reason=None,
            guidance_tokens=0,
            token_count_source=counter_source,
            guard_passed=True,
            structure=structure,
        )

    candidates: list[tuple[str, tuple[str, ...], list[str]]] = []
    if mode == "adaptive_seq":
        sent, spans = _build_seq_sentence(structure)
        if sent is not None:
            candidates.append((sent, ("SEQ",), spans))
    elif mode == "adaptive_spatial":
        sent, spans = _build_spatial_sentence(structure)
        if sent is not None:
            candidates.append((sent, ("SPATIAL",), spans))
    elif mode == "adaptive_stop":
        sent, spans = _build_stop_sentence(structure)
        if sent is not None:
            candidates.append((sent, ("STOP",), spans))
    elif mode == "adaptive_full":
        candidates = _build_adaptive_full_candidates(structure)

    if not candidates:
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance="",
            triggered_rules=("NONE_APPLICABLE",),
            fallback_reason="no_applicable_rule",
            guidance_tokens=0,
            token_count_source=counter_source,
            guard_passed=True,
            structure=structure,
        )

    last_reject_reason: str | None = None
    # First pass: prefer candidates within TARGET_MAX_GUIDANCE_TOKENS (<= 25) when possible,
    # then fall back to any valid candidate within HARD_MAX_GUIDANCE_TOKENS (<= 35).
    valid_candidates: list[tuple[str, tuple[str, ...], int]] = []
    for text, rules, spans in candidates:
        cleaned = " ".join(text.split())
        tokens = int(counter(cleaned))
        ok, reason = validate_semantic_guard(
            raw_instruction=raw,
            structure=structure,
            guidance=cleaned,
            triggered_rules=rules,
            grounded_spans=spans,
            token_count=tokens,
            max_tokens=max_tokens,
        )
        if ok:
            valid_candidates.append((cleaned, rules, tokens))
        else:
            last_reject_reason = reason

    if not valid_candidates:
        return InstructionEnhancementResult(
            mode=mode,
            original_instruction=raw,
            guidance="",
            triggered_rules=("FALLBACK",),
            fallback_reason=last_reject_reason or "semantic_guard_rejected",
            guidance_tokens=0,
            token_count_source=counter_source,
            guard_passed=False,
            structure=structure,
        )

    # Prefer the first candidate within target (<= 25 tokens); otherwise the first valid (<= 35).
    chosen_text, chosen_rules, chosen_tokens = valid_candidates[0]
    if chosen_tokens > TARGET_MAX_GUIDANCE_TOKENS:
        for cand_text, cand_rules, cand_tokens in valid_candidates:
            if cand_tokens <= TARGET_MAX_GUIDANCE_TOKENS:
                chosen_text, chosen_rules, chosen_tokens = cand_text, cand_rules, cand_tokens
                break

    return InstructionEnhancementResult(
        mode=mode,
        original_instruction=raw,
        guidance=chosen_text,
        triggered_rules=chosen_rules,
        fallback_reason=None,
        guidance_tokens=chosen_tokens,
        token_count_source=counter_source,
        guard_passed=True,
        structure=structure,
    )


def make_tokenizer_counter(tokenizer: Any) -> Callable[[str], int] | None:
    """Build a pure-CPU token counter from a HuggingFace-style tokenizer, if available."""
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return None

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(encode(text, add_special_tokens=False))

    return _count


__all__ = [
    "ClauseAnalysis",
    "HARD_MAX_GUIDANCE_TOKENS",
    "INSTRUCTION_ENHANCEMENT_MODES",
    "InstructionEnhancementResult",
    "InstructionStructure",
    "STATIC_UNIFORM_GUIDANCE",
    "SelectiveSpatialGateDecision",
    "TARGET_MAX_GUIDANCE_TOKENS",
    "analyze_instruction",
    "asdict",
    "enhance_instruction",
    "estimate_token_count",
    "evaluate_selective_spatial_gate",
    "make_tokenizer_counter",
    "select_e3_spatial_constraint",
    "validate_semantic_guard",
]
