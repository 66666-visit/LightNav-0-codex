"""Span-Grounded Landmark Decomposition (SGLD) for navigation instructions.

The decomposer turns one raw navigation instruction into a validated
:class:`~lightnav.instruction.schema.InstructionParse`.  It has two layers:

1. *Mention proposals* come from a pluggable backend.  The default backend is
   deterministic and CPU-only; a local language model can be plugged in with
   :class:`CallableBackend` once a verified loader is available.
2. *Grounding and binding* are always deterministic.  Every proposed phrase is
   located verbatim in the raw instruction, and all relations, constraints,
   ordering and stop conditions are derived from the instruction itself.

The original instruction is never rewritten.  A backend cannot invent a
landmark: a proposal whose text is not an exact slice of the instruction is
rejected and recorded, not repaired into a different object.  The only text
that may differ from the raw instruction is ``normalized_phrase`` (spelling /
word-boundary repair), and every such difference carries a source span plus a
reason.

This module does not import the navigation runtime, does not call a network or
an external API, does not load a model by itself, and is not injected into the
LightNav prompt or action decoder.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Protocol, Sequence

from lightnav.instruction.schema import (
    Action,
    Attribute,
    Constraint,
    EntityRef,
    InstructionParse,
    Landmark,
    Mention,
    Normalization,
    OcrText,
    RejectedCandidate,
    Relation,
    SchemaError,
    Segment,
    Span,
    StopCondition,
    validate_parse,
)

# ---------------------------------------------------------------------------
# Closed-class lexicons
#
# These lists only decide whether a token may take part in a noun phrase or
# which relation a preposition expresses.  They are not an object vocabulary:
# an unknown noun stays ``unknown`` and ``uncertain`` instead of becoming a
# query, so the decomposer never invents a scene object.
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z0-9]")
_WORD_RE = re.compile(r"^[A-Za-z0-9']+$")

_DETERMINERS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "some", "any",
    "another", "each", "every", "both", "all", "its", "their", "his", "her",
    "our", "your", "my",
})
_PRONOUNS = frozenset({
    "i", "me", "you", "he", "she", "it", "we", "us", "they", "them",
    "there", "here",
})
_AUXILIARIES = frozenset({
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "don't", "doesn't", "didn't", "have", "has", "had",
    "won't", "can't", "cannot",
})
_VERBS = frozenset({
    "walk", "walks", "walking", "go", "goes", "going", "went", "gone",
    "head", "heads", "heading", "move", "moves", "moving", "turn", "turns",
    "turning", "proceed", "proceeds", "travel", "travels", "navigate",
    "navigates", "enter", "enters", "entering", "leave", "leaves", "leaving",
    "exit", "exits", "exiting", "approach", "approaches", "reach", "reaches",
    "stop", "stops", "stopping", "continue", "continues", "continuing",
    "follow", "follows", "following", "pass", "passes", "passing", "cross",
    "crosses", "crossing", "climb", "climbs", "climbing", "take", "takes",
    "taking", "make", "makes", "making", "look", "looks", "looking", "face",
    "faces", "facing", "stand", "stands", "standing", "wait", "waits",
    "waiting", "arrive", "arrives", "arriving", "start", "starts", "starting",
    "run", "runs", "running", "drive", "drives", "driving", "step", "steps",
    "stepping", "keep", "keeps", "keeping", "come", "comes", "coming",
    "bring", "brings", "lead", "leads", "leading", "veer", "veers",
    "veering", "hike", "hikes", "hiking", "ascend", "ascends", "ascending",
    "descend", "descends", "descending", "push", "pushes", "pushing", "pull",
    "pulls", "pulling", "open", "opens", "opening", "close", "closes",
    "closing", "use", "uses", "using", "scoot", "scoots", "scooting", "see",
    "sees", "saw", "seen", "saying", "says", "said", "notice", "notices",
    "spot", "spots", "find", "finds", "locate", "locates", "read", "reads",
    "reading", "cover", "covers", "covered", "covering", "end", "ends",
    "begin", "begins", "sit", "sits", "sitting", "sat", "lie", "lies",
    "lying", "lay", "place", "places", "placing", "put", "puts", "putting",
    "rest", "rests", "resting", "lean", "leans", "leaning", "hang", "hangs",
    "hanging", "pick", "picks", "picking", "hold", "holds", "holding",
    "grab", "grabs", "grabbing", "crawl", "crawls", "crawling", "jump",
    "jumps", "jumping", "slide", "slides", "sliding", "squeeze", "squeezes",
    "squeezing", "watch", "watches", "watching",
})
_CONNECTIVES = frozenset({
    "and", "or", "but", "so", "then", "if", "unless", "until", "when",
    "while", "where", "which", "who", "whom", "whose", "what", "how", "that",
    "as", "because", "after", "before", "once", "again", "also", "too",
    "still", "now", "later", "however", "otherwise",
})
_PREPOSITIONS = frozenset({
    "of", "in", "on", "at", "by", "near", "beside", "behind", "between",
    "above", "below", "under", "inside", "outside", "across", "with",
    "without", "from", "away", "to", "toward", "towards", "into", "onto",
    "through", "past", "along", "around", "over", "up", "down", "off", "for",
    "about", "against", "among", "within", "beyond", "opposite",
})
_SPATIAL_WORDS = frozenset({
    "left", "right", "front", "back", "rear", "top", "bottom", "side",
    "edge", "corner", "middle", "center", "centre", "end", "foot", "inside",
    "outside", "upstairs", "downstairs", "forward", "backward", "backwards",
    "ahead", "straight", "out", "away", "far", "near", "nearby", "distant",
    "closest", "nearest", "upper", "lower", "adjacent", "opposite",
})
_ORDINALS = frozenset({
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "next", "last", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten",
})
_COLORS = frozenset({
    "red", "gray", "grey", "blue", "green", "black", "white", "brown",
    "yellow", "orange", "pink", "purple", "beige", "tan", "silver", "gold",
    "golden", "dark", "light",
})
_APPEARANCE_WORDS = frozenset({
    "rectangular", "square", "round", "circular", "oval", "double", "single",
    "large", "small", "big", "little", "tall", "short", "long", "wide",
    "narrow", "wooden", "metal", "glass", "marble", "leather", "fabric",
    "plastic", "curved",
})
_COLLECTIVE_NOUNS = frozenset({
    "set", "pair", "row", "flight", "series", "group", "line",
})
#: Surfaces are relation anchors, never object queries (``on the floor``).
_SURFACE_NOUNS = frozenset({"floor", "ground", "ceiling", "wall", "walls"})
_REGION_HEADS = frozenset({
    "room", "kitchen", "bedroom", "bathroom", "hall", "hallway", "corridor",
    "office", "basement", "attic", "garage", "lobby", "foyer", "entryway",
    "pantry", "balcony", "porch", "patio", "closet", "area",
})
_REGION_PHRASES = frozenset({
    "living room", "dining room", "laundry room", "family room",
    "storage room", "bath room", "guest room",
})
#: A conservative object lexicon used only to type a head noun and to repair a
#: single-character spelling slip.  It is not used to add a missing landmark.
_OBJECT_NOUNS = frozenset({
    "door", "doors", "doorway", "doorways", "table", "tables", "bed", "beds",
    "chair", "chairs", "couch", "couches", "sofa", "sofas", "armchair",
    "armchairs", "refrigerator", "refrigerators", "fridge", "sink", "sinks",
    "counter", "counters", "cabinet", "cabinets", "shelf", "shelves",
    "window", "windows", "stairs", "staircase", "toilet", "bathtub",
    "shower", "mirror", "picture", "pictures", "painting", "plant", "plants",
    "lamp", "lamps", "rug", "rugs", "carpet", "carpets", "cloth", "comforter",
    "blanket", "pillow", "plaque", "sign", "television", "tv", "desk",
    "dresser", "wardrobe", "oven", "stove", "microwave", "dishwasher",
    "washer", "dryer", "trash", "bin", "box", "book", "bookshelf", "curtain",
    "blinds", "fan", "fireplace", "bench", "stool", "pot", "pan", "bowl",
    "cup", "bottle", "basket", "towel", "mat", "doormat", "railing", "column",
    "pillar", "statue", "fountain", "cushion", "vase",
})
_PATH_NOUNS = frozenset({"path", "walkway", "passage", "route"})
_GENERIC_NOUNS = frozenset({
    "way", "thing", "things", "something", "anything", "place", "spot",
})
#: Nouns that describe a part/covering of another object in ``with`` phrases.
_COMPONENT_NOUNS = frozenset({
    "comforter", "blanket", "pillow", "cloth", "cover", "cushion", "sheet",
    "duvet", "quilt", "towel", "mat", "rug", "carpet", "curtain", "blind",
    "shade", "flower", "plant", "picture", "painting", "lamp", "shelf",
    "vase", "bowl",
})
_MOTION_VERBS = frozenset({
    "walk", "go", "head", "move", "turn", "pass", "enter", "exit", "cross",
    "stop", "continue", "travel", "proceed", "navigate", "leave", "approach",
    "reach", "climb", "descend", "ascend", "veer", "hike", "follow", "push",
    "pull", "run", "drive", "step",
})
_SEE_VERBS = frozenset({"see", "sees", "saw", "seen", "notice", "notices", "spot", "spots"})
_STOP_VERBS = frozenset({"stop", "stops", "stopping"})
_EXIT_VERBS = frozenset({"exit", "exits", "exiting", "leave", "leaves", "leaving"})
_NEGATION_WORDS = frozenset({"no", "not", "never", "don't"})
_KNOWN_WORDS = frozenset().union(
    _DETERMINERS, _PRONOUNS, _AUXILIARIES, _VERBS, _CONNECTIVES,
    _PREPOSITIONS, _SPATIAL_WORDS, _ORDINALS, _COLORS, _APPEARANCE_WORDS,
    _COLLECTIVE_NOUNS, _SURFACE_NOUNS, _REGION_HEADS, _OBJECT_NOUNS,
    _PATH_NOUNS, _GENERIC_NOUNS,
)

_MULTIWORD_PREPOSITIONS: tuple[tuple[str, ...], ...] = tuple(
    tuple(text.split())
    for text in sorted(
        (
            "in the middle of", "in the center of", "in the centre of",
            "on the left side of", "on the right side of", "at the foot of",
            "at the top of", "at the end of", "in front of", "in back of",
            "on top of", "next to", "close to", "across from", "outside of",
            "inside of", "to the left of", "to the right of", "foot of",
            "top of", "side of", "edge of", "corner of", "middle of",
            "center of", "end of", "back of", "front of", "out of",
            "away from", "covered with", "covered in", "covered by",
            "left of", "right of", "in the corner of",
        ),
        key=lambda value: len(value.split()),
        reverse=True,
    )
)

_PREP_GROUPS: dict[str, frozenset[str]] = {
    "source": frozenset({"out of", "from", "away from"}),
    "passage": frozenset({"through", "past", "across", "along", "over"}),
    "destination": frozenset({
        "to", "toward", "towards", "into", "onto", "up", "down", "off", "for",
    }),
    "locative": frozenset({
        "in", "on", "at", "near", "next to", "beside", "behind", "between",
        "above", "below", "under", "inside", "outside", "close to",
        "across from", "at the foot of", "at the top of", "at the end of",
        "in the middle of", "in the center of", "in the corner of",
        "in front of", "in back of", "on top of", "outside of", "inside of",
        "foot of", "top of", "end of", "side of", "edge of", "corner of",
        "middle of", "center of", "back of", "front of", "left of",
        "right of", "to the left of", "to the right of",
    }),
    "with": frozenset({"with", "covered in", "covered with", "covered by"}),
    "without": frozenset({"without"}),
}
_PROXIMITY_PREPS = frozenset({"near", "next to", "beside", "close to", "across from"})
_PART_PREPS = frozenset({"foot of", "top of", "end of", "side of", "edge of", "corner of"})
_COVERED_PREPS = frozenset({"covered in", "covered with", "covered by"})
_PATH_PREPS = frozenset({"through", "past", "into", "to", "toward", "towards", "across", "along"})

_PROPOSAL_TYPES = frozenset({
    "object", "region", "path", "surface", "attribute_entity", "ocr_text", "unknown",
})
_PROPOSAL_STATUSES = frozenset({"confirmed", "uncertain", "rejected"})


class BackendOutputError(ValueError):
    """Raised when an instruction-decomposition backend returns unusable JSON."""


class DecompositionBackend(Protocol):
    """A pluggable instruction back end.

    ``propose`` receives the complete original instruction and returns either a
    JSON string or a mapping with a ``"mentions"`` list.  Each mention needs at
    least ``{"text": "<verbatim phrase>"}``.  The decomposer validates every
    phrase against the instruction, so a model cannot introduce an object that
    is not in the sentence.
    """

    name: str

    def propose(self, instruction: str) -> Any:
        """Return mention proposals for one instruction."""


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int
    kind: str

    @property
    def word(self) -> str:
        return self.text.casefold()

    @property
    def span(self) -> Span:
        return (self.start, self.end)


@dataclass(frozen=True)
class _Chunk:
    run: tuple[_Token, ...]
    source_span: Span
    text: str
    head: _Token
    head_noun: str
    premods: tuple[_Token, ...]
    attributes: tuple[Attribute, ...]
    landmark_type: str
    status: str
    normalized_phrase: str
    normalizations: tuple[Normalization, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _GroundedMention:
    text: str
    source_span: Span
    head_noun: str
    head_span: Span
    landmark_type: str
    attributes: tuple[Attribute, ...]
    polarity: str
    status: str
    normalized_phrase: str
    normalizations: tuple[Normalization, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Proposal:
    mentions: tuple[Mapping[str, Any], ...]
    ocr_texts: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Grounding:
    mentions: tuple[_GroundedMention, ...]
    rejected: tuple[RejectedCandidate, ...]
    normalizations: tuple[Normalization, ...]
    warnings: tuple[str, ...]


def _classify(token: str) -> str:
    if not _WORD_RE.match(token):
        return "punct"
    value = token.casefold()
    if value in _DETERMINERS:
        return "determiner"
    if value in _PRONOUNS:
        return "pronoun"
    if value in _AUXILIARIES:
        return "auxiliary"
    if value in _VERBS:
        return "verb"
    if value in _NEGATION_WORDS:
        return "negation"
    if value in _CONNECTIVES:
        return "connective"
    if value in _PREPOSITIONS:
        return "preposition"
    if value in _COLLECTIVE_NOUNS:
        return "collective"
    if value in _ORDINALS:
        return "ordinal"
    if value in _COLORS:
        return "color"
    if value in _APPEARANCE_WORDS:
        return "appearance"
    if value in _SPATIAL_WORDS:
        return "spatial"
    if value.isdigit():
        return "number"
    return "content"


def _tokenize(text: str, start: int = 0, end: int | None = None) -> list[_Token]:
    limit = len(text) if end is None else end
    tokens = [
        _Token(match.group(0), match.start(), match.end(), _classify(match.group(0)))
        for match in _TOKEN_RE.finditer(text, start, limit)
    ]
    return tokens


def _sentence_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for match in re.finditer(r"[.!?](\s+|$)", text):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [span for span in spans if text[span[0]:span[1]].strip()]


_OCR_PATTERNS = (
    re.compile(r'"([^"]+)"'),
    re.compile(
        r"\b(?:saying|reading|labeled|labelled|says|reads)\s+"
        r"([A-Z][A-Z0-9]*(?:[ -][A-Z0-9]+){0,5})"
    ),
)


def _quoted_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    for pattern in _OCR_PATTERNS:
        for match in pattern.finditer(text):
            group = 1
            spans.append((match.start(group), match.end(group)))
    spans = [span for span in spans if text[span[0]:span[1]].strip()]
    spans.sort()
    unique: list[Span] = []
    for span in spans:
        if any(
            start <= span[0] and span[1] <= end for start, end in unique
        ):
            continue
        unique.append(span)
    return unique


def _merge_prepositions(text: str, tokens: Sequence[_Token]) -> list[_Token]:
    merged: list[_Token] = []
    index = 0
    while index < len(tokens):
        match: tuple[str, ...] | None = None
        for words in _MULTIWORD_PREPOSITIONS:
            if index + len(words) > len(tokens):
                continue
            if all(
                tokens[index + offset].word == word
                for offset, word in enumerate(words)
            ):
                match = words
                break
        if match is None:
            merged.append(tokens[index])
            index += 1
            continue
        first = tokens[index]
        last = tokens[index + len(match) - 1]
        merged.append(_Token(
            text[first.start:last.end], first.start, last.end, "preposition",
        ))
        index += len(match)
    return merged


def _restricted_distance(left: str, right: str) -> int:
    """Edit distance capped at 2 (substitution/deletion/adjacent swap)."""

    left = left.casefold()
    right = right.casefold()
    if abs(len(left) - len(right)) > 1:
        return 2
    if len(left) == len(right):
        diff = [i for i in range(len(left)) if left[i] != right[i]]
        if not diff:
            return 0
        if len(diff) == 1:
            return 1
        if (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and left[diff[0]] == right[diff[1]]
            and left[diff[1]] == right[diff[0]]
        ):
            return 1
        return 2
    if len(left) < len(right):
        left, right = right, left
    skipped = False
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
            continue
        if skipped:
            return 2
        skipped = True
        i += 1
    return 1 if i >= len(left) - 1 else 2


def _np_is_negated(gap: Sequence[_Token]) -> bool:
    """True when negation scopes over the following noun phrase.

    ``without the red carpet`` and ``with no window`` negate the phrase; the
    ``not`` in ``do not stop before the window`` belongs to the verb and must
    not make the window negative.
    """

    for token in reversed(gap):
        if token.kind == "determiner":
            continue
        return token.word in _NEGATION_WORDS
    return False


def _trim_end(text: str, end: int) -> int:
    while end > 0 and text[end - 1].isspace():
        end -= 1
    return end


def _prep_group(preposition: str) -> str | None:
    for group, values in _PREP_GROUPS.items():
        if preposition in values:
            return group
    return None


def _repair_glued_words(
    text: str,
    tokens: Sequence[_Token],
) -> tuple[list[_Token], list[Normalization]]:
    """Split a word-boundary ASR error such as ``patha nd`` into ``path``.

    Only the content prefix is kept, and only when the concatenation really is
    a known word plus ``and``/``or``.  The connector itself is not emitted, so
    no synthetic span ever enters the schema.
    """

    repaired: list[_Token] = []
    normalizations: list[Normalization] = []
    index = 0
    while index < len(tokens):
        first = tokens[index]
        second = tokens[index + 1] if index + 1 < len(tokens) else None
        if (
            second is not None
            and first.kind == "content"
            and second.kind == "content"
            and 1 <= len(second.text) <= 3
        ):
            concatenated = first.text + second.text
            for connector in ("and", "or"):
                if not concatenated.casefold().endswith(connector):
                    continue
                prefix = concatenated[:-len(connector)]
                if (
                    len(prefix) >= 3
                    and prefix.isalpha()
                    and prefix.casefold() in _KNOWN_WORDS
                ):
                    repaired.append(_Token(
                        prefix, first.start, first.start + len(prefix),
                        _classify(prefix),
                    ))
                    normalizations.append(Normalization(
                        source_span=(first.start, second.end),
                        raw_text=text[first.start:second.end],
                        normalized_text=f"{prefix} {connector}",
                        reason="glued_connectives_split",
                    ))
                    index += 2
                    break
            else:
                repaired.append(first)
                index += 1
            continue
        repaired.append(first)
        index += 1
    return repaired, normalizations


def _asr_motion_word(
    tokens: Sequence[_Token],
) -> tuple[_Token, str] | None:
    """Detect a sentence-initial action word misspelled as a noun (``Wall``)."""

    for index, token in enumerate(tokens):
        if token.kind != "content":
            continue
        if any(other.kind != "determiner" for other in tokens[:index]):
            return None
        following = next(
            (other for other in tokens[index + 1:] if other.kind != "determiner"),
            None,
        )
        if following is None or following.kind != "preposition":
            return None
        if following.word not in _PATH_PREPS:
            return None
        candidates = [
            verb for verb in _MOTION_VERBS
            if _restricted_distance(token.word, verb) == 1
        ]
        if len(candidates) == 1:
            return token, candidates[0]
        return None
    return None


def _chunks(
    text: str, tokens: Sequence[_Token],
) -> list[_Chunk]:
    noun_kinds = {
        "content", "collective", "color", "appearance", "ordinal", "number",
    }
    # Negation markers are never part of an object noun phrase.
    chunks: list[_Chunk] = []
    index = 0
    while index < len(tokens):
        if tokens[index].kind not in noun_kinds:
            index += 1
            continue
        last = index
        while last + 1 < len(tokens) and tokens[last + 1].kind in noun_kinds:
            last += 1
        run = list(tokens[index:last + 1])
        content = [token for token in run if token.kind in {"content", "collective"}]
        if content:
            chunks.append(_Chunk(
                run=tuple(run),
                source_span=(run[0].start, run[-1].end),
                text=text[run[0].start:run[-1].end],
                head=content[-1],
                head_noun=content[-1].word,
                premods=tuple(token for token in run if token is not content[-1]),
                attributes=(),
                landmark_type="unknown",
                status="confirmed",
                normalized_phrase=text[run[0].start:run[-1].end],
                normalizations=(),
            ))
        index = last + 1

    merged: list[_Chunk] = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        match = re.match(r"\s+of\s+", text[current.source_span[1]:])
        if (
            current.head.word in _COLLECTIVE_NOUNS
            and match is not None
            and index + 1 < len(chunks)
        ):
            following = chunks[index + 1]
            of_start = current.source_span[1] + match.start() + 1
            of_token = _Token("of", of_start, of_start + 2, "preposition")
            run = current.run + (of_token,) + following.run
            head = following.head
            merged.append(_Chunk(
                run=run,
                source_span=(current.source_span[0], following.source_span[1]),
                text=text[current.source_span[0]:following.source_span[1]],
                head=head,
                head_noun=head.word,
                premods=tuple(token for token in run if token is not head),
                attributes=(),
                landmark_type="unknown",
                status="confirmed",
                normalized_phrase=text[
                    current.source_span[0]:following.source_span[1]
                ],
                normalizations=(),
            ))
            index += 2
            continue
        merged.append(current)
        index += 1
    return merged


def _type_of(chunk: _Chunk) -> str:
    head = chunk.head_noun
    phrase = chunk.normalized_phrase.casefold()
    if head in _SURFACE_NOUNS:
        return "surface"
    if head in _REGION_HEADS or phrase in _REGION_PHRASES or any(
        phrase.endswith(" " + region) for region in _REGION_PHRASES
    ):
        return "region"
    if head in _PATH_NOUNS:
        return "path"
    if head in _OBJECT_NOUNS:
        return "object"
    if head in _GENERIC_NOUNS:
        return "generic"
    return "unknown"


def _attributes_of(
    text: str, chunk: _Chunk, *, region: bool,
) -> tuple[Attribute, ...]:
    attributes: list[Attribute] = []
    premods = chunk.premods
    index = 0
    while index < len(premods):
        token = premods[index]
        if token.kind == "preposition":
            index += 1
            continue
        if token.kind == "ordinal":
            attributes.append(Attribute(token.text, "sequence", token.span))
            index += 1
            continue
        if token.kind == "number":
            attributes.append(Attribute(token.text, "quantity", token.span))
            index += 1
            continue
        if token.kind == "collective":
            end = token.end
            if index + 1 < len(premods) and premods[index + 1].word == "of":
                end = premods[index + 1].end
                index += 1
            attributes.append(Attribute(
                text[token.start:end], "collective", (token.start, end),
            ))
            index += 1
            continue
        if token.kind == "color":
            if index + 1 < len(premods) and premods[index + 1].kind == "content":
                following = premods[index + 1]
                attributes.append(Attribute(
                    text[token.start:following.end],
                    "material",
                    (token.start, following.end),
                ))
                index += 2
                continue
            attributes.append(Attribute(token.text, "color", token.span))
            index += 1
            continue
        if token.kind == "appearance":
            attributes.append(Attribute(token.text, "appearance", token.span))
            index += 1
            continue
        if token.kind == "content":
            if not region:
                attributes.append(Attribute(token.text, "qualifier", token.span))
            index += 1
            continue
        index += 1
    return tuple(attributes)


def _apply_spelling_repair(
    chunk: _Chunk,
) -> _Chunk:
    head = chunk.head_noun
    if head in _KNOWN_WORDS or len(head) < 4:
        return chunk
    candidates = sorted({
        word for word in (
            _OBJECT_NOUNS | _REGION_HEADS | _PATH_NOUNS | _SURFACE_NOUNS
        )
        if _restricted_distance(head, word) == 1
    })
    if len(candidates) != 1:
        return replace(
            chunk, status="uncertain",
            notes=("unknown_head_noun",),
        )
    corrected = candidates[0]
    relative_start = chunk.head.start - chunk.source_span[0]
    relative_end = chunk.head.end - chunk.source_span[0]
    normalized = (
        chunk.text[:relative_start] + corrected + chunk.text[relative_end:]
    )
    normalization = Normalization(
        source_span=chunk.head.span,
        raw_text=chunk.head.text,
        normalized_text=corrected,
        reason="unknown_head_noun_spelling_correction",
    )
    corrected_head = _Token(
        corrected, chunk.head.start, chunk.head.end, "content",
    )
    return replace(
        chunk,
        head=corrected_head,
        head_noun=corrected,
        normalized_phrase=normalized,
        normalizations=chunk.normalizations + (normalization,),
        notes=chunk.notes + ("spelling_normalized",),
    )


def _proposal_result(
    text: str,
) -> tuple[tuple[Mapping[str, Any], ...], tuple[OcrText, ...], tuple[RejectedCandidate, ...],
           tuple[Normalization, ...], tuple[str, ...]]:
    """Run the deterministic proposer for one instruction."""

    mentions: list[Mapping[str, Any]] = []
    rejected: list[RejectedCandidate] = []
    normalizations: list[Normalization] = []
    warnings: list[str] = []
    quotes = _quoted_spans(text)

    for sentence_start, sentence_end in _sentence_spans(text):
        raw_tokens = []
        for token in _tokenize(text, sentence_start, sentence_end):
            if any(
                token.start >= q_start and token.end <= q_end
                for q_start, q_end in quotes
            ):
                token = _Token(token.text, token.start, token.end, "quoted")
            raw_tokens.append(token)
        tokens, repairs = _repair_glued_words(text, raw_tokens)
        normalizations.extend(repairs)
        asr = _asr_motion_word(tokens)
        if asr is not None:
            token, verb = asr
            tokens = [item for item in tokens if item is not token]
            rejected.append(RejectedCandidate(
                text=token.text,
                source_span=token.span,
                reason="asr_motion_word",
                detail=f"likely misspelling of action verb {verb!r}; not a landmark",
            ))
            normalizations.append(Normalization(
                source_span=token.span,
                raw_text=token.text,
                normalized_text=verb,
                reason="asr_motion_word_correction",
            ))
            warnings.append(f"asr_motion_word:{token.text}->{verb}")
        tokens = _merge_prepositions(text, tokens)
        chunks = _chunks(text, tokens)
        for chunk in chunks:
            chunk = _apply_spelling_repair(chunk)
            landmark_type = _type_of(chunk)
            if landmark_type == "generic":
                reason = (
                    "direction_correction_phrase"
                    if chunk.head_noun == "way" else "generic_noun"
                )
                rejected.append(RejectedCandidate(
                    text=chunk.text,
                    source_span=chunk.source_span,
                    reason=reason,
                    detail=chunk.head_noun,
                ))
                continue
            if landmark_type == "surface":
                rejected.append(RejectedCandidate(
                    text=chunk.text,
                    source_span=chunk.source_span,
                    reason="surface_relation_anchor",
                    detail=(
                        "surfaces are relation anchors, not object queries"
                    ),
                ))
                landmark_type = "surface"
            if landmark_type == "unknown" and chunk.status != "uncertain":
                warnings.append(f"unknown_head_noun:{chunk.head_noun}")
            mentions.append({
                "text": chunk.text,
                "source_span": chunk.source_span,
                "head_noun": chunk.head_noun,
                "head_span": chunk.head.span,
                "landmark_type": (
                    landmark_type if landmark_type != "generic" else "unknown"
                ),
                "attributes": [
                    {
                        "text": attribute.text,
                        "kind": attribute.kind,
                        "source_span": attribute.source_span,
                    }
                    for attribute in _attributes_of(
                        text, chunk, region=landmark_type == "region",
                    )
                ],
                "polarity": "positive",
                "status": chunk.status,
                "normalized_phrase": chunk.normalized_phrase,
                "normalizations": [
                    normalization.to_dict()
                    for normalization in chunk.normalizations
                ],
            })
    ocr_texts = tuple(
        OcrText(text=text[start:end], source_span=(start, end))
        for start, end in quotes
    )
    return (
        tuple(mentions), ocr_texts, tuple(rejected),
        tuple(normalizations), tuple(warnings),
    )


class RuleBasedProposer:
    """Deterministic, dependency-free mention proposer.

    This is the default backend.  It only proposes phrases whose text is an
    exact instruction slice; the binder still re-validates every span.
    """

    name = "rule_based_v1"

    def propose(self, instruction: str) -> _Proposal:
        mentions, _ocr, rejected, _normalizations, warnings = (
            _proposal_result(instruction)
        )
        return _Proposal(mentions=mentions, ocr_texts=(), warnings=warnings)


@dataclass(frozen=True)
class CallableBackend:
    """Adapter for a local model, a script or a test double.

    The callable receives the raw instruction and returns a JSON string or a
    mapping.  Model loading is intentionally *not* implemented here: the
    repository has no verified Qwen3.5-4B loader, so the caller supplies one.

    Example (after a verified local loader exists)::

        backend = CallableBackend(lambda text: model.generate_json(text),
                                 name="local-qwen3.5-4b")
    """

    generate: Any
    name: str = "callable_backend"

    def propose(self, instruction: str) -> _Proposal:
        output = self.generate(instruction)
        if isinstance(output, str):
            output = parse_backend_json(output)
        return _coerce_proposal(output)


def parse_backend_json(payload: str) -> Mapping[str, Any]:
    """Extract the first JSON object from a model response.

    Code fences and surrounding prose are tolerated; the object itself is then
    validated by the decomposer, so tolerance here cannot introduce a landmark.
    """

    if not isinstance(payload, str) or not payload.strip():
        raise BackendOutputError("backend output is empty")
    text = payload.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise BackendOutputError("backend output contains no JSON object")
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BackendOutputError(f"backend JSON is invalid: {exc}") from exc
    if not isinstance(data, Mapping):
        raise BackendOutputError("backend JSON must be an object")
    return data


def _coerce_proposal(output: Any) -> _Proposal:
    if isinstance(output, _Proposal):
        return output
    if isinstance(output, str):
        output = parse_backend_json(output)
    if isinstance(output, Mapping):
        mentions = output.get("mentions", output.get("landmarks", ()))
        if mentions is None:
            mentions = ()
        if isinstance(mentions, (str, bytes)) or not isinstance(mentions, Iterable):
            raise BackendOutputError("'mentions' must be a list")
        mention_items = []
        for item in mentions:
            if not isinstance(item, Mapping):
                raise BackendOutputError("each mention must be an object")
            mention_items.append(dict(item))
        ocr_items = output.get("ocr_texts", output.get("ocr", ()))
        if ocr_items is None:
            ocr_items = ()
        if isinstance(ocr_items, (str, bytes)) or not isinstance(ocr_items, Iterable):
            raise BackendOutputError("'ocr_texts' must be a list")
        ocr = []
        for item in ocr_items:
            if isinstance(item, Mapping):
                ocr.append(dict(item))
            elif isinstance(item, str):
                ocr.append({"text": item})
            else:
                raise BackendOutputError("each OCR item must be an object")
        warnings = output.get("warnings", ())
        if isinstance(warnings, (str, bytes)) or not isinstance(warnings, Iterable):
            raise BackendOutputError("'warnings' must be a list")
        return _Proposal(
            mentions=tuple(mention_items),
            ocr_texts=tuple(ocr),
            warnings=tuple(str(item) for item in warnings),
        )
    raise BackendOutputError(
        "backend must return a mapping, a JSON object string or a _Proposal"
    )


def _find_within(
    text: str, span: Span, needle: str, cursor: int = 0,
) -> Span | None:
    start = text.find(needle, span[0] + cursor, span[1])
    if start < 0:
        return None
    return (start, start + len(needle))


def _ground_proposals(
    text: str,
    proposal: _Proposal,
) -> _Grounding:
    mentions: list[_GroundedMention] = []
    rejected: list[RejectedCandidate] = []
    normalizations: list[Normalization] = []
    warnings: list[str] = list(proposal.warnings)
    cursor = 0
    for item in proposal.mentions:
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            warnings.append("backend_mention_without_text")
            continue
        declared_span = item.get("source_span")
        explicit_start = item.get("source_start", item.get("start"))
        if explicit_start is None and isinstance(declared_span, (list, tuple)):
            if len(declared_span) == 2:
                explicit_start = declared_span[0]
        if isinstance(explicit_start, int) and explicit_start >= 0:
            if text[explicit_start:explicit_start + len(raw_text)] != raw_text:
                rejected.append(RejectedCandidate(
                    text=raw_text,
                    source_span=(explicit_start, explicit_start + len(raw_text)),
                    reason="backend_span_not_found",
                    detail="declared start does not reproduce the phrase",
                    stage="backend",
                ))
                continue
            start = explicit_start
        else:
            start = text.find(raw_text, cursor)
            if start < 0:
                start = text.find(raw_text)
            if start < 0:
                rejected.append(RejectedCandidate(
                    text=raw_text,
                    source_span=None,
                    reason="backend_span_not_found",
                    detail="phrase is not a substring of the instruction",
                    stage="backend",
                ))
                continue
        end = start + len(raw_text)
        cursor = end
        span = (start, end)

        head_noun = item.get("head_noun")
        if not isinstance(head_noun, str) or not head_noun.strip():
            words = [
                token.word for token in _tokenize(text, start, end)
                if token.kind in {"content", "collective"}
            ]
            head_noun = words[-1] if words else raw_text.strip()
        declared_head = item.get("head_span")
        head_span = None
        if isinstance(declared_head, (list, tuple)) and len(declared_head) == 2:
            candidate = (int(declared_head[0]), int(declared_head[1]))
            if start <= candidate[0] < candidate[1] <= end:
                head_span = candidate
        if head_span is None:
            head_span = _find_within(text, span, head_noun)
        if head_span is None:
            warnings.append(
                f"backend_head_noun_not_in_phrase:{head_noun}:{raw_text}"
            )
            head_span = span
        landmark_type = str(item.get("landmark_type", "object"))
        status = str(item.get("status", "confirmed"))
        if landmark_type not in _PROPOSAL_TYPES:
            warnings.append(f"backend_invalid_type:{landmark_type}")
            landmark_type = "unknown"
            status = "uncertain"
        if status not in _PROPOSAL_STATUSES:
            warnings.append(f"backend_invalid_status:{status}")
            status = "uncertain"
        polarity = str(item.get("polarity", "positive"))
        if polarity not in {"positive", "negative"}:
            warnings.append(f"backend_invalid_polarity:{polarity}")
            polarity = "positive"
        attributes: list[Attribute] = []
        for attribute_item in item.get("attributes", ()) or ():
            if not isinstance(attribute_item, Mapping):
                warnings.append("backend_attribute_not_an_object")
                continue
            attribute_text = attribute_item.get("text")
            if not isinstance(attribute_text, str) or not attribute_text.strip():
                warnings.append("backend_attribute_without_text")
                continue
            declared_attribute_span = attribute_item.get("source_span")
            attribute_span = None
            if (
                isinstance(declared_attribute_span, (list, tuple))
                and len(declared_attribute_span) == 2
            ):
                candidate = (
                    int(declared_attribute_span[0]),
                    int(declared_attribute_span[1]),
                )
                if span[0] <= candidate[0] < candidate[1] <= span[1]:
                    attribute_span = candidate
            if attribute_span is None:
                attribute_span = _find_within(text, span, attribute_text)
            if attribute_span is None:
                warnings.append(
                    f"backend_attribute_not_in_phrase:{attribute_text}"
                )
                continue
            attributes.append(Attribute(
                text=attribute_text,
                kind=str(attribute_item.get("kind", "qualifier")),
                source_span=attribute_span,
            ))
        normalized_phrase = item.get("normalized_phrase", raw_text)
        if not isinstance(normalized_phrase, str) or not normalized_phrase.strip():
            normalized_phrase = raw_text
        mention_normalizations = []
        for normalization_item in item.get("normalizations", ()) or ():
            try:
                mention_normalizations.append(
                    Normalization.from_dict(normalization_item)
                )
            except SchemaError:
                warnings.append("backend_invalid_normalization")
        mentions.append(_GroundedMention(
            text=raw_text,
            source_span=span,
            head_noun=head_noun,
            head_span=head_span,
            landmark_type=landmark_type,
            attributes=tuple(attributes),
            polarity=polarity,
            status=status,
            normalized_phrase=normalized_phrase,
            normalizations=tuple(mention_normalizations),
            notes=tuple(
                str(note) for note in item.get("notes", ()) if isinstance(note, str)
            ),
        ))
    mentions.sort(key=lambda mention: mention.source_span)
    non_overlapping: list[_GroundedMention] = []
    last_end = -1
    for mention in mentions:
        if mention.source_span[0] < last_end:
            rejected.append(RejectedCandidate(
                text=mention.text,
                source_span=mention.source_span,
                reason="overlapping_mention",
                detail="proposed phrases overlap; the later phrase was refused",
                stage="backend",
            ))
            continue
        non_overlapping.append(mention)
        last_end = mention.source_span[1]
    return _Grounding(
        mentions=tuple(non_overlapping),
        rejected=tuple(rejected),
        normalizations=tuple(normalizations),
        warnings=tuple(warnings),
    )


def _sentence_tokens(
    text: str, start: int, end: int,
) -> list[_Token]:
    quotes = _quoted_spans(text)
    tokens = []
    for token in _tokenize(text, start, end):
        if any(
            token.start >= q_start and token.end <= q_end
            for q_start, q_end in quotes
        ):
            token = _Token(token.text, token.start, token.end, "quoted")
        tokens.append(token)
    return _merge_prepositions(text, tokens)


def _post_direction(
    text: str, tokens: Sequence[_Token], start: int, end: int,
) -> tuple[str, Span, str] | None:
    """Detect ``on the far right`` / ``to your left`` after a mention."""

    window = [token for token in tokens if token.start >= start and token.end <= end]
    if not window:
        return None
    first = window[0]
    if first.kind != "preposition" or first.word not in {"on", "to", "at"}:
        return None
    index = 1
    if index < len(window) and window[index].kind in {"determiner", "pronoun"}:
        index += 1
    directions: list[_Token] = []
    while index < len(window) and window[index].kind == "spatial":
        directions.append(window[index])
        index += 1
    if not directions:
        return None
    value = text[directions[0].start:directions[-1].end]
    return first.word, (first.start, directions[-1].end), value


def _bind(
    text: str,
    grounded: Sequence[_GroundedMention],
    ocr_texts: Sequence[OcrText],
    rejected: Sequence[RejectedCandidate],
    normalizations: Sequence[Normalization],
    warnings: Sequence[str],
    backend: str,
) -> InstructionParse:
    sentences = _sentence_spans(text)
    landmarks: list[Landmark] = []
    relations: list[Relation] = []
    constraints: list[Constraint] = []
    rejected_list = list(rejected)
    warning_list = list(warnings)
    normalizations_list = list(normalizations)
    last_verification: Landmark | None = None
    stop_condition = StopCondition(present=False)
    stop_sentence_index: int | None = None
    stop_target_id: str | None = None
    stop_relation_ids: list[str] = []
    stop_actions: list[Action] = []
    stop_span: Span | None = None

    def add_relation(relation: Relation) -> None:
        if relation.subject_id is not None and relation.subject_id == relation.object_id:
            warning_list.append(
                f"dropped_self_relation:{relation.relation_type}"
            )
            return
        for existing in relations:
            if (
                existing.relation_type == relation.relation_type
                and existing.subject_id == relation.subject_id
                and existing.object_id == relation.object_id
                and existing.value == relation.value
            ):
                warning_list.append(
                    f"dropped_duplicate_relation:{relation.relation_type}"
                )
                return
        relations.append(relation)

    for sentence_index, (sentence_start, sentence_end) in enumerate(sentences):
        tokens = _sentence_tokens(text, sentence_start, sentence_end)
        sentence_mentions = [
            mention for mention in grounded
            if sentence_start <= mention.source_span[0] < sentence_end
        ]
        stop_token = next(
            (token for token in tokens if token.word in _STOP_VERBS), None
        )
        if stop_token is not None:
            preceding = [
                token for token in tokens if token.end <= stop_token.start
            ]
            if preceding and preceding[-1].word in _NEGATION_WORDS:
                warning_list.append("negated_stop_ignored")
                stop_token = None
        previous_end = sentence_start
        previous_landmark: Landmark | None = None
        sentence_last_targetable: Landmark | None = None
        stop_target_assigned = False

        for mention_index, mention in enumerate(sentence_mentions):
            next_start = (
                sentence_mentions[mention_index + 1].source_span[0]
                if mention_index + 1 < len(sentence_mentions)
                else sentence_end
            )
            gap = [
                token for token in tokens
                if token.start >= previous_end and token.end <= mention.source_span[0]
            ]
            gap_preps = [token for token in gap if token.kind == "preposition"]
            preposition = gap_preps[-1].word if gap_preps else None
            group = _prep_group(preposition) if preposition else None
            previous_end = mention.source_span[1]

            if mention.status == "rejected":
                rejected_list.append(RejectedCandidate(
                    text=mention.text,
                    source_span=mention.source_span,
                    reason="backend_rejected",
                    detail="the backend marked this mention as rejected",
                    stage="backend",
                ))
                continue
            if mention.landmark_type == "ocr_text":
                rejected_list.append(RejectedCandidate(
                    text=mention.text,
                    source_span=mention.source_span,
                    reason="ocr_text_separate",
                    detail="OCR text is emitted separately, never as a query",
                ))
                continue
            if mention.landmark_type == "surface":
                if not any(
                    candidate.source_span == mention.source_span
                    and candidate.reason == "surface_relation_anchor"
                    for candidate in rejected_list
                ):
                    rejected_list.append(RejectedCandidate(
                        text=mention.text,
                        source_span=mention.source_span,
                        reason="surface_relation_anchor",
                        detail="surfaces are relation anchors, not object queries",
                    ))
                if group in {"locative", "passage", "destination", "source"}:
                    add_relation(Relation(
                        relation_id=f"rel_{len(relations) + 1}",
                        relation_type={
                            "locative": "locative",
                            "passage": "passage",
                            "destination": "destination",
                            "source": "source",
                        }[group],
                        source_span=(gap_preps[-1].start, mention.source_span[1]),
                        source_text=text[gap_preps[-1].start:mention.source_span[1]],
                        preposition=gap_preps[-1].word,
                        subject_id=(
                            previous_landmark.landmark_id
                            if previous_landmark else None
                        ),
                        object_entity=EntityRef(
                            text=mention.text,
                            entity_type="surface",
                            source_span=mention.source_span,
                            head_noun=mention.head_noun,
                        ),
                    ))
                if previous_landmark is not None:
                    direction = _post_direction(
                        text, tokens, mention.source_span[1], next_start,
                    )
                    if direction is not None:
                        prep, span, value = direction
                        add_relation(Relation(
                            relation_id=f"rel_{len(relations) + 1}",
                            relation_type="direction",
                            source_span=span,
                            source_text=text[span[0]:span[1]],
                            preposition=prep,
                            subject_id=previous_landmark.landmark_id,
                            value=value,
                        ))
                continue

            # Deterministic typing is authoritative for every known head.
            head = mention.head_noun.casefold()
            phrase = mention.normalized_phrase.casefold()
            landmark_type = mention.landmark_type
            if head in _REGION_HEADS or phrase in _REGION_PHRASES:
                landmark_type = "region"
            elif head in _PATH_NOUNS:
                landmark_type = "path"
            elif head in _OBJECT_NOUNS:
                landmark_type = "object"
            elif head in _GENERIC_NOUNS:
                landmark_type = "unknown"
                rejected_list.append(RejectedCandidate(
                    text=mention.text,
                    source_span=mention.source_span,
                    reason="generic_noun",
                    detail=head,
                ))
            elif landmark_type not in _PROPOSAL_TYPES or landmark_type == "surface":
                landmark_type = "unknown"
            status = "uncertain" if landmark_type == "unknown" else mention.status

            # Coreference: a later mention with the same head and no new
            # appearance attributes refers to the same object.
            landmark: Landmark | None = None
            if group in {"locative", "with", "without"}:
                for candidate in landmarks:
                    if (
                        candidate.head_noun.casefold() == mention.head_noun.casefold()
                        and candidate.landmark_type == landmark_type
                        and not any(
                            attribute.kind in {
                                "color", "appearance", "material", "sequence",
                            }
                            for attribute in mention.attributes
                        )
                    ):
                        landmark = candidate
                        break
            if landmark is not None:
                updated_mentions = landmark.mentions + (
                    Mention(mention.text, mention.source_span),
                )
                landmark = replace(landmark, mentions=updated_mentions)
                for position, item in enumerate(landmarks):
                    if item.landmark_id == landmark.landmark_id:
                        landmarks[position] = landmark
                        break
                warning_list.append(
                    f"coreference_merged:{mention.text}->{landmark.landmark_id}"
                )
            else:
                role = "target"
                if group == "source":
                    role = "source"
                elif group == "passage":
                    role = "passage"
                elif group == "destination":
                    role = "target"
                elif group == "locative":
                    role = "reference"
                elif group == "without":
                    role = "constraint"
                elif group == "with":
                    role = (
                        "attribute"
                        if mention.head_noun.casefold() in _COMPONENT_NOUNS
                        else "reference"
                    )
                if preposition in _COVERED_PREPS:
                    role = "attribute"
                    landmark_type = "attribute_entity"
                if group == "without" or _np_is_negated(gap):
                    role = "constraint"
                    polarity = "negative"
                else:
                    polarity = mention.polarity
                if polarity == "negative":
                    role = "constraint"
                if any(token.word in _SEE_VERBS for token in gap):
                    role = "verification"
                if (
                    landmark_type == "region"
                    and any(token.word in _EXIT_VERBS for token in gap)
                ):
                    role = "source"
                if role == "attribute":
                    landmark_type = "attribute_entity"
                confidence = 1.0 if status == "confirmed" else 0.5
                landmark = Landmark(
                    landmark_id=f"lm_{len(landmarks) + 1}",
                    source_span=mention.source_span,
                    source_text=mention.text,
                    normalized_phrase=mention.normalized_phrase,
                    head_noun=mention.head_noun,
                    head_span=mention.head_span,
                    landmark_type=landmark_type,
                    role=role,
                    polarity=polarity,
                    sequence_index=len(landmarks) + 1,
                    attributes=mention.attributes,
                    normalizations=mention.normalizations,
                    confidence=confidence,
                    status=status,
                    notes=mention.notes,
                )
                landmarks.append(landmark)
                if role == "verification":
                    last_verification = landmark

            if landmark.landmark_type == "region" and group is None:
                if any(token.word in _EXIT_VERBS for token in gap):
                    span = (gap[0].start, landmark.source_span[1])
                    add_relation(Relation(
                        relation_id=f"rel_{len(relations) + 1}",
                        relation_type="source",
                        source_span=span,
                        source_text=text[span[0]:span[1]],
                        preposition=gap[0].word,
                        subject_id=None,
                        object_id=landmark.landmark_id,
                    ))

            if group is not None and preposition is not None:
                relation_type = {
                    "source": "source",
                    "passage": "passage",
                    "destination": "destination",
                    "locative": "locative",
                    "with": "has_component",
                    "without": "negative_condition",
                }[group]
                if preposition in _COVERED_PREPS:
                    relation_type = "covered_with"
                relation_span = (gap_preps[-1].start, mention.source_span[1])
                subject_id = (
                    previous_landmark.landmark_id if previous_landmark else None
                )
                if relation_type == "has_component" and landmark.role != "attribute":
                    relation_type = "locative"
                if (
                    relation_type == "locative"
                    and preposition in _PART_PREPS
                    and any(
                        item.word in _PROXIMITY_PREPS for item in gap_preps
                    )
                ):
                    proximity = next(
                        item for item in gap_preps if item.word in _PROXIMITY_PREPS
                    )
                    relation_type = "proximity"
                    relation_span = (proximity.start, mention.source_span[1])
                    add_relation(Relation(
                        relation_id=f"rel_{len(relations) + 1}",
                        relation_type="proximity",
                        source_span=relation_span,
                        source_text=text[relation_span[0]:relation_span[1]],
                        preposition=proximity.word,
                        subject_id=subject_id,
                        object_id=landmark.landmark_id,
                        value=preposition.split()[0],
                    ))
                else:
                    add_relation(Relation(
                        relation_id=f"rel_{len(relations) + 1}",
                        relation_type=relation_type,
                        source_span=relation_span,
                        source_text=text[relation_span[0]:relation_span[1]],
                        preposition=preposition,
                        subject_id=subject_id,
                        object_id=landmark.landmark_id,
                    ))
                if group == "without":
                    constraint_span = (gap_preps[-1].start, mention.source_span[1])
                    constraints.append(Constraint(
                        constraint_id=f"con_{len(constraints) + 1}",
                        kind="negative_condition",
                        source_span=constraint_span,
                        source_text=text[constraint_span[0]:constraint_span[1]],
                        subject_id=subject_id,
                        target_id=landmark.landmark_id,
                        status="confirmed",
                        notes=("negated landmark; never compiled to a query",),
                    ))
            elif (
                previous_landmark is not None
                and any(token.word in {"where", "which"} for token in gap)
                and any(token.word in {"is", "are", "was", "were"} for token in gap)
            ):
                marker = next(
                    token for token in gap if token.word in {"where", "which"}
                )
                span = (marker.start, landmark.source_span[1])
                add_relation(Relation(
                    relation_id=f"rel_{len(relations) + 1}",
                    relation_type="containment",
                    source_span=span,
                    source_text=text[span[0]:span[1]],
                    preposition=marker.word,
                    subject_id=previous_landmark.landmark_id,
                    object_id=landmark.landmark_id,
                ))

            if stop_token is not None and not stop_target_assigned:
                if mention.source_span[0] > stop_token.start:
                    stop_target_assigned = True
                    stop_target_id = landmark.landmark_id
                    if landmark.role not in {"attribute", "constraint"}:
                        landmark = replace(landmark, role="stop_target")
                        for position, item in enumerate(landmarks):
                            if item.landmark_id == landmark.landmark_id:
                                landmarks[position] = landmark
                                break

            direction = _post_direction(
                text, tokens, mention.source_span[1], next_start,
            )
            if direction is not None:
                prep, span, value = direction
                add_relation(Relation(
                    relation_id=f"rel_{len(relations) + 1}",
                    relation_type="direction",
                    source_span=span,
                    source_text=text[span[0]:span[1]],
                    preposition=prep,
                    subject_id=landmark.landmark_id,
                    value=value,
                ))

            previous_landmark = landmark
            if landmark.role not in {"attribute", "constraint"}:
                sentence_last_targetable = landmark

        if stop_token is not None:
            preceding = [
                token for token in tokens if token.end <= stop_token.start
            ]
            stop_is_negated = bool(preceding) and (
                preceding[-1].word in _NEGATION_WORDS
            )
            if stop_is_negated:
                warning_list.append("negated_stop_ignored")
                stop_token = None
        if stop_token is not None:
            if not stop_target_assigned and sentence_last_targetable is not None:
                stop_target_id = sentence_last_targetable.landmark_id
                promoted = replace(sentence_last_targetable, role="stop_target")
                for position, item in enumerate(landmarks):
                    if item.landmark_id == promoted.landmark_id:
                        landmarks[position] = promoted
                        break
            stop_sentence_index = sentence_index
            stop_span = (stop_token.start, _trim_end(text, sentence_end))
            if stop_target_id is None:
                warning_list.append("stop_without_landmark")
            stop_relations = [
                relation.relation_id for relation in relations
                if stop_target_id is not None
                and stop_target_id in {relation.subject_id, relation.object_id}
                and relation.relation_type not in {
                    "has_component", "negative_condition",
                }
            ]
            stop_relation_ids = stop_relations
            for token in tokens:
                if token.start <= stop_token.end:
                    continue
                if token.word in {"wait", "waits", "waiting"}:
                    stop_actions.append(Action(
                        text=token.text, source_span=token.span,
                    ))

    # Conditional correction (``If you don't ... wrong way. Turn around ...``).
    constraint_sentence_indices: set[int] = set()
    for index, (sentence_start, sentence_end) in enumerate(sentences):
        sentence = text[sentence_start:sentence_end]
        words = {
            token.word
            for token in _tokenize(text, sentence_start, sentence_end)
        }
        if (
            "if" in words
            and (words & {"don't", "do", "not", "doesn't", "didn't"})
            and (words & {"wrong", "correct", "turn", "around"})
        ):
            tokens = _tokenize(text, sentence_start, sentence_end)
            comma = next(
                (token for token in tokens if token.text == ","), None
            )
            condition_end = comma.end if comma is not None else sentence_end
            condition_span = (sentence_start, condition_end)
            consequence_start = comma.end if comma is not None else sentence_end
            consequence_span = (consequence_start, sentence_end) if (
                consequence_start < sentence_end
            ) else None
            correction_span = None
            correction_sentence_index: int | None = None
            for offset, (following_start, following_end) in enumerate(
                sentences[index + 1:], start=1
            ):
                following = text[following_start:following_end].casefold()
                if "turn around" in following or "correct way" in following:
                    correction_span = (
                        following_start, _trim_end(text, following_end),
                    )
                    correction_sentence_index = index + offset
                    break
            actions: list[Action] = []
            if correction_span is not None:
                correction_tokens = _tokenize(
                    text, correction_span[0], correction_span[1],
                )
                turn_index = next(
                    (
                        position for position, token in enumerate(correction_tokens)
                        if token.word == "turn"
                    ),
                    None,
                )
                if turn_index is not None:
                    around = next(
                        (
                            token for token in correction_tokens[turn_index + 1:]
                            if token.word == "around"
                        ),
                        None,
                    )
                    if around is not None:
                        actions.append(Action(
                            text=text[
                                correction_tokens[turn_index].start:around.end
                            ],
                            source_span=(
                                correction_tokens[turn_index].start, around.end,
                            ),
                        ))
                go_index = next(
                    (
                        position for position, token in enumerate(correction_tokens)
                        if token.word in {"go", "walk", "head"}
                    ),
                    None,
                )
                if go_index is not None:
                    start = correction_tokens[go_index].start
                    end = correction_span[1]
                    actions.append(Action(
                        text=text[start:end],
                        source_span=(start, end),
                    ))
            if correction_span is None and consequence_span is not None:
                consequence_text = text[
                    consequence_span[0]:consequence_span[1]
                ].casefold()
                if "turn around" in consequence_text or "correct way" in consequence_text:
                    correction_span = consequence_span
                    correction_sentence_index = index
            source_end = correction_span[1] if correction_span else sentence_end
            source_span = (sentence_start, source_end)
            antecedent_id = (
                last_verification.landmark_id if last_verification else None
            )
            notes = []
            if antecedent_id is not None:
                notes.append(
                    "antecedent is the most recent verification landmark "
                    "(anaphoric 'If you don't')"
                )
            else:
                warning_list.append("conditional_antecedent_not_found")
            constraints.append(Constraint(
                constraint_id=f"con_{len(constraints) + 1}",
                kind="conditional_correction",
                source_span=source_span,
                source_text=text[source_span[0]:source_span[1]],
                subject_id=antecedent_id,
                target_id=antecedent_id,
                condition_span=condition_span,
                condition_text=text[condition_span[0]:condition_span[1]],
                consequence_span=consequence_span,
                consequence_text=(
                    text[consequence_span[0]:consequence_span[1]]
                    if consequence_span else None
                ),
                correction_span=correction_span,
                correction_text=(
                    text[correction_span[0]:correction_span[1]]
                    if correction_span else None
                ),
                actions=tuple(actions),
                status="inferred_anaphora",
                notes=tuple(notes),
            ))
            constraint_sentence_indices.add(index)
            if correction_sentence_index is not None:
                constraint_sentence_indices.add(correction_sentence_index)
    if stop_span is not None:
        stop_condition = StopCondition(
            present=True,
            source_span=stop_span,
            source_text=text[stop_span[0]:stop_span[1]],
            target_id=stop_target_id,
            relation_ids=tuple(stop_relation_ids),
            actions=tuple(stop_actions),
            notes=(
                ("stop clause ended the run",)
                if stop_target_id is not None else ("no landmark after stop",)
            ),
        )
    elif stop_sentence_index is not None:  # pragma: no cover - defensive
        warning_list.append("stop_without_span")

    # Verbatim navigation actions (turn right / continue / stop / wait).  They
    # are intentionally not landmarks and never become perception queries.
    actions_trace: list[Action] = []

    def add_action(start: int, end: int) -> None:
        span = (start, _trim_end(text, end))
        if span[1] <= span[0]:
            return
        if any(span == existing.source_span for existing in actions_trace):
            return
        actions_trace.append(Action(text=text[span[0]:span[1]], source_span=span))

    for sentence_start, sentence_end in sentences:
        sentence_tokens = _merge_prepositions(
            text, _tokenize(text, sentence_start, sentence_end)
        )
        for position, token in enumerate(sentence_tokens):
            if token.kind != "verb" or token.word not in _MOTION_VERBS:
                continue
            end = token.end
            following = (
                sentence_tokens[position + 1]
                if position + 1 < len(sentence_tokens) else None
            )
            if following is not None and following.kind in {"spatial"}:
                end = following.end
            elif following is not None and following.kind == "preposition":
                end = following.end
            add_action(token.start, end)

    # Fill relation back-references on landmarks.
    by_relation: dict[str, list[str]] = {}
    for relation in relations:
        for endpoint in (relation.subject_id, relation.object_id):
            if endpoint is not None:
                by_relation.setdefault(endpoint, []).append(relation.relation_id)
    updated: list[Landmark] = []
    for index, landmark in enumerate(landmarks, start=1):
        updated.append(replace(
            landmark,
            sequence_index=index,
            relations=tuple(by_relation.get(landmark.landmark_id, ())),
        ))
    landmarks = updated

    segments: list[Segment] = []
    for index, (sentence_start, sentence_end) in enumerate(sentences):
        sentence = text[sentence_start:sentence_end]
        segments.append(Segment(
            segment_id=f"seg_{index + 1}",
            source_span=(sentence_start, sentence_end),
            text=sentence,
            has_stop=any(
                token.word in _STOP_VERBS
                for token in _tokenize(text, sentence_start, sentence_end)
            ),
            has_constraint=(
                index in constraint_sentence_indices
                or any(
                    constraint.source_span[0] >= sentence_start
                    and constraint.source_span[1] <= sentence_end
                    for constraint in constraints
                )
            ),
        ))

    parse = InstructionParse(
        raw_instruction=text,
        backend=backend,
        segments=tuple(segments),
        ordered_landmarks=tuple(landmarks),
        constraints=tuple(constraints),
        relations=tuple(relations),
        stop_condition=stop_condition,
        ocr_texts=tuple(ocr_texts),
        actions=tuple(actions_trace),
        rejected_candidates=tuple(rejected_list),
        normalizations=tuple(normalizations_list),
        warnings=tuple(dict.fromkeys(warning_list)),
    )
    issues = validate_parse(parse)
    if issues:
        raise SchemaError(
            "decomposer produced an invalid parse: " + "; ".join(issues[:10])
        )
    return parse


class LandmarkDecomposer:
    """Turn one instruction into a validated structured landmark plan.

    The decomposer is stateless and safe to call once per Episode.  Use
    :class:`InstructionParseCache` (or cache the returned object yourself) so a
    long navigation run never re-parses the same instruction per frame.
    """

    def __init__(
        self,
        backend: DecompositionBackend | None = None,
        *,
        fallback_to_deterministic: bool = True,
    ) -> None:
        self._backend = backend
        self._fallback = fallback_to_deterministic

    @property
    def backend_name(self) -> str:
        return self._backend.name if self._backend is not None else RuleBasedProposer.name

    def decompose(self, instruction: str) -> InstructionParse:
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        if not instruction.strip():
            return InstructionParse(
                raw_instruction=instruction,
                backend=self.backend_name,
                segments=(),
                ordered_landmarks=(),
                warnings=("empty_instruction",),
            )

        source = self.backend_name
        grounding: _Grounding
        ocr_texts: tuple[OcrText, ...] = ()
        proposal_ocr: tuple[Mapping[str, Any], ...] = ()
        if self._backend is None:
            mentions, ocr, rejected, normalizations, warnings = _proposal_result(
                instruction
            )
            grounding = _ground_proposals(instruction, _Proposal(mentions=mentions))
            grounding = _Grounding(
                mentions=grounding.mentions,
                rejected=grounding.rejected + rejected,
                normalizations=grounding.normalizations + normalizations,
                warnings=grounding.warnings + warnings,
            )
            ocr_texts = ocr
        else:
            try:
                proposal = self._backend.propose(instruction)
                if not isinstance(proposal, _Proposal):
                    proposal = _coerce_proposal(proposal)
                proposal_ocr = proposal.ocr_texts
                grounding = _ground_proposals(instruction, proposal)
            except Exception as exc:  # noqa: BLE001 - a backend must not break the run
                if not self._fallback:
                    raise
                mentions, ocr, rejected, normalizations, warnings = (
                    _proposal_result(instruction)
                )
                grounding = _ground_proposals(
                    instruction, _Proposal(mentions=mentions)
                )
                grounding = _Grounding(
                    mentions=grounding.mentions,
                    rejected=grounding.rejected + rejected,
                    normalizations=grounding.normalizations + normalizations,
                    warnings=grounding.warnings + warnings + (
                        f"backend_failed_fallback:{type(exc).__name__}",
                    ),
                )
                ocr_texts = ocr
                source = "rule_based_fallback"
            else:
                usable = [
                    mention for mention in grounding.mentions
                    if mention.status != "rejected"
                    and mention.landmark_type in {
                        "object", "region", "path", "attribute_entity",
                    }
                ]
                if self._fallback and not usable:
                    mentions, ocr, rejected, normalizations, warnings = (
                        _proposal_result(instruction)
                    )
                    deterministic = _ground_proposals(
                        instruction, _Proposal(mentions=mentions)
                    )
                    if deterministic.mentions:
                        grounding = _Grounding(
                            mentions=deterministic.mentions,
                            rejected=grounding.rejected + deterministic.rejected,
                            normalizations=(
                                grounding.normalizations
                                + deterministic.normalizations
                            ),
                            warnings=grounding.warnings + deterministic.warnings + (
                                "backend_empty_fallback",
                            ),
                        )
                        ocr_texts = ocr
                        source = "rule_based_fallback"
                ocr_texts = tuple(ocr_texts)

        ocr = list(ocr_texts)
        for item in proposal_ocr:
            value = item.get("text")
            if not isinstance(value, str) or not value.strip():
                grounding = replace(
                    grounding,
                    warnings=grounding.warnings + ("backend_ocr_without_text",),
                )
                continue
            start = instruction.find(value)
            if start < 0:
                grounding = replace(
                    grounding,
                    warnings=grounding.warnings
                    + (f"backend_ocr_not_in_instruction:{value}",),
                )
                continue
            ocr.append(OcrText(text=value, source_span=(start, start + len(value))))
        if self._backend is not None:
            for start, end in _quoted_spans(instruction):
                if not any(
                    item.source_span == (start, end) for item in ocr
                ):
                    ocr.append(OcrText(
                        text=instruction[start:end],
                        source_span=(start, end),
                    ))
        unique_ocr: list[OcrText] = []
        for item in ocr:
            if not any(existing.source_span == item.source_span for existing in unique_ocr):
                unique_ocr.append(item)

        return _bind(
            instruction,
            grounding.mentions,
            tuple(unique_ocr),
            grounding.rejected,
            grounding.normalizations,
            grounding.warnings,
            source,
        )


class InstructionParseCache:
    """Parse each distinct instruction exactly once.

    The cache key is the exact instruction text, so two Episodes with the same
    wording share a parse, while two Episodes with different wording never do.
    It is intentionally not an LRU cache with eviction: an Episode owns its
    parser for its whole run.
    """

    def __init__(self, decomposer: LandmarkDecomposer | None = None) -> None:
        self._decomposer = decomposer or LandmarkDecomposer()
        self._parses: dict[str, InstructionParse] = {}
        self.hits = 0
        self.misses = 0

    @property
    def decomposer(self) -> LandmarkDecomposer:
        return self._decomposer

    def parse(self, instruction: str) -> InstructionParse:
        key = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        cached = self._parses.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        parsed = self._decomposer.decompose(instruction)
        self._parses[key] = parsed
        return parsed


def decompose_instruction(
    instruction: str,
    *,
    backend: DecompositionBackend | None = None,
) -> InstructionParse:
    """Convenience wrapper around :class:`LandmarkDecomposer`."""

    return LandmarkDecomposer(backend).decompose(instruction)


__all__ = [
    "BackendOutputError",
    "CallableBackend",
    "DecompositionBackend",
    "InstructionParseCache",
    "LandmarkDecomposer",
    "RuleBasedProposer",
    "decompose_instruction",
    "parse_backend_json",
]
