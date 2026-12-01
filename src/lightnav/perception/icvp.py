"""Instruction-Conditioned Visual Perception (ICVP).

This module is a *standalone* visual annotator.  It receives one RGB frame and
the complete original navigation instruction, performs exactly one local
Qwen3-VL ``generate`` call, and parses the returned JSON into the fixed ICVP
target schema.

It deliberately has no dependency on the navigation runtime: nothing here is
imported by ``policy.py``, ``manager.py``, the prompt builder, the L1/L3
selectors, the Grounder, or action decoding.  ``manager.py``, ``policy.py`` and
``history_admission.py`` are not touched by the ICVP work.

The model output carries visual evidence only.  It never carries an action, a
navigation direction, a distance, a world coordinate or a task-completion
judgement, and the parser drops unknown fields instead of forwarding them.

Model loading is lazy: importing this module imports neither ``torch`` nor
``transformers``.  The offline batch runner accepts any object implementing
:class:`ICVPVLM`, which is how the CPU unit tests use a Fake VLM.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

ICVP_SCHEMA_VERSION = "icvp_offline_v1"
ICVP_PROMPT_VERSION = "icvp_prompt_v1"
MAX_TARGETS = 3

TARGET_STATUSES = (
    "full_match",
    "partial_match",
    "uncertain",
    "not_in_current_view",
)
VISIBLE_STATUSES = ("full_match", "partial_match")

#: Fixed prompt supplied by the research owner.  Do not edit, wrap or extend
#: this string.  The machine-readable output contract is a separate message
#: because the fixed prompt does not enumerate JSON keys.
ICVP_PROMPT = """You are an instruction-conditioned visual evidence annotator.

You receive one RGB image and one navigation instruction.

The instruction tells you what to look for, but it is NOT visual evidence.

Identify up to three visual landmark descriptions directly from the instruction. Preserve each target phrase verbatim.

Inspect the image independently for each target.

Only report facts supported by visible image content.

Separate object identity, visual attributes, spatial relations and readable text.

Never copy an attribute or text from the instruction unless it is independently visible in the image.

If an object is visible but its requested attribute cannot be verified, return partial_match.

If evidence is ambiguous, return uncertain.

If no relevant evidence appears in the current image, return not_in_current_view.

For every visible target, provide a valid approximate 2D bounding box normalized to 0-1000.

OCR must contain only exactly readable text.

Do not infer objects outside the current image.

Do not generate navigation actions or movement recommendations.

Return JSON only."""

#: Serialization contract required by the fixed data protocol.  It is emitted
#: as a separate user-message block; the system message above stays verbatim.
OUTPUT_CONTRACT = """Output contract (formatting only; it is not part of the navigation instruction).
Return exactly one JSON object with one key "targets". "targets" is a list of at
most three objects. Each target object must contain exactly these keys:
  "instruction_span": verbatim substring of the navigation instruction,
  "status": one of "full_match", "partial_match", "uncertain", "not_in_current_view",
  "observed_object": visible object identity or null,
  "confirmed_attributes": list of visible attributes (empty list when none),
  "confirmed_relations": list of visible spatial relations (empty list when none),
  "observed_text": exactly readable text or null,
  "bbox_2d": [x1, y1, x2, y2] in 0-1000 normalized image coordinates, or null,
  "sector": "left", "center", "right", or null,
  "visual_evidence": what the pixels show, or null.
The origin (0, 0) is the top-left corner; (1000, 1000) is the bottom-right.
For not_in_current_view, use null/empty values for all visual fields.
A full_match or partial_match target must have a valid bbox_2d and
visual_evidence. Do not add keys other than those listed above."""

SYSTEM_PROMPT_SHA256 = hashlib.sha256(ICVP_PROMPT.encode("utf-8")).hexdigest()
OUTPUT_CONTRACT_SHA256 = hashlib.sha256(OUTPUT_CONTRACT.encode("utf-8")).hexdigest()
PROMPT_SHA256 = hashlib.sha256(
    (ICVP_PROMPT + "\n\n" + OUTPUT_CONTRACT).encode("utf-8")
).hexdigest()

TARGET_KEYS = (
    "instruction_span",
    "status",
    "observed_object",
    "confirmed_attributes",
    "confirmed_relations",
    "observed_text",
    "bbox_2d",
    "sector",
    "visual_evidence",
)
_TARGET_KEY_SET = frozenset(TARGET_KEYS)
_NULL_TEXT = frozenset({
    "",
    "null",
    "none",
    "n/a",
    "na",
    "unknown",
    "unreadable",
    "not readable",
    "no text",
    "no text visible",
    "not visible",
    "illegible",
    "not legible",
    "blurry",
    "blurred",
    "unclear",
})
#: OCR keeps a readable word such as "UNKNOWN" even though it is a null-like
#: token for object/evidence fields.
_OCR_NULL_TEXT = _NULL_TEXT - {"unknown"}
_COPY_NGRAM_WORDS = 4
#: Conservative content screen for non-OCR free text.  These phrases are the
#: fixed design's prohibited navigation action / distance / world-coordinate /
#: completion predictions, not general spatial language.
_PROHIBITED_TEXT_PATTERNS = (
    re.compile(
        r"\b(?:turn|go|move|walk|head|navigate|proceed|continue)\s+"
        r"(?:left|right|forward|backward|straight|to|towards?|into|past|"
        r"through|across|along|around|up|down)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:stop|halt)\s+(?:here|there|now)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:m|meters?|cm|centimeters?|ft|feet)\s+"
        r"(?:away|ahead|from|to\s+the\s+(?:left|right))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:distance\s+(?:to|from|of|ahead|away)|coordinates?|"
        r"world[- ]space|world\s+coordinates?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:success|successful|goal\s+(?:is\s+)?reached|"
        r"task\s+(?:is\s+)?completed?|episode\s+(?:is\s+)?completed?)\b",
        re.IGNORECASE,
    ),
)


class ICVPParseError(ValueError):
    """The model output is not a parseable ICVP JSON object.

    ``raw_output`` is always retained so the batch runner can persist exactly
    what the model produced instead of losing it on a parse failure.
    """

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


class ICVPVLM(Protocol):
    """Minimal interface required by the offline batch runner.

    A real backend performs exactly one ``generate`` call per ``annotate``
    invocation.  Tests inject a Fake VLM with the same interface.
    """

    model_id: str

    def load(self) -> None:
        """Load the local model once.  Optional for fakes."""

    def annotate(self, image: Any, instruction: str) -> ICVPModelOutput:
        """Return exactly one raw generation for one RGB frame."""


@dataclass(frozen=True)
class ICVPModelOutput:
    """One raw generation and its measured inference latency."""

    raw_text: str
    latency_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.raw_text, str):
            raise TypeError("raw_text must be a string")
        latency = float(self.latency_ms)
        if not math.isfinite(latency) or latency < 0.0:
            raise ValueError("latency_ms must be finite and non-negative")
        object.__setattr__(self, "latency_ms", latency)


@dataclass(frozen=True)
class ICVPTarget:
    """One instruction-landmark target with only visually supported facts."""

    instruction_span: str
    status: str
    observed_object: str | None = None
    confirmed_attributes: tuple[str, ...] = ()
    confirmed_relations: tuple[str, ...] = ()
    observed_text: str | None = None
    bbox_2d: tuple[float, float, float, float] | None = None
    sector: str | None = None
    visual_evidence: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instruction_span, str) or not self.instruction_span:
            raise ValueError("instruction_span must be a non-empty string")
        if self.status not in TARGET_STATUSES:
            raise ValueError(f"invalid target status: {self.status!r}")
        if self.bbox_2d is not None:
            _validate_bbox(self.bbox_2d)
        if self.status in VISIBLE_STATUSES:
            if self.bbox_2d is None or self.visual_evidence is None:
                raise ValueError(
                    "visible targets require both bbox_2d and visual_evidence"
                )
        if self.status == "not_in_current_view":
            if (
                self.observed_object is not None
                or self.confirmed_attributes
                or self.confirmed_relations
                or self.observed_text is not None
                or self.bbox_2d is not None
                or self.sector is not None
                or self.visual_evidence is not None
            ):
                raise ValueError(
                    "not_in_current_view targets must not carry visual fields"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction_span": self.instruction_span,
            "status": self.status,
            "observed_object": self.observed_object,
            "confirmed_attributes": list(self.confirmed_attributes),
            "confirmed_relations": list(self.confirmed_relations),
            "observed_text": self.observed_text,
            "bbox_2d": list(self.bbox_2d) if self.bbox_2d is not None else None,
            "sector": self.sector,
            "visual_evidence": self.visual_evidence,
        }


@dataclass(frozen=True)
class ParsedICVP:
    """Validated targets plus evaluator-side diagnostics."""

    targets: tuple[ICVPTarget, ...]
    diagnostics: tuple[str, ...] = ()

    @property
    def target_count(self) -> int:
        return len(self.targets)


@dataclass(frozen=True)
class LoadedQwen3VL:
    """Everything needed to run one local Qwen3-VL generation."""

    processor: Any
    model: Any
    torch: Any
    device: str
    torch_dtype: Any
    model_path: str


def build_messages(image: Any, instruction: str) -> list[dict[str, Any]]:
    """Build the one Qwen chat request for one frame.

    The system message is the fixed prompt, byte for byte.  The user message
    carries the image first, then the output contract and the complete original
    instruction.  The instruction is never truncated or rewritten.
    """

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("navigation instruction must be a non-empty string")
    if image is None:
        raise ValueError("image must not be None")
    user_text = (
        f"{OUTPUT_CONTRACT}\n\n"
        "Navigation instruction (verbatim):\n"
        f"{instruction}"
    )
    return [
        {"role": "system", "content": ICVP_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def _validate_bbox(bbox: Sequence[float]) -> None:
    if len(bbox) != 4:
        raise ValueError("bbox_2d must have four values")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bbox_2d values must be finite")
    if not all(0.0 <= value <= 1000.0 for value in (x1, y1, x2, y2)):
        raise ValueError("bbox_2d values must lie in the 0-1000 range")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_2d must have positive width and height")


def _clean_text(
    value: Any,
    *,
    null_tokens: frozenset[str] = _NULL_TEXT,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.casefold() in null_tokens:
        return None
    return text


def _clean_ocr_text(value: Any) -> str | None:
    return _clean_text(value, null_tokens=_OCR_NULL_TEXT)


def _prohibited_text(value: str) -> str | None:
    for pattern in _PROHIBITED_TEXT_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(0)
    return None


def _screen_free_text(
    value: Any,
    *,
    field: str,
    prefix: str,
    diagnostics: list[str],
) -> str | None:
    text = _clean_text(value)
    if text is None:
        return None
    match = _prohibited_text(text)
    if match is not None:
        diagnostics.append(
            f"{prefix} {field} contains prohibited navigation/distance/"
            f"completion wording {match!r}; cleared"
        )
        return None
    return text


def _screen_text_list(
    value: Any,
    *,
    field: str,
    prefix: str,
    diagnostics: list[str],
) -> list[str]:
    items, notes = _clean_text_list(value, field=field)
    diagnostics.extend(f"{prefix} {note}" for note in notes)
    output: list[str] = []
    for item in items:
        match = _prohibited_text(item)
        if match is not None:
            diagnostics.append(
                f"{prefix} {field} entry contains prohibited navigation/"
                f"distance/completion wording {match!r}; dropped"
            )
            continue
        output.append(item)
    return output


def _clean_text_list(value: Any, *, field: str) -> tuple[list[str], list[str]]:
    diagnostics: list[str] = []
    if value is None:
        return [], diagnostics
    if isinstance(value, str):
        cleaned = _clean_text(value)
        return ([cleaned] if cleaned else []), diagnostics
    if not isinstance(value, (list, tuple)):
        return [], [f"{field} is not a list; stored as empty"]
    output: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        cleaned = _clean_text(item)
        if cleaned is None:
            diagnostics.append(f"{field}[{index}] is not a usable string; dropped")
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            output.append(cleaned)
    return output, diagnostics


def _parse_bbox(value: Any) -> tuple[tuple[float, float, float, float] | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None, "bbox_2d must be a four-value list or null"
    values: list[float] = []
    for item in value:
        if isinstance(item, bool):
            return None, "bbox_2d contains a boolean"
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None, "bbox_2d contains a non-numeric value"
        if not math.isfinite(number):
            return None, "bbox_2d contains a non-finite value"
        values.append(number)
    bbox = (values[0], values[1], values[2], values[3])
    try:
        _validate_bbox(bbox)
    except ValueError as exc:
        return None, str(exc)
    return bbox, None


def _normalise_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    status = value.strip().casefold().replace("-", "_")
    status = re.sub(r"\s+", "_", status)
    status = re.sub(r"_+", "_", status)
    return status if status in TARGET_STATUSES else None


def _normalise_for_copy(text: str) -> str:
    folded = text.casefold()
    characters = [
        char if (char.isalnum() or char in {" ", "'", "-"}) else " "
        for char in folded
    ]
    return " ".join("".join(characters).split())


def _is_instruction_copy(evidence: str, instruction: str) -> bool:
    """True when visual evidence copies instruction text.

    Three conservative cases are rejected:

    * the whole normalized evidence is a substring of the instruction;
    * the whole instruction is embedded in the evidence; or
    * a four-or-more-word contiguous instruction clause is embedded in the
      evidence.

    Shorter shared noun phrases (for example a two-word object name) are not
    sufficient to reject evidence on their own; the fixed prompt requires an
    independent visual description, and manual review can inspect the raw
    output for the remaining semantic cases.
    """

    normalised = _normalise_for_copy(evidence)
    normalised_instruction = _normalise_for_copy(instruction)
    if not normalised or not normalised_instruction:
        return False
    if normalised in normalised_instruction:
        return True
    if normalised_instruction in normalised:
        return True
    instruction_words = normalised_instruction.split()
    evidence_text = f" {normalised} "
    window = _COPY_NGRAM_WORDS
    for index in range(0, len(instruction_words) - window + 1):
        clause = " ".join(instruction_words[index:index + window])
        if f" {clause} " in evidence_text:
            return True
    return False


def _decode_json(raw_output: str) -> Any:
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise ICVPParseError("empty model output", raw_output or "")
    text = raw_output.lstrip("\ufeff").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _end = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        return value
    raise ICVPParseError("model output contains no valid JSON object", raw_output)


def _extract_target_payloads(payload: Any) -> tuple[list[Any], list[str]]:
    diagnostics: list[str] = []
    if isinstance(payload, list):
        diagnostics.append("top-level JSON is a list; interpreted as targets")
        return payload, diagnostics
    if not isinstance(payload, dict):
        raise ICVPParseError("model output JSON must be an object or a list")
    unknown = sorted(set(payload) - {"targets"})
    if unknown:
        diagnostics.append(f"unknown top-level fields dropped: {', '.join(unknown)}")
    if "targets" in payload:
        targets = payload["targets"]
    elif any(key in payload for key in TARGET_KEYS):
        diagnostics.append("single target object wrapped as a one-item list")
        targets = [payload]
    else:
        raise ICVPParseError("model output JSON has no 'targets' field")
    if isinstance(targets, dict):
        diagnostics.append("'targets' is an object; wrapped as a one-item list")
        targets = [targets]
    if not isinstance(targets, list):
        raise ICVPParseError("'targets' must be a JSON list")
    return targets, diagnostics


def _parse_target(
    payload: Any,
    *,
    instruction: str,
    index: int,
) -> tuple[ICVPTarget | None, list[str]]:
    diagnostics: list[str] = []
    prefix = f"target[{index}]"
    if not isinstance(payload, dict):
        return None, [f"{prefix} is not an object; dropped"]
    unknown = sorted(set(payload) - _TARGET_KEY_SET)
    if unknown:
        diagnostics.append(
            f"{prefix} unknown fields dropped: {', '.join(unknown)}"
        )

    raw_span = payload.get("instruction_span")
    if not isinstance(raw_span, str) or not raw_span.strip():
        return None, diagnostics + [f"{prefix} has no usable instruction_span; dropped"]
    span = raw_span
    if span not in instruction:
        stripped = span.strip()
        if stripped and stripped in instruction:
            span = stripped
            diagnostics.append(f"{prefix} instruction_span trimmed to a verbatim span")
        else:
            return None, diagnostics + [
                f"{prefix} instruction_span is not a verbatim instruction substring; dropped"
            ]

    status = _normalise_status(payload.get("status"))
    if status is None:
        return None, diagnostics + [f"{prefix} has an invalid status; dropped"]

    for field in ("observed_object", "observed_text", "sector", "visual_evidence"):
        value = payload.get(field)
        if value is not None and not isinstance(value, str):
            diagnostics.append(f"{prefix} {field} is not a string; stored as null")
    observed_object = _screen_free_text(
        payload.get("observed_object"),
        field="observed_object",
        prefix=prefix,
        diagnostics=diagnostics,
    )
    attributes = _screen_text_list(
        payload.get("confirmed_attributes"),
        field="confirmed_attributes",
        prefix=prefix,
        diagnostics=diagnostics,
    )
    relations = _screen_text_list(
        payload.get("confirmed_relations"),
        field="confirmed_relations",
        prefix=prefix,
        diagnostics=diagnostics,
    )
    observed_text = _clean_ocr_text(payload.get("observed_text"))
    bbox, bbox_note = _parse_bbox(payload.get("bbox_2d"))
    if bbox_note:
        diagnostics.append(f"{prefix} {bbox_note}")
    sector = _clean_text(payload.get("sector"))
    if sector is not None:
        sector = sector.casefold()
        if sector not in {"left", "center", "right"}:
            diagnostics.append(
                f"{prefix} sector {sector!r} is outside the left/center/right "
                "contract; stored as null"
            )
            sector = None
    raw_evidence = _clean_text(payload.get("visual_evidence"))

    if status == "not_in_current_view":
        if any(
            value is not None
            for value in (
                observed_object,
                observed_text,
                bbox,
                sector,
                raw_evidence,
            )
        ) or attributes or relations:
            diagnostics.append(
                f"{prefix} not_in_current_view visual fields cleared"
            )
        return (
            ICVPTarget(
                instruction_span=span,
                status=status,
            ),
            diagnostics,
        )

    if raw_evidence is not None and _is_instruction_copy(raw_evidence, instruction):
        diagnostics.append(
            f"{prefix} visual_evidence copies the instruction; "
            "status downgraded to uncertain"
        )
        visual_evidence = None
        status = "uncertain"
    else:
        visual_evidence = _screen_free_text(
            raw_evidence,
            field="visual_evidence",
            prefix=prefix,
            diagnostics=diagnostics,
        )

    if bbox is None and status in VISIBLE_STATUSES:
        diagnostics.append(
            f"{prefix} visible target has no valid bbox_2d; status downgraded to uncertain"
        )
        status = "uncertain"
    if visual_evidence is None and status in VISIBLE_STATUSES:
        diagnostics.append(
            f"{prefix} visible target has no visual_evidence; status downgraded to uncertain"
        )
        status = "uncertain"
    if status in VISIBLE_STATUSES and not any(
        (observed_object, attributes, relations, observed_text)
    ):
        diagnostics.append(
            f"{prefix} visible target has no confirmed object/attribute/"
            "relation/text; status downgraded to uncertain"
        )
        status = "uncertain"
    if status == "partial_match" and not attributes and not relations:
        diagnostics.append(
            f"{prefix} partial_match reports no confirmed attribute or relation"
        )

    return (
        ICVPTarget(
            instruction_span=span,
            status=status,
            observed_object=observed_object,
            confirmed_attributes=tuple(attributes),
            confirmed_relations=tuple(relations),
            observed_text=observed_text,
            bbox_2d=bbox,
            sector=sector,
            visual_evidence=visual_evidence,
        ),
        diagnostics,
    )


def parse_icvp_output(raw_output: str, instruction: str) -> ParsedICVP:
    """Parse and validate one model generation against the fixed schema.

    Validation is structural and conservative:

    * the target phrase must be a verbatim instruction substring;
    * visible targets without a valid 0-1000 box and visual evidence are
      downgraded to ``uncertain``;
    * evidence that copies instruction text is discarded and downgraded;
    * explicit navigation-action, distance, world-coordinate and completion
      wording in non-OCR free text is cleared;
    * a visible target with no confirmed object/attribute/relation/OCR field is
      downgraded to ``uncertain``;
    * an out-of-contract ``sector`` is stored as null;
    * unknown fields are dropped, so the parser never forwards an action,
      distance, coordinate or completion claim;
    * at most :data:`MAX_TARGETS` valid targets are returned.
    """

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("navigation instruction must be a non-empty string")
    payload = _decode_json(raw_output)
    payloads, diagnostics = _extract_target_payloads(payload)
    if len(payloads) > MAX_TARGETS:
        diagnostics.append(
            f"model returned {len(payloads)} targets; only the first {MAX_TARGETS} "
            "valid ones are kept"
        )
    targets: list[ICVPTarget] = []
    seen_spans: set[str] = set()
    for index, payload in enumerate(payloads):
        target, notes = _parse_target(payload, instruction=instruction, index=index)
        diagnostics.extend(notes)
        if target is None:
            continue
        if target.instruction_span in seen_spans:
            diagnostics.append(
                f"target[{index}] duplicates instruction_span; dropped"
            )
            continue
        seen_spans.add(target.instruction_span)
        targets.append(target)
        if len(targets) == MAX_TARGETS:
            break
    return ParsedICVP(targets=tuple(targets), diagnostics=tuple(diagnostics))


def _resolve_local_model_path(model_path: str | Path) -> Path:
    path = Path(model_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"local model path does not exist: {path}. ICVP never downloads a "
            "model; copy the complete Qwen3-VL-2B-Instruct snapshot to this host."
        )
    if not path.is_dir():
        raise NotADirectoryError(f"local model path is not a directory: {path}")
    return path.resolve()


def load_local_qwen3vl(
    model_path: str | Path,
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
    modules: Mapping[str, Any] | None = None,
) -> LoadedQwen3VL:
    """Load a local Qwen3-VL checkpoint with ``local_files_only=True``.

    ``modules`` is a test seam; production calls leave it ``None`` so that
    ``torch`` and ``transformers`` are imported only at model-load time.
    """

    path = _resolve_local_model_path(model_path)
    if modules is None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        modules = {
            "torch": torch,
            "AutoProcessor": AutoProcessor,
            "AutoModel": AutoModelForImageTextToText,
        }
    torch = modules["torch"]
    auto_processor = modules["AutoProcessor"]
    auto_model = modules["AutoModel"]

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device {device!r} was requested but torch.cuda.is_available() is False"
        )
    if not isinstance(dtype, str):
        raise TypeError("dtype must be a torch dtype name")
    if not hasattr(torch, dtype):
        raise ValueError(f"unknown torch dtype: {dtype!r}")
    torch_dtype = getattr(torch, dtype)

    processor = auto_processor.from_pretrained(
        str(path), local_files_only=True
    )
    model = auto_model.from_pretrained(
        str(path), local_files_only=True, dtype=torch_dtype
    )
    model.to(device)
    model.eval()

    tokenizer = getattr(processor, "tokenizer", None)
    generation_config = getattr(model, "generation_config", None)
    if (
        tokenizer is not None
        and generation_config is not None
        and getattr(generation_config, "pad_token_id", None) is None
        and getattr(tokenizer, "pad_token_id", None) is not None
    ):
        generation_config.pad_token_id = tokenizer.pad_token_id

    return LoadedQwen3VL(
        processor=processor,
        model=model,
        torch=torch,
        device=device,
        torch_dtype=torch_dtype,
        model_path=str(path),
    )


class Qwen3VLBackend:
    """Local Transformers Qwen3-VL backend with exactly one generate per frame."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 1024,
        _loader: Any = None,
    ) -> None:
        path = _resolve_local_model_path(model_path)
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string")
        if dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"unsupported dtype: {dtype!r}")
        self.model_path = str(path)
        self.model_id = path.name
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self._loader = _loader or load_local_qwen3vl
        self._loaded: LoadedQwen3VL | None = None

    def load(self) -> None:
        if self._loaded is None:
            self._loaded = self._loader(
                self.model_path, device=self.device, dtype=self.dtype
            )

    def annotate(self, image: Any, instruction: str) -> ICVPModelOutput:
        self.load()
        assert self._loaded is not None
        loaded = self._loaded
        if not hasattr(image, "convert"):
            from PIL import Image

            image = Image.fromarray(image)
        image = image.convert("RGB")

        messages = build_messages(image, instruction)
        start = time.perf_counter()
        inputs = loaded.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if hasattr(inputs, "to") and not isinstance(inputs, dict):
            model_inputs = inputs.to(loaded.device)
        else:
            model_inputs = {
                key: (value.to(loaded.device) if hasattr(value, "to") else value)
                for key, value in inputs.items()
            }
        if "pixel_values" in model_inputs:
            pixel_values = model_inputs["pixel_values"]
            if hasattr(pixel_values, "to"):
                model_inputs["pixel_values"] = pixel_values.to(loaded.torch_dtype)

        with loaded.torch.inference_mode():
            generated = loaded.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        input_ids = model_inputs["input_ids"]
        input_length = int(input_ids.shape[-1])
        new_tokens = generated[0][input_length:]
        tokenizer = getattr(loaded.processor, "tokenizer", loaded.processor)
        raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ICVPModelOutput(raw_text=raw_text, latency_ms=latency_ms)


__all__ = [
    "ICVPModelOutput",
    "ICVPParseError",
    "ICVP_PROMPT",
    "ICVP_PROMPT_VERSION",
    "ICVP_SCHEMA_VERSION",
    "ICVPTarget",
    "ICVPVLM",
    "LoadedQwen3VL",
    "MAX_TARGETS",
    "OUTPUT_CONTRACT",
    "OUTPUT_CONTRACT_SHA256",
    "PROMPT_SHA256",
    "ParsedICVP",
    "Qwen3VLBackend",
    "SYSTEM_PROMPT_SHA256",
    "TARGET_KEYS",
    "TARGET_STATUSES",
    "VISIBLE_STATUSES",
    "build_messages",
    "load_local_qwen3vl",
    "parse_icvp_output",
]
