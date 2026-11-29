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
    "having", "and", "or",
})
_RELATIVE_OR_ORDER_WORDS = _SPATIAL_NOUNS | _OBJECT_MODIFIERS
_NEGATIONS = frozenset({"not", "no", "never", "without"})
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
    """Verbatim queries accepted from one Episode instruction."""

    queries: tuple[str, ...]
    rejected: tuple[dict[str, Any], ...]
    source: str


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


def _legality_reason(phrase: str, instruction: str) -> str | None:
    """Return a rejection reason, or ``None`` for a legal verbatim object query."""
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
    if any(word in _VERBS for word in words):
        return "action_word"
    if any(word in _CONJUNCTIONS for word in words):
        return "conjunction"
    if any(word in _NEGATIONS for word in words):
        return "negation"
    if any(word in _RELATIVE_OR_ORDER_WORDS for word in words):
        return "relative_spatial_or_order_concept"
    if any(any(char.isdigit() for char in word) for word in words):
        return "textual_content_not_physical_object"
    if any(len(word) >= 2 and word.isupper() for word in raw_words):
        # All-uppercase tokens are text on a sign, not a detector class;
        # YOLO-World has no reliable OCR and must not imply that it read it.
        # Acronym-only visual labels are rejected conservatively as well.
        return "textual_content_not_physical_object"
    if any(word in _PREPOSITIONS for word in words[:1] + words[-1:]):
        return "relation_not_object"
    if all(
        word in _DETERMINERS or word in _PREPOSITIONS
        for word in words
    ):
        return "no_object_content"
    if not any(len(word) >= 2 and word.isalpha() for word in words):
        return "no_object_content"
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


def extract_open_vocab_queries(
    instruction: str, *, max_queries: int = MAX_QUERIES,
) -> OpenVocabQuerySet:
    """Extract bounded, verbatim OVF queries using the existing landmark parser.

    The parser itself is never modified.  This function only rejects candidates
    that are not exact instruction spans, are pure action/relation/ordinal
    phrases, or contain a direction/order concept that a detector cannot verify.
    """
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")
    parsed = parse_instruction_landmarks(instruction)
    candidates: list[tuple[int, int, str]] = []
    for landmark in parsed.ordered_landmarks:
        target = _clean_phrase(landmark.target_object)
        base_span = (
            getattr(landmark, "target_object_span", None)
            or getattr(landmark, "target_span", None)
        )
        target_start = int(base_span[0]) if base_span is not None else int(
            landmark.target_span[0]
        )
        combined = _combined_attribute_phrase(instruction, landmark)
        if combined:
            candidates.append((target_start, 0, combined))
        if target:
            candidates.append((target_start, 1, target))
        for phrase in getattr(landmark, "reference_objects", ()) or ():
            cleaned = _clean_phrase(phrase)
            if cleaned:
                candidates.append((target_start, 2, cleaned))

    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected_seen: set[tuple[str, str]] = set()
    for _start, _priority, phrase in sorted(candidates, key=lambda item: (item[0], item[1])):
        reason = _legality_reason(phrase, instruction)
        if reason is None:
            normalized = phrase.casefold()
            if normalized in seen:
                key = (phrase, "duplicate_query")
                if key not in rejected_seen:
                    rejected_seen.add(key)
                    rejected.append({"query": phrase, "reason": "duplicate_query"})
                continue
            if len(accepted) >= max_queries:
                key = (phrase, "query_limit")
                if key not in rejected_seen:
                    rejected_seen.add(key)
                    rejected.append({"query": phrase, "reason": "query_limit"})
                continue
            seen.add(normalized)
            accepted.append(phrase)
        else:
            key = (phrase, reason)
            if key not in rejected_seen:
                rejected_seen.add(key)
                rejected.append({"query": phrase, "reason": reason})
    if not parsed.landmarks:
        rejected.append({"query": "", "reason": "no_parsed_landmarks"})
    return OpenVocabQuerySet(
        queries=tuple(accepted), rejected=tuple(rejected), source=parsed.source,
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
        "ovf_rejected_queries": [],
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
        self._rejected: tuple[dict[str, Any], ...] = ()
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
        self._rejected = query_set.rejected
        self._query_source = query_set.source
        self._last_diagnostic = _default_diagnostic(self.config, step=None)
        self._last_diagnostic.update({
            "ovf_episode_id": self._episode_id,
            "ovf_scene_id": self._scene_id,
            "ovf_rollout_idx": self._rollout_idx,
            "ovf_queries": list(self._queries),
            "ovf_rejected_queries": [dict(item) for item in self._rejected],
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
        self._rejected = ()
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
            "ovf_rejected_queries": [dict(item) for item in self._rejected],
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
