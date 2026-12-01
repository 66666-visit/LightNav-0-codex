"""Offline, resumable RGB batch inference for ICVP.

Input is one or more existing ``step_trace.jsonl`` directories produced by
``lightnav-eval-habitat --trace_steps`` (or any trace with the same fields).
Every RGB row is processed exactly once, in ``(episode, step)`` order, with one
model ``generate`` call per image.  There is no step sampling.

Outputs, all under ``--output_dir``:

``results.jsonl``
    One validated record per frame, including model targets, exact raw output
    and inference latency.
``raw_outputs/<episode>/step_NNNN.txt``
    The exact decoded model output for a successful frame.  Failed attempts use
    a distinct ``failed_step_NNNN_<ns>.txt`` path so a later retry cannot
    overwrite the raw output referenced by the failure log.
``failures.jsonl``
    Append-only attempt log for frames that raised or failed validation.
``run_config.json``
    Immutable configuration/prompt/trace fingerprint used to guard ``--resume``.
``summary.json``
    Counts and latency statistics only.  No correctness metric is computed.
``manual_review.csv``
    One row per target (and one row per target-less frame) with all human
    evaluation fields blank.  Existing human edits are preserved on resume.
``manual_review_README.md``
    Review instructions and column definitions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterator, Sequence

from PIL import Image

from lightnav.perception.icvp import (
    ICVP_PROMPT,
    ICVP_PROMPT_VERSION,
    ICVP_SCHEMA_VERSION,
    ICVPVLM,
    MAX_TARGETS,
    OUTPUT_CONTRACT,
    OUTPUT_CONTRACT_SHA256,
    PROMPT_SHA256,
    SYSTEM_PROMPT_SHA256,
    TARGET_STATUSES,
    ICVPModelOutput,
    Qwen3VLBackend,
    parse_icvp_output,
)

RESULTS_FILENAME = "results.jsonl"
FAILURES_FILENAME = "failures.jsonl"
RUN_CONFIG_FILENAME = "run_config.json"
SUMMARY_FILENAME = "summary.json"
REVIEW_CSV_FILENAME = "manual_review.csv"
REVIEW_README_FILENAME = "manual_review_README.md"
RAW_OUTPUT_DIRNAME = "raw_outputs"

REVIEW_COLUMNS = (
    "record_id",
    "episode_key",
    "episode_id",
    "scene_id",
    "habitat_episode_id",
    "rollout_idx",
    "step",
    "rgb",
    "trace_dir",
    "instruction",
    "target_count",
    "target_index",
    "status",
    "instruction_span",
    "observed_object",
    "confirmed_attributes",
    "confirmed_relations",
    "observed_text",
    "bbox_2d",
    "sector",
    "visual_evidence",
    "inference_latency_ms",
    "model_path",
    "raw_output_path",
    "validation_notes",
    "object_correct",
    "attribute_correct",
    "relation_correct",
    "ocr_correct",
    "false_visual_evidence",
    "new_valid_evidence_vs_ovf",
    "reviewer_notes",
    "reviewed_at",
)

#: Every field starts blank.  The script never fills or scores these columns.
HUMAN_EVALUATION_FIELDS = (
    "object_correct",
    "attribute_correct",
    "relation_correct",
    "ocr_correct",
    "false_visual_evidence",
    "new_valid_evidence_vs_ovf",
    "reviewer_notes",
    "reviewed_at",
)


class TraceFormatError(ValueError):
    """The supplied step trace is not a valid, complete RGB frame source."""


@dataclass(frozen=True)
class TraceFrame:
    step: int
    instruction: str
    rgb_relative: str
    rgb_path: Path
    rgb_shape: tuple[int, int, int] | None
    rgb_raw_sha256: str | None


@dataclass(frozen=True)
class EpisodeTrace:
    trace_dir: Path
    scene_id: str
    habitat_episode_id: str
    rollout_idx: int
    episode_id: str
    episode_key: str
    frames: tuple[TraceFrame, ...]
    index: int = -1
    slug: str = ""

    @property
    def sort_key(self) -> tuple[Any, ...]:
        episode = self.habitat_episode_id
        episode_key: tuple[int, Any] = (
            (0, int(episode)) if episode.isdigit() else (1, episode)
        )
        return (
            self.scene_id,
            episode_key,
            self.rollout_idx,
            str(self.trace_dir),
        )


@dataclass(frozen=True)
class BatchConfig:
    model_path: str
    output_dir: str
    trace_paths: tuple[str, ...] = ()
    trace_roots: tuple[str, ...] = ()
    device: str = "cuda"
    dtype: str = "bfloat16"
    max_new_tokens: int = 1024
    resume: bool = False
    progress_every: int = 25

    def __post_init__(self) -> None:
        if not str(self.model_path).strip():
            raise ValueError("model_path must not be empty")
        if not str(self.output_dir).strip():
            raise ValueError("output_dir must not be empty")
        object.__setattr__(
            self, "trace_paths", tuple(str(path) for path in self.trace_paths)
        )
        object.__setattr__(
            self, "trace_roots", tuple(str(path) for path in self.trace_roots)
        )
        if not self.trace_paths and not self.trace_roots:
            raise ValueError("at least one --trace or --trace_root is required")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be bfloat16, float16 or float32")
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        if (
            isinstance(self.progress_every, bool)
            or not isinstance(self.progress_every, int)
            or self.progress_every < 0
        ):
            raise ValueError("progress_every must be a non-negative integer")


@dataclass(frozen=True)
class BatchOutcome:
    exit_code: int
    total_frames: int
    completed_frames: int
    failed_frames: int
    skipped_frames: int
    summary_path: Path
    review_csv_path: Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _sanitize_slug(value: str, *, limit: int = 32) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return (cleaned or "x")[:limit]


def _episode_slug(index: int, episode: EpisodeTrace) -> str:
    digest = hashlib.sha256(episode.episode_key.encode("utf-8")).hexdigest()[:8]
    return (
        f"{index:04d}_{_sanitize_slug(episode.scene_id)}_"
        f"{_sanitize_slug(episode.habitat_episode_id)}_"
        f"r{episode.rollout_idx}_{digest}"
    )


def _normalise_trace_dir(value: str | Path) -> Path:
    path = _resolve(value)
    if not path.exists():
        raise FileNotFoundError(f"trace path does not exist: {path}")
    if path.is_file():
        if path.name != "step_trace.jsonl":
            raise ValueError(
                f"trace file must be named step_trace.jsonl, got: {path}"
            )
        path = path.parent
    if not path.is_dir():
        raise NotADirectoryError(f"trace path is not a directory: {path}")
    if not (path / "step_trace.jsonl").is_file():
        raise FileNotFoundError(f"trace directory has no step_trace.jsonl: {path}")
    return path


def discover_trace_dirs(
    trace_paths: Sequence[str | Path] = (),
    trace_roots: Sequence[str | Path] = (),
    *,
    exclude: str | Path | None = None,
) -> tuple[Path, ...]:
    """Resolve explicit traces and recursively discover trace roots."""

    excluded = _resolve(exclude) if exclude is not None else None
    found: dict[Path, None] = {}
    for value in trace_paths:
        trace_dir = _normalise_trace_dir(value)
        if excluded is not None and trace_dir.is_relative_to(excluded):
            raise ValueError(f"trace directory lies inside output_dir: {trace_dir}")
        found[trace_dir] = None
    for value in trace_roots:
        root = _resolve(value)
        if not root.exists():
            raise FileNotFoundError(f"trace root does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"trace root is not a directory: {root}")
        for trace_file in sorted(root.rglob("step_trace.jsonl")):
            trace_dir = trace_file.parent.resolve()
            if excluded is not None and trace_dir.is_relative_to(excluded):
                continue
            found[trace_dir] = None
    if not found:
        raise FileNotFoundError("no step_trace.jsonl was found")
    return tuple(sorted(found, key=str))


def _required_text(value: Any, *, field: str, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceFormatError(f"{where}: {field} must be a non-empty string")
    return value


def _required_step(value: Any, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceFormatError(f"{where}: step must be a non-negative integer")
    return value


def _required_rollout(value: Any, *, where: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceFormatError(f"{where}: rollout_idx must be a non-negative integer")
    return value


def _optional_shape(value: Any, *, where: str) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(item <= 0 for item in value)
    ):
        raise TraceFormatError(f"{where}: rgb_shape must be [height, width, 3]")
    return (int(value[0]), int(value[1]), int(value[2]))


def _optional_sha256(value: Any, *, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 64:
        raise TraceFormatError(f"{where}: rgb_raw_sha256 must be 64 hex characters")
    if any(char not in "0123456789abcdef" for char in value):
        raise TraceFormatError(f"{where}: rgb_raw_sha256 must be lowercase hex")
    return value


def _resolve_rgb_path(trace_dir: Path, relative: str, *, where: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise TraceFormatError(f"{where}: rgb path must be relative")
    resolved = (trace_dir / candidate).resolve()
    if not resolved.is_relative_to(trace_dir):
        raise TraceFormatError(f"{where}: rgb path escapes the trace directory")
    if not resolved.is_file():
        raise TraceFormatError(f"{where}: rgb file does not exist: {resolved}")
    return resolved


def load_episode_trace(trace_dir: str | Path) -> EpisodeTrace:
    """Load one trace, validating identity, instruction and every RGB path."""

    directory = _resolve(trace_dir)
    trace_file = directory / "step_trace.jsonl"
    if not trace_file.is_file():
        raise FileNotFoundError(f"missing step_trace.jsonl: {trace_file}")

    identity: tuple[str, str, int] | None = None
    episode_id: str | None = None
    instruction: str | None = None
    frames: list[TraceFrame] = []

    with trace_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            where = f"{trace_file}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TraceFormatError(f"{where}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise TraceFormatError(f"{where}: trace row must be an object")

            scene_id = _required_text(row.get("scene_id"), field="scene_id", where=where)
            raw_episode = row.get("habitat_episode_id")
            if isinstance(raw_episode, int) and not isinstance(raw_episode, bool):
                raw_episode = str(raw_episode)
            habitat_episode_id = _required_text(
                raw_episode, field="habitat_episode_id", where=where
            )
            rollout_idx = _required_rollout(row.get("rollout_idx"), where=where)
            current_identity = (scene_id, habitat_episode_id, rollout_idx)
            if identity is None:
                identity = current_identity
            elif current_identity != identity:
                raise TraceFormatError(
                    f"{where}: scene/episode/rollout changed inside one trace"
                )

            row_episode_id = row.get("episode_id")
            if row_episode_id is None:
                row_episode_id = f"episode_{habitat_episode_id}"
            row_episode_id = _required_text(
                row_episode_id, field="episode_id", where=where
            )
            if episode_id is None:
                episode_id = row_episode_id
            elif row_episode_id != episode_id:
                raise TraceFormatError(f"{where}: episode_id changed inside one trace")

            row_instruction = _required_text(
                row.get("instruction"), field="instruction", where=where
            )
            if instruction is None:
                instruction = row_instruction
            elif row_instruction != instruction:
                raise TraceFormatError(f"{where}: instruction changed inside one trace")

            step = _required_step(row.get("step"), where=where)
            rgb_relative = _required_text(row.get("rgb"), field="rgb", where=where)
            rgb_path = _resolve_rgb_path(directory, rgb_relative, where=where)
            frames.append(
                TraceFrame(
                    step=step,
                    instruction=row_instruction,
                    rgb_relative=rgb_relative,
                    rgb_path=rgb_path,
                    rgb_shape=_optional_shape(row.get("rgb_shape"), where=where),
                    rgb_raw_sha256=_optional_sha256(
                        row.get("rgb_raw_sha256"), where=where
                    ),
                )
            )

    if identity is None or instruction is None or episode_id is None:
        raise TraceFormatError(f"{trace_file}: trace has no frame rows")
    steps = [frame.step for frame in frames]
    if len(steps) != len(set(steps)):
        raise TraceFormatError(f"{trace_file}: duplicate step values")
    scene_id, habitat_episode_id, rollout_idx = identity
    return EpisodeTrace(
        trace_dir=directory,
        scene_id=scene_id,
        habitat_episode_id=habitat_episode_id,
        rollout_idx=rollout_idx,
        episode_id=episode_id,
        episode_key=(
            f"{scene_id}::episode={habitat_episode_id}::rollout={rollout_idx}"
        ),
        frames=tuple(sorted(frames, key=lambda frame: frame.step)),
    )


def load_episodes(
    trace_paths: Sequence[str | Path] = (),
    trace_roots: Sequence[str | Path] = (),
    *,
    exclude: str | Path | None = None,
) -> tuple[EpisodeTrace, ...]:
    """Load every trace and order episodes by scene, episode id and rollout."""

    directories = discover_trace_dirs(
        trace_paths, trace_roots, exclude=exclude
    )
    episodes = [load_episode_trace(directory) for directory in directories]
    for episode in episodes:
        if not episode.frames:
            raise TraceFormatError(f"trace has no frames: {episode.trace_dir}")
    episodes.sort(key=lambda episode: episode.sort_key)
    seen: set[str] = set()
    ordered: list[EpisodeTrace] = []
    for index, episode in enumerate(episodes):
        if episode.episode_key in seen:
            raise TraceFormatError(
                f"duplicate episode identity across traces: {episode.episode_key}"
            )
        seen.add(episode.episode_key)
        ordered.append(
            replace(
                episode,
                index=index,
                slug=_episode_slug(index, episode),
            )
        )
    return tuple(ordered)


def iter_frames(
    episodes: Sequence[EpisodeTrace],
) -> Iterator[tuple[EpisodeTrace, TraceFrame]]:
    for episode in episodes:
        for frame in episode.frames:
            yield episode, frame


def record_id_for(episode: EpisodeTrace, frame: TraceFrame) -> str:
    return f"{episode.episode_key}::step={frame.step:04d}"


def _raw_relative_path(episode: EpisodeTrace, step: int) -> str:
    return (
        f"{RAW_OUTPUT_DIRNAME}/{episode.slug}/step_{step:04d}.txt"
    )


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: Any, *, indent: int = 2) -> None:
    _write_text_atomic(
        path, json.dumps(value, ensure_ascii=False, indent=indent) + "\n"
    )


def _iter_jsonl(
    path: Path,
    *,
    repair_partial_tail: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield JSON objects, optionally repairing a crash-truncated last line."""

    if not path.exists():
        return
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        tail = raw[cut:]
        try:
            json.loads(tail.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not repair_partial_tail:
                raise ValueError(f"incomplete last JSON line: {path}") from None
            with path.open("r+b") as stream:
                stream.truncate(cut)
            raw = raw[:cut]
        else:
            with path.open("ab") as stream:
                stream.write(b"\n")
            raw += b"\n"
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: JSON line must be an object")
        yield value


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in (
        "torch",
        "transformers",
        "torchvision",
        "pillow",
        "numpy",
        "safetensors",
        "tokenizers",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _model_file_manifest(model_path: str | Path) -> list[dict[str, Any]]:
    """Cheap content-change guard for model files (names, sizes, mtimes).

    This is not a cryptographic weight hash.  It detects the normal cases
    (replaced, truncated or re-downloaded files) without reading a multi-GB
    checkpoint on every run; full weight hashing can be added later without
    changing the record schema.
    """

    root = _resolve(model_path)
    if not root.is_dir():
        return []
    manifest: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        stat = item.stat()
        entry: dict[str, Any] = {
            "path": item.relative_to(root).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if stat.st_size <= 1_048_576:
            entry["sha256"] = hashlib.sha256(item.read_bytes()).hexdigest()
        manifest.append(entry)
    return manifest


def _fingerprint(
    config: BatchConfig,
    episodes: Sequence[EpisodeTrace],
    *,
    model_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": ICVP_SCHEMA_VERSION,
        "prompt_version": ICVP_PROMPT_VERSION,
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
        "output_contract_sha256": OUTPUT_CONTRACT_SHA256,
        "prompt_sha256": PROMPT_SHA256,
        "max_targets": MAX_TARGETS,
        "model_path": str(_resolve(config.model_path)),
        "model_id": model_id,
        "device": config.device,
        "dtype": config.dtype,
        "max_new_tokens": int(config.max_new_tokens),
        "local_files_only": True,
        "model_files": _model_file_manifest(config.model_path),
        "packages": _package_versions(),
        "traces": [
            {
                "path": str(episode.trace_dir),
                "episode_key": episode.episode_key,
                "episode_index": episode.index,
                "frame_count": len(episode.frames),
                "first_step": episode.frames[0].step,
                "last_step": episode.frames[-1].step,
                "instruction_sha256": hashlib.sha256(
                    episode.frames[0].instruction.encode("utf-8")
                ).hexdigest(),
                "frames": [
                    {
                        "step": frame.step,
                        "rgb": frame.rgb_relative,
                        "rgb_shape": (
                            list(frame.rgb_shape)
                            if frame.rgb_shape is not None
                            else None
                        ),
                        "rgb_raw_sha256": frame.rgb_raw_sha256,
                    }
                    for frame in episode.frames
                ],
            }
            for episode in episodes
        ],
    }


def _prepare_output_dir(output_dir: Path, *, resume: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"output_dir is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = list(output_dir.iterdir())
    if not entries:
        return
    if not resume:
        raise ValueError(
            f"output_dir is not empty: {output_dir}. Use --resume to continue "
            "an existing ICVP batch."
        )
    if not (output_dir / RUN_CONFIG_FILENAME).is_file():
        raise ValueError(
            f"output_dir has files but no {RUN_CONFIG_FILENAME}; refusing to "
            "resume an output directory not created by this script"
        )


def _write_or_check_run_config(
    output_dir: Path,
    fingerprint: dict[str, Any],
    *,
    resume: bool,
) -> None:
    path = output_dir / RUN_CONFIG_FILENAME
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid {RUN_CONFIG_FILENAME}: {exc}") from exc
        if not isinstance(existing, dict):
            raise ValueError(f"invalid {RUN_CONFIG_FILENAME}: not an object")
        old_fingerprint = existing.get("fingerprint")
        if not isinstance(old_fingerprint, dict):
            raise ValueError(f"invalid {RUN_CONFIG_FILENAME}: missing fingerprint")
        if old_fingerprint != fingerprint:
            mismatched = sorted(
                key
                for key in set(old_fingerprint) | set(fingerprint)
                if old_fingerprint.get(key) != fingerprint.get(key)
            )
            raise ValueError(
                "resume configuration differs from the existing run in: "
                + ", ".join(mismatched)
            )
        return
    if not resume and (output_dir / RESULTS_FILENAME).exists():
        raise ValueError(
            "existing results.jsonl without run_config.json; refusing to resume"
        )
    metadata = {
        "schema_version": ICVP_SCHEMA_VERSION,
        "created_at": _utc_now(),
        "fingerprint": fingerprint,
        "prompt": ICVP_PROMPT,
        "output_contract": OUTPUT_CONTRACT,
        "human_evaluation_fields": list(HUMAN_EVALUATION_FIELDS),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "notes": [
            "One generate call per RGB frame attempt; every trace row is processed.",
            "Model loading is lazy and always local_files_only=True.",
            "No correctness metric, error rate or human score is computed here.",
        ],
    }
    _write_json_atomic(path, metadata)


def _load_completed(
    output_dir: Path,
    episodes: Sequence[EpisodeTrace],
    *,
    model_id: str,
) -> set[str]:
    results_path = output_dir / RESULTS_FILENAME
    if not results_path.exists():
        return set()
    task_by_id = {
        record_id_for(episode, frame): (episode, frame)
        for episode, frame in iter_frames(episodes)
    }
    completed: set[str] = set()
    for record in _iter_jsonl(results_path, repair_partial_tail=True):
        where = f"{results_path}:{record.get('record_id', '<unknown>')}"
        if record.get("schema_version") != ICVP_SCHEMA_VERSION:
            raise ValueError(f"{where}: schema_version mismatch")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or record_id not in task_by_id:
            raise ValueError(f"{where}: record_id is not in the current trace set")
        episode, frame = task_by_id[record_id]
        if record_id in completed:
            raise ValueError(f"{where}: duplicate completed record")
        if record.get("episode_key") != episode.episode_key:
            raise ValueError(f"{where}: episode_key mismatch")
        if record.get("episode_index") != episode.index:
            raise ValueError(f"{where}: episode_index mismatch")
        if record.get("step") != frame.step:
            raise ValueError(f"{where}: step mismatch")
        if record.get("instruction") != frame.instruction:
            raise ValueError(f"{where}: instruction mismatch")
        if record.get("rgb") != frame.rgb_relative:
            raise ValueError(f"{where}: rgb path mismatch")
        if record.get("trace_dir") != str(episode.trace_dir):
            raise ValueError(f"{where}: trace_dir mismatch")
        if record.get("prompt_sha256") != PROMPT_SHA256:
            raise ValueError(f"{where}: prompt hash mismatch")
        if record.get("model_id") != model_id:
            raise ValueError(f"{where}: model_id mismatch")
        targets = record.get("targets")
        if not isinstance(targets, list) or len(targets) > MAX_TARGETS:
            raise ValueError(f"{where}: invalid targets list")
        raw_relative = record.get("raw_output_path")
        if not isinstance(raw_relative, str):
            raise ValueError(f"{where}: missing raw_output_path")
        raw_path = (output_dir / raw_relative).resolve()
        if not raw_path.is_relative_to(output_dir):
            raise ValueError(f"{where}: raw_output_path escapes output_dir")
        if not raw_path.is_file():
            raise ValueError(f"{where}: missing raw output file {raw_path}")
        raw_output = record.get("raw_output")
        if not isinstance(raw_output, str):
            raise ValueError(f"{where}: missing inline raw_output")
        with raw_path.open("r", encoding="utf-8", newline="") as raw_stream:
            if raw_stream.read() != raw_output:
                raise ValueError(
                    f"{where}: raw output file differs from inline raw_output"
                )
        file_hash = record.get("rgb_file_sha256")
        if not isinstance(file_hash, str) or len(file_hash) != 64:
            raise ValueError(f"{where}: missing rgb_file_sha256")
        actual_file_hash = hashlib.sha256(frame.rgb_path.read_bytes()).hexdigest()
        if actual_file_hash != file_hash:
            raise ValueError(
                f"{where}: RGB file changed since it was completed"
            )
        completed.add(record_id)
    return completed


def _load_rgb(frame: TraceFrame) -> tuple[Image.Image, str, str]:
    encoded = frame.rgb_path.read_bytes()
    file_hash = hashlib.sha256(encoded).hexdigest()
    with Image.open(io.BytesIO(encoded)) as image:
        rgb = image.convert("RGB")
        rgb.load()
    if frame.rgb_shape is not None:
        actual = (rgb.height, rgb.width, 3)
        if actual != frame.rgb_shape:
            raise ValueError(
                f"RGB shape mismatch for step {frame.step}: "
                f"trace={frame.rgb_shape}, image={actual}"
            )
    raw_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
    if frame.rgb_raw_sha256 is not None and raw_hash != frame.rgb_raw_sha256:
        raise ValueError(
            f"RGB pixel hash mismatch for step {frame.step}: "
            f"trace={frame.rgb_raw_sha256}, image={raw_hash}"
        )
    return rgb, raw_hash, file_hash


def _build_record(
    episode: EpisodeTrace,
    frame: TraceFrame,
    *,
    image: Image.Image,
    rgb_raw_sha256: str,
    rgb_file_sha256: str,
    output: ICVPModelOutput,
    parsed_targets: list[dict[str, Any]],
    diagnostics: Sequence[str],
    model_id: str,
    model_path: str,
    raw_relative: str,
) -> dict[str, Any]:
    return {
        "schema_version": ICVP_SCHEMA_VERSION,
        "record_id": record_id_for(episode, frame),
        "episode_index": episode.index,
        "episode_key": episode.episode_key,
        "episode_id": episode.episode_id,
        "scene_id": episode.scene_id,
        "habitat_episode_id": episode.habitat_episode_id,
        "rollout_idx": episode.rollout_idx,
        "step": frame.step,
        "instruction": frame.instruction,
        "rgb": frame.rgb_relative,
        "trace_dir": str(episode.trace_dir),
        "rgb_raw_sha256": rgb_raw_sha256,
        "rgb_file_sha256": rgb_file_sha256,
        "image_width": int(image.width),
        "image_height": int(image.height),
        "targets": parsed_targets,
        "target_count": len(parsed_targets),
        "validation": {"diagnostics": list(diagnostics)},
        "raw_output": output.raw_text,
        "raw_output_path": raw_relative,
        "inference_latency_ms": float(output.latency_ms),
        "model_id": model_id,
        "model_path": model_path,
        "prompt_sha256": PROMPT_SHA256,
        "created_at": _utc_now(),
    }


def _coerce_model_output(value: Any) -> ICVPModelOutput:
    """Accept the dataclass or a simple fake mapping from a test VLM."""

    if isinstance(value, ICVPModelOutput):
        return value
    if isinstance(value, dict) and isinstance(value.get("raw_text"), str):
        return ICVPModelOutput(
            raw_text=value["raw_text"],
            latency_ms=value.get("latency_ms", 0.0),
        )
    raise TypeError(
        "VLM annotate() must return ICVPModelOutput, got "
        f"{type(value).__name__}"
    )


def _append_failure(
    failures_path: Path,
    failure: dict[str, Any],
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    with failures_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sort_results(results_path: Path) -> None:
    if not results_path.exists():
        return
    records = list(_iter_jsonl(results_path, repair_partial_tail=True))
    seen: set[str] = set()
    for record in records:
        record_id = record.get("record_id")
        episode_index = record.get("episode_index")
        step = record.get("step")
        if not isinstance(record_id, str):
            raise ValueError(f"{results_path}: record without record_id")
        if isinstance(episode_index, bool) or not isinstance(episode_index, int):
            raise ValueError(f"{results_path}: record {record_id} has invalid episode_index")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"{results_path}: record {record_id} has invalid step")
        if record_id in seen:
            raise ValueError(f"{results_path}: duplicate record {record_id}")
        seen.add(record_id)
    records.sort(key=lambda record: (record["episode_index"], record["step"]))
    temporary = results_path.with_name(f".{results_path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        for record in records:
            stream.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, results_path)


def _latency_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "count": len(ordered),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[index], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _write_summary(
    output_dir: Path,
    episodes: Sequence[EpisodeTrace],
    *,
    total_frames: int,
) -> tuple[dict[str, Any], Path]:
    results_path = output_dir / RESULTS_FILENAME
    status_counts = {status: 0 for status in TARGET_STATUSES}
    latencies: list[float] = []
    frames_with_zero_targets = 0
    targets_total = 0
    completed_ids: set[str] = set()
    task_by_id = {
        record_id_for(episode, frame): (episode, frame)
        for episode, frame in iter_frames(episodes)
    }
    per_episode: dict[int, dict[str, Any]] = {
        episode.index: {
            "episode_index": episode.index,
            "episode_key": episode.episode_key,
            "episode_id": episode.episode_id,
            "scene_id": episode.scene_id,
            "habitat_episode_id": episode.habitat_episode_id,
            "rollout_idx": episode.rollout_idx,
            "frames_total": len(episode.frames),
            "frames_completed": 0,
            "targets": 0,
            "status_counts": {status: 0 for status in TARGET_STATUSES},
            "latency_ms": [],
        }
        for episode in episodes
    }

    for record in _iter_jsonl(results_path, repair_partial_tail=True):
        record_id = record.get("record_id")
        if not isinstance(record_id, str):
            raise ValueError(f"{results_path}: record without record_id")
        if record_id not in task_by_id:
            raise ValueError(
                f"{results_path}: record {record_id} is not in the current trace set"
            )
        if record_id in completed_ids:
            raise ValueError(f"{results_path}: duplicate record {record_id}")
        completed_ids.add(record_id)
        task_episode, task_frame = task_by_id[record_id]
        if record.get("step") != task_frame.step:
            raise ValueError(f"{results_path}: step mismatch for {record_id}")
        if record.get("episode_index") != task_episode.index:
            raise ValueError(f"{results_path}: episode_index mismatch for {record_id}")
        targets = record.get("targets")
        if not isinstance(targets, list) or len(targets) > MAX_TARGETS:
            raise ValueError(f"{results_path}: invalid targets for {record_id}")
        if not targets:
            frames_with_zero_targets += 1
        latency = record.get("inference_latency_ms")
        if not isinstance(latency, (int, float)) or isinstance(latency, bool):
            raise ValueError(f"{results_path}: invalid latency for {record_id}")
        latency = float(latency)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{results_path}: invalid latency for {record_id}")
        latencies.append(latency)
        index = record.get("episode_index")
        stats = per_episode.get(index)
        if stats is None:
            raise ValueError(f"{results_path}: record has unknown episode_index")
        stats["frames_completed"] += 1
        stats["latency_ms"].append(latency)
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError(f"{results_path}: target is not an object")
            status = target.get("status")
            if status not in status_counts:
                raise ValueError(f"{results_path}: invalid target status {status!r}")
            status_counts[status] += 1
            stats["status_counts"][status] += 1
            stats["targets"] += 1
            targets_total += 1

    episode_rows = []
    for episode in episodes:
        stats = per_episode[episode.index]
        latency_values = stats.pop("latency_ms")
        stats["latency_ms_mean"] = (
            round(statistics.fmean(latency_values), 3) if latency_values else None
        )
        episode_rows.append(stats)

    summary = {
        "schema_version": ICVP_SCHEMA_VERSION,
        "generated_at": _utc_now(),
        "prompt_version": ICVP_PROMPT_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "total_frames": total_frames,
        "completed_frames": len(completed_ids),
        "failed_frames": total_frames - len(completed_ids),
        "episodes_total": len(episodes),
        "frames_with_zero_targets": frames_with_zero_targets,
        "targets_total": targets_total,
        "model_status_counts": status_counts,
        "inference_latency_ms": _latency_stats(latencies),
        "per_episode": episode_rows,
        "manual_review": {
            "status": "pending",
            "csv": REVIEW_CSV_FILENAME,
            "fields": list(HUMAN_EVALUATION_FIELDS),
            "note": (
                "No correctness metric, error rate or human score is computed "
                "by this script; every human evaluation field starts blank."
            ),
        },
        "artifacts": {
            "results": RESULTS_FILENAME,
            "failures": FAILURES_FILENAME,
            "manual_review_csv": REVIEW_CSV_FILENAME,
            "raw_outputs": RAW_OUTPUT_DIRNAME,
        },
    }
    path = output_dir / SUMMARY_FILENAME
    _write_json_atomic(path, summary)
    return summary, path


def _record_review_rows(record: dict[str, Any]) -> list[dict[str, str]]:
    record_id = record.get("record_id")
    if not isinstance(record_id, str):
        raise ValueError("result record without record_id")
    targets = record.get("targets")
    if not isinstance(targets, list):
        raise ValueError(f"result record {record_id} has no targets list")
    diagnostics = record.get("validation", {}).get("diagnostics", [])
    notes = "; ".join(str(note) for note in diagnostics) if isinstance(diagnostics, list) else ""
    base = {
        "record_id": record_id,
        "episode_key": str(record.get("episode_key", "")),
        "episode_id": str(record.get("episode_id", "")),
        "scene_id": str(record.get("scene_id", "")),
        "habitat_episode_id": str(record.get("habitat_episode_id", "")),
        "rollout_idx": str(record.get("rollout_idx", "")),
        "step": str(record.get("step", "")),
        "rgb": str(record.get("rgb", "")),
        "trace_dir": str(record.get("trace_dir", "")),
        "instruction": str(record.get("instruction", "")),
        "target_count": str(len(targets)),
        "model_path": str(record.get("model_path", "")),
        "raw_output_path": str(record.get("raw_output_path", "")),
        "validation_notes": notes,
    }
    latency = record.get("inference_latency_ms")
    latency_text = (
        f"{float(latency):.3f}"
        if isinstance(latency, (int, float)) and not isinstance(latency, bool)
        else ""
    )
    if not targets:
        row = dict(base)
        row.update({
            "target_index": "",
            "status": "",
            "instruction_span": "",
            "observed_object": "",
            "confirmed_attributes": "",
            "confirmed_relations": "",
            "observed_text": "",
            "bbox_2d": "",
            "sector": "",
            "visual_evidence": "",
            "inference_latency_ms": latency_text,
        })
        row.update({field: "" for field in HUMAN_EVALUATION_FIELDS})
        return [row]
    rows: list[dict[str, str]] = []
    for target_index, target in enumerate(targets):
        if not isinstance(target, dict):
            raise ValueError(f"result record {record_id} has a non-object target")
        row = dict(base)
        row.update({
            "target_index": str(target_index),
            "status": str(target.get("status", "")),
            "instruction_span": str(target.get("instruction_span", "")),
            "observed_object": (
                "" if target.get("observed_object") is None
                else str(target.get("observed_object"))
            ),
            "confirmed_attributes": json.dumps(
                target.get("confirmed_attributes", []), ensure_ascii=False
            ),
            "confirmed_relations": json.dumps(
                target.get("confirmed_relations", []), ensure_ascii=False
            ),
            "observed_text": (
                "" if target.get("observed_text") is None
                else str(target.get("observed_text"))
            ),
            "bbox_2d": (
                "" if target.get("bbox_2d") is None
                else json.dumps(target.get("bbox_2d"), ensure_ascii=False)
            ),
            "sector": "" if target.get("sector") is None else str(target.get("sector")),
            "visual_evidence": (
                "" if target.get("visual_evidence") is None
                else str(target.get("visual_evidence"))
            ),
            "inference_latency_ms": latency_text,
        })
        row.update({field: "" for field in HUMAN_EVALUATION_FIELDS})
        rows.append(row)
    return rows


def _read_existing_review(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        return {}
    existing: dict[tuple[str, str], dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return {}
        for line_number, row in enumerate(reader, start=2):
            key = (row.get("record_id", ""), row.get("target_index", ""))
            if key == ("", ""):
                continue
            if key in existing:
                raise ValueError(
                    f"{path}:{line_number}: duplicate review row {key}"
                )
            existing[key] = row
    return existing


def _write_review_csv(
    output_dir: Path,
    *,
    results_path: Path,
) -> Path:
    path = output_dir / REVIEW_CSV_FILENAME
    existing = _read_existing_review(path)
    rows: list[dict[str, str]] = []
    keys: set[tuple[str, str]] = set()
    for record in _iter_jsonl(results_path, repair_partial_tail=True):
        for row in _record_review_rows(record):
            key = (row["record_id"], row["target_index"])
            if key in keys:
                raise ValueError(f"duplicate review key: {key}")
            keys.add(key)
            old = existing.get(key)
            if old is not None:
                for field in HUMAN_EVALUATION_FIELDS:
                    if field in old:
                        row[field] = old[field]
            rows.append(row)
    stale = sorted(set(existing) - keys)
    if stale:
        raise ValueError(
            "manual_review.csv contains rows that are no longer in results.jsonl: "
            + ", ".join(f"{record_id}/target={target}" for record_id, target in stale[:5])
        )
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=REVIEW_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


_REVIEW_README = """# ICVP manual review

This directory was produced by `lightnav.perception.icvp_batch`.
`manual_review.csv` contains one row per ICVP target. A frame with no valid
target gets one row with an empty `target_index` and empty target fields.
`trace_dir` + `rgb` locate the frame on disk; `target_index` is 0-based.

The script never fills the human columns and never computes correctness,
accuracy, OCR accuracy, visual-evidence error rate or a comparison with OVF.
All of those numbers are filled in by a human reviewer after inspecting the
PNG frame and the raw model output.

Human columns (blank initially):

- `object_correct`: 1 = object identity is correct, 0 = wrong. Leave blank if
  the target is `not_in_current_view` or the identity is not reviewable.
- `attribute_correct`: 1 = every reported attribute is visible and correct,
  0 = at least one is wrong. Leave blank when no attribute is claimed.
- `relation_correct`: 1 = every reported relation is visible and correct,
  0 = at least one is wrong. Leave blank when no relation is claimed.
- `ocr_correct`: 1 = `observed_text` is exactly readable and correct,
  0 = wrong. Leave blank when the target claims no readable text.
- `false_visual_evidence`: 1 = the row contains a visual claim not supported
  by the pixels, 0 = supported. This is the numerator of the false visual
  evidence rate; the denominator is the number of reviewed visible targets.
- `new_valid_evidence_vs_ovf`: reviewer count of valid evidence in this row
  that is not present in the paired OVF result for the same frame. Use 0 or 1
  per target; aggregate by summation, not by accuracy.
- `reviewer_notes`: free text.
- `reviewed_at`: review date/time, for example `2026-12-01T12:00:00+08:00`.

Review rules:

1. Compare against the RGB frame in the trace directory, not against the
   instruction. The instruction is context, never visual evidence.
2. A `full_match` or `partial_match` target without visible evidence should
   be marked as false visual evidence.
3. Do not let the model's own status, confidence or wording decide a human
   column. The human reviewer decides.
4. Do not edit non-human columns. A rerun with `--resume` rewrites model
   columns and preserves only the human columns listed above.
5. The row order is `(episode, step, target_index)`; the CSV is rebuilt from
   `results.jsonl` on every run.
6. `validation_notes` records parser downgrades and cleared fields. If it says
   evidence was cleared, inspect `raw_output_path`; the CSV shows the sanitized
   target, not the original model claim.

Latency in `inference_latency_ms` is the measured processor + one `generate` +
decode time for that frame. It excludes model loading and RGB decoding. The
value is repeated on every target row of the same frame; deduplicate by
`record_id` before averaging it in the review spreadsheet.
"""


def _write_review_readme(output_dir: Path) -> Path:
    path = output_dir / REVIEW_README_FILENAME
    _write_text_atomic(path, _REVIEW_README)
    return path


def run_batch(
    config: BatchConfig,
    *,
    vlm: ICVPVLM | None = None,
) -> BatchOutcome:
    """Run the offline ICVP batch.

    ``vlm`` is the same dependency-injection seam used by the CPU tests; when
    omitted, a local :class:`Qwen3VLBackend` is constructed and loaded lazily.
    """

    output_dir = _resolve(config.output_dir)
    _prepare_output_dir(output_dir, resume=config.resume)

    episodes = load_episodes(
        config.trace_paths,
        config.trace_roots,
        exclude=output_dir,
    )
    total_frames = sum(len(episode.frames) for episode in episodes)
    backend = vlm
    if backend is None:
        backend = Qwen3VLBackend(
            config.model_path,
            device=config.device,
            dtype=config.dtype,
            max_new_tokens=config.max_new_tokens,
        )
    model_id_hint = getattr(backend, "model_id", _resolve(config.model_path).name)
    if not isinstance(model_id_hint, str) or not model_id_hint:
        model_id_hint = _resolve(config.model_path).name
    fingerprint = _fingerprint(config, episodes, model_id=model_id_hint)
    _write_or_check_run_config(output_dir, fingerprint, resume=config.resume)

    completed = _load_completed(output_dir, episodes, model_id=model_id_hint)
    pending = [
        (episode, frame)
        for episode, frame in iter_frames(episodes)
        if record_id_for(episode, frame) not in completed
    ]
    if not pending:
        _sort_results(output_dir / RESULTS_FILENAME)
        summary, summary_path = _write_summary(
            output_dir, episodes, total_frames=total_frames
        )
        review_path = _write_review_csv(
            output_dir, results_path=output_dir / RESULTS_FILENAME
        )
        _write_review_readme(output_dir)
        print(
            f"[icvp] all {total_frames} frames already complete; "
            f"summary={summary_path} review={review_path}"
        )
        return BatchOutcome(
            exit_code=0,
            total_frames=total_frames,
            completed_frames=int(summary["completed_frames"]),
            failed_frames=int(summary["failed_frames"]),
            skipped_frames=len(completed),
            summary_path=summary_path,
            review_csv_path=review_path,
        )

    model_path = str(_resolve(config.model_path))
    print(
        f"[icvp] episodes={len(episodes)} frames={total_frames} "
        f"completed={len(completed)} pending={len(pending)}"
    )
    print(
        f"[icvp] model={model_path} device={config.device} dtype={config.dtype} "
        f"local_files_only=True"
    )
    load_start = time.perf_counter()
    load_method = getattr(backend, "load", None)
    if callable(load_method):
        load_method()
    load_ms = (time.perf_counter() - load_start) * 1000.0
    print(f"[icvp] model loaded in {load_ms:.1f} ms; writing to {output_dir}")

    results_path = output_dir / RESULTS_FILENAME
    failures_path = output_dir / FAILURES_FILENAME
    failures_this_run = 0
    successes_this_run = 0
    attempted = 0
    started = time.perf_counter()

    with results_path.open("a", encoding="utf-8") as results_stream:
        for episode, frame in pending:
            attempted += 1
            record_id = record_id_for(episode, frame)
            raw_relative = _raw_relative_path(episode, frame.step)
            output: ICVPModelOutput | None = None
            try:
                image, rgb_hash, rgb_file_hash = _load_rgb(frame)
                output = _coerce_model_output(
                    backend.annotate(image, frame.instruction)
                )
                parsed = parse_icvp_output(output.raw_text, frame.instruction)
                _write_text_atomic(output_dir / raw_relative, output.raw_text)
                record = _build_record(
                    episode,
                    frame,
                    image=image,
                    rgb_raw_sha256=rgb_hash,
                    rgb_file_sha256=rgb_file_hash,
                    output=output,
                    parsed_targets=[
                        target.to_dict() for target in parsed.targets
                    ],
                    diagnostics=parsed.diagnostics,
                    model_id=model_id_hint,
                    model_path=model_path,
                    raw_relative=raw_relative,
                )
                results_stream.write(
                    json.dumps(
                        record, ensure_ascii=False, separators=(",", ":")
                    )
                    + "\n"
                )
                results_stream.flush()
                os.fsync(results_stream.fileno())
                successes_this_run += 1
            except Exception as exc:  # noqa: BLE001 - one bad frame must not kill a batch
                failures_this_run += 1
                raw_text = output.raw_text if output is not None else None
                latency = output.latency_ms if output is not None else None
                preserved_raw_relative: str | None = None
                if raw_text is not None:
                    failure_raw_relative = (
                        f"{RAW_OUTPUT_DIRNAME}/{episode.slug}/"
                        f"failed_step_{frame.step:04d}_{time.time_ns()}.txt"
                    )
                    try:
                        _write_text_atomic(
                            output_dir / failure_raw_relative, raw_text
                        )
                        preserved_raw_relative = failure_raw_relative
                    except OSError:
                        preserved_raw_relative = None
                failure = {
                    "schema_version": ICVP_SCHEMA_VERSION,
                    "record_id": record_id,
                    "episode_key": episode.episode_key,
                    "episode_id": episode.episode_id,
                    "scene_id": episode.scene_id,
                    "habitat_episode_id": episode.habitat_episode_id,
                    "rollout_idx": episode.rollout_idx,
                    "step": frame.step,
                    "instruction": frame.instruction,
                    "rgb": frame.rgb_relative,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                    "raw_output": raw_text,
                    "raw_output_path": preserved_raw_relative,
                    "inference_latency_ms": latency,
                    "created_at": _utc_now(),
                }
                _append_failure(failures_path, failure)
                print(
                    f"[icvp] FRAME FAILED {record_id}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            if config.progress_every and attempted % config.progress_every == 0:
                elapsed = time.perf_counter() - started
                remaining = len(pending) - attempted
                rate = attempted / elapsed if elapsed > 0 else 0.0
                eta = remaining / rate if rate > 0 else 0.0
                print(
                    f"[icvp] {attempted}/{len(pending)} attempted "
                    f"(ok={successes_this_run}, failed={failures_this_run}, "
                    f"eta={eta:.0f}s)",
                    flush=True,
                )

    _sort_results(results_path)
    summary, summary_path = _write_summary(
        output_dir, episodes, total_frames=total_frames
    )
    review_path = _write_review_csv(output_dir, results_path=results_path)
    _write_review_readme(output_dir)
    elapsed = time.perf_counter() - started
    print(
        f"[icvp] done in {elapsed:.1f}s: completed="
        f"{summary['completed_frames']}/{total_frames}, "
        f"failed={summary['failed_frames']}, this_run_ok={successes_this_run}, "
        f"this_run_failed={failures_this_run}"
    )
    print(f"[icvp] summary={summary_path}")
    print(f"[icvp] review={review_path}")
    exit_code = 0 if int(summary["failed_frames"]) == 0 else 1
    return BatchOutcome(
        exit_code=exit_code,
        total_frames=total_frames,
        completed_frames=int(summary["completed_frames"]),
        failed_frames=int(summary["failed_frames"]),
        skipped_frames=len(completed),
        summary_path=summary_path,
        review_csv_path=review_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run local Qwen3-VL ICVP annotation over every RGB frame in one or "
            "more Habitat step traces. One generate per image; no sampling."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        required=True,
        help="local Qwen3-VL-2B-Instruct directory (never downloaded)",
    )
    parser.add_argument(
        "--trace",
        action="append",
        default=[],
        metavar="PATH",
        help="trace directory (or step_trace.jsonl) to read; repeatable",
    )
    parser.add_argument(
        "--trace_root",
        action="append",
        default=[],
        metavar="PATH",
        help="directory searched recursively for step_trace.jsonl; repeatable",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="output directory; must be new unless --resume is used",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="torch device, for example cuda, cuda:0, cpu or auto",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
        help="model dtype",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="max new tokens for the single generate call",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing output directory and skip completed frames",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=25,
        help="print progress every N attempted frames; 0 disables",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = BatchConfig(
            model_path=args.model_path,
            output_dir=args.output_dir,
            trace_paths=tuple(args.trace),
            trace_roots=tuple(args.trace_root),
            device=args.device,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            resume=args.resume,
            progress_every=args.progress_every,
        )
        outcome = run_batch(config)
    except KeyboardInterrupt:
        print(
            "[icvp] interrupted; completed records are durable, rerun with "
            "--resume",
            file=sys.stderr,
        )
        return 130
    except (FileNotFoundError, NotADirectoryError, TraceFormatError, ValueError) as exc:
        print(f"[icvp] ERROR: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(
            f"[icvp] ERROR: local model dependency is unavailable: {exc}",
            file=sys.stderr,
        )
        return 2
    except RuntimeError as exc:
        print(f"[icvp] ERROR: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[icvp] ERROR: {exc}", file=sys.stderr)
        return 2
    return outcome.exit_code


__all__ = [
    "BatchConfig",
    "BatchOutcome",
    "EpisodeTrace",
    "HUMAN_EVALUATION_FIELDS",
    "REVIEW_COLUMNS",
    "TraceFormatError",
    "TraceFrame",
    "build_parser",
    "discover_trace_dirs",
    "iter_frames",
    "load_episode_trace",
    "load_episodes",
    "main",
    "record_id_for",
    "run_batch",
]


if __name__ == "__main__":
    raise SystemExit(main())
