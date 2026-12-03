"""Opt-in, read-only per-step diagnostics for the frozen C evaluation path.

The probe only reads tensors and records their SHA256/shape/dtype at points
where those tensors already exist.  It never runs the Processor, the ViT or the
language model a second time, and when ``enabled`` is false no probe object is
created and the inference path is unchanged.

Rows are appended to one JSONL file.  Multi-Episode runs are supported; the
optional ``episode_ids`` filter selects Habitat Episode IDs (for example
``("316",)``) and ``max_step`` bounds the recorded step range inclusively.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from lightnav.inference.token_diagnostics import token_ids_sha256


def _jsonable(value: Any) -> Any:
    """Best-effort JSON conversion without importing torch or changing tensors."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:  # noqa: BLE001 - diagnostic field, never fail the run
            pass
    return str(value)


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _numpy_digest(value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    if array.dtype == np.object_:
        payload = repr(array.tolist()).encode("utf-8")
    else:
        payload = np.ascontiguousarray(array).tobytes()
    return {
        "sha256": _sha256_bytes(payload),
        "shape": [int(dim) for dim in array.shape],
        "dtype": str(array.dtype),
    }


def tensor_digest(value: Any) -> dict[str, Any] | None:
    """SHA256/shape/dtype of an already-computed tensor or array.

    Torch tensors are detached, moved to CPU and made contiguous before hashing;
    the source tensor is never mutated.  No model operation is performed.
    """
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "dtype"):
        try:
            import torch

            tensor = value.detach()
            if tensor.is_cuda:
                tensor = tensor.cpu()
            tensor = tensor.contiguous()
            shape = [int(dim) for dim in tensor.shape]
            dtype = str(tensor.dtype)
            if tensor.dtype == torch.bfloat16:
                payload = tensor.view(torch.uint8).numpy().tobytes()
            else:
                payload = tensor.numpy().tobytes()
            return {
                "sha256": _sha256_bytes(payload),
                "shape": shape,
                "dtype": dtype,
            }
        except Exception:  # noqa: BLE001 - fall back to a generic array view
            try:
                array = np.asarray(value)
            except Exception:  # noqa: BLE001
                return None
            result = _numpy_digest(array)
            result["dtype"] = str(getattr(value, "dtype", result["dtype"]))
            return result
    if isinstance(value, np.ndarray) or isinstance(value, np.generic):
        return _numpy_digest(value)
    return None


def _pose_fields(info: dict[str, Any] | None) -> dict[str, Any]:
    """Return only pose data the env actually supplied; never estimate it."""
    info = info if isinstance(info, dict) else {}
    source = None
    pose = info.get("agent_pose")
    if isinstance(pose, dict) and pose:
        source = "info.agent_pose"
    else:
        pose = info.get("pose") if isinstance(info.get("pose"), dict) else {}
        if pose:
            source = "info.pose"
    if not pose:
        spatial = info.get("spatial_rgbd")
        if isinstance(spatial, dict) and isinstance(spatial.get("agent_pose"), dict):
            pose = spatial["agent_pose"]
            source = "info.spatial_rgbd.agent_pose"
    position = pose.get("position") if isinstance(pose, dict) else None
    rotation = pose.get("rotation") if isinstance(pose, dict) else None
    if position is None:
        position = info.get("agent_position") or info.get("position")
    if rotation is None:
        rotation = info.get("agent_rotation") or info.get("rotation")
    return {
        "position": _jsonable(position),
        "rotation": _jsonable(rotation),
        "pose_source": source,
    }


@dataclass(frozen=True)
class StepDiagnosticsConfig:
    """Configuration for one diagnostic run; disabled by default."""

    enabled: bool = False
    episode_ids: tuple[str, ...] = ()
    max_step: int = 12
    output_path: str | None = None

    def __post_init__(self) -> None:
        if type(self.max_step) is not int or self.max_step < 0:
            raise ValueError("step diagnostics max_step must be a nonnegative integer")
        normalized = tuple(
            str(value) for value in self.episode_ids if str(value).strip()
        )
        object.__setattr__(self, "episode_ids", normalized)
        if self.enabled and not self.output_path:
            raise ValueError("step diagnostics output_path is required when enabled")


class StepProbe:
    """Accumulates one step's already-computed values and writes one JSONL row."""

    def __init__(
        self,
        diagnostics: "StepDiagnostics",
        *,
        episode_id: str,
        scene_id: str | None,
        step: int,
        rgb: Any,
        info: dict[str, Any] | None,
    ) -> None:
        self.diagnostics = diagnostics
        self.row: dict[str, Any] = {
            "run_id": diagnostics.run_id,
            "episode_id": episode_id,
            "scene_id": scene_id,
            "step": int(step),
            "rgb": tensor_digest(rgb),
            **_pose_fields(info),
            "generate_attempts": 0,
            "diagnostic_errors": [],
        }

    def add(self, **fields: Any) -> None:
        self.row.update({key: _jsonable(value) for key, value in fields.items()})

    def record_error(self, stage: str, error: BaseException | str) -> None:
        """Append one diagnostic failure to the row; never raise from this path."""
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        errors = self.row.setdefault("diagnostic_errors", [])
        if isinstance(errors, list):
            errors.append({"stage": str(stage), "error": message})

    def record_sample(self, sample: dict[str, Any]) -> None:
        """Record the exact sample handed to the engine (video segments/prompt)."""
        self.row["generate_attempts"] = int(self.row.get("generate_attempts", 0)) + 1
        human_prompt = next(
            (
                turn.get("value")
                for turn in sample.get("conversations", [])
                if isinstance(turn, dict) and turn.get("from") == "human"
                and isinstance(turn.get("value"), str)
            ),
            None,
        )
        if isinstance(human_prompt, str):
            self.row["prompt_sha256"] = _sha256_bytes(human_prompt.encode("utf-8"))
        segments = []
        for segment in sample.get("video_segments", []):
            if not isinstance(segment, dict):
                continue
            segments.append({
                "video": tensor_digest(segment.get("video")),
                "frame_indices": _jsonable(segment.get("frame_indices")),
                "total_frames": segment.get("total_frames"),
                "pool_spatial": segment.get("pool_spatial"),
                "pool_mode": segment.get("pool_mode"),
            })
        self.row["video_segments"] = segments

    def record_history(self, video: Any, frame_ids: Iterable[int]) -> None:
        self.row["history_frame_ids"] = [int(value) for value in frame_ids]
        self.row["history_video"] = tensor_digest(video)

    def record_processor_visual(
        self, pixel_values: Any, grid: Any = None, *, selection: str | None = None,
    ) -> None:
        self.row["processor_visual"] = tensor_digest(pixel_values)
        self.row["processor_visual_selection"] = selection
        self.row["processor_video_grid_thw"] = _jsonable(
            grid.tolist() if hasattr(grid, "tolist") else grid
        )

    def record_preprocess_threads(
        self, threads: int | None, *, site: str | None = None,
    ) -> None:
        """CPU thread count seen just before the Processor's visual preprocessing."""
        self.row["cpu_threads_before_visual_preprocess"] = _jsonable(threads)
        if site is not None:
            self.row["visual_preprocess_site"] = str(site)

    def record_frame_preprocess_threads(self, threads: int | None) -> None:
        """CPU thread count seen just before the frame -> model tensor conversion."""
        self.row["cpu_threads_before_frame_preprocess"] = _jsonable(threads)

    def record_yolo_threads(
        self, extractor: str, state: dict[str, Any] | None,
    ) -> None:
        """Thread counts before/after/restored around one YOLO predict call."""
        states = self.row.setdefault("yolo_cpu_threads", {})
        if isinstance(states, dict):
            states[str(extractor)] = _jsonable(state)

    def record_vit_input(self, pixel_values: Any, grid: Any = None) -> None:
        self.row["vit_input_visual"] = tensor_digest(pixel_values)
        self.row["vit_input_video_grid_thw"] = _jsonable(
            grid.tolist() if hasattr(grid, "tolist") else grid
        )

    def record_vit_cache(self, stats: dict[str, Any], size: int | None = None) -> None:
        self.row["vit_cache_hits"] = int(stats.get("hit", 0))
        self.row["vit_cache_misses"] = int(stats.get("miss", 0))
        if size is not None:
            self.row["vit_cache_size"] = int(size)

    def record_vllm(
        self,
        prompt_ids: Iterable[int],
        video_embeds: Any,
        video_grid_thw: Any = None,
    ) -> None:
        ids = [int(value) for value in prompt_ids]
        self.row["final_token_count"] = len(ids)
        self.row["final_token_ids_sha256"] = token_ids_sha256(ids)
        self.row["vllm_video_embeds"] = tensor_digest(video_embeds)
        self.row["vllm_video_grid_thw"] = _jsonable(
            video_grid_thw.tolist()
            if hasattr(video_grid_thw, "tolist") else video_grid_thw
        )

    def finish(
        self,
        *,
        raw_text: str | None,
        action: Any,
        error: str | None = None,
        decoded: dict[str, Any] | None = None,
    ) -> None:
        self.row["raw_output"] = raw_text
        self.row["decoded_action"] = _jsonable(action)
        self.row["error"] = error
        if decoded:
            self.row.update({key: _jsonable(value) for key, value in decoded.items()})
        self.diagnostics.write(self.row)


class StepDiagnostics:
    """Append-only JSONL recorder with an Episode/step filter."""

    def __init__(self, config: StepDiagnosticsConfig) -> None:
        if not isinstance(config, StepDiagnosticsConfig):
            raise TypeError("config must be StepDiagnosticsConfig")
        self.config = config
        self.run_id = uuid.uuid4().hex
        self.path = Path(config.output_path).expanduser() if config.output_path else None
        self._episode_ids = frozenset(config.episode_ids)
        self.rows_written = 0

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and self.path is not None)

    def should_record(self, episode_id: str | None, step: int) -> bool:
        if not self.enabled or episode_id is None:
            return False
        if type(step) is not int or step < 0 or step > self.config.max_step:
            return False
        return not self._episode_ids or str(episode_id) in self._episode_ids

    def begin(
        self,
        *,
        episode_id: str | None,
        scene_id: str | None,
        step: int,
        rgb: Any,
        info: dict[str, Any] | None,
    ) -> StepProbe | None:
        if not self.should_record(episode_id, step):
            return None
        return StepProbe(
            self,
            episode_id=str(episode_id),
            scene_id=scene_id,
            step=step,
            rgb=rgb,
            info=info,
        )

    def record_error(
        self, *, episode_id: str | None, scene_id: str | None, step: int,
        stage: str, error: BaseException | str,
    ) -> None:
        """Write a minimal error row when no per-step probe row can be produced."""
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        self.write({
            "run_id": self.run_id,
            "episode_id": episode_id,
            "scene_id": scene_id,
            "step": int(step),
            "diagnostic_only": True,
            "diagnostic_errors": [{"stage": str(stage), "error": message}],
        })

    def write(self, row: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except Exception as exc:  # noqa: BLE001 - never lose the error itself
            fallback = {
                "run_id": self.run_id,
                "episode_id": row.get("episode_id"),
                "scene_id": row.get("scene_id"),
                "step": row.get("step"),
                "diagnostic_only": True,
                "diagnostic_errors": [
                    *list(row.get("diagnostic_errors", []) or []),
                    {
                        "stage": "serialize_row",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                ],
            }
            payload = json.dumps(fallback, ensure_ascii=False, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(payload + "\n")
            stream.flush()
        self.rows_written += 1


__all__ = [
    "StepDiagnostics",
    "StepDiagnosticsConfig",
    "StepProbe",
    "tensor_digest",
]
