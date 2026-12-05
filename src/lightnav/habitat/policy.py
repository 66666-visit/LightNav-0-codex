"""VLN-CE velocity policy: model trajectory tokens -> Habitat ``velocity_control`` actions.

On every ``act`` the latest RGB frame is pushed into the frame buffer, one
inference step is run with the VLN-CE trajectory prompt, the emitted token(s)
are decoded to ``(H, 3)`` robot-local waypoints ``[forward_m, lateral_m,
yaw_rad]`` and the first velocity-relevant waypoint is mapped to a normalized
``velocity_control`` action dict.

A decode failure (no trajectory token, out-of-range id, wrong RVQ level count)
falls back to a zero-velocity command. Habitat's ``velocity_control`` treats a
command below its minimum speeds as a stop, so that fallback ends the episode.
"""

from __future__ import annotations

import json
import logging
import random
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from lightnav.inference.samples import build_vln_traj_sample
from lightnav.inference.step_diagnostics import StepDiagnostics
from lightnav.inference.torch_threads import current_cpu_threads
from lightnav.instruction_enhancement import (
    INSTRUCTION_ENHANCEMENT_MODES,
    InstructionEnhancementResult,
    enhance_instruction,
    make_tokenizer_counter,
    select_e3_spatial_constraint,
)
from lightnav.tracking import TrackingAgent
from lightnav.velocity import first_waypoint_to_velocity_cmd
from lightnav.vln_utils import parse_rvq_action_tokens, parse_traj_token

if TYPE_CHECKING:
    from lightnav.memory.manager import MemoryManager

logger = logging.getLogger(__name__)


@contextmanager
def _preserve_global_rng():
    """Keep a shadow extractor from changing baseline sampling state."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        import torch
    except ImportError:
        torch = None
    torch_state = torch.get_rng_state() if torch is not None else None
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch is not None and torch.cuda.is_available() else None
    )
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if torch is not None:
            torch.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)


def extract_instruction(obs: dict[str, Any] | None) -> str:
    """Return the instruction text of an observation (``str`` or ``{"text": str}``), else ``""``."""
    if obs is None:
        return ""
    instruction_raw = obs.get("instruction", None)
    if instruction_raw is None:
        return ""
    if isinstance(instruction_raw, dict):
        return instruction_raw.get("text", "")
    return str(instruction_raw)


def select_action_waypoint(waypoints: np.ndarray, atol: float = 1e-6) -> tuple[int, np.ndarray]:
    """Return the first waypoint that can drive unicycle velocity, skipping leading origin rows."""
    for idx, waypoint in enumerate(waypoints):
        forward_or_yaw = np.asarray([waypoint[0], waypoint[2]], dtype=np.float32)
        if np.any(np.abs(forward_or_yaw) > atol):
            return idx, waypoint
    return 0, waypoints[0]


_select_action_waypoint = select_action_waypoint  # historical private name


class TrajVocabVLNCEPolicy:
    """Habitat VLN-CE policy composed over ``TrackingAgent``.

    Exactly one of ``centroids`` (flat ``<traj_k>`` vocabulary, ``(K, H, 3)``
    array or ``.npy`` path) or ``rvq_bundle`` (``<act_l*>`` RVQ decoding) must be
    given, and it must agree with the checkpoint's ``action_method`` when the
    engine exposes one.

    ``dt``, ``lin_vel_range`` (m/s) and ``ang_vel_range`` (deg/s) are the
    environment's ``velocity_control`` settings, reported by the Habitat server
    in ``info`` on reset.
    """

    def __init__(
        self,
        engine: Any,
        centroids: np.ndarray | str | Path | None = None,
        *,
        dt: float,
        lin_vel_range: tuple[float, float],
        ang_vel_range: tuple[float, float],
        num_history_frames: int = 64,
        rvq_bundle: Any = None,
        memory_enabled: bool = False,
        memory_manager: MemoryManager | None = None,
        memory_verbose: bool = False,
        memory_prompt_mode: str = "legacy",
        step_diagnostics: StepDiagnostics | None = None,
        instruction_enhancement_mode: str = "off",
    ) -> None:
        if instruction_enhancement_mode not in INSTRUCTION_ENHANCEMENT_MODES:
            raise ValueError(
                "instruction_enhancement_mode must be one of "
                f"{INSTRUCTION_ENHANCEMENT_MODES}, got {instruction_enhancement_mode!r}"
            )
        if (centroids is None) == (rvq_bundle is None):
            raise ValueError("pass exactly one of `centroids` (flat) or `rvq_bundle` (rvq).")
        self.method: str = "rvq" if rvq_bundle is not None else "flat"

        centroids_arr: np.ndarray | None = None
        if self.method == "flat":
            if isinstance(centroids, (str, Path)):
                arr = np.load(Path(centroids))
            else:
                arr = np.asarray(centroids)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"centroids must have shape (K, H, 3), got {arr.shape}")
            if arr.shape[0] < 2 or arr.shape[1] < 1:
                raise ValueError(
                    f"centroids must have K>=2 and H>=1, got K={arr.shape[0]}, H={arr.shape[1]}"
                )
            centroids_arr = np.ascontiguousarray(arr, dtype=np.float32)

        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        # The sample builder swaps in the RVQ output sentence when the checkpoint's
        # action_method is "rvq", so the decoder must agree with it.
        bundle_method = getattr(getattr(engine, "bundle", None), "action_method", None)
        if bundle_method is not None and (bundle_method == "rvq") != (self.method == "rvq"):
            given = "an RVQ bundle" if self.method == "rvq" else "flat centroids"
            raise ValueError(
                f"checkpoint action_tokenizer method is {bundle_method!r} but the policy was "
                f"given {given}; pass --action_tokenizer_bundle for rvq checkpoints or "
                f"--traj_vocab_path for flat ones."
            )

        self.engine = engine
        self.dt: float = float(dt)
        self.lin_vel_range: tuple[float, float] = (float(lin_vel_range[0]), float(lin_vel_range[1]))
        self.ang_vel_range: tuple[float, float] = (float(ang_vel_range[0]), float(ang_vel_range[1]))
        self.num_history_frames: int = int(num_history_frames)

        self.agent = TrackingAgent(
            engine,
            centroids=centroids_arr,
            num_history_frames=self.num_history_frames,
            rvq_bundle=rvq_bundle,
        )
        self.centroids: np.ndarray | None = self.agent.centroids
        self.rvq = self.agent.rvq
        self.K: int | None = self.agent.K
        self.H: int = self.agent.H
        self.instruction: str = ""
        self.instruction_enhancement_mode: str = instruction_enhancement_mode
        self._prompt_guidance: str = ""
        self._instruction_enhancement: InstructionEnhancementResult | None = None
        self._episode_enhancement_snapshot: InstructionEnhancementResult | None = None
        self._instruction_enhancement_calls: int = 0
        self._guidance_budget_fallback_steps: list[int] = []
        self._guidance_inference_steps: int = 0

        self.memory_enabled = bool(memory_enabled)
        self.memory_verbose = bool(memory_verbose)
        if self.memory_enabled:
            if memory_manager is None:
                from lightnav.memory.manager import MemoryManager

                memory_manager = MemoryManager(prompt_mode=memory_prompt_mode)
            # An injected manager is authoritative: its plan was validated when
            # it was constructed, and the runner passes the same mode to both.
            self.memory_manager = memory_manager
        else:
            if memory_prompt_mode != "legacy":
                raise ValueError("memory prompt modes require memory_enabled")
            self.memory_manager = None
        self.adaptive_l3_runner = None
        adaptive_config = getattr(
            self.memory_manager, "adaptive_l3_query_config", None,
        )
        if self.memory_manager is not None and getattr(adaptive_config, "enabled", False):
            from lightnav.memory.adaptive_l3_query import (
                AdaptiveL3QueryRunner,
                LocalLightNavQueryController,
            )

            manager = self.memory_manager
            config = adaptive_config
            controller = LocalLightNavQueryController(
                engine,
                self._adaptive_controller_video,
                max_new_tokens=config.controller_max_new_tokens,
                max_query_chars=config.max_query_chars,
            )
            self.adaptive_l3_runner = AdaptiveL3QueryRunner(
                config=config,
                controller=controller,
                encoder=manager.clip_encoder,
                top_k=manager.spatial_l3_config.clip_top_k,
                min_similarity=manager.spatial_l3_config.clip_min_similarity,
            )
            manager.set_adaptive_l3_runner(self.adaptive_l3_runner)
        self._memory_episode_index = -1
        self._memory_episode_open = False
        self._memory_step = 0
        self._last_executed_action: dict | None = None
        self._last_prediction: str | None = None
        self.last_memory_diagnostic: dict[str, Any] | None = None
        self.last_model_inference_ms: float | None = None
        self.last_prompt_chars: int | None = None
        self.last_prompt_text: str | None = None
        self.last_memory_text: str = ""

        self._step_diagnostics = step_diagnostics
        self._diagnostic_episode_id: str | None = None
        self._diagnostic_scene_id: str | None = None
        self._diagnostic_step = 0
        self._active_step_probe = None

        self._last_cluster_id: int | None = None
        self._last_rvq_codes: list[int] | None = None
        self._last_waypoints: np.ndarray | None = None
        self._last_action_waypoint_index: int | None = None
        self._last_action_waypoint: np.ndarray | None = None
        self._last_raw_text: str = ""

    def _clear_last(self) -> None:
        self._last_cluster_id = None
        self._last_rvq_codes = None
        self._last_waypoints = None
        self._last_action_waypoint_index = None
        self._last_action_waypoint = None
        self._last_raw_text = ""

    def _adaptive_controller_video(self) -> tuple[object, list[int]]:
        """Expose the exact current video buffer to the local controller."""
        return self.agent._get_video_tensor(), list(self.agent._history_frame_ids)

    def _apply_adaptive_l3_context(
        self, *, context: Any, step: int, instruction: str, l1_status: str,
        agent_pose: Any, budget: int,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Run the adaptive sidecar around one already-built L1 context."""
        manager = self.memory_manager
        config = getattr(manager, "adaptive_l3_query_config", None)
        if manager is None or not getattr(config, "enabled", False):
            return context, None
        combined = manager.build_adaptive_l3_context(
            step=step, instruction=instruction, l1_context=context,
            l1_status=l1_status, agent_pose=agent_pose, max_chars=budget,
        )
        return combined, dict(manager.last_adaptive_l3_diagnostic)

    @property
    def prompt_guidance(self) -> str:
        """Cached P2 suffix guidance for the current episode (empty when off/fallback)."""
        return self._prompt_guidance

    @property
    def instruction_enhancement_info(self) -> dict[str, Any] | None:
        """Episode-level enhancement metadata, or None when no episode is active."""
        if self._instruction_enhancement is None:
            return None
        return self._instruction_enhancement.to_dict()

    def _build_episode_guidance(self, instruction: str) -> None:
        """Compute and cache P2 suffix guidance once per episode."""
        self._guidance_budget_fallback_steps = []
        self._guidance_inference_steps = 0
        if self.instruction_enhancement_mode == "off":
            self._prompt_guidance = ""
            self._instruction_enhancement = None
            return
        tokenizer = getattr(getattr(self.engine, "bundle", None), "tokenizer", None)
        if tokenizer is None:
            tokenizer = getattr(
                getattr(getattr(self.engine, "bundle", None), "data_processor", None),
                "tokenizer",
                None,
            )
        token_counter = make_tokenizer_counter(tokenizer)
        result = enhance_instruction(
            instruction,
            self.instruction_enhancement_mode,
            token_counter=token_counter,
        )
        self._instruction_enhancement_calls += 1
        self._instruction_enhancement = result
        self._episode_enhancement_snapshot = result
        self._prompt_guidance = result.guidance

    def build_episode_enhancement_diagnostic(
        self,
        *,
        episode_id: str,
        habitat_episode_id: str,
        scene_id: str,
        rollout_idx: int = 0,
    ) -> dict[str, Any] | None:
        """Return a flat, JSON-serializable episode-level prompt enhancement record."""
        if self.instruction_enhancement_mode == "off":
            return None
        enh = self._instruction_enhancement or self._episode_enhancement_snapshot
        gate = enh.selective_gate if enh is not None else None
        if gate is not None:
            e3_candidate = gate.e3_candidate_guidance
            candidate_tokens = gate.e3_candidate_tokens
            selected_constraint = (
                dict(gate.selected_spatial_constraint)
                if gate.selected_spatial_constraint is not None
                else None
            )
            clause_index = gate.clause_index
            role = gate.role
            kind = gate.kind
            gate_checks = dict(gate.gate_checks)
            rejection_reasons = list(gate.rejection_reasons)
        else:
            selected_constraint = (
                select_e3_spatial_constraint(enh.structure)
                if enh is not None and self.instruction_enhancement_mode == "adaptive_spatial"
                else None
            )
            e3_candidate = (
                enh.guidance
                if enh is not None and self.instruction_enhancement_mode == "adaptive_spatial"
                else None
            )
            candidate_tokens = (
                enh.guidance_tokens
                if enh is not None and self.instruction_enhancement_mode == "adaptive_spatial"
                else (enh.guidance_tokens if enh is not None else 0)
            )
            clause_index = (
                int(selected_constraint["clause_index"])
                if selected_constraint is not None
                and selected_constraint.get("clause_index") is not None
                else None
            )
            role = (
                str(selected_constraint["role"])
                if selected_constraint is not None
                and selected_constraint.get("role") is not None
                else None
            )
            kind = (
                str(selected_constraint["kind"])
                if selected_constraint is not None
                and selected_constraint.get("kind") is not None
                else None
            )
            gate_checks = {}
            rejection_reasons = (
                [enh.fallback_reason]
                if enh is not None and enh.fallback_reason
                else []
            )
        adopted = enh.guidance if enh is not None else ""
        return {
            "episode_id": episode_id,
            "habitat_episode_id": habitat_episode_id,
            "scene_id": scene_id,
            "rollout_idx": rollout_idx,
            "mode": self.instruction_enhancement_mode,
            "original_instruction": enh.original_instruction if enh is not None else self.instruction,
            "e3_candidate_guidance": e3_candidate,
            "adopted_guidance": adopted,
            "accepted": bool(adopted),
            "triggered_rules": list(enh.triggered_rules) if enh is not None else [],
            "fallback_reason": enh.fallback_reason if enh is not None else None,
            "selected_spatial_constraint": selected_constraint,
            "clause_index": clause_index,
            "role": role,
            "kind": kind,
            "gate_checks": gate_checks,
            "rejection_reasons": rejection_reasons,
            "guidance_tokens": enh.guidance_tokens if enh is not None else 0,
            "candidate_guidance_tokens": candidate_tokens,
            "token_count_source": enh.token_count_source if enh is not None else "unknown",
            "guard_passed": enh.guard_passed if enh is not None else True,
            "runtime_budget_fallback_any": bool(self._guidance_budget_fallback_steps),
            "runtime_budget_fallback_count": len(self._guidance_budget_fallback_steps),
            "runtime_budget_fallback_steps": list(self._guidance_budget_fallback_steps),
            "episode_inference_steps": self._guidance_inference_steps,
        }

    def reset(self, obs: dict[str, Any] | None = None, *,
              memory_episode_id: str | None = None,
              memory_scene_id: str | None = None,
              memory_rollout_idx: int = 0) -> None:
        """Reset the frame buffer and seed the instruction from ``obs`` if given."""
        self.close_episode()
        self.instruction = extract_instruction(obs) if obs is not None else ""
        self.agent.reset(self.instruction)
        self._build_episode_guidance(self.instruction)
        self._clear_last()
        if self.memory_manager is not None:
            self._memory_episode_index += 1
            reset_kwargs = {
                "episode_id": memory_episode_id or f"policy_episode_{self._memory_episode_index}",
                "instruction": self.instruction,
            }
            if memory_scene_id is not None:
                reset_kwargs.update(scene_id=memory_scene_id, rollout_idx=memory_rollout_idx)
            self.memory_manager.reset_episode(**reset_kwargs)
            self._memory_episode_open = True
            self._memory_step = 0
            self._last_executed_action = None
            self._last_prediction = None

    def close_episode(self, *, outcome: str | None = None) -> None:
        """Release the explicit memory of the current episode, if enabled."""
        self.last_memory_diagnostic = None
        self.last_model_inference_ms = None
        self.last_prompt_chars = None
        self.last_prompt_text = None
        self.last_memory_text = ""
        self._prompt_guidance = ""
        self._instruction_enhancement = None
        self._episode_enhancement_snapshot = None
        self._guidance_budget_fallback_steps = []
        self._guidance_inference_steps = 0
        if self._memory_episode_open:
            if outcome is None:
                self.memory_manager.close_episode()
            else:
                self.memory_manager.close_episode(outcome=outcome)
            self._memory_episode_open = False
            self._last_executed_action = None
            self._last_prediction = None

    def set_diagnostic_episode(
        self, habitat_episode_id: str | None, scene_id: str | None = None,
    ) -> None:
        """Bind the next Episode's Habitat identity for opt-in step diagnostics."""
        if self._step_diagnostics is None:
            return
        self._diagnostic_episode_id = (
            None if habitat_episode_id is None else str(habitat_episode_id)
        )
        self._diagnostic_scene_id = None if scene_id is None else str(scene_id)
        self._diagnostic_step = 0

    def _record_diagnostic_error(
        self, stage: str, error: BaseException | str, *,
        episode_id: str | None = None, scene_id: str | None = None,
        step: int | None = None,
    ) -> None:
        """Fallback minimal JSONL row when no per-step probe row can be written."""
        recorder = self._step_diagnostics
        if recorder is None:
            return
        try:
            recorder.record_error(
                episode_id=episode_id if episode_id is not None else self._diagnostic_episode_id,
                scene_id=scene_id if scene_id is not None else self._diagnostic_scene_id,
                step=max(0, step if step is not None else self._diagnostic_step - 1),
                stage=stage,
                error=error,
            )
        except Exception as write_exc:  # noqa: BLE001 - diagnostics must never break act
            logger.warning(
                "step diagnostics could not record %s error: %s", stage, write_exc,
            )

    def _begin_step_probe(
        self, obs: dict[str, Any], info: dict[str, Any] | None,
    ):
        """Start one probe; returns None when diagnostics are off or filtered."""
        if self._step_diagnostics is None:
            return None
        step = self._diagnostic_step
        self._diagnostic_step += 1
        try:
            probe = self._step_diagnostics.begin(
                episode_id=self._diagnostic_episode_id,
                scene_id=self._diagnostic_scene_id,
                step=step,
                rgb=obs.get("rgb"),
                info=info,
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break act()
            probe = None
            self._record_diagnostic_error(
                "begin", exc,
                episode_id=self._diagnostic_episode_id,
                scene_id=self._diagnostic_scene_id,
                step=step,
            )
        self._active_step_probe = probe
        if hasattr(self.engine, "_step_probe"):
            self.engine._step_probe = probe
        return probe

    def _record_step_history(self) -> None:
        """Record the exact frame buffer the sample builder will consume."""
        probe = self._active_step_probe
        if probe is None:
            return
        try:
            probe.record_history(
                self.agent._get_video_tensor(),
                list(self.agent._history_frame_ids),
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break act()
            try:
                probe.record_error("record_history", exc)
            except Exception:  # noqa: BLE001
                self._record_diagnostic_error("record_history", exc)
            return

    def _record_probe_field(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Invoke one read-only probe recorder; diagnostics never break act()."""
        probe = self._active_step_probe
        if probe is None:
            return
        try:
            getattr(probe, method)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break act()
            try:
                probe.record_error(method, exc)
            except Exception:  # noqa: BLE001
                self._record_diagnostic_error(method, exc)

    def _record_yolo_threads(self, probe) -> None:
        """Record the thread counts around this step's YOLO calls, if any ran."""
        manager = self.memory_manager
        if manager is None:
            return
        step = probe.row.get("step")
        extractors = (
            ("detect", getattr(manager, "extractor", None)),
            ("segment", getattr(manager, "spatial_extractor", None)),
        )
        for name, extractor in extractors:
            if extractor is None or getattr(extractor, "last_attempt_step", None) != step:
                continue
            state = getattr(extractor, "last_thread_state", None)
            if state is None:
                continue
            payload = state.as_dict() if hasattr(state, "as_dict") else state
            try:
                probe.record_yolo_threads(name, payload)
            except Exception as exc:  # noqa: BLE001 - diagnostics must never break act()
                try:
                    probe.record_error("record_yolo_threads", exc)
                except Exception:  # noqa: BLE001
                    self._record_diagnostic_error("record_yolo_threads", exc)

    def _finish_step_probe(
        self, probe, *, raw_text: str | None, action: Any, error: str | None,
    ) -> None:
        self._active_step_probe = None
        if hasattr(self.engine, "_step_probe"):
            self.engine._step_probe = None
        if probe is None:
            return
        decoded = None
        if error is None:
            try:
                decoded = self.get_info()
            except Exception as exc:  # noqa: BLE001
                decoded = None
                try:
                    probe.record_error("get_info", exc)
                except Exception:  # noqa: BLE001
                    self._record_diagnostic_error("get_info", exc)
        self._record_yolo_threads(probe)
        try:
            probe.finish(
                raw_text=raw_text, action=action, error=error, decoded=decoded,
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break act()
            try:
                probe.record_error("finish", exc)
                probe.diagnostics.write(probe.row)
            except Exception as write_exc:  # noqa: BLE001
                self._record_diagnostic_error(
                    "finish", write_exc,
                    episode_id=probe.row.get("episode_id"),
                    scene_id=probe.row.get("scene_id"),
                    step=probe.row.get("step"),
                )

    def observe(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> None:
        """Push the RGB frame into the history buffer without running inference."""
        self.agent.observe(obs["rgb"])

    def stop_action(self) -> dict:
        """The explicit STOP: a zero velocity_control command (sets ``is_stop_called``)."""
        self.last_memory_diagnostic = None
        self.last_model_inference_ms = None
        self.last_prompt_chars = None
        self.last_prompt_text = None
        self.last_memory_text = ""
        self._prompt_guidance = ""
        self._instruction_enhancement = None
        action = first_waypoint_to_velocity_cmd(
            np.zeros(3, dtype=np.float32), self.dt, self.lin_vel_range, self.ang_vel_range
        )
        if self._memory_episode_open:
            self.memory_manager.record_action(action, prediction=None)
            self._last_executed_action = action
        return action

    def _generate_with_v4_memory(
        self, obs: dict[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Build one unchanged LightNav sample, then selectively add V4 facts."""
        from lightnav.memory.memory_context_builder import (
            audit_prompt_injection,
            build_context_text,
            inject_memory_context,
        )
        from lightnav.memory.schemas import ObservationPacket

        manager = self.memory_manager
        step = self._memory_step
        events = manager.observe(ObservationPacket(
            step_id=step, rgb=obs["rgb"], instruction=self.instruction,
            last_action=self._last_executed_action, prediction=self._last_prediction,
        ))
        self._memory_step += 1
        # TrackingAgent assigns this ID to the RGB just observed. Keeping the
        # explicit mapping matters when policy.observe() preloaded other frames.
        manager.record_v4_frame_id(step, self.agent._history_frame_ids[-1])
        base_sample = build_vln_traj_sample(
            self.agent._get_video_tensor(), self.agent.instruction,
            list(self.agent._history_frame_ids), self.engine.bundle,
            prompt_guidance=self._prompt_guidance,
        )
        visible_frame_ids = tuple(
            int(frame_id)
            for segment in base_sample["video_segments"]
            for frame_id in (segment.get("frame_indices") or ())
        )
        context = manager.get_context(visible_frame_ids=visible_frame_ids)
        budget = min(manager.v4_config.prompt_max_chars, manager.max_context_chars)
        base_prompt = next(
            turn["value"] for turn in base_sample["conversations"]
            if turn.get("from") == "human"
        )
        base_hash = sha256(base_prompt.encode("utf-8")).hexdigest()
        excluded: set[str] = set()
        overflow_drops: list[dict[str, Any]] = []
        fallback_reason: str | None = None
        prompt_audit: dict[str, Any] | None = None
        memory_text = ""
        accepted_records: list[dict[str, Any]] = []
        sample = base_sample
        started = perf_counter()
        while True:
            if context is not None:
                try:
                    augmented = inject_memory_context(base_sample, context, max_chars=budget)
                    prompt_audit = audit_prompt_injection(
                        base_sample, augmented, context, max_chars=budget,
                    )
                    memory_text = build_context_text(context, max_chars=budget)
                    if not memory_text:
                        raise ValueError("V4 formatter returned no prompt-safe text")
                    accepted_records = []
                    for item in context.layer_items:
                        line = item.metadata.get("serialized_text")
                        if not isinstance(line, str) or line not in memory_text:
                            raise ValueError("V4 evidence text did not match the injected block")
                        accepted_records.append({
                            "evidence_ids": list(item.metadata["evidence_ids"]),
                            "text": line,
                        })
                    sample = {
                        **augmented,
                        "_rgm_trace": {
                            "episode_id": manager.working.state.episode_id,
                            "scene_id": manager.v3_scene_id,
                            "rollout_idx": manager.v3_rollout_idx,
                            "memory_backend": "rgm_v4",
                            "memory_use_mode": manager.last_v4_diagnostic["memory_use_mode"],
                            "step_id": step,
                            "original_instruction": self.instruction,
                            "memory_text": memory_text,
                            "accepted_records": accepted_records,
                            "original_prompt_sha256": prompt_audit["base_sha256"],
                            "injected_prompt_sha256": prompt_audit["augmented_sha256"],
                            "injected_memory_chars": len(memory_text),
                            "dropped_candidates": [
                                *manager.last_v4_diagnostic["dropped_candidates"],
                                *overflow_drops,
                            ],
                            "evidence_provenance": [
                                source for item in context.layer_items
                                for source in item.metadata["provenance"]
                            ],
                            "_v4_base_sample": base_sample,
                        },
                    }
                except ValueError as exc:
                    fallback_reason = f"prompt_contract: {exc}"
                    manager.v4_utilization.discard_uninjected_selection()
                    context = None
                    sample = base_sample
                    prompt_audit = None
                    memory_text = ""
                    accepted_records = []
            try:
                text, _ = self.engine.generate(sample)
                break
            except ValueError as exc:
                if context is None or "processor input length" not in str(exc):
                    raise
                # Drop the longest complete item, then let the formatter try a
                # later candidate. Never truncate instruction or visual tokens.
                victim = max(
                    context.layer_items,
                    key=lambda item: len(item.metadata["serialized_text"]),
                )
                victim_ids = tuple(victim.metadata["evidence_ids"])
                excluded.update(victim_ids)
                overflow_drops.append({
                    "memory_id": victim.metadata["memory_id"],
                    "evidence_ids": list(victim_ids),
                    "reason": "processor_token_budget",
                })
                context = manager.reformat_v4_context(frozenset(excluded))
                sample = base_sample
                prompt_audit = None
                memory_text = ""
                accepted_records = []
                if context is None:
                    fallback_reason = "all V4 memory items exceeded the Processor token budget"
        self.last_model_inference_ms = (perf_counter() - started) * 1000.0

        model_input = getattr(self.engine, "last_input_diagnostic", None)
        checked = isinstance(model_input, dict)
        block_visible = bool(
            context is not None and checked
            and model_input.get("memory_text_present_in_final_tokens") is True
        )
        if block_visible and getattr(self.engine, "backend", None) == "vllm_local":
            block_visible = bool(
                model_input.get("memory_text_present_in_vllm_prompt") is True
                and model_input.get("vllm_prompt_matches_final_tokens") is True
            )
        visible_ids = list(model_input.get("model_visible_evidence_ids", [])) if block_visible else []
        active_identity = (manager.working.state.episode_id, manager.v3_rollout_idx)
        historical_visible_ids = []
        for evidence_id in visible_ids:
            record = manager.v3_store.get_evidence(evidence_id)
            if record is not None and (
                (record.episode_id, record.rollout_idx) != active_identity or record.step < step
            ):
                historical_visible_ids.append(evidence_id)
        actual_injection = bool(context is not None and block_visible and visible_ids)
        if actual_injection:
            manager.v4_utilization.confirm_injected_evidence(visible_ids)
        elif context is not None:
            manager.v4_utilization.discard_uninjected_selection()
        v4_diagnostic = dict(manager.last_v4_diagnostic)
        v4_diagnostic.update({
            "prompt_hash_before": base_hash,
            "prompt_hash_after": (
                prompt_audit["augmented_sha256"] if prompt_audit is not None else base_hash
            ),
            "prompt_roundtrip_ok": prompt_audit["roundtrip_ok"] if prompt_audit else True,
            "sample_identity_is_baseline": sample is base_sample,
            "memory_use_mode": (
                manager.last_v4_diagnostic["memory_use_mode"] if context is not None else "NONE"
            ),
            "injected_memory_chars": len(memory_text),
            "injected_memory_tokens": (
                0 if context is None else
                model_input.get("injected_memory_tokens") if checked else None
            ),
            "final_token_ids_sha256": model_input.get("final_token_ids_sha256") if checked else None,
            "vllm_prompt_token_ids_sha256": (
                model_input.get("vllm_prompt_token_ids_sha256") if checked else None
            ),
            "actual_injection": actual_injection if checked or context is None else None,
            "actual_historical_injection": bool(historical_visible_ids)
            if checked or context is None else None,
            "injected_evidence_ids": visible_ids,
            "injected_historical_evidence_ids": historical_visible_ids,
            "dropped_candidates": [*v4_diagnostic["dropped_candidates"], *overflow_drops],
            "processor_length_rejections": len(overflow_drops),
            "prompt_fallback_reason": fallback_reason,
        })
        diagnostic = {
            "episode_id": manager.working.state.episode_id,
            "memory_backend": "rgm_v4",
            "rgm_v4_config": asdict(manager.v4_config),
            "step": step,
            "events_written": len(events),
            "v4_diagnostic": v4_diagnostic,
            "model_input_diagnostic": dict(model_input) if checked else None,
        }
        return text, sample, diagnostic

    def _generate_with_local_graph_memory(
        self, obs: dict[str, Any], info: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Translate current and one-hop graph evidence into a compact VLN context."""
        from lightnav.memory.memory_context_builder import (
            audit_prompt_injection,
            build_context_text,
            inject_memory_context,
        )
        from lightnav.memory.schemas import MemoryContext, ObservationPacket

        manager = self.memory_manager
        step = self._memory_step
        events = manager.observe(ObservationPacket(
            step_id=step, rgb=obs["rgb"], instruction=self.instruction,
            last_action=self._last_executed_action, prediction=self._last_prediction,
        ))
        self._memory_step += 1
        spatial_mode = manager.spatial_l3_config.mode
        spatial_diagnostic = None
        spatial_context = None
        spatial_fallback_reason = None
        l1_status: str | None = None
        l3_query_diagnostic: dict[str, Any] = {}
        if spatial_mode != "off":
            with _preserve_global_rng() if spatial_mode in {
                "shadow", "on_demand", "geometry_on_demand",
            } else nullcontext():
                try:
                    spatial_diagnostic = manager.observe_spatial(obs, info, events, step=step)
                    # ``inject`` keeps the original L3-replaces-L1 ablation and
                    # ``shadow`` needs the candidate count for diagnostics.  The
                    # new ``on_demand`` mode must not read L3 before L1.
                    if spatial_mode in {"shadow", "inject"}:
                        spatial_context = manager.get_spatial_context(step=step)
                except Exception as exc:  # noqa: BLE001
                    # Shadow must remain observational even if the L3 sidecar
                    # fails unexpectedly. Injection falls back to Local Graph.
                    spatial_fallback_reason = f"spatial_candidate: {exc}"
                    spatial_diagnostic = {
                        "mode": spatial_mode, "step": step,
                        "rejection_reason": f"{type(exc).__name__}: {exc}",
                    }
            spatial_diagnostic["candidate_count"] = (
                len(spatial_context.layer_items) if spatial_context is not None else 0
            )
        base_sample = build_vln_traj_sample(
            self.agent._get_video_tensor(), self.agent.instruction,
            list(self.agent._history_frame_ids), self.engine.bundle,
            prompt_guidance=self._prompt_guidance,
        )
        budget = min(manager.local_graph_config.prompt_max_chars, manager.max_context_chars)
        context_source = "local_graph"
        if spatial_mode == "inject" and spatial_context is not None:
            context = spatial_context
            context_source = "spatial_l3"
        else:
            if spatial_mode == "inject" and spatial_fallback_reason is None:
                spatial_fallback_reason = "no_trusted_spatial_candidate"
            context = manager.get_local_graph_context(
                step=step, rgb_width=int(obs["rgb"].shape[1]), events=events,
            )
            l1_status = manager.last_local_graph_status
            # L1 Original is primary: only an explicit empty L1 candidate set
            # (or an L1 card fully dropped by its own budget) can reach L3.
            if context is None and spatial_mode in {
                "on_demand", "geometry_on_demand",
            }:
                geometry_on_demand = spatial_mode == "geometry_on_demand"
                if geometry_on_demand:
                    context = manager.get_geometry_on_demand_context(
                        step=step, instruction=self.instruction,
                        l1_status=l1_status or "no_candidates",
                        max_chars=budget,
                    )
                else:
                    pose = (
                        manager.last_spatial_frame.agent_pose
                        if manager.last_spatial_frame is not None else None
                    )
                    context = manager.get_on_demand_l3_context(
                        step=step, instruction=self.instruction, agent_pose=pose,
                        l1_status=l1_status or "no_candidates",
                        max_chars=budget,
                    )
                l3_query_diagnostic = dict(manager.last_l3_query_diagnostic)
                if context is not None:
                    context_source = (
                        "l3_geometry_on_demand" if geometry_on_demand
                        else "l3_on_demand"
                    )
                    if spatial_diagnostic is not None:
                        spatial_diagnostic["candidate_count"] = len(context.layer_items)
                elif spatial_diagnostic is not None:
                    spatial_diagnostic["candidate_count"] = 0
                    spatial_fallback_reason = (
                        l3_query_diagnostic.get("skipped_reason")
                        or (
                            "no_geometry_on_demand_candidate" if geometry_on_demand
                            else "no_on_demand_l3_match"
                        )
                    )
        adaptive_diagnostic: dict[str, Any] | None = None
        adaptive_retry_used = False
        l1_context_only = None
        l1_only_evidence_ids: tuple[str, ...] = ()
        if getattr(getattr(manager, "adaptive_l3_query_config", None), "enabled", False):
            l1_context_only = context
            l1_only_evidence_ids = tuple(dict.fromkeys(
                ref.event_id for item in (context.layer_items if context else [])
                for ref in item.evidence_refs
            ))
            pose = (
                manager.last_spatial_frame.agent_pose
                if manager.last_spatial_frame is not None else None
            )
            previous_context = context
            with _preserve_global_rng():
                context, adaptive_diagnostic = self._apply_adaptive_l3_context(
                    context=context, step=step, instruction=self.instruction,
                    l1_status=l1_status or "not_attempted", agent_pose=pose,
                    budget=budget,
                )
            if context is not previous_context:
                context_source = (
                    "l1_plus_adaptive_l3"
                    if previous_context is not None else "adaptive_l3"
                )
                if spatial_diagnostic is not None:
                    spatial_diagnostic["candidate_count"] = len(context.layer_items)
        sample = base_sample
        memory_text = ""
        prompt_audit = None
        fallback_reason = None
        length_rejections = 0
        started = perf_counter()
        while True:
            if context is not None:
                try:
                    augmented = inject_memory_context(base_sample, context, max_chars=budget)
                    prompt_audit = audit_prompt_injection(
                        base_sample, augmented, context, max_chars=budget,
                    )
                    memory_text = build_context_text(context, max_chars=budget)
                    accepted = []
                    for item in context.layer_items:
                        line = item.metadata["serialized_text"]
                        if not isinstance(line, str) or line not in memory_text:
                            raise ValueError("local graph line was not injected whole")
                        accepted.append({
                            "evidence_ids": list(item.metadata["evidence_ids"]),
                            "text": line,
                        })
                    if not accepted:
                        raise ValueError("local graph context has no accepted evidence")
                    sample = {
                        **augmented,
                        "_rgm_trace": {
                            "episode_id": manager.working.state.episode_id,
                            "scene_id": manager.v3_scene_id,
                            "rollout_idx": manager.v3_rollout_idx,
                            "memory_backend": "local_graph",
                            "context_source": context_source,
                            "step_id": step,
                            "original_instruction": self.instruction,
                            "memory_text": memory_text,
                            "accepted_records": accepted,
                            "original_prompt_sha256": prompt_audit["base_sha256"],
                            "injected_prompt_sha256": prompt_audit["augmented_sha256"],
                            "injected_memory_chars": len(memory_text),
                            "evidence_provenance": [
                                source for item in context.layer_items
                                for source in item.metadata["provenance"]
                            ],
                            "_base_sample": base_sample,
                        },
                    }
                except (KeyError, ValueError) as exc:
                    fallback_reason = f"prompt_contract: {exc}"
                    if (
                        context_source == "l1_plus_adaptive_l3"
                        and l1_context_only is not None
                        and not adaptive_retry_used
                    ):
                        # The verified L3 block failed the Prompt contract.
                        # Retry the untouched L1 block once, never base_sample.
                        adaptive_retry_used = True
                        context = l1_context_only
                        context_source = "local_graph"
                        if adaptive_diagnostic is not None:
                            adaptive_diagnostic["injected"] = False
                            adaptive_diagnostic["skipped_reason"] = (
                                "prompt_contract_excluded"
                            )
                        sample = base_sample
                        memory_text = ""
                        prompt_audit = None
                        continue
                    if context_source == "local_graph":
                        manager.local_graph_fusion.discard_selection()
                    context = None
                    sample = base_sample
                    memory_text = ""
                    prompt_audit = None
                    if context_source == "spatial_l3":
                        spatial_fallback_reason = fallback_reason
                        context = manager.get_local_graph_context(
                            step=step, rgb_width=int(obs["rgb"].shape[1]), events=events,
                        )
                        context_source = "local_graph"
                        continue
                    if context_source == "l3_on_demand":
                        spatial_fallback_reason = fallback_reason
            try:
                text, _ = self.engine.generate(sample)
                break
            except ValueError as exc:
                if context is None or "processor input length" not in str(exc):
                    raise
                length_rejections += 1
                if (
                    context_source == "l1_plus_adaptive_l3"
                    and l1_context_only is not None
                    and len(context.layer_items) > len(l1_context_only.layer_items)
                ):
                    # Drop only the verified L3 block; retry the L1 card itself.
                    context = l1_context_only
                    context_source = "local_graph"
                    if adaptive_diagnostic is not None:
                        adaptive_diagnostic["injected"] = False
                        adaptive_diagnostic["skipped_reason"] = (
                            "processor_length_excluded"
                        )
                    sample = base_sample
                    memory_text = ""
                    prompt_audit = None
                    continue
                remaining = list(context.layer_items)
                remaining.remove(max(remaining, key=lambda item: len(item.description)))
                if remaining:
                    context = MemoryContext(
                        text=context.text.splitlines()[0] + "\n" + "\n".join(
                            item.description for item in remaining
                        ),
                        layer_items=remaining,
                    )
                else:
                    context = None
                    fallback_reason = "all local graph lines exceeded Processor token budget"
                    if context_source == "spatial_l3":
                        spatial_fallback_reason = fallback_reason
                        context = manager.get_local_graph_context(
                            step=step, rgb_width=int(obs["rgb"].shape[1]), events=events,
                        )
                        context_source = "local_graph"
                    elif context_source == "l3_on_demand":
                        spatial_fallback_reason = fallback_reason
                    else:
                        manager.local_graph_fusion.discard_selection()
                sample = base_sample
                memory_text = ""
                prompt_audit = None
        self.last_model_inference_ms = (perf_counter() - started) * 1000.0
        model_input = getattr(self.engine, "last_input_diagnostic", None)
        checked = isinstance(model_input, dict)
        block_visible = bool(
            context is not None and checked
            and model_input.get("memory_text_present_in_final_tokens") is True
        )
        if block_visible and getattr(self.engine, "backend", None) == "vllm_local":
            block_visible = bool(
                model_input.get("memory_text_present_in_vllm_prompt") is True
                and model_input.get("vllm_prompt_matches_final_tokens") is True
            )
        visible_ids = list(model_input.get("model_visible_evidence_ids", [])) if block_visible else []
        actual_injection = bool(context is not None and visible_ids and block_visible)
        if actual_injection:
            if context_source == "local_graph":
                manager.local_graph_fusion.confirm_injected(visible_ids, step)
            elif context_source == "l1_plus_adaptive_l3":
                l1_visible = [
                    evidence_id for evidence_id in visible_ids
                    if evidence_id in set(l1_only_evidence_ids)
                ]
                if l1_visible:
                    manager.local_graph_fusion.confirm_injected(l1_visible, step)
        elif context is not None and context_source in {
            "local_graph", "l1_plus_adaptive_l3",
        }:
            manager.local_graph_fusion.discard_selection()
        if adaptive_diagnostic is not None:
            adaptive_diagnostic["l1_included"] = bool(
                context is not None
                and context_source in {"local_graph", "l1_plus_adaptive_l3"}
            )
        historical_ids = [
            key for key in visible_ids
            if (
                (record := manager.v3_store.get_evidence(key)) is not None
                and ((record.episode_id, record.rollout_idx)
                     != (manager.working.state.episode_id, manager.v3_rollout_idx)
                     or record.step < step)
            ) or (
                manager.spatial_map is not None
                and (spatial_record := manager.spatial_map.evidence.get(key)) is not None
                and ((spatial_record.episode_id, spatial_record.rollout_idx)
                     != (manager.working.state.episode_id, manager.v3_rollout_idx)
                     or spatial_record.step_id < step)
            )
        ]
        diagnostic = {
            "episode_id": manager.working.state.episode_id,
            "memory_backend": "local_graph",
            "local_graph_config": asdict(manager.local_graph_config),
            "step": step,
            "events_written": len(events),
            "memory_text": memory_text,
            "actual_injection": actual_injection if checked or context is None else None,
            "actual_historical_injection": bool(historical_ids)
            if checked or context is None else None,
            "injected_evidence_ids": visible_ids,
            "injected_historical_evidence_ids": historical_ids,
            "processor_length_rejections": length_rejections,
            "prompt_fallback_reason": fallback_reason,
            "prompt_hash_before": (
                prompt_audit["base_sha256"] if prompt_audit else
                sha256(base_sample["conversations"][0]["value"].encode()).hexdigest()
            ),
            "prompt_hash_after": (
                prompt_audit["augmented_sha256"] if prompt_audit else
                sha256(base_sample["conversations"][0]["value"].encode()).hexdigest()
            ),
            "model_input_diagnostic": dict(model_input) if checked else None,
        }
        if adaptive_diagnostic is not None:
            adaptive_diagnostic["context_source"] = context_source
            adaptive_diagnostic["prompt_verified"] = actual_injection
            diagnostic["adaptive_l3"] = adaptive_diagnostic
        if spatial_diagnostic is not None:
            l3_actual = bool(
                context is not None
                and context_source in {"l3_geometry_on_demand", "l3_on_demand"}
                and actual_injection
            )
            if l3_query_diagnostic:
                l3_query_diagnostic = dict(l3_query_diagnostic)
                l3_query_diagnostic.update({
                    "actual_injection": l3_actual,
                    "actual_injected_evidence_ids": (
                        list(visible_ids) if l3_actual else []
                    ),
                    "prompt_hash_before": diagnostic["prompt_hash_before"],
                    "prompt_hash_after": diagnostic["prompt_hash_after"],
                })
            diagnostic["spatial_l3"] = {
                **spatial_diagnostic,
                "context_source": context_source,
                "fallback_reason": spatial_fallback_reason,
                "shadow_no_spatial_injection": spatial_mode == "shadow",
                "l1_status": l1_status,
                "l3_query": l3_query_diagnostic,
                "actual_injection": l3_actual,
                "actual_injected_evidence_ids": (
                    list(visible_ids) if l3_actual else []
                ),
                "prompt_hash_before": diagnostic["prompt_hash_before"],
                "prompt_hash_after": diagnostic["prompt_hash_after"],
            }
            if spatial_mode in {"on_demand", "geometry_on_demand"}:
                stats = manager.l3_query_stats_summary()
                diagnostic["spatial_l3"]["l3_query_stats"] = stats
                diagnostic["l3_query_stats"] = stats
        return text, sample, diagnostic

    def _generate_with_prompt_mode(
        self, obs: dict[str, Any], info: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Build the selected L1/L3 context and run one unchanged inference step."""
        from lightnav.memory.memory_context_builder import (
            audit_prompt_injection,
            build_context_text,
            inject_memory_context,
        )
        from lightnav.memory.prompt_modes import PROMPT_PROTOCOL_VERSION
        from lightnav.memory.schemas import MemoryContext, ObservationPacket
        from lightnav.memory.token_budget import (
            UNBOUNDED_CHAR_LIMIT,
            MemoryTokenBudget,
            measure_memory_token_budget,
            trim_context_for_overflow,
        )

        manager = self.memory_manager
        plan = manager.plan
        step = self._memory_step
        events = manager.observe(ObservationPacket(
            step_id=step, rgb=obs["rgb"], instruction=self.instruction,
            last_action=self._last_executed_action, prediction=self._last_prediction,
        ))
        self._memory_step += 1
        frame = None
        spatial_diagnostic = None
        spatial_fallback_reason = None
        spatial_mode = manager.spatial_l3_config.mode
        if (
            plan.uses_l3 or spatial_mode in {"on_demand", "geometry_on_demand"}
            or getattr(
                getattr(manager, "adaptive_l3_query_config", None), "enabled", False,
            )
        ):
            with _preserve_global_rng() if spatial_mode in {
                "shadow", "on_demand", "geometry_on_demand",
            } else nullcontext():
                try:
                    spatial_diagnostic = manager.observe_spatial(
                        obs, info, events, step=step,
                    )
                    frame = manager.last_spatial_frame
                except Exception as exc:  # noqa: BLE001
                    spatial_fallback_reason = f"spatial_candidate: {exc}"
                    spatial_diagnostic = {
                        "mode": spatial_mode, "step": step,
                        "rejection_reason": f"{type(exc).__name__}: {exc}",
                    }
        active_guidance = self._prompt_guidance
        guidance_budget_fallback = False
        base_sample = build_vln_traj_sample(
            self.agent._get_video_tensor(), self.agent.instruction,
            list(self.agent._history_frame_ids), self.engine.bundle,
            prompt_guidance=active_guidance,
        )
        token_budget_measurement = measure_memory_token_budget(self.engine, base_sample)
        if active_guidance:
            budget_overflow = (
                isinstance(token_budget_measurement, MemoryTokenBudget)
                and (
                    token_budget_measurement.base_prompt_tokens
                    + token_budget_measurement.generation_reserve_tokens
                    + token_budget_measurement.safety_margin_tokens
                    > token_budget_measurement.context_limit_tokens
                )
            )
            processor_overflow = (
                not isinstance(token_budget_measurement, MemoryTokenBudget)
                and "processor input length" in getattr(token_budget_measurement, "reason", "")
            )
            if budget_overflow or processor_overflow:
                # Full prompt (video + original prompt + guidance) exceeded serving context
                # budget: fall back to the unmodified original prompt for this step.
                active_guidance = ""
                guidance_budget_fallback = True
                base_sample = build_vln_traj_sample(
                    self.agent._get_video_tensor(), self.agent.instruction,
                    list(self.agent._history_frame_ids), self.engine.bundle,
                )
                token_budget_measurement = measure_memory_token_budget(self.engine, base_sample)
        token_budget = (
            token_budget_measurement
            if isinstance(token_budget_measurement, MemoryTokenBudget) else None
        )
        budget_failure = (
            None if token_budget is not None else token_budget_measurement
        )
        context_error: str | None = None
        try:
            result = manager.build_prompt_context(
                step=step, instruction=self.instruction, events=events,
                rgb_width=int(obs["rgb"].shape[1]), frame=frame,
                token_budget=token_budget, budget_failure=budget_failure,
            )
        except Exception as exc:  # noqa: BLE001
            # An experimental formatter must never break the frozen action path.
            context_error = f"prompt_context: {type(exc).__name__}: {exc}"
            result = None
            manager.discard_prompt_context()
        base_prompt = next(
            turn["value"] for turn in base_sample["conversations"]
            if turn.get("from") == "human"
        )
        base_hash = sha256(base_prompt.encode("utf-8")).hexdigest()
        if result is not None:
            budget = result.injection_max_chars
            context = result.context
            result_diagnostics = result.diagnostics
        else:
            budget = (
                UNBOUNDED_CHAR_LIMIT if token_budget is not None
                else manager.prompt_budget_chars
            )
            context = None
            result_diagnostics = {
                "mode": plan.mode, "source": None, "layers": {},
                "context_chars": 0, "item_count": 0, "evidence_ids": [],
                "empty_reason": context_error,
                "budget": (
                    token_budget.diagnostics() if token_budget is not None
                    else budget_failure.diagnostics() if budget_failure is not None
                    else {"budget_source": "char_fallback_320"}
                ),
            }
        adaptive_diagnostic: dict[str, Any] | None = None
        adaptive_applied = False
        adaptive_retry_used = False
        l1_context_only = context
        if (
            getattr(getattr(manager, "adaptive_l3_query_config", None), "enabled", False)
            and plan.mode == "l1_original_only"
        ):
            previous_context = context
            with _preserve_global_rng():
                context, adaptive_diagnostic = self._apply_adaptive_l3_context(
                    context=context, step=step, instruction=self.instruction,
                    l1_status=manager.last_local_graph_status,
                    agent_pose=getattr(frame, "agent_pose", None), budget=budget,
                )
            if context is not previous_context:
                adaptive_applied = True
                result_diagnostics = dict(result_diagnostics)
                result_diagnostics["source"] = (
                    "l1_plus_adaptive_l3" if previous_context is not None
                    else "adaptive_l3"
                )
                if adaptive_diagnostic is not None:
                    adaptive_diagnostic["l1_included"] = previous_context is not None
                    result_diagnostics["adaptive_l3"] = adaptive_diagnostic
        sample = base_sample
        memory_text = ""
        prompt_audit = None
        fallback_reason = context_error
        length_rejections = 0
        accepted_records: list[dict[str, Any]] = []
        token_overflow_drops = 0
        memory_tokens_injected: int | None = None
        started = perf_counter()
        while True:
            if context is not None:
                try:
                    augmented = inject_memory_context(base_sample, context, max_chars=budget)
                    prompt_audit = audit_prompt_injection(
                        base_sample, augmented, context, max_chars=budget,
                    )
                    memory_text = build_context_text(context, max_chars=budget)
                    if not memory_text:
                        raise ValueError("prompt-mode formatter returned no safe text")
                    if token_budget is not None:
                        tokenizer = getattr(
                            getattr(self.engine, "bundle", None), "tokenizer", None,
                        )
                        if tokenizer is not None:
                            augmented_human = next(
                                turn["value"] for turn in augmented["conversations"]
                                if turn.get("from") == "human"
                            )
                            delta = (
                                len(tokenizer.encode(
                                    augmented_human, add_special_tokens=False,
                                ))
                                - len(tokenizer.encode(
                                    base_prompt, add_special_tokens=False,
                                ))
                            )
                            if delta > token_budget.available_tokens:
                                if adaptive_applied:
                                    # Keep the original L1 block rather than let a
                                    # generic trim remove one of its lines.
                                    adaptive_applied = False
                                    context = l1_context_only
                                    if adaptive_diagnostic is not None:
                                        adaptive_diagnostic["injected"] = False
                                        adaptive_diagnostic["skipped_reason"] = (
                                            "token_budget_excluded"
                                        )
                                    sample = base_sample
                                    memory_text = ""
                                    prompt_audit = None
                                    accepted_records = []
                                    memory_tokens_injected = None
                                    continue
                                new_context, dropped = trim_context_for_overflow(context)
                                token_overflow_drops += dropped
                                if new_context is None or dropped == 0:
                                    context = None
                                    fallback_reason = (
                                        "token budget overflow: no lower-priority "
                                        "item could be dropped"
                                    )
                                    manager.discard_prompt_context()
                                else:
                                    context = new_context
                                sample = base_sample
                                memory_text = ""
                                prompt_audit = None
                                accepted_records = []
                                memory_tokens_injected = None
                                continue
                            memory_tokens_injected = delta
                    accepted_records = []
                    for item in context.layer_items:
                        line = item.metadata.get("serialized_text")
                        if not isinstance(line, str) or line not in memory_text:
                            raise ValueError("prompt-mode item text was not injected whole")
                        accepted_records.append({
                            "evidence_ids": list(item.metadata.get("evidence_ids", [])),
                            "text": line,
                            "layer_source": item.metadata.get("layer_source"),
                            "layer_contribution": item.metadata.get("layer_contribution"),
                        })
                    sample = {
                        **augmented,
                        "_rgm_trace": {
                            "episode_id": manager.working.state.episode_id,
                            "scene_id": manager.v3_scene_id,
                            "rollout_idx": manager.v3_rollout_idx,
                            "memory_backend": f"l1_l3_prompt:{plan.mode}",
                            "memory_use_mode": plan.mode,
                            "context_source": (
                                result.source if result is not None else "none"
                            ),
                            "step_id": step,
                            "original_instruction": self.instruction,
                            "memory_text": memory_text,
                            "accepted_records": accepted_records,
                            "original_prompt_sha256": prompt_audit["base_sha256"],
                            "injected_prompt_sha256": prompt_audit["augmented_sha256"],
                            "injected_memory_chars": len(memory_text),
                            "evidence_provenance": [
                                source for item in context.layer_items
                                for source in item.metadata.get("provenance", [])
                            ],
                            "_base_sample": base_sample,
                        },
                    }
                except (KeyError, ValueError) as exc:
                    fallback_reason = f"prompt_contract: {exc}"
                    if (
                        adaptive_applied
                        and l1_context_only is not None
                        and not adaptive_retry_used
                    ):
                        adaptive_retry_used = True
                        adaptive_applied = False
                        context = l1_context_only
                        if adaptive_diagnostic is not None:
                            adaptive_diagnostic["injected"] = False
                            adaptive_diagnostic["skipped_reason"] = (
                                "prompt_contract_excluded"
                            )
                        sample = base_sample
                        memory_text = ""
                        prompt_audit = None
                        accepted_records = []
                        memory_tokens_injected = None
                        continue
                    manager.discard_prompt_context()
                    context = None
                    sample = base_sample
                    memory_text = ""
                    prompt_audit = None
                    accepted_records = []
                    memory_tokens_injected = None
            try:
                text, _ = self.engine.generate(sample)
                break
            except ValueError as exc:
                if "processor input length" not in str(exc):
                    raise
                if context is None:
                    if active_guidance:
                        active_guidance = ""
                        guidance_budget_fallback = True
                        base_sample = build_vln_traj_sample(
                            self.agent._get_video_tensor(), self.agent.instruction,
                            list(self.agent._history_frame_ids), self.engine.bundle,
                        )
                        sample = base_sample
                        length_rejections += 1
                        continue
                    raise
                length_rejections += 1
                memory_tokens_injected = None
                if adaptive_applied:
                    adaptive_applied = False
                    context = l1_context_only
                    if adaptive_diagnostic is not None:
                        adaptive_diagnostic["injected"] = False
                        adaptive_diagnostic["skipped_reason"] = (
                            "processor_length_excluded"
                        )
                    sample = base_sample
                    memory_text = ""
                    prompt_audit = None
                    accepted_records = []
                    memory_tokens_injected = None
                    continue
                if context is None:
                    fallback_reason = "no remaining prompt-mode items to drop"
                    manager.discard_prompt_context()
                elif not context.layer_items:
                    # A state-only card has nothing to drop; retry the original
                    # sample rather than crashing the episode on max([]).
                    context = None
                    fallback_reason = "no remaining prompt-mode items to drop"
                    manager.discard_prompt_context()
                else:
                    victim = max(
                        context.layer_items, key=lambda item: len(item.description),
                    )
                    remaining = [
                        item for item in context.layer_items if item is not victim
                    ]
                    drop_line = victim.description
                    if remaining:
                        text_lines = [
                            line for line in context.text.splitlines()
                            if line != drop_line
                        ]
                        context = MemoryContext(
                            text="\n".join(text_lines), layer_items=remaining,
                        )
                    else:
                        context = None
                        fallback_reason = (
                            "all prompt-mode items exceeded the Processor budget"
                        )
                        manager.discard_prompt_context()
                sample = base_sample
                memory_text = ""
                prompt_audit = None
                accepted_records = []
                memory_tokens_injected = None
        self.last_model_inference_ms = (perf_counter() - started) * 1000.0

        model_input = getattr(self.engine, "last_input_diagnostic", None)
        checked = isinstance(model_input, dict)
        block_visible = bool(
            context is not None and checked
            and model_input.get("memory_text_present_in_final_tokens") is True
        )
        if block_visible and getattr(self.engine, "backend", None) == "vllm_local":
            block_visible = bool(
                model_input.get("memory_text_present_in_vllm_prompt") is True
                and model_input.get("vllm_prompt_matches_final_tokens") is True
            )
        visible_ids = (
            list(model_input.get("model_visible_evidence_ids", [])) if block_visible else []
        )
        actual_injection = bool(context is not None and block_visible)
        if actual_injection:
            manager.confirm_prompt_context(visible_ids, step=step)
        else:
            manager.discard_prompt_context()
        admission_reader = getattr(manager, "history_admission_diagnostics", None)
        history_admission = (
            admission_reader() if callable(admission_reader) else {}
        )
        historical_ids = []
        for evidence_id in visible_ids:
            record = manager.v3_store.get_evidence(evidence_id)
            if record is not None and (
                (record.episode_id, record.rollout_idx)
                != (manager.working.state.episode_id, manager.v3_rollout_idx)
                or record.step < step
            ):
                historical_ids.append(evidence_id)
                continue
            if manager.spatial_map is not None:
                spatial = manager.spatial_map.evidence.get(evidence_id)
                if spatial is not None and (
                    (spatial.episode_id, spatial.rollout_idx)
                    != (manager.working.state.episode_id, manager.v3_rollout_idx)
                    or spatial.step_id < step
                ):
                    historical_ids.append(evidence_id)
        prompt_context = dict(result_diagnostics)
        budget_diagnostics = dict(prompt_context.get("budget", {}) or {})
        if token_budget is not None:
            if memory_tokens_injected is not None:
                budget_diagnostics["memory_block_tokens"] = memory_tokens_injected
            budget_diagnostics["token_overflow_drops"] = token_overflow_drops
            budget_diagnostics["injected_chars"] = len(memory_text)
        prompt_context["budget"] = budget_diagnostics
        prompt_context.update({
            "mode": plan.mode,
            "protocol_version": PROMPT_PROTOCOL_VERSION,
            "step": step,
            "budget_chars": (
                (result.budget_chars if result is not None
                 else manager.prompt_budget_chars)
                if token_budget is None else None
            ),
            "memory_tokens_injected": memory_tokens_injected,
            "token_overflow_drops": token_overflow_drops,
            "injected_memory_chars": len(memory_text),
            "injected_memory_tokens": (
                model_input.get("injected_memory_tokens") if checked else None
            ),
            "final_token_count": model_input.get("final_token_count") if checked else None,
            "prompt_hash_before": base_hash,
            "prompt_hash_after": (
                prompt_audit["augmented_sha256"] if prompt_audit is not None else base_hash
            ),
            "prompt_roundtrip_ok": prompt_audit["roundtrip_ok"] if prompt_audit else True,
            "actual_injection": actual_injection if checked else None,
            "actual_historical_injection": bool(historical_ids) if checked else None,
            "injected_evidence_ids": visible_ids,
            "injected_historical_evidence_ids": historical_ids,
            "processor_length_rejections": length_rejections,
            "prompt_fallback_reason": fallback_reason,
            "state_only_injection": bool(
                context is not None and block_visible and not visible_ids
            ),
            "accepted_record_count": len(accepted_records),
        })
        prompt_context.update(history_admission)
        if spatial_diagnostic is not None:
            prompt_context["spatial_l3"] = {
                **spatial_diagnostic,
                **history_admission,
                "context_source": prompt_context.get("source", "none"),
                "fallback_reason": spatial_fallback_reason,
                "actual_injection": actual_injection if checked else None,
                "actual_injected_evidence_ids": (
                    list(visible_ids) if actual_injection else []
                ),
                "prompt_hash_before": prompt_context["prompt_hash_before"],
                "prompt_hash_after": prompt_context["prompt_hash_after"],
            }
            on_demand = prompt_context.get("on_demand_l3")
            if isinstance(on_demand, dict):
                on_demand = dict(on_demand)
                on_demand.update({
                    **history_admission,
                    "actual_injection": actual_injection if checked else None,
                    "actual_injected_evidence_ids": (
                        list(visible_ids) if actual_injection else []
                    ),
                    "prompt_hash_before": prompt_context["prompt_hash_before"],
                    "prompt_hash_after": prompt_context["prompt_hash_after"],
                })
                prompt_context["spatial_l3"]["l3_query"] = on_demand
                prompt_context["spatial_l3"]["l3_query_stats"] = (
                    prompt_context.get("l3_query_stats")
                )
        if adaptive_diagnostic is not None:
            adaptive_diagnostic["prompt_verified"] = actual_injection
            prompt_context["adaptive_l3"] = adaptive_diagnostic
            if actual_injection and context is not None:
                prompt_context["context_chars"] = len(context.text)
                prompt_context["item_count"] = len(context.layer_items)
        diagnostic = {
            "episode_id": manager.working.state.episode_id,
            "memory_backend": f"l1_l3_prompt:{plan.mode}",
            "prompt_mode": plan.mode,
            "prompt_protocol_version": PROMPT_PROTOCOL_VERSION,
            "step": step,
            "events_written": len(events),
            "memory_text": memory_text,
            "actual_injection": actual_injection if checked else None,
            "actual_historical_injection": bool(historical_ids) if checked else None,
            "injected_evidence_ids": visible_ids,
            "injected_historical_evidence_ids": historical_ids,
            "processor_length_rejections": length_rejections,
            "prompt_fallback_reason": fallback_reason,
            "prompt_hash_before": base_hash,
            "prompt_hash_after": (
                prompt_audit["augmented_sha256"] if prompt_audit is not None else base_hash
            ),
            "prompt_context": prompt_context,
            "model_input_diagnostic": dict(model_input) if checked else None,
            **history_admission,
        }
        if "l3_query_stats" in prompt_context:
            diagnostic["l3_query_stats"] = prompt_context["l3_query_stats"]
        if self.instruction_enhancement_mode != "off":
            self._guidance_inference_steps += 1
            if guidance_budget_fallback and step not in self._guidance_budget_fallback_steps:
                self._guidance_budget_fallback_steps.append(int(step))
            enh_info = self.instruction_enhancement_info or {}
            gate_info = enh_info.get("selective_gate") if isinstance(enh_info, dict) else None
            step_enh: dict[str, Any] = {
                "mode": self.instruction_enhancement_mode,
                "active_guidance": active_guidance,
                "triggered_rules": enh_info.get("triggered_rules", []),
                "fallback_reason": (
                    "full_prompt_context_budget_exceeded"
                    if guidance_budget_fallback
                    else enh_info.get("fallback_reason")
                ),
                "guidance_tokens": (
                    0 if guidance_budget_fallback else enh_info.get("guidance_tokens", 0)
                ),
                "token_count_source": enh_info.get("token_count_source"),
                "guidance_budget_fallback": guidance_budget_fallback,
            }
            if isinstance(gate_info, dict):
                step_enh.update({
                    "e3_candidate_guidance": gate_info.get("e3_candidate_guidance"),
                    "accepted": gate_info.get("accepted"),
                    "selected_spatial_constraint": gate_info.get("selected_spatial_constraint"),
                    "clause_index": gate_info.get("clause_index"),
                    "role": gate_info.get("role"),
                    "kind": gate_info.get("kind"),
                    "gate_checks": gate_info.get("gate_checks"),
                    "rejection_reasons": gate_info.get("rejection_reasons"),
                })
            diagnostic["instruction_enhancement"] = step_enh
        return text, sample, diagnostic

    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> dict:
        """Diagnostic wrapper around the unchanged inference body."""
        probe = self._begin_step_probe(obs, info)
        action = None
        error = None
        try:
            action = self._act_impl(obs, info)
            return action
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if probe is not None:
                self._finish_step_probe(
                    probe,
                    raw_text=self._last_raw_text if error is None else "",
                    action=action,
                    error=error,
                )

    def _act_impl(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> dict:
        """Run one inference step and return a Habitat ``velocity_control`` action dict."""
        self.last_memory_diagnostic = None
        self.last_model_inference_ms = None
        self.last_prompt_chars = None
        self.last_prompt_text = None
        self.last_memory_text = ""
        diagnostic: dict[str, Any] | None = None
        self._record_probe_field(
            "record_frame_preprocess_threads", current_cpu_threads(),
        )
        self.agent.observe(obs["rgb"])
        self._record_step_history()
        prompt_mode_enabled = bool(
            self._memory_episode_open and self.memory_manager is not None
            and getattr(getattr(self.memory_manager, "plan", None), "mode", "legacy")
            != "legacy"
        )
        v4_enabled = bool(
            self._memory_episode_open and getattr(
                getattr(self.memory_manager, "v4_config", None), "enabled", False,
            )
        )
        if prompt_mode_enabled:
            text, sample, diagnostic = self._generate_with_prompt_mode(obs, info)
            rgm_enabled = False
        elif v4_enabled:
            text, sample, diagnostic = self._generate_with_v4_memory(obs)
            rgm_enabled = False  # V4 diagnostics are finalized in the helper.
        elif self._memory_episode_open and getattr(
            getattr(self.memory_manager, "local_graph_config", None), "enabled", False,
        ):
            text, sample, diagnostic = self._generate_with_local_graph_memory(obs, info)
            rgm_enabled = False
        elif self._memory_episode_open:
            from lightnav.memory.memory_context_builder import (
                audit_prompt_injection,
                build_context_text,
                inject_memory_context,
            )
            from lightnav.memory.schemas import ObservationPacket

            # Only robot-visible data enters memory. Habitat ``info`` contains
            # evaluator-only state such as distance_to_goal and oracle_success.
            events = self.memory_manager.observe(
                ObservationPacket(
                    step_id=self._memory_step,
                    rgb=obs["rgb"],
                    instruction=self.instruction,
                    last_action=self._last_executed_action,
                    prediction=self._last_prediction,
                )
            )
            self._memory_step += 1
            sample = build_vln_traj_sample(
                self.agent._get_video_tensor(),
                self.agent.instruction,
                list(self.agent._history_frame_ids),
                self.engine.bundle,
                prompt_guidance=self._prompt_guidance,
            )
            context = self.memory_manager.get_context()
            base_sample = sample
            prompt_fallback_reason = None
            legacy_rgm_enabled = getattr(
                getattr(self.memory_manager, "rgm_config", None), "enabled", False,
            )
            v3_enabled = getattr(
                getattr(self.memory_manager, "v3_config", None), "enabled", False,
            )
            rgm_enabled = legacy_rgm_enabled or v3_enabled
            try:
                if rgm_enabled and not build_context_text(
                    context, max_chars=getattr(self.memory_manager, "max_context_chars", 600),
                ):
                    sample = base_sample
                else:
                    sample = inject_memory_context(
                        base_sample, context,
                        max_chars=getattr(self.memory_manager, "max_context_chars", 600),
                    )
                prompt_audit = audit_prompt_injection(
                    base_sample, sample, context,
                    max_chars=getattr(self.memory_manager, "max_context_chars", 600),
                ) if rgm_enabled else None
            except ValueError as exc:
                if not rgm_enabled:
                    raise
                sample = base_sample
                prompt_audit = None
                prompt_fallback_reason = str(exc)
            memory_text = build_context_text(
                context, max_chars=getattr(self.memory_manager, "max_context_chars", 600),
            )
            if prompt_fallback_reason is not None:
                memory_text = ""
            injected_lines = memory_text.splitlines()
            if injected_lines and injected_lines[0] in {
                "Episode observations (may be uncertain):",
                "[Navigation memory; uncertain RGB observations]",
                "[Navigation memory; evidence-linked observations]",
            }:
                injected_lines = injected_lines[1:]
            if rgm_enabled:
                if v3_enabled:
                    accepted_records = []
                    if memory_text and sample is not base_sample:
                        for item in context.layer_items:
                            line = item.metadata.get("serialized_text")
                            if not isinstance(line, str) or line not in memory_text:
                                raise ValueError("V3 formatted memory/evidence alignment failed")
                            accepted_records.append({
                                "evidence_ids": list(dict.fromkeys(
                                    ref.event_id for ref in item.evidence_refs
                                )),
                                "text": line,
                            })
                    if len(accepted_records) != len(injected_lines):
                        raise ValueError("V3 serialized record count differs from prompt lines")
                else:
                    accepted_records = [
                        {
                            "evidence_ids": list(dict.fromkeys(
                                ref.event_id for ref in item.evidence_refs
                            )),
                            "text": line,
                        }
                        for item, line in zip(context.layer_items, injected_lines)
                    ]
                sample = {
                    **sample,
                    "_rgm_trace": {
                        "episode_id": self.memory_manager.working.state.episode_id,
                        "scene_id": self.memory_manager.v3_scene_id if v3_enabled else None,
                        "rollout_idx": self.memory_manager.v3_rollout_idx if v3_enabled else 0,
                        "memory_backend": "rgm_v3" if v3_enabled else "legacy_rgm",
                        "step_id": self._memory_step - 1,
                        "original_instruction": self.instruction,
                        "memory_text": memory_text,
                        "accepted_records": accepted_records,
                    },
                }
            if self.memory_verbose or hasattr(self.memory_manager, "scene_graph"):
                extractor = self.memory_manager.extractor
                attempted = getattr(extractor, "last_attempt_step", None) == self._memory_step - 1
                diagnostic = {
                    "step": self._memory_step - 1,
                    "extractor": type(extractor).__name__,
                    "extraction_attempted": attempted,
                    "extraction_error": getattr(extractor, "last_error", None) if attempted else None,
                    "yolo_detection_ms": (
                        getattr(extractor, "last_detection_ms", None) if attempted else None
                    ),
                    "objects": [
                        {"label": event.description.removeprefix("Observed "),
                         "confidence": float(event.confidence)}
                        for event in events if event.kind == "object_observation"
                    ],
                    "events_written": len(events),
                    "graph_nodes": len(self.memory_manager.scene_graph.nodes),
                    "graph_edges": len(self.memory_manager.scene_graph.edges),
                    "retrieved_records": (
                        len(context.events) + len(context.nodes) + len(context.edges)
                        + len(context.layer_items)
                    ) if not v3_enabled else None,
                    "injected_records": len(accepted_records) if v3_enabled else len(injected_lines),
                    "injected_memory_chars": len(memory_text),
                    "injected_memory_text": memory_text,
                }
                if legacy_rgm_enabled:
                    from dataclasses import asdict

                    gate = self.memory_manager.write_gate
                    current_event_ids = {event.event_id for event in events}
                    diagnostic.update({
                        "episode_id": self.memory_manager.working.state.episode_id,
                        "rgm_config": asdict(self.memory_manager.rgm_config),
                        "yolo_candidate_count": len([event for event in events
                                                     if event.kind == "object_observation"]),
                        "yolo_temporal_support": [
                            event.metadata.get("rgm_temporal_support") for event in events
                            if event.kind == "object_observation"
                        ],
                        "yolo_association_ms": (
                            sum(float(event.metadata.get("rgm_association_ms", 0.0))
                                for event in events
                                if event.kind in {"object_observation", "landmark"})
                            if attempted else None
                        ),
                        "write_gate_decisions": [
                            asdict(item) for item in gate.decisions
                            if item.evidence_ids and item.evidence_ids[-1] in current_event_ids
                        ]
                        if gate is not None else [],
                        "retrieval_gate_decisions": list(self.memory_manager.retrieval_gate.decisions),
                        "retrieval_candidates": [
                            {"layer": layer, "kind": item.kind, "step": item.step_id,
                             "evidence_ids": [ref.event_id for ref in item.evidence_refs]}
                            for layer, items in self.memory_manager.last_layer_results.items()
                            for item in items
                        ],
                        "fusion_selected_records": [item.kind for item in context.layer_items],
                        "injected_evidence_ids": list(dict.fromkeys(
                            evidence_id for record in accepted_records
                            for evidence_id in record["evidence_ids"]
                        )),
                        "prompt_gate_decision": asdict(
                            self.memory_manager.prompt_gate.last_selection,
                        ),
                        "prompt_fallback_reason": prompt_fallback_reason,
                        "prompt_hash": prompt_audit,
                        "dino_global_topk": list(self.memory_manager.place_verifier.last_topk)
                        if self.memory_manager.last_place_extraction_attempted else [],
                        "place_decision": asdict(self.memory_manager.last_place_decision)
                        if self.memory_manager.last_place_decision else None,
                        "dino_local_match_count": (
                            self.memory_manager.last_place_decision.local_match_count
                            if self.memory_manager.last_place_decision else None
                        ),
                        "dino_local_inlier_ratio": (
                            self.memory_manager.last_place_decision.local_inlier_ratio
                            if self.memory_manager.last_place_decision else None
                        ),
                        "topology_edge_status": self.memory_manager.last_topology_edge_status,
                        "last_confirmed_place_step": (
                            self.memory_manager.topological_memory.last_observation_step
                        ),
                    })
                if v3_enabled:
                    from dataclasses import asdict

                    diagnostic.pop("retrieved_records", None)
                    tokenizer = getattr(self.engine.bundle, "tokenizer", None)
                    token_delta = None
                    if tokenizer is not None:
                        try:
                            base_human = next(
                                turn["value"] for turn in base_sample["conversations"]
                                if turn.get("from") == "human"
                            )
                            augmented_human = next(
                                turn["value"] for turn in sample["conversations"]
                                if turn.get("from") == "human"
                            )
                            token_delta = (
                                len(tokenizer.encode(augmented_human, add_special_tokens=False))
                                - len(tokenizer.encode(base_human, add_special_tokens=False))
                            )
                        except (KeyError, StopIteration, TypeError, ValueError):
                            token_delta = None
                    v3_diagnostic = dict(self.memory_manager.last_v3_diagnostic)
                    v3_diagnostic.update({
                        "prompt_chars": len(memory_text),
                        "prompt_token_delta": token_delta,
                        "prompt_token_delta_basis": "human_text_tokenizer_encode"
                        if token_delta is not None else "unverified",
                    })
                    diagnostic.update({
                        "episode_id": self.memory_manager.working.state.episode_id,
                        "memory_backend": "rgm_v3",
                        "rgm_v3_config": asdict(self.memory_manager.v3_config),
                        "v3_diagnostic": v3_diagnostic,
                        "prompt_hash": prompt_audit,
                        "injected_evidence_ids": [],
                    })
                if getattr(self.memory_manager, "strategy", "flat") == "hierarchical":
                    diagnostic["memory_strategy"] = "hierarchical"
                    diagnostic["layer_contexts"] = {
                        layer: [item.to_dict() for item in items]
                        for layer, items in self.memory_manager.last_layer_results.items()
                    }
                    if getattr(self.memory_manager, "topology_active", False):
                        topology = self.memory_manager.topological_memory
                        place_result = self.memory_manager.last_place_result
                        place = (
                            topology.get_node(topology.current_place_id)
                            if topology.current_place_id is not None else None
                        )
                        diagnostic.update({
                            "scene_graph_nodes": diagnostic["graph_nodes"],
                            "scene_graph_edges": diagnostic["graph_edges"],
                            "topology_nodes": len(topology.nodes),
                            "topology_edges": len(topology.edges),
                            "memory_episode_id": self.memory_manager.working.state.episode_id,
                            "place_id": topology.current_place_id,
                            "place_extraction_attempted": (
                                self.memory_manager.last_place_extraction_attempted
                            ),
                            "place_extraction_ms": (
                                self.memory_manager.last_place_extraction_ms
                            ),
                            "place_similarity": (
                                place_result.top1_similarity if place_result else None
                            ),
                            "place_created": bool(place_result and place_result.created),
                            "place_matched": bool(place_result and place_result.matched),
                            "place_revisited": bool(place_result and place_result.revisited),
                            "place_transition": (
                                place_result.transition.to_dict()
                                if place_result and place_result.transition else None
                            ),
                            "place_observation_count": place.observation_count if place else 0,
                            "place_visit_count": place.visit_count if place else 0,
                            "long_memory_retrieved": len(
                                self.memory_manager.last_layer_results.get("long", [])
                            ),
                            "place_extraction_error": self.memory_manager.last_place_error,
                        })
            started = perf_counter()
            try:
                text, _ = self.engine.generate(sample)
            finally:
                self.last_model_inference_ms = (perf_counter() - started) * 1000.0
        else:
            started = perf_counter()
            if self.instruction_enhancement_mode != "off":
                self._guidance_inference_steps += 1
            try:
                if self._prompt_guidance:
                    sample = build_vln_traj_sample(
                        self.agent._get_video_tensor(),
                        self.agent.instruction,
                        list(self.agent._history_frame_ids),
                        self.engine.bundle,
                        prompt_guidance=self._prompt_guidance,
                    )
                    self.last_prompt_text = next(
                        turn["value"] for turn in sample["conversations"]
                        if turn.get("from") == "human"
                    )
                    text, _ = self.engine.generate(sample)
                else:
                    text, _ = self.engine.generate_from_frames(
                        self.agent._get_video_tensor(),
                        self.agent.instruction,
                        predict_horizon=1,
                        frame_ids=list(self.agent._history_frame_ids),
                        task_type="vlnce_traj",
                    )
            finally:
                self.last_model_inference_ms = (perf_counter() - started) * 1000.0
        if self._memory_episode_open:
            self.last_prompt_text = next(
                turn["value"] for turn in sample["conversations"]
                if turn.get("from") == "human"
            )
            trace = sample.get("_rgm_trace")
            if isinstance(trace, dict):
                self.last_memory_text = str(trace.get("memory_text") or "")
        prompt_chars = getattr(self.engine, "last_prompt_chars", None)
        if isinstance(prompt_chars, int) and prompt_chars >= 0:
            self.last_prompt_chars = prompt_chars
        elif self._memory_episode_open:
            self.last_prompt_chars = len(sample["conversations"][0]["value"])
        if diagnostic is not None:
            diagnostic["prompt_chars"] = self.last_prompt_chars
            if rgm_enabled:
                model_input = getattr(self.engine, "last_input_diagnostic", None)
                diagnostic["model_input_diagnostic"] = (
                    dict(model_input) if isinstance(model_input, dict) else None
                )
                if v3_enabled:
                    v3_diag = diagnostic["v3_diagnostic"]
                    verified = isinstance(model_input, dict)
                    block_visible = (
                        model_input.get("memory_text_present_in_final_tokens") is True
                        if verified else None
                    )
                    if verified and getattr(self.engine, "backend", None) == "vllm_local":
                        block_visible = (
                            block_visible and
                            model_input.get("memory_text_present_in_vllm_prompt") is True and
                            model_input.get("vllm_prompt_matches_final_tokens") is True
                        )
                    visible_ids = (
                        list(model_input.get("literal_model_visible_evidence_ids", []))
                        if block_visible else []
                    )
                    active_identity = (
                        self.memory_manager.working.state.episode_id,
                        self.memory_manager.v3_rollout_idx,
                    )
                    historical_visible_ids = []
                    for evidence_id in visible_ids:
                        record = self.memory_manager.v3_store.get_evidence(evidence_id)
                        if record is not None and (
                            (record.episode_id, record.rollout_idx) != active_identity
                            or record.step < self._memory_step - 1
                        ):
                            historical_visible_ids.append(evidence_id)
                    v3_diag.update({
                        "prompt_hash_before": prompt_audit["base_sha256"]
                        if prompt_audit else None,
                        "prompt_hash_after": prompt_audit["augmented_sha256"]
                        if prompt_audit else None,
                        "actual_injection": bool(block_visible and visible_ids)
                        if verified or not memory_text else None,
                        "actual_historical_injection": bool(
                            block_visible and historical_visible_ids
                        ) if verified or not memory_text else None,
                        "injected_evidence_ids": visible_ids,
                        "injected_historical_evidence_ids": historical_visible_ids,
                        "final_token_count": model_input.get("final_token_count")
                        if verified else None,
                    })
            self.last_memory_diagnostic = diagnostic
            if self.memory_verbose:
                print("[memory] " + json.dumps(diagnostic, ensure_ascii=False), flush=True)
        self._last_raw_text = text

        try:
            waypoints, _ = self.agent.decode_waypoints(text)
        except ValueError as exc:
            logger.warning("%s decode failure (%s); zero-velocity fallback", self.method, exc)
            self._last_cluster_id = -1
            self._last_rvq_codes = None
            self._last_waypoints = None
            self._last_action_waypoint_index = None
            self._last_action_waypoint = None
            action = first_waypoint_to_velocity_cmd(
                np.zeros(3, dtype=np.float32), self.dt, self.lin_vel_range, self.ang_vel_range
            )
            if self._memory_episode_open:
                self.memory_manager.record_action(action, prediction=text)
                self._last_executed_action = action
                self._last_prediction = text
            return action

        # decode_waypoints already validated the tokens; re-parse only to expose the ids.
        if self.method == "rvq":
            codes = parse_rvq_action_tokens(text)
            self._last_cluster_id = int(codes[0])
            self._last_rvq_codes = [int(c) for c in codes]
        else:
            self._last_cluster_id = int(parse_traj_token(text))
            self._last_rvq_codes = None

        self._last_waypoints = np.array(waypoints, dtype=np.float32, copy=True)
        waypoint_index, waypoint = select_action_waypoint(self._last_waypoints)
        self._last_action_waypoint_index = int(waypoint_index)
        self._last_action_waypoint = waypoint.copy()
        action = first_waypoint_to_velocity_cmd(
            waypoint, self.dt, self.lin_vel_range, self.ang_vel_range
        )
        if self._memory_episode_open:
            self.memory_manager.record_action(action, prediction=text)
            self._last_executed_action = action
            self._last_prediction = text
        return action

    def get_info(self) -> dict[str, Any]:
        """Return the last predicted trajectory and ids for logging; minimal dict before any act.

        After a failed decode there is no ``predicted_traj``, but ``raw_text`` still
        carries what the model said so logs and rendered videos can show it.
        """
        if self._last_waypoints is None or self._last_cluster_id is None:
            return {"num_history_frames": self.num_history_frames, "raw_text": self._last_raw_text}
        return {
            "predicted_traj": self._last_waypoints,
            "cluster_id": self._last_cluster_id,
            "rvq_codes": self._last_rvq_codes,
            "raw_text": self._last_raw_text,
            "action_waypoint_index": self._last_action_waypoint_index,
            "action_waypoint": self._last_action_waypoint,
            "num_history_frames": self.num_history_frames,
        }
