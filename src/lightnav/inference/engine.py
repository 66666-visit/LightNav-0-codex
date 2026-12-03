"""Inference engine: sample dict -> generated action text, on the HF or in-process vLLM backend."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

import torch

from lightnav.inference.model import ModelBundle
from lightnav.inference.samples import build_tracking_sample, build_vln_traj_sample
from lightnav.inference.token_diagnostics import memory_token_checks, token_ids_sha256
from lightnav.inference.torch_threads import current_cpu_threads
from lightnav.inference.vit_cache import VitTubeletCache


@dataclass
class VitResult:
    """Per-request ViT output, ready to feed the vLLM engine."""

    prompt_ids: list[int]
    video_embeds: "torch.Tensor | None"  # CPU tensor, post-pool
    video_grid_thw: "torch.Tensor | None"  # CPU tensor
    timings: dict = field(default_factory=dict)
    trace: dict[str, Any] | None = None
    process_diagnostic: dict[str, Any] | None = None


def _get_sampling_params() -> dict[str, float | int | bool]:
    """Read VLN_EVAL_TEMPERATURE / VLN_EVAL_TOP_P / VLN_EVAL_TOP_K / VLN_EVAL_TRAJ_TOP1 env vars.

    Defaults give greedy decoding (temperature=0.0). Set temperature>0 to enable
    sampling. VLN_EVAL_TRAJ_TOP1=1 restricts generation to the action-token
    vocabulary present in the checkpoint tokenizer (plus eos), i.e. greedy
    argmax over the trajectory tokens -- only meaningful when every prompt
    expects a trajectory output.
    """
    return {
        "temperature": float(os.environ.get("VLN_EVAL_TEMPERATURE", "0.0")),
        "top_p": float(os.environ.get("VLN_EVAL_TOP_P", "1.0")),
        "top_k": int(os.environ.get("VLN_EVAL_TOP_K", "0")),
        "traj_top1": os.environ.get("VLN_EVAL_TRAJ_TOP1", "0").lower() in ("1", "true", "yes"),
    }


def _build_prompt_dict(prompt_ids, video_embeds, video_grid_thw):
    """One vLLM prompt entry. video_embeds MUST be CPU (vLLM 0.19 pins host
    memory for the async H2D copy; a CUDA tensor raises "Only dense CPU tensors
    can be pinned")."""
    d = {"prompt_token_ids": list(prompt_ids)}
    if video_embeds is not None and video_grid_thw is not None:
        d["multi_modal_data"] = {
            "video": {
                "video_embeds": video_embeds.cpu(),
                "video_grid_thw": video_grid_thw.cpu(),
            }
        }
    return d


class VLNInferenceEngine:
    """
    Core inference: video_segments sample -> action text.

    Two backends:
      - ``hf``: ``transformers`` ``model.generate`` on the full model.
      - ``vllm_local``: local ViT forward (through a per-session tubelet cache)
        + in-process vLLM decode over pre-computed video embeddings.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        backend: str = "hf",
        vllm_engine: Any = None,
        max_new_tokens: int = 64,
        enable_vit_cache: bool = True,
        aspect_mode: str = "stretch",
        vit_cache_entries: int | None = None,
    ):
        if aspect_mode not in ("stretch", "keep"):
            raise ValueError(f"aspect_mode must be 'stretch' or 'keep', got {aspect_mode!r}")
        self.aspect_mode = aspect_mode
        self.bundle = bundle
        self.backend = backend
        self.vllm_engine = vllm_engine
        self.max_new_tokens = max_new_tokens
        self.enable_vit_cache = enable_vit_cache
        cache_cap = max(32, int(self.bundle.num_history_frames) * 2)
        if getattr(self.bundle, "slowfast_tiers", None):
            # SlowFast reuses the SAME absolute tubelets across the episode
            # (burst/span pairs recur every few steps), so a bigger LRU turns
            # those into hits. 512 covers a typical episode (~2 min at 4 Hz);
            # longer robot sessions evict the mid/span tiers before reuse and
            # misses climb ~1.0 -> ~3.4 per step, which is what vit_cache_entries
            # is for. Cache size affects speed only, never output.
            cache_cap = max(cache_cap, 512)
        # Explicit override (--vit_cache_entries / VLN_VIT_CACHE_ENTRIES). Measured
        # on a Jetson AGX Thor at gpu_memory_utilization 0.60: 1024 stays flat
        # through ~5 min sessions; 2048 exceeded the remaining headroom there.
        if vit_cache_entries is not None:
            cache_cap = max(32, int(vit_cache_entries))
        self._vit_cache_max_entries = cache_cap
        self._vit_cache = VitTubeletCache(max_entries=cache_cap)
        # Pinned staging buffers for the packed-embeds D2H copy, one per batch slot
        # (see _embeds_to_cpu).
        self._embeds_pin_bufs: dict[int, torch.Tensor] = {}
        self._traj_allowed_token_ids: list[int] | None = None
        self._last_generate_timings: dict[str, float] = {}
        self.last_prompt_chars: int | None = None
        self.last_input_diagnostic: dict[str, Any] | None = None
        self._last_vllm_prompt_diagnostics: list[dict[str, Any]] = []
        # Optional read-only per-step probe installed by the policy.  It is None
        # unless --step_diagnostics is enabled, so the default path is unchanged.
        self._step_probe: Any | None = None

    def _probe_call(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Invoke one read-only probe method; diagnostics never break inference."""
        probe = self._step_probe
        if probe is None:
            return
        try:
            getattr(probe, method)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - diagnostic path must not alter inference
            try:
                probe.record_error(method, exc)
            except Exception:  # noqa: BLE001 - never let diagnostics break inference
                try:
                    probe.diagnostics.record_error(
                        episode_id=probe.row.get("episode_id"),
                        scene_id=probe.row.get("scene_id"),
                        step=probe.row.get("step", 0),
                        stage=method,
                        error=exc,
                    )
                except Exception:  # noqa: BLE001
                    return
            return

    def _capture_v4_baseline_tokens(self, sample: dict[str, Any]) -> None:
        """Measure the exact Processor token delta for one V4 augmented sample.

        The baseline is processed through the same chat template and video
        segments. This costs one extra CPU processor pass on injected V4 steps,
        but does not run the vision tower or alter model generation.
        """
        trace = sample.get("_rgm_trace")
        if not isinstance(trace, dict) or trace.get("memory_backend") not in {
            "rgm_v4", "local_graph",
        }:
            return
        base_sample = trace.get("_v4_base_sample") or trace.get("_base_sample")
        if not trace.get("memory_text") or not isinstance(base_sample, dict):
            return
        baseline = self.bundle.data_processor.process_sample(
            base_sample, add_generation_prompt=True, validate_video_shapes=False,
        )
        # process_sample retains the training answer placeholder. vLLM receives
        # only the prompt cut by _prepare_inputs, so compare that exact prefix.
        ids = self._prepare_inputs(baseline)["input_ids"][0].tolist()
        trace["baseline_final_token_count"] = len(ids)
        trace["baseline_final_token_ids_sha256"] = token_ids_sha256(ids)
        baseline_process = getattr(self.bundle.data_processor, "last_process_diagnostic", None)
        trace["baseline_processor_truncated"] = bool(
            baseline_process and baseline_process.get("truncated")
        )

    def _record_input_diagnostic(
        self, sample: dict[str, Any], prompt_ids: list[int],
        process_diagnostic: dict[str, Any] | None,
        vllm_diagnostic: dict[str, Any] | None = None,
    ) -> None:
        trace = sample.get("_rgm_trace")
        if not isinstance(trace, dict):
            final_hash = token_ids_sha256(prompt_ids)
            generic = {
                "memory_backend": None,
                "final_token_count": len(prompt_ids),
                "final_token_ids_sha256": final_hash,
            }
            if vllm_diagnostic is not None and "token_ids_sha256" in vllm_diagnostic:
                generic.update({
                    "vllm_prompt_token_count": vllm_diagnostic["token_count"],
                    "vllm_prompt_token_ids_sha256": vllm_diagnostic["token_ids_sha256"],
                    "vllm_prompt_matches_final_tokens": (
                        vllm_diagnostic["token_count"] == len(prompt_ids)
                        and vllm_diagnostic["token_ids_sha256"] == final_hash
                    ),
                })
            self.last_input_diagnostic = generic
            return
        human_prompt = next((
            turn.get("value") for turn in sample.get("conversations", [])
            if isinstance(turn, dict) and turn.get("from") == "human"
            and isinstance(turn.get("value"), str)
        ), "")
        checks = memory_token_checks(self.bundle.tokenizer, prompt_ids, trace)
        process = process_diagnostic or {}
        final_hash = token_ids_sha256(prompt_ids)
        diagnostic = {
            "episode_id": trace.get("episode_id"),
            "scene_id": trace.get("scene_id"),
            "rollout_idx": trace.get("rollout_idx"),
            "memory_backend": trace.get("memory_backend"),
            "step_id": trace.get("step_id"),
            "prompt_sha256": sha256(human_prompt.encode("utf-8")).hexdigest(),
            "processor_tokens_before_truncation": process.get("tokens_before_truncation"),
            "processor_tokens_after_truncation": process.get("tokens_after_truncation"),
            "processor_truncated": process.get("truncated"),
            "processor_length_rejected": process.get("length_rejected"),
            "processor_max_seq_len": process.get("max_seq_len"),
            "final_token_count": len(prompt_ids),
            "final_token_ids_sha256": final_hash,
            "original_instruction_present_in_final_tokens": checks["instruction_text_present"],
            "assistant_generation_boundary_present_in_final_tokens": (
                checks["assistant_generation_boundary_present"]
            ),
            "memory_text_present_in_final_tokens": checks["memory_text_present"],
            "accepted_records": checks["accepted_records"],
            "model_visible_evidence_ids": checks["model_visible_evidence_ids"],
            "literal_model_visible_evidence_ids": checks[
                "literal_model_visible_evidence_ids"
            ],
        }
        if trace.get("memory_backend") in {"rgm_v4", "local_graph"}:
            baseline_count = trace.get("baseline_final_token_count")
            diagnostic.update({
                "memory_use_mode": trace.get("memory_use_mode"),
                "original_prompt_sha256": trace.get("original_prompt_sha256"),
                "injected_prompt_sha256": trace.get("injected_prompt_sha256"),
                "injected_memory_chars": trace.get("injected_memory_chars", 0),
                "injected_memory_tokens": (
                    len(prompt_ids) - baseline_count
                    if isinstance(baseline_count, int) else 0 if not trace.get("memory_text") else None
                ),
                "baseline_final_token_count": baseline_count,
                "baseline_final_token_ids_sha256": trace.get("baseline_final_token_ids_sha256"),
                "baseline_processor_truncated": trace.get("baseline_processor_truncated"),
                "dropped_candidates": trace.get("dropped_candidates", []),
                "evidence_provenance": trace.get("evidence_provenance", []),
            })
        if vllm_diagnostic is not None and "token_ids_sha256" in vllm_diagnostic:
            vllm_hash = vllm_diagnostic["token_ids_sha256"]
            matches = (
                vllm_hash == final_hash
                and vllm_diagnostic["token_count"] == len(prompt_ids)
            )
            diagnostic.update({
                "vllm_prompt_token_count": vllm_diagnostic["token_count"],
                "vllm_prompt_token_ids_sha256": vllm_hash,
                "vllm_prompt_matches_final_tokens": matches,
                "memory_text_present_in_vllm_prompt": (
                    vllm_diagnostic.get("memory_text_present") if matches else None
                ),
                "original_instruction_present_in_vllm_prompt": (
                    vllm_diagnostic.get("instruction_text_present") if matches else None
                ),
                "assistant_generation_boundary_present_in_vllm_prompt": (
                    vllm_diagnostic.get("assistant_generation_boundary_present")
                    if matches else None
                ),
            })
            vllm_records = vllm_diagnostic.get("accepted_records", [])
            for record, sent in zip(diagnostic["accepted_records"], vllm_records):
                record["present_in_vllm_prompt"] = (
                    sent.get("present_in_final_tokens") if matches else None
                )
                record["literal_evidence_ids_in_vllm_prompt"] = (
                    sent.get("literal_evidence_ids_in_final_tokens") if matches else None
                )
            diagnostic["model_visible_evidence_ids"] = (
                vllm_diagnostic.get("model_visible_evidence_ids", []) if matches else []
            )
            diagnostic["literal_model_visible_evidence_ids"] = (
                vllm_diagnostic.get("literal_model_visible_evidence_ids", []) if matches else []
            )
        elif self.backend == "vllm_local":
            diagnostic["vllm_prompt_matches_final_tokens"] = None
            diagnostic["memory_text_present_in_vllm_prompt"] = None
            diagnostic["model_visible_evidence_ids"] = []
            diagnostic["literal_model_visible_evidence_ids"] = []
            for record in diagnostic["accepted_records"]:
                record["present_in_vllm_prompt"] = None
                record["literal_evidence_ids_in_vllm_prompt"] = None
        self.last_input_diagnostic = diagnostic

    def _get_traj_allowed_token_ids(self) -> list[int]:
        """IDs of {<traj_*>, <tpos_*>, <act_l*>, <apos_*>, <opos_*>, <pos_*>, eos} present
        in the checkpoint tokenizer, for VLN_EVAL_TRAJ_TOP1.

        Sized by probing the tokenizer rather than from a fixed-size constant, so a
        checkpoint with a larger trajectory vocabulary is never silently masked.
        <tpos_*> is included when present because tracking checkpoints emit
        "<tpos_k><traj_k>"; a traj-only allowlist would force the first generated
        token off the trained format. Dual-pointing checkpoints emit
        "<apos_k><opos_k><act_l0_*>..." and posxy checkpoints emit the shared
        <pos_*> prefix / sentinels, so their leading grounding tokens must be
        allowed too. Checkpoints without such rows probe to nothing and are unaffected.
        """
        if self._traj_allowed_token_ids is not None:
            return self._traj_allowed_token_ids
        from lightnav.vln_utils import (
            POSXY_SENTINELS,
            POSXY_TOKENS,
            apos_token,
            opos_token,
            rvq_action_token,
            tpos_token,
            traj_token,
        )

        tok = self.bundle.tokenizer

        def _probe(fmt) -> list[int]:
            out = []
            for i in range(65536):
                tid = tok.convert_tokens_to_ids(fmt(i))
                if tid is None or tid == tok.unk_token_id:
                    break
                out.append(int(tid))
            return out

        def _probe_rvq() -> list[int]:
            """All <act_l{level}_{code}> ids across levels (union allowlist). The rvq
            checkpoint emits one token per level in order; a union (not per-level)
            constraint keeps generation on action tokens and the decoder parses by
            level index."""
            out, level = [], 0
            while True:
                level_ids = _probe(lambda code, _lvl=level: rvq_action_token(_lvl, code))
                if not level_ids:
                    break
                out += level_ids
                level += 1
            return out

        traj_ids = _probe(traj_token)
        tpos_ids = _probe(tpos_token)
        act_ids = _probe_rvq()
        apos_ids = _probe(apos_token)
        opos_ids = _probe(opos_token)
        posxy_ids = [
            int(t)
            for t in (tok.convert_tokens_to_ids(x) for x in (POSXY_TOKENS + POSXY_SENTINELS))
            if t is not None and t != tok.unk_token_id
        ]
        if not traj_ids and not act_ids:
            raise RuntimeError(
                "No <traj_*> or <act_l*> tokens in tokenizer -- refusing to apply top-1 constraint."
            )
        ids = traj_ids + tpos_ids + act_ids + apos_ids + opos_ids + posxy_ids
        if tok.eos_token_id is not None:
            ids.append(int(tok.eos_token_id))
        print(
            f"[lightnav] TRAJ_TOP1 allowlist from checkpoint vocab: {len(traj_ids)} traj + "
            f"{len(tpos_ids)} tpos + {len(act_ids)} rvq-act + {len(apos_ids)} apos + "
            f"{len(opos_ids)} opos + {len(posxy_ids)} posxy tokens"
        )
        self._traj_allowed_token_ids = ids
        return ids

    def reset_episode_state(self) -> None:
        """Reset episode-local inference cache state."""
        self._vit_cache.clear()

    def new_vit_cache(self) -> VitTubeletCache:
        """Create a fresh ViT cache for one online session."""
        return VitTubeletCache(max_entries=self._vit_cache_max_entries)

    def _embeds_to_cpu(self, embeds: torch.Tensor, slot: int = 0) -> torch.Tensor:
        """D2H copy of the packed video embeds through a reusable pinned buffer.

        Plain ``.cpu()`` re-allocates pageable memory every step with a page-fault
        tail; a pinned staging buffer keeps the copy on the DMA path at a stable
        latency. Output is identical to ``embeds.cpu()``.

        Buffers are keyed by BATCH SLOT: a whole tick's ``VitResult``s go into a
        single ``llm_generate_batch`` call, so every session's CPU tensor must stay
        valid simultaneously. Reuse ACROSS ticks is safe because the serving
        scheduler runs ``infer_fn`` serially and awaits each batch to completion
        before pulling the next.
        """
        if not embeds.is_cuda or embeds.dim() != 2:
            return embeds.cpu()
        rows, dim = embeds.shape
        buf = self._embeds_pin_bufs.get(slot)
        if buf is None or buf.dtype != embeds.dtype or buf.shape[1] != dim or buf.shape[0] < rows:
            cap = max(rows, int(rows * 1.25))
            buf = torch.empty((cap, dim), dtype=embeds.dtype, pin_memory=True)
            self._embeds_pin_bufs[slot] = buf
        out = buf[:rows]
        out.copy_(embeds)  # stream-ordered: waits for the producing ViT/pool kernels
        return out

    def _processor_vit_cached_keys(
        self, vit_cache: VitTubeletCache, frame_hw: tuple[int, int] | None = None
    ) -> set[tuple[int, int, int, int]]:
        """Return raw cache keys plus keys normalized to the processor's hit-mask grid.

        ``frame_hw`` is the actual model-frame size of the sample (it equals the
        checkpoint's ``video_size`` unless ``aspect_mode="keep"`` chose another size).
        """
        raw = vit_cache.cached_keys()
        if not raw:
            return raw
        vp = getattr(self.bundle.processor, "video_processor", None)
        patch_size = int(getattr(vp, "patch_size", 16)) if vp is not None else 16
        h, w = frame_hw if frame_hw is not None else self.bundle.video_size
        gh = int(h) // patch_size
        gw = int(w) // patch_size
        return raw | {(int(f0), int(f1), gh, gw) for f0, f1, _h, _w in raw}

    def generate(
        self,
        sample: dict[str, Any],
        max_new_tokens: int | None = None,
    ) -> tuple[str, float]:
        """
        Generate from a video_segments sample dict.

        Args:
            sample: raw sample with "video_segments", "conversations", "video_fps"
            max_new_tokens: override default generation length

        Returns:
            (generated_text, latency_ms)
        """
        self.last_input_diagnostic = None
        self._last_vllm_prompt_diagnostics = []
        self._probe_call("record_sample", sample)
        self.last_prompt_chars = next(
            (
                len(message["value"])
                for message in sample.get("conversations", [])
                if isinstance(message, dict) and message.get("from") == "human"
                and isinstance(message.get("value"), str)
            ),
            None,
        )
        self._capture_v4_baseline_tokens(sample)
        max_tok = max_new_tokens or self.max_new_tokens

        if self.backend == "hf":
            self._probe_call(
                "record_preprocess_threads", current_cpu_threads(), site="hf_generate",
            )
            inputs = self.bundle.data_processor.process_sample(
                sample,
                add_generation_prompt=True,
                validate_video_shapes=False,
            )
            self._probe_call(
                "record_processor_visual",
                inputs.get("pixel_values_videos"),
                inputs.get("video_grid_thw"),
                selection="full",
            )
            return self._generate_hf(inputs, max_tok, sample=sample)

        if self.backend == "vllm_local":
            # ViT through the episode-local tubelet cache (the same path the batched
            # server uses per session), then one vLLM decode.
            if self.enable_vit_cache and sample.get("_allow_vit_cache"):
                res = self._vit_forward_one_with_cache(sample, self._vit_cache, 0)
            else:
                res = self.vit_forward(sample)
            t0 = time.monotonic()
            text = self.llm_generate_batch([res], max_tok)[0]
            self._record_input_diagnostic(
                sample, res.prompt_ids, res.process_diagnostic,
                self._last_vllm_prompt_diagnostics[0]
                if self._last_vllm_prompt_diagnostics else None,
            )
            llm_ms = (time.monotonic() - t0) * 1000
            data_prep_ms = res.timings.get(
                "data_prep_ms",
                res.timings.get("process_sample_ms", 0.0) + res.timings.get("prepare_inputs_ms", 0.0),
            )
            self._last_generate_timings = {
                "data_prep_ms": data_prep_ms,
                "vit_ms": res.timings.get("vit_ms", 0.0),
                "llm_ms": llm_ms,
            }
            return text, llm_ms

        raise ValueError(f"Unknown backend: {self.backend}")

    def generate_from_frames(
        self,
        video_tensor: torch.Tensor,
        instruction: str,
        predict_horizon: int = 1,
        frame_ids: list[int] | None = None,
        max_new_tokens: int | None = None,
        task_type: str = "tracking",
    ) -> tuple[str, float]:
        """
        Generate from a raw video tensor + instruction text.

        ``task_type`` selects the prompt template family:
          - "tracking":   TRACKING_PROMPT_TEMPLATE[_POOLED] (single trajectory id token)
          - "vlnce_traj": VLN_TRAJ_PROMPT_TEMPLATE[_POOLED] (single trajectory id token)

        ``predict_horizon`` is accepted for interface stability and ignored: both
        families predict one trajectory token whose horizon is fixed by the
        checkpoint. The _POOLED variant is selected when the bundle was built with
        ``pool_enable and pool_spatial > 1`` and the clip has >2 frames, mirroring
        the training-time prompt selection.
        """
        if task_type == "vlnce_traj":
            sample = build_vln_traj_sample(video_tensor, instruction, frame_ids, self.bundle)
            return self.generate(sample, max_new_tokens)

        if task_type != "tracking":
            raise ValueError(f"Unknown task_type: {task_type}")

        sample = build_tracking_sample(video_tensor, instruction, frame_ids, self.bundle)
        return self.generate(sample, max_new_tokens)

    def _prepare_inputs(
        self,
        inputs: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Move processed inputs to device, strip metadata, trim to answer boundary."""
        device = self.bundle.device
        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.dtype.is_floating_point:
                    moved[k] = v.to(device=device, dtype=torch.bfloat16)
                else:
                    moved[k] = v.to(device)
            else:
                moved[k] = v

        for k in ("motion_sample_mask", "episode_index", "frame_index", "raw_action_text", "dataset_name"):
            moved.pop(k, None)

        labels = moved.get("labels")
        gen = {k: v for k, v in moved.items() if k != "labels"}
        if labels is not None:
            answer_tokens = (labels != -100).nonzero(as_tuple=False)
            if answer_tokens.numel() > 0:
                answer_start = answer_tokens[0].item()
                for key in ("input_ids", "attention_mask", "image_mask", "video_mask"):
                    if key in gen:
                        gen[key] = gen[key][:answer_start].unsqueeze(0)
                if "position_ids" in gen:
                    gen["position_ids"] = gen["position_ids"][:, :answer_start].unsqueeze(0)
                if "pixel_values_videos" in gen:
                    pv = gen["pixel_values_videos"]
                    if pv.dim() == 2:
                        pv = pv.unsqueeze(0)
                    gen["pixel_values_videos"] = pv
            else:
                for key in ("input_ids", "attention_mask"):
                    if key in gen:
                        gen[key] = gen[key].unsqueeze(0)
        else:
            for key in ("input_ids", "attention_mask"):
                if key in gen:
                    gen[key] = gen[key].unsqueeze(0)

        return gen

    def _generate_hf(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
        sample: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        prep_t0 = time.monotonic()
        gen = self._prepare_inputs(inputs)
        prepare_inputs_ms = (time.monotonic() - prep_t0) * 1000
        if sample is not None:
            self._record_input_diagnostic(
                sample, gen["input_ids"][0].tolist(),
                getattr(self.bundle.data_processor, "last_process_diagnostic", None),
            )

        # Drop the data-processor's precomputed mrope position_ids: it is built by
        # the data processor's position_ids closure, whose layout differs from
        # stock transformers' Qwen3-VL. With position_ids absent, stock Qwen3-VL
        # computes the 3D mrope itself from {image,video}_grid_thw — the correct,
        # version-native path. (The vLLM backend never uses this; it recomputes
        # positions inside vLLM.)
        gen.pop("position_ids", None)

        # Post-ViT pooling kwargs are emitted by the data processor and consumed
        # by model.forward() via the _post_vit_target attribute (set at build
        # time by enable_post_vit_pool, see model.load_hf_model). They are
        # NOT model.generate() kwargs, so pop and propagate to the target.
        original_grid = gen.pop("_original_video_grid_thw", None)
        pool_factors = gen.pop("_post_vit_pool_factors", None)
        gen.pop("_post_vit_pool_spatial", None)
        post_vit_target = getattr(self.bundle.model, "_post_vit_target", None)
        if post_vit_target is not None and original_grid is not None:
            post_vit_target._post_vit_original_grid = original_grid
            post_vit_target._post_vit_pool_factors = pool_factors

        # Patch model to accept VLN-specific kwargs (image_mask, video_mask)
        # that model.forward() needs but generate() rejects during validation.
        # Idempotent: each _generate_hf call would otherwise wrap the previous
        # patch, causing unbounded recursion across many predict calls (online
        # inference loop, e.g. tracking websocket server, fires this 30x per
        # episode and hits Python's recursion limit).
        model = self.bundle.model
        if not getattr(model, "_lr_validate_kwargs_patched", False):
            orig_validate = model._validate_model_kwargs
            model._validate_model_kwargs = lambda kwargs: orig_validate(
                {k: v for k, v in kwargs.items() if k not in ("image_mask", "video_mask")}
            )
            model._lr_validate_kwargs_patched = True

        torch.cuda.synchronize()
        t0 = time.monotonic()

        sp = _get_sampling_params()
        do_sample = sp["temperature"] > 0.0
        gen_kwargs = dict(
            min_new_tokens=1,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.bundle.tokenizer.pad_token_id,
            eos_token_id=self.bundle.tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = sp["temperature"]
            if sp["top_p"] < 1.0:
                gen_kwargs["top_p"] = sp["top_p"]
            if sp["top_k"] > 0:
                gen_kwargs["top_k"] = sp["top_k"]

        if sp["traj_top1"]:
            from transformers import LogitsProcessorList

            allowed_ids = self._get_traj_allowed_token_ids()
            vocab_size = int(model.get_output_embeddings().weight.shape[0])
            mask = torch.full((vocab_size,), float("-inf"))
            mask[torch.tensor(allowed_ids, dtype=torch.long)] = 0.0
            mask = mask.to(device=self.bundle.device)

            def _allowed_logits_processor(input_ids, scores):
                return scores + mask

            gen_kwargs["logits_processor"] = LogitsProcessorList([_allowed_logits_processor])

        with torch.no_grad():
            generated_ids = model.generate(**gen, **gen_kwargs)

        torch.cuda.synchronize()
        latency_ms = (time.monotonic() - t0) * 1000

        input_len = gen["input_ids"].shape[1]
        new_tokens = generated_ids[0][input_len:]
        decode_t0 = time.monotonic()
        text = self.bundle.tokenizer.decode(new_tokens, skip_special_tokens=False)
        decode_ms = (time.monotonic() - decode_t0) * 1000
        self._last_generate_timings = {
            "data_prep_ms": prepare_inputs_ms,
            "prepare_inputs_ms": prepare_inputs_ms,
            "llm_ms": latency_ms,
            "decode_ms": decode_ms,
        }
        return text, latency_ms

    def _vit_forward_from_inputs(self, inputs: dict[str, Any]) -> "VitResult":
        """ViT forward + post-ViT pool from ALREADY-processed inputs. Cache bypassed.

        ``data_prep_ms`` covers only _prepare_inputs (NOT process_sample);
        ``vit_forward`` adds process_sample_ms on top.
        """
        prep_t0 = time.monotonic()
        gen = self._prepare_inputs(inputs)
        prompt_ids = gen["input_ids"][0].tolist()
        data_prep_ms = (time.monotonic() - prep_t0) * 1000

        pv = gen.get("pixel_values_videos")
        vgt = gen.get("video_grid_thw")
        original_vgt = gen.pop("_original_video_grid_thw", None)
        post_vit_pool_factors = gen.pop("_post_vit_pool_factors", None)
        post_vit_pool_spatial = gen.pop("_post_vit_pool_spatial", None)
        vit_grid = original_vgt if original_vgt is not None else vgt

        video_embeds_packed = None
        vit_ms = 0.0
        if pv is not None and vit_grid is not None:
            vit_t0 = time.monotonic()
            vit = self.bundle.model
            pv = pv.to(device=self.bundle.device, dtype=vit.dtype)
            if pv.ndim > 2:
                pv = pv.reshape(-1, pv.shape[-1])
            with torch.no_grad():
                video_embeds_packed = vit(pv, grid_thw=vit_grid.cpu())

            sf = post_vit_pool_factors if post_vit_pool_factors is not None else post_vit_pool_spatial
            run_pool = video_embeds_packed is not None and sf is not None
            if run_pool and isinstance(sf, int):
                run_pool = sf > 1
            if run_pool:
                from lightnav.processing import post_vit_spatial_pool

                merge_size = int(getattr(self.bundle.processor.video_processor, "merge_size", 2))
                video_embeds_packed, vgt, _ = post_vit_spatial_pool(
                    video_embeds_packed,
                    vit_grid.to(video_embeds_packed.device),
                    spatial_factor=sf,
                    merge_size=merge_size,
                )
            torch.cuda.synchronize()
            vit_ms = (time.monotonic() - vit_t0) * 1000

        return VitResult(
            prompt_ids=prompt_ids,
            video_embeds=None if video_embeds_packed is None else video_embeds_packed.cpu(),
            video_grid_thw=None if vgt is None else vgt.cpu(),
            timings={"data_prep_ms": data_prep_ms, "vit_ms": vit_ms},
            process_diagnostic=getattr(
                self.bundle.data_processor, "last_process_diagnostic", None,
            ),
        )

    def vit_forward(self, sample: dict[str, Any]) -> "VitResult":
        """process_sample + ViT forward + post-ViT pool for ONE request (raw sample entry point).

        Returns CPU embeds ready for vLLM. The tubelet cache is bypassed here
        (cache affects speed only, never output).
        """
        proc_t0 = time.monotonic()
        self._probe_call(
            "record_preprocess_threads", current_cpu_threads(), site="vit_forward",
        )
        inputs = self.bundle.data_processor.process_sample(
            sample, add_generation_prompt=True, validate_video_shapes=False,
        )
        self._probe_call(
            "record_processor_visual",
            inputs.get("pixel_values_videos"),
            inputs.get("video_grid_thw"),
            selection="full",
        )
        process_sample_ms = (time.monotonic() - proc_t0) * 1000
        res = self._vit_forward_from_inputs(inputs)
        res.timings["data_prep_ms"] = res.timings.get("data_prep_ms", 0.0) + process_sample_ms
        res.trace = sample.get("_rgm_trace")
        return res

    def vit_forward_batch(
        self,
        samples: list[dict[str, Any]],
        vit_caches: list[VitTubeletCache | None] | None = None,
    ) -> list["VitResult"]:
        """ViT for a batch of requests: one call per request, each through its session cache.

        When every request comes with a session ``VitTubeletCache`` and allows
        caching, each is processed via ``_vit_forward_one_with_cache`` (the cache
        self-warms: the first step of a session encodes the full window, later
        steps encode only the new tubelet). Otherwise the uncached per-request
        ``vit_forward`` is used.
        """
        if (
            self.enable_vit_cache
            and vit_caches is not None
            and len(vit_caches) == len(samples)
            and all(c is not None for c in vit_caches)
            and all(s.get("_allow_vit_cache") for s in samples)
        ):
            return [
                self._vit_forward_one_with_cache(sm, cache, slot)  # type: ignore[arg-type]
                for slot, (sm, cache) in enumerate(zip(samples, vit_caches))
            ]
        return [self.vit_forward(s) for s in samples]

    def _vit_forward_one_with_cache(
        self,
        sample: dict[str, Any],
        vit_cache: VitTubeletCache,
        slot: int = 0,
    ) -> "VitResult":
        """Process one request through its session-local ViT cache.

        The processor is told which tubelets are already cached so it patchifies
        only the misses; the cache then runs the ViT on those rows and reassembles
        the full window. ``slot`` is this request's index within the batch; it
        selects the pinned staging buffer for the embeds D2H so concurrent
        sessions in one tick do not share one (see :meth:`_embeds_to_cpu`).
        """
        proc_t0 = time.monotonic()
        frame_hw = tuple(int(v) for v in sample["video_segments"][0]["video"].shape[-2:])
        cached_sample = {
            **sample,
            "_vit_cached_keys": self._processor_vit_cached_keys(vit_cache, frame_hw),
        }
        self._probe_call(
            "record_preprocess_threads", current_cpu_threads(),
            site="vit_forward_cached",
        )
        inputs = self.bundle.data_processor.process_sample(
            cached_sample, add_generation_prompt=True, validate_video_shapes=False,
        )
        self._probe_call(
            "record_processor_visual",
            inputs.get("pixel_values_videos"),
            inputs.get("video_grid_thw"),
            selection="cache_selected_tubelets",
        )
        process_sample_ms = (time.monotonic() - proc_t0) * 1000

        prep_t0 = time.monotonic()
        gen = self._prepare_inputs(inputs)
        prepare_inputs_ms = (time.monotonic() - prep_t0) * 1000
        prompt_ids = gen["input_ids"][0].tolist()

        pv = gen.get("pixel_values_videos")
        vgt = gen.get("video_grid_thw")
        self._probe_call("record_vit_input", pv, vgt)
        if pv is None or vgt is None:
            return self.vit_forward(sample)

        original_vgt = gen.pop("_original_video_grid_thw", None)
        post_vit_pool_factors = gen.pop("_post_vit_pool_factors", None)
        post_vit_pool_spatial = gen.pop("_post_vit_pool_spatial", None)
        vit_grid = original_vgt if original_vgt is not None else vgt

        vit_t0 = time.monotonic()
        embeds, vgt_dev, cache_stats = self._compute_vit_embeds_with_cache(
            gen,
            sample,
            grid_thw_override=vit_grid,
            vit_cache=vit_cache,
        )
        self._probe_call(
            "record_vit_cache", cache_stats, len(vit_cache.cached_keys()),
        )
        torch.cuda.synchronize()
        vit_ms = (time.monotonic() - vit_t0) * 1000

        sf = post_vit_pool_factors if post_vit_pool_factors is not None else post_vit_pool_spatial
        run_pool = embeds is not None and sf is not None
        if run_pool and isinstance(sf, int):
            run_pool = sf > 1
        pool_t0 = time.monotonic()
        if run_pool:
            from lightnav.processing import post_vit_spatial_pool

            merge_size = int(getattr(self.bundle.processor.video_processor, "merge_size", 2))
            embeds, vgt_dev, _ = post_vit_spatial_pool(
                embeds,
                vit_grid.to(embeds.device),
                spatial_factor=sf,
                merge_size=merge_size,
            )
        post_vit_pool_ms = (time.monotonic() - pool_t0) * 1000

        copy_t0 = time.monotonic()
        video_embeds_cpu = None if embeds is None else self._embeds_to_cpu(embeds, slot)
        video_grid_cpu = None if vgt_dev is None else vgt_dev.cpu()
        cpu_copy_ms = (time.monotonic() - copy_t0) * 1000

        return VitResult(
            prompt_ids=prompt_ids,
            video_embeds=video_embeds_cpu,
            video_grid_thw=video_grid_cpu,
            timings={
                "process_sample_ms": process_sample_ms,
                "prepare_inputs_ms": prepare_inputs_ms,
                "vit_ms": vit_ms,
                "post_vit_pool_ms": post_vit_pool_ms,
                "cpu_copy_ms": cpu_copy_ms,
                "vit_cache_hits": float(cache_stats.get("hit", 0)),
                "vit_cache_misses": float(cache_stats.get("miss", 0)),
                "vit_cache_size": float(len(vit_cache.cached_keys())),
            },
            trace=sample.get("_rgm_trace"),
            process_diagnostic=getattr(
                self.bundle.data_processor, "last_process_diagnostic", None,
            ),
        )

    def llm_generate_batch(self, items: list["VitResult"], max_new_tokens: int) -> list[str]:
        """Batched LLM decode: one vllm.LLM.generate call for all requests."""
        from vllm import SamplingParams

        if items:
            self._probe_call(
                "record_vllm",
                items[0].prompt_ids,
                items[0].video_embeds,
                items[0].video_grid_thw,
            )
        prompt_dicts = [
            _build_prompt_dict(it.prompt_ids, it.video_embeds, it.video_grid_thw) for it in items
        ]
        self._last_vllm_prompt_diagnostics = []
        for item, prompt in zip(items, prompt_dicts):
            trace = item.trace
            ids = prompt["prompt_token_ids"]
            if not isinstance(trace, dict):
                self._last_vllm_prompt_diagnostics.append({
                    "token_count": len(ids),
                    "token_ids_sha256": token_ids_sha256(ids),
                })
                continue
            checks = memory_token_checks(self.bundle.tokenizer, ids, trace)
            self._last_vllm_prompt_diagnostics.append({
                "token_count": len(ids),
                "token_ids_sha256": token_ids_sha256(ids),
                "memory_text_present": checks["memory_text_present"],
                "instruction_text_present": checks["instruction_text_present"],
                "assistant_generation_boundary_present": (
                    checks["assistant_generation_boundary_present"]
                ),
                "accepted_records": checks["accepted_records"],
                "model_visible_evidence_ids": checks["model_visible_evidence_ids"],
                "literal_model_visible_evidence_ids": checks[
                    "literal_model_visible_evidence_ids"
                ],
            })
        sp = _get_sampling_params()
        sp_kwargs: dict[str, Any] = {
            "max_tokens": max_new_tokens,
            "temperature": sp["temperature"],
            "top_p": sp["top_p"],
        }
        if sp["top_k"] > 0:
            sp_kwargs["top_k"] = sp["top_k"]
        if sp["traj_top1"]:
            sp_kwargs["allowed_token_ids"] = self._get_traj_allowed_token_ids()
        params = SamplingParams(**sp_kwargs)

        outputs = self.vllm_engine.generate(prompt_dicts, params, use_tqdm=False)
        texts = []
        for out in outputs:
            o = out.outputs[0]
            if o.token_ids:
                texts.append(self.bundle.tokenizer.decode(list(o.token_ids), skip_special_tokens=False))
            else:
                texts.append(o.text)
        return texts

    def _compute_vit_embeds_with_cache(
        self,
        gen_inputs: dict[str, Any],
        sample: dict[str, Any],
        grid_thw_override: torch.Tensor | None = None,
        vit_cache: VitTubeletCache | None = None,
    ):
        """Compute packed video embeddings with a tubelet cache (episode cache when none is given).

        Returns ``(embeds on device, grid on device, {"hit", "miss"})``; ``(None, None, zeros)``
        when the inputs carry no video.
        """
        if "pixel_values_videos" not in gen_inputs or "video_grid_thw" not in gen_inputs:
            return None, None, {"hit": 0, "miss": 0}

        pv = gen_inputs["pixel_values_videos"]
        if pv.dim() == 3:
            pv = pv.squeeze(0)
        if pv.dim() != 2:
            raise ValueError(f"Expected pixel_values_videos as 2D tensor, got shape={tuple(pv.shape)}")

        vgt = grid_thw_override if grid_thw_override is not None else gen_inputs["video_grid_thw"]
        if vgt.dim() != 2 or vgt.shape[1] != 3:
            raise ValueError(f"Expected video_grid_thw shape (num_videos, 3), got {tuple(vgt.shape)}")

        vit = self.bundle.model
        merge_size = int(getattr(self.bundle.processor.video_processor, "merge_size", 2))

        segments = sample.get("video_segments", [])
        seg_frame_indices = [[int(x) for x in seg.get("frame_indices", [])] for seg in segments]

        pv_gpu = pv.to(device=self.bundle.device, dtype=vit.dtype)
        cache = vit_cache if vit_cache is not None else self._vit_cache
        embeds, hits, misses = cache.get_embeddings(
            pv_gpu,
            vgt.tolist(),
            seg_frame_indices,
            vit=vit,
            merge_size=merge_size,
        )
        return embeds, vgt.to(self.bundle.device), {"hit": hits, "miss": misses}


def build_engine(
    config,
    task_type: str = "vlnce",
    max_new_tokens: int | None = None,
) -> tuple[VLNInferenceEngine, ModelBundle]:
    """
    Build a VLNInferenceEngine from an InferenceConfig.

    ``task_type`` is the ``eval_config.json`` ``tasks[]`` key ("vlnce" for VLN,
    "trackvla" for tracking). Returns (engine, bundle) so callers can read the
    resolved processing params from the bundle.
    """
    from lightnav.inference.model import load_hf_model, load_vllm_local

    max_tok = max_new_tokens if max_new_tokens is not None else config.max_new_tokens
    backend = config.backend

    if backend == "vllm_local":
        bundle, llm = load_vllm_local(config, task_type=task_type)
        engine = VLNInferenceEngine(
            bundle,
            backend="vllm_local",
            vllm_engine=llm,
            max_new_tokens=max_tok,
            aspect_mode=config.aspect_mode,
            vit_cache_entries=config.vit_cache_entries,
        )
    elif backend == "hf":
        bundle = load_hf_model(config, task_type=task_type)
        engine = VLNInferenceEngine(
            bundle,
            backend="hf",
            max_new_tokens=max_tok,
            aspect_mode=config.aspect_mode,
        )
    else:
        raise ValueError(f"Unknown backend: {backend!r} (expected 'hf' or 'vllm_local')")

    return engine, bundle
