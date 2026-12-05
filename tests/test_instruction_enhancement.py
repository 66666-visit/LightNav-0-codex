"""CPU unit and integration tests for P2 adaptive prompt enhancement."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightnav.cli.eval_habitat import build_parser, config_from_args
from lightnav.habitat.policy import TrajVocabVLNCEPolicy
from lightnav.habitat.runner import HabitatEvalConfig, build_velocity_policy
from lightnav.inference.policies import NavigationPolicy
from lightnav.inference.samples import build_vln_traj_sample
from lightnav.inference.token_diagnostics import memory_token_checks
from lightnav.instruction_enhancement import (
    HARD_MAX_GUIDANCE_TOKENS,
    INSTRUCTION_ENHANCEMENT_MODES,
    STATIC_UNIFORM_GUIDANCE,
    enhance_instruction,
    validate_semantic_guard,
)
from lightnav.memory.instruction_landmarks import parse_instruction_landmarks
from lightnav.memory.local_graph_config import LocalGraphConfig
from lightnav.memory.manager import MemoryManager
from lightnav.memory.memory_writer import MockSceneExtractor
from lightnav.memory.schemas import DetectedObject, SceneExtraction
from lightnav.prompts import (
    UNIFIED_TRAJ_PROMPT_TEMPLATE,
    apply_prompt_guidance,
    to_rvq_prompt,
)

EP1003_INSTRUCTION = (
    "Walk past the counters and exit the kitchen. "
    "Wait next to the landscape painting on the wall. "
)
EP316_INSTRUCTION = (
    "Walk up the stairs and go straight. "
    "Stop next to the recliner that is next to the fireplace. "
)
EP573_INSTRUCTION = (
    "Walk past the refrigerator and out of the kitchen. "
    "Enter the second bedroom on the right. "
    "Stop near the foot of the bed with a gray comforter."
)
EP1250_INSTRUCTION = (
    "Exit the dining room through the double doors on the far right. "
    "Stop outside the doors and wait."
)
EP625_INSTRUCTION = (
    'Wall through the room to the next set of doors. '
    'You will see a gray plaque saying "SALA XVI" on the floor to your left. '
    "If you don't, you went the wrong way. Turn around and go the correct way."
)
EP1697_INSTRUCTION = (
    "Walk through the room without the red carpet and through the next door into the room "
    "where there is a red carpet path again. Turn right on the patha nd continue on the path "
    "and stop in the next doorway, next to a rectangular table covered in red cloth."
)

# Verified SHA256 hashes from AutoDL F6 recovery_f6_20261204_142844 (A) and prompt_stop_B (B).
EP1003_A_PROMPT_SHA256 = "af1ef7add11687172d1d93216afe6ffad314314a69f9c6a102bf6b72fe1a9180"
EP1003_B_PROMPT_SHA256 = "017735a6b3e646352953060aa4ba570e7ddc47d67f1d5c0c08e835e77d1f5e92"


class _WordTokenizer:
    """Deterministic toy tokenizer preserving exact roundtrip decode for tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(tid) for tid in token_ids)


class _SubwordTokenizer:
    """Whitespace/punctuation tokenizer mimicking subword counts."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))


class _FakeDataProcessor:
    def __init__(self, *, tokenizer, model_max_length: int = 2560, video_token_overhead: int = 120):
        self.tokenizer = tokenizer
        self.model_max_length = model_max_length
        self.video_token_overhead = video_token_overhead

    def process_sample(self, sample: dict, *, add_generation_prompt: bool = True, validate_video_shapes: bool = False):
        del add_generation_prompt, validate_video_shapes
        prompt = sample["conversations"][0]["value"]
        text_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False))
        total = text_tokens + self.video_token_overhead
        ids = torch.arange(total, dtype=torch.long)
        labels = torch.full((total,), -100, dtype=torch.long)
        return {"input_ids": ids, "labels": labels}


class _FakeEngine:
    def __init__(
        self,
        *,
        slowfast: bool = False,
        action_method: str = "flat",
        model_max_length: int = 2560,
        max_new_tokens: int = 64,
        video_token_overhead: int = 120,
        reject_guidance_length_once: bool = False,
        use_char_tokenizer: bool = False,
    ) -> None:
        tokenizer = _WordTokenizer() if use_char_tokenizer else _SubwordTokenizer()
        data_processor = _FakeDataProcessor(
            tokenizer=tokenizer,
            model_max_length=model_max_length,
            video_token_overhead=video_token_overhead,
        )
        tiers = (
            [
                {"name": "current", "age_lo": 0, "age_hi": 1, "mode": "dense", "pool_spatial": 1, "pool_mode": "avg"},
                {"name": "fast", "age_lo": 2, "age_hi": 33, "mode": "dense", "pool_spatial": 2, "pool_mode": "avg"},
            ]
            if slowfast
            else None
        )
        self.bundle = SimpleNamespace(
            video_size=(4, 4),
            video_fps=4,
            num_history_frames=2,
            pool_enable=False,
            pool_spatial=1,
            pool_mode="avg",
            slowfast_tiers=tiers,
            predict_horizon=10 if action_method == "rvq" else 1,
            action_method=action_method,
            max_seq_len=model_max_length,
            tokenizer=tokenizer,
            data_processor=data_processor,
        )
        self.backend = "hf"
        self.max_new_tokens = max_new_tokens
        self.samples: list[dict] = []
        self.generate_from_frames_calls: list[dict] = []
        self.last_input_diagnostic: dict | None = None
        self.last_prompt_chars = 0
        self.reject_guidance_length_once = reject_guidance_length_once
        self._rejected_once = False

    def reset_episode_state(self) -> None:
        pass

    def generate(self, sample: dict) -> tuple[str, float]:
        prompt = sample["conversations"][0]["value"]
        if (
            self.reject_guidance_length_once
            and not self._rejected_once
            and STATIC_UNIFORM_GUIDANCE in prompt
        ):
            self._rejected_once = True
            raise ValueError("processor input length exceeded")
        self.samples.append(sample)
        trace = sample.get("_rgm_trace", {})
        memory_text = trace.get("memory_text", "")
        if isinstance(self.bundle.tokenizer, _WordTokenizer):
            ids = self.bundle.tokenizer.encode(prompt, add_special_tokens=False)
            checks = memory_token_checks(self.bundle.tokenizer, ids, trace) if trace else {}
            visible = bool(checks.get("memory_text_present"))
            visible_ids = list(checks.get("model_visible_evidence_ids", []))
            instr_present = checks.get("instruction_text_present")
        else:
            ids = self.bundle.tokenizer.encode(prompt, add_special_tokens=False)
            visible = bool(memory_text and memory_text in prompt)
            visible_ids = [
                eid
                for rec in trace.get("accepted_records", [])
                for eid in rec["evidence_ids"]
            ] if visible else []
            instr_present = True
        self.last_input_diagnostic = {
            "final_token_ids_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "final_token_ids": ids,
            "final_token_count": len(ids),
            "memory_text_present_in_final_tokens": visible,
            "original_instruction_present_in_final_tokens": instr_present,
            "model_visible_evidence_ids": visible_ids,
            "injected_memory_tokens": None,
        }
        self.last_prompt_chars = len(prompt)
        return "<traj_1>", 1.0

    def generate_from_frames(self, video, instruction, *, predict_horizon, frame_ids, task_type):
        self.generate_from_frames_calls.append({
            "instruction": instruction,
            "predict_horizon": predict_horizon,
            "frame_ids": list(frame_ids),
            "task_type": task_type,
        })
        sample = build_vln_traj_sample(video, instruction, frame_ids, self.bundle)
        return self.generate(sample)


@pytest.fixture(autouse=True)
def _small_video(monkeypatch):
    monkeypatch.setattr(
        NavigationPolicy,
        "_convert_frame",
        lambda self, frame: torch.full((3, 4, 4), float(frame[0, 0, 0])),
    )


def _make_obs(instruction: str, step: int = 0) -> dict:
    return {
        "rgb": np.full((8, 8, 3), step + 1, dtype=np.uint8),
        "instruction": instruction,
    }


def _make_centroids() -> np.ndarray:
    arr = np.zeros((4, 1, 3), dtype=np.float32)
    arr[1, 0] = [0.25, 0.0, 0.0]
    return arr


# ---------------------------------------------------------------------------
# 1. Exact E0 / E1 equivalence & P2 slot contract
# ---------------------------------------------------------------------------


def test_e0_off_and_e1_static_uniform_match_exact_f6_and_b_group_hashes():
    bundle = SimpleNamespace(
        video_fps=4,
        predict_horizon=10,
        action_method="rvq",
        slowfast_tiers=[
            {"name": "current", "age_lo": 0, "age_hi": 1, "mode": "dense", "pool_spatial": 1, "pool_mode": "avg"},
        ],
    )
    video = torch.zeros((1, 3, 4, 4), dtype=torch.float32)

    res_e0 = enhance_instruction(EP1003_INSTRUCTION, "off")
    assert res_e0.guidance == ""
    sample_e0 = build_vln_traj_sample(video, EP1003_INSTRUCTION, [0], bundle, prompt_guidance=res_e0.guidance)
    prompt_e0 = sample_e0["conversations"][0]["value"]
    assert hashlib.sha256(prompt_e0.encode("utf-8")).hexdigest() == EP1003_A_PROMPT_SHA256

    res_e1 = enhance_instruction(EP1003_INSTRUCTION, "static_uniform")
    assert res_e1.guidance == STATIC_UNIFORM_GUIDANCE
    sample_e1 = build_vln_traj_sample(video, EP1003_INSTRUCTION, [0], bundle, prompt_guidance=res_e1.guidance)
    prompt_e1 = sample_e1["conversations"][0]["value"]
    assert hashlib.sha256(prompt_e1.encode("utf-8")).hexdigest() == EP1003_B_PROMPT_SHA256


def test_all_modes_share_p2_slot_and_preserve_task_tag_and_rvq_output():
    bundle = SimpleNamespace(
        video_fps=4,
        predict_horizon=10,
        action_method="rvq",
        slowfast_tiers=[
            {"name": "current", "age_lo": 0, "age_hi": 1, "mode": "dense", "pool_spatial": 1, "pool_mode": "avg"},
        ],
    )
    video = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    progress_marker = "You may be at the beginning, middle, or end of the task. "
    rvq_tail = "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. "

    for mode in INSTRUCTION_ENHANCEMENT_MODES:
        for instr in (EP316_INSTRUCTION, EP1003_INSTRUCTION, EP573_INSTRUCTION, EP1250_INSTRUCTION):
            res = enhance_instruction(instr, mode)
            sample = build_vln_traj_sample(video, instr, [0], bundle, prompt_guidance=res.guidance)
            prompt = sample["conversations"][0]["value"]
            assert f"<navigation_task>{instr}</navigation_task>" in prompt
            assert prompt.count("<navigation_task>") == 1
            assert prompt.count("</navigation_task>") == 1
            assert prompt.endswith(rvq_tail)
            if res.guidance:
                idx_progress = prompt.index(progress_marker) + len(progress_marker)
                idx_tail = prompt.index(rvq_tail)
                between = prompt[idx_progress:idx_tail]
                assert between == f"{res.guidance} "


def test_apply_prompt_guidance_rejects_special_tags_and_format_braces():
    for bad in (
        "Look for <video> ahead.",
        "Stop </navigation_task> now.",
        "Emit <act_l0_1>.",
        "Use {task} here.",
        "Line one\nLine two",
    ):
        with pytest.raises(ValueError):
            apply_prompt_guidance(UNIFIED_TRAJ_PROMPT_TEMPLATE, bad)

    # Valid guidance preserves to_rvq_prompt compatibility.
    tmpl = apply_prompt_guidance(UNIFIED_TRAJ_PROMPT_TEMPLATE, "Stop once positioned outside the doors.")
    rvq = to_rvq_prompt(tmpl)
    assert rvq.endswith("Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. ")


# ---------------------------------------------------------------------------
# 2. Semantic Guard: conditional, check landmark, spatial prepositions, negation, simple
# ---------------------------------------------------------------------------


def test_semantic_guard_conditional_and_check_landmark_fallback():
    for mode in ("adaptive_seq", "adaptive_spatial", "adaptive_stop", "adaptive_full"):
        res = enhance_instruction(EP625_INSTRUCTION, mode)
        assert res.guidance == ""
        assert res.fallback_reason == "conditional_branching_preserved"
        assert "plaque" not in res.guidance.lower()
        assert "turn around" not in res.guidance.lower()

    # Check clause without explicit stop target also falls back cleanly.
    check_only = "Walk down the hall. You will see a blue door on your left."
    res_check = enhance_instruction(check_only, "adaptive_full")
    assert res_check.guidance == ""
    assert res_check.fallback_reason == "check_clause_without_explicit_stop"


def test_semantic_guard_preserves_exact_stop_prepositions_and_no_unconditional_not_past_it():
    # near -> stays near, never rewritten to next to, no "past it"
    r573 = enhance_instruction(EP573_INSTRUCTION, "adaptive_full")
    assert r573.guidance != ""
    assert "near" in r573.guidance.lower()
    assert "next to" not in r573.guidance.lower()
    assert "past it" not in r573.guidance.lower()
    assert r573.guidance_tokens <= HARD_MAX_GUIDANCE_TOKENS

    # outside -> stays outside, never next to, no "past it"
    r1250 = enhance_instruction(EP1250_INSTRUCTION, "adaptive_full")
    assert r1250.guidance != ""
    assert "outside" in r1250.guidance.lower()
    assert "next to" not in r1250.guidance.lower()
    assert "past it" not in r1250.guidance.lower()
    assert r1250.guidance_tokens <= HARD_MAX_GUIDANCE_TOKENS

    # inside -> stays inside, never next to, no "past it"
    r_inside = enhance_instruction(
        "Walk through the living room and stop inside the bathroom.", "adaptive_full",
    )
    assert r_inside.guidance != ""
    assert "inside" in r_inside.guidance.lower()
    assert "next to" not in r_inside.guidance.lower()
    assert "past it" not in r_inside.guidance.lower()

    # beside -> stays beside, never rewritten to next to
    r_beside = enhance_instruction(
        "Go down the hallway and stop beside the wooden desk.", "adaptive_full",
    )
    assert r_beside.guidance != ""
    assert "beside" in r_beside.guidance.lower()
    assert "next to" not in r_beside.guidance.lower()

    # Single-stage next to (no prior travel) -> must NOT attach "past it"
    r_single_adj = enhance_instruction(
        "Stop next to the large armchair with the floral cushion.", "adaptive_stop",
    )
    assert r_single_adj.guidance != ""
    assert "next to" in r_single_adj.guidance.lower()
    assert "past it" not in r_single_adj.guidance.lower()


def test_semantic_guard_preserves_negation_and_passes_through_simple_instructions():
    # Negation in Ep 1697 must be preserved verbatim.
    r1697 = enhance_instruction(EP1697_INSTRUCTION, "adaptive_full")
    assert r1697.guard_passed
    assert r1697.guidance_tokens <= HARD_MAX_GUIDANCE_TOKENS
    if r1697.guidance:
        assert "without the red carpet" in r1697.guidance.lower()
        assert "patha" not in r1697.guidance.lower()

    # Simple short instructions pass through unchanged (0 token delta).
    for simple in ("Walk straight and stop.", "Turn left and enter the bedroom."):
        r = enhance_instruction(simple, "adaptive_full")
        assert r.guidance == ""
        assert r.triggered_rules == ("NONE_SIMPLE",)
        assert r.guidance_tokens == 0


def test_semantic_guard_enforces_hard_35_token_cap():
    # Inflating tokenizer forces every candidate > 35 tokens -> clean fallback.
    res = enhance_instruction(
        EP316_INSTRUCTION,
        "adaptive_full",
        token_counter=lambda text: len(text.split()) * 5,
    )
    assert res.guidance == ""
    assert res.triggered_rules == ("FALLBACK",)
    assert res.fallback_reason is not None and "guidance_exceeds_hard_token_cap" in res.fallback_reason

    # Direct guard check rejects rewritten preposition & dropped negation.
    struct = enhance_instruction(EP573_INSTRUCTION, "adaptive_full").structure
    ok, reason = validate_semantic_guard(
        raw_instruction=EP573_INSTRUCTION,
        structure=struct,
        guidance="Stop next to the bed and do not walk past it.",
        triggered_rules=("STOP",),
        grounded_spans=["bed"],
        token_count=10,
    )
    assert not ok
    assert reason is not None


# ---------------------------------------------------------------------------
# 3. Policy integration: off equivalence, Memory invariance, caching, reset,
#    RNG/thread invariance, and full-prompt context budget fallback
# ---------------------------------------------------------------------------


def _build_c_style_policy(
    engine: _FakeEngine,
    *,
    mode: str,
    memory_enabled: bool = True,
    detected_label: str = "counters",
) -> TrajVocabVLNCEPolicy:
    manager = None
    if memory_enabled:
        detections = {
            step: SceneExtraction(
                objects=[detected_label],
                detections=[DetectedObject(detected_label, 0.95, (1.0, 1.0, 5.0, 5.0))],
                confidence=0.95,
                source="fake_l1",
            )
            for step in range(5)
        }
        extractor = MockSceneExtractor(detections)
        manager = MemoryManager(
            strategy="hierarchical",
            layers=("short", "mid", "long"),
            extractor=extractor,
            local_graph_config=LocalGraphConfig(enabled=True, scope="episode_local"),
            prompt_mode="l1_original_only",
        )
    return TrajVocabVLNCEPolicy(
        engine,
        _make_centroids(),
        dt=0.25,
        lin_vel_range=(0.0, 1.0),
        ang_vel_range=(-30.0, 30.0),
        num_history_frames=2,
        memory_enabled=memory_enabled,
        memory_manager=manager,
        memory_prompt_mode="l1_original_only" if memory_enabled else "legacy",
        instruction_enhancement_mode=mode,
    )


def test_policy_off_mode_is_identical_to_f6_baseline_with_and_without_memory():
    # Without memory: off mode keeps calling engine.generate_from_frames directly.
    eng_off_nomem = _FakeEngine()
    pol_off_nomem = _build_c_style_policy(eng_off_nomem, mode="off", memory_enabled=False)
    pol_off_nomem.reset(_make_obs(EP1003_INSTRUCTION))
    pol_off_nomem.act(_make_obs(EP1003_INSTRUCTION, step=0))
    assert len(eng_off_nomem.generate_from_frames_calls) == 1
    assert pol_off_nomem.prompt_guidance == ""

    # With memory (C-style l1_original_only): exact match to default policy (no enhancement arg).
    eng_default = _FakeEngine(use_char_tokenizer=True)
    pol_default = _build_c_style_policy(eng_default, mode="off", memory_enabled=True)
    pol_default.reset(_make_obs(EP1003_INSTRUCTION), memory_episode_id="1003", memory_scene_id="s1")
    pol_default.act(_make_obs(EP1003_INSTRUCTION, step=0))

    assert "instruction_enhancement" not in (pol_default.last_memory_diagnostic or {})
    assert eng_default.samples[0]["conversations"][0]["value"] == pol_default.last_prompt_text


def test_policy_memory_input_and_landmarks_identical_between_off_and_enhanced():
    eng_off = _FakeEngine(use_char_tokenizer=True)
    pol_off = _build_c_style_policy(eng_off, mode="off", memory_enabled=True, detected_label="counters")

    eng_enh = _FakeEngine(use_char_tokenizer=True)
    pol_enh = _build_c_style_policy(eng_enh, mode="adaptive_full", memory_enabled=True, detected_label="counters")

    pol_off.reset(_make_obs(EP1003_INSTRUCTION), memory_episode_id="1003", memory_scene_id="s1")
    pol_enh.reset(_make_obs(EP1003_INSTRUCTION), memory_episode_id="1003", memory_scene_id="s1")

    pol_off.act(_make_obs(EP1003_INSTRUCTION, step=0))
    pol_enh.act(_make_obs(EP1003_INSTRUCTION, step=0))

    # Memory manager receives exact unmodified original instruction in both arms.
    assert pol_off.instruction == EP1003_INSTRUCTION
    assert pol_enh.instruction == EP1003_INSTRUCTION
    assert pol_off.memory_manager.working.state.instruction == EP1003_INSTRUCTION
    assert pol_enh.memory_manager.working.state.instruction == EP1003_INSTRUCTION
    assert parse_instruction_landmarks(pol_off.memory_manager.working.state.instruction) == (
        parse_instruction_landmarks(pol_enh.memory_manager.working.state.instruction)
    )

    # Identical Memory text injected right after </navigation_task>. in both arms.
    assert pol_off.last_memory_text != ""
    assert pol_enh.last_memory_text == pol_off.last_memory_text
    assert pol_enh.last_memory_diagnostic["actual_injection"] is True
    # token_diagnostics confirms original_instruction_present_in_final_tokens == True without editing token_diagnostics.py!
    assert eng_enh.last_input_diagnostic["original_instruction_present_in_final_tokens"] is True
    assert eng_enh.last_input_diagnostic["memory_text_present_in_final_tokens"] is True
    # And the P2 guidance is present after the progress sentence and after memory.
    assert pol_enh.prompt_guidance in pol_enh.last_prompt_text
    assert f"<navigation_task>{EP1003_INSTRUCTION}</navigation_task>" in pol_enh.last_prompt_text


def test_policy_caches_guidance_once_per_episode_and_clears_across_episodes():
    eng = _FakeEngine()
    pol = _build_c_style_policy(eng, mode="adaptive_full", memory_enabled=True)

    pol.reset(_make_obs(EP316_INSTRUCTION), memory_episode_id="316", memory_scene_id="s1")
    assert pol._instruction_enhancement_calls == 1
    cached_guidance = pol.prompt_guidance
    assert cached_guidance != ""

    # Multiple steps within the same episode reuse cached guidance without re-running enhancer.
    for step in range(4):
        pol.act(_make_obs(EP316_INSTRUCTION, step=step))
    assert pol._instruction_enhancement_calls == 1
    assert all(cached_guidance in s["conversations"][0]["value"] for s in eng.samples)

    # close_episode clears cached guidance completely.
    pol.close_episode()
    assert pol.prompt_guidance == ""
    assert pol.instruction_enhancement_info is None

    # Next episode with conditional fallback must NOT inherit previous episode's guidance.
    pol.reset(_make_obs(EP625_INSTRUCTION), memory_episode_id="625", memory_scene_id="s2")
    assert pol._instruction_enhancement_calls == 2
    assert pol.prompt_guidance == ""
    pol.act(_make_obs(EP625_INSTRUCTION, step=0))
    assert cached_guidance not in eng.samples[-1]["conversations"][0]["value"]


def test_enhancement_preserves_torch_cpu_threads_and_global_rng_state():
    threads_before = torch.get_num_threads()
    py_state_before = random.getstate()
    np_state_before = np.random.get_state()
    torch_state_before = torch.get_rng_state()

    for mode in INSTRUCTION_ENHANCEMENT_MODES:
        enhance_instruction(EP316_INSTRUCTION, mode)
        enhance_instruction(EP1003_INSTRUCTION, mode)
        enhance_instruction(EP625_INSTRUCTION, mode)

    eng = _FakeEngine()
    pol = _build_c_style_policy(eng, mode="adaptive_full", memory_enabled=False)
    pol.reset(_make_obs(EP316_INSTRUCTION))

    assert torch.get_num_threads() == threads_before
    assert random.getstate() == py_state_before
    assert np.array_equal(np.random.get_state()[1], np_state_before[1])
    assert torch.equal(torch.get_rng_state(), torch_state_before)


def test_full_prompt_context_budget_guard_falls_back_cleanly():
    # Compute base prompt token count without guidance for EP1003 on _SubwordTokenizer.
    probe_engine = _FakeEngine(model_max_length=2560, max_new_tokens=64, video_token_overhead=120)
    base_sample = build_vln_traj_sample(
        torch.zeros((1, 3, 4, 4)), EP1003_INSTRUCTION, [0], probe_engine.bundle,
    )
    base_words = len(base_sample["conversations"][0]["value"].split())
    # Set model_max_length tight enough that base_prompt + video(120) + gen(64) + margin(1) fits,
    # while adding P2 guidance (+22 words) overflows the full-prompt context budget!
    tight_limit = base_words + 120 + 64 + 1 + 5

    eng = _FakeEngine(model_max_length=tight_limit, max_new_tokens=64, video_token_overhead=120)
    pol = _build_c_style_policy(eng, mode="adaptive_full", memory_enabled=True)
    pol.reset(_make_obs(EP1003_INSTRUCTION), memory_episode_id="1003", memory_scene_id="s1")
    assert pol.prompt_guidance != ""

    pol.act(_make_obs(EP1003_INSTRUCTION, step=0))
    # Guidance must have fallen back due to full-prompt context budget overflow.
    enh_diag = pol.last_memory_diagnostic["instruction_enhancement"]
    assert enh_diag["guidance_budget_fallback"] is True
    assert enh_diag["fallback_reason"] == "full_prompt_context_budget_exceeded"
    assert pol.prompt_guidance not in eng.samples[0]["conversations"][0]["value"]
    assert f"<navigation_task>{EP1003_INSTRUCTION}</navigation_task>" in eng.samples[0]["conversations"][0]["value"]

    # Also test runtime processor-length ValueError fallback when memory context is None.
    eng_rej = _FakeEngine(reject_guidance_length_once=True)
    pol_rej = _build_c_style_policy(
        eng_rej, mode="static_uniform", memory_enabled=True, detected_label="unrelated_object",
    )
    pol_rej.reset(_make_obs(EP1003_INSTRUCTION), memory_episode_id="1003", memory_scene_id="s1")
    pol_rej.act(_make_obs(EP1003_INSTRUCTION, step=0))
    assert pol_rej.last_memory_diagnostic["instruction_enhancement"]["guidance_budget_fallback"] is True
    assert STATIC_UNIFORM_GUIDANCE not in eng_rej.samples[0]["conversations"][0]["value"]


# ---------------------------------------------------------------------------
# 4. CLI, Config & Offline 88-episode Audit Script
# ---------------------------------------------------------------------------


def test_cli_and_config_wire_instruction_enhancement_mode(tmp_path: Path):
    parser = build_parser()
    for mode in INSTRUCTION_ENHANCEMENT_MODES:
        args = parser.parse_args(["--model_path", "/tmp/ckpt", "--instruction_enhancement_mode", mode])
        cfg = config_from_args(args)
        assert cfg.instruction_enhancement_mode == mode

    # Default is off.
    default_cfg = config_from_args(parser.parse_args(["--model_path", "/tmp/ckpt"]))
    assert default_cfg.instruction_enhancement_mode == "off"

    with pytest.raises(ValueError):
        HabitatEvalConfig(model_path="/tmp/ckpt", instruction_enhancement_mode="invalid_mode")

    # build_velocity_policy forwards instruction_enhancement_mode cleanly.
    centroids_file = tmp_path / "centroids.npy"
    np.save(centroids_file, _make_centroids())
    eng = _FakeEngine()
    cfg = HabitatEvalConfig(
        model_path="/tmp/ckpt",
        traj_vocab_path=str(centroids_file),
        instruction_enhancement_mode="adaptive_full",
    )
    pol = build_velocity_policy(
        cfg,
        eng,
        eng.bundle,
        {
            "habitat_time_step": 0.25,
            "lin_vel_range": (0.0, 1.0),
            "ang_vel_range": (-30.0, 30.0),
        },
    )
    assert pol.instruction_enhancement_mode == "adaptive_full"


def test_offline_audit_script_strips_labels_and_writes_artifacts(tmp_path: Path):
    # Create a synthetic dataset + manifest containing forbidden GT/label fields to verify stripping.
    manifest_path = tmp_path / "manifest.json"
    dataset_path = tmp_path / "val_unseen.json"
    blind_out = tmp_path / "blind_88.json"
    audit_out = tmp_path / "audit_out"

    manifest_path.write_text(
        json.dumps({
            "episodes": [
                {"scene_id": "mp3d/s1/s1.glb", "habitat_episode_id": "316"},
                {"scene_id": "mp3d/s2/s2.glb", "habitat_episode_id": "1003"},
                {"scene_id": "mp3d/s3/s3.glb", "habitat_episode_id": "625"},
            ]
        }),
        encoding="utf-8",
    )
    dataset_path.write_text(
        json.dumps({
            "episodes": [
                {
                    "episode_id": 316,
                    "scene_id": "data/scene_datasets/mp3d/s1/s1.glb",
                    "instruction": {"instruction_text": EP316_INSTRUCTION},
                    "goals": [{"position": [1.0, 2.0, 3.0]}],
                    "reference_path": [[0.0, 0.0, 0.0]],
                    "success": 0.0,
                },
                {
                    "episode_id": 1003,
                    "scene_id": "data/scene_datasets/mp3d/s2/s2.glb",
                    "instruction": {"instruction_text": EP1003_INSTRUCTION},
                    "goals": [{"position": [4.0, 5.0, 6.0]}],
                    "reference_path": [[1.0, 1.0, 1.0]],
                    "success": 0.0,
                },
                {
                    "episode_id": 625,
                    "scene_id": "data/scene_datasets/mp3d/s3/s3.glb",
                    "instruction": {"instruction_text": EP625_INSTRUCTION},
                    "goals": [{"position": [7.0, 8.0, 9.0]}],
                    "reference_path": [[2.0, 2.0, 2.0]],
                    "success": 1.0,
                },
            ]
        }),
        encoding="utf-8",
    )

    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_prompt_enhancement_88.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest_path),
            "--data-path",
            str(dataset_path),
            "--export-blind-instructions",
            str(blind_out),
            "--modes",
            "off",
            "static_uniform",
            "adaptive_full",
            "--output-dir",
            str(audit_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "audited 3 episodes" in proc.stdout

    blind_payload = json.loads(blind_out.read_text(encoding="utf-8"))
    assert blind_payload["contains_eval_labels"] is False
    assert blind_payload["contains_gt_paths_or_goals"] is False
    for ep in blind_payload["episodes"]:
        assert set(ep.keys()) == {"episode_id", "scene_id", "instruction_text"}

    jsonl_rows = [
        json.loads(line)
        for line in (audit_out / "audit_88.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(jsonl_rows) == 9  # 3 episodes x 3 modes
    assert all(row["semantic_drift_or_new_fact"] == "PASS" for row in jsonl_rows)
    assert all(row["full_prompt_budget_ok"] is True for row in jsonl_rows)
    assert (audit_out / "audit_88.csv").is_file()
    assert (audit_out / "audit_88.md").is_file()


# ---------------------------------------------------------------------------
# 5. E4-Selective (adaptive_spatial_selective): gate invariants, multi-direction
#    handling, runtime budget fallback, and episode-level diagnostics persistence
# ---------------------------------------------------------------------------


def test_selective_spatial_accept_is_verbatim_e3_and_reject_is_exact_f6():
    accepted_cases = (
        "Exit the studio through the doorway to the right. Continue down the corridor and wait by the bench.",
        "With the large window on your left, walk forward down the hallway and enter the dining area.",
        "Walk past the shelf and down the corridor to the left of the double doors. Stop at the desk.",
    )
    rejected_cases = (
        # Final target emphasis (role == "final"): must be rejected even if early clause also has a side cue.
        "Walk around the chairs on the right, then go straight. Stop behind the first lectern.",
        # Late clause (clause_index >= 2) egocentric cue.
        "Exit the lounge. Walk past the bookcase. Enter the hallway on the right. Wait at the desk.",
        # Pure ordinal noun phrase.
        "Exit the office. Turn left into the second doorway. Wait near the lamp.",
        # Surface attribute (not egocentric lateral/orientation).
        "Walk down the corridor past two vases on the floor. Enter the study and wait.",
        # Negation instruction.
        "Walk through the room without the green rug and enter the hallway. Stop by the door.",
        # Conditional branch.
        "Walk down the hall. If you see a blue painting on the left, turn around and go back.",
        # Dangling referent after 'of'.
        "Walk to the bottom of the stairs to the left of this point. Continue to the archway.",
        # Cross-constituent / quoted OCR span.
        "Turn left and climb the steps. Turn right at door across from the word 'STUDIO' into lounge. Stop at sofa.",
        # Malformed stacked preposition typo.
        "Go straight and turn right in front of the towards the wooden cabinet. Enter the room and wait.",
    )

    bundle = SimpleNamespace(
        video_fps=4,
        predict_horizon=10,
        action_method="rvq",
        slowfast_tiers=[
            {"name": "current", "age_lo": 0, "age_hi": 1, "mode": "dense", "pool_spatial": 1, "pool_mode": "avg"},
        ],
    )
    video = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    rvq_tail = "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. "

    for instr in accepted_cases:
        res_e3 = enhance_instruction(instr, "adaptive_spatial")
        res_sel = enhance_instruction(instr, "adaptive_spatial_selective")
        assert res_e3.guidance != ""
        assert res_sel.guidance == res_e3.guidance
        assert res_sel.guidance_tokens == res_e3.guidance_tokens
        assert res_sel.selective_gate is not None
        assert res_sel.selective_gate.accepted is True
        assert res_sel.selective_gate.e3_candidate_guidance == res_e3.guidance
        assert res_sel.selective_gate.rejection_reasons == ()
        assert all(res_sel.selective_gate.gate_checks.values())

        sample = build_vln_traj_sample(video, instr, [0], bundle, prompt_guidance=res_sel.guidance)
        prompt = sample["conversations"][0]["value"]
        assert f"<navigation_task>{instr}</navigation_task>" in prompt
        assert prompt.endswith(rvq_tail)

    for instr in rejected_cases:
        res_off = enhance_instruction(instr, "off")
        res_sel = enhance_instruction(instr, "adaptive_spatial_selective")
        assert res_sel.guidance == ""
        assert res_sel.guidance_tokens == 0
        assert res_sel.selective_gate is not None
        assert res_sel.selective_gate.accepted is False
        assert len(res_sel.selective_gate.rejection_reasons) >= 1

        sample_off = build_vln_traj_sample(video, instr, [0], bundle, prompt_guidance=res_off.guidance)
        sample_sel = build_vln_traj_sample(video, instr, [0], bundle, prompt_guidance=res_sel.guidance)
        assert sample_sel["conversations"][0]["value"] == sample_off["conversations"][0]["value"]


def test_selective_spatial_checks_actual_selected_e3_constraint_not_other_clause():
    # Clause 0 has a valid early egocentric cue ("on the right"), BUT Clause 2 has a final
    # spatial target ("behind the first desk"), so E3 actually selects the final target.
    # Selective gate MUST reject based on E3's actual selected constraint, never Clause 0.
    instr = "Exit through the door on the right. Go straight down the hall. Stop behind the first desk."
    res_e3 = enhance_instruction(instr, "adaptive_spatial")
    assert res_e3.guidance.startswith("Identify the exact destination:")

    res_sel = enhance_instruction(instr, "adaptive_spatial_selective")
    assert res_sel.guidance == ""
    assert res_sel.selective_gate is not None
    assert res_sel.selective_gate.accepted is False
    assert res_sel.selective_gate.role == "final"
    assert res_sel.selective_gate.e3_candidate_guidance == res_e3.guidance
    assert "final_target_emphasis_rejected" in res_sel.selective_gate.rejection_reasons


def test_selective_spatial_multi_direction_action_reference_and_stage_semantics():
    # 1) Orientation anchor on right + subsequent forward/left motion: NOT a conflict.
    anchor_then_left = (
        "With the wide window to your right, head forward and to your left toward the stairs. "
        "Continue past the stairs and enter the room ahead."
    )
    r_anchor = enhance_instruction(anchor_then_left, "adaptive_spatial_selective")
    assert r_anchor.selective_gate is not None
    assert r_anchor.selective_gate.accepted is True
    assert r_anchor.guidance == enhance_instruction(anchor_then_left, "adaptive_spatial").guidance

    # 2) Early Clause 0 left + later Clause 2 right: stage-ordered, NOT a conflict.
    early_left_later_right = (
        "Walk through the archway to the left. Go straight down the corridor. "
        "Turn right at the staircase and wait by the bench."
    )
    r_staged = enhance_instruction(early_left_later_right, "adaptive_spatial_selective")
    assert r_staged.selective_gate is not None
    assert r_staged.selective_gate.accepted is True
    assert r_staged.guidance == enhance_instruction(early_left_later_right, "adaptive_spatial").guidance

    # 3) Prior Clause 0 opposite turn (right) before Clause 1 cue (to the left): REJECT.
    prior_opposite = (
        "Turn right out of the kitchen. Enter the hallway to the left. Wait by the lamp."
    )
    r_prior = enhance_instruction(prior_opposite, "adaptive_spatial_selective")
    assert r_prior.guidance == ""
    assert r_prior.selective_gate is not None
    assert "prior_stage_opposite_direction_conflict" in r_prior.selective_gate.rejection_reasons

    # 4) Same-clause opposite turn (turn left ... on the right): REJECT.
    same_clause_opposite = (
        "Turn left toward the doorway on the right. Walk inside and stop by the desk."
    )
    r_same = enhance_instruction(same_clause_opposite, "adaptive_spatial_selective")
    assert r_same.guidance == ""
    assert r_same.selective_gate is not None
    assert "same_clause_action_direction_conflict" in r_same.selective_gate.rejection_reasons

    # 5) Subordinate temporal scope ('until you reach the doorway on the right'): REJECT.
    subordinate_scope = (
        "Walk forward along the corridor until you reach the doorway on the right. Wait there."
    )
    r_sub = enhance_instruction(subordinate_scope, "adaptive_spatial_selective")
    assert r_sub.guidance == ""
    assert r_sub.selective_gate is not None
    assert "subordinate_temporal_scope_conflict" in r_sub.selective_gate.rejection_reasons


def test_selective_spatial_respects_35_token_cap_and_runtime_budget_fallback_recording():
    instr = "Exit the studio through the doorway to the right. Continue down the corridor and wait by the bench."
    # 35-token hard cap via inflated tokenizer -> rejected cleanly.
    res_capped = enhance_instruction(
        instr,
        "adaptive_spatial_selective",
        token_counter=lambda text: len(text.split()) * 6,
    )
    assert res_capped.guidance == ""
    assert res_capped.selective_gate is not None
    assert res_capped.selective_gate.accepted is False
    assert any("guidance_exceeds_hard_token_cap" in r for r in res_capped.selective_gate.rejection_reasons)

    # Runtime full-prompt context budget overflow triggers fallback AND records it in episode diagnostic.
    probe_engine = _FakeEngine(model_max_length=2560, max_new_tokens=64, video_token_overhead=120)
    base_sample = build_vln_traj_sample(
        torch.zeros((1, 3, 4, 4)), instr, [0], probe_engine.bundle,
    )
    base_words = len(base_sample["conversations"][0]["value"].split())
    tight_limit = base_words + 120 + 64 + 1 + 2

    eng = _FakeEngine(model_max_length=tight_limit, max_new_tokens=64, video_token_overhead=120)
    pol = _build_c_style_policy(eng, mode="adaptive_spatial_selective", memory_enabled=True)
    pol.reset(_make_obs(instr), memory_episode_id="9001", memory_scene_id="scene_a")
    assert pol.prompt_guidance != ""

    pol.act(_make_obs(instr, step=0))
    step_enh = pol.last_memory_diagnostic["instruction_enhancement"]
    assert step_enh["guidance_budget_fallback"] is True
    assert step_enh["active_guidance"] == ""

    ep_diag = pol.build_episode_enhancement_diagnostic(
        episode_id="episode_000",
        habitat_episode_id="9001",
        scene_id="scene_a",
    )
    assert ep_diag is not None
    assert ep_diag["mode"] == "adaptive_spatial_selective"
    assert ep_diag["original_instruction"] == instr
    assert ep_diag["e3_candidate_guidance"] == enhance_instruction(instr, "adaptive_spatial").guidance
    assert ep_diag["adopted_guidance"] == ep_diag["e3_candidate_guidance"]
    assert ep_diag["accepted"] is True
    assert ep_diag["clause_index"] == 0
    assert ep_diag["role"] == "intermediate"
    assert ep_diag["kind"] == "attribute_clause"
    assert ep_diag["selected_spatial_constraint"] is not None
    assert ep_diag["token_count_source"] == "tokenizer"
    assert ep_diag["runtime_budget_fallback_any"] is True
    assert ep_diag["runtime_budget_fallback_count"] == 1
    assert ep_diag["runtime_budget_fallback_steps"] == [0]


def test_selective_spatial_preserves_memory_interface_and_prompt_diagnostic_row():
    from lightnav.habitat.prompt_artifacts import prompt_diagnostic_row

    instr = "Exit the kitchen through the doorway to the right. Walk past the counters and wait by the bench."
    eng_off = _FakeEngine(use_char_tokenizer=False)
    pol_off = _build_c_style_policy(eng_off, mode="off", memory_enabled=True, detected_label="counters")

    eng_sel = _FakeEngine(use_char_tokenizer=False)
    pol_sel = _build_c_style_policy(
        eng_sel, mode="adaptive_spatial_selective", memory_enabled=True, detected_label="counters",
    )

    pol_off.reset(_make_obs(instr), memory_episode_id="777", memory_scene_id="s1")
    pol_sel.reset(_make_obs(instr), memory_episode_id="777", memory_scene_id="s1")
    pol_off.act(_make_obs(instr, step=0))
    pol_sel.act(_make_obs(instr, step=0))

    assert pol_sel.instruction == instr
    assert pol_sel.memory_manager.working.state.instruction == instr
    assert parse_instruction_landmarks(pol_sel.memory_manager.working.state.instruction) == (
        parse_instruction_landmarks(pol_off.memory_manager.working.state.instruction)
    )
    assert pol_off.last_memory_text != ""
    assert pol_sel.last_memory_text == pol_off.last_memory_text
    assert pol_sel.prompt_guidance == enhance_instruction(instr, "adaptive_spatial").guidance
    assert pol_sel.prompt_guidance != ""
    assert pol_sel.prompt_guidance in pol_sel.last_prompt_text
    assert f"<navigation_task>{instr}</navigation_task>" in pol_sel.last_prompt_text

    # prompt_diagnostic_row preserves instruction_enhancement in prompt_diagnostics.jsonl.
    flat_row = prompt_diagnostic_row(
        pol_sel.last_memory_diagnostic,
        episode_id="episode_000",
        habitat_episode_id="777",
        scene_id="s1",
    )
    assert "instruction_enhancement" in flat_row
    assert flat_row["instruction_enhancement"]["mode"] == "adaptive_spatial_selective"
    assert flat_row["instruction_enhancement"]["active_guidance"] == pol_sel.prompt_guidance
    assert flat_row["instruction_enhancement"]["accepted"] is True


def test_episode_enhancement_diagnostics_jsonl_write_and_merge(tmp_path: Path):
    from lightnav.habitat.prompt_artifacts import (
        INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME,
        append_instruction_enhancement_diagnostic,
        merge_instruction_enhancement_diagnostics,
    )

    s0 = tmp_path / "shard_0"
    s1 = tmp_path / "shard_1"
    for shard, ep_id, instr in (
        (s0, "101", "Exit through the door to the right. Walk forward and wait by the sofa."),
        (s1, "102", "Walk around the pews on the right. Stop behind the first podium."),
    ):
        eng = _FakeEngine()
        pol = _build_c_style_policy(eng, mode="adaptive_spatial_selective", memory_enabled=False)
        pol.reset(_make_obs(instr), memory_episode_id=ep_id, memory_scene_id="sc1")
        pol.act(_make_obs(instr, step=0))
        row = pol.build_episode_enhancement_diagnostic(
            episode_id=f"episode_{ep_id}",
            habitat_episode_id=ep_id,
            scene_id="sc1",
        )
        assert row is not None
        append_instruction_enhancement_diagnostic(
            shard / INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME, row,
        )

    summary = merge_instruction_enhancement_diagnostics(tmp_path, [s0, s1])
    merged_path = tmp_path / INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME
    assert summary["rows"] == 2
    assert merged_path.is_file() and merged_path.stat().st_size > 0
    rows = [json.loads(line) for line in merged_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["accepted"] is True
    assert rows[0]["adopted_guidance"] == rows[0]["e3_candidate_guidance"]
    assert rows[1]["accepted"] is False
    assert rows[1]["adopted_guidance"] == ""
    assert "final_target_emphasis_rejected" in rows[1]["rejection_reasons"]

    # Empty shard fails loudly.
    empty_shard = tmp_path / "shard_empty"
    empty_shard.mkdir()
    (empty_shard / INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        merge_instruction_enhancement_diagnostics(tmp_path / "bad_merge", [empty_shard])


def test_runner_persists_nonempty_episode_enhancement_diagnostics(tmp_path: Path):
    from lightnav.habitat.prompt_artifacts import INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME
    from lightnav.habitat.runner import run_habitat_eval

    episodes = [
        {
            "episode_id": "1001",
            "scene_id": "mp3d/scA/scA.glb",
            "instruction": "Exit the room through the doorway to the right. Continue forward and wait by the table.",
        },
        {
            "episode_id": "1002",
            "scene_id": "mp3d/scA/scA.glb",
            "instruction": "Walk around the chairs on the right. Stop behind the first lectern.",
        },
    ]

    class _FakeEnv:
        def __init__(self) -> None:
            self._idx = -1

        def get_config(self) -> dict:
            return {
                "habitat_time_step": 0.25,
                "lin_vel_range": (0.0, 1.0),
                "ang_vel_range": (-30.0, 30.0),
            }

        def get_episode_manifest(self) -> dict:
            return {
                "split": "val_unseen",
                "expected_count": len(episodes),
                "episodes": [
                    {"scene_id": e["scene_id"], "episode_id": e["episode_id"]}
                    for e in episodes
                ],
            }

        def reset(self):
            self._idx += 1
            if self._idx >= len(episodes):
                return None, {}
            ep = episodes[self._idx]
            obs = _make_obs(ep["instruction"], step=0)
            info = {
                "episode_id": ep["episode_id"],
                "raw_episode_id": ep["episode_id"],
                "scene_id": ep["scene_id"],
                "distance_to_goal": 1.0,
                "habitat_time_step": 0.25,
                "lin_vel_range": (0.0, 1.0),
                "ang_vel_range": (-30.0, 30.0),
            }
            return obs, info

        def step(self, action):
            del action
            ep = episodes[self._idx]
            obs = _make_obs(ep["instruction"], step=1)
            info = {
                "episode_id": ep["episode_id"],
                "raw_episode_id": ep["episode_id"],
                "scene_id": ep["scene_id"],
                "distance_to_goal": 0.5,
                "success": 1.0,
                "oracle_success": 1.0,
                "spl": 1.0,
                "ndtw": 1.0,
                "soft_spl": 1.0,
                "path_length": 1.0,
                "termination_reason": "agent_stop",
            }
            return obs, 0.0, True, False, info

        def close(self) -> None:
            pass

    centroids_file = tmp_path / "centroids.npy"
    np.save(centroids_file, _make_centroids())

    # 1) adaptive_spatial_selective writes non-empty episode-level diagnostics file.
    out_sel = tmp_path / "run_sel"
    cfg_sel = HabitatEvalConfig(
        model_path="/tmp/ckpt",
        traj_vocab_path=str(centroids_file),
        output_dir=str(out_sel),
        episodes=2,
        max_steps=5,
        instruction_enhancement_mode="adaptive_spatial_selective",
    )
    run_habitat_eval(
        cfg_sel,
        engine_factory=lambda _c: ((eng := _FakeEngine()), eng.bundle),
        env_factory=lambda _c: _FakeEnv(),
    )
    diag_file = out_sel / INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME
    assert diag_file.is_file() and diag_file.stat().st_size > 0
    rows = [json.loads(line) for line in diag_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert [r["habitat_episode_id"] for r in rows] == ["1001", "1002"]
    assert rows[0]["accepted"] is True
    assert rows[0]["adopted_guidance"] == rows[0]["e3_candidate_guidance"]
    assert rows[1]["accepted"] is False
    assert rows[1]["adopted_guidance"] == ""
    assert rows[1]["e3_candidate_guidance"] != ""
    assert "final_target_emphasis_rejected" in rows[1]["rejection_reasons"]

    # 2) off mode does NOT create instruction_enhancement_diagnostics.jsonl (F6 equivalence).
    out_off = tmp_path / "run_off"
    cfg_off = HabitatEvalConfig(
        model_path="/tmp/ckpt",
        traj_vocab_path=str(centroids_file),
        output_dir=str(out_off),
        episodes=2,
        max_steps=5,
        instruction_enhancement_mode="off",
    )
    run_habitat_eval(
        cfg_off,
        engine_factory=lambda _c: ((eng := _FakeEngine()), eng.bundle),
        env_factory=lambda _c: _FakeEnv(),
    )
    assert not (out_off / INSTRUCTION_ENHANCEMENT_DIAGNOSTICS_FILENAME).exists()
