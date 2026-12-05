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
