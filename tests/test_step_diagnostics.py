"""CPU tests for the opt-in read-only step diagnostics probe.

The probe must never add a Processor/ViT/model call.  The policy test drives a
stub engine and compares the diagnostics-off and diagnostics-on paths step by
step (same samples, same actions, same number of generate calls).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightnav.habitat.policy import TrajVocabVLNCEPolicy
from lightnav.inference.engine import VitResult, VLNInferenceEngine
from lightnav.inference.policies import NavigationPolicy
from lightnav.inference.samples import build_vln_traj_sample
from lightnav.inference.step_diagnostics import (
    StepDiagnostics,
    StepDiagnosticsConfig,
    StepProbe,
    tensor_digest,
)
from lightnav.inference.torch_threads import TorchThreadState
from lightnav.memory.manager import MemoryManager
from lightnav.memory.yolo_scene_extractor import YOLOSceneExtractor


def _rgb(value: int = 0) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


def _info(step: int = 0) -> dict:
    return {
        "agent_pose": {
            "position": [float(step), 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
        }
    }


class _ProbeEngine:
    """Only the policy surface; records every sample it is asked to generate."""

    def __init__(self) -> None:
        self.bundle = SimpleNamespace(
            video_size=(4, 4), video_fps=4, num_history_frames=2,
            pool_enable=False, pool_spatial=1, pool_mode="avg",
            slowfast_tiers=None, predict_horizon=1, action_method="flat",
        )
        self.samples: list[dict] = []
        self.generate_calls = 0
        self.last_input_diagnostic: dict | None = None
        self.last_prompt_chars: int | None = None
        self._step_probe = None

    def reset_episode_state(self) -> None:
        return None

    def generate(self, sample: dict) -> tuple[str, float]:
        self.generate_calls += 1
        self.samples.append(sample)
        prompt = sample["conversations"][0]["value"]
        self.last_prompt_chars = len(prompt)
        self.last_input_diagnostic = {
            "final_token_count": len(prompt),
            "final_token_ids_sha256": "stub-final-token-hash",
        }
        return "<traj_1>", 1.0

    def generate_from_frames(
        self, video, instruction, predict_horizon=1, frame_ids=None, task_type="vlnce",
    ) -> tuple[str, float]:
        sample = build_vln_traj_sample(video, instruction, frame_ids, self.bundle)
        return self.generate(sample)


@pytest.fixture(autouse=True)
def _small_video(monkeypatch):
    monkeypatch.setattr(
        NavigationPolicy, "_convert_frame",
        lambda self, frame: torch.full((3, 4, 4), float(frame[0, 0, 0])),
    )


def _policy(engine: _ProbeEngine, diagnostics: StepDiagnostics | None = None):
    centroids = np.zeros((4, 10, 3), dtype=np.float32)
    centroids[1, :, 0] = 0.25
    return TrajVocabVLNCEPolicy(
        engine, centroids, dt=1.0, lin_vel_range=(0.0, 0.3),
        ang_vel_range=(-30.0, 30.0), num_history_frames=2,
        step_diagnostics=diagnostics,
    )


def _run(policy, steps: int, episode_id: str = "316") -> list[dict]:
    policy.reset({"instruction": {"text": "find the chair"}})
    policy.set_diagnostic_episode(episode_id, "scene")
    actions = []
    for step in range(steps):
        actions.append(policy.act({"rgb": _rgb(step)}, _info(step)))
    return actions


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tensor_digest_supports_dtypes_without_mutating(dtype) -> None:
    tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).to(dtype)
    before = tensor.clone()
    digest = tensor_digest(tensor)
    assert digest is not None
    assert digest["shape"] == [2, 3, 4]
    assert digest["dtype"] == str(dtype)
    assert len(digest["sha256"]) == 64
    assert torch.equal(tensor, before)


def test_disabled_probe_does_not_create_a_row_or_file(tmp_path) -> None:
    path = tmp_path / "step_diagnostics.jsonl"
    recorder = StepDiagnostics(StepDiagnosticsConfig(
        enabled=False, episode_ids=("316",), max_step=12, output_path=str(path),
    ))
    assert recorder.enabled is False
    assert recorder.begin(
        episode_id="316", scene_id="scene", step=0, rgb=_rgb(), info=_info(),
    ) is None
    assert not path.exists()


def test_probe_filters_episode_and_step_and_writes_one_jsonl(tmp_path) -> None:
    path = tmp_path / "nested" / "step_diagnostics.jsonl"
    recorder = StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
    ))
    assert recorder.begin(
        episode_id="317", scene_id="scene", step=0, rgb=_rgb(), info=_info(),
    ) is None
    assert recorder.begin(
        episode_id="316", scene_id="scene", step=13, rgb=_rgb(), info=_info(),
    ) is None
    probe = recorder.begin(
        episode_id="316", scene_id="scene", step=9, rgb=_rgb(7), info=_info(3),
    )
    assert probe is not None
    probe.record_history(torch.zeros(2, 3, 4, 4), [0, 1])
    probe.record_sample({
        "conversations": [{"from": "human", "value": "go"}],
        "video_segments": [{
            "video": torch.zeros(2, 3, 4, 4), "frame_indices": [0, 1],
            "total_frames": 2, "pool_spatial": 1, "pool_mode": "avg",
        }],
    })
    probe.record_processor_visual(
        torch.ones(2, 3), torch.tensor([[1, 2, 3]]),
        selection="cache_selected_tubelets",
    )
    probe.record_vit_cache({"hit": 1, "miss": 2}, 3)
    probe.record_vllm([11, 12, 13], torch.zeros(2, 4), torch.tensor([[1, 2, 3]]))
    probe.record_frame_preprocess_threads(1)
    probe.record_preprocess_threads(1, site="vit_forward")
    probe.record_yolo_threads("detect", TorchThreadState(1, 8, 1).as_dict())
    probe.finish(
        raw_text="<traj_1>", action={"action": "velocity_control"},
        decoded={"cluster_id": 1},
    )

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["episode_id"] == "316"
    assert row["step"] == 9
    assert row["rgb"]["shape"] == [4, 4, 3]
    assert row["rgb"]["dtype"] == "uint8"
    assert row["position"] == [3.0, 0.0, 0.0]
    assert row["rotation"] == [1.0, 0.0, 0.0, 0.0]
    assert row["history_frame_ids"] == [0, 1]
    assert row["history_video"]["shape"] == [2, 3, 4, 4]
    assert row["history_video"]["dtype"] == "torch.float32"
    assert row["processor_visual"]["shape"] == [2, 3]
    assert row["processor_visual_selection"] == "cache_selected_tubelets"
    assert row["vit_cache_hits"] == 1
    assert row["vit_cache_misses"] == 2
    assert row["vit_cache_size"] == 3
    assert row["vllm_video_embeds"]["shape"] == [2, 4]
    assert row["final_token_count"] == 3
    assert len(row["final_token_ids_sha256"]) == 64
    assert row["raw_output"] == "<traj_1>"
    assert row["decoded_action"] == {"action": "velocity_control"}
    assert row["cluster_id"] == 1
    assert row["cpu_threads_before_frame_preprocess"] == 1
    assert row["cpu_threads_before_visual_preprocess"] == 1
    assert row["visual_preprocess_site"] == "vit_forward"
    assert row["yolo_cpu_threads"]["detect"] == {
        "before": 1, "after": 8, "restored": 1, "restore_error": None,
    }


class _ThreadChangingYOLO:
    """Fake YOLO11n that reproduces ultralytics' CPU thread-count side effect."""

    task = "detect"

    def predict(self, *, source, conf, device, verbose, save):
        torch.set_num_threads(8)
        boxes = SimpleNamespace(
            cls=np.asarray([0.0], dtype=np.float32),
            conf=np.asarray([0.9], dtype=np.float32),
            xyxy=np.asarray([[1.0, 1.0, 3.0, 3.0]], dtype=np.float32),
        )
        return [SimpleNamespace(boxes=boxes, names={0: "chair"})]


def test_policy_jsonl_records_yolo_and_frame_preprocess_thread_counts(tmp_path) -> None:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        weights = tmp_path / "yolo11n.pt"
        weights.write_bytes(b"fake local weights: model_factory prevents loading")
        extractor = YOLOSceneExtractor(
            str(weights), device="cpu", every_n_steps=1,
            model_factory=lambda _: _ThreadChangingYOLO(),
        )
        centroids = np.zeros((4, 10, 3), dtype=np.float32)
        centroids[1, :, 0] = 0.25
        path = tmp_path / "step_diagnostics.jsonl"
        policy = TrajVocabVLNCEPolicy(
            _ProbeEngine(), centroids, dt=1.0, lin_vel_range=(0.0, 0.3),
            ang_vel_range=(-30.0, 30.0), num_history_frames=2,
            memory_enabled=True, memory_manager=MemoryManager(extractor=extractor),
            step_diagnostics=StepDiagnostics(StepDiagnosticsConfig(
                enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
            )),
        )
        actions = _run(policy, 1)

        assert len(actions) == 1
        assert torch.get_num_threads() == 1
        row = json.loads(path.read_text().splitlines()[0])
        assert row["cpu_threads_before_frame_preprocess"] == 1
        assert row["yolo_cpu_threads"]["detect"] == {
            "before": 1, "after": 8, "restored": 1, "restore_error": None,
        }
    finally:
        torch.set_num_threads(original)


def test_off_and_on_paths_make_the_same_inference_calls(tmp_path) -> None:
    off_engine = _ProbeEngine()
    off_policy = _policy(off_engine)
    off_actions = _run(off_policy, 3)

    path = tmp_path / "step_diagnostics.jsonl"
    on_engine = _ProbeEngine()
    on_policy = _policy(on_engine, StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
    )))
    on_actions = _run(on_policy, 3)

    assert on_actions == off_actions
    assert on_engine.generate_calls == off_engine.generate_calls == 3
    assert [sample["conversations"] for sample in on_engine.samples] == [
        sample["conversations"] for sample in off_engine.samples
    ]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 1, 2]
    assert [row["history_frame_ids"] for row in rows] == [[0], [0, 1], [1, 2]]
    assert [row["raw_output"] for row in rows] == ["<traj_1>"] * 3


def test_filtered_episode_still_runs_but_writes_nothing(tmp_path) -> None:
    path = tmp_path / "step_diagnostics.jsonl"
    engine = _ProbeEngine()
    policy = _policy(engine, StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
    )))
    actions = _run(policy, 2, episode_id="999")
    assert len(actions) == 2
    assert engine.generate_calls == 2
    assert not path.exists()


def test_max_step_is_inclusive_and_multi_episode_resets_step_counter(tmp_path) -> None:
    path = tmp_path / "step_diagnostics.jsonl"
    engine = _ProbeEngine()
    policy = _policy(engine, StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=(), max_step=2, output_path=str(path),
    )))
    _run(policy, 3, episode_id="316")
    _run(policy, 1, episode_id="317")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["episode_id"], row["step"]) for row in rows] == [
        ("316", 0), ("316", 1), ("316", 2), ("317", 0),
    ]


def test_cli_maps_step_diagnostics_flags() -> None:
    from lightnav.cli.eval_habitat import build_parser, config_from_args

    args = build_parser().parse_args([
        "--model_path", "model",
        "--step_diagnostics",
        "--step_diagnostics_episode_id", "316,317",
        "--step_diagnostics_max_step", "12",
        "--step_diagnostics_path", "/tmp/probe.jsonl",
    ])
    config = config_from_args(args)
    assert config.step_diagnostics is True
    assert config.step_diagnostics_episode_ids == ("316", "317")
    assert config.step_diagnostics_max_step == 12
    assert config.step_diagnostics_path == "/tmp/probe.jsonl"


class _SpyProbe:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def record_sample(self, sample) -> None:
        self.calls.append("sample")


def _bare_engine(probe):
    engine = object.__new__(VLNInferenceEngine)
    engine._step_probe = probe
    engine.backend = "vllm_local"
    engine.enable_vit_cache = True
    engine._vit_cache = object()
    engine.max_new_tokens = 8
    engine.last_input_diagnostic = None
    engine._last_vllm_prompt_diagnostics = []
    engine._last_generate_timings = {}
    engine.last_prompt_chars = None
    engine.bundle = SimpleNamespace(num_history_frames=4)
    engine._capture_v4_baseline_tokens = lambda sample: None
    calls: list[str] = []
    engine._vit_forward_one_with_cache = lambda sample, cache, slot: (
        calls.append("vit") or VitResult(
            prompt_ids=[1, 2], video_embeds=None, video_grid_thw=None,
        )
    )
    engine.llm_generate_batch = lambda items, max_tok: (
        calls.append("llm") or ["<traj_1>"]
    )
    engine._record_input_diagnostic = lambda *args, **kwargs: calls.append("diagnostic")
    return engine, calls


def _engine_sample() -> dict:
    return {
        "conversations": [{"from": "human", "value": "go"}],
        "video_segments": [{
            "video": torch.zeros(1, 3, 4, 4), "frame_indices": [0],
            "total_frames": 1, "pool_spatial": 1, "pool_mode": "avg",
        }],
        "_allow_vit_cache": True,
    }


def test_engine_off_path_calls_vit_and_llm_once() -> None:
    engine, calls = _bare_engine(None)
    text, _ = engine.generate(_engine_sample())
    assert text == "<traj_1>"
    assert calls == ["vit", "llm", "diagnostic"]


def test_engine_probe_only_reads_the_existing_sample() -> None:
    probe = _SpyProbe()
    engine, calls = _bare_engine(probe)
    engine.generate(_engine_sample())
    assert probe.calls == ["sample"]
    assert calls == ["vit", "llm", "diagnostic"]


class _BadProbe:
    def __init__(self) -> None:
        self.row: dict = {"diagnostic_errors": []}

    def record_sample(self, sample) -> None:
        raise RuntimeError("probe boom")

    def record_error(self, stage: str, error) -> None:
        self.row["diagnostic_errors"].append({
            "stage": stage, "error": f"{type(error).__name__}: {error}",
        })


def test_engine_probe_error_is_recorded_not_raised() -> None:
    probe = _BadProbe()
    engine, calls = _bare_engine(probe)
    text, _ = engine.generate(_engine_sample())
    assert text == "<traj_1>"
    assert calls == ["vit", "llm", "diagnostic"]
    assert probe.row["diagnostic_errors"] == [{
        "stage": "record_sample", "error": "RuntimeError: probe boom",
    }]


def test_begin_failure_writes_a_diagnostic_only_row(tmp_path) -> None:
    path = tmp_path / "step_diagnostics.jsonl"
    recorder = StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
    ))

    def _boom(**kwargs):
        raise RuntimeError("begin boom")

    recorder.begin = _boom  # type: ignore[method-assign]
    engine = _ProbeEngine()
    policy = _policy(engine, recorder)
    actions = _run(policy, 1)
    assert len(actions) == 1
    assert engine.generate_calls == 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["diagnostic_only"] is True
    assert rows[0]["diagnostic_errors"] == [{
        "stage": "begin", "error": "RuntimeError: begin boom",
    }]


class _BufferEngine:
    def __init__(self) -> None:
        self.bundle = SimpleNamespace(
            video_size=(4, 4), slowfast_tiers=None, num_history_frames=3,
        )

    def reset_episode_state(self) -> None:
        return None


def test_get_video_tensor_does_not_change_buffer_state(monkeypatch) -> None:
    monkeypatch.setattr(
        NavigationPolicy, "_convert_frame",
        lambda self, frame: torch.full((3, 4, 4), float(frame[0, 0, 0])),
    )
    policy = NavigationPolicy(_BufferEngine(), num_history_frames=3)
    for step in range(5):
        policy.observe(_rgb(step))

    history_before = [frame.copy() for frame in policy._history]
    ids_before = list(policy._history_frame_ids)
    buffer_before = policy._video_buffer.clone()
    counters_before = (
        policy._buffer_len, policy._write_pos, policy._next_frame_id,
    )

    first = policy._get_video_tensor()
    second = policy._get_video_tensor()

    assert torch.equal(first, second)
    assert policy._history_frame_ids == ids_before
    assert policy._buffer_len == counters_before[0]
    assert policy._write_pos == counters_before[1]
    assert policy._next_frame_id == counters_before[2]
    assert torch.equal(policy._video_buffer, buffer_before)
    assert len(policy._history) == len(history_before)
    assert all(
        np.array_equal(left, right)
        for left, right in zip(policy._history, history_before)
    )


def test_history_probe_error_is_recorded_and_navigation_continues(
    tmp_path, monkeypatch,
) -> None:
    path = tmp_path / "step_diagnostics.jsonl"
    engine = _ProbeEngine()
    policy = _policy(engine, StepDiagnostics(StepDiagnosticsConfig(
        enabled=True, episode_ids=("316",), max_step=12, output_path=str(path),
    )))

    def _boom(self, video, frame_ids):
        raise RuntimeError("history boom")

    monkeypatch.setattr(StepProbe, "record_history", _boom)
    actions = _run(policy, 1)
    assert len(actions) == 1
    assert engine.generate_calls == 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["diagnostic_errors"] == [{
        "stage": "record_history", "error": "RuntimeError: history boom",
    }]
