"""CPU tests for the offline ICVP RGB batch runner (Fake VLM, no model load)."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from lightnav.perception import icvp
from lightnav.perception.icvp_batch import (
    HUMAN_EVALUATION_FIELDS,
    REVIEW_COLUMNS,
    BatchConfig,
    TraceFormatError,
    load_episode_trace,
    load_episodes,
    main,
    run_batch,
)

INSTRUCTION = "Walk past the red sofa and stop at the wooden door."


def _write_trace(
    root: Path,
    *,
    scene_id: str,
    habitat_episode_id: str,
    rollout_idx: int = 0,
    instruction: str = INSTRUCTION,
    steps: tuple[int, ...] = (0, 1, 2),
    write_order: tuple[int, ...] | None = None,
    episode_id: str | None = None,
    rgb_override: str | None = None,
) -> tuple[Path, list[dict[str, object]]]:
    trace_dir = root / f"trace_{scene_id}_{habitat_episode_id}_r{rollout_idx}"
    rgb_dir = trace_dir / "rgb"
    rgb_dir.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    for step in steps:
        image = Image.new("RGB", (8, 6), (step % 256, 42, 99))
        relative = f"rgb/step_{step:04d}.png"
        image.save(trace_dir / relative)
        row: dict[str, object] = {
            "episode_id": episode_id or f"episode_{habitat_episode_id}",
            "scene_id": scene_id,
            "habitat_episode_id": habitat_episode_id,
            "rollout_idx": rollout_idx,
            "step": step,
            "instruction": instruction,
            "rgb": rgb_override or relative,
            "rgb_shape": [6, 8, 3],
            "rgb_raw_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        }
        rows.append(row)
    order = write_order if write_order is not None else steps
    by_step = {row["step"]: row for row in rows}
    with (trace_dir / "step_trace.jsonl").open("w", encoding="utf-8") as stream:
        for step in order:
            stream.write(json.dumps(by_step[step]) + "\n")
    return trace_dir, rows


class FakeVLM:
    model_id = "fake-qwen3vl"

    def __init__(
        self,
        *,
        fail_steps: tuple[int, ...] = (),
        latency_ms: float = 2.5,
        zero_targets: bool = False,
        raw_override: str | None = None,
    ) -> None:
        self.fail_steps = set(fail_steps)
        self.latency_ms = latency_ms
        self.zero_targets = zero_targets
        self.raw_override = raw_override
        self.calls: list[tuple[int, str, tuple[int, int]]] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def annotate(self, image: Image.Image, instruction: str) -> icvp.ICVPModelOutput:
        step = int(image.getpixel((0, 0))[0])
        self.calls.append((step, instruction, image.size))
        if step in self.fail_steps:
            raise RuntimeError(f"fake failure at step {step}")
        if self.raw_override is not None:
            raw = self.raw_override
        elif self.zero_targets:
            raw = json.dumps({"targets": []}) + f"\nRAW-{step}"
        else:
            target = {
                "instruction_span": "red sofa",
                "status": "full_match",
                "observed_object": "sofa",
                "confirmed_attributes": ["red"],
                "confirmed_relations": ["against the white wall"],
                "observed_text": None,
                "bbox_2d": [10, 20, 300, 400],
                "sector": "left",
                "visual_evidence": "a crimson three-seat sofa against the white wall",
            }
            raw = json.dumps({"targets": [target]}) + f"\nRAW-{step}"
        return icvp.ICVPModelOutput(raw_text=raw, latency_ms=self.latency_ms)


def _config(tmp_path: Path, trace_paths: tuple[str, ...], **overrides: object) -> BatchConfig:
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    values: dict[str, object] = {
        "model_path": str(model_dir),
        "output_dir": str(tmp_path / "out"),
        "trace_paths": trace_paths,
        "device": "cpu",
        "dtype": "float32",
        "max_new_tokens": 128,
        "resume": False,
        "progress_every": 0,
    }
    values.update(overrides)
    return BatchConfig(**values)  # type: ignore[arg-type]


def _read_records(output_dir: Path) -> list[dict[str, object]]:
    path = output_dir / "results.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_csv(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / "manual_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def _all_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key))
            keys.update(_all_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(_all_keys(item))
    return keys


def test_batch_processes_every_frame_in_numeric_episode_and_step_order(
    tmp_path: Path,
) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    _write_trace(
        root,
        scene_id="sceneA",
        habitat_episode_id="10",
        steps=(0, 1),
        write_order=(1, 0),
    )
    _write_trace(
        root,
        scene_id="sceneA",
        habitat_episode_id="2",
        steps=(0, 1, 2),
    )
    fake = FakeVLM()
    config = _config(tmp_path, (), trace_roots=(str(root),))
    outcome = run_batch(config, vlm=fake)

    assert outcome.exit_code == 0
    assert outcome.total_frames == 5
    assert outcome.completed_frames == 5
    assert outcome.failed_frames == 0
    assert len(fake.calls) == 5
    assert fake.loaded is True
    records = _read_records(tmp_path / "out")
    assert [
        (record["habitat_episode_id"], record["step"]) for record in records
    ] == [
        ("2", 0),
        ("2", 1),
        ("2", 2),
        ("10", 0),
        ("10", 1),
    ]
    for record in records:
        assert record["inference_latency_ms"] == pytest.approx(2.5)
        assert record["instruction"] == INSTRUCTION
        assert Path(str(record["trace_dir"])).name == (
            f"trace_sceneA_{record['habitat_episode_id']}_r0"
        )
        assert record["target_count"] == 1
        assert len(str(record["rgb_file_sha256"])) == 64
        raw_path = tmp_path / "out" / str(record["raw_output_path"])
        assert raw_path.read_text(encoding="utf-8") == record["raw_output"]
        assert str(record["raw_output"]).endswith(f"RAW-{record['step']}")
        assert record["prompt_sha256"] == icvp.PROMPT_SHA256

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["total_frames"] == 5
    assert summary["completed_frames"] == 5
    assert summary["failed_frames"] == 0
    assert summary["model_status_counts"]["full_match"] == 5
    assert summary["inference_latency_ms"]["count"] == 5
    assert summary["manual_review"]["status"] == "pending"
    assert not any(
        "accuracy" in key.casefold() or "correct" in key.casefold()
        for key in _all_keys(summary)
    )
    assert "accuracy" not in json.dumps(summary).casefold()

    metadata = json.loads((tmp_path / "out" / "run_config.json").read_text())
    assert metadata["fingerprint"]["local_files_only"] is True
    assert metadata["fingerprint"]["max_targets"] == 3
    assert metadata["fingerprint"]["packages"]["transformers"] is not None
    assert metadata["fingerprint"]["traces"][0]["frames"][0]["step"] == 0
    assert metadata["prompt"] == icvp.ICVP_PROMPT

    review = _read_csv(tmp_path / "out")
    assert len(review) == 5
    assert tuple(review[0]) == REVIEW_COLUMNS
    for row in review:
        assert row["status"] == "full_match"
        assert row["object_correct"] == ""
        assert row["attribute_correct"] == ""
        assert row["relation_correct"] == ""
        assert row["ocr_correct"] == ""
        assert row["false_visual_evidence"] == ""
        assert row["new_valid_evidence_vs_ovf"] == ""
        assert row["reviewer_notes"] == ""
        assert row["reviewed_at"] == ""


def test_batch_processes_all_eleven_frames_without_five_step_sampling(
    tmp_path: Path,
) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    steps = tuple(range(11))
    trace_dir, _rows = _write_trace(
        root,
        scene_id="sceneA",
        habitat_episode_id="1",
        steps=steps,
    )
    fake = FakeVLM()
    outcome = run_batch(_config(tmp_path, (str(trace_dir),)), vlm=fake)
    assert outcome.exit_code == 0
    assert [call[0] for call in fake.calls] == list(steps)
    assert [record["step"] for record in _read_records(tmp_path / "out")] == list(steps)


def test_resume_retries_only_missing_frame_and_preserves_human_review(
    tmp_path: Path,
) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root,
        scene_id="sceneA",
        habitat_episode_id="1",
        steps=(0, 1, 2, 3, 4),
    )
    config = _config(tmp_path, (str(trace_dir),))
    first = FakeVLM(fail_steps=(2,))
    outcome = run_batch(config, vlm=first)
    assert outcome.exit_code == 1
    assert outcome.completed_frames == 4
    assert outcome.failed_frames == 1
    assert [record["step"] for record in _read_records(tmp_path / "out")] == [0, 1, 3, 4]

    review_path = tmp_path / "out" / "manual_review.csv"
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)
    assert fieldnames is not None
    for row in rows:
        if row["step"] == "0":
            row["object_correct"] = "1"
            row["reviewer_notes"] = "reviewed against the PNG"
    with review_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    second = FakeVLM()
    resumed = run_batch(replace(config, resume=True), vlm=second)
    assert resumed.exit_code == 0
    assert resumed.completed_frames == 5
    assert [call[0] for call in second.calls] == [2]
    assert [record["step"] for record in _read_records(tmp_path / "out")] == [
        0,
        1,
        2,
        3,
        4,
    ]
    review = _read_csv(tmp_path / "out")
    assert len(review) == 5
    by_step = {row["step"]: row for row in review}
    assert by_step["0"]["object_correct"] == "1"
    assert by_step["0"]["reviewer_notes"] == "reviewed against the PNG"
    assert by_step["2"]["object_correct"] == ""
    assert by_step["2"]["reviewer_notes"] == ""
    assert (tmp_path / "out" / "failures.jsonl").exists()
    assert len((tmp_path / "out" / "failures.jsonl").read_text().splitlines()) == 1


def test_all_complete_resume_does_not_call_the_model(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0, 1)
    )
    config = _config(tmp_path, (str(trace_dir),))
    run_batch(config, vlm=FakeVLM())
    later = FakeVLM(fail_steps=(0, 1))
    outcome = run_batch(replace(config, resume=True), vlm=later)
    assert outcome.exit_code == 0
    assert outcome.completed_frames == 2
    assert later.calls == []


def test_resume_rejects_changed_pending_trace_row(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0, 1)
    )
    config = _config(tmp_path, (str(trace_dir),))
    first = run_batch(config, vlm=FakeVLM(fail_steps=(1,)))
    assert first.exit_code == 1
    trace_file = trace_dir / "step_trace.jsonl"
    rows = [json.loads(line) for line in trace_file.read_text().splitlines()]
    rows[1]["rgb_raw_sha256"] = "0" * 64
    trace_file.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="traces"):
        run_batch(replace(config, resume=True), vlm=FakeVLM())


def test_resume_rejects_changed_model_file_manifest(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    config = _config(tmp_path, (str(trace_dir),))
    run_batch(config, vlm=FakeVLM())
    (tmp_path / "model" / "config.json").write_text('{"model_type": "qwen3_vl"}')
    with pytest.raises(ValueError, match="model_files"):
        run_batch(replace(config, resume=True), vlm=FakeVLM())


def test_resume_rejects_changed_configuration(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    config = _config(tmp_path, (str(trace_dir),))
    run_batch(config, vlm=FakeVLM())
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_batch(replace(config, resume=True, max_new_tokens=256), vlm=FakeVLM())


def test_non_resume_refuses_nonempty_output(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    config = _config(tmp_path, (str(trace_dir),))
    run_batch(config, vlm=FakeVLM())
    with pytest.raises(ValueError, match="not empty"):
        run_batch(config, vlm=FakeVLM())


def test_zero_target_frame_gets_one_blank_review_row(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    outcome = run_batch(
        _config(tmp_path, (str(trace_dir),)),
        vlm=FakeVLM(zero_targets=True),
    )
    assert outcome.exit_code == 0
    record = _read_records(tmp_path / "out")[0]
    assert record["targets"] == []
    assert record["target_count"] == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["frames_with_zero_targets"] == 1
    review = _read_csv(tmp_path / "out")
    assert len(review) == 1
    assert review[0]["target_index"] == ""
    assert review[0]["status"] == ""
    assert review[0]["instruction_span"] == ""
    for field in HUMAN_EVALUATION_FIELDS:
        assert review[0][field] == ""


class MappingOutputVLM(FakeVLM):
    def annotate(self, image: Image.Image, instruction: str) -> dict[str, object]:
        step = int(image.getpixel((0, 0))[0])
        self.calls.append((step, instruction, image.size))
        target = {
            "instruction_span": "red sofa",
            "status": "partial_match",
            "observed_object": "sofa",
            "confirmed_attributes": ["red"],
            "confirmed_relations": [],
            "observed_text": None,
            "bbox_2d": [10, 20, 300, 400],
            "sector": "left",
            "visual_evidence": "a crimson couch against a white wall",
        }
        return {
            "raw_text": json.dumps({"targets": [target]}),
            "latency_ms": 4.0,
        }


def test_mapping_style_fake_output_is_accepted(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    outcome = run_batch(
        _config(tmp_path, (str(trace_dir),)), vlm=MappingOutputVLM()
    )
    assert outcome.exit_code == 0
    record = _read_records(tmp_path / "out")[0]
    assert record["inference_latency_ms"] == pytest.approx(4.0)
    assert record["targets"][0]["status"] == "partial_match"


def test_resume_repairs_a_crash_truncated_results_tail(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    config = _config(tmp_path, (str(trace_dir),))
    run_batch(config, vlm=FakeVLM())
    results_path = tmp_path / "out" / "results.jsonl"
    complete = results_path.read_bytes()
    results_path.write_bytes(complete + b'{"partial":')
    later = FakeVLM(fail_steps=(0,))
    outcome = run_batch(replace(config, resume=True), vlm=later)
    assert outcome.exit_code == 0
    assert later.calls == []
    assert len(_read_records(tmp_path / "out")) == 1
    assert b"partial" not in results_path.read_bytes()


def test_parse_failure_keeps_raw_output_and_can_be_resumed(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    config = _config(tmp_path, (str(trace_dir),))
    bad = FakeVLM(raw_override="not json")
    first = run_batch(config, vlm=bad)
    assert first.exit_code == 1
    assert first.completed_frames == 0
    assert len(bad.calls) == 1
    failure = json.loads(
        (tmp_path / "out" / "failures.jsonl").read_text().splitlines()[0]
    )
    assert failure["raw_output"] == "not json"
    failed_summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert failed_summary["completed_frames"] == 0
    assert failed_summary["failed_frames"] == 1
    assert failed_summary["inference_latency_ms"]["count"] == 0
    assert failure["raw_output_path"]
    failure_raw_path = tmp_path / "out" / failure["raw_output_path"]
    assert failure_raw_path.read_text(encoding="utf-8") == "not json"
    assert "failed_step_" in failure_raw_path.name

    second = run_batch(replace(config, resume=True), vlm=FakeVLM())
    assert second.exit_code == 0
    assert second.completed_frames == 1
    record = _read_records(tmp_path / "out")[0]
    assert record["raw_output"].endswith("RAW-0")
    success_raw_path = tmp_path / "out" / record["raw_output_path"]
    assert success_raw_path.read_text(encoding="utf-8") == record["raw_output"]
    assert failure_raw_path.read_text(encoding="utf-8") == "not json"


def test_rgb_hash_mismatch_is_a_frame_failure_without_a_generate_call(
    tmp_path: Path,
) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    image_path = trace_dir / str(rows[0]["rgb"])
    Image.new("RGB", (8, 6), (200, 200, 200)).save(image_path)
    fake = FakeVLM()
    outcome = run_batch(_config(tmp_path, (str(trace_dir),)), vlm=fake)
    assert outcome.exit_code == 1
    assert outcome.completed_frames == 0
    assert fake.calls == []
    failure = json.loads(
        (tmp_path / "out" / "failures.jsonl").read_text().splitlines()[0]
    )
    assert "hash mismatch" in failure["error"]
    assert failure["raw_output"] is None


def test_trace_format_rejections(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0, 1)
    )
    trace_file = trace_dir / "step_trace.jsonl"
    rows = [json.loads(line) for line in trace_file.read_text().splitlines()]
    rows[1]["instruction"] = "A different instruction."
    trace_file.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(TraceFormatError, match="instruction changed"):
        load_episode_trace(trace_dir)

    trace_dir, rows = _write_trace(
        root, scene_id="sceneB", habitat_episode_id="2", steps=(0,)
    )
    rows[0]["rgb"] = "../escape.png"
    (trace_dir / "step_trace.jsonl").write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(TraceFormatError, match="escapes"):
        load_episode_trace(trace_dir)

    trace_dir, rows = _write_trace(
        root, scene_id="sceneC", habitat_episode_id="3", steps=(0,)
    )
    duplicate = dict(rows[0])
    (trace_dir / "step_trace.jsonl").write_text(
        json.dumps(rows[0]) + "\n" + json.dumps(duplicate) + "\n"
    )
    with pytest.raises(TraceFormatError, match="duplicate step"):
        load_episode_trace(trace_dir)


def test_episode_identity_duplicates_are_rejected(tmp_path: Path) -> None:
    first_root = tmp_path / "traces_a"
    second_root = tmp_path / "traces_b"
    first_root.mkdir()
    second_root.mkdir()
    first, _rows = _write_trace(
        first_root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    second, _rows = _write_trace(
        second_root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    with pytest.raises(TraceFormatError, match="duplicate episode"):
        load_episodes((str(first), str(second)))


def test_trace_file_and_explicit_directory_are_both_accepted(tmp_path: Path) -> None:
    root = tmp_path / "traces"
    root.mkdir()
    trace_dir, _rows = _write_trace(
        root, scene_id="sceneA", habitat_episode_id="1", steps=(0,)
    )
    assert load_episodes((trace_dir,))[0].frames[0].step == 0
    assert load_episodes((trace_dir / "step_trace.jsonl",))[0].frames[0].step == 0


def test_cli_config_error_returns_two_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main([
        "--model_path", str(tmp_path / "model"),
        "--output_dir", str(tmp_path / "out"),
        "--trace", str(tmp_path / "missing_trace"),
        "--max_new_tokens", "0",
    ])
    assert rc == 2
    captured = capsys.readouterr()
    assert "[icvp] ERROR" in captured.err
    assert "max_new_tokens" in captured.err
    assert "Traceback" not in captured.err


def test_cli_help_runs_from_checkout_without_model(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "icvp_offline.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--trace_root" in result.stdout
    assert "local Qwen3-VL" in result.stdout
