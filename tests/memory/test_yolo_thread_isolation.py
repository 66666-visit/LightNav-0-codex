"""CPU tests: a YOLO call must leave torch's CPU thread count unchanged.

Ultralytics' CPU ``select_device`` calls ``torch.set_num_threads(NUM_THREADS)``
when the predictor is built on the first ``predict``.  PyTorch 2.10 selects a
different CPU bilinear interpolation kernel for a multi-threaded pool, so an
unrestored YOLO call changes the Preprocessed Visual Tensor produced afterwards
from identical RGB.

No weights, model download or GPU: the YOLO model is a fake whose ``predict``
reproduces the thread-count side effect, and the preprocessing assertion uses
the real ``rgb_frame_to_model_tensor`` seam.
"""

from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor
from lightnav.inference.torch_threads import (
    TorchThreadState,
    current_cpu_threads,
    preserve_torch_num_threads,
)
from lightnav.memory.schemas import ObservationPacket
from lightnav.memory.yolo_scene_extractor import YOLOSceneExtractor
from lightnav.memory.yolo_seg_extractor import YOLOSegExtractor

SAVED_THREADS = 1
YOLO_THREADS = 8  # ultralytics NUM_THREADS on this class of host
VIDEO_SIZE = (256, 320)


@pytest.fixture(autouse=True)
def _restore_process_thread_count():
    original = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(original)


def _rgb(height: int = 270, width: int = 480, seed: int = 316) -> np.ndarray:
    return np.random.default_rng(seed).integers(
        0, 256, size=(height, width, 3), dtype=np.uint8,
    )


class _ThreadChangingDetector:
    """Fake YOLO11n: first predict mimics ultralytics' CPU select_device()."""

    task = "detect"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.threads_before: list[int] = []

    def predict(self, *, source, conf, device, verbose, save):
        self.threads_before.append(torch.get_num_threads())
        torch.set_num_threads(YOLO_THREADS)  # what the real CPU path does
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        boxes = SimpleNamespace(
            cls=np.asarray([0.0], dtype=np.float32),
            conf=np.asarray([0.9], dtype=np.float32),
            xyxy=np.asarray([[1.0, 1.0, 5.0, 6.0]], dtype=np.float32),
        )
        return [SimpleNamespace(boxes=boxes, names={0: "chair"})]


class _ThreadChangingSegmenter:
    """Fake YOLO11n-seg; same thread side effect, native-sized masks."""

    task = "segment"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.threads_before: list[int] = []

    def predict(self, *, source, conf, device, verbose, save, retina_masks):
        self.threads_before.append(torch.get_num_threads())
        torch.set_num_threads(YOLO_THREADS)
        if self.fail:
            raise RuntimeError("synthetic segmentation failure")
        height, width = source.shape[:2]
        mask = np.zeros((1, height, width), dtype=np.float32)
        mask[0, 1 : height - 1, 1 : width - 1] = 1.0
        boxes = SimpleNamespace(
            cls=np.asarray([0.0], dtype=np.float32),
            conf=np.asarray([0.9], dtype=np.float32),
            xyxy=np.asarray([[1.0, 1.0, width - 1.0, height - 1.0]], dtype=np.float32),
        )
        return [SimpleNamespace(
            boxes=boxes, masks=SimpleNamespace(data=mask), names={0: "chair"},
        )]


def _detector(tmp_path, model) -> YOLOSceneExtractor:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"fake local weights: model_factory prevents loading")
    return YOLOSceneExtractor(
        str(weights), device="cpu", confidence=0.25,
        every_n_steps=1, model_factory=lambda _: model,
    )


def _segmenter(tmp_path, model) -> YOLOSegExtractor:
    weights = tmp_path / "yolo11n-seg.pt"
    weights.write_bytes(b"fake local weights: model_factory prevents loading")
    return YOLOSegExtractor(
        str(weights), device="cpu", confidence=0.25,
        every_n_steps=1, model_factory=lambda _: model,
    )


def _digest(tensor: torch.Tensor) -> str:
    return sha256(np.ascontiguousarray(tensor.numpy()).tobytes()).hexdigest()


def _preprocess(rgb: np.ndarray) -> torch.Tensor:
    return rgb_frame_to_model_tensor(rgb, VIDEO_SIZE)


def test_detection_restores_the_thread_count_on_normal_return(tmp_path) -> None:
    torch.set_num_threads(SAVED_THREADS)
    model = _ThreadChangingDetector()
    extractor = _detector(tmp_path, model)

    extraction = extractor.extract(ObservationPacket(step_id=0, rgb=_rgb(8, 8)))

    assert extraction.objects == ["chair"]
    assert model.threads_before == [SAVED_THREADS]
    assert torch.get_num_threads() == SAVED_THREADS
    state = extractor.last_thread_state
    assert state is not None
    assert state.as_dict() == {
        "before": SAVED_THREADS,
        "after": YOLO_THREADS,
        "restored": SAVED_THREADS,
        "restore_error": None,
    }


def test_detection_restores_the_thread_count_when_predict_raises(tmp_path) -> None:
    torch.set_num_threads(SAVED_THREADS)
    model = _ThreadChangingDetector(fail=True)
    extractor = _detector(tmp_path, model)

    extraction = extractor.extract(ObservationPacket(step_id=0, rgb=_rgb(8, 8)))

    assert extraction.objects == []
    assert "synthetic inference failure" in extractor.last_error
    assert torch.get_num_threads() == SAVED_THREADS
    assert extractor.last_thread_state.after == YOLO_THREADS
    assert extractor.last_thread_state.restored == SAVED_THREADS


@pytest.mark.parametrize("fail", [False, True])
def test_segmentation_restores_the_thread_count(tmp_path, fail: bool) -> None:
    torch.set_num_threads(SAVED_THREADS)
    model = _ThreadChangingSegmenter(fail=fail)
    extractor = _segmenter(tmp_path, model)

    instances = extractor.extract(_rgb(8, 8), 0)

    assert bool(instances) is (not fail)
    assert model.threads_before == [SAVED_THREADS]
    assert torch.get_num_threads() == SAVED_THREADS
    assert extractor.last_thread_state.before == SAVED_THREADS
    assert extractor.last_thread_state.after == YOLO_THREADS
    assert extractor.last_thread_state.restored == SAVED_THREADS


def test_reset_episode_clears_the_saved_thread_state(tmp_path) -> None:
    torch.set_num_threads(SAVED_THREADS)
    extractor = _detector(tmp_path, _ThreadChangingDetector())
    extractor.extract(ObservationPacket(step_id=0, rgb=_rgb(8, 8)))
    assert extractor.last_thread_state is not None

    extractor.reset_episode("next", "find the sofa")

    assert extractor.last_thread_state is None


def test_same_rgb_preprocesses_bit_identically_before_and_after_a_yolo_call(tmp_path) -> None:
    torch.set_num_threads(SAVED_THREADS)
    rgb = _rgb()
    before = _preprocess(rgb)

    model = _ThreadChangingDetector()
    extractor = _detector(tmp_path, model)
    extractor.extract(ObservationPacket(step_id=0, rgb=rgb))

    after = _preprocess(rgb)
    assert extractor.last_thread_state.after == YOLO_THREADS
    assert torch.equal(before, after)
    assert _digest(before) == _digest(after)


def test_unrestored_yolo_thread_count_changes_the_preprocessed_tensor() -> None:
    """The bug this guard fixes: leaving YOLO's count changes the tensor."""
    torch.set_num_threads(SAVED_THREADS)
    rgb = _rgb()
    baseline = _preprocess(rgb)

    torch.set_num_threads(YOLO_THREADS)
    drifted = _preprocess(rgb)
    torch.set_num_threads(SAVED_THREADS)

    if torch.equal(baseline, drifted):
        pytest.skip("this torch build does not switch CPU bilinear kernels by thread count")
    assert not torch.equal(baseline, drifted)


def test_eight_threads_match_the_two_and_four_thread_preprocessing_digest() -> None:
    """8 threads must land in the previously documented B group (2/4 threads)."""
    rgb = _rgb()
    digests = {}
    for threads in (1, 2, 4, 8):
        torch.set_num_threads(threads)
        digests[threads] = _digest(_preprocess(rgb))
    torch.set_num_threads(SAVED_THREADS)

    if digests[1] == digests[8]:
        pytest.skip("this torch build does not switch CPU bilinear kernels by thread count")
    assert digests[2] == digests[4]  # the documented B group
    assert digests[8] == digests[2]


def test_guard_reports_an_unchanged_thread_count() -> None:
    torch.set_num_threads(SAVED_THREADS)
    with preserve_torch_num_threads() as state:
        assert current_cpu_threads() == SAVED_THREADS
    assert state.as_dict() == {
        "before": SAVED_THREADS,
        "after": SAVED_THREADS,
        "restored": SAVED_THREADS,
        "restore_error": None,
    }


def test_guard_restores_the_count_when_the_body_raises() -> None:
    torch.set_num_threads(SAVED_THREADS)
    with pytest.raises(RuntimeError, match="boom"):
        with preserve_torch_num_threads() as state:
            torch.set_num_threads(YOLO_THREADS)
            assert current_cpu_threads() == YOLO_THREADS
            raise RuntimeError("boom")
    assert torch.get_num_threads() == SAVED_THREADS
    assert state.after == YOLO_THREADS
    assert state.restored == SAVED_THREADS


def test_guard_is_a_noop_without_torch(monkeypatch) -> None:
    import lightnav.inference.torch_threads as module

    monkeypatch.setattr(module, "_torch_module", lambda: None)
    with module.preserve_torch_num_threads() as state:
        pass
    assert state == TorchThreadState()
