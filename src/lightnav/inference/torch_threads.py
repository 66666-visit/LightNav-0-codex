"""Keep the process-wide torch CPU thread count stable across YOLO inference.

Ultralytics ``select_device`` unconditionally calls
``torch.set_num_threads(NUM_THREADS)`` whenever it resolves a CPU device, and
the predictor that does so is built lazily by the first ``YOLO.predict`` call.
PyTorch's CPU bilinear interpolation is compiled for both a serial and a
multi-threaded path, so a thread count left at YOLO's value changes the
Preprocessed Visual Tensor that the ViT receives afterwards even though the RGB
input is identical.

The guard saves one integer before the call and restores it in a ``finally``,
so the count is unchanged on normal return and on exception. It never runs a
model, never touches pixels and never raises from the restore path.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TorchThreadState:
    """Thread counts observed around one guarded YOLO call."""

    before: int | None = None
    after: int | None = None
    restored: int | None = None
    restore_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "before": self.before,
            "after": self.after,
            "restored": self.restored,
            "restore_error": self.restore_error,
        }


def _torch_module() -> Any | None:
    """Return the torch module, or None when it cannot be imported."""
    try:
        import torch
    except Exception:  # noqa: BLE001 - the guard must work without torch too
        return None
    return torch


def _read_num_threads(torch_module: Any) -> int | None:
    try:
        return int(torch_module.get_num_threads())
    except Exception:  # noqa: BLE001 - a read failure disables the guard only
        return None


def current_cpu_threads() -> int | None:
    """``torch.get_num_threads()`` for diagnostics; None when torch is absent."""
    return _read_num_threads(_torch_module())


@contextmanager
def preserve_torch_num_threads() -> Iterator[TorchThreadState]:
    """Save the torch CPU thread count and restore it in ``finally``.

    The yielded state records the count before the guarded call, the count seen
    when the call finished or raised, and the count after restoration. A failure
    to restore is reported through ``restore_error`` and a warning instead of
    replacing the inference result or exception.
    """
    state = TorchThreadState()
    torch_module = _torch_module()
    if torch_module is None:
        yield state
        return
    state.before = _read_num_threads(torch_module)
    if state.before is None:
        yield state
        return
    try:
        yield state
    finally:
        state.after = _read_num_threads(torch_module)
        if state.after != state.before:
            try:
                torch_module.set_num_threads(state.before)
            except Exception as exc:  # noqa: BLE001 - never mask the YOLO result
                state.restore_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "could not restore the torch CPU thread count to %s: %s",
                    state.before, exc,
                )
        state.restored = _read_num_threads(torch_module)


__all__ = ["TorchThreadState", "current_cpu_threads", "preserve_torch_num_threads"]
