#!/usr/bin/env python3
"""Run the offline ICVP RGB batch from a source checkout.

Usage is identical to ``python -m lightnav.perception.icvp_batch``.
This wrapper only adds ``src/`` to ``sys.path`` so the command works before
``pip install -e .`` has been run on a fresh AutoDL instance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    source = root / "src"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from lightnav.perception.icvp_batch import main as batch_main

    return batch_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
