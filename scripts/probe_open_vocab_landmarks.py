#!/usr/bin/env python3
"""Offline YOLO-World probe for already-captured RGB frames.

This script is deliberately independent of Habitat and of the LightNav policy:
it only reads a local frame directory, reuses the production OVF query
extractor and the production YOLO-World adapter, and writes one JSONL row per
image.  It never starts a simulator, loads the navigation checkpoint, or
downloads a model.  Run it after the C-arm RGB capture is complete.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lightnav.memory.local_graph_fusion import _camera_sector
from lightnav.memory.open_vocab_fallback import (
    OpenVocabFallbackConfig,
    YoloWorldDetector,
    extract_open_vocab_queries,
)

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_VISUALIZATION_SUFFIX = ".png"


def _instruction(args: argparse.Namespace) -> str:
    if args.instruction_file:
        return Path(args.instruction_file).read_text(encoding="utf-8").strip()
    return str(args.instruction or "").strip()


def _image_paths(root: Path, *, recursive: bool) -> list[Path]:
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )


def _detection_payload(detection, *, width: int, height: int) -> dict:
    sector = _camera_sector(detection.bbox_xyxy, width)
    x1, y1, x2, y2 = detection.bbox_xyxy
    return {
        "query": detection.query,
        "label": detection.label,
        "confidence": float(detection.confidence),
        "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
        "bbox_normalized_xyxy": [
            float(x1) / width, float(y1) / height,
            float(x2) / width, float(y2) / height,
        ],
        "sector": sector,
        "ocr_text": None,
    }


def _draw(
    image: Image.Image, detections: list, *, output: Path,
) -> None:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, _height = canvas.size
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=2)
        sector = _camera_sector(detection.bbox_xyxy, width) or "unknown"
        label = f"{detection.query} {detection.confidence:.3f} [{sector}]"
        draw.text((max(0.0, x1), max(0.0, y1 - 12.0)), label, fill=(255, 40, 40))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe a local YOLO-World model on captured RGB frames; "
                    "no Habitat or LightNav policy is started.",
    )
    parser.add_argument("--image-dir", required=True,
                        help="Directory of already-captured RGB frames.")
    parser.add_argument("--instruction", default="",
                        help="Original navigation instruction text.")
    parser.add_argument("--instruction-file", default="",
                        help="File containing the original navigation instruction.")
    parser.add_argument("--model-path", required=True,
                        help="Local YOLO-World .pt weights (for example yolov8s-worldv2.pt).")
    parser.add_argument("--device", default="cpu",
                        help="YOLO-World inference device (default: cpu).")
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="Detector confidence floor (default: 0.25).")
    parser.add_argument("--output-jsonl", required=True,
                        help="JSONL destination for per-image detections.")
    parser.add_argument("--visualize-dir", default="",
                        help="Optional directory for annotated PNGs.")
    parser.add_argument("--recursive", action="store_true",
                        help="Search the frame directory recursively.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Probe at most N images (0 = all).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing JSONL/visualization.")
    args = parser.parse_args(argv)

    if not args.instruction and not args.instruction_file:
        parser.error("pass --instruction or --instruction-file")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    instruction = _instruction(args)
    if not instruction:
        parser.error("the instruction is empty")
    image_dir = Path(args.image_dir).expanduser()
    if not image_dir.is_dir():
        parser.error(f"image directory not found: {image_dir}")
    model_path = Path(args.model_path).expanduser()
    if not model_path.is_file():
        parser.error(f"local YOLO-World weights not found: {model_path}")
    output_path = Path(args.output_jsonl).expanduser()
    if output_path.exists() and not args.overwrite:
        parser.error(f"output already exists (use --overwrite): {output_path}")
    if not 0.0 < args.confidence <= 1.0 or not math.isfinite(args.confidence):
        parser.error("--confidence must be finite and in (0, 1]")
    if args.visualize_dir:
        visualization_root = Path(args.visualize_dir).expanduser()
        if visualization_root.exists() and not args.overwrite:
            parser.error(
                "visualization directory already exists (use --overwrite): "
                f"{visualization_root}"
            )
    else:
        visualization_root = None

    query_set = extract_open_vocab_queries(instruction)
    if not query_set.queries:
        print(
            "probe: no legal OVF query was extracted from the instruction; "
            f"rejected={json.dumps(list(query_set.rejected), ensure_ascii=False)}",
            file=sys.stderr,
        )
        return 2

    paths = _image_paths(image_dir, recursive=args.recursive)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print(f"probe: no RGB images found under {image_dir}", file=sys.stderr)
        return 2

    config = OpenVocabFallbackConfig(
        enabled=True, model_path=str(model_path), device=args.device,
        confidence=args.confidence, every_n_steps=1,
    )
    try:
        detector = YoloWorldDetector(config)
        detector.set_queries(query_set.queries)
    except Exception as exc:  # noqa: BLE001 - preparation failure must be explicit
        print(f"probe: detector setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    detection_total = 0
    rows = 0
    with output_path.open("w", encoding="utf-8") as stream:
        for index, path in enumerate(paths):
            with Image.open(path) as handle:
                image = handle.convert("RGB")
                rgb = np.asarray(image, dtype=np.uint8)
            height, width = rgb.shape[:2]
            try:
                detections = detector.detect(rgb, query_set.queries)
                error = None
            except Exception as exc:  # noqa: BLE001 - one frame must not stop the probe
                detections = []
                error = f"{type(exc).__name__}: {exc}"
            payload_detections = [
                _detection_payload(detection, width=width, height=height)
                for detection in detections
            ]
            detection_total += len(payload_detections)
            row = {
                "image": str(path),
                "image_index": index,
                "width": width,
                "height": height,
                "instruction": instruction,
                "queries": list(query_set.queries),
                "accepted_queries": [dict(item) for item in query_set.accepted],
                "rejected_queries": [dict(item) for item in query_set.rejected],
                "negated_queries": [dict(item) for item in query_set.negated],
                "unverified_text_constraints": [
                    dict(item) for item in query_set.text_constraints
                ],
                "ambiguous_queries": [
                    dict(item) for item in query_set.ambiguities
                ],
                "query_source": query_set.source,
                "detection_count": len(payload_detections),
                "detections": payload_detections,
                "error": error,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
            if visualization_root is not None:
                relative = path.relative_to(image_dir)
                name = "__".join(relative.parts)
                stem = Path(name).stem
                _draw(
                    image, detections,
                    output=visualization_root / f"{index:04d}_{stem}{_VISUALIZATION_SUFFIX}",
                )
            if error is not None:
                print(f"probe: {path}: {error}", file=sys.stderr)

    print(
        f"probe: images={rows} detections={detection_total} "
        f"queries={len(query_set.queries)} output={output_path}"
    )
    if visualization_root is not None:
        print(f"probe: visualizations={visualization_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
