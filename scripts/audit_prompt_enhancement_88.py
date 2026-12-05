#!/usr/bin/env python3
"""Offline CPU audit for P2 adaptive prompt enhancement on the 88-episode pilot.

This script is strictly read-only with respect to evaluation datasets, checkpoints,
and results. It supports two blind input sources:

1. ``--manifest <88_episode_manifest.json> --data-path <R2R_VLNCE_root>``:
   Extracts the 88 original instructions from ``val_unseen/val_unseen.json.gz``
   without exporting success/failure labels, GT paths, or goal coordinates.
   Pass ``--export-blind-instructions <path.json>`` to save the blind 88-row
   instruction file for local offline review.
2. ``--blind-instructions <path.json>``:
   Loads an already-exported blind instruction file (a JSON list or
   ``{"episodes": [...]}`` containing ``episode_id`` and ``instruction_text``).

No GPU, no Habitat server, and no model weights are required. When
``--tokenizer-path`` points to a local Hugging Face checkpoint directory, exact
tokenizer counts are used (``local_files_only=True``); otherwise a conservative
subword estimator is used and clearly labelled in every row.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightnav.instruction_enhancement import (  # noqa: E402
    HARD_MAX_GUIDANCE_TOKENS,
    INSTRUCTION_ENHANCEMENT_MODES,
    enhance_instruction,
    estimate_token_count,
    make_tokenizer_counter,
)
from lightnav.prompts import (  # noqa: E402
    UNIFIED_TRAJ_PROMPT_TEMPLATE,
    apply_prompt_guidance,
    to_rvq_prompt,
)

#: Forbidden fields that must never appear in a blind instruction export.
FORBIDDEN_BLIND_FIELDS = frozenset({
    "success",
    "oracle_success",
    "spl",
    "ndtw",
    "final_distance",
    "min_distance",
    "goals",
    "goal",
    "reference_path",
    "start_position",
    "start_rotation",
    "geodesic_distance",
    "route_length",
})


def _normalize_scene_suffix(scene_id: str) -> str:
    """Normalize mp3d/<scan>/<scan>.glb suffix for manifest-to-dataset matching."""
    normalized = str(scene_id).replace("\\", "/")
    marker = "mp3d/"
    if marker in normalized:
        return normalized[normalized.index(marker):]
    return Path(normalized).name


def _resolve_val_unseen_path(data_path: Path) -> Path:
    if data_path.is_file():
        return data_path
    candidates = (
        data_path / "val_unseen" / "val_unseen.json.gz",
        data_path / "R2R_VLNCE_v1-3_preprocessed" / "val_unseen" / "val_unseen.json.gz",
        data_path / "val_unseen.json.gz",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"could not locate val_unseen.json.gz under {data_path}")


def extract_blind_instructions_from_manifest(
    manifest_path: Path, data_path: Path,
) -> list[dict[str, str]]:
    """Extract blind (episode_id, scene_id, instruction_text) rows for manifest episodes."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_rows = manifest.get("episodes")
    if not isinstance(manifest_rows, list) or not manifest_rows:
        raise ValueError(f"manifest has no episodes list: {manifest_path}")

    dataset_file = _resolve_val_unseen_path(data_path)
    if dataset_file.suffix == ".gz":
        with gzip.open(dataset_file, "rt", encoding="utf-8") as stream:
            dataset = json.load(stream)
    else:
        dataset = json.loads(dataset_file.read_text(encoding="utf-8"))

    by_key: dict[tuple[str, str], str] = {}
    by_id: dict[str, list[tuple[str, str]]] = {}
    for ep in dataset.get("episodes", []):
        ep_id = str(ep["episode_id"])
        scene = _normalize_scene_suffix(str(ep.get("scene_id", "")))
        instr = ep.get("instruction", {})
        text = instr.get("instruction_text", "") if isinstance(instr, dict) else str(instr)
        by_key[(scene, ep_id)] = text
        by_id.setdefault(ep_id, []).append((scene, text))

    extracted: list[dict[str, str]] = []
    for row in manifest_rows:
        ep_id = str(row.get("habitat_episode_id", row.get("episode_id")))
        raw_scene = str(row.get("scene_id", row.get("dataset_scene_id", "")))
        scene = _normalize_scene_suffix(raw_scene)
        text = by_key.get((scene, ep_id))
        if text is None:
            matches = by_id.get(ep_id, [])
            if len(matches) == 1:
                scene, text = matches[0]
            else:
                raise KeyError(f"manifest episode not found in dataset: ({raw_scene}, {ep_id})")
        extracted.append({
            "episode_id": ep_id,
            "scene_id": scene,
            "instruction_text": text,
        })
    return extracted


def load_blind_instructions(path: Path) -> list[dict[str, str]]:
    """Load blind instruction records, strictly stripping any non-blind fields."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "episodes" in payload and isinstance(payload["episodes"], list):
            raw_rows = payload["episodes"]
        else:
            # Support dict keyed by episode_id (e.g. .audit_data/gt/episodes.json)
            raw_rows = []
            for key, value in payload.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("episode_id", str(key))
                    raw_rows.append(item)
    elif isinstance(payload, list):
        raw_rows = payload
    else:
        raise ValueError(f"unsupported instruction file format: {path}")

    rows: list[dict[str, str]] = []
    for item in raw_rows:
        if not isinstance(item, dict):
            raise ValueError("instruction row must be an object")
        ep_id = str(item.get("episode_id", item.get("habitat_episode_id", "")))
        scene_id = _normalize_scene_suffix(str(item.get("scene_id", "")))
        raw_instr = item.get("instruction_text")
        if raw_instr is None:
            instr_obj = item.get("instruction", "")
            raw_instr = (
                instr_obj.get("instruction_text", instr_obj.get("text", ""))
                if isinstance(instr_obj, dict)
                else str(instr_obj)
            )
        rows.append({
            "episode_id": ep_id,
            "scene_id": scene_id,
            "instruction_text": str(raw_instr),
        })
    return rows


def export_blind_instructions(rows: list[dict[str, str]], output_path: Path) -> None:
    """Write a strictly blind instruction file containing zero labels/GT/coordinates."""
    sanitized = []
    for row in rows:
        clean = {
            "episode_id": str(row["episode_id"]),
            "scene_id": _normalize_scene_suffix(str(row.get("scene_id", ""))),
            "instruction_text": str(row["instruction_text"]),
        }
        if FORBIDDEN_BLIND_FIELDS & set(clean):
            raise RuntimeError("forbidden field leaked into blind export")
        sanitized.append(clean)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "lightnav_blind_instructions_v1",
        "count": len(sanitized),
        "contains_eval_labels": False,
        "contains_gt_paths_or_goals": False,
        "episodes": sanitized,
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _load_local_tokenizer(tokenizer_path: Path | None):
    if tokenizer_path is None:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        local_files_only=True,
        trust_remote_code=True,
    )


def build_rvq_prompt(instruction: str, guidance: str = "", *, video_segments: int = 1) -> str:
    template = apply_prompt_guidance(UNIFIED_TRAJ_PROMPT_TEMPLATE, guidance) if guidance else UNIFIED_TRAJ_PROMPT_TEMPLATE
    rvq_template = to_rvq_prompt(template)
    videos = " ".join(["<video>"] * video_segments)
    return rvq_template.format(task=instruction, videos=videos, horizon=10)


def audit_instructions(
    rows: list[dict[str, str]],
    *,
    modes: tuple[str, ...],
    tokenizer: Any = None,
    context_limit_tokens: int = 2560,
    generation_reserve_tokens: int = 64,
    safety_margin_tokens: int = 1,
    video_tokens_reserve: int = 0,
) -> list[dict[str, Any]]:
    """Run offline audit across selected modes for every blind instruction row."""
    real_counter = make_tokenizer_counter(tokenizer)
    count_fn = real_counter if real_counter is not None else estimate_token_count
    token_source = "tokenizer" if real_counter is not None else "approx_subword"

    records: list[dict[str, Any]] = []
    for row in rows:
        ep_id = str(row["episode_id"])
        raw = str(row["instruction_text"])
        orig_prompt = build_rvq_prompt(raw, "")
        orig_prompt_tokens = int(count_fn(orig_prompt))
        orig_instr_tokens = int(count_fn(raw))

        for mode in modes:
            # Strictly pass ONLY raw instruction and mode (never ep_id or scene_id).
            res = enhance_instruction(raw, mode, token_counter=real_counter)
            enhanced_prompt = build_rvq_prompt(raw, res.guidance)
            enh_prompt_tokens = int(count_fn(enhanced_prompt))
            delta_tokens = enh_prompt_tokens - orig_prompt_tokens

            # Full-prompt serving context budget check (text + optional video reserve + gen reserve).
            total_budget_used = (
                enh_prompt_tokens
                + video_tokens_reserve
                + generation_reserve_tokens
                + safety_margin_tokens
            )
            full_budget_headroom = context_limit_tokens - total_budget_used
            full_budget_ok = full_budget_headroom >= 0

            # Invariants check.
            task_tag_intact = f"<navigation_task>{raw}</navigation_task>" in enhanced_prompt
            rvq_output_intact = enhanced_prompt.endswith(
                "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. "
            )
            no_extra_task_tags = enhanced_prompt.count("</navigation_task>") == 1
            within_hard_cap = res.guidance_tokens <= HARD_MAX_GUIDANCE_TOKENS and delta_tokens <= HARD_MAX_GUIDANCE_TOKENS

            semantic_drift_flag = (
                "PASS"
                if (res.guard_passed and task_tag_intact and rvq_output_intact and no_extra_task_tags and within_hard_cap and full_budget_ok)
                else "FAIL"
            )

            gate_dict = res.selective_gate.to_dict() if res.selective_gate is not None else None
            records.append({
                "episode_id": ep_id,
                "mode": mode,
                "original_instruction": raw,
                "original_prompt": orig_prompt,
                "original_prompt_sha256": hashlib.sha256(orig_prompt.encode("utf-8")).hexdigest(),
                "e3_candidate_guidance": gate_dict["e3_candidate_guidance"] if gate_dict is not None else None,
                "enhanced_guidance": res.guidance,
                "enhanced_prompt": enhanced_prompt,
                "enhanced_prompt_sha256": hashlib.sha256(enhanced_prompt.encode("utf-8")).hexdigest(),
                "triggered_rules": list(res.triggered_rules),
                "fallback_reason": res.fallback_reason,
                "selected_spatial_constraint": gate_dict["selected_spatial_constraint"] if gate_dict is not None else None,
                "clause_index": gate_dict["clause_index"] if gate_dict is not None else None,
                "role": gate_dict["role"] if gate_dict is not None else None,
                "kind": gate_dict["kind"] if gate_dict is not None else None,
                "gate_checks": gate_dict["gate_checks"] if gate_dict is not None else {},
                "rejection_reasons": gate_dict["rejection_reasons"] if gate_dict is not None else [],
                "semantic_structure": res.structure.to_dict(),
                "orig_instruction_tokens": orig_instr_tokens,
                "orig_prompt_tokens": orig_prompt_tokens,
                "enhanced_prompt_tokens": enh_prompt_tokens,
                "guidance_tokens": res.guidance_tokens,
                "delta_tokens": delta_tokens,
                "token_count_source": token_source,
                "context_limit_tokens": context_limit_tokens,
                "full_prompt_budget_headroom": full_budget_headroom,
                "full_prompt_budget_ok": full_budget_ok,
                "task_tag_intact": task_tag_intact,
                "rvq_output_intact": rvq_output_intact,
                "guard_passed": res.guard_passed,
                "semantic_drift_or_new_fact": semantic_drift_flag,
            })
    return records


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def write_audit_outputs(
    records: list[dict[str, Any]],
    output_dir: Path,
    *,
    modes: tuple[str, ...],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "audit_88.jsonl"
    csv_path = output_dir / "audit_88.csv"
    md_path = output_dir / "audit_88.md"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_fields = [
        "episode_id",
        "mode",
        "original_instruction",
        "e3_candidate_guidance",
        "triggered_rules",
        "fallback_reason",
        "clause_index",
        "role",
        "kind",
        "rejection_reasons",
        "enhanced_guidance",
        "orig_prompt_tokens",
        "enhanced_prompt_tokens",
        "delta_tokens",
        "full_prompt_budget_headroom",
        "full_prompt_budget_ok",
        "token_count_source",
        "task_tag_intact",
        "rvq_output_intact",
        "semantic_drift_or_new_fact",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k) for k in csv_fields}
            row["triggered_rules"] = "+".join(rec["triggered_rules"])
            row["rejection_reasons"] = ";".join(rec.get("rejection_reasons") or [])
            writer.writerow(row)

    lines: list[str] = [
        "# Offline Prompt Enhancement Audit",
        "",
        f"- Total audit rows: {len(records)} ({len(records) // max(1, len(modes))} episodes x {len(modes)} modes)",
        f"- Token count source: `{records[0]['token_count_source'] if records else 'none'}`",
        "",
        "## Per-Mode Summary",
        "",
        "| Mode | Episodes | Enhanced | Pass-Through/Fallback | Mean Delta Tokens | Max Delta Tokens | All Budget & Guard PASS |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for mode in modes:
        mode_recs = [r for r in records if r["mode"] == mode]
        n = len(mode_recs)
        enhanced = sum(1 for r in mode_recs if r["enhanced_guidance"])
        unchanged = n - enhanced
        deltas = [int(r["delta_tokens"]) for r in mode_recs]
        mean_d = (sum(deltas) / n) if n else 0.0
        max_d = max(deltas) if deltas else 0
        all_pass = all(r["semantic_drift_or_new_fact"] == "PASS" for r in mode_recs)
        lines.append(
            f"| `{mode}` | {n} | {enhanced} | {unchanged} | {mean_d:.2f} | {max_d} | `{all_pass}` |"
        )
        fb_counts = Counter(r["fallback_reason"] for r in mode_recs if r["fallback_reason"])
        if fb_counts:
            summary_fb = ", ".join(f"{k}={v}" for k, v in sorted(fb_counts.items()))
            lines.append(f"  - `{mode}` fallback reasons: {summary_fb}")

    # Emit detailed table for the primary adaptive mode if present, else last mode.
    primary_mode = "adaptive_full" if "adaptive_full" in modes else modes[-1]
    primary_recs = [r for r in records if r["mode"] == primary_mode]
    lines.extend([
        "",
        f"## Detailed Episode Table (`{primary_mode}`)",
        "",
        "| Episode ID | Original Instruction | Triggered Rules | Fallback Reason | Enhanced Guidance (P2) | Prompt Tokens (Orig -> Enh, Delta) | Guard/Budget |",
        "|---|---|---|---|---|---|---|",
    ])
    for rec in primary_recs:
        rules_str = "+".join(rec["triggered_rules"]) or "OFF"
        fb_str = rec["fallback_reason"] or "-"
        guid_str = rec["enhanced_guidance"] or "(unchanged)"
        tok_str = f"{rec['orig_prompt_tokens']} -> {rec['enhanced_prompt_tokens']} (+{rec['delta_tokens']})"
        lines.append(
            f"| {rec['episode_id']} "
            f"| {_escape_md_cell(rec['original_instruction'])} "
            f"| `{rules_str}` "
            f"| `{fb_str}` "
            f"| {_escape_md_cell(guid_str)} "
            f"| {tok_str} "
            f"| `{rec['semantic_drift_or_new_fact']}` |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline audit for P2 adaptive prompt enhancement.")
    parser.add_argument("--blind-instructions", type=Path, default=None,
                        help="Path to blind JSON file with episode_id and instruction_text.")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Path to 88_episode_manifest.json (used with --data-path).")
    parser.add_argument("--data-path", type=Path, default=None,
                        help="Path to R2R_VLNCE_v1-3_preprocessed root or val_unseen.json.gz.")
    parser.add_argument("--export-blind-instructions", type=Path, default=None,
                        help="Optional output path to save strictly blind instruction JSON.")
    parser.add_argument("--tokenizer-path", type=Path, default=None,
                        help="Optional local HuggingFace checkpoint directory for exact token counts.")
    parser.add_argument("--modes", nargs="+", choices=INSTRUCTION_ENHANCEMENT_MODES,
                        default=["off", "static_uniform", "adaptive_full"],
                        help="Enhancement modes to audit.")
    parser.add_argument("--context-limit-tokens", type=int, default=2560,
                        help="Serving max_model_len budget (default: 2560 for LightNav vLLM).")
    parser.add_argument("--generation-reserve-tokens", type=int, default=64)
    parser.add_argument("--video-tokens-reserve", type=int, default=0,
                        help="Optional worst-case visual token reserve when checking full-prompt headroom.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for audit_88.jsonl, audit_88.csv, and audit_88.md.")
    args = parser.parse_args(argv)

    if args.blind_instructions is not None:
        rows = load_blind_instructions(args.blind_instructions)
    elif args.manifest is not None and args.data_path is not None:
        rows = extract_blind_instructions_from_manifest(args.manifest, args.data_path)
    else:
        parser.error("Provide either --blind-instructions or both --manifest and --data-path")

    if args.export_blind_instructions is not None:
        export_blind_instructions(rows, args.export_blind_instructions)

    tokenizer = _load_local_tokenizer(args.tokenizer_path)
    modes = tuple(args.modes)
    records = audit_instructions(
        rows,
        modes=modes,
        tokenizer=tokenizer,
        context_limit_tokens=args.context_limit_tokens,
        generation_reserve_tokens=args.generation_reserve_tokens,
        video_tokens_reserve=args.video_tokens_reserve,
    )
    write_audit_outputs(records, args.output_dir, modes=modes)
    print(
        f"[audit_prompt_enhancement_88] audited {len(rows)} episodes across modes={list(modes)} "
        f"-> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
