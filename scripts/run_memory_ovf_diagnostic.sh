#!/usr/bin/env bash
# C vs C+OVF diagnostic launcher: five exact Episodes, one at a time.
#
# This script does not modify or replace the existing C168/C4/D/E/F/G/H
# launchers.  It reuses their C-group configuration and only adds/removes the
# three OVF switches:
#   --memory_ovf_enabled
#   --memory_ovf_model_path
#   --memory_ovf_device
#
# Every run gets its own output directory and log.  --trace_steps is always
# preserved so the C-arm RGB and the final model-input audit are captured.
#
# DRY_RUN defaults to 1: paths, the full C168 flag contract, the 88-Episode
# manifest and the CPU client import are validated; no Habitat, GPU, server or
# model load is started.  YOLO-World/CLIP assets are preflighted by the actual
# run before the navigation engine; the dry-run does not import them.
#
# Required:
#   EPISODE_MANIFEST_PATH  existing 88-Episode episode_manifest.json
#   CLIENT_PYTHON          interpreter that can import lightnav.cli.eval_habitat
# Optional:
#   C_CONFIG_SNAPSHOT      completed AutoDL C-run config_snapshot.yaml (JSON)
#   OVF_MODEL_PATH         local yolov8s-worldv2.pt (required for C+OVF)
#   RUN_MODES              default "C C+OVF"
#   EPISODE_IDS            default "625 1697 573 1250 168"
#   DRY_RUN                1 (default) or 0
set -euo pipefail

TAG="[memory_ovf_diagnostic]"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

YOLO_MODEL_PATH=${YOLO_MODEL_PATH:-/root/autodl-tmp/models/yolo11/yolo11n.pt}
SEG_MODEL_PATH=${SEG_MODEL_PATH:-/root/autodl-tmp/models/yolo11/yolo11n-seg.pt}
GROUNDER_CHECKPOINT=${GROUNDER_CHECKPOINT:-/root/autodl-tmp/models/vil3dref/model_epoch_96.pt}
GROUNDER_CONFIG=${GROUNDER_CONFIG:-$REPO_ROOT/references/vil3dref/og3d_src/configs/nr3d_gtlabelpcd_mix_model.yaml}
GROUNDER_BERT_VOCAB=${GROUNDER_BERT_VOCAB:-/root/autodl-tmp/models/vil3dref/vocab.txt}
HABITAT_CONDA_ENV=${HABITAT_CONDA_ENV:-habitat}
CLIENT_PYTHON=${CLIENT_PYTHON:-$REPO_ROOT/.venv/bin/python}
OVF_MODEL_PATH=${OVF_MODEL_PATH:-}
OVF_DEVICE=${OVF_DEVICE:-cpu}
RUN_MODES=${RUN_MODES:-"C C+OVF"}
EPISODE_IDS=${EPISODE_IDS:-"625 1697 573 1250 168"}
DRY_RUN=${DRY_RUN:-1}
C_CONFIG_SNAPSHOT=${C_CONFIG_SNAPSHOT:-}
EPISODE_MANIFEST_PATH=${EPISODE_MANIFEST_PATH:-}

if [ "$DRY_RUN" != "0" ] && [ "$DRY_RUN" != "1" ]; then
    echo "$TAG ERROR: DRY_RUN must be 0 or 1 (got '$DRY_RUN')" >&2
    exit 2
fi
if [ -z "$EPISODE_MANIFEST_PATH" ]; then
    echo "$TAG ERROR: set EPISODE_MANIFEST_PATH to the existing 88-Episode manifest" >&2
    exit 1
fi
if [ ! -f "$EPISODE_MANIFEST_PATH" ]; then
    echo "$TAG ERROR: manifest not found: $EPISODE_MANIFEST_PATH" >&2
    exit 1
fi
if [ ! -x "$CLIENT_PYTHON" ]; then
    echo "$TAG ERROR: CLIENT_PYTHON is not executable: $CLIENT_PYTHON" >&2
    exit 1
fi
if [ -n "$C_CONFIG_SNAPSHOT" ] && [ ! -f "$C_CONFIG_SNAPSHOT" ]; then
    echo "$TAG ERROR: C config snapshot not found: $C_CONFIG_SNAPSHOT" >&2
    exit 1
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_ROOT=${OUTPUT_ROOT:-$REPO_ROOT/output/memory_ovf_diagnostic_$TIMESTAMP}
while [[ "$OUTPUT_ROOT" == */ && "$OUTPUT_ROOT" != / ]]; do
    OUTPUT_ROOT="${OUTPUT_ROOT%/}"
done
if [ -e "$OUTPUT_ROOT" ] && [ ! -d "$OUTPUT_ROOT" ]; then
    echo "$TAG ERROR: output base is not a directory: $OUTPUT_ROOT" >&2
    exit 1
fi
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/resolved"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lightnav_ovf_diag.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
BASE_ARGS_FILE="$WORK_DIR/base_client_args.txt"
PLAN_TSV="$WORK_DIR/episodes.tsv"
BASE_ENV_FILE="$WORK_DIR/base_env.sh"

# ---------------------------------------------------------------------------
# Read the completed C-run snapshot if supplied.  Environment values always
# win; the snapshot only fills variables that are currently unset.
# ---------------------------------------------------------------------------
if [ -n "$C_CONFIG_SNAPSHOT" ]; then
    "$CLIENT_PYTHON" - "$C_CONFIG_SNAPSHOT" "$BASE_ENV_FILE" "$BASE_ARGS_FILE" <<'PY'
import json
import os
import shlex
import sys
from pathlib import Path

snapshot_path, env_path, args_path = map(Path, sys.argv[1:4])
snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
if not isinstance(snapshot, dict):
    raise SystemExit("C config snapshot must be a JSON object")
common = snapshot.get("common") or {}
if not isinstance(common, dict):
    raise SystemExit("C config snapshot common block must be an object")
values = {
    "MODEL_PATH": common.get("model_path"),
    "BACKEND": common.get("backend"),
    "TASK": common.get("task"),
    "SPLIT": common.get("split"),
    "HABITAT_CONFIG": common.get("habitat_config"),
    "DATA_PATH": common.get("data_path"),
    "SCENES_DIR": common.get("scenes_dir"),
    "SEED": common.get("seed"),
    "MAX_STEPS": common.get("max_steps"),
    "GPU_MEM_UTIL": common.get("gpu_memory_utilization"),
    "ACTION_TOKENIZER_BUNDLE": common.get("action_tokenizer_bundle"),
}
gpu_ids = common.get("gpu_ids")
if isinstance(gpu_ids, list) and gpu_ids:
    values["GPU_IDS"] = " ".join(str(value) for value in gpu_ids)

# Reconstruct the C-run's extra client flags (not the eval launcher's model /
# episode / output flags).  Older snapshots may only have client_args.
extra = []
if "client_non_memory_args" in common:
    extra.extend(common.get("client_non_memory_args", []) or [])
    extra.extend(snapshot.get("memory_args", []) or [])
elif snapshot.get("client_args"):
    # Older snapshots may expose only the full eval client argv.  Strip the
    # eval-level model/episode/output options below and keep the rest.
    extra.extend(snapshot.get("client_args", []) or [])
else:
    extra.extend(snapshot.get("memory_args", []) or [])
if not all(isinstance(token, str) for token in extra):
    raise SystemExit("C config snapshot client args must be strings")


def option_value(name):
    for position, token in enumerate(extra):
        if token == name and position + 1 < len(extra):
            return extra[position + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return None


# Asset paths live in the C memory flags, not in common.  Use them for the
# launcher's preflight checks without re-guessing the C asset layout.
for name, option in {
    "YOLO_MODEL_PATH": "--memory_extractor_model_path",
    "SEG_MODEL_PATH": "--spatial_l3_seg_model_path",
    "GROUNDER_CHECKPOINT": "--spatial_l3_grounder_checkpoint",
    "GROUNDER_CONFIG": "--spatial_l3_grounder_config",
    "GROUNDER_BERT_VOCAB": "--spatial_l3_grounder_bert_vocab",
}.items():
    value = option_value(option)
    if value and not os.environ.get(name):
        values[name] = value

lines = []
for name, value in values.items():
    if value is None or value == "":
        continue
    if os.environ.get(name):
        continue
    lines.append(f"export {name}={shlex.quote(str(value))}")
env_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

value_options = {
    "--model_path", "--backend", "--episodes", "--max_steps",
    "--gpu_memory_utilization", "--output_dir", "--server", "--seed",
    "--action_tokenizer_bundle", "--progress_shard_index",
    "--progress_shard_count", "--languages", "--memory_ovf_model_path",
    "--memory_ovf_device", "--single-scene-id", "--single-episode-id",
    "--split-id", "--split-num", "--port", "--ready-file", "--data-path",
    "--scenes-dir", "--config", "--pilot-manifest", "--success-distance",
    "--navmesh-cell-height",
}
drop_flags = {
    "--trace_steps", "--no_force_stop", "--verbose", "--memory_ovf_enabled",
}
kept = []
index = 0
while index < len(extra):
    token = extra[index]
    name = token.split("=", 1)[0]
    if name in drop_flags:
        index += 1
        continue
    if name in value_options:
        index += 2
        continue
    kept.append(token)
    index += 1
args_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
PY
    # shellcheck disable=SC1090
    source "$BASE_ENV_FILE"
fi

# Environment values win, then the C snapshot, then the frozen C168 defaults.
MODEL_PATH=${MODEL_PATH:-/root/autodl-tmp/LightNav-0-codex-ablation/checkpoints/LightNav-0}
DATA_PATH=${DATA_PATH:-/root/autodl-tmp/LightNav-0-codex/data/datasets/R2R_VLNCE_v1-3_preprocessed}
SCENES_DIR=${SCENES_DIR:-/root/autodl-tmp/LightNav-0-codex/data/scene_datasets}
HABITAT_CONFIG=${HABITAT_CONFIG:-$REPO_ROOT/habitat_server/configs/vlnce_r2r.yaml}
BACKEND=${BACKEND:-vllm_local}
TASK=${TASK:-vlnce}
SPLIT=${SPLIT:-val_unseen}
SEED=${SEED:-42}
MAX_STEPS=${MAX_STEPS:-500}
GPU_IDS=${GPU_IDS:-0}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.60}
ACTION_TOKENIZER_BUNDLE=${ACTION_TOKENIZER_BUNDLE:-}

# Export the base environment after the snapshot defaults have been applied.
export MODEL_PATH YOLO_MODEL_PATH SEG_MODEL_PATH DATA_PATH SCENES_DIR
export HABITAT_CONFIG CLIENT_PYTHON HABITAT_CONDA_ENV
export BACKEND TASK SPLIT GPU_IDS GPU_MEM_UTIL
export ACTION_TOKENIZER_BUNDLE

for path in "$MODEL_PATH" "$YOLO_MODEL_PATH" "$SEG_MODEL_PATH" \
    "$GROUNDER_CHECKPOINT" "$GROUNDER_CONFIG" "$GROUNDER_BERT_VOCAB" \
    "$HABITAT_CONFIG"; do
    if [ ! -e "$path" ]; then
        echo "$TAG ERROR: missing required path: $path" >&2
        exit 1
    fi
done
for path in "$DATA_PATH" "$SCENES_DIR" "$MODEL_PATH"; do
    if [ ! -d "$path" ]; then
        echo "$TAG ERROR: missing required directory: $path" >&2
        exit 1
    fi
done

for mode in $RUN_MODES; do
    case "$mode" in
        C) ;;
        C+OVF)
            if [ -z "$OVF_MODEL_PATH" ]; then
                echo "$TAG ERROR: C+OVF requires OVF_MODEL_PATH (yolov8s-worldv2.pt)" >&2
                exit 1
            fi
            if [ ! -f "$OVF_MODEL_PATH" ]; then
                echo "$TAG ERROR: OVF model not found: $OVF_MODEL_PATH" >&2
                exit 1
            fi
            ;;
        *)
            echo "$TAG ERROR: RUN_MODES entries must be C or C+OVF (got '$mode')" >&2
            exit 2
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Resolve each exact Episode from the shared 88-Episode manifest.  The scene
# path comes from the manifest's scene_id, never from an Episode-number guess.
# ---------------------------------------------------------------------------
"$CLIENT_PYTHON" - "$EPISODE_MANIFEST_PATH" "$SCENES_DIR" "$EPISODE_IDS" \
    "$PLAN_TSV" <<'PY'
import json
import sys
from pathlib import Path

manifest_path, scenes_dir, episode_ids, output = sys.argv[1:5]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
if not isinstance(manifest, dict):
    raise SystemExit("manifest must be a JSON object")
rows = manifest.get("episodes")
if not isinstance(rows, list) or not rows:
    raise SystemExit("manifest requires a nonempty episodes list")
if manifest.get("split") not in (None, "val_unseen"):
    raise SystemExit("manifest must be the val_unseen 88-Episode manifest")
expected_count = manifest.get("expected_count")
if expected_count is not None and expected_count != 88:
    raise SystemExit(
        f"manifest expected_count must be 88 (got {expected_count!r})"
    )
if len(rows) != 88:
    raise SystemExit(
        f"manifest must contain the 88-Episode selection (got {len(rows)} rows)"
    )
targets = str(episode_ids).split()
scene_root = Path(scenes_dir)
lines = []
for target in targets:
    matches = [
        row for row in rows
        if isinstance(row, dict)
        and str(row.get("episode_id", row.get("habitat_episode_id", ""))) == target
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"Episode {target!r} must occur exactly once in the manifest; "
            f"found {len(matches)}"
        )
    row = matches[0]
    scene_id = row.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id.strip() or "\x00" in scene_id:
        raise SystemExit(f"Episode {target!r} lacks a usable scene_id")
    if "data/scene_datasets/" in scene_id:
        relative = scene_id.split("data/scene_datasets/", 1)[1]
        scene_path = scene_root / relative
    else:
        candidate = Path(scene_id)
        scene_path = candidate if candidate.is_absolute() else scene_root / candidate
    if scene_path.suffix.lower() != ".glb":
        raise SystemExit(
            f"Episode {target!r} manifest scene_id is not a .glb path "
            f"({scene_id!r}); refusing to guess a scene path"
        )
    if not scene_path.is_file():
        raise SystemExit(
            f"Episode {target!r} resolved scene is missing: {scene_path}"
        )
    lines.append(f"{target}\t{scene_path}\t{scene_id}")
Path(output).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

# ---------------------------------------------------------------------------
# Build the base C client flags.  A supplied snapshot supplies the authoritative
# memory/Grounder/Prompt flags; otherwise use the frozen C168 contract.
# ---------------------------------------------------------------------------
BASE_CLIENT_ARGS=()
if [ -n "$C_CONFIG_SNAPSHOT" ] && [ ! -s "$BASE_ARGS_FILE" ]; then
    echo "$TAG ERROR: C config snapshot supplied no C memory/Grounder/Prompt flags" >&2
    exit 1
fi
if [ -s "$BASE_ARGS_FILE" ]; then
    while IFS= read -r line; do
        [ -n "$line" ] && BASE_CLIENT_ARGS+=("$line")
    done < "$BASE_ARGS_FILE"
else
    BASE_CLIENT_ARGS=(
        --memory_enabled --memory_strategy hierarchical
        --memory_layers short,mid,long --memory_top_k 5 --memory_max_context_chars 600
        --memory_extractor yolo11 --memory_extractor_model_path "$YOLO_MODEL_PATH"
        --memory_extractor_device cpu --memory_extractor_confidence 0.25
        --memory_extract_every_n_steps 5
        --local_graph_enabled --local_graph_scope episode_local
        --local_graph_prompt_max_chars 320 --local_graph_max_landmarks 2
        --local_graph_reactivation_steps 8
        --memory_prompt_mode l1_original_only
        --spatial_l3_mode geometry_on_demand
        --spatial_l3_seg_model_path "$SEG_MODEL_PATH" --spatial_l3_seg_device cpu
        --spatial_l3_seg_confidence 0.25 --spatial_l3_seg_every_n_steps 5
        --spatial_l3_evidence_min_iou 0.5 --spatial_l3_evidence_ambiguity_margin 0.1
        --spatial_l3_min_injection_confidence 0.5
        --spatial_l3_rgb_sidecar
        --spatial_l3_instance_grounder
        --spatial_l3_grounder_checkpoint "$GROUNDER_CHECKPOINT"
        --spatial_l3_grounder_config "$GROUNDER_CONFIG"
        --spatial_l3_grounder_device cuda
        --spatial_l3_grounder_bert_vocab "$GROUNDER_BERT_VOCAB"
        --spatial_l3_grounder_seed 0
        --spatial_l3_grounder_selection eligible
        --spatial_l3_grounder_landmark_queries
        --spatial_l3_grounder_geometry_fallback
        --spatial_l3_grounder_ordered_landmarks
        --no-spatial_l3_grounder_include_missing_landmark_placeholders
        --no-spatial_l3_grounder_preserve_original_spatial_fact
        --spatial_l3_history_admission_mode once_per_object
        --prompt_measurement_enabled
    )
fi
require_arg() {
    case " ${BASE_CLIENT_ARGS[*]} " in
        *" $1 "*) ;;
        *) echo "$TAG ERROR: C base config lacks $1" >&2; exit 1 ;;
    esac
}
require_pair() {
    case " ${BASE_CLIENT_ARGS[*]} " in
        *" $1 $2 "*) ;;
        *) echo "$TAG ERROR: C base config must use '$1 $2'" >&2; exit 1 ;;
    esac
}
require_arg --memory_enabled
require_arg --local_graph_enabled
require_pair --memory_prompt_mode l1_original_only
require_pair --memory_extractor yolo11
require_pair --spatial_l3_mode geometry_on_demand
require_arg --spatial_l3_rgb_sidecar
require_arg --spatial_l3_instance_grounder
require_pair --spatial_l3_grounder_selection eligible
require_arg --spatial_l3_grounder_landmark_queries
require_arg --spatial_l3_grounder_geometry_fallback
require_arg --spatial_l3_grounder_ordered_landmarks
require_arg --no-spatial_l3_grounder_include_missing_landmark_placeholders
require_arg --no-spatial_l3_grounder_preserve_original_spatial_fact
require_pair --spatial_l3_history_admission_mode once_per_object

# Record the immutable experiment plan once, before any Episode starts.
"$CLIENT_PYTHON" - "$OUTPUT_ROOT" "$EPISODE_MANIFEST_PATH" "$C_CONFIG_SNAPSHOT" \
    "$RUN_MODES" "$OVF_MODEL_PATH" "$OVF_DEVICE" "$DRY_RUN" "$PLAN_TSV" \
    "${BASE_CLIENT_ARGS[@]}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

(output_root, manifest_path, snapshot_path, modes, ovf_model, ovf_device,
 dry_run, plan_tsv, *base_args) = sys.argv[1:]
root = Path(output_root)
manifest_digest = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
episodes = []
for line in Path(plan_tsv).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    episode_id, scene_path, scene_id = line.split("\t")
    episodes.append({
        "habitat_episode_id": episode_id,
        "scene_id": scene_id,
        "scene_path": scene_path,
        "rollout_idx": 0,
    })
payload = {
    "protocol": "memory_ovf_diagnostic_v1",
    "purpose": "C vs C+OVF single-Episode diagnostics only; not a full 88 run",
    "manifest_path": str(manifest_path),
    "manifest_sha256": manifest_digest,
    "base_config_snapshot": str(snapshot_path) if snapshot_path else None,
    "base_config_snapshot_sha256": (
        hashlib.sha256(Path(snapshot_path).read_bytes()).hexdigest()
        if snapshot_path else None
    ),
    "modes": modes.split(),
    "only_algorithmic_difference": {
        "C": "OVF off",
        "C+OVF": "OVF on",
        "ovf_model_path": ovf_model or None,
        "ovf_device": ovf_device,
        "schedule": "existing --memory_extract_every_n_steps",
        "confidence": "existing --memory_extractor_confidence (initial 0.25)",
    },
    "base_client_args": base_args,
    "episodes": episodes,
    "dry_run": dry_run == "1",
}
path = root / "resolved" / "diagnostic_plan.json"
if path.exists():
    raise SystemExit(f"refusing to overwrite existing plan: {path}")
path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

bash -n scripts/eval_habitat.sh
if [ "$DRY_RUN" = "1" ]; then
    CUDA_VISIBLE_DEVICES= PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
        "$CLIENT_PYTHON" -c "import lightnav.cli.eval_habitat" >/dev/null
fi

while IFS=$'\t' read -r episode_id scene_path scene_manifest_id; do
    [ -n "$episode_id" ] || continue
    for mode in $RUN_MODES; do
        mode_slug="C"
        [ "$mode" = "C+OVF" ] && mode_slug="C_OVF"
        run_output="$OUTPUT_ROOT/group_$mode_slug/episode_$episode_id/run"
        log_path="$OUTPUT_ROOT/logs/${mode_slug}_episode_${episode_id}.log"
        resolved_path="$OUTPUT_ROOT/resolved/${mode_slug}_episode_${episode_id}.json"
        if [ -e "$run_output" ] && [ ! -d "$run_output" ]; then
            echo "$TAG ERROR: run output is not a directory: $run_output" >&2
            exit 1
        fi
        if [ -d "$run_output" ] && [ -n "$(find "$run_output" -mindepth 1 -print -quit)" ]; then
            echo "$TAG ERROR: run output must be new or empty: $run_output" >&2
            exit 1
        fi
        mode_args=("${BASE_CLIENT_ARGS[@]}" --trace_steps --verbose --no_force_stop)
        if [ "$mode" = "C+OVF" ]; then
            mode_args+=(
                --memory_ovf_enabled
                --memory_ovf_model_path "$OVF_MODEL_PATH"
                --memory_ovf_device "$OVF_DEVICE"
            )
        fi
        client_args="$(printf '%s ' "${mode_args[@]}")"
        if ! "$CLIENT_PYTHON" - "$resolved_path" "$OUTPUT_ROOT" "$episode_id" \
            "$scene_manifest_id" "$scene_path" "$mode" "$client_args" \
            "$SEED" "$MAX_STEPS" "$GPU_IDS" "$GPU_MEM_UTIL" <<'PY'
import json
import shlex
import sys
from pathlib import Path

(resolved_path, output_root, episode_id, scene_id, scene_path, mode,
 client_args, seed, max_steps, gpu_ids, gpu_mem) = sys.argv[1:12]
tokens = shlex.split(client_args)
if mode == "C":
    if any(token.startswith("--memory_ovf_") for token in tokens):
        raise SystemExit("C arm must not contain OVF flags")
elif mode == "C+OVF":
    for required in ("--memory_ovf_enabled", "--memory_ovf_model_path",
                     "--memory_ovf_device"):
        if required not in tokens:
            raise SystemExit(f"C+OVF arm lacks {required}")
else:
    raise SystemExit(f"unknown mode: {mode}")
if "--trace_steps" not in tokens:
    raise SystemExit("diagnostic run must keep --trace_steps")
payload = {
    "protocol": "memory_ovf_diagnostic_episode_v1",
    "mode": mode,
    "episode": {
        "habitat_episode_id": str(episode_id),
        "scene_id": scene_id,
        "scene_path": scene_path,
        "rollout_idx": 0,
    },
    "client_args": tokens,
    "frozen": {
        "seed": int(seed),
        "max_steps": int(max_steps),
        "episodes_per_run": 1,
        "force_stop": False,
        "gpu_ids": gpu_ids.split(),
        "gpu_memory_utilization": float(gpu_mem),
    },
    "output_root": str(Path(output_root) / "group_C" / f"episode_{episode_id}" / "run")
    if mode == "C" else
    str(Path(output_root) / "group_C_OVF" / f"episode_{episode_id}" / "run"),
}
target = Path(resolved_path)
target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
        then
            echo "$TAG ERROR: failed to write resolved config for $mode Episode $episode_id" >&2
            exit 1
        fi
        server_args="--single-scene-id $scene_path --single-episode-id $episode_id"
        echo "$TAG mode=$mode episode=$episode_id rollout=0 scene=$scene_manifest_id"
        echo "  SERVER_ARGS='$server_args' \\"
        echo "  EPISODES=1 MAX_STEPS='$MAX_STEPS' NO_FORCE_STOP=1 SEED='$SEED' \\"
        echo "  GPU_IDS='$GPU_IDS' GPU_MEM_UTIL='$GPU_MEM_UTIL' OUTPUT_ROOT='$run_output' \\"
        echo "  CLIENT_ARGS='$client_args' bash scripts/eval_habitat.sh"
        echo "  log: $log_path"
        if [ "$DRY_RUN" = "1" ]; then
            echo "  DRY_RUN: no server, GPU or Habitat process started."
            continue
        fi
        mkdir -p "$(dirname "$log_path")"
        SERVER_ARGS="$server_args" \
        EPISODES=1 MAX_STEPS="$MAX_STEPS" NO_FORCE_STOP=1 SEED="$SEED" \
        GPU_IDS="$GPU_IDS" GPU_MEM_UTIL="$GPU_MEM_UTIL" \
        OUTPUT_ROOT="$run_output" \
        CLIENT_ARGS="$client_args" \
            bash scripts/eval_habitat.sh 2>&1 | tee "$log_path"
    done
done < "$PLAN_TSV"

echo "$TAG complete: $OUTPUT_ROOT"
