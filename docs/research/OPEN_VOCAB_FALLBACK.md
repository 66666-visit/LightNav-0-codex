# C+OVF: On-demand Open-Vocabulary Fallback

Status: implementation and CPU integration tests complete; real YOLO-World
weights and real Episode RGB have **not** been run in this checkout.  No claim
of real detection accuracy, OCR, or closed-loop success is made here.

Frozen C baseline: commit `37a67bb8bcf1b472f712b01cc6b30a31320e38bf`,
88/88 Episodes, SR 76.14%, SPL 70.25%, nDTW 64.09%, NE 3.544 m, 73.5 steps.

## 1. Question

Can the existing C arm recover a small set of failures caused by a fixed
YOLO11 vocabulary by adding **only** a current-RGB open-vocabulary detection as
a fallback when the complete C memory path produced no usable context?

The four motivating Episodes were:

| Habitat Episode | Failed landmark (from the diagnosis) | C observation |
| --- | --- | --- |
| 625 | gray plaque `SALA XVI` | 121 steps, 0 memory injections |
| 1697 | red carpet / table with red cloth | 343 steps, 0 injections, reached near the goal |
| 573 | bed with gray comforter | 58 steps, 2 injections |
| 1250 | double doors | 55 steps, 0 injections |

These are **diagnostic examples**, not algorithm inputs.  No Episode ID, scene
ID, instruction, or landmark phrase from this table appears in the OVF code.
YOLO-World has no reliable OCR: a detected plaque is reported as a plaque, never
as the text printed on it.

## 2. The one new mechanism

OVF is a current-RGB visual-evidence fallback, not a new memory backend:

1. The original C path runs completely: L1 current/historical Local Graph, the
   original L3 on-demand query and `once_per_object` gate, formatting, token
   budget and final Prompt audit.
2. If and only if L1 and L3 both produced **zero candidates** at the final
   context boundary, the OVF hook may run.
3. The instruction is parsed once per Episode by the existing
   `instruction_landmarks.parse_instruction_landmarks` parser.
4. A bounded set of verbatim, legal open-vocabulary queries is validated.
5. At the existing `--memory_extract_every_n_steps` schedule, the local
   YOLO-World model detects on the current RGB frame.
6. The single best valid detection becomes one existing-style
   `[Navigation Memory]` line, passes the same formatter, injection position and
   token budget, and is confirmed only by the existing final-token audit.

OVF never:

- mints an L1 or L3 Evidence ID;
- creates an `ObjectNode` or writes the spatial map;
- enters the `once_per_object` adopted `object_id` set;
- runs a second LightNav input build or a second inference;
- injects confidence, world coordinates, distances, actions or paths;
- reads text or claims OCR.

A C-group context that exists but is later rejected by the token budget or the
final audit **suppresses** OVF for that Step.  The policy does not retry with
OVF after a rejected C build.

## 3. Trigger contract

All conditions are required:

| Condition | Source |
| --- | --- |
| OVF enabled | `--memory_ovf_enabled` |
| C group has no usable context | final `MemoryContext is None` |
| C group has no candidate at all | L1 `build_status == no_candidates`; L3 candidate count 0; no L3 prompt-budget exclusion |
| existing extraction schedule | `step % memory_extract_every_n_steps == 0` |
| at least one legal query | existing parser + OVF legality filter |
| valid RGB | HWC `uint8`, three channels, nonzero shape |
| detector initialized | startup preflight |

If the complete C path has a context, OVF is not called even when that context
is tiny.  If L1 has no candidate but L3 has one, OVF is not called.  If L1 or L3
had a candidate that the Prompt budget removed, OVF is not called.

## 4. Query extraction and legality

`extract_open_vocab_queries()` reuses the existing parser and its ordered
landmark structure:

- an object head from `target_object`;
- a contiguous, verbatim attribute span when a reference span is adjacent and
  the gap contains only connector words (`with`, `covered in`, `that has`, ...);
- independent reference objects.

Every accepted query must be an exact substring of the original instruction.
The OVF-local legality filter rejects:

- empty strings;
- action verbs, conjunctions, negation, and relation-only phrases;
- relative spatial and ordinal concepts (`left`, `right`, `second`, `far`,
  `front`, `back`, ...), which a detector cannot verify as a relation;
- all-uppercase/text-like tokens and digit-bearing strings, so sign text is not
  treated as an object class;
- phrases longer than 12 words or 64 characters.

Queries are normalized, de-duplicated case-insensitively, and capped at 8.  The
rejected list records the query and reason (`duplicate_query`, `query_limit`,
`relative_spatial_or_order_concept`, `textual_content_not_physical_object`,
`no_parsed_landmarks`, ...).  If the parser produces no legal query, OVF does
nothing and the original C empty-memory behavior remains.

The parser is parsed and `set_classes()` is called **once per Episode**, never
per Step.  The resulting text embeddings remain cached in the YOLO-World model
for that Episode.  Episode reset clears all queries and candidate caches.

## 5. Evidence and diagnostics

The only allowed text shape is:

```text
[Navigation Memory]
Current RGB: instruction landmark red carpet in the center of the current view (detected; passage unknown).
```

The left/center/right sector is the existing
`LocalGraphFusion._camera_sector` rule, not a new direction rule.  The label and
bbox come from the real detector result; the query must be one of the encoded
classes.  The Evidence ID is independent and traceable:

```text
ovf-current-rgb:<episode_id>:<step>:<sha256(episode_id,scene_id,rollout_idx,
                                             step,query,bbox,confidence)[:16]>
```

It is deliberately not an L1/L3 key.  The final audit reports it in
`injected_evidence_ids` only when the accepted record text is actually present
in the model input tokens.

Diagnostics are emitted in `memory_diagnostics.jsonl`, `prompt_diagnostics.jsonl`
and the single-Episode `step_trace.jsonl`:

```text
ovf_enabled, ovf_triggered, ovf_skip_reason, ovf_queries,
ovf_rejected_queries, ovf_detection_count, ovf_selected_query,
ovf_selected_confidence, ovf_selected_bbox, ovf_evidence_id,
ovf_candidate_text, ovf_actual_injection, ovf_inference_latency_ms, ovf_error
```

Additional audit fields distinguish the C state: `ovf_c_group_context_present`,
`ovf_c_group_has_candidate`, `ovf_l1_status`, `ovf_l3_candidate_count`,
`ovf_l3_prompt_budget_excluded`, `ovf_l3_skipped_reason`,
`ovf_candidate_formed`, `ovf_valid_detection_count`, and the effective
model/device/confidence/schedule parameters.  These fields are emitted flat in
`memory_diagnostics.jsonl`, `prompt_diagnostics.jsonl` and `step_trace.jsonl`;
the nested `ovf` object remains available in the full memory diagnostic.

`ovf_detection_count > 0` does not mean injection.  `ovf_candidate_formed` does
not mean injection.  `ovf_actual_injection` is true only after the final Prompt
audit recovers the OVF Evidence ID.

## 6. Configuration

New CLI fields:

```text
--memory_ovf_enabled          default false
--memory_ovf_model_path       local yolov8s-worldv2.pt
--memory_ovf_device           default cpu
```

The confidence and schedule deliberately reuse the existing C fields:

```text
--memory_extractor_confidence  initial 0.25
--memory_extract_every_n_steps initial 5
```

The 0.25 value is the existing YOLO11 threshold reused as an initial experiment
setting.  It is not evidence that YOLO11 and YOLO-World scores are calibrated.
Real confidence values are recorded for later offline calibration.

OVF requires `--memory_enabled`, `--local_graph_enabled`,
`--memory_prompt_mode l1_original_only`, `--memory_extractor yolo11`,
`--spatial_l3_mode geometry_on_demand`, and
`--spatial_l3_history_admission_mode once_per_object`; other prompt modes, a
null L1 extractor, L3 off, or a different admission mode are rejected so the C
arm semantics cannot change silently.  `run_habitat_eval` preflights the local
YOLO-World and CLIP assets before the navigation engine and Habitat environment
are loaded; if either is missing, the run fails at startup rather than producing
a mislabeled C run.

## 7. YOLO-World API and dependency audit (2026-11-30)

Checked against the official Ultralytics source and documentation:

- `from ultralytics import YOLOWorld` exists;
- `YOLOWorld.set_classes(list[str])` exists and calls
  `WorldModel.set_classes()`;
- `WorldModel.set_classes()` calls
  `build_text_model("clip:ViT-B/32", device=...)`;
- `ultralytics/nn/text_model.py` imports the `clip` package and, if it is
  missing, calls `check_requirements("git+https://github.com/ultralytics/CLIP.git")`;
- `CLIP.__init__` calls `clip.load(size, download_root=WEIGHTS_DIR/"clip")`,
  which downloads `ViT-B-32.pt` when absent.

Therefore this implementation preflights, **before** any YOLO-World load or
`set_classes()`:

1. the local `.pt` file exists;
2. `ultralytics` is importable;
3. the `clip` package is importable (imported directly, which prevents the
   auto-install branch);
4. the CLIP ViT-B/32 weight exists at
   `Path(ultralytics.utils.WEIGHTS_DIR) / "clip" / "ViT-B-32.pt"`.

No dependency installation and no download is performed by LightNav.  The model
and CLIP files must be prepared by the operator.

References:

- YOLO-World, CVPR 2024: <https://arxiv.org/abs/2401.17270>
- Official code: <https://github.com/AILab-CVC/YOLO-World>
- Ultralytics model page: <https://docs.ultralytics.com/models/yolo-world/>
- Ultralytics `YOLOWorld` source:
  <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/models/yolo/model.py>
- Ultralytics text encoder source:
  <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/text_model.py>

The local checkout has no `ultralytics` or `clip` package installed, so the
actual imports and a real `set_classes()` call remain unverified here.  This is
reported as an unresolved verification item, not as a successful real API test.

## 8. AutoDL preparation (not executed by this task)

```bash
# 1. Install the existing optional YOLO/CLIP dependencies once, in the client env.
pip install 'ultralytics>=8.3,<9'
pip install 'git+https://github.com/ultralytics/CLIP.git'

# 2. Put the official YOLO-World weights on disk (yolov8s-worldv2.pt).
mkdir -p /root/autodl-tmp/models/yolo-world
cd /root/autodl-tmp/models/yolo-world
python - <<'PY'
from ultralytics import YOLOWorld
# Preparation only: this downloads once if the file is absent.  The experiment
# itself never downloads; it requires the resulting local file.
YOLOWorld("yolov8s-worldv2.pt")
PY

# 3. Put the CLIP ViT-B/32 text encoder where Ultralytics looks for it.
python - <<'PY'
import clip
from ultralytics.utils import WEIGHTS_DIR
root = WEIGHTS_DIR / "clip"
root.mkdir(parents=True, exist_ok=True)
clip.load("ViT-B/32", device="cpu", download_root=str(root))
print("CLIP weight:", root / "ViT-B-32.pt")
PY

# 4. Verify the exact assets without running a detector or a download.
python - <<'PY'
import clip
from pathlib import Path
from ultralytics.utils import WEIGHTS_DIR
path = Path(WEIGHTS_DIR) / "clip" / "ViT-B-32.pt"
assert path.is_file(), path
print("clip package:", clip.__file__)
print("CLIP weight:", path)
PY
```

`YOLO_CONFIG_DIR` can relocate the Ultralytics settings; the preflight uses the
same `WEIGHTS_DIR` the installed Ultralytics will use.

## 9. Offline RGB probe

The probe does not start Habitat or LightNav Policy:

```bash
python scripts/probe_open_vocab_landmarks.py \
  --image-dir output/.../rgb \
  --instruction-file /path/to/instruction.txt \
  --model-path /root/autodl-tmp/models/yolo-world/yolov8s-worldv2.pt \
  --device cpu --confidence 0.25 \
  --output-jsonl output/ovf_probe.jsonl \
  --visualize-dir output/ovf_probe_viz
```

Each JSONL row records the image, instruction, accepted/rejected queries, every
detection's query, label, confidence, bbox and camera sector, and `ocr_text:
null`.  The script prints an error and writes no detection row when no legal
query is extracted.

## 10. Diagnostic runs

The launcher requires the existing full 88-Episode manifest (the manifest must
contain 88 rows and, when present, `expected_count: 88`).  It resolves each
target Episode's exact scene path from `scene_id` and runs one Episode at a
time; it never runs the full split and refuses a bare scene token rather than
guessing a path.  It also requires the complete C168 contract (on-demand
geometry L3, Grounder/ordered landmarks, `once_per_object`, Prompt and L1
switches), so the two arms cannot silently differ in anything except OVF.
`DRY_RUN=1` is the default and starts no server, GPU or Habitat process.  It
validates paths, the manifest, the C base flags and the CPU client import; it
does not load YOLO-World/CLIP, whose assets are preflighted by the actual run
before the navigation engine.

```bash
export EPISODE_MANIFEST_PATH=/path/to/output/.../episode_manifest.json
export C_CONFIG_SNAPSHOT=/path/to/completed_c/config_snapshot.yaml
export OVF_MODEL_PATH=/root/autodl-tmp/models/yolo-world/yolov8s-worldv2.pt
export CLIENT_PYTHON=/path/to/client/.venv/bin/python
export OUTPUT_ROOT=$PWD/output/memory_ovf_diagnostic_manual

DRY_RUN=1 bash scripts/run_memory_ovf_diagnostic.sh
DRY_RUN=0 RUN_MODES="C C+OVF" bash scripts/run_memory_ovf_diagnostic.sh
```

Outputs are separate per arm and Episode:

```text
output/memory_ovf_diagnostic_manual/
  resolved/diagnostic_plan.json
  resolved/C_episode_625.json
  resolved/C_OVF_episode_625.json
  group_C/episode_625/run/...
  group_C_OVF/episode_625/run/...
  logs/C_episode_625.log
  logs/C_OVF_episode_625.log
```

The only algorithmic difference between the two arms is the three OVF flags.
The C launcher's Grounder, `once_per_object`, Prompt, data, seed, model and
GPU memory settings are reused from the C snapshot (or the frozen C168
defaults).  `--trace_steps` is always retained, so each run saves
`rgb/step_*.png`, `step_trace.jsonl`, `memory_diagnostics.jsonl` and
`prompt_diagnostics.jsonl`.

## 11. Acceptance and open items

CPU acceptance covered by `tests/memory/test_open_vocab_fallback.py` uses
fake detectors and a direct `MemoryManager`; it does not execute a real
L3/Grounder manager condition:

- OVF default off and byte-identical C Prompt when off (in-tree C path; the
  frozen baseline comparison is also exercised by the existing prompt-mode
  regression suite);
- no ultralytics/CLIP import when off;
- no OVF call when C has a context, a candidate, or a budget-excluded candidate;
- no OVF call when L3 suppressed a duplicate query for an unchanged map;
- schedule and query gates; one `set_classes()` per Episode; reset isolation;
- empty/invalid detections and inference exceptions preserve C behavior;
- no OCR claim; no L3 write; no `once_per_object` mutation; one memory block;
- token budget is not exceeded; actual injection requires the final audit;
- missing model path fails clearly; no Episode/scene/instruction hardcoding.

Not yet verified:

1. real YOLO-World API import and `set_classes()` with the official
   `yolov8s-worldv2.pt`;
2. real CLIP text encoder availability and no-download startup;
3. real detection quality on the four failure Episodes' RGB;
4. CPU latency and whether CPU YOLO-World is fast enough at the 5-step schedule;
5. closed-loop success/SPL: this is a diagnostic arm, not the full 88-Episode
   experiment;
6. calibration of the reused 0.25 threshold for YOLO-World scores.

These must be resolved from the offline probe and paired C/C+OVF diagnostic
runs before any claim about closed-loop improvement.
