# ICVP offline visual perception

ICVP (Instruction-Conditioned Visual Perception) is a standalone RGB annotator.
It is **not** connected to the LightNav navigation runtime. It does not change
`manager.py`, `policy.py`, `history_admission.py`, the original LightNav Prompt,
the L1/L3 selectors, the Grounder, action decoding or STOP.

The implementation lives in:

- `src/lightnav/perception/icvp.py` — fixed prompt, schema, parser, local
  Qwen3-VL backend.
- `src/lightnav/perception/icvp_batch.py` — trace discovery, ordered batch
  inference, resume, raw outputs, latency records, summary and manual-review
  CSV.
- `scripts/icvp_offline.py` — convenience entry point that works from a source
  checkout without an editable install.
- `tests/perception/` — CPU tests; no CUDA, no checkpoint, no download.

## What one call sees

The system message is the fixed prompt from the research design, byte for byte
(`ICVP_PROMPT`). The user message contains:

1. the current RGB frame,
2. the fixed JSON output contract (a serialization block, not additional
   perception evidence), and
3. the complete original navigation instruction, untruncated.

The fixed prompt does not enumerate JSON field names, so the implementation
supplies the field names as a separate contract block. The fixed prompt itself
is not edited. If the research owner supplies an official format sentence, it
should replace `OUTPUT_CONTRACT` in `icvp.py`.

Each frame gets exactly **one** `model.generate` call per attempt. The parser never
asks the model to repair, retry or self-evaluate within a run. Unknown keys such as `action`,
`distance_m` or `world_xyz` are dropped and recorded as validation diagnostics.

Additional deterministic guards in the parser:

- `instruction_span` must be a verbatim instruction substring;
- visible targets without a valid 0-1000 box or visual evidence become
  `uncertain`;
- a visible target with no confirmed object, attribute, relation or OCR text
  becomes `uncertain`;
- visual evidence that is an instruction substring, embeds the whole
  instruction, or embeds a four-word instruction clause is cleared and the
  target becomes `uncertain`;
- non-OCR free text is screened for explicit navigation-action,
  distance-to-target, world-coordinate and task-completion wording; offending
  values are cleared with a diagnostic;
- an out-of-contract `sector` is stored as null with a diagnostic;
- OCR null-like placeholders become null, but a readable word such as
  `UNKNOWN` is preserved;
- a valid JSON value embedded in markdown or prose is accepted for robustness,
  while the exact model text is still saved untouched.

## Input trace

Every `--trace` argument is a directory containing `step_trace.jsonl` (the file
itself is also accepted). The trace can be produced by:

```bash
lightnav-eval-habitat ... --trace_steps --no_force_stop
```

Required fields per row:

| field | use |
| --- | --- |
| `instruction` | complete original instruction; must be constant in one trace |
| `rgb` | relative path to the PNG frame |
| `step` | non-negative integer; all rows are processed |
| `scene_id`, `habitat_episode_id`, `rollout_idx` | episode identity |
| `episode_id` | optional label; must be constant in one trace |
| `rgb_shape` | optional `[H, W, 3]`, checked when present |
| `rgb_raw_sha256` | optional SHA-256 of RGB pixel bytes, checked when present |

Every completed record also stores `rgb_file_sha256` (the PNG bytes). A resume
re-reads that file and refuses to continue if the frame changed after it was
completed. `run_config.json` stores a per-frame `(step, rgb, rgb_shape,
rgb_raw_sha256)` fingerprint plus the instruction hash, so a changed trace
blocks resume before any new generation.

Frames are grouped by trace and sorted by
`(scene_id, numeric habitat_episode_id, rollout_idx, step)`. The output
`results.jsonl` is sorted by `(episode_index, step)` after every run, including
after a resume. There is no step sampling: an 11-step trace produces 11 calls.

## Outputs

All artifacts are under `--output_dir`:

| file | contents |
| --- | --- |
| `results.jsonl` | one validated record per frame: targets, validation diagnostics, exact raw output, inference latency |
| `raw_outputs/<episode>/step_NNNN.txt` | exact decoded output for a successful frame (special tokens skipped; token IDs are not stored) |
| `raw_outputs/<episode>/failed_step_NNNN_<ns>.txt` | exact decoded output for a failed attempt; a later success cannot overwrite it |
| `failures.jsonl` | append-only attempt log for image/parse/inference failures, with the failure raw-output path and inline raw text |
| `run_config.json` | immutable prompt/contract, model-file manifest, package versions, per-frame trace fingerprint; guards `--resume` |
| `summary.json` | frame/target/status counts and latency statistics only |
| `manual_review.csv` | one row per target (one blank-target row for target-less frames); all human fields blank |
| `manual_review_README.md` | column definitions and review rules |

`inference_latency_ms` measures processor input preparation + one `generate` +
decode. It excludes model loading and RGB file decoding. In
`manual_review.csv` it is repeated on every target row of the same frame;
deduplicate by `record_id` before averaging. No synthetic warm-up
generate is spent, so the first frame can contain one-time CUDA/kernel warm-up;
use the median and p95 for steady-state comparisons.

`summary.json` intentionally contains **no** accuracy, correctness or error-rate
metric and never fills a human column. Status counts are model claims, not
correctness labels.

## Run (AutoDL, offline)

The model directory must already exist on the machine. ICVP never downloads a
checkpoint and passes `local_files_only=True` to both the processor and the
model.

```bash
REPO=/root/autodl-tmp/LightNav-0-icvp   # change to the checkout on the instance
cd "$REPO"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODEL_PATH=/root/autodl-tmp/models/Qwen3-VL-2B-Instruct
TRACE_ROOT="$REPO/output/c_168"
OUT_DIR="$REPO/output/icvp_c_168"

PYTHONPATH=src python3 scripts/icvp_offline.py \
    --model_path "$MODEL_PATH" \
    --trace_root "$TRACE_ROOT" \
    --output_dir "$OUT_DIR" \
    --device cuda:0 \
    --dtype bfloat16 \
    --max_new_tokens 1024
```

`--trace` may be repeated instead of `--trace_root`; `--trace_root` searches
recursively for `step_trace.jsonl`, so a launcher can keep each episode in its
own `run/` child directory.

Resume after any interruption (completed frames are fetched from
`results.jsonl`; a failed frame is retried):

```bash
PYTHONPATH=src python3 scripts/icvp_offline.py \
    --model_path "$MODEL_PATH" \
    --trace_root "$TRACE_ROOT" \
    --output_dir "$OUT_DIR" \
    --device cuda:0 \
    --dtype bfloat16 \
    --max_new_tokens 1024 \
    --resume
```

Every successful frame is appended and `fsync`'d before the next frame starts.
`run_config.json` rejects a resume with a different model, device, dtype,
`max_new_tokens`, prompt/contract hash, model-file manifest, package versions,
trace set or per-frame trace fingerprint. A frame that failed is retried on
resume; each attempt still makes at most one `generate` call and the failure
log keeps the previous attempt. Run one process per output directory; there is
no writer lock.

## Manual review

`manual_review.csv` has one row per target. A frame with no target gets one row
with an empty `target_index` and empty target fields. `trace_dir` + `rgb` locate
the frame on disk; `target_index` is 0-based. Human fields start blank:

- `object_correct`
- `attribute_correct`
- `relation_correct`
- `ocr_correct`
- `false_visual_evidence`
- `new_valid_evidence_vs_ovf`
- `reviewer_notes`
- `reviewed_at`

Use `1`/`0` for the first five numeric fields; leave a field blank when it is
not applicable. `new_valid_evidence_vs_ovf` is a per-target count (`0` or `1`)
of valid evidence not present in the paired OVF result for the same frame; sum
the column for the episode-level count. The table is rebuilt from
`results.jsonl` on every run, and only those human columns are preserved from
an existing CSV. Non-human columns are model/runner output and should not be
edited. If the CSV contains a row that is no longer in `results.jsonl`, resume
stops rather than silently deleting a human edit; move the CSV aside to rebuild
it.

## Dependencies and model files

No new pip package is needed. Use the project's Python 3.11 environment.
Existing runtime dependencies used here:

- `torch>=2.9` (existing project dependency)
- `torchvision>=0.24` (existing)
- `transformers==5.8.0` (existing exact pin)
- `pillow>=11`, `numpy>=2` (existing)
- `pytest>=8` for the CPU tests

A complete local snapshot of `Qwen/Qwen3-VL-2B-Instruct` is required. At
minimum verify:

```text
config.json
generation_config.json
model*.safetensors
tokenizer.json / tokenizer_config.json / vocab.json / merges.txt
preprocessor_config.json
chat_template.json (or the chat template in tokenizer_config.json)
```

Use `--device cpu` only for a tiny smoke test; 2B inference on CPU is not
practical for a full episode.

## Tests and lint

```bash
PYTHONPATH=src python3 -m pytest tests/perception -q
ruff check src/lightnav/perception tests/perception scripts/icvp_offline.py
```

The unit tests use a Fake VLM (no torch/transformers model import, no CUDA).
A separate test launches a subprocess to prove that importing the module does
not import torch or transformers.

## Unresolved issues

1. **Fixed prompt has no JSON schema.** The supplied prompt ends with “Return
   JSON only.” but does not name the nine target fields. The implementation
   keeps the fixed system prompt verbatim and appends a separate output-contract
   block in the user message. This should be replaced by an official schema
   sentence if the research owner provides one.
2. **`sector` taxonomy is not defined in the fixed design.** The implementation
   uses the repository's existing camera-sector convention (`left`, `center`,
   `right`) in the contract. Out-of-taxonomy strings are stored as null with a
   diagnostic; the raw model output still contains the original value.
3. **Semantic sufficiency of `full_match` / `partial_match` is not machine
   verifiable.** The parser enforces the structural rules (valid box, visual
   evidence, no copied instruction text) and records diagnostics; the model's
   semantic judgement is left to manual review.
4. **OVF comparison needs a paired run.** The ICVP batch does not read an OVF
   output format because the design does not define one. The reviewer fills
   `new_valid_evidence_vs_ovf` beside the paired OVF result.
5. **No real-model smoke test was run on this host.** No local
   Qwen3-VL-2B-Instruct weights or CUDA device were available. The model-loading
   path is covered by dependency-injected tests that assert
   `local_files_only=True`, one `generate` call and lazy imports.
6. **Trace binding is optional.** `rgb_shape` and `rgb_raw_sha256` are checked
   only when present in `step_trace.jsonl`; a trace without them still works.
   The generated Habitat trace writes both fields.
7. **Model weights are not fully content-hashed.** `run_config.json` binds the
   local model directory by file names, sizes, mtimes and SHA-256 of files up
   to 1 MiB (config/tokenizer files), plus `torch`/`transformers`/`tokenizers`
   versions. The multi-GB weight files are not read at startup; replacing a
   weight file while preserving its size and mtime would not be detected.
8. **Free-text screening is conservative, not semantic.** It catches explicit
   patterns such as `turn left`, `3 m ahead`, `world coordinates` and
   `task complete`; it cannot prove that every visual-evidence sentence is
   independent of the instruction. Manual review remains authoritative.
