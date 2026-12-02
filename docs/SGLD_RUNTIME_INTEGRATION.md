# SGLD runtime integration (C arm, opt-in)

> Status: implemented in the working tree only. **Not committed, not pushed.**
> Branch: `experiment/instruction-decomposition`. Baseline HEAD: `37a67bb`
> (tag `baseline-memory-admission-c-88-sr76.14`); current SGLD commit `bf2f81a`.
> No GPU, Habitat, model, YOLO, grounder or server process was started while
> developing or testing this change.

## 1. Scope

The only new runtime mechanism is an opt-in source of the **landmark query
strings** that the existing C arm already sends to ViL3DRel.  SGLD does not
enter the LightNav Prompt, does not change the full instruction, does not
change L1/L3 budgets, thresholds or retrieval frequency, does not change the
ordered landmark list (order, role, target phrase, references), and does not
read or write ObjectNode / Evidence / admission state.

The switch is default-off:

```text
--instruction_decomposition_enabled
```

With it off, every query string, Prompt, model call and action path is the
original C-arm path.  It still adds passive `sgld_*` keys to evaluator
diagnostics so the off/on comparison can be audited; those keys are never read
by the policy, Prompt builder, grounder or action path.  With it on, only the
effective `grounding_query` strings can change.

## 2. Changed files

```text
src/lightnav/memory/sgld_query_adapter.py       new adapter + tests contract
src/lightnav/memory/manager.py                  Episode-level call + diagnostics
src/lightnav/habitat/runner.py                  MemoryConfig/CLI plumbing + result/trace fields
src/lightnav/cli/eval_habitat.py                default-off CLI switch
tests/memory/test_sgld_query_adapter.py         new CPU tests
tests/habitat/test_runner.py                    CLI mapping/validation test
docs/CONFIGURATION.md                           flag documentation
docs/SGLD_RUNTIME_INTEGRATION.md                this report
```

No changes were made to:

```text
src/lightnav/memory/history_admission.py
src/lightnav/memory/instruction_landmarks.py
src/lightnav/memory/ordered_landmark_memory.py
src/lightnav/memory/l1_prompt_organizer.py
src/lightnav/memory/l3_prompt_organizer.py
src/lightnav/prompts.py
src/lightnav/habitat/policy.py
src/lightnav/habitat/prompt_artifacts.py
src/lightnav/inference/*
src/lightnav/instruction/*
src/lightnav/memory/l3_instance_grounder.py
```

The `git diff --name-only` list for this change is exactly the code/doc/test
files above.

## 3. Call chain

```text
CLI --instruction_decomposition_enabled
  -> HabitatEvalConfig.memory.instruction_decomposition_enabled
  -> build_velocity_policy()
  -> MemoryManager(instruction_decomposition_enabled=True)
  -> MemoryManager.reset_episode(instruction)          # once per Episode
       -> parse_instruction_landmarks(instruction)     # original C-arm parser
       -> adapt_landmark_queries(instruction, parsed)  # SGLD, once
            -> lightnav.instruction.decompose_instruction()
            -> lightnav.instruction.compile_queries()
            -> keep C-arm landmark list, replace only safe grounding_query
       -> self.instruction_landmarks = adapted landmarks
  -> get_geometry_on_demand_context(...)
       -> _grounded_geometry_context(...)
            -> queries = [landmark.grounding_query ...]  # existing entry
            -> existing ViL3DRel loop / eligibility / Prompt path unchanged
```

The full navigation instruction still goes to LightNav unchanged.  The
existing grounder query loop still receives one query per C-arm landmark; the
adapter never adds, removes or reorders landmarks.

## 4. What SGLD is allowed to change

The adapter uses only compiler tasks that are:

- `object_query` or `region_cue`;
- `status == "confirmed"`;
- backed by a positive, confirmed `object` / `region` landmark;
- exactly source-grounded (`instruction[source_span] == landmark.source_text`
  and `instruction[query_span] == task.query_text`).

Path cues, attributes-of-host, surfaces, OCR text, negative constraints,
uncertain landmarks and unsupported types are never converted into object
queries.

A landmark's query phrase is the SGLD source mention when every extra content
word is the head noun or an SGLD-recorded attribute.  Otherwise the compiler's
validated head-only `query_text` is used.  This keeps attributes (for example
`two stairs`, `brown chair`) while preventing relation/action text (`stop in
front of`, `surrounding`, ...) from becoming an object category.

A query is applied only when it can be anchored on an existing C-arm landmark
by source-span overlap or exact phrase.  A query with no safe anchor is left
unconverted; the original C-arm query stays in place.  This is a per-landmark
fallback: as long as at least one safe query changes, the Episode uses the
mixed effective list; if no safe query can be applied, the whole original list
is returned.  The counts `sgld_mapped_query_count`,
`sgld_applied_query_count` and `sgld_unmapped_query_count` make the split
auditable.  The C-arm landmark count, order, navigation role, target phrase
and references are preserved byte-for-byte.

## 5. Fallback rules

The original C-arm landmark list is returned unchanged when:

| Condition | `fallback_reason` |
| --- | --- |
| switch off | `None` (no SGLD call) |
| empty instruction / no original landmarks | `empty_instruction`, `no_original_landmarks` |
| SGLD raises | `sgld_parse_error` + `sgld_error` |
| SGLD changes the instruction | `sgld_instruction_mismatch` |
| original C-arm parse belongs to another instruction | `original_instruction_mismatch` |
| parse/compile object has the wrong type | `invalid_sgld_parse`, `invalid_sgld_compile` |
| parse/compile validation issue or validator raise | `sgld_validation_error` |
| candidate conversion/assignment raises | `sgld_conversion_error` |
| no confirmed/positive/safe queries | `no_sgld_queries` |
| no query can be anchored | `no_safe_query_conversion` |
| anchored phrases are identical to original | `no_query_change` |

A successful adaptation has `fallback_reason: null` and
`sgld_applied_query_count > 0`.

## 6. Diagnostics

Per Episode the adapter records:

```text
sgld_enabled
sgld_parse_calls
original_landmark_queries
sgld_landmark_queries
sgld_landmark_attributes
effective_landmark_queries
fallback_reason
sgld_query_count
sgld_mapped_query_count
sgld_applied_query_count
sgld_unmapped_query_count
sgld_rejected_queries
sgld_error
```

The same dictionary is:

- attached to `spatial_l3.l3_query` in `memory_diagnostics.jsonl`;
- flattened into `step_trace.jsonl` top-level fields;
- written as `instruction_decomposition` in the Episode `results.jsonl` row
  when the switch is on.

The `sgld_enabled` field is false when off; in that case
`original_landmark_queries == effective_landmark_queries` and
`sgld_parse_calls == 0`.

## 7. Query comparison (real instruction texts)

These are the four real C-arm regression instructions already used by the
repository tests.  `on` means the switch is on; `off` means it is off.  The
comparison was produced on CPU with no Habitat/model/grounder call.

| Episode text | Original C-arm query | SGLD on: effective query | Result |
| --- | --- | --- | --- |
| 487 | `stairs` | `stairs` | fallback `no_query_change` (the SGLD `room` region cue has no C-arm anchor) |
| 1080 | `windows`; `far couch, Stop next to the couch, in front of the windows`; `windows` | `windows`; `couch`; `windows` | SGLD changed the couch query |
| 1012 | `sink`; `foot of bed`; `doorway`; `two stairs` | `sink`; `bed`; `doorway`; `two stairs` | SGLD changed the bed query; `two stairs` keeps its attribute |
| 168 | `double doors`; `dining table`; `entry way`; `couch`; `armchairs surrounding a coffee table`; `coffee table` | identical to original | fallback `sgld_parse_error` (real SGLD schema failure) |

Full lists for the same run:

```text
487  off/original : ["stairs"]
     on/sgld     : ["room", "stairs"]
     on/effective: ["stairs"]
     fallback    : no_query_change

1080 off/original : ["windows", "far couch, Stop next to the couch, in front of the windows", "windows"]
     on/sgld     : ["windows", "couch"]
     on/effective: ["windows", "couch", "windows"]
     fallback    : null

1012 off/original : ["sink", "foot of bed", "doorway", "two stairs"]
     on/sgld     : ["sink", "bed", "doorway", "two stairs"]
     on/effective: ["sink", "bed", "doorway", "two stairs"]
     fallback    : null

168  off/original : ["double doors", "dining table", "entry way", "couch",
                    "armchairs surrounding a coffee table", "coffee table"]
     on/sgld     : []
     on/effective: identical to original
     fallback    : sgld_parse_error
```

This shows SGLD actually changes the effective query list on episodes 1080 and
1012, and safely does nothing on 487 (no change) and 168 (parse failure).

## 8. Test results

```text
PYTHONPATH=src python -m pytest tests/memory/test_sgld_query_adapter.py -q
# 13 passed

PYTHONPATH=src python -m pytest tests/instruction -q
# 85 passed

PYTHONPATH=src python -m pytest -q -m "not gpu"
# 1451 passed, 1 failed, 15 skipped, 99 subtests passed
```

The single failure is the pre-existing RGM place test
`tests/memory/test_rgm_place.py::RGMPlaceTests::test_initial_reference_and_global_ambiguity`
(`ambiguous_global_candidates` vs `unresolved_competing_candidate`); it is
unrelated to this change and was already documented as failing in
`docs/INSTRUCTION_DECOMPOSITION.md`.

Ruff:

```text
ruff check <changed files>
# All checks passed!
```

## 9. AutoDL command

Reuse the existing C-arm 88-Episode launcher and manifest.  Do **not** create a
new 88 Episode config.  In that launcher's frozen client arguments, add exactly
one flag:

```text
--instruction_decomposition_enabled
```

The existing C-arm arguments must already include the query entry it feeds:

```text
--spatial_l3_instance_grounder
--spatial_l3_grounder_selection eligible
--spatial_l3_grounder_landmark_queries
```

For the checked-in single-Episode C script, the only change would be appending
the new flag to `CLIENT_ARGS`:

```bash
CLIENT_ARGS="$CLIENT_ARGS --instruction_decomposition_enabled"
```

No new manifest, scene, episode list, threshold, query budget or model flag is
required.  With the flag absent, the launcher remains the original C arm.

## 10. Independent review

See the review report appended in section 11 after the independent read-only
review.  No review finding is silently ignored.

## 11. Review report

An independent read-only reviewer inspected the snapshot before the final
fixes.  Verdict: **PASS WITH ISSUES**.  The findings and their disposition are
recorded below; no finding was silently ignored.

| # | Severity | Finding | Disposition |
| --- | --- | --- | --- |
| 1 | Major | `_trace_l3_memory_fields` computed SGLD fields, but `trace_row` never copied them. | Fixed: `trace_row` now emits `sgld_enabled`, `sgld_parse_calls`, `original_landmark_queries`, `sgld_landmark_queries`, `sgld_landmark_attributes`, `effective_landmark_queries` and `fallback_reason`; the trace runner test asserts the actual JSONL row. |
| 2 | Major | Attribute-preserving phrase trusted SGLD attribute semantics; a relation/action word recorded as an attribute could enter the query. | Fixed: attributes are audited with the compiler's closed-class check plus the SGLD/C relation lexicons and action/OCR span overlap; `surrounding chairs` now queries `chairs`, while `brown chair` / `two stairs` / `dining table` keep their attributes. |
| 3 | Moderate | Exceptions from validation/candidate conversion could escape the fallback. | Fixed: validation, candidate construction and assignment are wrapped; failures return `sgld_conversion_error` and the original list. |
| 4 | Moderate | Raw span overlap alone could map a reference query (e.g. `windows`) onto a wide target span (`far couch ... windows`). | Fixed: a token compatibility check now requires the SGLD phrase and the C-arm target object to be subset-compatible; a wide-span regression test was added. |
| 5 | Minor | Query counts remained zero on early fallbacks. | Fixed: `sgld_query_count` is set after candidate construction; unmapped/mapped counts are set before `no_original_landmarks` / `no_safe_query_conversion`. |
| 6 | Minor | The new switch was absent from the experiment protocol marker. | Fixed: `conceptgraphs_l3_protocol.json` records `instruction_decomposition: sgld_query_adapter_v1` only when the flag is on; the off payload is unchanged. |
| 7 | Minor | Switch-off still adds passive `sgld_*` keys to evaluator diagnostics. | Kept by design and disclosed: query strings, Prompt, model-call count and actions are unchanged; the extra keys are evaluator-only and make the off/on audit explicit. |
| 8 | Minor | Docs test count stale; some contract cases missing. | Fixed: counts updated; tests added for no-safe-mapping, no-query-change, trace emission, result emission, protocol marker and wide-span mapping. The 168 parse-failure test remains pinned to the real SGLD failure so a future parser fix is noticed. |

The reviewer noted that the workspace was being edited during its read; the
final code was re-run after the fixes:

```text
PYTHONPATH=src python -m pytest -q -m "not gpu"
# 1451 passed, 1 failed, 15 skipped, 99 subtests passed

ruff check <changed files>
# All checks passed!
```

The one failure is the same pre-existing RGM place test described in section 8.
