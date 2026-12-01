#!/usr/bin/env python
"""CPU-only diagnostics for Span-Grounded Landmark Decomposition (SGLD).

This script parses the four real failure Episodes (625, 1697, 573, 1250) with
the deterministic backend, compiles the perception queries, and reports the
hand-written gold-standard metrics required by the SGLD acceptance gate:

* schema validity and source-span traceability
* core landmark recall / landmark precision
* attribute, relation, negation, sequence, OCR, stop and action accuracy
* invalid object queries and unsourced landmarks (both must be zero)

It never imports the navigation runtime, never starts Habitat or a GPU, never
loads a model and never calls an external API.  It writes JSON/Markdown
artifacts under ``output/`` (git-ignored) and exits non-zero if any gate fails.

Usage::

    python scripts/parse_instruction_diagnostics.py --all
    python scripts/parse_instruction_diagnostics.py --episode 625
    python scripts/parse_instruction_diagnostics.py --instruction "Walk to the door."
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lightnav.instruction import (  # noqa: E402
    InstructionParse,
    LandmarkDecomposer,
    QueryCompiler,
    invalid_object_query_count,
)

PROTECTED_C_ARM_FILES = (
    "src/lightnav/memory/manager.py",
    "src/lightnav/memory/history_admission.py",
    "src/lightnav/memory/spatial_l3_config.py",
    "src/lightnav/memory/instruction_landmarks.py",
    "src/lightnav/habitat/policy.py",
    "src/lightnav/habitat/prompt_artifacts.py",
    "src/lightnav/habitat/runner.py",
    "src/lightnav/prompts.py",
)

# ---------------------------------------------------------------------------
# Human gold standard for the four failure Episodes
# ---------------------------------------------------------------------------

GOLD: dict[str, dict[str, Any]] = {
    "625": {
        "instruction": (
            "Wall through the room to the next set of doors. You will see a "
            'gray plaque saying "SALA XVI" on the floor to your left. If you '
            "don't, you went the wrong way. Turn around and go the correct way."
        ),
        "core": [("doors", "object"), ("plaque", "object")],
        "acceptable": [
            ("doors", "object"), ("plaque", "object"), ("room", "region"),
        ],
        "attributes": [
            ("plaque", "color", "gray"),
            ("doors", "collective", "set of"),
            ("doors", "sequence", "next"),
        ],
        "relations": [
            {
                "type": "locative", "subject": "plaque",
                "preposition": "on", "anchor_head": "floor",
            },
            {"type": "direction", "subject": "plaque", "value": "left"},
        ],
        "negatives": [],
        "constraints": [{
            "kind": "conditional_correction",
            "subject": "plaque",
            "action": "turn around",
        }],
        "ocr": ["SALA XVI"],
        "object_query_heads": ["doors", "plaque"],
        "forbidden_query_substrings": [
            "wall", "will see", "wrong way", "correct way", "floor",
        ],
        "sequence_heads": ["doors", "plaque"],
        "stop_target": None,
        "actions": ["turn around", "go"],
    },
    "1697": {
        "instruction": (
            "Walk through the room without the red carpet and through the next "
            "door into the room where there is a red carpet path again. Turn "
            "right on the patha nd continue on the path and stop in the next "
            "doorway, next to a rectangular table covered in red cloth."
        ),
        "core": [
            ("door", "object"), ("path", "path"),
            ("doorway", "object"), ("table", "object"),
        ],
        "acceptable": [
            ("room", "region"), ("carpet", "object"), ("door", "object"),
            ("path", "path"), ("doorway", "object"), ("table", "object"),
            ("cloth", "attribute_entity"),
        ],
        "attributes": [
            ("table", "appearance", "rectangular"),
            ("path", "material", "red carpet"),
            ("cloth", "color", "red"),
        ],
        "relations": [
            {
                "type": "negative_condition", "subject": "room",
                "preposition": "without", "anchor_head": "carpet",
            },
            {
                "type": "covered_with", "subject": "table",
                "preposition": "covered in", "anchor_head": "cloth",
            },
            {
                "type": "locative", "subject": "doorway",
                "preposition": "next to", "anchor_head": "table",
            },
            {
                "type": "containment", "subject": "room",
                "preposition": "where", "anchor_head": "path",
            },
        ],
        "negatives": [("carpet", "room")],
        "constraints": [{"kind": "negative_condition", "subject": "room"}],
        "ocr": [],
        "object_query_heads": ["door", "doorway", "table"],
        "forbidden_query_substrings": [
            "room where", "patha nd", "is", "far", "red cloth", "red carpet",
        ],
        "sequence_heads": ["door", "path", "doorway", "table"],
        "stop_target": "doorway",
        "actions": ["turn right", "continue", "stop"],
    },
    "573": {
        "instruction": (
            "Walk past the refrigerator and out of the kitchen. Enter the "
            "second bedroom on the right. Stop near the foot of the bed with a "
            "gray comforter."
        ),
        "core": [
            ("refrigerator", "object"),
            ("bedroom", "region"),
            ("bed", "object"),
        ],
        "acceptable": [
            ("refrigerator", "object"), ("kitchen", "region"),
            ("bedroom", "region"), ("bed", "object"),
            ("comforter", "attribute_entity"),
        ],
        "attributes": [
            ("bedroom", "sequence", "second"),
            ("comforter", "color", "gray"),
        ],
        "relations": [
            {"type": "direction", "subject": "bedroom", "value": "right"},
            {
                "type": "proximity", "subject": None,
                "preposition": "near", "anchor_head": "bed", "value": "foot",
            },
            {
                "type": "has_component", "subject": "bed",
                "preposition": "with", "anchor_head": "comforter",
            },
        ],
        "negatives": [],
        "constraints": [],
        "ocr": [],
        "object_query_heads": ["refrigerator", "bed"],
        "forbidden_query_substrings": ["comforter", "foot"],
        "sequence_heads": ["refrigerator", "bedroom", "bed"],
        "stop_target": "bed",
        "actions": ["walk past", "enter", "stop"],
    },
    "1250": {
        "instruction": (
            "Exit the dining room through the double doors on the far right. "
            "Stop outside the doors and wait."
        ),
        "core": [("room", "region"), ("doors", "object")],
        "acceptable": [("room", "region"), ("doors", "object")],
        "attributes": [("doors", "appearance", "double")],
        "relations": [
            {
                "type": "passage", "subject": "room",
                "preposition": "through", "anchor_head": "doors",
            },
            {"type": "direction", "subject": "doors", "value": "far right"},
            {
                "type": "locative", "subject": None,
                "preposition": "outside", "anchor_head": "doors",
            },
        ],
        "negatives": [],
        "constraints": [],
        "ocr": [],
        "object_query_heads": ["doors"],
        "forbidden_query_substrings": ["far", "right", "outside"],
        "sequence_heads": ["room", "doors"],
        "stop_target": "doors",
        "actions": ["exit", "stop"],
    },
}


# ---------------------------------------------------------------------------
# Small matchers over the parsed documents
# ---------------------------------------------------------------------------


def _head_of(parse: InstructionParse, landmark_id: str | None) -> str | None:
    if landmark_id is None:
        return None
    landmark = parse.landmark_by_id(landmark_id)
    return landmark.head_noun if landmark is not None else None


def _landmark_matches(
    parse: InstructionParse, head: str, landmark_type: str | None = None,
) -> list[Any]:
    return [
        landmark for landmark in parse.ordered_landmarks
        if landmark.head_noun.casefold() == head.casefold()
        and (landmark_type is None or landmark.landmark_type == landmark_type)
    ]


def _relation_matches(parse: InstructionParse, spec: dict[str, Any]) -> bool:
    for relation in parse.relations:
        if relation.relation_type != spec["type"]:
            continue
        if "preposition" in spec and relation.preposition != spec["preposition"]:
            continue
        if spec.get("subject") is not None:
            if _head_of(parse, relation.subject_id) != spec["subject"]:
                continue
        elif spec.get("subject") is None and "subject" in spec:
            if relation.subject_id is not None:
                continue
        if "value" in spec and (relation.value or "").casefold() != spec["value"].casefold():
            continue
        if "anchor_head" in spec:
            anchor = None
            if relation.object_id is not None:
                anchor = _head_of(parse, relation.object_id)
            elif relation.object_entity is not None:
                anchor = relation.object_entity.head_noun
            if anchor != spec["anchor_head"]:
                continue
        return True
    return False


def _attribute_matches(
    parse: InstructionParse, head: str, kind: str, text: str,
) -> bool:
    for landmark in _landmark_matches(parse, head):
        for attribute in landmark.attributes:
            if attribute.kind == kind and attribute.text.casefold() == text.casefold():
                return True
    return False


def _span_traceability(parse: InstructionParse) -> tuple[int, int]:
    checks = 0
    passed = 0
    raw = parse.raw_instruction

    def check(span: tuple[int, int] | None, text: str | None) -> None:
        nonlocal checks, passed
        if span is None and text is None:
            return
        checks += 1
        if span is None or text is None:
            return
        start, end = span
        if 0 <= start < end <= len(raw) and raw[start:end] == text:
            passed += 1

    for landmark in parse.ordered_landmarks:
        check(landmark.source_span, landmark.source_text)
        if raw[landmark.head_span[0]:landmark.head_span[1]] == landmark.head_noun:
            checks += 1
            passed += 1
        else:
            checks += 1
            if any(
                normalization.source_span == landmark.head_span
                and normalization.normalized_text == landmark.head_noun
                for normalization in landmark.normalizations
            ):
                passed += 1
        for attribute in landmark.attributes:
            check(attribute.source_span, attribute.text)
        for mention in landmark.mentions:
            check(mention.source_span, mention.text)
        for normalization in landmark.normalizations:
            check(normalization.source_span, normalization.raw_text)
    for relation in parse.relations:
        check(relation.source_span, relation.source_text)
        for entity in (relation.subject_entity, relation.object_entity):
            if entity is not None:
                check(entity.source_span, entity.text)
    for constraint in parse.constraints:
        check(constraint.source_span, constraint.source_text)
        for span, text in (
            (constraint.condition_span, constraint.condition_text),
            (constraint.consequence_span, constraint.consequence_text),
            (constraint.correction_span, constraint.correction_text),
        ):
            check(span, text)
        for action in constraint.actions:
            check(action.source_span, action.text)
    if parse.stop_condition.present:
        check(parse.stop_condition.source_span, parse.stop_condition.source_text)
        for action in parse.stop_condition.actions:
            check(action.source_span, action.text)
    for action in parse.actions:
        check(action.source_span, action.text)
    for ocr in parse.ocr_texts:
        check(ocr.source_span, ocr.text)
    for candidate in parse.rejected_candidates:
        check(candidate.source_span, candidate.text)
    for normalization in parse.normalizations:
        check(normalization.source_span, normalization.raw_text)
    for segment in parse.segments:
        check(segment.source_span, segment.text)
    return passed, checks


def _unsourced_landmarks(parse: InstructionParse) -> list[str]:
    raw = parse.raw_instruction
    unsourced: list[str] = []
    for landmark in parse.ordered_landmarks:
        start, end = landmark.source_span
        head_start, head_end = landmark.head_span
        if raw[start:end] != landmark.source_text:
            unsourced.append(landmark.landmark_id)
            continue
        if raw[head_start:head_end] != landmark.head_noun and not any(
            normalization.source_span == landmark.head_span
            and normalization.normalized_text == landmark.head_noun
            for normalization in landmark.normalizations
        ):
            unsourced.append(landmark.landmark_id)
    return unsourced


def evaluate(episode: str) -> dict[str, Any]:
    gold = GOLD[episode]
    instruction = gold["instruction"]
    parse = LandmarkDecomposer().decompose(instruction)
    compiled = QueryCompiler().compile(parse)

    schema_valid = not parse.validate()
    compiled_valid = not compiled.validate()
    roundtrip = (
        InstructionParse.from_json(parse.to_json()).to_dict() == parse.to_dict()
    )
    spans_passed, spans_total = _span_traceability(parse)
    span_traceability = (
        spans_passed / spans_total if spans_total else 1.0
    )

    matched_core = []
    missing_core = []
    for head, landmark_type in gold["core"]:
        found = _landmark_matches(parse, head, landmark_type)
        if found:
            matched_core.append(head)
        else:
            missing_core.append(f"{head}:{landmark_type}")
    core_recall = len(matched_core) / len(gold["core"]) if gold["core"] else 1.0

    acceptable = {
        (head.casefold(), landmark_type)
        for head, landmark_type in gold["acceptable"]
    }
    accepted = [
        landmark for landmark in parse.ordered_landmarks
        if (landmark.head_noun.casefold(), landmark.landmark_type) in acceptable
    ]
    unexpected = [
        f"{landmark.source_text}:{landmark.landmark_type}"
        for landmark in parse.ordered_landmarks
        if (landmark.head_noun.casefold(), landmark.landmark_type) not in acceptable
    ]
    landmark_precision = (
        len(accepted) / len(parse.ordered_landmarks)
        if parse.ordered_landmarks else 1.0
    )

    attributes_matched = [
        f"{head}:{kind}:{text}"
        for head, kind, text in gold["attributes"]
        if _attribute_matches(parse, head, kind, text)
    ]
    attribute_accuracy = (
        len(attributes_matched) / len(gold["attributes"])
        if gold["attributes"] else 1.0
    )

    relations_matched = [
        spec for spec in gold["relations"] if _relation_matches(parse, spec)
    ]
    relation_accuracy = (
        len(relations_matched) / len(gold["relations"])
        if gold["relations"] else 1.0
    )

    negative_matched = []
    negative_ok = True
    if gold["negatives"]:
        for head, subject in gold["negatives"]:
            match = any(
                _head_of(parse, constraint.landmark_id) == head
                and _head_of(parse, constraint.subject_id) == subject
                for constraint in compiled.negative_constraints
            )
            negative_matched.append(head)
            negative_ok = negative_ok and match
    negation_accuracy = (
        len(negative_matched) / len(gold["negatives"])
        if gold["negatives"] else (1.0 if not compiled.negative_constraints else 0.0)
    )
    if negative_matched and not negative_ok:
        negation_accuracy = min(negation_accuracy, 0.5)
    negative_ids = {
        constraint.landmark_id for constraint in compiled.negative_constraints
    }
    negative_heads = {head.casefold() for head, _ in gold["negatives"]}
    negative_query_leaks = [
        task.query_text for task in compiled.object_queries
        if any(
            landmark_id in negative_ids for landmark_id in task.landmark_ids
        )
        or task.query_text.casefold() in negative_heads
    ]

    predicted_sequence = [
        landmark.head_noun.casefold()
        for landmark in parse.ordered_landmarks
        if landmark.head_noun.casefold() in {
            head.casefold() for head, _ in gold["core"]
        }
    ]
    expected_sequence = [head.casefold() for head in gold["sequence_heads"]]
    sequence_accuracy = 1.0 if predicted_sequence == expected_sequence else 0.0

    ocr_matched = [
        text for text in gold["ocr"]
        if any(ocr.text == text for ocr in parse.ocr_texts)
    ]
    ocr_accuracy = (
        len(ocr_matched) / len(gold["ocr"]) if gold["ocr"] else 1.0
    )
    ocr_in_queries = [
        task.query_text for task in compiled.tasks
        if any(
            text in task.query_text for text in gold["ocr"]
        )
    ]

    expected_stop = gold["stop_target"]
    stop_head = (
        _head_of(parse, parse.stop_condition.target_id)
        if parse.stop_condition.present else None
    )
    stop_accuracy = 1.0 if stop_head == expected_stop else 0.0
    if expected_stop is None and parse.stop_condition.present:
        stop_accuracy = 0.0

    action_texts = " || ".join(action.text.casefold() for action in parse.actions)
    actions_matched = [
        action for action in gold["actions"] if action.casefold() in action_texts
    ]
    action_accuracy = (
        len(actions_matched) / len(gold["actions"]) if gold["actions"] else 1.0
    )

    constraint_matched = []
    for spec in gold["constraints"]:
        for constraint in parse.constraints:
            if constraint.kind != spec["kind"]:
                continue
            if (
                spec.get("subject") is not None
                and _head_of(parse, constraint.subject_id) != spec["subject"]
            ):
                continue
            if "action" in spec and not any(
                spec["action"].casefold() in action.text.casefold()
                for action in constraint.actions
            ):
                continue
            constraint_matched.append(spec["kind"])
            break
    constraint_accuracy = (
        len(constraint_matched) / len(gold["constraints"])
        if gold["constraints"] else 1.0
    )

    object_query_heads = [task.query_text.casefold() for task in compiled.object_queries]
    expected_object_heads = [head.casefold() for head in gold["object_query_heads"]]
    object_query_missing = [
        head for head in expected_object_heads if head not in object_query_heads
    ]
    object_query_unexpected = [
        head for head in object_query_heads if head not in expected_object_heads
    ]

    forbidden_hits: list[str] = []
    for bad in gold["forbidden_query_substrings"]:
        for task in compiled.object_queries:
            if bad.casefold() in task.query_text.casefold():
                forbidden_hits.append(f"{bad}->{task.query_text}")

    invalid_queries = invalid_object_query_count(compiled)
    unsourced = _unsourced_landmarks(parse)
    rejected_without_reason = [
        candidate.text for candidate in compiled.rejected_candidates
        if not candidate.reason
    ]

    gates = {
        "schema_valid": schema_valid and compiled_valid and roundtrip,
        "span_traceability": span_traceability == 1.0,
        "core_target_recall": core_recall == 1.0,
        "attributes": attribute_accuracy == 1.0,
        "relations": relation_accuracy == 1.0,
        "negation": negation_accuracy == 1.0 and not negative_query_leaks,
        "sequence": sequence_accuracy == 1.0,
        "ocr": ocr_accuracy == 1.0 and not ocr_in_queries,
        "stop": stop_accuracy == 1.0,
        "actions": action_accuracy == 1.0,
        "constraints": constraint_accuracy == 1.0,
        "invalid_object_queries": invalid_queries == 0,
        "unsourced_landmarks": not unsourced,
        "forbidden_queries": not forbidden_hits,
        "rejection_reasons": not rejected_without_reason,
        "object_query_set": not object_query_missing and not object_query_unexpected,
    }
    return {
        "episode": episode,
        "instruction": instruction,
        "gold": gold,
        "metrics": {
            "schema_valid": schema_valid,
            "compiled_valid": compiled_valid,
            "json_roundtrip": roundtrip,
            "span_traceability": round(span_traceability, 4),
            "core_target_recall": round(core_recall, 4),
            "landmark_precision": round(landmark_precision, 4),
            "attribute_accuracy": round(attribute_accuracy, 4),
            "relation_accuracy": round(relation_accuracy, 4),
            "negation_accuracy": round(negation_accuracy, 4),
            "sequence_accuracy": round(sequence_accuracy, 4),
            "ocr_accuracy": round(ocr_accuracy, 4),
            "stop_accuracy": round(stop_accuracy, 4),
            "action_accuracy": round(action_accuracy, 4),
            "constraint_accuracy": round(constraint_accuracy, 4),
            "invalid_object_queries": invalid_queries,
            "unsourced_landmarks": len(unsourced),
            "forbidden_query_hits": len(forbidden_hits),
            "rejected_without_reason": len(rejected_without_reason),
        },
        "matches": {
            "core": matched_core,
            "attributes": attributes_matched,
            "relations": [
                f"{spec['type']}:{spec.get('subject')}" for spec in relations_matched
            ],
            "negatives": negative_matched,
            "ocr": ocr_matched,
            "constraints": constraint_matched,
            "actions": actions_matched,
        },
        "missing": {
            "core": missing_core,
            "object_queries": object_query_missing,
        },
        "unexpected": {
            "landmarks": unexpected,
            "object_queries": object_query_unexpected,
            "negative_query_leaks": negative_query_leaks,
            "forbidden_query_hits": forbidden_hits,
            "unsourced_landmarks": unsourced,
            "ocr_in_queries": ocr_in_queries,
        },
        "gates": gates,
        "parse": parse,
        "queries": compiled,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except OSError:  # pragma: no cover - git is present in this repo
            return ""

    return {
        "root": str(ROOT),
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "status_porcelain": run("status", "--porcelain").splitlines(),
        "c_arm_diff": run("diff", "--stat", "--", *PROTECTED_C_ARM_FILES).splitlines(),
    }


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# SGLD diagnostics",
        "",
        f"- generated: {summary['generated_at']}",
        f"- branch: `{summary['git']['branch']}`",
        f"- HEAD: `{summary['git']['head']}`",
        f"- all gates passed: **{summary['all_passed']}**",
        "",
        "| Episode | Schema | Span | Core recall | Landmark P | Attr | Rel | "
        "Neg | Seq | OCR | Stop | Actions | Invalid Q | Unsourced | Forbidden |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
        "--- | --- | --- | --- |",
    ]
    for episode, report in summary["episodes"].items():
        m = report["metrics"]
        lines.append(
            "| {ep} | {schema} | {span:.2f} | {recall:.2f} | {precision:.2f} | "
            "{attr:.2f} | {rel:.2f} | {neg:.2f} | {seq:.2f} | {ocr:.2f} | "
            "{stop:.2f} | {act:.2f} | {invalid} | {unsourced} | {forbidden} |".format(
                ep=episode,
                schema="ok" if m["schema_valid"] and m["compiled_valid"] else "FAIL",
                span=m["span_traceability"],
                recall=m["core_target_recall"],
                precision=m["landmark_precision"],
                attr=m["attribute_accuracy"],
                rel=m["relation_accuracy"],
                neg=m["negation_accuracy"],
                seq=m["sequence_accuracy"],
                ocr=m["ocr_accuracy"],
                stop=m["stop_accuracy"],
                act=m["action_accuracy"],
                invalid=m["invalid_object_queries"],
                unsourced=m["unsourced_landmarks"],
                forbidden=m["forbidden_query_hits"],
            )
        )
    lines.extend(["", "## Gates", ""])
    for name, passed in summary["gates"].items():
        lines.append(f"- {name}: {'PASS' if passed else 'FAIL'}")
    lines.extend(["", "## Gold answers", ""])
    for episode, report in summary["episodes"].items():
        gold = report["gold"]
        lines.append(f"### Episode {episode}")
        lines.append("")
        lines.append("```text")
        lines.append(gold["instruction"])
        lines.append("```")
        lines.append("")
        lines.append(
            f"- core landmarks: {', '.join(head for head, _ in gold['core'])}"
        )
        lines.append(
            "- object queries: "
            + ", ".join(gold["object_query_heads"])
        )
        lines.append(
            "- stop target: "
            + (gold["stop_target"] or "none")
        )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_episode(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    print(f"\n=== Episode {report['episode']} ===")
    print(report["instruction"])
    print(
        "  schema={schema} span={span:.2f} core={core:.2f} P={precision:.2f} "
        "attr={attr:.2f} rel={rel:.2f} neg={neg:.2f} seq={seq:.2f} "
        "ocr={ocr:.2f} stop={stop:.2f} actions={act:.2f} invalid={invalid} "
        "unsourced={unsourced} forbidden={forbidden}".format(
            schema="ok" if metrics["schema_valid"] else "FAIL",
            span=metrics["span_traceability"],
            core=metrics["core_target_recall"],
            precision=metrics["landmark_precision"],
            attr=metrics["attribute_accuracy"],
            rel=metrics["relation_accuracy"],
            neg=metrics["negation_accuracy"],
            seq=metrics["sequence_accuracy"],
            ocr=metrics["ocr_accuracy"],
            stop=metrics["stop_accuracy"],
            act=metrics["action_accuracy"],
            invalid=metrics["invalid_object_queries"],
            unsourced=metrics["unsourced_landmarks"],
            forbidden=metrics["forbidden_query_hits"],
        )
    )
    failed = [name for name, passed in report["gates"].items() if not passed]
    if failed:
        print(f"  FAILED gates: {', '.join(failed)}")
        print(json.dumps(report["missing"], indent=2))
        print(json.dumps(report["unexpected"], indent=2))
    else:
        print("  all gates passed")


def _episode_payload(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode": report["episode"],
        "instruction": report["instruction"],
        "gold": report["gold"],
        "metrics": report["metrics"],
        "matches": report["matches"],
        "missing": report["missing"],
        "unexpected": report["unexpected"],
        "gates": report["gates"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", action="append", choices=sorted(GOLD))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--instruction", type=str)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--no-write", action="store_true", help="print only; write no artifacts"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.instruction is not None:
        parse = LandmarkDecomposer().decompose(args.instruction)
        compiled = QueryCompiler().compile(parse)
        print(parse.to_json())
        print(compiled.to_json())
        return 0 if not parse.validate() and not compiled.validate() else 1

    episodes = sorted(args.episode or ([] if not args.all else GOLD))
    if not episodes:
        parser.error("pass --all, --episode <id> or --instruction <text>")

    reports = {episode: evaluate(episode) for episode in episodes}
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git": _git_state(),
        "episodes": {
            episode: _episode_payload(report)
            for episode, report in reports.items()
        },
        "gates": {},
        "all_passed": True,
    }
    gate_names = list(next(iter(reports.values()))["gates"])
    for name in gate_names:
        passed = all(report["gates"][name] for report in reports.values())
        summary["gates"][name] = passed
        summary["all_passed"] = summary["all_passed"] and passed

    for episode, report in reports.items():
        _print_episode(report)

    print("\n=== Aggregate ===")
    for name, passed in summary["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"  all passed: {summary['all_passed']}")
    protected_clean = not summary["git"]["c_arm_diff"]
    print(f"  C-arm protected files untouched: {protected_clean}")

    if not args.no_write:
        out_dir = args.out_dir or (
            ROOT / "output"
            / f"sgld_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        for episode, report in reports.items():
            (out_dir / f"{episode}.parse.json").write_text(
                report["parse"].to_json(), encoding="utf-8"
            )
            (out_dir / f"{episode}.queries.json").write_text(
                report["queries"].to_json(), encoding="utf-8"
            )
            (out_dir / f"{episode}.report.json").write_text(
                json.dumps(
                    _episode_payload(report), indent=2, ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _write_markdown(summary, out_dir / "summary.md")
        print(f"\nwrote artifacts to {out_dir}")

    return 0 if summary["all_passed"] and protected_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
