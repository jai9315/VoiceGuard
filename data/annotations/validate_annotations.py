#!/usr/bin/env python3
"""
Validate VoiceGuard call annotations and run the data-leakage audit.

Every *.json file in data/annotations/ (except schema.json) is validated
against schema.json (strict 3-level format: call / turn / critical-span),
then checked for dataset leakage:

  1. Zero speaker overlap between dev and test splits
     (caller_id, recipient_id, speaker_pair_id).
  2. Zero script-template overlap for held-out scripts: scripts flagged
     "held_out": true in scripts_24.json must appear ONLY in test.
  3. All channel variants (C0-C5) of a source call (same call_id) must
     share one split and consistent call-level metadata.

Usage:
    python validate_annotations.py
    python validate_annotations.py --annotations-dir data/annotations
    python validate_annotations.py --held-out S03_scam_te,S03_scam_hi

Exit code 0 = all checks passed (warnings allowed), 1 = errors found.
Requires: jsonschema (pip install jsonschema).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_ANNOTATIONS = BASE
DEFAULT_SCHEMA = BASE / "schema.json"
DEFAULT_SCRIPTS = BASE.parent / "scripts_24.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def semantic_checks(ann: dict, fname: str) -> tuple[list[str], list[str]]:
    """Per-file checks beyond the JSON Schema. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    prefix = f"{fname}: "

    turns = ann.get("turns", [])
    starts = [t["start_sec"] for t in turns]
    if starts != sorted(starts):
        errors.append(prefix + "turns are not sorted by start_sec")
    turn_by_id = {}
    for t in turns:
        if t["end_sec"] <= t["start_sec"]:
            errors.append(prefix + f"turn {t['turn_id']}: end_sec <= start_sec")
        turn_by_id[t["turn_id"]] = t

    for s in ann.get("critical_spans", []):
        if s["end_sec"] <= s["start_sec"]:
            errors.append(prefix + f"span {s['span_id']}: end_sec <= start_sec")
        turn = turn_by_id.get(s["turn_id"])
        if turn is None:
            errors.append(prefix + f"span {s['span_id']}: unknown turn_id '{s['turn_id']}'")
        elif s["start_sec"] < turn["start_sec"] or s["end_sec"] > turn["end_sec"]:
            errors.append(prefix + f"span {s['span_id']}: outside turn {s['turn_id']} bounds")

    t_harm = ann.get("first_harmful_action_sec")
    if ann.get("is_scam") and t_harm is None:
        warnings.append(prefix + "scam call with null first_harmful_action_sec (t_harm)")
    if not ann.get("is_scam") and t_harm is not None:
        errors.append(prefix + "legitimate call must have null first_harmful_action_sec")
    return errors, warnings


def audit_leakage(annotations: list[dict], held_out: set[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    def speakers(split: str) -> set[str]:
        out = set()
        for a in annotations:
            if a["split"] == split:
                out.update([a["caller_id"], a["recipient_id"], a["speaker_pair_id"]])
        return out

    dev_spk, test_spk, train_spk = speakers("dev"), speakers("test"), speakers("train")
    overlap = dev_spk & test_spk
    if overlap:
        errors.append(f"LEAKAGE: speaker overlap between dev and test: {sorted(overlap)}")
    for other, name in [(dev_spk, "dev"), (test_spk, "test")]:
        ov = train_spk & other
        if ov:
            warnings.append(f"speaker overlap between train and {name}: {sorted(ov)}")

    for a in annotations:
        if a["script_id"] in held_out and a["split"] != "test":
            errors.append(
                f"LEAKAGE: held-out script '{a['script_id']}' appears in split "
                f"'{a['split']}' (call {a['call_id']})")

    by_call: dict[str, list[dict]] = {}
    for a in annotations:
        by_call.setdefault(a["call_id"], []).append(a)
    for call_id, group in sorted(by_call.items()):
        splits = {a["split"] for a in group}
        if len(splits) > 1:
            errors.append(
                f"LEAKAGE: call {call_id}: channel variants span splits {sorted(splits)}")
        for field in ["scenario_id", "is_scam", "language", "script_id",
                      "speaker_pair_id", "caller_id", "recipient_id",
                      "audio_type", "generator_name"]:
            vals = {str(a[field]) for a in group}
            if len(vals) > 1:
                errors.append(
                    f"call {call_id}: inconsistent {field} across variants: {sorted(vals)}")
        conds = [a["channel_condition"] for a in group]
        if len(conds) != len(set(conds)):
            errors.append(f"call {call_id}: duplicate channel_condition in {conds}")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate annotations + leakage audit.")
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--scripts", type=Path, default=DEFAULT_SCRIPTS,
                        help="scripts_24.json (for held-out script flags)")
    parser.add_argument("--held-out", default=None,
                        help="extra comma-separated held-out script_ids")
    args = parser.parse_args()

    try:
        import jsonschema
    except ImportError:
        print("ERROR: jsonschema not installed (pip install jsonschema)", file=sys.stderr)
        return 2

    schema = load_json(args.schema)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)

    held_out: set[str] = set()
    if args.scripts.exists():
        for s in load_json(args.scripts):
            if s.get("held_out"):
                held_out.add(s["script_id"])
    if args.held_out:
        held_out.update(x.strip() for x in args.held_out.split(",") if x.strip())

    files = sorted(p for p in args.annotations_dir.glob("*.json")
                   if p.name != "schema.json")
    if not files:
        print(f"No annotation files found in {args.annotations_dir} - nothing to validate.")
        return 0

    errors: list[str] = []
    warnings: list[str] = []
    annotations: list[dict] = []
    for path in files:
        try:
            ann = load_json(path)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")
            continue
        schema_errors = sorted(validator.iter_errors(ann),
                               key=lambda e: "/".join(str(p) for p in e.path))
        for err in schema_errors:
            loc = "/".join(str(p) for p in err.path) or "<root>"
            errors.append(f"{path.name}: schema [{loc}]: {err.message}")
        if schema_errors:
            continue  # skip semantic checks on schema-invalid files
        annotations.append(ann)
        e, w = semantic_checks(ann, path.name)
        errors.extend(e)
        warnings.extend(w)

    leak_errors, leak_warnings = audit_leakage(annotations, held_out)
    errors.extend(leak_errors)
    warnings.extend(leak_warnings)

    print(f"Validated {len(annotations)} annotation file(s) "
          f"({len(files)} found, {len(files) - len(annotations)} invalid).")
    print(f"Held-out scripts enforced: {sorted(held_out) or 'none'}")
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
