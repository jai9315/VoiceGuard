#!/usr/bin/env python3
"""
Experiment E3: Language Breakdown of fraud detection robustness.

Strictly separates WER, CSER, DFR, Scam Recall, and per-span errors into
Telugu-English (te-en) vs Hindi-English (hi-en), so that Hinglish accuracy
never masks Telugu-English failures.

English (en) samples, when present, are reported separately but are NOT
folded into either te-en or hi-en groups.

Outputs: e3_results.json and e3_report.md, with MLflow logging
(gracefully skipped when MLflow is unavailable).

Usage:
    python run_e3_language_breakdown.py --input data/e2_e3_samples.json \
        [--backend heuristic|xlmr] [--threshold 0.5]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure repo root is importable when this script is run directly.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.fraud_intent.fraud_classifier import get_classifier

from metrics import (
    compute_avg_wer,
    compute_cser,
    compute_dfr,
    compute_scam_recall,
    compute_wer,
)
from common import (
    load_samples,
    maybe_log_mlflow,
    run_classifier_on_text,
    write_json,
    write_markdown,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
LANGUAGE_GROUPS = ["te-en", "hi-en", "en"]


def _evaluate_group(samples: list[dict], backend: str, threshold: float) -> dict:
    if not samples:
        return {
            "n_samples": 0, "wer": 0.0, "cser": {"overall": 0.0, "per_type": {}},
            "dfr": {"fp_flip_rate": 0.0, "fn_flip_rate": 0.0,
                    "flip_rate": 0.0, "consistency": 1.0},
            "scam_recall": 1.0,
        }

    classifier = get_classifier(backend, threshold=threshold)
    references = [s["reference"] for s in samples]
    hypotheses = [s["hypothesis"] for s in samples]
    ref_spans = [s["spans"] for s in samples]

    wer_per_sample = [compute_wer(r, h) for r, h in zip(references, hypotheses)]
    avg_wer = compute_avg_wer(list(zip(references, hypotheses)))

    b0 = run_classifier_on_text(references, backend=backend,
                                threshold=threshold, classifier=classifier)
    b1 = run_classifier_on_text(hypotheses, backend=backend,
                                threshold=threshold, classifier=classifier)

    # CSER: reference spans vs ASR hypothesis
    cser_per_type: dict[str, list[float]] = {}
    overall_errors = 0
    total_spans = 0
    for ref_spans_one, hyp in zip(ref_spans, hypotheses):
        if not ref_spans_one:
            continue
        res = compute_cser(ref_spans_one, hyp)
        for span_type, st_info in res["by_type"].items():
            cser_per_type.setdefault(span_type, []).append(st_info["rate"])
        total_spans += res["total"]
        overall_errors += res["overall"] * res["total"]

    by_type_cser = {
        st: sum(vals) / len(vals) if vals else 0.0
        for st, vals in cser_per_type.items()
    }

    dfr = compute_dfr(b0, b1)
    scam_recall = compute_scam_recall(b0, b1)

    return {
        "n_samples": len(samples),
        "wer": round(avg_wer, 4),
        "cser": {
            "overall": round((overall_errors / total_spans) if total_spans else 0.0, 4),
            "per_type": {st: round(v, 4) for st, v in by_type_cser.items()},
        },
        "dfr": dfr,
        "scam_recall": round(scam_recall, 4),
        "per_span_errors": by_type_cser,
    }


def build_report(results: dict) -> list[str]:
    lines = [
        "# E3 — Language Breakdown of Fraud-Detection Robustness",
        "",
        f"- Backend: `{results['backend']}` | threshold: {results['threshold']}",
        "",
        "## Per-language summary",
        "",
        "| language | samples | WER | CSER | fp_flip | fn_flip | Scam Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for lang in LANGUAGE_GROUPS:
        g = results["groups"].get(lang, {})
        if g.get("n_samples", 0) == 0:
            lines.append(f"| {lang} | 0 | - | - | - | - | - |")
            continue
        lines.append(
            f"| {lang} | {g['n_samples']} | {g['wer']:.4f} | "
            f"{g['cser']['overall']:.4f} | {g['dfr']['fp_flip_rate']:.4f} | "
            f"{g['dfr']['fn_flip_rate']:.4f} | {g['scam_recall']:.4f} |"
        )

    lines += [
        "",
        "## Telugu-English (te-en) detail",
        "- Per-span CSER:",
        "",
        "| span_type | te-en CSER | hi-en CSER |",
        "|---|---|---|",
    ]
    te = results["groups"].get("te-en", {}).get("cser", {}).get("per_type", {})
    hi = results["groups"].get("hi-en", {}).get("cser", {}).get("per_type", {})
    all_types = list(dict.fromkeys(list(te.keys()) + list(hi.keys())))
    for span_type in all_types:
        lines.append(
            f"| {span_type} | {te.get(span_type, 0.0):.4f} | "
            f"{hi.get(span_type, 0.0):.4f} |"
        )

    lines += [
        "",
        "> te-en is reported separately from hi-en so Hinglish accuracy never "
        "masks Telugu-English failures.",
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E3 language breakdown")
    p.add_argument("--input", required=True,
                   help="JSON file of samples (id, language, reference, "
                        "hypothesis, spans, b0_is_scam)")
    p.add_argument("--output_dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--backend", default="heuristic",
                   choices=["heuristic", "xlmr"])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--mlflow_tracking_uri",
                   default=os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
    args = p.parse_args(argv)

    samples = load_samples(args.input)
    print(f"[INFO] loaded {len(samples)} samples from {args.input}", flush=True)

    groups: dict[str, dict] = {}
    for lang in LANGUAGE_GROUPS:
        group_samples = [s for s in samples if s.get("language") == lang]
        groups[lang] = _evaluate_group(group_samples, args.backend, args.threshold)

    results = {
        "backend": args.backend,
        "threshold": args.threshold,
        "groups": groups,
        "n_samples": len(samples),
    }

    out_dir = Path(args.output_dir)
    json_path = out_dir / "e3_results.json"
    report_path = out_dir / "e3_report.md"
    write_json(json_path, results)
    write_markdown(report_path, build_report(results))
    print(f"[INFO] wrote {json_path}", flush=True)
    print(f"[INFO] wrote {report_path}", flush=True)

    mlflow_ok = maybe_log_mlflow(results, "voiceguard_e3", args.mlflow_tracking_uri)
    if mlflow_ok:
        print("[INFO] logged to MLflow", flush=True)
    else:
        print("[WARN] MLflow unavailable - logging skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
