#!/usr/bin/env python3
"""
Experiment E2: ASR Error Propagation into fraud decisions.

Evaluates B0 (human reference transcript) vs B1 (ASR transcript) through
the *exact same* classifier and thresholds, on identical conversations.

Measures:
- WER between reference and ASR hypothesis.
- Critical-Span Error Rate (CSER), overall and per span type.
- Decision Flip Rate (DFR): fp_flip_rate (legitimate -> scam) and
  fn_flip_rate (scam -> legitimate), plus Scam Recall.

Outputs: e2_results.json and e2_report.md, with MLflow logging
(gracefully skipped when MLflow is unavailable).

Usage:
    python run_e2_error_propagation.py --input data/e2_e3_samples.json \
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


def evaluate(samples: list[dict], backend: str, threshold: float) -> dict:
    classifier = get_classifier(backend, threshold=threshold)

    references = [s["reference"] for s in samples]
    hypotheses = [s["hypothesis"] for s in samples]
    ref_spans = [s["spans"] for s in samples]

    # WER
    wer_per_sample = [compute_wer(r, h) for r, h in zip(references, hypotheses)]
    avg_wer = compute_avg_wer(list(zip(references, hypotheses)))

    # B0 decisions (human reference) and B1 decisions (ASR) - SAME classifier
    b0 = run_classifier_on_text(references, backend=backend,
                                threshold=threshold, classifier=classifier)
    b1 = run_classifier_on_text(hypotheses, backend=backend,
                                threshold=threshold, classifier=classifier)

    # CSER: reference spans against ASR hypothesis
    cser_per_type: dict[str, list[float]] = {}
    overall_errors = 0
    total_spans = 0
    for ref_spans, hyp in zip(ref_spans, hypotheses):
        if not ref_spans:
            continue
        res = compute_cser(ref_spans, hyp)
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
        "backend": backend,
        "threshold": threshold,
        "wer": {
            "avg": avg_wer,
            "per_sample": [round(w, 4) for w in wer_per_sample],
        },
        "cser": {
            "overall": (overall_errors / total_spans) if total_spans else 0.0,
            "per_type": {st: round(v, 4) for st, v in by_type_cser.items()},
            "total_spans": total_spans,
        },
        "dfr": dfr,
        "scam_recall": round(scam_recall, 4),
        "b0_decisions": b0,
        "b1_decisions": b1,
    }


def build_report(results: dict) -> list[str]:
    lines = [
        "# E2 — ASR Error Propagation into Fraud Decisions",
        "",
        f"- Backend: `{results['backend']}` | threshold: {results['threshold']}",
        f"- Samples evaluated: {results['n_samples']}",
        "",
        "## WER",
        f"- Average WER: **{results['wer']['avg']:.4f}**",
        "",
        "## Critical-Span Error Rate (CSER)",
        f"- Overall CSER: **{results['cser']['overall']:.4f}**",
        f"- Spans evaluated: {results['cser']['total_spans']}",
        "",
        "| span_type | CSER |",
        "|---|---|",
    ]
    for span_type, val in results["cser"]["per_type"].items():
        lines.append(f"| {span_type} | {val:.4f} |")
    lines += [
        "",
        "## Decision Flip Rate (DFR)",
        f"- **fp_flip_rate** (legitimate → scam): **{results['dfr']['fp_flip_rate']:.4f}**",
        f"- **fn_flip_rate** (scam → legitimate): **{results['dfr']['fn_flip_rate']:.4f}**",
        f"- Overall flip rate: {results['dfr']['flip_rate']:.4f}",
        f"- Decision consistency: {results['dfr']['consistency']:.4f}",
        f"- Scam recall (B1 vs B0 ground truth): **{results['scam_recall']:.4f}**",
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 ASR error propagation")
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

    results = evaluate(samples, args.backend, args.threshold)

    out_dir = Path(args.output_dir)
    json_path = out_dir / "e2_results.json"
    report_path = out_dir / "e2_report.md"
    write_json(json_path, results)
    write_markdown(report_path, build_report(results))
    print(f"[INFO] wrote {json_path}", flush=True)
    print(f"[INFO] wrote {report_path}", flush=True)

    mlflow_ok = maybe_log_mlflow(results, "voiceguard_e2", args.mlflow_tracking_uri)
    if mlflow_ok:
        print("[INFO] logged to MLflow", flush=True)
    else:
        print("[WARN] MLflow unavailable - logging skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
