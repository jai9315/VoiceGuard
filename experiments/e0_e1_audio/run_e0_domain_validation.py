#!/usr/bin/env python3
"""
E0 - AASIST domain validation on clean (C0) audio.

Evaluates AASIST and AASIST-L on clean (C0) recordings only, reading call
metadata from data/annotations/. Metrics (EER, Genuine FPR, Spoof Recall)
are reported overall and broken down separately by attack type
(tts_clone / offline_vc / live_vc), so out-of-domain generalization
failures on clean clones are isolated before any channel compression is
blamed.

Outputs:
- experiments/e0_e1_audio/e0_results.json
- experiments/e0_e1_audio/e0_report.md
- MLflow run (all metrics logged; skipped gracefully if mlflow absent)

Usage:
    python run_e0_domain_validation.py
    python run_e0_domain_validation.py --variants aasist aasist-l
    python run_e0_domain_validation.py --annotations-dir data/annotations
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))  # repo root

from experiments.e0_e1_audio.loader import load_annotations, resolve_audio_path  # noqa: E402
from experiments.e0_e1_audio.metrics import per_attack_metrics  # noqa: E402
from models.audio_spoof.aasist_wrapper import (  # noqa: E402
    AASISTWrapper,
    is_model_available,
)

DEFAULT_VARIANTS = ["aasist", "aasist-l"]


def score_records(wrapper: AASISTWrapper, anns: list[dict]) -> tuple[list[dict], list[str]]:
    """Score all resolvable C0 annotations; returns (records, warnings)."""
    records: list[dict] = []
    warnings: list[str] = []
    for ann in anns:
        audio = resolve_audio_path(ann)
        if audio is None:
            warnings.append(f"{ann.get('call_id')} [{ann.get('audio_type')}]: audio not found")
            continue
        try:
            result = wrapper.score_audio(str(audio))
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"{ann.get('call_id')}: scoring failed: {exc}")
            continue
        records.append(
            {
                "call_id": ann.get("call_id"),
                "audio_type": ann.get("audio_type"),
                "score": result.spoof_prob,
                "bonafide_logit": result.bonafide_logit,
                "latency_ms": result.latency_ms,
                "audio": str(audio),
            }
        )
    return records, warnings


def build_report(variants_results: dict, n_records: int, warnings: list[str]) -> str:
    lines = [
        "# E0 - AASIST Domain Validation (clean C0 audio)",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} · "
        f"Calls scored: {n_records} · Variants: {', '.join(variants_results)}",
        "",
        "Metrics are computed on clean (C0) recordings only; per-attack-type "
        "breakdowns isolate out-of-domain generalization on clean clones.",
        "",
    ]
    for variant, data in variants_results.items():
        lines.append(f"## {variant}")
        lines.append("")
        lines.append("| Scope | EER (%) | Genuine FPR (%) | Spoof Recall (%) | Threshold | N gen | N spoof |")
        lines.append("|---|---|---|---|---|---|---|")
        overall = data["overall"]
        lines.append(
            f"| overall | {overall['eer_pct']:.2f} | {overall['genuine_fpr_pct']:.2f} "
            f"| {overall['spoof_recall_pct']:.2f} | {overall['threshold']:.4f} "
            f"| {overall['n_genuine']} | {overall['n_spoof']} |"
        )
        for attack in ["tts_clone", "offline_vc", "live_vc"]:
            m = data[attack]
            if m is None:
                lines.append(f"| {attack} | n/a | n/a | n/a | n/a | - | - |")
            else:
                lines.append(
                    f"| {attack} | {m['eer_pct']:.2f} | {m['genuine_fpr_pct']:.2f} "
                    f"| {m['spoof_recall_pct']:.2f} | {m['threshold']:.4f} "
                    f"| {m['n_genuine']} | {m['n_spoof']} |"
                )
        lines.append("")
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        lines.extend(f"- {w}" for w in warnings)
        lines.append("")
    return "\n".join(lines)


def log_to_mlflow(variants_results: dict, args: argparse.Namespace) -> bool:
    """Log every metric to MLflow; returns True when logged."""
    try:
        import mlflow
    except ImportError:
        print("WARN: mlflow not installed - skipping MLflow logging.")
        return False
    mlflow.set_experiment("voiceguard/e0-audio-domain-validation")
    with mlflow.start_run(run_name=f"e0-{args.variants[0] if len(args.variants)==1 else 'all'}") as run:
        mlflow.log_param("variants", ",".join(args.variants))
        mlflow.log_param("condition", "C0")
        for variant, data in variants_results.items():
            mlflow.log_metric(f"{variant}.overall_eer", data["overall"]["eer_pct"])
            mlflow.log_metric(
                f"{variant}.overall_genuine_fpr", data["overall"]["genuine_fpr_pct"]
            )
            mlflow.log_metric(
                f"{variant}.overall_spoof_recall", data["overall"]["spoof_recall_pct"]
            )
            for attack in ["tts_clone", "offline_vc", "live_vc"]:
                m = data[attack]
                if m is not None:
                    mlflow.log_metric(f"{variant}.{attack}_eer", m["eer_pct"])
                    mlflow.log_metric(
                        f"{variant}.{attack}_genuine_fpr", m["genuine_fpr_pct"]
                    )
                    mlflow.log_metric(
                        f"{variant}.{attack}_spoof_recall", m["spoof_recall_pct"]
                    )
    print(f"MLflow: logged {len(variants_results)} variants to run {run.info.run_id}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="E0: AASIST domain validation on C0.")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS,
                        choices=["aasist", "aasist-l"])
    parser.add_argument("--annotations-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="skip MLflow logging")
    args = parser.parse_args()

    anns = load_annotations(args.annotations_dir)
    c0_anns = [a for a in anns if a.get("channel_condition", "C0") == "C0"]
    if not c0_anns:
        print("ERROR: no C0 annotations found in data/annotations/.")
        return 1
    print(f"Loaded {len(c0_anns)} C0 annotation(s).")

    variants_results: dict[str, dict] = {}
    all_warnings: list[str] = []
    n_scored = 0
    for variant in args.variants:
        available, reason = is_model_available(variant)
        if not available:
            msg = f"{variant}: skipped ({reason})"
            print(f"WARN: {msg}")
            all_warnings.append(msg)
            continue
        wrapper = AASISTWrapper(variant=variant, device=args.device)
        print(f"Scoring {variant} on {len(c0_anns)} C0 clips ({wrapper.device})...")
        records, warnings = score_records(wrapper, c0_anns)
        n_scored += len(records)
        all_warnings.extend(f"{variant}: {w}" for w in warnings)
        variants_results[variant] = per_attack_metrics(records)
        print(f"  scored {len(records)} clip(s)")

    if not variants_results:
        results = {
            "status": "skipped_model_unavailable",
            "condition": "C0",
            "variants_attempted": args.variants,
            "warnings": all_warnings,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (BASE / "e0_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("ERROR: no model could be loaded; see e0_results.json for details.")
        return 1

    payload = {
        "status": "ok",
        "condition": "C0",
        "variants": args.variants,
        "n_annotations": len(c0_anns),
        "n_scored": n_scored,
        "variants_results": variants_results,
        "warnings": all_warnings,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (BASE / "e0_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (BASE / "e0_report.md").write_text(
        build_report(variants_results, n_scored, all_warnings), encoding="utf-8"
    )
    if not args.no_mlflow:
        log_to_mlflow(variants_results, args)
    print(f"Wrote {BASE / 'e0_results.json'} and {BASE / 'e0_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
