#!/usr/bin/env python3
"""
E1 - AASIST channel-degradation evaluation.

Evaluates the exact same source calls across paired channel conditions
(C0 vs C1 vs C2, plus C3-C5 if present in data/channel_degraded/). For
each channel it computes EER, Genuine FPR, and Spoof Recall (overall and
per attack type), plus the clean-to-degraded delta (Delta-EER) per attack
type relative to C0.

Outputs:
- experiments/e0_e1_audio/e1_results.json
- experiments/e0_e1_audio/e1_report.md

Usage:
    python run_e1_channel_degradation.py
    python run_e1_channel_degradation.py --variants aasist
    python run_e1_channel_degradation.py --channels C0 C1 C2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))  # repo root

from experiments.e0_e1_audio.loader import (  # noqa: E402
    group_by_call,
    load_annotations,
    resolve_audio_path,
)
from experiments.e0_e1_audio.metrics import (  # noqa: E402
    channel_delta,
    per_attack_metrics,
)
from models.audio_spoof.aasist_wrapper import (  # noqa: E402
    AASISTWrapper,
    is_model_available,
)

DEFAULT_VARIANTS = ["aasist"]
DEFAULT_CHANNELS = ["C0", "C1", "C2", "C3", "C4", "C5"]


def score_call_set(wrapper: AASISTWrapper, anns: list[dict]) -> tuple[list[dict], list[str]]:
    """Score all annotations of one call set (all channels of one call)."""
    records: list[dict] = []
    warnings: list[str] = []
    for ann in anns:
        audio = resolve_audio_path(ann)
        if audio is None:
            warnings.append(
                f"{ann.get('call_id')} [{ann.get('channel_condition')}]: audio not found"
            )
            continue
        try:
            result = wrapper.score_audio(str(audio))
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(
                f"{ann.get('call_id')} [{ann.get('channel_condition')}]: {exc}"
            )
            continue
        records.append(
            {
                "call_id": ann.get("call_id"),
                "channel_condition": ann.get("channel_condition"),
                "audio_type": ann.get("audio_type"),
                "score": result.spoof_prob,
                "bonafide_logit": result.bonafide_logit,
                "latency_ms": result.latency_ms,
                "audio": str(audio),
            }
        )
    return records, warnings


def build_report(channels_results: dict, variants: list[str],
                 channel_labels: list[str], warnings: list[str]) -> str:
    lines = [
        "# E1 - AASIST Channel Degradation",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} · "
        f"Variants: {', '.join(variants)} · Channels: {', '.join(channel_labels)}",
        "",
        "Each source call is evaluated across its paired channel conditions; "
        "Delta-EER is the degraded-channel EER minus the clean (C0) EER, per "
        "attack type (positive = degradation hurts detection).",
        "",
    ]
    for variant, channels in channels_results.items():
        lines.append(f"## {variant}")
        lines.append("")
        lines.append("| Channel | Scope | EER (%) | Genuine FPR (%) | Spoof Recall (%) | Threshold | N gen | N spoof |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for condition, data in channels.items():
            overall = data["overall"]
            lines.append(
                f"| {condition} | overall | {overall['eer_pct']:.2f} "
                f"| {overall['genuine_fpr_pct']:.2f} | {overall['spoof_recall_pct']:.2f} "
                f"| {overall['threshold']:.4f} | {overall['n_genuine']} | {overall['n_spoof']} |"
            )
            for attack in ["tts_clone", "offline_vc", "live_vc"]:
                m = data[attack]
                if m is None:
                    continue
                lines.append(
                    f"| {condition} | {attack} | {m['eer_pct']:.2f} "
                    f"| {m['genuine_fpr_pct']:.2f} | {m['spoof_recall_pct']:.2f} "
                    f"| {m['threshold']:.4f} | {m['n_genuine']} | {m['n_spoof']} |"
                )
        lines.append("")

        baseline = channels.get("C0")
        if baseline is not None:
            lines.append(f"### {variant} - Delta-EER vs C0 (percentage points)")
            lines.append("")
            lines.append("| Channel | Scope | Delta-EER |")
            lines.append("|---|---|---|")
            for condition, data in channels.items():
                if condition == "C0":
                    continue
                delta = channel_delta(baseline, data)
                for scope in ["overall", "tts_clone", "offline_vc", "live_vc"]:
                    d = delta.get(scope)
                    if d is None:
                        continue
                    lines.append(f"| {condition} | {scope} | {d:+.2f} |")
            lines.append("")
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        lines.extend(f"- {w}" for w in warnings)
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="E1: AASIST channel degradation.")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS,
                        choices=["aasist", "aasist-l"])
    parser.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS,
                        choices=DEFAULT_CHANNELS)
    parser.add_argument("--annotations-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    args = parser.parse_args()

    anns = load_annotations(args.annotations_dir)
    by_call = group_by_call(anns)
    print(f"Loaded {len(anns)} annotation(s) across {len(by_call)} call(s).")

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
        print(f"Scoring {variant} across channels {args.channels} ({wrapper.device})...")
        channels: dict[str, dict] = {}
        for call_id, call_anns in sorted(by_call.items()):
            call_channels = {
                a.get("channel_condition"): a
                for a in call_anns
                if a.get("channel_condition") in args.channels
            }
            if not call_channels:
                continue
            records, warnings = score_call_set(wrapper, list(call_channels.values()))
            n_scored += len(records)
            all_warnings.extend(f"{variant}: {w}" for w in warnings)
            for condition, ann in call_channels.items():
                cond_records = [
                    r for r in records if r["channel_condition"] == condition
                ]
                if cond_records:
                    channels.setdefault(condition, []).extend(cond_records)

        channel_metrics = {
            condition: per_attack_metrics(recs)
            for condition, recs in sorted(channels.items())
        }
        if channel_metrics:
            variants_results[variant] = channel_metrics
            n_total = sum(
                m["overall"]["n_genuine"] + m["overall"]["n_spoof"]
                for m in channel_metrics.values()
            )
            print(
                f"  scored {n_total} clip(s) across "
                f"{len(channel_metrics)} channel(s)"
            )

    if not variants_results:
        results = {
            "status": "skipped_model_unavailable",
            "variants_attempted": args.variants,
            "channels": args.channels,
            "warnings": all_warnings,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (BASE / "e1_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("ERROR: no model could be loaded; see e1_results.json for details.")
        return 1

    payload = {
        "status": "ok",
        "variants": args.variants,
        "channels": args.channels,
        "n_scored": n_scored,
        "variants_results": variants_results,
        "warnings": all_warnings,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (BASE / "e1_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (BASE / "e1_report.md").write_text(
        build_report(variants_results, args.variants, args.channels, all_warnings),
        encoding="utf-8",
    )
    print(f"Wrote {BASE / 'e1_results.json'} and {BASE / 'e1_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
