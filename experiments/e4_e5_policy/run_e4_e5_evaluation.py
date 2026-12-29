#!/usr/bin/env python3
"""
Experiments E4 & E5 for the VoiceGuard Phase 4 decision engine.

E4 - 2x2 Cross-Layer Matrix:
    Evaluates B0-B4 across four cells: (Genuine, Legitimate),
    (Genuine, Scam), (Synthetic, Legitimate), (Synthetic, Scam).

E5 - Streaming Intervention Timing:
    Replays timestamped turns sequentially and computes, per baseline:
    Decision Flip Rate (FP/FN split), Scam Recall, False Interruptions per
    100 minutes, Warning Lead Time, and 95% bootstrap CIs (conversation-
    and speaker-pair-clustered), reporting both call and critical-span
    counts.

Outputs e4_e5_results.json and e4_e5_report.md (optional MLflow logging).

Usage:
    python run_e4_e5_evaluation.py --input data/e4_e5_conversations.json \
        [--calib_dev data/e4_e5_dev.json] [--backend heuristic] \
        [--threshold 0.5] [--n_boot 200]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Repo root on path when run directly.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from models.decision_engine.calibration import ConfidenceCalibrator  # noqa: E402
from models.decision_engine.policy_engine import PolicyEngine  # noqa: E402
from models.fraud_intent.fraud_classifier import get_classifier  # noqa: E402

from baselines import BaselineRunner, Window  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_baseline,
    clustered_bootstrap_ci,
    compute_dfr,
    false_interruptions_per_100min,
    warning_lead_time,
)

BASELINES = ["B0", "B1", "B2", "B3", "B4"]
CELLS = [
    ("Genuine", "Legitimate"),
    ("Genuine", "Scam"),
    ("Synthetic", "Legitimate"),
    ("Synthetic", "Scam"),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_conversations(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    for conv in data:
        for key in ("id", "audio_kind", "is_scam", "identity", "reference",
                    "hypothesis", "turns"):
            if key not in conv:
                raise ValueError(f"conversation {conv.get('id')} missing '{key}'")
    return data


def _audio_to_window_fields(conv: dict) -> tuple[float, bool]:
    """Derive (spoof_prob, is_available) from the audio_kind field."""
    kind = conv.get("audio_kind", "genuine")
    if kind == "synthetic":
        return float(conv.get("spoof_prob", 0.9)), True
    return float(conv.get("spoof_prob", 0.1)), True


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _decision_preserving(predict, reference: str, hypothesis: str) -> int:
    """1 if the fraud decision is the same on reference and hypothesis."""
    try:
        return int(
            bool(predict(reference).is_scam) == bool(predict(hypothesis).is_scam)
        )
    except Exception:
        return 0


def fit_calibrator(
    dev_conversations: list[dict], predict, method: str
) -> tuple[ConfidenceCalibrator, dict]:
    """Fit a calibrator strictly on the dev split.

    Calibration pairs: (asr_confidence, decision_preserving_label). The
    label records whether the ASR hypothesis preserved the fraud decision
    of the human reference - a meaningful target for ASR confidence.
    """
    cal = ConfidenceCalibrator(method=method)
    scores, labels = [], []
    for conv in dev_conversations:
        conf = float(conv.get("asr_confidence", 1.0))
        label = _decision_preserving(
            predict, conv.get("reference", ""), conv.get("hypothesis", "")
        )
        scores.append(conf)
        labels.append(label)
    if not scores:
        # No dev split: fall back to identity calibration (no-op) so B2/B4
        # still run, and flag that calibration was not fitted.
        cal = ConfidenceCalibrator(method="identity")
        return cal, {"fitted": False, "reason": "no dev samples",
                     "fallback": "identity"}
    result = cal.fit(scores, labels)
    info = result.to_dict()
    info["fitted"] = True
    return cal, info


# ---------------------------------------------------------------------------
# Window building
# ---------------------------------------------------------------------------

def _nbest_disagreement(predict, n_best: list[str] | None) -> bool:
    if not n_best:
        return False
    try:
        flags = [bool(predict(h).is_scam) for h in n_best]
    except Exception:
        return False
    return any(f != flags[0] for f in flags[1:])


def build_conversation_window(conv: dict, predict, calibrator, policy,
                              conf_threshold: float) -> Window:
    spoof_prob, audio_available = _audio_to_window_fields(conv)
    asr_conf = float(conv.get("asr_confidence", 1.0))
    calibrated_conf = (
        float(calibrator.transform([asr_conf])[0]) if calibrator is not None
        else asr_conf
    )
    n_best = conv.get("n_best")
    return Window(
        reference=conv["reference"],
        hypothesis=conv["hypothesis"],
        n_best=n_best,
        spans=conv.get("spans", []),
        asr_confidence=asr_conf,
        spoof_prob=spoof_prob,
        audio_available=audio_available,
        identity=conv.get("identity", "UNVERIFIED"),
        critical_span_confidence=calibrated_conf,
        nbest_disagreement=_nbest_disagreement(predict, n_best),
        ambiguous_span_types=conv.get("ambiguous_span_types", []),
    )


def build_turn_window(conv: dict, turn: dict, predict, calibrator, policy,
                      conf_threshold: float) -> Window:
    spoof_prob, audio_available = _audio_to_window_fields(conv)
    asr_conf = float(turn.get("asr_confidence", conv.get("asr_confidence", 1.0)))
    calibrated_conf = (
        float(calibrator.transform([asr_conf])[0]) if calibrator is not None
        else asr_conf
    )
    n_best = turn.get("n_best", conv.get("n_best"))
    return Window(
        reference=turn.get("reference", conv.get("reference", "")),
        hypothesis=turn.get("hypothesis", conv.get("hypothesis", "")),
        n_best=n_best,
        spans=turn.get("spans", []),
        asr_confidence=asr_conf,
        spoof_prob=spoof_prob,
        audio_available=audio_available,
        identity=conv.get("identity", "UNVERIFIED"),
        critical_span_confidence=calibrated_conf,
        nbest_disagreement=_nbest_disagreement(predict, n_best),
        ambiguous_span_types=turn.get("ambiguous_span_types",
                                      conv.get("ambiguous_span_types", [])),
    )


# ---------------------------------------------------------------------------
# E4
# ---------------------------------------------------------------------------

def evaluate_e4(conversations: list[dict], runner: BaselineRunner) -> dict:
    """2x2 cross-layer matrix over B0-B4."""
    cells = {cell: {b: {"n": 0, "correct": 0, "alerts": 0, "scams": 0}
                    for b in BASELINES} for cell in CELLS}

    for conv in conversations:
        audio_kind = conv.get("audio_kind", "genuine")
        audio_cell = "Synthetic" if audio_kind == "synthetic" else "Genuine"
        fraud_cell = "Scam" if conv["is_scam"] else "Legitimate"
        cell = (audio_cell, fraud_cell)

        w = build_conversation_window(conv, runner.predict, runner.calibrator,
                                      runner.policy, runner.conf_threshold)
        results = runner.run(w)
        for b, res in results.items():
            entry = cells[cell][b]
            entry["n"] += 1
            if bool(res.is_scam) == bool(conv["is_scam"]):
                entry["correct"] += 1
            if res.is_scam:
                entry["alerts"] += 1
            if conv["is_scam"]:
                entry["scams"] += 1

    # summarise per cell per baseline
    out: dict = {}
    for cell in CELLS:
        key = f"{cell[0]}/{cell[1]}"
        out[key] = {}
        for b in BASELINES:
            e = cells[cell][b]
            acc = e["correct"] / e["n"] if e["n"] else 0.0
            recall = e["alerts"] / e["scams"] if e["scams"] else 1.0
            out[key][b] = {
                "n": e["n"],
                "accuracy": round(acc, 4),
                "scam_recall": round(recall, 4),
            }
    return out


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------

def _streaming_decisions(conv: dict, runner: BaselineRunner) -> dict[str, dict]:
    """Replay turns; for each baseline record alert + first-warning time."""
    t_harm = conv.get("t_harm")
    n_spans = sum(len(t.get("spans", [])) for t in conv["turns"])
    n_spans += len(conv.get("spans", []))

    info: dict[str, dict] = {}
    for b in BASELINES:
        info[b] = {"alerted": False, "t_warning": None, "lead_time": None}

    for turn in conv["turns"]:
        t_end = float(turn.get("t_end", turn.get("t_start", 0.0)))
        w = build_turn_window(conv, turn, runner.predict, runner.calibrator,
                              runner.policy, runner.conf_threshold)
        results = runner.run(w)
        for b, res in results.items():
            if bool(res.is_scam) and not info[b]["alerted"]:
                info[b]["alerted"] = True
                info[b]["t_warning"] = t_end
                if t_harm is not None and t_end <= float(t_harm):
                    info[b]["lead_time"] = float(t_harm) - t_end

    for b in BASELINES:
        info[b]["n_critical_spans"] = n_spans
    return info


def evaluate_e5(conversations: list[dict], runner: BaselineRunner,
                n_boot: int, seed: int) -> dict:
    """Streaming timing metrics + clustered bootstrap CIs."""
    records_by_baseline: dict[str, list[dict]] = {b: [] for b in BASELINES}
    b0_by_conv: dict[str, bool] = {}

    for conv in conversations:
        conv_id = conv["id"]
        speaker_pair = conv.get("speaker_pair", conv_id)
        duration = float(conv.get("duration_sec", 0.0))
        t_harm = conv.get("t_harm")
        info = _streaming_decisions(conv, runner)
        b0_by_conv[conv_id] = info["B0"]["alerted"]

        for b in BASELINES:
            records_by_baseline[b].append({
                "conversation_id": conv_id,
                "speaker_pair": speaker_pair,
                "baseline": b,
                "is_scam": bool(conv["is_scam"]),
                "duration_sec": duration,
                "t_harm": t_harm,
                "alerted": bool(info[b]["alerted"]),
                "t_warning": info[b]["t_warning"],
                "lead_time": info[b]["lead_time"],
                "b0_alerted": bool(info["B0"]["alerted"]),
                "n_critical_spans": info[b]["n_critical_spans"],
            })

    # base aggregates + bootstrap CIs
    out: dict = {"baselines": {}, "ci_method": "clustered_bootstrap"}
    for b in BASELINES:
        records = records_by_baseline[b]
        agg = aggregate_baseline(records, b)

        # metric functions for bootstrap (cluster by conversation_id)
        def _recall(recs):
            scams = [r for r in recs if r["is_scam"]]
            return (sum(1 for r in scams if r["alerted"]) / len(scams)
                    if scams else 1.0)

        def _dfr_fp(recs):
            n = len(recs)
            if not n:
                return 0.0
            return sum(1 for r in recs
                       if not r["b0_alerted"] and r["alerted"]) / n

        def _dfr_fn(recs):
            n = len(recs)
            if not n:
                return 0.0
            return sum(1 for r in recs
                       if r["b0_alerted"] and not r["alerted"]) / n

        def _fi(recs):
            legit = [r for r in recs if not r["is_scam"]]
            return false_interruptions_per_100min(
                [bool(r["alerted"]) for r in legit],
                [float(r.get("duration_sec", 0.0)) for r in legit],
            )

        def _lead(recs):
            scams = [r for r in recs if r["is_scam"] and r.get("lead_time") is not None]
            if not scams:
                return 0.0
            return float(np.median([r["lead_time"] for r in scams]))

        ci = {
            "scam_recall": clustered_bootstrap_ci(
                records, _recall, "conversation_id", n_boot, seed),
            "dfr_fp": clustered_bootstrap_ci(
                records, _dfr_fp, "conversation_id", n_boot, seed),
            "dfr_fn": clustered_bootstrap_ci(
                records, _dfr_fn, "conversation_id", n_boot, seed),
            "false_interruptions": clustered_bootstrap_ci(
                records, _fi, "conversation_id", n_boot, seed),
            "lead_time_median": clustered_bootstrap_ci(
                records, _lead, "conversation_id", n_boot, seed),
        }
        # also speaker-pair-clustered CI for scam_recall
        ci["scam_recall_speaker_pair"] = clustered_bootstrap_ci(
            records, _recall, "speaker_pair", n_boot, seed + 1)

        out["baselines"][b] = {**agg, "ci": ci}
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_report(e4: dict, e5: dict, calib: dict) -> list[str]:
    lines = [
        "# E4 & E5 — Decision Engine Evaluation",
        "",
        "## Calibration (dev split)",
        f"- method: `{calib.get('method', 'n/a')}` | fitted: {calib.get('fitted', 'n/a')}",
        f"- ECE before: **{calib.get('ece_before', 'n/a')}**",
        f"- ECE after: **{calib.get('ece_after', 'n/a')}**",
        "",
        "## E4 — 2x2 Cross-Layer Matrix",
        "",
        "| cell | baseline | n | accuracy | scam_recall |",
        "|---|---|---|---|---|",
    ]
    for cell_key, cell in e4.items():
        for b, m in cell.items():
            lines.append(
                f"| {cell_key} | {b} | {m['n']} | {m['accuracy']:.4f} | "
                f"{m['scam_recall']:.4f} |"
            )

    lines += [
        "",
        "## E5 — Streaming Intervention Timing",
        "",
        "| baseline | scam_recall | fp_flip | fn_flip | false_int/100min | "
        "lead_time_median | n_calls | n_spans |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for b, m in e5["baselines"].items():
        lines.append(
            f"| {b} | {m['scam_recall']:.4f} | "
            f"{m['dfr']['fp_flip_rate']:.4f} | "
            f"{m['dfr']['fn_flip_rate']:.4f} | "
            f"{m['false_interruptions_per_100min']:.3f} | "
            f"{m['lead_time']['median_lead_sec']:.1f} | "
            f"{m['n_calls']} | {m['n_critical_spans']} |"
        )

    lines += ["", "### 95% bootstrap CIs (conversation-clustered)", ""]
    for b, m in e5["baselines"].items():
        ci = m["ci"]
        lines.append(f"**{b}**")
        for metric in ("scam_recall", "dfr_fp", "dfr_fn", "false_interruptions",
                       "lead_time_median"):
            c = ci[metric]
            lines.append(
                f"- {metric}: {c['value']:.4f} "
                f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}] "
                f"(n_calls={c['n_records']}, n_spans={c['n_critical_spans']})"
            )
        lines.append("")
    lines.append(
        "_Note: speaker-pair-clustered CIs for scam_recall are in the JSON "
        "results (`scam_recall_speaker_pair`)._"
    )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_markdown(path, lines):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def maybe_log_mlflow(payload, experiment, tracking_uri):
    try:
        import mlflow
        mlflow.set_experiment(experiment)
        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name="e4_e5"):
            for k, v in payload.items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    mlflow.log_param(k, v)
            mlflow.log_dict(payload, "e4_e5_results.json")
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E4/E5 decision-engine evaluation")
    p.add_argument("--input", required=True,
                   help="JSON file of conversations")
    p.add_argument("--calib_dev", default=None,
                   help="JSON file of dev conversations for calibration "
                        "(falls back to split=='dev' in --input)")
    p.add_argument("--output_dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--backend", default="heuristic",
                   choices=["heuristic", "xlmr"])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--calib_method", default="temperature",
                   choices=["temperature", "platt", "identity"])
    p.add_argument("--conf_threshold", type=float, default=0.6)
    p.add_argument("--n_boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mlflow_tracking_uri",
                   default=os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
    args = p.parse_args(argv)

    conversations = load_conversations(args.input)
    print(f"[INFO] loaded {len(conversations)} conversations", flush=True)

    predict = get_classifier(args.backend, threshold=args.threshold).predict

    # dev split for calibration
    dev_convs = []
    if args.calib_dev:
        dev_convs = load_conversations(args.calib_dev)
    else:
        dev_convs = [c for c in conversations if c.get("split") == "dev"]
    print(f"[INFO] calibration dev conversations: {len(dev_convs)}", flush=True)

    calibrator, calib_info = fit_calibrator(dev_convs, predict, args.calib_method)
    calib_info = {"method": args.calib_method, **calib_info}
    print(f"[INFO] calibration: ECE before={calib_info.get('ece_before')} "
          f"after={calib_info.get('ece_after')}", flush=True)

    policy = PolicyEngine(uncertainty_threshold=args.conf_threshold)
    runner = BaselineRunner(
        predict=predict, calibrator=calibrator, policy=policy,
        conf_threshold=args.conf_threshold,
    )

    e4 = evaluate_e4(conversations, runner)
    e5 = evaluate_e5(conversations, runner, args.n_boot, args.seed)

    results = {
        "backend": args.backend,
        "threshold": args.threshold,
        "calibration": calib_info,
        "e4": e4,
        "e5": e5,
    }

    out_dir = Path(args.output_dir)
    json_path = out_dir / "e4_e5_results.json"
    report_path = out_dir / "e4_e5_report.md"
    write_json(json_path, results)
    write_markdown(report_path, build_report(e4, e5, calib_info))
    print(f"[INFO] wrote {json_path}", flush=True)
    print(f"[INFO] wrote {report_path}", flush=True)

    if maybe_log_mlflow(results, "voiceguard_e4_e5", args.mlflow_tracking_uri):
        print("[INFO] logged to MLflow", flush=True)
    else:
        print("[WARN] MLflow unavailable - logging skipped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
