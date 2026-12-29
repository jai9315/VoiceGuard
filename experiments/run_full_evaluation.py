#!/usr/bin/env python3
"""
VoiceGuard — full research-evaluation orchestrator (Phase 6).

Runs the complete evaluation pipeline on annotated data in strict order:

  1. validate_annotations.py  — schema + leakage audit (ABORT on leakage)
  2. E0  run_e0_domain_validation.py    — AASIST clean domain (C0)
  3. E1  run_e1_channel_degradation.py  — channel degradation (C0–C5)
  4. E2  run_e2_error_propagation.py   — ASR error propagation
  5. E3  run_e3_language_breakdown.py  — te-en vs hi-en breakdown
  6. E4/E5 run_e4_e5_evaluation.py     — 2×2 matrix, B0–B4, lead time, CIs

All outputs are aggregated into experiments/FINAL_EVALUATION_REPORT.md,
reporting call counts alongside critical-span counts and explicitly flagging
any skipped experiments (e.g. E0/E1 when torch is absent, or B3 when the ASR
backend provides no genuine N-best).

Usage:
    python experiments/run_full_evaluation.py
    python experiments/run_full_evaluation.py \\
        --annotations-dir data/annotations \\
        --e2-input data/e2_samples.json \\
        --e3-input data/e3_samples.json \\
        --e4e5-input data/conversations.json \\
        --calib-dev data/dev_conversations.json \\
        --backend heuristic --device cuda --n-boot 200
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Step definitions
# --------------------------------------------------------------------------- #

def _runner(name: str) -> Path:
    return EXP_DIR / name


def _ann_default() -> Path:
    return REPO_ROOT / "data" / "annotations"


def build_steps(args) -> list[dict]:
    """Build the ordered list of pipeline steps from CLI args."""
    steps = []

    # 1. Annotation validation (always runs; aborts the pipeline on failure).
    steps.append({
        "id": "validate",
        "label": "Annotation validation & leakage audit",
        "cmd": [sys.executable, str(REPO_ROOT / "data" / "annotations"
                                    / "validate_annotations.py"),
                "--annotations-dir", str(args.annotations_dir)],
        "result_json": None,
        "abort_on_fail": True,
    })

    # 2. E0 — clean domain (accepts --no-mlflow)
    steps.append({
        "id": "e0",
        "label": "E0 — AASIST clean domain validation (C0)",
        "cmd": [sys.executable, str(_runner("e0_e1_audio/run_e0_domain_validation.py")),
                "--annotations-dir", str(args.annotations_dir),
                "--device", args.device] + (["--no-mlflow"] if args.no_mlflow else []),
        "result_json": EXP_DIR / "e0_e1_audio" / "e0_results.json",
        "abort_on_fail": False,
        "requires_annotations": str(args.annotations_dir),
    })

    # 3. E1 — channel degradation (no --no-mlflow flag)
    steps.append({
        "id": "e1",
        "label": "E1 — AASIST channel degradation (C0–C5)",
        "cmd": [sys.executable, str(_runner("e0_e1_audio/run_e1_channel_degradation.py")),
                "--annotations-dir", str(args.annotations_dir),
                "--device", args.device],
        "result_json": EXP_DIR / "e0_e1_audio" / "e1_results.json",
        "abort_on_fail": False,
        "requires_annotations": str(args.annotations_dir),
    })

    # 4. E2 — ASR error propagation
    steps.append({
        "id": "e2",
        "label": "E2 — ASR error propagation",
        "cmd": [sys.executable, str(_runner("e2_e3_asr_fraud/run_e2_error_propagation.py")),
                "--input", str(args.e2_input),
                "--output_dir", str(EXP_DIR / "e2_e3_asr_fraud"),
                "--backend", args.backend, "--threshold", str(args.threshold)]
                + (["--mlflow_tracking_uri", args.mlflow_uri] if not args.no_mlflow else []),
        "result_json": EXP_DIR / "e2_e3_asr_fraud" / "e2_results.json",
        "abort_on_fail": False,
        "requires_input": str(args.e2_input),
    })

    # 5. E3 — language breakdown
    steps.append({
        "id": "e3",
        "label": "E3 — te-en vs hi-en language breakdown",
        "cmd": [sys.executable, str(_runner("e2_e3_asr_fraud/run_e3_language_breakdown.py")),
                "--input", str(args.e3_input),
                "--output_dir", str(EXP_DIR / "e2_e3_asr_fraud"),
                "--backend", args.backend, "--threshold", str(args.threshold)]
                + (["--mlflow_tracking_uri", args.mlflow_uri] if not args.no_mlflow else []),
        "result_json": EXP_DIR / "e2_e3_asr_fraud" / "e3_results.json",
        "abort_on_fail": False,
        "requires_input": str(args.e3_input),
    })

    # 6. E4/E5 — decision engine
    cmd = [sys.executable, str(_runner("e4_e5_policy/run_e4_e5_evaluation.py")),
           "--input", str(args.e4e5_input),
           "--output_dir", str(EXP_DIR / "e4_e5_policy"),
           "--backend", args.backend, "--threshold", str(args.threshold),
           "--n_boot", str(args.n_boot), "--seed", str(args.seed)]
    if args.calib_dev:
        cmd += ["--calib_dev", str(args.calib_dev)]
    if args.conf_threshold is not None:
        cmd += ["--conf_threshold", str(args.conf_threshold)]
    if not args.no_mlflow:
        cmd += ["--mlflow_tracking_uri", args.mlflow_uri]
    steps.append({
        "id": "e4_e5",
        "label": "E4/E5 — 2×2 matrix, B0–B4 baselines, lead time, CIs",
        "cmd": cmd,
        "result_json": EXP_DIR / "e4_e5_policy" / "e4_e5_results.json",
        "abort_on_fail": False,
        "requires_input": str(args.e4e5_input),
    })

    return steps


# --------------------------------------------------------------------------- #
# Execution helpers
# --------------------------------------------------------------------------- #

def run_step(step: dict) -> dict:
    """Run one step; return a result dict with status + metrics."""
    result = {
        "id": step["id"],
        "label": step["label"],
        "status": "SKIP",
        "reason": "",
        "returncode": None,
        "calls": None,
        "spans": None,
        "notes": [],
    }

    # Prerequisite: required input file must exist.
    if step.get("requires_input") and not Path(step["requires_input"]).exists():
        result["reason"] = f"missing input data: {step['requires_input']}"
        return result

    # Prerequisite: annotations dir must contain annotated JSON files.
    if step.get("requires_annotations"):
        ann_dir = Path(step["requires_annotations"])
        ann_files = [p for p in ann_dir.glob("*.json") if p.name != "schema.json"]
        if not ann_files:
            result["reason"] = f"no annotated data in {ann_dir}"
            return result

    print(f"\n▶ {step['label']}")
    print(f"  $ {' '.join(step['cmd'])}")
    try:
        proc = subprocess.run(
            step["cmd"], cwd=str(REPO_ROOT), capture_output=True, text=True,
            timeout=3600,
        )
    except FileNotFoundError as exc:
        result["status"] = "FAIL"
        result["reason"] = f"command not found: {exc}"
        return result
    except subprocess.TimeoutExpired:
        result["status"] = "FAIL"
        result["reason"] = "timeout (>3600s)"
        return result

    result["returncode"] = proc.returncode
    # Surface the tail of output.
    tail = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    for ln in tail.splitlines()[-8:]:
        if ln.strip():
            print(f"  | {ln.strip()}")

    # Determine status from exit code + result JSON (skip vs fail).
    rj = step.get("result_json")
    skipped = False
    if rj and Path(rj).exists():
        try:
            data = json.loads(Path(rj).read_text(encoding="utf-8"))
            status_field = data.get("status")
            if status_field in ("skipped_model_unavailable", "skipped"):
                skipped = True
                result["reason"] = f"runner reported: {status_field}"
            # Extract metrics.
            m = extract_metrics(step["id"], data)
            result["calls"] = m.get("calls")
            result["spans"] = m.get("spans")
            result["notes"].extend(m.get("notes", []))
        except (json.JSONDecodeError, OSError) as exc:
            result["notes"].append(f"could not parse {rj.name}: {exc}")

    if skipped:
        result["status"] = "SKIP"
    elif proc.returncode == 0:
        result["status"] = "PASS"
    else:
        result["status"] = "FAIL"
        if not result["reason"]:
            result["reason"] = f"runner exited {proc.returncode}"
    return result


def extract_metrics(step_id: str, data: dict) -> dict:
    """Pull call counts + critical-span counts (+ notes) from a result JSON."""
    out = {"calls": None, "spans": None, "notes": []}

    if step_id in ("e0", "e1"):
        out["calls"] = data.get("n_scored") or data.get("n_annotations")
        out["spans"] = 0  # audio-only experiments: no critical spans

    elif step_id in ("e2", "e3"):
        out["calls"] = data.get("n_samples")
        cser = data.get("cser") or {}
        out["spans"] = cser.get("total_spans")

    elif step_id == "e4_e5":
        e4 = data.get("e4") or {}
        e5 = data.get("e5") or {}
        total_calls = sum(
            m.get("n", 0) for cell in e4.values() for m in cell.values()
        ) if e4 else None
        out["calls"] = total_calls
        baselines = e5.get("baselines") or {}
        out["spans"] = sum(b.get("n_critical_spans", 0) for b in baselines.values())
        # Flag B3 if it is absent or skipped (no genuine N-best).
        b3 = baselines.get("B3")
        if b3 is None:
            out["notes"].append(
                "B3 skipped: ASR backend provides no genuine N-best hypotheses "
                "(B3 requires N-best consensus; not fabricated)"
            )
        elif b3.get("skipped"):
            out["notes"].append("B3 skipped for all conversations (no N-best)")

    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def write_report(results: list[dict], args, aborted_at: str | None) -> Path:
    path = EXP_DIR / "FINAL_EVALUATION_REPORT.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    torch_ok = importlib.util.find_spec("torch") is not None

    lines: list[str] = []
    lines.append("# VoiceGuard — Final Evaluation Report")
    lines.append("")
    lines.append(f"- **Generated:** {now}")
    lines.append(f"- **Backend:** `{args.backend}` · threshold `{args.threshold}` · "
                 f"device `{args.device}`")
    lines.append(f"- **Bootstrap:** n={args.n_boot}, seed={args.seed}, "
                 f"conf_threshold={args.conf_threshold}")
    lines.append(f"- **torch available:** {torch_ok}")
    lines.append(f"- **MLflow:** {'disabled' if args.no_mlflow else args.mlflow_uri}")
    if aborted_at:
        lines.append(f"- **⚠ PIPELINE ABORTED** at: {aborted_at}")
    lines.append("")

    # Summary table.
    lines.append("## Summary")
    lines.append("")
    lines.append("| # | Experiment | Status | Calls | Critical spans | Notes |")
    lines.append("|---|------------|:------:|------:|----------------:|-------|")
    for i, r in enumerate(results, 1):
        calls = r["calls"] if r["calls"] is not None else "—"
        spans = r["spans"] if r["spans"] is not None else "—"
        notes = "; ".join(r["notes"]) if r["notes"] else (r["reason"] or "")
        notes = (notes or "—").replace("|", "\\|")
        lines.append(
            f"| {i} | {r['label']} | **{r['status']}** | {calls} | {spans} | {notes} |"
        )
    lines.append("")

    # Detailed sections.
    lines.append("## Detailed Results")
    lines.append("")
    for r in results:
        lines.append(f"### {r['label']}")
        lines.append("")
        lines.append(f"- **Status:** {r['status']}")
        if r["reason"]:
            lines.append(f"- **Reason:** {r['reason']}")
        if r["returncode"] is not None:
            lines.append(f"- **Runner exit code:** {r['returncode']}")
        if r["calls"] is not None:
            lines.append(f"- **Calls / samples:** {r['calls']}")
        if r["spans"] is not None:
            lines.append(f"- **Critical spans:** {r['spans']}")
        for note in r["notes"]:
            lines.append(f"- **Note:** {note}")
        lines.append("")

    # Skipped experiments section.
    skipped = [r for r in results if r["status"] == "SKIP"]
    lines.append("## Skipped Experiments")
    lines.append("")
    if not skipped:
        lines.append("None — all experiments ran.")
    else:
        lines.append("The following experiments were skipped (prerequisites not met "
                     "in this environment). They will run on a full GPU + data setup:")
        lines.append("")
        for r in skipped:
            lines.append(f"- **{r['label']}** — {r['reason'] or 'no reason recorded'}")
        lines.append("")
        lines.append("**B3 baseline note:** B3 (Genuine N-best consensus) is skipped "
                     "whenever the selected ASR backend does not provide genuine "
                     "N-best hypotheses. It is never fabricated — a missing N-best "
                     "yields a graceful skip, not a fabricated consensus.")
    lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```bash")
    lines.append("python experiments/run_full_evaluation.py \\")
    lines.append(f"    --annotations-dir {args.annotations_dir} \\")
    lines.append(f"    --e2-input {args.e2_input} \\")
    lines.append(f"    --e3-input {args.e3_input} \\")
    lines.append(f"    --e4e5-input {args.e4e5_input} \\")
    lines.append(f"    --backend {args.backend} --device {args.device} --n-boot {args.n_boot}")
    lines.append("```")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceGuard full evaluation pipeline.")
    parser.add_argument("--annotations-dir", type=Path, default=_ann_default())
    parser.add_argument("--e2-input", type=Path,
                        default=REPO_ROOT / "data" / "e2_samples.json")
    parser.add_argument("--e3-input", type=Path,
                        default=REPO_ROOT / "data" / "e3_samples.json")
    parser.add_argument("--e4e5-input", type=Path,
                        default=REPO_ROOT / "data" / "conversations.json")
    parser.add_argument("--calib-dev", type=Path, default=None)
    parser.add_argument("--backend", default="heuristic",
                        choices=["heuristic", "xlmr"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--conf-threshold", type=float, default=None)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mlflow-uri", default="mlruns")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    steps = build_steps(args)
    results: list[dict] = []
    aborted_at: str | None = None

    print("VoiceGuard — full evaluation pipeline")
    print(f"  repo root : {REPO_ROOT}")
    print(f"  backend   : {args.backend} | device {args.device} | torch "
          f"{'yes' if importlib.util.find_spec('torch') else 'NO'}")

    for step in steps:
        res = run_step(step)
        results.append(res)
        if res["status"] == "FAIL" and step.get("abort_on_fail"):
            aborted_at = res["label"]
            print(f"\n✖ ABORTING: {aborted_at} reported a failure.")
            break

    report = write_report(results, args, aborted_at)

    # Console summary.
    print("\n" + "=" * 78)
    print("Evaluation pipeline — summary")
    print("=" * 78)
    for r in results:
        print(f"  [{r['status']:4}] {r['label']}")
    print("=" * 78)
    print(f"Report written to: {report}")

    # Exit non-zero if validation failed or pipeline aborted.
    validate = results[0] if results else None
    if validate and validate["status"] == "FAIL":
        return 1
    if aborted_at:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
