#!/usr/bin/env python3
"""
Benchmark ASR adapters on the VoiceGuard smoke set (clean vs. telephone).

Runs every enabled adapter on audio_clean/ and audio_8khz/ (optionally
audio_mulaw/) and reports, per adapter x condition:
  - WER, overall and split by Telugu-English / Hindi-English
  - Critical-Span Preservation Rate (negation / amount / OTP-payment /
    KYC-bank / remote-access spans surviving intact)
  - Median and P95 latency (ms, wall-clock per utterance)
  - Capability flags: has_calibrated_confidence, has_genuine_nbest

Prints a comparison table to stdout and writes results.json + report.md.

Usage:
    python benchmark_asr.py
    python benchmark_asr.py --adapters ai4bharat-30m,whisper-small
    python benchmark_asr.py --include-mulaw
    python benchmark_asr.py --adapters null      # harness sanity check only

Adapters that are not installed / not configured are skipped with a
reason; the rest still run. Missing audio files are skipped (run
prepare_smoke_audio.py first).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from asr_interface import build_adapters

BASE = Path(__file__).resolve().parent
DEFAULT_CONDITIONS = ["audio_clean", "audio_8khz"]

# --- text normalization -----------------------------------------------------

_EN_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
            "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
            "nineteen": 19}
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
            "seventy": 70, "eighty": 80, "ninety": 90}
_EN_SCALE = {"thousand": 1000, "lakh": 100000, "million": 1000000,
             "crore": 10000000}

_HI_ONES = {"ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "chhe": 6,
            "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11,
            "barah": 12, "terah": 13, "chaudah": 14, "pandrah": 15,
            "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19}
_HI_TENS = {"bees": 20, "tees": 30, "chalees": 40, "pachaas": 50, "saath": 60,
            "sattar": 70, "assi": 80, "nabbe": 90}
_HI_SCALE = {"hazaar": 1000, "lakh": 100000, "crore": 10000000}

_TE_ONES = {"okati": 1, "rendu": 2, "moodu": 3, "nalugu": 4, "aidu": 5,
            "aaru": 6, "edu": 7, "enimi": 8, "thomidi": 9, "padhi": 10,
            "padikondi": 11, "pandrendu": 12, "padamoodu": 13,
            "padnalugu": 14, "padhainu": 15, "padhaaru": 16, "padeedu": 17,
            "padhenimidi": 18, "padthomidi": 19}
_TE_TENS = {"iruvai": 20, "muppa": 30, "nalabai": 40, "yabhai": 50,
            "aruvai": 60, "debhai": 70, "enabhai": 80, "thombhai": 90}
_TE_SCALE = {"veyyi": 1000, "laksha": 100000, "koti": 10000000}


def _numbers_to_digits(tokens: list[str]) -> list[str]:
    """Convert English/Hindi/Telugu number phrases to digits.

    Handles simple amounts ("fifty thousand", "paanch hazaar",
    "aidu veyyi", "one thousand five hundred"). Complex phrases with
    mixed scales are approximated - fine for a smoke gate.
    """
    ones = {**_EN_ONES, **_HI_ONES, **_TE_ONES}
    tens = {**_EN_TENS, **_HI_TENS, **_TE_TENS}
    scale = {**_EN_SCALE, **_HI_SCALE, **_TE_SCALE}
    out: list[str] = []
    total = 0
    current = 0
    in_number = False

    def flush() -> None:
        nonlocal total, current, in_number
        if in_number:
            out.append(str(total + current))
            total = 0
            current = 0
            in_number = False

    for tok in tokens:
        if tok in ones:
            current += ones[tok]
            in_number = True
        elif tok in tens:
            current += tens[tok]
            in_number = True
        elif tok == "hundred":
            current = (current or 1) * 100
            in_number = True
        elif tok in scale:
            total += (current or 1) * scale[tok]
            current = 0
            in_number = True
        else:
            flush()
            out.append(tok)
    flush()
    return out


def normalize(text: str, numbers: bool = False) -> str:
    t = text.lower().replace("₹", " ")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)  # "5,000" -> "5000"
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    tokens = t.split()
    if numbers:
        tokens = _numbers_to_digits(tokens)
    return " ".join(tokens)


# --- metrics ----------------------------------------------------------------

def wer(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein error rate on normalized text."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def span_preservation(prompt: dict, transcript: str) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Return (preserved, total, {span_type: (preserved, total)})."""
    norm_hyp = f" {normalize(transcript, numbers=True)} "
    preserved = total = 0
    by_type: dict[str, tuple[int, int]] = {}
    for span in prompt.get("critical_spans", []):
        norm_span = normalize(span["text"], numbers=True)
        total += 1
        hit = f" {norm_span} " in norm_hyp
        preserved += int(hit)
        p, t = by_type.get(span["type"], (0, 0))
        by_type[span["type"]] = (p + int(hit), t + 1)
    return preserved, total, by_type


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[k]


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


# --- benchmark --------------------------------------------------------------

def run_benchmark(args) -> dict:
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.include_mulaw and "audio_mulaw" not in conditions:
        conditions.append("audio_mulaw")

    results: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompts_file": str(args.prompts),
        "n_prompts": len(prompts),
        "n_te_en": sum(1 for p in prompts if p.get("language") == "te-en"),
        "n_hi_en": sum(1 for p in prompts if p.get("language") == "hi-en"),
        "conditions": conditions,
        "adapters": {},
        "skipped_adapters": {},
    }

    for key, adapter in build_adapters(args.adapters):
        available, reason = adapter.is_available()
        if not available:
            print(f"SKIP  {key}: {reason}")
            results["skipped_adapters"][key] = reason
            continue

        print(f"RUN   {key}")
        adapter_block: dict = {
            "name": adapter.name,
            "supports_streaming": adapter.supports_streaming,
            "has_calibrated_confidence": adapter.has_calibrated_confidence,
            "has_genuine_nbest": adapter.has_genuine_nbest,
            "indic_native": adapter.indic_native,
            "baseline": adapter.baseline,
            "conditions": {},
        }
        for cond in conditions:
            audio_dir = BASE / cond
            if not audio_dir.exists():
                print(f"      {cond}: directory not found - run prepare_smoke_audio.py first")
            utterances = []
            latencies: list[float] = []
            wers: list[float] = []
            wers_by_lang: dict[str, list[float]] = {"te-en": [], "hi-en": []}
            spans_p = spans_t = 0
            spans_by_type: dict[str, tuple[int, int]] = {}
            n_missing = n_errors = 0

            for prompt in prompts:
                wav = audio_dir / f"{prompt['id']}.wav"
                if not wav.exists():
                    n_missing += 1
                    continue
                t0 = time.perf_counter()
                try:
                    res = adapter.transcribe(wav, prompt.get("language", ""))
                    error = None
                except Exception as exc:  # one bad file must not kill the run
                    res = None
                    error = f"{type(exc).__name__}: {exc}"
                latency_ms = (time.perf_counter() - t0) * 1000.0

                if res is None:
                    n_errors += 1
                    utterances.append({
                        "id": prompt["id"], "language": prompt.get("language"),
                        "transcript": None, "wer": None, "spans_preserved": None,
                        "spans_total": len(prompt.get("critical_spans", [])),
                        "latency_ms": round(latency_ms, 1), "error": error,
                        "token_confidences": None, "n_best_hypotheses": None,
                    })
                    continue

                w = wer(prompt["text"], res.transcript)
                p_count, t_count, by_type = span_preservation(prompt, res.transcript)
                latencies.append(latency_ms)
                wers.append(w)
                lang = prompt.get("language")
                if lang in wers_by_lang:
                    wers_by_lang[lang].append(w)
                spans_p += p_count
                spans_t += t_count
                for stype, (pp, tt) in by_type.items():
                    op, ot = spans_by_type.get(stype, (0, 0))
                    spans_by_type[stype] = (op + pp, ot + tt)

                mean_conf = (round(statistics.fmean(res.token_confidences), 4)
                             if res.token_confidences else None)
                utterances.append({
                    "id": prompt["id"], "language": lang,
                    "transcript": res.transcript,
                    "wer": round(w, 4),
                    "spans_preserved": p_count, "spans_total": t_count,
                    "latency_ms": round(latency_ms, 1),
                    "error": None,
                    "token_confidences": res.token_confidences,
                    "mean_token_confidence": mean_conf,
                    "n_best_hypotheses": res.n_best_hypotheses,
                })

            adapter_block["conditions"][cond] = {
                "n_utterances": len(utterances),
                "n_missing_audio": n_missing,
                "n_errors": n_errors,
                "wer": _mean(wers),
                "wer_by_language": {k: _mean(v) for k, v in wers_by_lang.items()},
                "span_preservation_rate": round(spans_p / spans_t, 4) if spans_t else None,
                "span_preservation_by_type": {
                    k: round(p / t, 4) for k, (p, t) in sorted(spans_by_type.items())
                },
                "latency_median_ms": round(statistics.median(latencies), 1) if latencies else None,
                "latency_p95_ms": round(percentile(latencies, 95), 1) if latencies else None,
                "utterances": utterances,
            }
            if n_missing:
                print(f"      {cond}: {n_missing} audio file(s) missing - skipped")
        results["adapters"][key] = adapter_block

    return results


# --- output -----------------------------------------------------------------

def _fmt(x, nd: int = 3) -> str:
    return f"{x:.{nd}f}" if x is not None else "n/a"


def _yn(b: bool) -> str:
    return "yes" if b else "no"


def print_table(results: dict) -> None:
    print("\n" + "=" * 100)
    print("VoiceGuard ASR gate - comparison (WER lower is better; span% higher is better)")
    print("=" * 100)
    header = (f"{'Adapter':<26}{'Condition':<14}{'WER':>7}{'te-WER':>8}"
              f"{'hi-WER':>8}{'Span%':>7}{'Med(ms)':>9}{'P95(ms)':>9}")
    print(header)
    print("-" * len(header))
    for key, ad in results["adapters"].items():
        for cond, c in ad["conditions"].items():
            span = (f"{c['span_preservation_rate'] * 100:.0f}%"
                    if c["span_preservation_rate"] is not None else "n/a")
            print(f"{key:<26}{cond:<14}{_fmt(c['wer']):>7}"
                  f"{_fmt(c['wer_by_language'].get('te-en')):>8}"
                  f"{_fmt(c['wer_by_language'].get('hi-en')):>8}{span:>7}"
                  f"{_fmt(c['latency_median_ms'], 0):>9}{_fmt(c['latency_p95_ms'], 0):>9}")
    print("-" * len(header))
    header2 = f"{'Adapter':<26}{'Stream':>8}{'CalConf':>9}{'NBest':>7}{'Indic':>7}{'Baseline':>10}"
    print(header2)
    for key, ad in results["adapters"].items():
        print(f"{key:<26}{_yn(ad['supports_streaming']):>8}"
              f"{_yn(ad['has_calibrated_confidence']):>9}{_yn(ad['has_genuine_nbest']):>7}"
              f"{_yn(ad['indic_native']):>7}{_yn(ad['baseline']):>10}")
    if results["skipped_adapters"]:
        print("\nSkipped adapters:")
        for key, reason in results["skipped_adapters"].items():
            print(f"  {key}: {reason}")
    print("=" * 100)


def write_report(results: dict, path: Path) -> None:
    lines: list[str] = []
    lines.append("# VoiceGuard ASR Gate — Benchmark Report")
    lines.append("")
    lines.append(f"Generated: {results['generated_at']} · Prompts: {results['n_prompts']} "
                 f"({results['n_te_en']} te-en, {results['n_hi_en']} hi-en) · "
                 f"Conditions: {', '.join(results['conditions'])}")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Adapter | Condition | WER | WER (te-en) | WER (hi-en) | "
                 "Span preservation | Median latency (ms) | P95 latency (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key, ad in results["adapters"].items():
        for cond, c in ad["conditions"].items():
            span = (f"{c['span_preservation_rate'] * 100:.1f}%"
                    if c["span_preservation_rate"] is not None else "n/a")
            lines.append(f"| {key} | {cond} | {_fmt(c['wer'])} | "
                         f"{_fmt(c['wer_by_language'].get('te-en'))} | "
                         f"{_fmt(c['wer_by_language'].get('hi-en'))} | {span} | "
                         f"{_fmt(c['latency_median_ms'], 0)} | {_fmt(c['latency_p95_ms'], 0)} |")
    lines.append("")
    lines.append("## Capability flags")
    lines.append("")
    lines.append("| Adapter | Streaming | Calibrated confidence | Genuine N-best | "
                 "Indic-native | Baseline |")
    lines.append("|---|---|---|---|---|---|")
    for key, ad in results["adapters"].items():
        lines.append(f"| {key} | {_yn(ad['supports_streaming'])} | "
                     f"{_yn(ad['has_calibrated_confidence'])} | {_yn(ad['has_genuine_nbest'])} | "
                     f"{_yn(ad['indic_native'])} | {_yn(ad['baseline'])} |")
    lines.append("")
    lines.append("## Uncertainty signals observed")
    lines.append("")
    for key, ad in results["adapters"].items():
        confs: list[float] = []
        nbest = 0
        for c in ad["conditions"].values():
            for u in c["utterances"]:
                if u.get("mean_token_confidence") is not None:
                    confs.append(u["mean_token_confidence"])
                if u.get("n_best_hypotheses"):
                    nbest += 1
        conf_str = (f"mean token confidence {statistics.fmean(confs):.3f} "
                    f"over {len(confs)} utterance(s)") if confs else "no token confidences returned"
        lines.append(f"- **{key}**: {conf_str}; N-best hypotheses on {nbest} utterance(s).")
    lines.append("")
    if results["skipped_adapters"]:
        lines.append("## Skipped adapters")
        lines.append("")
        for key, reason in results["skipped_adapters"].items():
            lines.append(f"- **{key}**: {reason}")
        lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append("- WER: word-level Levenshtein on lowercased, punctuation-stripped text; "
                 "reported as the mean of per-utterance WER.")
    lines.append("- Critical-Span Preservation Rate: fraction of tagged spans (negation, "
                 "amount, OTP/payment, KYC/bank, remote-access) found in the transcript "
                 "after number-word normalization (e.g. 'five thousand' / 'paanch hazaar' / "
                 "'₹5,000' all match).")
    lines.append("- Latency: wall-clock time per utterance (includes model inference; "
                 "streaming adapters include network round-trip).")
    lines.append("- Per-utterance transcripts, token confidences and errors are in results.json.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ASR adapters on the smoke set.")
    parser.add_argument("--adapters", default=None,
                        help="comma-separated adapter keys (default: all)")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                        help="comma-separated audio dirs (default: audio_clean,audio_8khz)")
    parser.add_argument("--include-mulaw", action="store_true",
                        help="also evaluate audio_mulaw/ if present")
    parser.add_argument("--prompts", type=Path, default=BASE / "smoke_prompts.json")
    parser.add_argument("--results", type=Path, default=BASE / "results.json")
    parser.add_argument("--report", type=Path, default=BASE / "report.md")
    args = parser.parse_args()

    if not args.prompts.exists():
        print(f"ERROR: prompts file not found: {args.prompts}", file=sys.stderr)
        return 2

    try:
        results = run_benchmark(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print_table(results)
    args.results.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    write_report(results, args.report)
    print(f"\nWrote {args.results} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
