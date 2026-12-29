#!/usr/bin/env python3
"""
Metric computation for VoiceGuard audio-authenticity experiments (E0/E1).

A "score" is a spoof probability: higher = more likely spoof.
- Genuine FPR: fraction of bona fide calls scored above a threshold
  (i.e., falsely flagged as spoof).
- Spoof Recall: fraction of spoof calls scored above a threshold
  (i.e., correctly detected).
- EER: the threshold where Genuine FPR equals 1 - Spoof Recall (the
  false-non-detection rate), computed via the standard sorted-score sweep.

All functions are pure and unit-testable without torch or recordings.
"""

from __future__ import annotations

import numpy as np

ATTACK_TYPES = ["tts_clone", "offline_vc", "live_vc"]


def compute_eer(genuine_scores, spoof_scores) -> tuple[float, float]:
    """Return (EER %, EER threshold) from bona fide / spoof score lists.

    The EER threshold is the score where the genuine FPR curve and the
    spoof false-negative rate (1 - recall) cross. Uses the standard
    sweep over sorted unique scores; when the two curves do not cross
    within the data, the closest approach is reported.
    """
    g = np.asarray(genuine_scores, dtype=float).ravel()
    s = np.asarray(spoof_scores, dtype=float).ravel()
    if g.size == 0 or s.size == 0:
        return float("nan"), float("nan")

    thresholds = np.unique(np.concatenate([g, s]))
    # FPR(t) = fraction of genuine >= t (higher scores -> flagged spoof)
    fpr = 1.0 - np.searchsorted(np.sort(g), thresholds, side="left") / g.size
    # FNR(t) = fraction of spoof < t (missed detections)
    fnr = np.searchsorted(np.sort(s), thresholds, side="left") / s.size

    diff = fpr - fnr
    if np.any(diff >= 0) and np.any(diff <= 0):
        idx = np.where(np.diff(np.sign(diff)) != 0)[0]
        i = idx[0]
        # Linear interpolation between adjacent thresholds.
        t1, t2 = thresholds[i], thresholds[i + 1]
        d1, d2 = diff[i], diff[i + 1]
        frac = d1 / (d1 - d2) if d1 != d2 else 0.0
        eer_threshold = t1 + frac * (t2 - t1)
        eer = float(np.interp(eer_threshold, thresholds, fpr))
        return eer * 100.0, float(eer_threshold)

    i = int(np.argmin(np.abs(diff)))
    return float(np.interp(thresholds[i], thresholds, fpr) * 100.0), float(thresholds[i])


def genuine_fpr(genuine_scores, threshold: float) -> float:
    """Fraction of bona fide calls scored >= threshold (false positives)."""
    g = np.asarray(genuine_scores, dtype=float).ravel()
    if g.size == 0:
        return float("nan")
    return float(np.mean(g >= threshold) * 100.0)


def spoof_recall(spoof_scores, threshold: float) -> float:
    """Fraction of spoof calls scored >= threshold (correct detections)."""
    s = np.asarray(spoof_scores, dtype=float).ravel()
    if s.size == 0:
        return float("nan")
    return float(np.mean(s >= threshold) * 100.0)


def evaluate_at_eer(genuine_scores, spoof_scores) -> dict:
    """EER plus Genuine FPR / Spoof Recall evaluated at the EER threshold."""
    eer_pct, threshold = compute_eer(genuine_scores, spoof_scores)
    return {
        "eer_pct": eer_pct,
        "threshold": threshold,
        "genuine_fpr_pct": genuine_fpr(genuine_scores, threshold),
        "spoof_recall_pct": spoof_recall(spoof_scores, threshold),
        "n_genuine": int(len(np.asarray(genuine_scores, dtype=float).ravel())),
        "n_spoof": int(len(np.asarray(spoof_scores, dtype=float).ravel())),
    }


def per_attack_metrics(records: list[dict]) -> dict:
    """Group records into per-attack-type metrics.

    `records`: list of {"audio_type": "genuine"|"tts_clone"|...,
                        "score": float}.
    Returns {"overall": {...}, "tts_clone": {...}, "offline_vc": {...},
             "live_vc": {...}} where each value is evaluate_at_eer() on the
    bona fide set vs that attack type's spoofs (None when absent).
    """
    genuine = [r["score"] for r in records if r["audio_type"] == "genuine"]
    out: dict[str, dict | None] = {}
    out["overall"] = evaluate_at_eer(
        genuine, [r["score"] for r in records if r["audio_type"] != "genuine"]
    )
    for attack in ATTACK_TYPES:
        spoof = [r["score"] for r in records if r["audio_type"] == attack]
        out[attack] = evaluate_at_eer(genuine, spoof) if spoof else None
    return out


def channel_delta(baseline: dict | None, degraded: dict | None) -> dict:
    """Per-attack-type Delta-EER (degraded minus baseline C0), in percentage
    points. Missing attack types map to None."""
    keys = sorted(
        set((baseline or {}).keys()) | set((degraded or {}).keys()),
    )
    out = {}
    for k in keys:
        b = (baseline or {}).get(k)
        d = (degraded or {}).get(k)
        if b is None or d is None:
            out[k] = None
        else:
            out[k] = round(d["eer_pct"] - b["eer_pct"], 4)
    return out
