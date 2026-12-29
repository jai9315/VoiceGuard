#!/usr/bin/env python3
"""
Metrics for Phase 4 E4 (cross-layer matrix) and E5 (streaming timing).

Implements:
- Decision Flip Rate (DFR) split into fp_flip_rate / fn_flip_rate.
- Scam Recall.
- False Interruptions per 100 minutes (on legitimate calls).
- Warning Lead Time (L = t_harm - t_warning): median + % warned before t_harm.
- 95% Confidence Intervals via conversation- and speaker-pair-clustered
  bootstrap resampling, always reporting both call count and critical-span
  count.

Pure NumPy (no torch/GPU required).
"""

from __future__ import annotations

from collections import Counter

import numpy as np


# ---------------------------------------------------------------------------
# Decision Flip Rate / Scam Recall
# ---------------------------------------------------------------------------

def compute_dfr(b0_labels: list[bool], other_labels: list[bool]) -> dict:
    """Decision Flip Rate between B0 and another baseline.

    - fp_flip_rate: B0 legitimate (False) -> baseline scam (True)
    - fn_flip_rate: B0 scam (True) -> baseline legitimate (False)
    """
    n = len(b0_labels)
    if n != len(other_labels):
        raise ValueError("B0 and other label lists must be the same length")
    if n == 0:
        return {"fp_flip_rate": 0.0, "fn_flip_rate": 0.0, "flip_rate": 0.0,
                "n_fp": 0, "n_fn": 0, "n": 0}
    n_fp = sum(1 for a, b in zip(b0_labels, other_labels) if a is False and b is True)
    n_fn = sum(1 for a, b in zip(b0_labels, other_labels) if a is True and b is False)
    return {
        "fp_flip_rate": n_fp / n,
        "fn_flip_rate": n_fn / n,
        "flip_rate": (n_fp + n_fn) / n,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "n": n,
    }


def compute_scam_recall(labels: list[bool]) -> float:
    """Recall of scam detection: alerts among scam calls / total scam calls."""
    scam_indices = [i for i, v in enumerate(labels) if v is True]
    if not scam_indices:
        return 1.0
    return sum(1 for i in scam_indices if labels[i]) / len(scam_indices)


# ---------------------------------------------------------------------------
# False interruptions / lead time
# ---------------------------------------------------------------------------

def false_interruptions_per_100min(
    alerted_legit: list[bool], legit_durations_sec: list[float]
) -> float:
    """False interruptions per 100 minutes on legitimate calls.

    An "interruption" is a fraud alert raised on a legitimate call. Normalise
    by total legitimate call minutes.
    """
    total_sec = float(sum(legit_durations_sec))
    if total_sec <= 0:
        return 0.0
    n_false = sum(1 for a in alerted_legit if a)
    minutes = total_sec / 60.0
    return (n_false / minutes) * 100.0


def warning_lead_time(
    lead_times: list[float], n_scams: int
) -> dict:
    """Warning lead time L = t_harm - t_warning.

    Args:
        lead_times: list of L for scams that were warned before t_harm
            (only non-negative values where a warning fired before harm).
        n_scams: total number of scam calls (for the % warned before harm).

    Returns: {"median_lead_sec", "p95_lead_sec", "warned_before_harm_pct",
              "n_warned", "n_scams"}
    """
    n_warned = len(lead_times)
    if n_scams <= 0:
        return {
            "median_lead_sec": 0.0, "p95_lead_sec": 0.0,
            "warned_before_harm_pct": 0.0, "n_warned": 0, "n_scams": 0,
        }
    arr = np.asarray(lead_times, dtype=float)
    median = float(np.median(arr)) if n_warned else 0.0
    p95 = float(np.percentile(arr, 95)) if n_warned else 0.0
    return {
        "median_lead_sec": median,
        "p95_lead_sec": p95,
        "warned_before_harm_pct": n_warned / n_scams,
        "n_warned": n_warned,
        "n_scams": n_scams,
    }


# ---------------------------------------------------------------------------
# Clustered bootstrap CI
# ---------------------------------------------------------------------------

def clustered_bootstrap_ci(
    records: list[dict],
    metric_fn,
    cluster_key: str,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """95% bootstrap CI for a metric, resampling by cluster.

    Args:
        records: list of per-call dicts; each must have `cluster_key`.
        metric_fn: callable(list_of_records) -> float (the metric).
        cluster_key: field name used to group records into clusters
            (e.g. "conversation_id" or "speaker_pair").
        n_boot: number of bootstrap resamples.
        seed: RNG seed for reproducibility.
        alpha: two-sided alpha (0.05 -> 95% CI).

    Returns: {"value", "ci_low", "ci_high", "n_clusters", "n_records",
              "n_critical_spans"}
    """
    if not records:
        return {
            "value": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "n_clusters": 0, "n_records": 0, "n_critical_spans": 0,
        }
    rng = np.random.default_rng(seed)
    clusters = [r[cluster_key] for r in records]
    unique_clusters = list(dict.fromkeys(clusters))

    base_value = metric_fn(records)
    boot_values = []
    for _ in range(n_boot):
        chosen = rng.choice(len(unique_clusters), size=len(unique_clusters),
                            replace=True)
        sampled = []
        for idx in chosen:
            c = unique_clusters[idx]
            sampled.extend(r for r in records if r[cluster_key] == c)
        boot_values.append(metric_fn(sampled))

    arr = np.asarray(boot_values, dtype=float)
    lo = float(np.percentile(arr, (alpha / 2) * 100))
    hi = float(np.percentile(arr, (1 - alpha / 2) * 100))
    n_spans = int(sum(r.get("n_critical_spans", 0) for r in records))
    return {
        "value": float(base_value),
        "ci_low": lo,
        "ci_high": hi,
        "n_clusters": len(unique_clusters),
        "n_records": len(records),
        "n_critical_spans": n_spans,
    }


# ---------------------------------------------------------------------------
# Per-baseline aggregate (used by runner + bootstrap)
# ---------------------------------------------------------------------------

def aggregate_baseline(records: list[dict], baseline: str) -> dict:
    """Compute all E5 metrics for one baseline over per-call records.

    Each record: {"conversation_id", "speaker_pair", "is_scam",
                  "duration_sec", "t_harm", "alerted": bool,
                  "t_warning": float|None, "lead_time": float|None,
                  "b0_alerted": bool, "n_critical_spans": int}
    """
    calls = [r for r in records if r.get("baseline", baseline) == baseline]

    is_scam_flags = [bool(r["is_scam"]) for r in calls]
    alerted = [bool(r["alerted"]) for r in calls]

    # Scam recall
    scam_calls = [r for r in calls if r["is_scam"]]
    recall = (
        sum(1 for r in scam_calls if r["alerted"]) / len(scam_calls)
        if scam_calls else 1.0
    )

    # DFR vs B0
    b0_flags = [bool(r["b0_alerted"]) for r in calls]
    dfr = compute_dfr(b0_flags, alerted)

    # False interruptions on legitimate calls
    legit = [r for r in calls if not r["is_scam"]]
    fi = false_interruptions_per_100min(
        [bool(r["alerted"]) for r in legit],
        [float(r.get("duration_sec", 0.0)) for r in legit],
    )

    # Lead time
    lead_times = [float(r["lead_time"]) for r in scam_calls
                  if r.get("lead_time") is not None]
    lt = warning_lead_time(lead_times, len(scam_calls))

    return {
        "scam_recall": recall,
        "dfr": dfr,
        "false_interruptions_per_100min": fi,
        "lead_time": lt,
        "n_calls": len(calls),
        "n_scams": len(scam_calls),
        "n_legit": len(legit),
        "n_critical_spans": sum(int(r.get("n_critical_spans", 0)) for r in calls),
    }


def accuracy(labels: list[bool], preds: list[bool]) -> float:
    if not labels:
        return 0.0
    return sum(1 for a, b in zip(labels, preds) if a == b) / len(labels)


def count_spans_by_type(span_lists) -> Counter:
    """Count critical spans by type across a list of span lists."""
    counter: Counter = Counter()
    for spans in span_lists:
        for s in spans:
            st = getattr(s, "span_type", None) or s.get("span_type")
            if st:
                counter[st] += 1
    return counter
