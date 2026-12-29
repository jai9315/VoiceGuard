#!/usr/bin/env python3
"""
Evaluation metrics for Phase 3B (ASR error propagation / fraud-intent).

Implements:
- standard WER (Word Error Rate) between a reference and a hypothesis,
  with optional whitespace normalization.
- Critical-Span Error Rate (CSER): how often a critical span is present in
  the reference transcript but missing or mangled in the ASR hypothesis.
  Reported overall and per span type.
- Decision Flip Rate (DFR): comparing the B0 (human reference) vs B1 (ASR
  transcript) decision through the *exact same* classifier. Split into
    fp_flip_rate  - legitimate -> scam (false positive flip)
    fn_flip_rate  - scam -> legitimate (false negative flip)

Pure Python (no torch/numpy required) for unit-testability.
"""

from __future__ import annotations

from collections import Counter


# ---------------------------------------------------------------------------
# Word Error Rate
# ---------------------------------------------------------------------------

def _normalize(text: str) -> list[str]:
    return text.strip().lower().split()


def _min_edit_distance(a: list[str], b: list[str]) -> int:
    """Levenshtein distance between two token lists (O(m*n), DP)."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Standard WER: edits / len(reference tokens). 0.0 if reference empty."""
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0
    return _min_edit_distance(ref, hyp) / len(ref)


def compute_avg_wer(pairs: list[tuple[str, str]]) -> float:
    """Mean WER over (reference, hypothesis) pairs."""
    if not pairs:
        return 0.0
    return sum(compute_wer(r, h) for r, h in pairs) / len(pairs)


# ---------------------------------------------------------------------------
# Critical-Span Error Rate (CSER)
# ---------------------------------------------------------------------------

def _char_overlap(needle: str, haystack: str, overlap_frac: float = 0.6) -> bool:
    """True if at least `overlap_frac` of the needle's chars appear in the
    haystack as a contiguous-ish substring (fuzzy containment)."""
    if not needle:
        return False
    needle_l = needle.lower()
    hay_l = haystack.lower()
    if needle_l in hay_l:
        return True
    # token overlap: >= overlap_frac of the needle's tokens present
    toks = _normalize(needle)
    if not toks:
        return False
    present = sum(1 for t in toks if t in hay_l)
    return present / len(toks) >= overlap_frac


def compute_cser(
    reference_spans: list[dict],
    hypothesis_text: str,
    span_types: list[str] | None = None,
) -> dict:
    """Critical-Span Error Rate.

    A reference span is "correct" if its text (or a fuzzy overlap) is
    present in the hypothesis text. CSER = fraction of reference spans
    that are MISSING from the hypothesis.

    Args:
        reference_spans: list of span dicts with {"span_type", "text"}.
        hypothesis_text: the ASR transcript.
        span_types: optional subset to restrict to.

    Returns:
        {"overall": float, "by_type": {span_type: rate}, "total": int,
         "matched": int}
    """
    if span_types is not None:
        reference_spans = [
            s for s in reference_spans if s.get("span_type") in span_types
        ]
    total = len(reference_spans)
    if total == 0:
        return {"overall": 0.0, "by_type": {}, "total": 0, "matched": 0}

    by_type_counts: dict[str, Counter] = {}
    for span in reference_spans:
        st = span.get("span_type", "UNKNOWN")
        by_type_counts.setdefault(st, Counter())
        if _char_overlap(span.get("text", ""), hypothesis_text):
            by_type_counts[st]["matched"] += 1
        else:
            by_type_counts[st]["missing"] += 1

    matched = sum(c["matched"] for c in by_type_counts.values())
    by_type = {}
    for st, c in by_type_counts.items():
        t = c["matched"] + c["missing"]
        by_type[st] = {
            "total": t,
            "matched": c["matched"],
            "missing": c["missing"],
            "rate": (c["missing"] / t) if t else 0.0,
        }
    return {
        "overall": (total - matched) / total,
        "by_type": by_type,
        "total": total,
        "matched": matched,
    }


# ---------------------------------------------------------------------------
# Decision Flip Rate (DFR)
# ---------------------------------------------------------------------------

def compute_dfr(
    b0_labels: list[bool],
    b1_labels: list[bool],
) -> dict:
    """Decision Flip Rate between B0 and B1 decisions.

    Both label lists are ordered the same and produced by the *same*
    classifier (same thresholds) on the human reference vs ASR transcript.

    - fp_flip_rate: legitimate (False) in B0 but scam (True) in B1.
    - fn_flip_rate: scam (True) in B0 but legitimate (False) in B1.

    Returns: {"fp_flip_rate", "fn_flip_rate", "total", "n_fp", "n_fn",
              "flip_rate"}
    """
    n = len(b0_labels)
    if n != len(b1_labels):
        raise ValueError(
            f"B0/B1 label lists must be the same length "
            f"({len(b0_labels)} != {len(b1_labels)})"
        )
    if n == 0:
        return {
            "fp_flip_rate": 0.0, "fn_flip_rate": 0.0,
            "total": 0, "n_fp": 0, "n_fn": 0, "flip_rate": 0.0,
        }

    n_fp = sum(
        1 for a, b in zip(b0_labels, b1_labels) if a is False and b is True
    )
    n_fn = sum(
        1 for a, b in zip(b0_labels, b1_labels) if a is True and b is False
    )
    total = n
    correct = sum(1 for a, b in zip(b0_labels, b1_labels) if a == b)
    return {
        "fp_flip_rate": n_fp / total,
        "fn_flip_rate": n_fn / total,
        "total": total,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "flip_rate": (n_fp + n_fn) / total,
        "consistency": correct / total,
    }


def compute_scam_recall(b0_labels: list[bool], b1_labels: list[bool]) -> float:
    """Scam recall of B1 measured against B0 scam ground truth."""
    n_scam = sum(1 for a in b0_labels if a is True)
    if n_scam == 0:
        return 1.0
    n_caught = sum(
        1 for a, b in zip(b0_labels, b1_labels)
        if a is True and b is True
    )
    return n_caught / n_scam
