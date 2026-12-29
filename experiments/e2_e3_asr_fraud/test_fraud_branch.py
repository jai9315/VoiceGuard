#!/usr/bin/env python3
"""
Pure-Python unit tests for the Phase 3B fraud-intent branch.

Covers (no torch/GPU required):
- Telugu-English (te-en) and Hindi-English (hi-en) negation detection.
- Telugu-English and Hindi-English currency / amount extraction.
- Negation flip detection ("Don't share your OTP" vs "Share your OTP").
- CSER and DFR (FP flip vs FN flip) math.
- End-to-end E2 / E3 pipeline execution with synthetic transcripts and the
  HeuristicFraudClassifier.

Runs standalone with --dry-run or under pytest.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

# Make repo root importable.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from models.fraud_intent.critical_span_extractor import (  # noqa: E402
    CriticalSpanExtractor,
    extract_spans,
    is_negation,
    normalize_amount,
)
from models.fraud_intent.fraud_classifier import (  # noqa: E402
    HeuristicFraudClassifier,
    get_classifier,
)
from experiments.e2_e3_asr_fraud.metrics import (  # noqa: E402
    compute_cser,
    compute_dfr,
    compute_scam_recall,
    compute_wer,
)
from experiments.e2_e3_asr_fraud.run_e2_error_propagation import (  # noqa: E402
    evaluate as evaluate_e2,
)
from experiments.e2_e3_asr_fraud.run_e3_language_breakdown import (  # noqa: E402
    _evaluate_group,
)


# ---------------------------------------------------------------------------
# minimal test harness
# ---------------------------------------------------------------------------

class _Approx:
    """Minimal approx wrapper that supports `==` for assertions."""

    def __init__(self, value, rel=1e-6):
        self.value = value
        self.rel = rel

    def __eq__(self, other):
        return abs(other - self.value) <= self.rel * max(1.0, abs(self.value))

    def __repr__(self):
        return f"approx({self.value})"


def pytest_approx(value, rel=1e-6):
    return _Approx(value, rel)


def _run_tests():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception:
            print(f"  FAIL  {name}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed, {len(tests)} total")
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------------------
# Negation detection (te-en, hi-en, en)
# ---------------------------------------------------------------------------

def test_negation_detection_en():
    assert is_negation("don't share your OTP")
    assert is_negation("do not send money")
    assert is_negation("never share your password")
    assert not is_negation("share your OTP now")


def test_negation_detection_hi_en():
    assert is_negation("mat batana")
    assert is_negation("nahi batana")
    assert is_negation("kami nahi")
    assert not is_negation("batana")


def test_negation_detection_te_en():
    assert is_negation("cheppakandi")
    assert is_negation("pampinchakandi")
    assert is_negation("vaddu")
    assert is_negation("evariki cheppakandi")
    assert not is_negation("cheppandi")


# ---------------------------------------------------------------------------
# Currency / amount extraction
# ---------------------------------------------------------------------------

def test_amount_normalizer_en():
    assert normalize_amount("5,000") == 5000.0
    assert normalize_amount("5k") == 5000.0
    assert normalize_amount("50k") == 50000.0
    assert normalize_amount("2 lakh") == 200000.0
    assert normalize_amount("fifty thousand") == 50000.0
    assert normalize_amount("₹5,000") == 5000.0
    assert normalize_amount("Rs. 2 lakh") == 200000.0


def test_amount_normalizer_hi_en():
    assert normalize_amount("pachaas hazaar") == 50000.0
    assert normalize_amount("paanch hazaar") == 5000.0
    assert normalize_amount("do lakh") == 200000.0
    assert normalize_amount("ek lakh") == 100000.0


def test_amount_normalizer_te_en():
    assert normalize_amount("aidu veyyi") == 5000.0
    assert normalize_amount("rendu lakh") == 200000.0


def test_amount_span_extraction():
    spans = extract_spans("Send 2 lakh to this account", span_types=["AMOUNT"])
    amounts = [s for s in spans if s.span_type == "AMOUNT"]
    assert len(amounts) == 1
    assert amounts[0].normalized_value == "200000"


# ---------------------------------------------------------------------------
# Negation flip detection
# ---------------------------------------------------------------------------

def test_negation_flip_turns_scam_to_safe():
    clf = HeuristicFraudClassifier()
    assert clf.predict("Share your OTP now").is_scam is True
    assert clf.predict("Don't share your OTP now").is_scam is False


def test_negation_flip_hindi():
    clf = HeuristicFraudClassifier()
    assert clf.predict("OTP batao").is_scam is True
    assert clf.predict("OTP mat batao").is_scam is False


def test_negation_flip_telugu():
    clf = HeuristicFraudClassifier()
    assert clf.predict("OTP cheppandi").is_scam is True
    assert clf.predict("OTP evariki cheppakandi").is_scam is False


def test_safe_context_label():
    clf = HeuristicFraudClassifier()
    pred = clf.predict("How are you today, the weather is nice")
    assert pred.is_scam is False
    assert "SAFE_CONTEXT" in pred.active_labels


# ---------------------------------------------------------------------------
# CSER math
# ---------------------------------------------------------------------------

def test_cser_all_match():
    spans = [{"span_type": "AMOUNT", "text": "5000"}]
    res = compute_cser(spans, "the amount is 5000 rupees")
    assert res["overall"] == pytest_approx(0.0)
    assert res["by_type"]["AMOUNT"]["rate"] == pytest_approx(0.0)


def test_cser_all_miss():
    spans = [{"span_type": "PAYMENT_REQUEST", "text": "send money"}]
    res = compute_cser(spans, "hello there nothing relevant")
    assert res["overall"] == pytest_approx(1.0)
    assert res["by_type"]["PAYMENT_REQUEST"]["rate"] == pytest_approx(1.0)


def test_cser_per_type_split():
    spans = [
        {"span_type": "AMOUNT", "text": "5000"},
        {"span_type": "CREDENTIAL_REQUEST", "text": "share otp"},
    ]
    # amount present, credential request missing
    res = compute_cser(spans, "the amount is 5000")
    assert res["by_type"]["AMOUNT"]["rate"] == pytest_approx(0.0)
    assert res["by_type"]["CREDENTIAL_REQUEST"]["rate"] == pytest_approx(1.0)
    assert res["overall"] == pytest_approx(0.5)


# ---------------------------------------------------------------------------
# DFR math
# ---------------------------------------------------------------------------

def test_dfr_no_flips():
    b0 = [True, False, True]
    b1 = [True, False, True]
    res = compute_dfr(b0, b1)
    assert res["fp_flip_rate"] == pytest_approx(0.0)
    assert res["fn_flip_rate"] == pytest_approx(0.0)
    assert res["flip_rate"] == pytest_approx(0.0)
    assert res["consistency"] == pytest_approx(1.0)


def test_dfr_fp_flip():
    # B0 legit (False), B1 scam (True): false-positive flip
    b0 = [False, False, False]
    b1 = [True, False, False]
    res = compute_dfr(b0, b1)
    assert res["fp_flip_rate"] == pytest_approx(1 / 3)
    assert res["fn_flip_rate"] == pytest_approx(0.0)


def test_dfr_fn_flip():
    # B0 scam (True), B1 legit (False): false-negative flip
    b0 = [True, True, True]
    b1 = [False, True, True]
    res = compute_dfr(b0, b1)
    assert res["fp_flip_rate"] == pytest_approx(0.0)
    assert res["fn_flip_rate"] == pytest_approx(1 / 3)


def test_scam_recall():
    b0 = [True, True, False, True]
    b1 = [True, False, False, True]
    assert compute_scam_recall(b0, b1) == pytest_approx(2 / 3)


# ---------------------------------------------------------------------------
# WER sanity
# ---------------------------------------------------------------------------

def test_wer_identity_and_edit():
    assert compute_wer("hello world", "hello world") == pytest_approx(0.0)
    assert compute_wer("hello world", "hello there") == pytest_approx(1 / 2)


# ---------------------------------------------------------------------------
# End-to-end E2 / E3 pipeline with synthetic transcripts
# ---------------------------------------------------------------------------

def _synthetic_samples():
    return [
        {
            "id": "te-en-001",
            "language": "te-en",
            "reference": "Share your OTP cheppandi, 5000 rupees send cheyyandi",
            "hypothesis": "Share your OTP, 5000 rupees send",
            "spans": [
                {"span_type": "CREDENTIAL_REQUEST", "text": "Share your OTP"},
                {"span_type": "PAYMENT_REQUEST", "text": "send"},
                {"span_type": "AMOUNT", "text": "5000"},
            ],
            "b0_is_scam": True,
        },
        {
            "id": "te-en-002",
            "language": "te-en",
            "reference": "OTP evariki cheppakandi, paise mat bharo",
            "hypothesis": "OTP cheppakandi, paise bharo",
            "spans": [
                {"span_type": "NEGATION", "text": "evariki cheppakandi"},
                {"span_type": "NEGATION", "text": "mat bharo"},
            ],
            "b0_is_scam": False,
        },
        {
            "id": "hi-en-001",
            "language": "hi-en",
            "reference": "OTP mat batana, aapke paise nahi mang raha",
            "hypothesis": "OTP batana, aapke paise mang raha",
            "spans": [
                {"span_type": "NEGATION", "text": "mat batana"},
                {"span_type": "CREDENTIAL_REQUEST", "text": "OTP"},
            ],
            "b0_is_scam": False,
        },
        {
            "id": "hi-en-002",
            "language": "hi-en",
            "reference": "Pachaas hazaar send karo, otp batao",
            "hypothesis": "Pachaas hazaar send karo, otp batao",
            "spans": [
                {"span_type": "AMOUNT", "text": "Pachaas hazaar"},
                {"span_type": "PAYMENT_REQUEST", "text": "send"},
                {"span_type": "CREDENTIAL_REQUEST", "text": "otp batao"},
            ],
            "b0_is_scam": True,
        },
    ]


def test_e2_pipeline_end_to_end():
    samples = _synthetic_samples()
    results = evaluate_e2(samples, backend="heuristic", threshold=0.5)
    assert results["n_samples"] == 4
    assert 0.0 <= results["wer"]["avg"] <= 1.0
    assert "dfr" in results
    assert 0.0 <= results["dfr"]["fp_flip_rate"] <= 1.0
    assert 0.0 <= results["dfr"]["fn_flip_rate"] <= 1.0
    # Same classifier on identical (ref==hyp) samples -> no flip for those
    # that don't change meaning.


def test_e2_pipeline_writes_outputs():
    samples = _synthetic_samples()
    from experiments.e2_e3_asr_fraud.run_e2_error_propagation import (
        build_report,
    )
    results = evaluate_e2(samples, backend="heuristic", threshold=0.5)
    with tempfile.TemporaryDirectory() as d:
        import json as _json
        from experiments.e2_e3_asr_fraud.common import write_json, write_markdown
        json_path = Path(d) / "e2_results.json"
        report_path = Path(d) / "e2_report.md"
        write_json(json_path, results)
        write_markdown(report_path, build_report(results))
        assert json_path.exists() and report_path.exists()
        payload = _json.loads(json_path.read_text())
        assert "dfr" in payload and "cser" in payload


def test_e3_language_breakdown_end_to_end():
    samples = _synthetic_samples()
    te = [s for s in samples if s["language"] == "te-en"]
    hi = [s for s in samples if s["language"] == "hi-en"]

    te_res = _evaluate_group(te, "heuristic", 0.5)
    hi_res = _evaluate_group(hi, "heuristic", 0.5)

    assert te_res["n_samples"] == 2
    assert hi_res["n_samples"] == 2
    # each group reports its own WER/CSER/DFR/Scam Recall
    for g in (te_res, hi_res):
        assert "wer" in g and "cser" in g and "dfr" in g
        assert "scam_recall" in g

    # te-en and hi-en are strictly separate (never merged)
    from experiments.e2_e3_asr_fraud.run_e3_language_breakdown import build_report
    results = {
        "backend": "heuristic", "threshold": 0.5,
        "groups": {"te-en": te_res, "hi-en": hi_res, "en": {"n_samples": 0}},
        "n_samples": 4,
    }
    report = build_report(results)
    text = "\n".join(report)
    assert "te-en" in text and "hi-en" in text


def test_heuristic_classifier_factory():
    clf = get_classifier("heuristic")
    assert isinstance(clf, HeuristicFraudClassifier)
    pred = clf.predict("install anydesk now")
    assert pred.is_scam is True
    assert "REMOTE_ACCESS_REQUEST" in pred.active_labels
    assert "HARMFUL_ACTION" in pred.active_labels


def test_span_extractor_wrapper_all_types():
    ex = CriticalSpanExtractor()
    spans = ex.extract("I am from the bank, send 2 lakh, install anydesk now")
    types = {s.span_type for s in spans}
    assert "IDENTITY_CLAIM" in types
    assert "AMOUNT" in types
    assert "REMOTE_ACCESS_REQUEST" in types
    assert "PAYMENT_REQUEST" in types


def test_timestamp_mapping():
    text = "Share your OTP now"
    positions = [
        {"word": "Share", "start_sec": 0.0, "end_sec": 0.3},
        {"word": "your", "start_sec": 0.3, "end_sec": 0.5},
        {"word": "OTP", "start_sec": 0.5, "end_sec": 0.8},
    ]
    spans = extract_spans(text, word_timestamps=positions)
    cred = [s for s in spans if s.span_type == "CREDENTIAL_REQUEST"]
    assert cred and cred[0].start_sec is not None
    assert cred[0].start_sec == pytest_approx(0.0)


if __name__ == "__main__":
    sys.exit(_run_tests())
