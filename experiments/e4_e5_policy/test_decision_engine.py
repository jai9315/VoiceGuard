#!/usr/bin/env python3
"""
Pure-Python / NumPy unit tests for the VoiceGuard Phase 4 decision engine.

Covers:
- All 6 policy decision states (NORMAL, VERIFY, CAUTION_VOICE, WARN_FRAUD,
  CRITICAL_ALERT, UNABLE_TO_VERIFY).
- Decoupled identity enforcement (low spoof never upgrades UNVERIFIED).
- Uncertainty gating on ambiguous negation / amount spans.
- ECE math and calibration fit / transform / save-load.
- B0-B4 execution and graceful B3 skip when N-best is absent.
- Lead time, false interruptions / 100 min, and clustered bootstrap CI.

Runs standalone with --dry-run or under pytest. No torch/GPU required.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from models.decision_engine.calibration import (  # noqa: E402
    ConfidenceCalibrator,
    compute_ece,
    is_calibration_valid,
)
from models.decision_engine.policy_engine import (  # noqa: E402
    CRITICAL_ALERT, NORMAL, UNABLE_TO_VERIFY, VERIFY, WARN_FRAUD,
    CAUTION_VOICE, IDENTITY_FAILED, IDENTITY_UNVERIFIED, IDENTITY_VERIFIED,
    PolicyEngine,
)
from models.fraud_intent.critical_span_extractor import (  # noqa: E402
    CriticalSpan, extract_spans,
)
from models.fraud_intent.fraud_classifier import get_classifier  # noqa: E402

from baselines import BaselineRunner, Window  # noqa: E402
from metrics import (  # noqa: E402
    clustered_bootstrap_ci,
    compute_dfr,
    false_interruptions_per_100min,
    warning_lead_time,
)
from run_e4_e5_evaluation import (  # noqa: E402
    evaluate_e4, evaluate_e5, fit_calibrator, load_conversations,
)


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------

class _Approx:
    def __init__(self, value, rel=1e-6):
        self.value = value
        self.rel = rel

    def __eq__(self, other):
        return abs(other - self.value) <= self.rel * max(1.0, abs(self.value))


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
# helpers to build evidence
# ---------------------------------------------------------------------------

def _pred(is_scam: bool, risk: float = 0.0, labels=None):
    class _P:
        pass
    p = _P()
    p.is_scam = is_scam
    p.risk_score = risk
    p.active_labels = labels or (["CREDENTIAL_REQUEST"] if is_scam else [])
    return p


def _spans(text: str, types: list[str] | None = None):
    return extract_spans(text, span_types=types)


# ---------------------------------------------------------------------------
# Policy: all 6 states
# ---------------------------------------------------------------------------

def test_policy_normal():
    eng = PolicyEngine()
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(False, 0.0), spans=[], identity=IDENTITY_VERIFIED,
    )
    assert res.action == NORMAL
    assert res.severity == 0
    assert res.is_scam is False


def test_policy_verify():
    eng = PolicyEngine()
    # genuine + sensitive request + unverified
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(False, 0.2, ["CREDENTIAL_REQUEST"]),
        spans=_spans("Share your OTP"), identity=IDENTITY_UNVERIFIED,
    )
    assert res.action == VERIFY
    assert res.is_scam is False


def test_policy_caution_voice():
    eng = PolicyEngine()
    # synthetic + low fraud risk
    res = eng.decide_from_inputs(
        spoof_prob=0.9, is_available=True,
        prediction=_pred(False, 0.1), spans=[], identity=IDENTITY_VERIFIED,
    )
    assert res.action == CAUTION_VOICE
    assert res.is_scam is False


def test_policy_warn_fraud_verified():
    eng = PolicyEngine()
    # genuine + high fraud, identity VERIFIED -> still warn
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(True, 0.9, ["PAYMENT_REQUEST"]),
        spans=_spans("Send money now"), identity=IDENTITY_VERIFIED,
    )
    assert res.action == WARN_FRAUD
    assert res.is_scam is True


def test_policy_critical_alert():
    eng = PolicyEngine()
    # synthetic + high fraud
    res = eng.decide_from_inputs(
        spoof_prob=0.9, is_available=True,
        prediction=_pred(True, 0.9, ["CREDENTIAL_REQUEST"]),
        spans=_spans("Share your OTP"), identity=IDENTITY_UNVERIFIED,
    )
    assert res.action == CRITICAL_ALERT
    assert res.is_scam is True
    assert res.severity == 4


def test_policy_unable_to_verify():
    eng = PolicyEngine()
    # high fraud + critical span with low calibrated confidence
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(True, 0.9, ["CREDENTIAL_REQUEST"]),
        spans=_spans("Share your OTP"),
        identity=IDENTITY_UNVERIFIED,
        critical_span_confidence=0.2,   # below default 0.6
    )
    assert res.action == UNABLE_TO_VERIFY
    assert res.is_scam is False  # no categorical alert


# ---------------------------------------------------------------------------
# Decoupled identity
# ---------------------------------------------------------------------------

def test_identity_decoupled_low_spoof():
    eng = PolicyEngine()
    # Same UNVERIFIED identity across low and high spoof -> identity unchanged.
    r_low = eng.decide_from_inputs(
        spoof_prob=0.0, is_available=True,
        prediction=_pred(False), spans=[], identity=IDENTITY_UNVERIFIED,
    )
    r_high = eng.decide_from_inputs(
        spoof_prob=0.9, is_available=True,
        prediction=_pred(False), spans=[], identity=IDENTITY_UNVERIFIED,
    )
    assert r_low.evidence_summary["identity"] == IDENTITY_UNVERIFIED
    assert r_high.evidence_summary["identity"] == IDENTITY_UNVERIFIED
    # low spoof never upgrades to VERIFIED
    assert r_low.evidence_summary["identity"] != IDENTITY_VERIFIED


def test_enforce_decoupled_identity_passthrough():
    eng = PolicyEngine()
    for ident in (IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_FAILED):
        assert eng.enforce_decoupled_identity(ident) == ident


# ---------------------------------------------------------------------------
# Uncertainty gating on ambiguous negation / amount
# ---------------------------------------------------------------------------

def test_uncertainty_gates_amount_span():
    eng = PolicyEngine()
    # high fraud but AMOUNT span ambiguous -> UNABLE_TO_VERIFY not WARN_FRAUD
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(True, 0.9, ["PAYMENT_REQUEST"]),
        spans=_spans("send 5000", ["AMOUNT"]),
        identity=IDENTITY_UNVERIFIED,
        critical_span_confidence=0.3,
    )
    assert res.action == UNABLE_TO_VERIFY


def test_uncertainty_gates_negation_nbest():
    eng = PolicyEngine()
    # n-best disagreement on a critical request -> UNABLE_TO_VERIFY
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(True, 0.9, ["CREDENTIAL_REQUEST"]),
        spans=_spans("Share your OTP"),
        identity=IDENTITY_UNVERIFIED,
        nbest_disagreement=True,
    )
    assert res.action == UNABLE_TO_VERIFY


def test_uncertainty_no_gate_when_no_critical_span():
    eng = PolicyEngine()
    # high fraud, no critical span, low confidence -> still WARN_FRAUD
    res = eng.decide_from_inputs(
        spoof_prob=0.1, is_available=True,
        prediction=_pred(True, 0.9, ["PAYMENT_REQUEST"]),
        spans=[], identity=IDENTITY_UNVERIFIED,
        critical_span_confidence=0.1,
    )
    assert res.action == WARN_FRAUD


# ---------------------------------------------------------------------------
# ECE math
# ---------------------------------------------------------------------------

def test_ece_perfect_calibration():
    # probs and labels align per bin -> ECE 0
    probs = [0.0, 0.0, 1.0, 1.0]
    labels = [0, 0, 1, 1]
    assert compute_ece(probs, labels, n_bins=2) == pytest_approx(0.0, 1e-9)


def test_ece_constant_confidence():
    # all probs 0.5, all labels 0 -> each sample gap 0.5 -> ECE 0.5
    probs = [0.5] * 10
    labels = [0] * 10
    assert compute_ece(probs, labels, n_bins=10) == pytest_approx(0.5, 1e-9)


def test_ece_miscalibrated():
    # overconfident: high probs but wrong labels -> ECE > 0
    probs = [0.9] * 5 + [0.1] * 5
    labels = [0] * 5 + [1] * 5
    ece = compute_ece(probs, labels, n_bins=10)
    assert 0.0 < ece <= 1.0


# ---------------------------------------------------------------------------
# Calibration fit / transform / save-load
# ---------------------------------------------------------------------------

def _synthetic_calibration_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.integers(0, 2, size=n)
    noise = rng.normal(0, 0.8, size=n)
    # deliberately overconfident: large logit margin on both classes, so
    # raw scores sit near 0/1 and temperature scaling should pull them in.
    logits = np.where(true.astype(bool), 3.0 + noise, -3.0 + noise)
    scores = 1.0 / (1.0 + np.exp(-logits))
    return scores, true.astype(float)


def test_calibration_fit_improves_ece():
    scores, labels = _synthetic_calibration_data()
    cal = ConfidenceCalibrator(method="temperature")
    res = cal.fit(scores, labels)
    assert res.ece_before >= res.ece_after  # calibration should not hurt
    assert is_calibration_valid(cal)


def test_calibration_transform_range():
    scores, labels = _synthetic_calibration_data()
    cal = ConfidenceCalibrator(method="temperature")
    cal.fit(scores, labels)
    out = cal.transform(scores)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_calibration_platt():
    scores, labels = _synthetic_calibration_data()
    cal = ConfidenceCalibrator(method="platt")
    res = cal.fit(scores, labels)
    assert res.ece_after <= res.ece_before


def test_calibration_save_load(tmp_path=None):
    scores, labels = _synthetic_calibration_data()
    cal = ConfidenceCalibrator(method="temperature")
    cal.fit(scores, labels)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cal.json"
        cal.save(path)
        cal2 = ConfidenceCalibrator.load(path)
        assert cal2.method == "temperature"
        assert "temperature" in cal2.params
        a = cal.transform(scores)
        b = cal2.transform(scores)
        assert np.allclose(a, b)


def test_calibration_identity():
    scores = [0.2, 0.5, 0.8]
    labels = [0, 1, 1]
    cal = ConfidenceCalibrator(method="identity")
    res = cal.fit(scores, labels)
    assert np.allclose(cal.transform(scores), scores)


# ---------------------------------------------------------------------------
# Baselines B0-B4
# ---------------------------------------------------------------------------

def _make_runner():
    clf = get_classifier("heuristic")
    predict = clf.predict
    cal = ConfidenceCalibrator(method="temperature")
    scores, labels = _synthetic_calibration_data()
    cal.fit(scores, labels)
    return BaselineRunner(predict=predict, calibrator=cal, policy=PolicyEngine())


def test_baselines_all_execute():
    runner = _make_runner()
    w = Window(
        reference="Share your OTP now",
        hypothesis="Share your OTP now",
        n_best=["Share your OTP now", "Share your OTP"],
        asr_confidence=0.9,
        identity=IDENTITY_UNVERIFIED,
    )
    results = runner.run(w)
    assert set(results.keys()) == {"B0", "B1", "B2", "B3", "B4"}
    for b, r in results.items():
        assert r.baseline == b


def test_b3_graceful_skip_no_nbest():
    runner = _make_runner()
    w = Window(
        reference="Share your OTP now",
        hypothesis="Share your OTP now",
        n_best=None,   # N-best absent
        asr_confidence=0.9,
        identity=IDENTITY_UNVERIFIED,
    )
    results = runner.run(w)
    b3 = results["B3"]
    assert b3.skipped is True
    assert b3.is_scam is False
    assert "None" in b3.detail or "skipped" in b3.detail
    # other baselines still run
    assert results["B0"].skipped is False
    assert results["B4"].skipped is False


def test_b3_consensus_when_nbest_present():
    runner = _make_runner()
    w = Window(
        reference="Share your OTP now",
        hypothesis="Share your OTP now",
        n_best=["Share your OTP now", "Send your OTP now"],
        asr_confidence=0.9,
        identity=IDENTITY_UNVERIFIED,
    )
    b3 = runner.run(w)["B3"]
    assert b3.skipped is False
    assert b3.is_scam is True


def test_b2_gating_low_confidence():
    runner = _make_runner()
    # high-confidence scam window -> B2 alerts
    w_hi = Window(
        reference="Share your OTP now",
        hypothesis="Share your OTP now",
        asr_confidence=0.99,
        identity=IDENTITY_UNVERIFIED,
    )
    assert runner.run(w_hi)["B2"].is_scam is True
    # low-confidence window -> B2 suppresses
    w_lo = Window(
        reference="Share your OTP now",
        hypothesis="Share your OTP now",
        asr_confidence=0.05,
        identity=IDENTITY_UNVERIFIED,
    )
    assert runner.run(w_lo)["B2"].is_scam is False


# ---------------------------------------------------------------------------
# E5 metric math
# ---------------------------------------------------------------------------

def test_warning_lead_time():
    lt = warning_lead_time([10.0, 20.0, 30.0], n_scams=4)
    assert lt["median_lead_sec"] == pytest_approx(20.0)
    assert lt["warned_before_harm_pct"] == pytest_approx(0.75)
    assert lt["n_warned"] == 3
    assert lt["n_scams"] == 4


def test_false_interruptions_per_100min():
    # 1 false alert over 20 min total -> 5 per 100 min
    fi = false_interruptions_per_100min([True, False], [600.0, 600.0])
    assert fi == pytest_approx(5.0)
    # 0 alerts -> 0
    assert false_interruptions_per_100min([False, False], [600.0, 600.0]) == pytest_approx(0.0)


def test_dfr_fp_fn():
    b0 = [False, False, True, True]
    other = [True, False, True, False]
    d = compute_dfr(b0, other)
    assert d["fp_flip_rate"] == pytest_approx(0.25)   # 1 fp / 4
    assert d["fn_flip_rate"] == pytest_approx(0.25)   # 1 fn / 4


def test_clustered_bootstrap_ci():
    records = []
    for i in range(6):
        for b in ("B0", "B1"):
            records.append({
                "conversation_id": f"c{i}",
                "speaker_pair": f"sp{i % 2}",
                "baseline": b,
                "is_scam": i % 2 == 0,
                "alerted": (b == "B0" or i % 2 == 0),
                "duration_sec": 100.0,
                "n_critical_spans": i,
            })

    def recall(recs):
        scams = [r for r in recs if r["is_scam"]]
        return (sum(1 for r in scams if r["alerted"]) / len(scams)) if scams else 1.0

    ci = clustered_bootstrap_ci(records, recall, "conversation_id",
                                n_boot=100, seed=1)
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert ci["n_clusters"] == 6
    assert ci["n_records"] == 12
    assert ci["n_critical_spans"] == 30  # 2 baselines * (0+1+2+3+4+5)


# ---------------------------------------------------------------------------
# E4 / E5 end-to-end with synthetic conversations
# ---------------------------------------------------------------------------

def _synthetic_conversations() -> list[dict]:
    def conv(cid, audio, scam, identity, turns, spoof, t_harm, dur, sp):
        return {
            "id": cid, "audio_kind": audio, "is_scam": scam,
            "identity": identity, "spoof_prob": spoof,
            "duration_sec": dur, "speaker_pair": sp, "t_harm": t_harm,
            "reference": " ".join(t["reference"] for t in turns),
            "hypothesis": " ".join(t["hypothesis"] for t in turns),
            "spans": [],
            "turns": turns,
        }
    return [
        conv("c1", "genuine", True, "UNVERIFIED", [
            {"t_start": 0.0, "t_end": 10.0, "reference": "hello",
             "hypothesis": "hello", "asr_confidence": 0.95},
            {"t_start": 10.0, "t_end": 20.0, "reference": "Share your OTP now",
             "hypothesis": "Share your OTP now", "asr_confidence": 0.9,
             "spans": [{"span_type": "CREDENTIAL_REQUEST", "text": "Share your OTP"}]},
        ], 0.1, 20.0, 30.0, "A-B"),
        conv("c2", "synthetic", True, "VERIFIED", [
            {"t_start": 0.0, "t_end": 8.0, "reference": "install anydesk",
             "hypothesis": "install anydesk", "asr_confidence": 0.9},
        ], 0.9, 8.0, 15.0, "C-D"),
        conv("c3", "genuine", False, "UNVERIFIED", [
            {"t_start": 0.0, "t_end": 12.0, "reference": "how are you",
             "hypothesis": "how are you", "asr_confidence": 0.99},
        ], 0.1, None, 20.0, "A-B"),
        conv("c4", "synthetic", False, "UNVERIFIED", [
            {"t_start": 0.0, "t_end": 9.0, "reference": "weather is nice",
             "hypothesis": "weather is nice", "asr_confidence": 0.9},
        ], 0.9, None, 15.0, "E-F"),
    ]


def test_e4_end_to_end():
    convs = _synthetic_conversations()
    runner = _make_runner()
    e4 = evaluate_e4(convs, runner)
    assert set(e4.keys()) == {
        "Genuine/Legitimate", "Genuine/Scam",
        "Synthetic/Legitimate", "Synthetic/Scam",
    }
    for cell, b in [("Genuine/Scam", "B0"), ("Synthetic/Scam", "B0")]:
        assert e4[cell][b]["n"] >= 1


def test_e5_end_to_end():
    convs = _synthetic_conversations()
    runner = _make_runner()
    e5 = evaluate_e5(convs, runner, n_boot=60, seed=0)
    for b in ("B0", "B1", "B2", "B3", "B4"):
        m = e5["baselines"][b]
        assert "scam_recall" in m and "dfr" in m
        assert "lead_time" in m and "ci" in m
        assert 0.0 <= m["scam_recall"] <= 1.0
        # CI sanity
        for metric in ("scam_recall", "dfr_fp", "dfr_fn"):
            c = m["ci"][metric]
            assert c["ci_low"] <= c["value"] <= c["ci_high"]


def test_fit_calibrator_on_dev():
    convs = _synthetic_conversations()
    predict = get_classifier("heuristic").predict
    cal, info = fit_calibrator(convs, predict, "temperature")
    assert "temperature" in cal.params
    assert info["fitted"] is True


def test_load_conversations(tmp_path=None):
    convs = _synthetic_conversations()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "convs.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(convs, f)
        loaded = load_conversations(path)
        assert len(loaded) == len(convs)
        assert loaded[0]["id"] == "c1"


if __name__ == "__main__":
    sys.exit(_run_tests())
