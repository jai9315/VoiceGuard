#!/usr/bin/env python3
"""
Synthetic-fixture unit tests for the VoiceGuard audio-authenticity branch.

Verifies, without real recordings or a torch installation:
- the 64,600-sample tile-repeat padding (pad_tile_repeat),
- rolling-window timestamps (rolling_window_schedule and score_stream),
- the logit sign convention (batch_out[:, 1] = bona fide,
  batch_out[:, 0] = spoof; spoof_prob = softmax over [spoof, bonafide]),
- the EER calculation and per-attack-type / delta metrics.

Usage:
    python test_audio_branch.py            # run all synthetic tests
    python test_audio_branch.py --dry-run  # explicit no-fixtures mode (default)
    python test_audio_branch.py -v         # verbose

Exit code 0 when all tests pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))  # repo root

import numpy as np  # noqa: E402

from experiments.e0_e1_audio.metrics import (  # noqa: E402
    channel_delta,
    compute_eer,
    genuine_fpr,
    per_attack_metrics,
    spoof_recall,
)
from models.audio_spoof.aasist_wrapper import (  # noqa: E402
    WINDOW_SAMPLES,
    AudioSpoofResult,
    logits_to_result,
    pad_tile_repeat,
    rolling_window_schedule,
    score_stream,
)


class _StubWrapper:
    """Minimal stand-in for AASISTWrapper (torch-free) for score_stream."""

    variant = "stub"

    def __init__(self, logits=np.array([2.0, -1.0], dtype=np.float32)):
        self._logits = logits

    def _forward(self, chunk):
        # chunk shape (1, T) is ignored; return a fixed (1, 2) logit row
        return self._logits.reshape(1, 2)


# ---------------------------------------------------------------- padding ---

def test_padding_length_and_content():
    """Short clip -> exactly 64,600 samples, content tile-repeated."""
    short = np.arange(1000, dtype=np.float32)
    out = pad_tile_repeat(short, WINDOW_SAMPLES)
    assert out.shape == (WINDOW_SAMPLES,), out.shape
    assert out.dtype == np.float32
    # first block is the original clip
    assert np.allclose(out[:1000], short)
    # second block repeats it
    assert np.allclose(out[1000:2000], short)
    # 64600 = 64 full repeats + 600; last full block and wrapped tail
    assert np.allclose(out[63000:64000], short)
    assert np.allclose(out[64000:], short[:600])


def test_padding_truncates_long_clips():
    long = np.arange(70000, dtype=np.float32)
    out = pad_tile_repeat(long, WINDOW_SAMPLES)
    assert out.shape == (WINDOW_SAMPLES,)
    assert np.allclose(out, long[:WINDOW_SAMPLES])


def test_padding_exact_and_empty():
    exact = np.arange(WINDOW_SAMPLES, dtype=np.float32)
    assert pad_tile_repeat(exact, WINDOW_SAMPLES).shape == (WINDOW_SAMPLES,)
    try:
        pad_tile_repeat(np.array([], dtype=np.float32), WINDOW_SAMPLES)
    except ValueError:
        pass
    else:
        raise AssertionError("empty waveform must raise ValueError")


# ------------------------------------------------------------ rolling windows ---

def test_rolling_schedule_short_and_exact():
    # shorter than one window -> single window
    assert rolling_window_schedule(1000) == [(0, WINDOW_SAMPLES)]
    # exactly one window -> single window
    assert rolling_window_schedule(WINDOW_SAMPLES) == [(0, WINDOW_SAMPLES)]


def test_rolling_schedule_timestamps():
    # 10 s of audio: windows at 0, 1, 2, ..., 5 s, plus a final window
    # anchored at the end (10 - 4.0375 = 5.9625 s).
    n = 10 * 16000
    windows = rolling_window_schedule(n, WINDOW_SAMPLES, hop_samples=16000)
    starts = [w[0] for w in windows]
    expected_starts = [0, 16000, 32000, 48000, 64000, 80000, int(5.9625 * 16000)]
    assert starts == expected_starts, (starts, expected_starts)
    for start, end in windows:
        assert end - start == WINDOW_SAMPLES


def test_score_stream_timestamps_and_padding():
    """score_stream with a stub wrapper returns per-window scores/timestamps."""
    audio = np.sin(np.linspace(0, 100, 10 * 16000)).astype(np.float32)
    stub = _StubWrapper()
    results = score_stream(audio, sr=16000, wrapper=stub)
    # 7 windows for 10 s at 1 s hop (last anchored at the end)
    assert len(results) == 7, len(results)
    assert results[0]["start_sec"] == 0.0
    assert abs(results[0]["end_sec"] - 4.0375) < 1e-6
    assert results[-1]["start_sec"] == pytest_approx(5.9625, tol=1e-3)
    for r in results:
        assert r["bonafide_logit"] == stub._logits[1]
        assert r["spoof_prob"] == pytest_approx(
            float(np.exp(stub._logits[0]) / (np.exp(stub._logits[0]) + np.exp(stub._logits[1]))),
            tol=1e-6,
        )
        assert r["model_variant"] == "stub"
    for i, r in enumerate(results):
        assert r["window_index"] == i


def test_score_stream_short_clip_single_window():
    audio = np.sin(np.linspace(0, 10, 3 * 16000)).astype(np.float32)
    results = score_stream(audio, sr=16000, wrapper=_StubWrapper())
    assert len(results) == 1
    assert results[0]["start_sec"] == 0.0
    assert abs(results[0]["end_sec"] - 4.0375) < 1e-6


# ------------------------------------------------------------- logit convention ---

def test_logit_sign_convention():
    """Column 1 = bona fide logit, column 0 = spoof logit."""
    # logits [spoof=+3, bonafide=-2] -> high spoof prob, bonafide logit -2
    res = logits_to_result(np.array([3.0, -2.0]), latency_ms=1.5,
                           window_count=1, model_variant="aasist")
    assert res.bonafide_logit == -2.0
    assert res.model_variant == "aasist"
    assert res.window_count == 1
    assert abs(res.spoof_prob - float(np.exp(3) / (np.exp(3) + np.exp(-2)))) < 1e-6
    assert res.spoof_prob > 0.9

    # reversed: bona fide dominant
    res2 = logits_to_result(np.array([-2.0, 3.0]), latency_ms=1.0,
                            window_count=1, model_variant="aasist-l")
    assert res2.bonafide_logit == 3.0
    assert res2.spoof_prob < 0.1

    # result is structured and serializable
    d = res.to_dict()
    assert d["bonafide_logit"] == -2.0
    assert d["model_variant"] == "aasist"
    assert isinstance(res, AudioSpoofResult)


def test_logits_to_result_softmax_normalization():
    res = logits_to_result(np.array([0.0, 0.0]), latency_ms=0.0,
                           window_count=1, model_variant="x")
    assert res.spoof_prob == pytest_approx(0.5, tol=1e-6)


# --------------------------------------------------------------- EER metrics ---

def pytest_approx(value, tol):
    """Tiny approx helper (avoids requiring pytest for standalone runs)."""
    class _Approx:
        def __init__(self):
            self._value = value
            self._tol = tol

        def __eq__(self, other):
            return abs(float(other) - self._value) <= self._tol

    return _Approx()


def test_eer_perfect_separation():
    eer, threshold = compute_eer(
        [0.01, 0.02, 0.03, 0.04],   # bona fide scores (low = genuine)
        [0.91, 0.92, 0.93, 0.94],   # spoof scores (high = spoof)
    )
    assert eer == pytest_approx(0.0, tol=1e-6)
    assert 0.04 < threshold <= 0.91


def test_eer_known_crossing():
    # 4 bona fide + 4 spoof: at threshold 0.5, FPR = 2/4 and FNR = 2/4,
    # so EER = 50%.
    genuine = [0.2, 0.4, 0.6, 0.8]
    spoof = [0.1, 0.3, 0.5, 0.7]
    eer, threshold = compute_eer(genuine, spoof)
    assert eer == pytest_approx(50.0, tol=1e-6), eer
    assert 0.5 <= threshold <= 0.6


def test_eer_empty_inputs():
    eer, _ = compute_eer([], [0.5])
    assert np.isnan(eer)
    eer2, _ = compute_eer([0.5], [])
    assert np.isnan(eer2)


def test_fpr_and_recall():
    genuine = [0.1, 0.2, 0.3, 0.4, 0.9]
    spoof = [0.6, 0.7, 0.8, 0.9, 0.95]
    assert genuine_fpr(genuine, 0.5) == pytest_approx(20.0, tol=1e-6)
    assert spoof_recall(spoof, 0.5) == pytest_approx(100.0, tol=1e-6)
    assert spoof_recall(spoof, 0.95) == pytest_approx(20.0, tol=1e-6)


def test_per_attack_metrics_grouping():
    records = [
        {"audio_type": "genuine", "score": 0.05},
        {"audio_type": "genuine", "score": 0.06},
        {"audio_type": "tts_clone", "score": 0.9},
        {"audio_type": "tts_clone", "score": 0.95},
        {"audio_type": "offline_vc", "score": 0.055},  # overlaps genuine
        {"audio_type": "live_vc", "score": 0.1},  # missed
    ]
    out = per_attack_metrics(records)
    assert set(out) == {"overall", "tts_clone", "offline_vc", "live_vc"}
    assert out["overall"]["n_genuine"] == 2
    assert out["overall"]["n_spoof"] == 4
    assert out["tts_clone"]["n_spoof"] == 2
    # live_vc vs the two genuine: EER on [0.05, 0.06] vs [0.1] -> 0
    assert out["live_vc"]["eer_pct"] == pytest_approx(0.0, tol=1e-6)
    # offline_vc single spoof at 0.055 vs genuine {0.05, 0.06}: FPR crosses
    # FNR at threshold 0.0575 where both equal 1/2 -> EER 50%
    assert out["offline_vc"]["eer_pct"] == pytest_approx(50.0, tol=1e-6)


def test_channel_delta():
    baseline = {
        "overall": {"eer_pct": 5.0},
        "tts_clone": {"eer_pct": 4.0},
        "offline_vc": {"eer_pct": 6.0},
    }
    degraded = {
        "overall": {"eer_pct": 8.0},
        "tts_clone": {"eer_pct": 9.0},
        "offline_vc": {"eer_pct": 7.0},
    }
    delta = channel_delta(baseline, degraded)
    assert delta["overall"] == 3.0
    assert delta["tts_clone"] == 5.0
    assert delta["offline_vc"] == 1.0
    assert channel_delta(baseline, None)["overall"] is None


# ------------------------------------------------------------------ runner ---

def run_all(verbose: bool = False) -> int:
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = []
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failures.append(name)
            print(f"FAIL: {name}")
            traceback.print_exc()
        else:
            print(f"PASS: {name}" if verbose else f"ok   {name}")
    print()
    if failures:
        print(f"{len(failures)}/{len(tests)} test(s) FAILED: {', '.join(failures)}")
        return 1
    print(f"All {len(tests)} tests passed (synthetic fixtures, no recordings required).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audio-branch synthetic tests.")
    parser.add_argument("--dry-run", action="store_true",
                        help="explicit synthetic-fixture mode (no recordings, no model)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    return run_all(verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
