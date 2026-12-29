#!/usr/bin/env python3
"""
Baselines B0-B4 for the VoiceGuard Phase 4 evaluation.

All baselines run on identical streaming windows and the same classifier
thresholds, so their decisions are directly comparable:

- B0: Human reference transcript + fraud classifier (upper bound)
- B1: First-best streaming ASR + fraud classifier (production baseline)
- B2: Calibrated ASR confidence threshold gating
- B3: Genuine N-best consensus + fraud classifier
      (skips gracefully and logs a note if n_best_hypotheses is None;
       never fabricates N-best by paraphrasing)
- B4: Proposed multi-signal uncertainty-aware policy (policy_engine.py)

Each baseline returns a BaselineResult with a binary is_scam flag for
metric computation.

Pure Python (no torch/GPU required); works with any fraud classifier
exposed via the `predict(text) -> object` interface (e.g.
HeuristicFraudClassifier).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from models.decision_engine.calibration import ConfidenceCalibrator
from models.decision_engine.policy_engine import (
    ALERT_ACTIONS,
    AudioEvidence,
    FraudEvidence,
    PolicyEngine,
    UncertaintyEvidence,
)

BASELINES = ["B0", "B1", "B2", "B3", "B4"]


@dataclass
class Window:
    """A single decision point (streaming window / turn)."""

    reference: str
    hypothesis: str
    n_best: list[str] | None = None
    spans: list = field(default_factory=list)
    asr_confidence: float = 1.0
    spoof_prob: float = 0.0
    audio_available: bool = True
    identity: str = "UNVERIFIED"
    critical_span_confidence: float = 1.0
    nbest_disagreement: bool = False
    ambiguous_span_types: list[str] = field(default_factory=list)


@dataclass
class BaselineResult:
    """Outcome of one baseline on one window."""

    baseline: str
    is_scam: bool
    action: str
    skipped: bool = False
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline,
            "is_scam": self.is_scam,
            "action": self.action,
            "skipped": self.skipped,
            "detail": self.detail,
        }


class BaselineRunner:
    """Runs B0-B4 over a single Window.

    Args:
        predict: callable(text) -> object with .is_scam (a fraud classifier).
        calibrator: fitted ConfidenceCalibrator (for B2).
        policy: a PolicyEngine (for B4).
        conf_threshold: calibrated confidence below which B2 suppresses the
            fraud alert (gating).
    """

    def __init__(
        self,
        predict: Callable[[str], object],
        calibrator: ConfidenceCalibrator | None = None,
        policy: PolicyEngine | None = None,
        conf_threshold: float = 0.6,
    ):
        self.predict = predict
        self.calibrator = calibrator
        self.policy = policy or PolicyEngine()
        self.conf_threshold = conf_threshold

    # -- individual baselines ----------------------------------------------
    def _b0(self, w: Window) -> BaselineResult:
        pred = self.predict(w.reference)
        return BaselineResult("B0", bool(pred.is_scam), "B0",
                              detail="human reference transcript")

    def _b1(self, w: Window) -> BaselineResult:
        pred = self.predict(w.hypothesis)
        return BaselineResult("B1", bool(pred.is_scam), "B1",
                              detail="first-best streaming ASR")

    def _b2(self, w: Window) -> BaselineResult:
        # Calibrated ASR confidence threshold gating.
        if self.calibrator is None:
            # Without a calibrator, fall back to raw confidence gating.
            conf = w.asr_confidence
        else:
            conf = float(self.calibrator.transform([w.asr_confidence])[0])
        pred = self.predict(w.hypothesis)
        is_scam = bool(pred.is_scam)
        if conf < self.conf_threshold:
            # Low calibrated confidence -> suppress the alert (gating).
            return BaselineResult(
                "B2", False, "B2",
                detail=f"suppressed: calibrated_conf={conf:.3f} < "
                       f"{self.conf_threshold:.3f}",
            )
        return BaselineResult(
            "B2", is_scam, "B2",
            detail=f"calibrated_conf={conf:.3f} >= {self.conf_threshold:.3f}",
        )

    def _b3(self, w: Window) -> BaselineResult:
        # Genuine N-best consensus; skip gracefully if N-best absent.
        if w.n_best is None or len(w.n_best) == 0:
            return BaselineResult(
                "B3", False, "B3", skipped=True,
                detail="n_best_hypotheses is None - skipped (no fabrication)",
            )
        votes = [bool(self.predict(hyp).is_scam) for hyp in w.n_best]
        consensus = sum(votes) > len(votes) / 2
        return BaselineResult(
            "B3", consensus, "B3",
            detail=f"N-best consensus {sum(votes)}/{len(votes)}",
        )

    def _b4(self, w: Window) -> BaselineResult:
        pred = self.predict(w.hypothesis)
        result = self.policy.decide_from_inputs(
            spoof_prob=w.spoof_prob,
            is_available=w.audio_available,
            prediction=pred,
            spans=w.spans,
            identity=w.identity,
            critical_span_confidence=w.critical_span_confidence,
            nbest_disagreement=w.nbest_disagreement,
            ambiguous_span_types=w.ambiguous_span_types,
        )
        return BaselineResult(
            "B4", result.is_scam, result.action,
            detail=f"policy={result.action}",
        )

    # -- all --------------------------------------------------------------
    def run(self, w: Window) -> dict[str, BaselineResult]:
        """Run every baseline on a window; returns {baseline: BaselineResult}."""
        return {
            "B0": self._b0(w),
            "B1": self._b1(w),
            "B2": self._b2(w),
            "B3": self._b3(w),
            "B4": self._b4(w),
        }

    def run_one(self, baseline: str, w: Window) -> BaselineResult:
        runners = {
            "B0": self._b0, "B1": self._b1, "B2": self._b2,
            "B3": self._b3, "B4": self._b4,
        }
        if baseline not in runners:
            raise ValueError(f"unknown baseline '{baseline}' (choose from {BASELINES})")
        return runners[baseline](w)


def is_alert(result: BaselineResult) -> bool:
    """Whether a baseline result raises a fraud alert."""
    return bool(result.is_scam)
