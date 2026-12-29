#!/usr/bin/env python3
"""
Uncertainty-aware cross-layer decision policy for VoiceGuard.

Receives four independent evidence signals  E = {A, F, I, U}:

- A  (Audio authenticity):  spoof_prob, is_available
- F  (Fraud intent):        FraudPrediction + extracted CriticalSpans
- I  (Identity status):     VERIFIED | UNVERIFIED | FAILED
                             Strictly decoupled: a low spoof score must NEVER
                             turn UNVERIFIED into VERIFIED.
- U  (Uncertainty):         calibrated critical-span confidence + optional
                             N-best disagreement flag on NEGATION / AMOUNT /
                             request spans.

Produces a deterministic DecisionResult covering all cases:

    NORMAL, VERIFY, CAUTION_VOICE, WARN_FRAUD, CRITICAL_ALERT,
    UNABLE_TO_VERIFY

Pure Python (no torch/GPU required).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IDENTITY_VERIFIED = "VERIFIED"
IDENTITY_UNVERIFIED = "UNVERIFIED"
IDENTITY_FAILED = "FAILED"
IDENTITIES = {IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_FAILED}

# fraud labels that constitute a sensitive / harmful request
REQUEST_LABELS = {"CREDENTIAL_REQUEST", "PAYMENT_REQUEST", "REMOTE_ACCESS_REQUEST"}
# span types whose ambiguity can flip a categorical decision
AMBIGUITY_SPAN_TYPES = {
    "NEGATION", "AMOUNT",
    "CREDENTIAL_REQUEST", "PAYMENT_REQUEST", "REMOTE_ACCESS_REQUEST",
}

# decision actions
NORMAL = "NORMAL"
VERIFY = "VERIFY"
CAUTION_VOICE = "CAUTION_VOICE"
WARN_FRAUD = "WARN_FRAUD"
CRITICAL_ALERT = "CRITICAL_ALERT"
UNABLE_TO_VERIFY = "UNABLE_TO_VERIFY"
ACTIONS = [NORMAL, VERIFY, CAUTION_VOICE, WARN_FRAUD, CRITICAL_ALERT,
           UNABLE_TO_VERIFY]

# severity scale (0 = no concern, 4 = highest)
SEVERITY = {
    NORMAL: 0,
    CAUTION_VOICE: 1,
    VERIFY: 2,
    UNABLE_TO_VERIFY: 2,
    WARN_FRAUD: 3,
    CRITICAL_ALERT: 4,
}

# actions that mean "raise a fraud alert" (used for binary metric mapping)
ALERT_ACTIONS = {WARN_FRAUD, CRITICAL_ALERT}


# ---------------------------------------------------------------------------
# Signal dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AudioEvidence:
    """A: audio authenticity."""

    spoof_prob: float = 0.0
    is_available: bool = True

    @property
    def is_synthetic(self) -> bool:
        return bool(self.is_available and self.spoof_prob >= 0.5)


@dataclass
class UncertaintyEvidence:
    """U: ASR / critical-span uncertainty."""

    critical_span_confidence: float = 1.0
    nbest_disagreement: bool = False
    ambiguous_span_types: list[str] = field(default_factory=list)


@dataclass
class FraudEvidence:
    """F: fraud-intent prediction + extracted critical spans."""

    prediction: object            # FraudPrediction (or duck-typed)
    spans: list = field(default_factory=list)  # list[CriticalSpan]

    @property
    def is_scam(self) -> bool:
        return bool(getattr(self.prediction, "is_scam", False))

    @property
    def risk_score(self) -> float:
        return float(getattr(self.prediction, "risk_score", 0.0))

    @property
    def active_labels(self) -> list[str]:
        return list(getattr(self.prediction, "active_labels", []))

    @property
    def has_sensitive_request(self) -> bool:
        return any(label in REQUEST_LABELS for label in self.active_labels)

    @property
    def has_critical_span(self) -> bool:
        return any(
            getattr(s, "span_type", None) in AMBIGUITY_SPAN_TYPES
            for s in self.spans
        )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class DecisionResult:
    """Structured output of the decision policy."""

    action: str
    severity: int
    reasons: list[str]
    evidence_summary: dict
    recommended_user_action: str
    is_scam: bool = False   # derived: True only for fraud-alert actions

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "severity": self.severity,
            "reasons": self.reasons,
            "evidence_summary": self.evidence_summary,
            "recommended_user_action": self.recommended_user_action,
            "is_scam": self.is_scam,
        }


# ---------------------------------------------------------------------------
# Policy engine
# ---------------------------------------------------------------------------

class PolicyEngine:
    """Deterministic cross-layer decision policy.

    Args:
        audio_threshold: spoof_prob above this is treated as synthetic.
        fraud_threshold: risk_score above this is treated as high fraud risk
            (in addition to the classifier's is_scam flag).
        uncertainty_threshold: calibrated critical-span confidence below this
            is treated as ambiguous.
    """

    def __init__(
        self,
        audio_threshold: float = 0.5,
        fraud_threshold: float = 0.5,
        uncertainty_threshold: float = 0.6,
    ):
        self.audio_threshold = audio_threshold
        self.fraud_threshold = fraud_threshold
        self.uncertainty_threshold = uncertainty_threshold

    # -- identity (strictly decoupled) ------------------------------------
    def enforce_decoupled_identity(self, identity: str) -> str:
        """Return the identity status unchanged.

        Identity is an independent channel: audio authenticity (A) must never
        modify it. This explicit method documents and enforces that a low
        spoof score can never upgrade UNVERIFIED to VERIFIED.
        """
        if identity not in IDENTITIES:
            raise ValueError(f"invalid identity '{identity}' (choose from {IDENTITIES})")
        return identity

    # -- core policy ------------------------------------------------------
    def decide(
        self,
        audio: AudioEvidence,
        fraud: FraudEvidence,
        identity: str,
        uncertainty: UncertaintyEvidence,
    ) -> DecisionResult:
        identity = self.enforce_decoupled_identity(identity)

        # A: audio layer (decoupled from identity)
        synthetic = bool(audio.is_available and audio.spoof_prob >= self.audio_threshold)
        genuine = not synthetic

        # F: fraud layer
        high_fraud = bool(fraud.is_scam or fraud.risk_score >= self.fraud_threshold)
        sensitive_request = fraud.has_sensitive_request

        # U: uncertainty gate on critical spans
        has_critical_span = fraud.has_critical_span
        ambiguous = (
            has_critical_span
            and (
                uncertainty.critical_span_confidence < self.uncertainty_threshold
                or uncertainty.nbest_disagreement
            )
        )

        # Base deterministic decision from A, F, I.
        reasons: list[str] = []
        if high_fraud:
            reasons.append(
                f"fraud risk is high (is_scam={fraud.is_scam}, "
                f"risk_score={fraud.risk_score:.2f})"
            )
        if synthetic:
            reasons.append(
                f"audio flagged synthetic (spoof_prob={audio.spoof_prob:.2f})"
            )
        elif genuine:
            reasons.append(
                f"audio assessed genuine (spoof_prob={audio.spoof_prob:.2f})"
            )
        if sensitive_request:
            reasons.append(f"sensitive request present ({fraud.active_labels})")

        if high_fraud and synthetic:
            action = CRITICAL_ALERT
        elif high_fraud:
            # Verified identities can be compromised -> still warn on fraud.
            action = WARN_FRAUD
            if identity == IDENTITY_VERIFIED:
                reasons.append(
                    "identity is VERIFIED but verified identities can be "
                    "compromised, so fraud warning still applies"
                )
        elif synthetic:
            action = CAUTION_VOICE
        elif sensitive_request and identity != IDENTITY_VERIFIED:
            action = VERIFY
        elif sensitive_request and identity == IDENTITY_FAILED:
            action = VERIFY
            reasons.append("identity verification FAILED; verify before acting")
        else:
            action = NORMAL
            reasons.append(
                f"identity={identity}, no sensitive request, low fraud risk"
            )

        # Uncertainty gate: don't take a hard categorical action on an
        # ambiguous critical span; request clarification instead.
        if ambiguous and (high_fraud or sensitive_request) and action in {
            CRITICAL_ALERT, WARN_FRAUD, VERIFY
        }:
            action = UNABLE_TO_VERIFY
            reasons.append(
                "critical span has low calibrated confidence / N-best "
                "disagreement; avoiding categorical decision flip, requesting "
                "clarification or independent verification"
            )

        severity = SEVERITY[action]
        is_scam = action in ALERT_ACTIONS

        evidence_summary = {
            "audio": {
                "spoof_prob": round(audio.spoof_prob, 4),
                "is_available": audio.is_available,
                "is_synthetic": synthetic,
            },
            "fraud": {
                "is_scam": fraud.is_scam,
                "risk_score": round(fraud.risk_score, 4),
                "active_labels": fraud.active_labels,
                "has_sensitive_request": sensitive_request,
                "high_fraud": high_fraud,
            },
            "identity": identity,
            "uncertainty": {
                "critical_span_confidence": round(
                    uncertainty.critical_span_confidence, 4
                ),
                "nbest_disagreement": uncertainty.nbest_disagreement,
                "ambiguous": ambiguous,
                "ambiguous_span_types": uncertainty.ambiguous_span_types,
            },
        }

        return DecisionResult(
            action=action,
            severity=severity,
            reasons=reasons,
            evidence_summary=evidence_summary,
            recommended_user_action=_recommended_action(action),
            is_scam=is_scam,
        )

    def decide_from_inputs(
        self,
        spoof_prob: float,
        is_available: bool,
        prediction,
        spans: Iterable = (),
        identity: str = IDENTITY_UNVERIFIED,
        critical_span_confidence: float = 1.0,
        nbest_disagreement: bool = False,
        ambiguous_span_types: Iterable[str] = (),
    ) -> DecisionResult:
        """Convenience wrapper that builds the signal dataclasses."""
        return self.decide(
            AudioEvidence(spoof_prob=spoof_prob, is_available=is_available),
            FraudEvidence(prediction=prediction, spans=list(spans)),
            identity,
            UncertaintyEvidence(
                critical_span_confidence=critical_span_confidence,
                nbest_disagreement=nbest_disagreement,
                ambiguous_span_types=list(ambiguous_span_types),
            ),
        )


def _recommended_action(action: str) -> str:
    return {
        NORMAL: "Continue the call normally; no action required.",
        CAUTION_VOICE: (
            "Proceed with caution: the voice appears manipulated/synthetic. "
            "Do not act on sensitive requests without independent verification."
        ),
        VERIFY: (
            "Verify the caller's identity through an independent channel "
            "before sharing any credentials or making any payment."
        ),
        WARN_FRAUD: (
            "Treat as a likely fraud attempt. Do not share credentials, make "
            "payments, or grant remote access; terminate or report the call."
        ),
        CRITICAL_ALERT: (
            "Critical alert: synthetic audio combined with fraud signals. "
            "Do not act; disconnect immediately and report the call."
        ),
        UNABLE_TO_VERIFY: (
            "Critical span is uncertain. Request the caller to repeat the "
            "key detail clearly or verify through an independent channel "
            "before deciding."
        ),
    }[action]
