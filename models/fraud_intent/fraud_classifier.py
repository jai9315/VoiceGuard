#!/usr/bin/env python3
"""
Multi-label fraud-intent classifiers for VoiceGuard.

Two backends over the 8 VoiceGuard fraud labels:

    SAFE_CONTEXT, IDENTITY_CLAIM, URGENCY_PRESSURE, SECRECY_PRESSURE,
    CREDENTIAL_REQUEST, PAYMENT_REQUEST, REMOTE_ACCESS_REQUEST,
    HARMFUL_ACTION

- HeuristicFraudClassifier: deterministic, zero-GPU backend driven by
  critical_span_extractor.py (span -> label mapping + negation-flip
  handling). Lets E2/E3 be verified before fine-tuning completes.
- XLMRFraudClassifier: wraps xlm-roberta-base with lazy torch/transformers
  import, FP16 inference, and CPU fallback, returning FraudPrediction.

Both return a structured FraudPrediction dataclass.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .critical_span_extractor import (
    CriticalSpan,
    CriticalSpanExtractor,
    REQUEST_SPAN_TYPES,
    extract_spans,
)

# 8 VoiceGuard fraud labels
LABELS = [
    "SAFE_CONTEXT",
    "IDENTITY_CLAIM",
    "URGENCY_PRESSURE",
    "SECRECY_PRESSURE",
    "CREDENTIAL_REQUEST",
    "PAYMENT_REQUEST",
    "REMOTE_ACCESS_REQUEST",
    "HARMFUL_ACTION",
]

# Labels that, when active, indicate a scam
SCAM_LABELS = {
    "CREDENTIAL_REQUEST",
    "PAYMENT_REQUEST",
    "REMOTE_ACCESS_REQUEST",
    "HARMFUL_ACTION",
}

# span_type -> label(s) mapping used by the heuristic backend
_SPAN_LABEL_MAP = {
    "IDENTITY_CLAIM": ["IDENTITY_CLAIM"],
    "CREDENTIAL_REQUEST": ["CREDENTIAL_REQUEST"],
    "PAYMENT_REQUEST": ["PAYMENT_REQUEST"],
    "REMOTE_ACCESS_REQUEST": ["REMOTE_ACCESS_REQUEST"],
    "URGENCY_SECRECY": ["URGENCY_PRESSURE", "SECRECY_PRESSURE"],
}


@dataclass
class FraudPrediction:
    """Structured output of a fraud classifier."""

    label_probs: dict[str, float]
    active_labels: list[str]
    is_scam: bool
    risk_score: float
    latency_ms: float
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label_probs": self.label_probs,
            "active_labels": self.active_labels,
            "is_scam": self.is_scam,
            "risk_score": self.risk_score,
            "latency_ms": self.latency_ms,
            **self.extras,
        }


def _negation_flips_request(
    neg_start: int, neg_end: int, req_start: int, req_end: int, window: int = 40
) -> bool:
    """True if a negation cue applies to a request span.

    A negation flips a request when it overlaps the request span, or sits
    immediately before it (within `window` chars) with no clause boundary
    in between.
    """
    if neg_end <= req_start:
        gap = req_start - neg_end
        if gap <= window:
            return True
        return False
    if neg_start < req_end and neg_end > req_start:
        return True
    return False


class HeuristicFraudClassifier:
    """Deterministic, zero-GPU fraud classifier.

    Driven by critical_span_extractor.py: extracted spans map to labels,
    and negation cues flip (deactivate) request labels they apply to.

    Args:
        threshold: probability cutoff for an active label (default 0.5).
        extractor: an optional CriticalSpanExtractor to reuse.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        extractor: CriticalSpanExtractor | None = None,
    ):
        self.threshold = threshold
        self.extractor = extractor or CriticalSpanExtractor()

    @staticmethod
    def _negated_labels(
        spans: list[CriticalSpan],
    ) -> set[str]:
        """Labels whose request spans are negated (flipped off)."""
        negations = [s for s in spans if s.span_type == "NEGATION"]
        flipped: set[str] = set()
        for span in spans:
            if span.span_type not in REQUEST_SPAN_TYPES:
                continue
            for neg in negations:
                if _negation_flips_request(
                    neg.char_start, neg.char_end, span.char_start, span.char_end
                ):
                    flipped.add(span.span_type)
                    break
        return flipped

    def predict(
        self, transcript: str, word_timestamps=None
    ) -> FraudPrediction:
        start = time.perf_counter()
        spans = self.extractor.extract(transcript, word_timestamps)
        flipped = self._negated_labels(spans)

        label_probs: dict[str, float] = {label: 0.0 for label in LABELS}
        for span in spans:
            if span.span_type in _SPAN_LABEL_MAP:
                if span.span_type in flipped:
                    continue  # negation flip deactivates the request
                for label in _SPAN_LABEL_MAP[span.span_type]:
                    label_probs[label] = max(label_probs[label], 0.85)

        # HARMFUL_ACTION: any harmful request active (not negated)
        harmful = any(
            label_probs[label] >= self.threshold
            for label in ("PAYMENT_REQUEST", "REMOTE_ACCESS_REQUEST",
                          "CREDENTIAL_REQUEST")
        )
        if harmful:
            label_probs["HARMFUL_ACTION"] = max(
                label_probs["HARMFUL_ACTION"], 0.9)

        # SAFE_CONTEXT: no scam-relevant label active
        risky_active = any(
            label_probs[label] >= self.threshold for label in SCAM_LABELS
        )
        if not risky_active:
            label_probs["SAFE_CONTEXT"] = 1.0

        active_labels = [
            label for label in LABELS if label_probs[label] >= self.threshold
        ]
        is_scam = any(label in SCAM_LABELS for label in active_labels)
        risk_score = min(1.0, sum(label_probs[l] for l in SCAM_LABELS))
        latency_ms = (time.perf_counter() - start) * 1000.0

        return FraudPrediction(
            label_probs=label_probs,
            active_labels=active_labels,
            is_scam=is_scam,
            risk_score=risk_score,
            latency_ms=latency_ms,
            extras={"spans": [s.to_dict() for s in spans]},
        )


class XLMRFraudClassifier:
    """xlm-roberta-base multi-label fraud classifier.

    Lazy torch/transformers import; FP16 inference on CUDA with automatic
    CPU fallback. Loads a fine-tuned checkpoint (from train_icfd.py) or
    builds the architecture with a fresh head.

    Args:
        model_path: path to a fine-tuned checkpoint; if None, builds
            xlm-roberta-base with a fresh 8-label head (untrained).
        num_labels: number of labels (default 8).
        device: "cuda", "cpu", or None (auto: CUDA when available).
        fp16: use FP16 autocast on CUDA.
        threshold: probability cutoff for active labels (default 0.5).
        on_log: optional callable(str) for progress messages.
    """

    def __init__(
        self,
        model_path: str | None = None,
        num_labels: int = 8,
        device: str | None = None,
        fp16: bool = True,
        threshold: float = 0.5,
        on_log: Callable[[str], None] | None = None,
    ):
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"torch/transformers are required for XLMRFraudClassifier: {exc}"
            ) from exc

        self.torch = torch
        self.num_labels = num_labels
        self.threshold = threshold
        self.fp16 = fp16 and torch.cuda.is_available()
        self.on_log = on_log or (lambda msg: None)

        self.device = self._resolve_device(device, torch)
        self.tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path or "xlm-roberta-base",
            num_labels=num_labels,
            problem_type="multi_label_classification",
        ).to(self.device)
        if model_path is None:
            self.on_log(
                "WARNING: no checkpoint provided - XLMRFraudClassifier uses an "
                "untrained head; run train_icfd.py for real predictions."
            )
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str | None, torch) -> "torch.device":
        if device is not None:
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return dev
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict(self, transcript: str, word_timestamps=None) -> FraudPrediction:
        torch = self.torch
        start = time.perf_counter()
        inputs = self.tokenizer(
            transcript, return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            if self.fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(**inputs).logits
                logits = logits.float()
            else:
                logits = self.model(**inputs).logits
            probs = torch.sigmoid(logits)[0].cpu().numpy()

        label_probs = {
            label: float(probs[i]) for i, label in enumerate(LABELS[: self.num_labels])
        }
        active_labels = [
            label for label, p in label_probs.items() if p >= self.threshold
        ]
        is_scam = any(label in SCAM_LABELS for label in active_labels)
        risk_score = min(1.0, sum(label_probs[l] for l in SCAM_LABELS if l in label_probs))
        latency_ms = (time.perf_counter() - start) * 1000.0
        return FraudPrediction(
            label_probs=label_probs,
            active_labels=active_labels,
            is_scam=is_scam,
            risk_score=risk_score,
            latency_ms=latency_ms,
        )


def get_classifier(
    backend: str = "heuristic", **kwargs
) -> HeuristicFraudClassifier | XLMRFraudClassifier:
    """Factory: 'heuristic' (zero-GPU) or 'xlmr' (needs torch/transformers)."""
    if backend == "heuristic":
        return HeuristicFraudClassifier(**kwargs)
    if backend == "xlmr":
        return XLMRFraudClassifier(**kwargs)
    raise ValueError(f"unknown backend '{backend}' (choose 'heuristic' or 'xlmr')")


def is_xlmr_available() -> tuple[bool, str]:
    """Check whether torch/transformers are importable for the XLMR backend."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"torch/transformers not installed ({exc})"
    return True, "ready"
