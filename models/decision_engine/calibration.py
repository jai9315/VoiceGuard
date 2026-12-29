#!/usr/bin/env python3
"""
ASR confidence calibration for the VoiceGuard decision engine.

Provides two calibration methods over raw ASR / span log-probabilities
(or probabilities):

- Temperature scaling: p' = sigmoid(logit(p) / T). Fit a single
  temperature T on the dev split to minimise NLL. Exact for two-way
  confidence scores (spoof/bona, correct/incorrect).
- Platt scaling: p' = sigmoid(a * z + b) where z = logit(p). Fit
  (a, b) via L2-regularised logistic regression on the dev split.

Both methods are fit strictly on the `dev` split and must never see the
`test` split. Expected Calibration Error (ECE) is computed before and
after calibration so we can verify whether B2 (calibrated confidence
gating) is valid to run.

Calibration parameters can be saved/loaded to JSON.

Pure NumPy (no torch/GPU required).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS = 1e-7
METHODS = ("temperature", "platt", "identity")


def _clip(probs: np.ndarray) -> np.ndarray:
    return np.clip(probs, EPS, 1.0 - EPS)


def _logit(probs: np.ndarray) -> np.ndarray:
    probs = _clip(np.asarray(probs, dtype=float))
    return np.log(probs / (1.0 - probs))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    # numerically stable
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def compute_ece(probs, labels, n_bins: int = 10) -> float:
    """Expected Calibration Error.

    Bins `probs` into `n_bins` equal-width bins over [0, 1] and averages
    the absolute gap between mean confidence and mean accuracy per bin,
    weighted by the bin's share of samples.

    Args:
        probs: predicted probabilities (calibrated or raw).
        labels: 0/1 ground truth (1 = correct / event present).
        n_bins: number of equal-width confidence bins.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    n = len(probs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs > lo) & (probs <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def _nll(probs, labels) -> float:
    probs = _clip(np.asarray(probs, dtype=float))
    labels = np.asarray(labels, dtype=float)
    return float(-np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))


def _fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """Fit temperature T by golden-section search minimising NLL."""
    def nll(T: float) -> float:
        return _nll(_sigmoid(z / T), y)

    lo, hi = 1e-3, 100.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(100):
        if hi - lo < 1e-5:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = nll(d)
    return (lo + hi) / 2.0


def _fit_platt(z: np.ndarray, y: np.ndarray,
               l2: float = 1e-3, lr: float = 0.5,
               iters: int = 5000) -> tuple[float, float, float, float]:
    """Fit Platt (a, b) via L2 logistic regression on standardised logits.

    Returns (a, b, z_mean, z_std) so transform can standardise consistently.
    """
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    z_mean = float(z.mean())
    z_std = float(z.std()) or 1.0
    zs = (z - z_mean) / z_std
    X = np.column_stack([zs, np.ones_like(zs)])
    n = len(zs)
    w = np.zeros(2, dtype=float)
    for _ in range(iters):
        p = _sigmoid(X @ w)
        grad = X.T @ (p - y) / n + l2 * w
        w -= lr * grad
    a, b = float(w[0]), float(w[1])
    # clamp a to avoid extreme extrapolation
    a = float(np.clip(a, -50.0, 50.0))
    return a, b, z_mean, z_std


@dataclass
class CalibrationResult:
    """Outcome of a calibration fit."""

    method: str
    params: dict
    ece_before: float
    ece_after: float
    n_samples: int

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "params": self.params,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "n_samples": self.n_samples,
        }


class ConfidenceCalibrator:
    """Fit / apply ASR confidence calibration.

    Args:
        method: "temperature", "platt", or "identity".
        n_bins: number of bins for ECE computation.
    """

    def __init__(self, method: str = "temperature", n_bins: int = 10):
        if method not in METHODS:
            raise ValueError(f"unknown method '{method}' (choose from {METHODS})")
        self.method = method
        self.n_bins = n_bins
        self.params: dict = {}
        self.ece_before: float | None = None
        self.ece_after: float | None = None

    # -- fit ---------------------------------------------------------------
    def fit(self, scores, labels) -> CalibrationResult:
        """Fit on the dev split only.

        Args:
            scores: raw ASR confidences (probabilities in [0, 1]) or
                log-probabilities (negative). Both are accepted; if values
                are <= 0 they are treated as log-probabilities and exponentiated.
            labels: 0/1 ground truth (1 = the ASR output was correct / the
                event was present), used both for fitting and ECE.
        """
        probs = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=float)
        if len(probs) != len(y):
            raise ValueError("scores and labels must have the same length")
        # accept log-probabilities
        if probs.size and float(probs.min()) <= 0.0:
            probs = np.exp(probs)
        probs = _clip(probs)

        z = _logit(probs)
        self.ece_before = compute_ece(probs, y, self.n_bins)

        if self.method == "identity":
            self.params = {}
        elif self.method == "temperature":
            T = _fit_temperature(z, y)
            self.params = {"temperature": T}
        elif self.method == "platt":
            a, b, z_mean, z_std = _fit_platt(z, y)
            self.params = {"a": a, "b": b, "z_mean": z_mean, "z_std": z_std}

        calibrated = self.transform(probs)
        self.ece_after = compute_ece(calibrated, y, self.n_bins)

        return CalibrationResult(
            method=self.method,
            params=self.params,
            ece_before=self.ece_before,
            ece_after=self.ece_after,
            n_samples=int(len(y)),
        )

    # -- transform ---------------------------------------------------------
    def transform(self, scores) -> np.ndarray:
        """Apply the fitted calibration to raw confidences."""
        probs = np.asarray(scores, dtype=float)
        if probs.size and float(probs.min()) <= 0.0:
            probs = np.exp(probs)
        probs = _clip(probs)
        z = _logit(probs)
        if self.method == "identity":
            return probs
        if self.method == "temperature":
            T = self.params["temperature"]
            return _sigmoid(z / T)
        if self.method == "platt":
            a = self.params["a"]
            b = self.params["b"]
            z_mean = self.params["z_mean"]
            z_std = self.params["z_std"]
            zs = (z - z_mean) / z_std
            return _sigmoid(a * zs + b)
        raise ValueError(f"unknown method '{self.method}'")

    # -- io ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "n_bins": self.n_bins,
            "params": self.params,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ConfidenceCalibrator":
        cal = cls(method=payload["method"], n_bins=payload.get("n_bins", 10))
        cal.params = payload.get("params", {})
        cal.ece_before = payload.get("ece_before")
        cal.ece_after = payload.get("ece_after")
        return cal

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ConfidenceCalibrator":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls.from_dict(payload)


def is_calibration_valid(calibrator: ConfidenceCalibrator,
                         improvement_threshold: float = 0.0) -> bool:
    """Whether calibration is valid to use for B2 gating.

    True when ECE after calibration does not exceed ECE before (i.e.
    calibration did not degrade calibration), and the calibrator was fit.
    """
    if calibrator.ece_after is None or calibrator.ece_before is None:
        return False
    return calibrator.ece_after <= calibrator.ece_before + improvement_threshold
