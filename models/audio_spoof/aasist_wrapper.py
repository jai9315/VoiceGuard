#!/usr/bin/env python3
"""
AASIST / AASIST-L inference wrapper for VoiceGuard's audio authenticity branch.

Wraps the official clovaai/aasist architecture (vendored in aasist_model.py)
with the exact upstream preprocessing and logit convention:

- 16 kHz mono float32 waveform; 8 kHz input is automatically resampled.
- Fixed 64,600-sample (~4.04 s) window; shorter clips are tile-repeat
  padded (same np.tile scheme as the upstream data_utils.pad()).
- Output logits: batch_out[:, 0] = spoof logit, batch_out[:, 1] = bona fide
  logit (ASVspoof2019 LA class order, matching upstream evaluation).

Provides:
- AASISTWrapper: load/preprocess/score one clip or a batch.
- AudioSpoofResult: structured single-clip result.
- score_stream(): rolling-window streaming scorer for live detection delay.

Runs on a 4 GB VRAM GPU; falls back to CPU when CUDA is unavailable.
Requires: torch (and the vendored aasist_model.py). Weights are fetched
with download_weights.py (or auto-downloaded on first use).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - handled at score time
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

# The vendored architecture is imported lazily inside AASISTWrapper so that
# the torch-free helpers (padding, windowing, logit mapping) stay importable
# without a torch installation.

if torch is not None:
    _no_grad = torch.no_grad
else:

    def _no_grad():  # type: ignore[misc]
        """No-op replacement for torch.no_grad() when torch is absent."""

        def decorator(fn):
            return fn

        return decorator

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
AASIST_WEIGHTS = WEIGHTS_DIR / "AASIST.pth"
AASIST_L_WEIGHTS = WEIGHTS_DIR / "AASIST-L.pth"

WINDOW_SAMPLES = 64600  # 4.0375 s @ 16 kHz (upstream ASVspoof2019 LA cut)
TARGET_SR = 16000

MODEL_CONFIGS = {
    # Architecture hyperparameters from the official config/AASIST.conf.
    "aasist": {
        "architecture": "AASIST",
        "nb_samp": 64600,
        "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
        "gat_dims": [64, 32],
        "pool_ratios": [0.5, 0.7, 0.5, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
    # config/AASIST-L.conf: same Model class, lighter dims (~85k params).
    "aasist-l": {
        "architecture": "AASIST-L",
        "nb_samp": 64600,
        "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
        "gat_dims": [24, 32],
        "pool_ratios": [0.4, 0.5, 0.7, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
}


@dataclass
class AudioSpoofResult:
    """Structured output of scoring one audio clip.

    Convention: the model's column 0 is the spoof logit, column 1 is the
    bona fide logit (ASVspoof2019 LA order). ``spoof_prob`` is the softmax
    probability of the spoof class over [spoof, bonafide].
    """

    bonafide_logit: float
    spoof_prob: float
    latency_ms: float
    window_count: int
    model_variant: str
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "bonafide_logit": self.bonafide_logit,
            "spoof_prob": self.spoof_prob,
            "latency_ms": self.latency_ms,
            "window_count": self.window_count,
            "model_variant": self.model_variant,
            **self.extras,
        }


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Polyphase resample to 16 kHz (handles 8 kHz narrowband input)."""
    if sr == TARGET_SR:
        return audio
    if torch is None:
        raise RuntimeError(
            f"torch is required for resampling ({sr} Hz -> {TARGET_SR} Hz): "
            f"{_TORCH_IMPORT_ERROR}"
        )
    tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    resampled = F.interpolate(
        tensor.unsqueeze(0).unsqueeze(0),
        size=int(round(len(tensor) * TARGET_SR / sr)),
        mode="linear",
        align_corners=False,
    )
    return resampled.squeeze().cpu().numpy()


def pad_tile_repeat(audio: np.ndarray, target: int = WINDOW_SAMPLES) -> np.ndarray:
    """Tile-repeat padding to exactly `target` samples (upstream pad scheme).

    Shorter clips are repeated end-to-end until the target length is
    reached and then truncated. Longer clips are truncated to the first
    `target` samples.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = len(audio)
    if n == 0:
        raise ValueError("cannot pad an empty waveform")
    if n >= target:
        return audio[:target]
    repeats = int(np.ceil(target / n))
    tiled = np.tile(audio, repeats)[:target]
    return tiled


def rolling_window_schedule(
    n_samples: int, window_samples: int = WINDOW_SAMPLES, hop_samples: int = 16000
) -> list[tuple[int, int]]:
    """(start, end) clip ranges for a rolling-window stream.

    Windows are placed every `hop_samples` from 0 while the full window
    fits in the audio; a final window anchored at the end is appended when
    the tail would otherwise go unscored. If the audio is shorter than
    one window, a single window (0, window_samples) is returned (the
    caller tile-repeat pads the chunk before scoring).
    """
    if n_samples <= 0:
        raise ValueError("empty waveform")
    if n_samples <= window_samples:
        return [(0, window_samples)]
    starts = list(range(0, n_samples - window_samples + 1, hop_samples))
    windows = [(s, s + window_samples) for s in starts]
    tail_start = n_samples - window_samples
    if tail_start > windows[-1][0]:
        windows.append((tail_start, n_samples))
    return windows


def logits_to_result(
    logits: np.ndarray,
    latency_ms: float,
    window_count: int,
    model_variant: str,
) -> AudioSpoofResult:
    """Map a (2,) logit vector to an AudioSpoofResult.

    Logit convention (ASVspoof2019 LA order): index 0 = spoof, index 1 =
    bona fide. ``spoof_prob`` is the softmax probability of the spoof
    class over [spoof, bona_fide].
    """
    row = np.asarray(logits, dtype=np.float32).reshape(-1)[:2]
    spoof_logit, bona_logit = float(row[0]), float(row[1])
    exp = np.exp(np.array([spoof_logit, bona_logit], dtype=np.float64))
    spoof_prob = float(exp[0] / exp.sum())
    return AudioSpoofResult(
        bonafide_logit=bona_logit,
        spoof_prob=spoof_prob,
        latency_ms=latency_ms,
        window_count=window_count,
        model_variant=model_variant,
        extras={"spoof_logit": spoof_logit},
    )


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as a mono float32 waveform (uses the wave module)."""
    import wave

    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV (sample width {sw})")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch).mean(axis=1)
    return samples, sr


class AASISTWrapper:
    """Inference wrapper for AASIST / AASIST-L.

    Args:
        variant: "aasist" or "aasist-l".
        weights_path: explicit checkpoint path; defaults to
            models/audio_spoof/weights/{AASIST,AASIST-L}.pth.
        device: "cuda", "cpu", or None (auto: CUDA when available).
        auto_download: fetch the official checkpoint if missing.
        on_log: optional callable(str) for progress messages.
    """

    def __init__(
        self,
        variant: str = "aasist",
        weights_path: str | Path | None = None,
        device: str | None = None,
        auto_download: bool = True,
        on_log: Callable[[str], None] | None = None,
    ):
        if torch is None:
            raise RuntimeError(
                f"torch is required for AASIST inference: {_TORCH_IMPORT_ERROR}"
            )
        if variant not in MODEL_CONFIGS:
            raise ValueError(
                f"unknown variant '{variant}' (choose from {sorted(MODEL_CONFIGS)})"
            )
        self.variant = variant
        self.on_log = on_log or (lambda msg: None)

        weights_path = Path(
            weights_path
            or (AASIST_L_WEIGHTS if variant == "aasist-l" else AASIST_WEIGHTS)
        )
        if not weights_path.exists():
            if auto_download:
                from . import download_weights

                self.on_log(f"weights missing -> downloading {weights_path.name}")
                download_weights.download_weights(variant, dest_dir=weights_path.parent)
            else:
                raise FileNotFoundError(
                    f"{weights_path} not found; run "
                    f"python models/audio_spoof/download_weights.py"
                )

        self.device = self._resolve_device(device)
        from .aasist_model import Model  # lazy: keeps module import torch-free

        self.model = Model(MODEL_CONFIGS[variant]).to(self.device)
        state = torch.load(str(weights_path), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.weights_path = str(weights_path)
        self.on_log(
            f"{variant} loaded from {weights_path.name} on {self.device}"
            f" ({sum(p.numel() for p in self.model.parameters()):,} params)"
        )

    @staticmethod
    def _resolve_device(device: str | None) -> torch.device:
        if device is not None:
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return dev
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def preprocess(self, audio: np.ndarray | str | Path, sr: int | None = None) -> np.ndarray:
        """Load (if path), resample to 16 kHz, and tile-repeat pad to 64,600."""
        if isinstance(audio, (str, Path)):
            audio, sr = load_wav(audio)
        if sr is None:
            raise ValueError("sample rate must be given for array input")
        if sr != TARGET_SR:
            audio = resample_to_16k(audio, sr)
        return pad_tile_repeat(audio)

    @_no_grad()
    def _forward(self, batch: np.ndarray) -> np.ndarray:
        """Run the model on a (B, 64600) batch; returns (B, 2) logits.

        Upstream convention: the model is called with (B, T) and unsqueezes
        the channel dim internally; column 1 of the output is the bona fide
        logit (as used by upstream evaluation.py).
        """
        tensor = torch.from_numpy(batch.astype(np.float32))  # (B, T)
        tensor = tensor.to(self.device)
        _, logits = self.model(tensor)
        return logits.detach().cpu().numpy()

    @_no_grad()
    def score_audio(
        self, audio: np.ndarray | str | Path, sr: int | None = None
    ) -> AudioSpoofResult:
        """Score one clip (single 64,600-sample window)."""
        waveform = self.preprocess(audio, sr)
        start = time.perf_counter()
        logits = self._forward(waveform.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - start) * 1000.0
        return logits_to_result(logits, latency_ms, 1, self.variant)

    @_no_grad()
    def score_batch(
        self, waveforms: list[np.ndarray]
    ) -> list[AudioSpoofResult]:
        """Score a batch of pre-padded (B, 64600) waveforms in one pass."""
        batch = np.stack([w.astype(np.float32) for w in waveforms])
        start = time.perf_counter()
        logits = self._forward(batch)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return [
            logits_to_result(row, latency_ms, 1, self.variant) for row in logits
        ]


def score_stream(
    audio: np.ndarray | str | Path,
    sr: int | None = None,
    window_sec: float = 4.0375,
    hop_sec: float = 1.0,
    wrapper: AASISTWrapper | None = None,
    variant: str = "aasist",
) -> list[dict]:
    """Rolling-window streaming scorer.

    Slides a fixed `window_sec` window across the clip with `hop_sec`
    hops, scoring each window independently. Window boundaries are
    tile-repeat padded when they extend past the end of the audio (so a
    short clip still yields exactly one window).

    Returns a list of per-window dicts:
        {window_index, start_sec, end_sec, bonafide_logit, spoof_prob,
         latency_ms, model_variant}
    The timestamps let the live app measure real-time detection delay.

    Args:
        audio: waveform array (with `sr`) or a WAV path.
        sr: sample rate (required for array input).
        window_sec: analysis window length in seconds (default 4.0375 =
            the 64,600-sample upstream window).
        hop_sec: hop between windows in seconds.
        wrapper: an existing AASISTWrapper to reuse; one is created if
            None (using `variant`).
        variant: model variant used when `wrapper` is None.
    """
    if wrapper is None:
        wrapper = AASISTWrapper(variant)
    if isinstance(audio, (str, Path)):
        audio, sr = load_wav(audio)
    if sr is None:
        raise ValueError("sample rate must be given for array input")
    if sr != TARGET_SR:
        audio = resample_to_16k(audio, sr)

    win = max(1, int(round(window_sec * TARGET_SR)))
    hop = max(1, int(round(hop_sec * TARGET_SR)))
    n = len(audio)
    if n == 0:
        raise ValueError("cannot score an empty waveform")

    results = []
    for i, (start, end) in enumerate(
        rolling_window_schedule(n, win, hop)
    ):
        chunk = audio[start:end]
        if len(chunk) < win:
            chunk = pad_tile_repeat(chunk, win)
        start_t = time.perf_counter()
        logits = wrapper._forward(chunk.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - start_t) * 1000.0
        result = logits_to_result(logits, latency_ms, 1, wrapper.variant)
        results.append(
            {
                "window_index": i,
                "start_sec": start / TARGET_SR,
                "end_sec": end / TARGET_SR,
                "bonafide_logit": result.bonafide_logit,
                "spoof_prob": result.spoof_prob,
                "latency_ms": result.latency_ms,
                "model_variant": result.model_variant,
            }
        )
    return results


def is_model_available(variant: str = "aasist") -> tuple[bool, str]:
    """Check whether torch and the requested checkpoint are present."""
    if torch is None:
        return False, f"torch not installed ({_TORCH_IMPORT_ERROR})"
    path = AASIST_L_WEIGHTS if variant == "aasist-l" else AASIST_WEIGHTS
    if not path.exists():
        return False, f"weights not found at {path} (run download_weights.py)"
    return True, "ready"
