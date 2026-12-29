"""
Uniform ASR adapter interface for the VoiceGuard ASR feasibility gate.

Every candidate ASR backend is wrapped in an ASRAdapter subclass that
returns a common ASRResult, so benchmark_asr.py can compare them without
knowing their internals. Adapters must be defensive: if a dependency or
API key is missing, is_available() reports it and the benchmark skips
that adapter instead of crashing.

Adapters shipped here:
  - AI4Bharat30MAdapter       AI4Bharat 30M real-time Indic STT Conformer
                              (WebSocket streaming client; Indic-native)
  - IndicConformer600MAdapter AI4Bharat IndicConformer-600M via
                              HuggingFace (Indic-native; exposes CTC
                              token posteriors)
  - WhisperSmallAdapter       openai/whisper-small local baseline.
                              NOT Indic-native - sanity-check reference only.
  - NullAdapter               returns empty transcripts; harness testing only.

token_confidences are per-token probabilities in [0, 1] (higher = more
confident). They are NOT necessarily calibrated - see
has_calibrated_confidence. n_best_hypotheses is a list of alternative
transcripts when the backend genuinely exposes them.
"""

from __future__ import annotations

import os
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ASRResult:
    """Uniform result returned by every ASR adapter."""

    transcript: str
    latency_ms: float
    supports_streaming: bool
    token_confidences: list[float] | None = None
    n_best_hypotheses: list[str] | None = None


class ASRAdapter(ABC):
    """Base class for pluggable ASR backends."""

    name: str = "base"
    supports_streaming: bool = False
    has_calibrated_confidence: bool = False
    has_genuine_nbest: bool = False
    indic_native: bool = False
    baseline: bool = False  # True for non-Indic-native sanity baselines

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (available, reason). reason is '' when available."""

    @abstractmethod
    def transcribe(self, audio_path: Path, language: str) -> ASRResult:
        """Transcribe one WAV file. language is 'te-en' or 'hi-en'."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def read_wav_16k(path: Path):
    """Read a WAV file as float32 mono samples at 16 kHz (numpy array).

    Resamples linearly if the file is not already 16 kHz, so adapters
    work identically on audio_clean/ and audio_8khz/.
    """
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        n_frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(n_frames)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(samples) > 0:
        n_new = max(1, int(len(samples) * 16000 / rate))
        x_old = np.linspace(0.0, 1.0, len(samples))
        x_new = np.linspace(0.0, 1.0, n_new)
        samples = np.interp(x_new, x_old, samples)
    return samples


def _pcm16_bytes(samples) -> bytes:
    import numpy as np

    return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------

class AI4Bharat30MAdapter(ASRAdapter):
    """AI4Bharat 30M real-time Indic STT Conformer via WebSocket streaming.

    Env:
      AI4BHARAT_WS_URL   WebSocket endpoint (default wss://asr.ai4bharat.org)

    NOTE: the exact message schema is versioned by the AI4Bharat service;
    verify against current docs if the connection is refused. The client
    below streams 16 kHz PCM16 chunks and collects final transcripts.
    """

    name = "ai4bharat-30m-conformer"
    supports_streaming = True
    indic_native = True

    def __init__(self, ws_url: str | None = None) -> None:
        self.ws_url = ws_url or os.environ.get(
            "AI4BHARAT_WS_URL", "wss://asr.ai4bharat.org")

    def is_available(self) -> tuple[bool, str]:
        try:
            import websockets  # noqa: F401
        except ImportError:
            return False, "websockets not installed (pip install websockets)"
        if not self.ws_url:
            return False, "AI4BHARAT_WS_URL not set"
        return True, ""

    def transcribe(self, audio_path: Path, language: str) -> ASRResult:
        import asyncio
        import json

        import websockets

        lang = {"te-en": "te", "hi-en": "hi"}.get(language, language)
        samples = read_wav_16k(audio_path)
        pcm = _pcm16_bytes(samples)

        async def _run() -> str:
            async with websockets.connect(self.ws_url) as ws:
                await ws.send(json.dumps({"language": lang, "sample_rate": 16000}))
                chunk = 3200  # 100 ms of 16 kHz mono PCM16
                for i in range(0, len(pcm), chunk):
                    await ws.send(pcm[i:i + chunk])
                await ws.send(json.dumps({"type": "end"}))
                parts: list[str] = []
                async for msg in ws:
                    try:
                        data = json.loads(msg)
                    except (TypeError, ValueError):
                        continue
                    text = data.get("transcription") or data.get("text") or ""
                    if text:
                        parts.append(text)
                    if data.get("final") or data.get("type") == "final":
                        break
                return " ".join(parts).strip()

        t0 = time.perf_counter()
        transcript = asyncio.run(_run())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            transcript=transcript,
            latency_ms=latency_ms,
            supports_streaming=True,
        )


class IndicConformer600MAdapter(ASRAdapter):
    """AI4Bharat IndicConformer-600M via HuggingFace (transformers).

    Env:
      INDIC_CONFORMER_MODEL  HF repo id
                             (default: ai4bharat/indic-conformer-600m)

    Exposes CTC token posteriors as token_confidences (uncalibrated).
    A NeMo-based loader is an alternative if the HF checkpoint is not
    transformers-compatible - see README.
    """

    name = "indic-conformer-600m-hf"
    supports_streaming = False
    indic_native = True

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.environ.get(
            "INDIC_CONFORMER_MODEL", "ai4bharat/indic-conformer-600m")
        self._processor = None
        self._model = None

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False, "torch/transformers not installed (use .venv_ml)"
        return True, ""

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForCTC, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForCTC.from_pretrained(self.model_id)
            self._model.eval()

    def transcribe(self, audio_path: Path, language: str) -> ASRResult:
        import torch

        self._load()
        audio = read_wav_16k(audio_path)
        inputs = self._processor(audio, sampling_rate=16000, return_tensors="pt")

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self._model(**inputs).logits
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = torch.softmax(logits, dim=-1)[0]
        conf, ids = probs.max(dim=-1)

        tokenizer = self._processor.tokenizer
        blank_id = getattr(tokenizer, "pad_token_id", 0) or 0

        # CTC collapse: drop blanks and repeats of the previous raw token.
        kept_ids: list[int] = []
        kept_conf: list[float] = []
        prev_raw = -1
        for token_id, c in zip(ids.tolist(), conf.tolist()):
            if token_id != blank_id and token_id != prev_raw:
                kept_ids.append(token_id)
                kept_conf.append(float(c))
            prev_raw = token_id

        try:
            transcript = tokenizer.decode(kept_ids)
        except Exception:
            transcript = ""
        return ASRResult(
            transcript=transcript.strip(),
            latency_ms=latency_ms,
            supports_streaming=False,
            token_confidences=kept_conf or None,
        )


class WhisperSmallAdapter(ASRAdapter):
    """openai/whisper-small local baseline.

    WARNING: NOT Indic-native. Whisper is a multilingual model but was not
    trained specifically for Indic code-switched speech; it is included
    strictly as a sanity-check reference for the gate, not as a candidate.
    Exposes per-token log-probs (as probabilities) via generate(scores).
    """

    name = "whisper-small-baseline"
    supports_streaming = False
    indic_native = False
    baseline = True

    def __init__(self, model_id: str = "openai/whisper-small") -> None:
        self.model_id = model_id
        self._processor = None
        self._model = None

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False, "torch/transformers not installed (use .venv_ml)"
        return True, ""

    def _load(self) -> None:
        if self._model is None:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            self._processor = WhisperProcessor.from_pretrained(self.model_id)
            self._model = WhisperForConditionalGeneration.from_pretrained(self.model_id)
            self._model.eval()

    def transcribe(self, audio_path: Path, language: str) -> ASRResult:
        import math

        import torch

        self._load()
        audio = read_wav_16k(audio_path)
        inputs = self._processor(audio, sampling_rate=16000, return_tensors="pt")

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._model.generate(
                **inputs, output_scores=True, return_dict_in_generate=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        seq = out.sequences[0]
        transcript = self._processor.decode(seq, skip_special_tokens=True).strip()

        # scores[i] is the logit vector that produced seq[i + 1].
        confidences: list[float] = []
        for step, step_logits in enumerate(out.scores):
            token_id = int(seq[step + 1])
            piece = self._processor.tokenizer.decode([token_id])
            if not piece.strip() or piece.startswith("<|"):
                continue
            logprobs = torch.log_softmax(step_logits[0], dim=-1)
            confidences.append(math.exp(float(logprobs[token_id])))

        return ASRResult(
            transcript=transcript,
            latency_ms=latency_ms,
            supports_streaming=False,
            token_confidences=confidences or None,
        )


class NullAdapter(ASRAdapter):
    """Harness sanity check: always returns an empty transcript.

    Use with: python benchmark_asr.py --adapters null
    to validate the benchmark pipeline before real models are installed.
    """

    name = "null-echo"

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def transcribe(self, audio_path: Path, language: str) -> ASRResult:
        return ASRResult(transcript="", latency_ms=0.0, supports_streaming=False)


ADAPTER_CLASSES: dict[str, type[ASRAdapter]] = {
    "ai4bharat-30m": AI4Bharat30MAdapter,
    "indic-conformer-600m": IndicConformer600MAdapter,
    "whisper-small": WhisperSmallAdapter,
    "null": NullAdapter,
}


def build_adapters(names: str | None = None) -> list[tuple[str, ASRAdapter]]:
    """Instantiate adapters by registry key (comma-separated names)."""
    if names:
        keys = [n.strip() for n in names.split(",") if n.strip()]
    else:
        keys = list(ADAPTER_CLASSES)
    adapters: list[tuple[str, ASRAdapter]] = []
    for key in keys:
        cls = ADAPTER_CLASSES.get(key)
        if cls is None:
            raise ValueError(
                f"Unknown adapter '{key}'. Available: {sorted(ADAPTER_CLASSES)}")
        adapters.append((key, cls()))
    return adapters
