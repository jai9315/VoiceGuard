#!/usr/bin/env python3
"""
Memory-safe asynchronous pipeline workers for the VoiceGuard backend.

Three cooperating stages per call session:

- Worker A (Audio Authenticity): consumes 4.04 s windows from the session's
  ring buffer and runs AASIST (or a lightweight mock when VOICEGUARD_MODE=
  demo / no GPU). Emits `audio_update`.

- Worker B (ASR + Fraud + Critical Spans): consumes ASR events, runs the
  selected streaming ASR adapter (or a deterministic demo transcript
  injector), extracts critical spans, and runs the fraud classifier
  (XLMR, falling back cleanly to Heuristic). Emits `transcript_update`.

- Decision Fusion: feeds {A, F, I, U} into the PolicyEngine and emits
  `decision_update` + `latency_metrics`.

Queues use asyncio.Queue with backpressure and **drop-oldest** semantics
when overloaded, so 4 GB VRAM never OOMs or lags behind live audio.

Pure Python + NumPy (no torch/GPU required); the real AASIST / XLMR paths
activate automatically when torch + weights are available.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import numpy as np

# Repo root on path when run directly.
import sys
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.audio_spoof.aasist_wrapper import (  # noqa: E402
    AASISTWrapper, AudioSpoofResult, is_model_available,
)
from models.fraud_intent.critical_span_extractor import (  # noqa: E402
    CriticalSpanExtractor,
)
from models.fraud_intent.fraud_classifier import (  # noqa: E402
    get_classifier, is_xlmr_available,
)
from models.decision_engine.calibration import ConfidenceCalibrator  # noqa: E402
from models.decision_engine.policy_engine import PolicyEngine  # noqa: E402

EPS = 1e-7
TARGET_SR = 16000


# ---------------------------------------------------------------------------
# Queue helpers (backpressure / drop-oldest)
# ---------------------------------------------------------------------------

def put_drop_oldest(queue: asyncio.Queue, item: Any) -> None:
    """Put an item, dropping the oldest if the queue is full."""
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        queue.put_nowait(item)


# ---------------------------------------------------------------------------
# Audio authenticity backends
# ---------------------------------------------------------------------------

class MockAudioBackend:
    """Lightweight deterministic audio authenticity backend.

    Returns a configurable spoof_prob (driven by session.mock_spoof_prob)
    so the full pipeline can run without a GPU. Used when VOICEGUARD_MODE=
    demo or no torch/AASIST weights are available.
    """

    def __init__(self, variant: str = "mock"):
        self.variant = variant

    def score(self, window: np.ndarray, spoof_prob: float = 0.0) -> AudioSpoofResult:
        t0 = time.perf_counter()
        spoof = float(np.clip(spoof_prob, 0.0, 1.0))
        bona = float(np.log((1.0 - spoof + EPS) / (spoof + EPS)))
        result = AudioSpoofResult(
            bonafide_logit=bona,
            spoof_prob=spoof,
            latency_ms=0.0,
            window_count=1,
            model_variant=self.variant,
            extras={"backend": "mock"},
        )
        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        return result


class RealAudioBackend:
    """Real AASIST backend wrapping AASISTWrapper."""

    def __init__(self, variant: str = "aasist-l"):
        self.wrapper = AASISTWrapper(variant)
        self.variant = variant

    def score(self, window: np.ndarray, spoof_prob: float = 0.0) -> AudioSpoofResult:
        t0 = time.perf_counter()
        result = self.wrapper.score_audio(window, sr=TARGET_SR)
        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        return result


def get_audio_backend(demo_mode: bool = False):
    """Pick a real AASIST backend if available, else the mock."""
    if not demo_mode:
        try:
            avail, _ = is_model_available("aasist-l")
            if avail:
                return RealAudioBackend("aasist-l")
        except Exception:
            pass
    return MockAudioBackend()


# ---------------------------------------------------------------------------
# ASR adapters
# ---------------------------------------------------------------------------

class DemoTranscriptInjector:
    """Deterministic ASR adapter used when no streaming ASR is wired in.

    Returns a configurable default transcript for each audio event so the
    live WebSocket path still produces transcripts + decisions. A real
    streaming ASR adapter would implement the same `transcribe` interface.
    """

    def __init__(self, default_text: str = "hello how are you"):
        self.default_text = default_text

    def transcribe(self, chunk: np.ndarray, session) -> list[dict]:
        return [{
            "text": self.default_text,
            "asr_confidence": 0.9,
            "n_best_disagreement": False,
        }]


# ---------------------------------------------------------------------------
# Fraud backend
# ---------------------------------------------------------------------------

def get_fraud_backend(threshold: float = 0.5):
    """XLMR when a checkpoint/GPU is available, else Heuristic."""
    try:
        ok, _ = is_xlmr_available()
        if ok:
            return get_classifier("xlmr", threshold=threshold)
    except Exception:
        pass
    return get_classifier("heuristic", threshold=threshold)


# ---------------------------------------------------------------------------
# SIH demo scenarios
# ---------------------------------------------------------------------------

DEMO_SCENARIOS: dict[str, dict] = {
    "demo_1_normal": {
        "spoof_prob": 0.1, "identity": "VERIFIED",
        "transcript": "Hello, how are you today? The weather is nice.",
        "asr_confidence": 0.95, "n_best_disagreement": False,
        "expected_action": "NORMAL",
    },
    "demo_2_genuine_scam": {
        "spoof_prob": 0.1, "identity": "UNVERIFIED",
        "transcript": "Share your OTP now, it is urgent.",
        "asr_confidence": 0.9, "n_best_disagreement": False,
        "expected_action": "WARN_FRAUD",
    },
    "demo_3_cloned_benign": {
        "spoof_prob": 0.9, "identity": "VERIFIED",
        "transcript": "Hello, how are you today? Nice to meet you.",
        "asr_confidence": 0.9, "n_best_disagreement": False,
        "expected_action": "CAUTION_VOICE",
    },
    "demo_4_compressed_scam": {
        "spoof_prob": 0.9, "identity": "UNVERIFIED",
        "transcript": "Install anydesk and share your OTP now.",
        "asr_confidence": 0.85, "n_best_disagreement": False,
        "expected_action": "CRITICAL_ALERT",
    },
    "demo_5_asr_ambiguity": {
        "spoof_prob": 0.1, "identity": "UNVERIFIED",
        "transcript": "Share your OTP now",
        "asr_confidence": 0.3, "n_best_disagreement": True,
        "expected_action": "UNABLE_TO_VERIFY",
    },
}


# ---------------------------------------------------------------------------
# Pipeline workers
# ---------------------------------------------------------------------------

class PipelineWorkers:
    """Runs Worker A + Worker B + decision fusion for a session."""

    def __init__(
        self,
        audio_backend=None,
        asr_adapter=None,
        fraud_backend=None,
        span_extractor: CriticalSpanExtractor | None = None,
        policy: PolicyEngine | None = None,
        calibrator: ConfidenceCalibrator | None = None,
    ):
        self.audio_backend = audio_backend or get_audio_backend()
        self.asr_adapter = asr_adapter or DemoTranscriptInjector()
        self.fraud_backend = fraud_backend or get_fraud_backend()
        self.span_extractor = span_extractor or CriticalSpanExtractor()
        self.policy = policy or PolicyEngine()
        self.calibrator = calibrator

    # -- lifecycle --------------------------------------------------------
    async def start(self, session) -> None:
        session.running = True
        session.task_handles = [
            asyncio.create_task(self._worker_a(session)),
            asyncio.create_task(self._worker_b(session)),
        ]

    async def stop(self, session) -> None:
        session.running = False
        tasks = session.task_handles
        session.task_handles = []
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # -- feeding ----------------------------------------------------------
    def feed_audio(self, session, chunk: np.ndarray, feed_asr: bool = True) -> None:
        """Route remote caller audio into the ring buffer (Worker A).

        If feed_asr is True, also enqueue the chunk for Worker B's ASR
        adapter (live WebSocket path). For demo replay, call with
        feed_asr=False so only Worker A runs.
        """
        session.push_remote_audio(chunk)
        session.audio_event.set()
        if feed_asr:
            put_drop_oldest(session.asr_queue, {"kind": "audio", "chunk": chunk})

    def feed_transcript(self, session, text: str, asr_confidence: float = 1.0,
                        n_best_disagreement: bool = False) -> None:
        """Directly inject a transcript segment (demo / deterministic path)."""
        put_drop_oldest(session.asr_queue, {
            "kind": "transcript", "text": text,
            "asr_confidence": asr_confidence,
            "n_best_disagreement": n_best_disagreement,
        })

    # -- Worker A --------------------------------------------------------
    async def _worker_a(self, session) -> None:
        while session.running:
            try:
                await session.audio_event.wait()
            except asyncio.CancelledError:
                break
            session.audio_event.clear()
            if session.audio_samples_count - session.last_window_end < session.hop_samples:
                continue
            window = session.remote_window()
            t0 = time.perf_counter()
            try:
                result = self.audio_backend.score(window, session.mock_spoof_prob)
            except Exception as exc:
                session.latency.record("audio", 0.0)
                session.emit("audio_update", {"error": str(exc)})
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0
            session.latency.record("audio", latency_ms)
            session.last_window_end = session.audio_samples_count
            payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
            session.latest_audio_result = payload
            session.emit("audio_update", payload)
            session._bump("audio")

    # -- Worker B + decision fusion --------------------------------------
    async def _worker_b(self, session) -> None:
        while session.running:
            try:
                evt = await session.asr_queue.get()
            except asyncio.CancelledError:
                break

            segments: list[dict] = []
            if evt.get("kind") == "audio":
                try:
                    segments = self.asr_adapter.transcribe(
                        evt.get("chunk", np.zeros(0)), session
                    )
                except Exception:
                    segments = []
            else:  # "transcript"
                segments = [evt]

            for seg in segments:
                text = (seg.get("text") or "").strip()
                if not text:
                    continue
                try:
                    self._process_segment(session, text, seg)
                except Exception as exc:
                    session.emit("decision_update", {
                        "error": str(exc), "action": "ERROR"
                    })
                    session._bump("decision")

    def _process_segment(self, session, text: str, seg: dict) -> None:
        t0 = time.perf_counter()
        spans = self.span_extractor.extract(text)
        fraud_pred = self.fraud_backend.predict(text)
        session.latency.record("fraud", (time.perf_counter() - t0) * 1000.0)

        session.append_transcript(text)
        session.add_spans([s.to_dict() for s in spans])
        session.latest_fraud_prediction = fraud_pred.to_dict()
        # keep object references so identity re-check can re-run the policy
        session.last_fraud_obj = fraud_pred
        session.last_spans_obj = list(spans)

        # Uncertainty evidence (calibrated critical-span confidence).
        conf = float(seg.get("asr_confidence", 1.0))
        if self.calibrator is not None:
            conf = float(self.calibrator.transform([conf])[0])
        nbest_disagreement = bool(seg.get("n_best_disagreement", False))
        session.last_uncertainty = {
            "conf": conf,
            "nbest": nbest_disagreement,
            "ambiguous": [
                s.span_type for s in spans
                if s.span_type in ("NEGATION", "AMOUNT", "CREDENTIAL_REQUEST",
                                   "PAYMENT_REQUEST", "REMOTE_ACCESS_REQUEST")
            ],
        }

        # Audio evidence (A signal) - from latest audio result if present.
        spoof = session.mock_spoof_prob
        if session.latest_audio_result:
            spoof = float(session.latest_audio_result.get(
                "spoof_prob", session.mock_spoof_prob))

        decision = self.policy.decide_from_inputs(
            spoof_prob=spoof,
            is_available=True,
            prediction=fraud_pred,
            spans=spans,
            identity=session.identity_status,
            critical_span_confidence=conf,
            nbest_disagreement=nbest_disagreement,
        )
        session.latest_decision = decision.to_dict()

        session.emit("transcript_update", {
            "text": text,
            "spans": [s.to_dict() for s in spans],
        })
        session.emit("decision_update", decision.to_dict())
        session.emit("latency_metrics", session.latency.summary())
        session._bump("decision")

    # -- demo replay ------------------------------------------------------
    async def run_demo(self, session, demo_id: str) -> dict:
        """Replay a SIH demo through the exact same event pipeline."""
        if demo_id not in DEMO_SCENARIOS:
            raise ValueError(
                f"unknown demo_id '{demo_id}' "
                f"(choose from {sorted(DEMO_SCENARIOS)})"
            )
        cfg = DEMO_SCENARIOS[demo_id]
        session.demo_id = demo_id
        session.mock_spoof_prob = cfg["spoof_prob"]
        session.identity_status = cfg["identity"]

        # 1) Push audio so Worker A emits audio_update (feed_asr=False so
        #    Worker B does not also fire from the audio chunk).
        chunk = np.zeros(session.hop_samples, dtype=np.float32)
        ver = session.audio_version
        self.feed_audio(session, chunk, feed_asr=False)
        await session.wait_for_audio(ver + 1, timeout=5.0)

        # 2) Inject the scripted transcript -> fraud + decision.
        dver = session.decision_version
        self.feed_transcript(
            session, cfg["transcript"],
            asr_confidence=cfg["asr_confidence"],
            n_best_disagreement=cfg["n_best_disagreement"],
        )
        await session.wait_for_decision(dver + 1, timeout=5.0)

        # 3) Drain captured events.
        events = []
        while not session.event_queue.empty():
            events.append(session.event_queue.get_nowait())

        return {
            "demo_id": demo_id,
            "events": events,
            "decision": session.latest_decision,
            "expected_action": cfg["expected_action"],
        }
