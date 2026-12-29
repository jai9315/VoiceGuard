#!/usr/bin/env python3
"""
Call session management for the VoiceGuard real-time backend.

A CallSession holds all live-call state:
- session_id, call_start_ts, identity_status (default UNVERIFIED)
- rolling transcript history + extracted critical spans
- latest AudioSpoofResult, latest FraudPrediction, latest DecisionResult
- per-stage latency tracking (P95 reporting)
- a bounded ring buffer for the rolling 4.04 s (64,600-sample @ 16 kHz)
  AASIST window with configurable hop (default 1.0 s)

Critically, the session isolates the **remote caller's** audio track from
the **local recipient's** audio track: only remote caller audio is routed
into the AI detection branches (ring buffer / AASIST / ASR).

Pure Python + NumPy (no torch/GPU required).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TARGET_SR = 16000
WINDOW_SAMPLES = 64600          # 4.0375 s @ 16 kHz (upstream ASVspoof2019 LA)
HOP_SAMPLES = 16000             # 1.0 s hop
DEFAULT_BUFFER_SECONDS = 10.0

IDENTITY_VERIFIED = "VERIFIED"
IDENTITY_UNVERIFIED = "UNVERIFIED"
IDENTITY_FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Bounded ring buffer for the AASIST analysis window
# ---------------------------------------------------------------------------

class RingBuffer:
    """Fixed-capacity circular buffer of PCM samples.

    Holds the most recent `capacity_samples` samples. Used to accumulate the
    rolling 4.04 s window consumed by Worker A (Audio Authenticity).
    """

    def __init__(self, capacity_samples: int, dtype=np.float32):
        self.buf = np.zeros(capacity_samples, dtype=dtype)
        self.write_idx = 0
        self.total_written = 0
        self.count = 0            # number of valid samples currently stored
        self.capacity = capacity_samples

    def push(self, samples) -> int:
        """Append samples; returns the new total sample count."""
        samples = np.asarray(samples, dtype=self.buf.dtype).ravel()
        n = len(samples)
        if n == 0:
            return self.total_written
        # write in one or two segments if wrapping
        end = self.write_idx + n
        if end <= self.capacity:
            self.buf[self.write_idx:end] = samples
        else:
            first = self.capacity - self.write_idx
            self.buf[self.write_idx:] = samples[:first]
            second = n - first
            self.buf[:second] = samples[first:]
        self.write_idx = (self.write_idx + n) % self.capacity
        self.total_written += n
        self.count = min(self.count + n, self.capacity)
        return self.total_written

    def get_window(self, window_samples: int) -> np.ndarray:
        """Return the most recent `window_samples` samples (tile-padded if short)."""
        if self.count < window_samples:
            # not enough audio yet: tile-repeat pad like AASIST preprocessing
            valid = self._valid()
            return self._pad_tile_repeat(valid, window_samples)
        # walk back from the write pointer to grab the most recent window
        end = self.write_idx
        start = (end - window_samples) % self.capacity
        if start < end:
            return self.buf[start:end].copy()
        # wrapped
        return np.concatenate([self.buf[start:], self.buf[:end]]).copy()

    def _valid(self) -> np.ndarray:
        if self.count >= self.capacity:
            return self.buf.copy()
        if self.write_idx == 0:
            return self.buf[:self.count].copy()
        # valid region wraps: [write_idx .. end) + [0 .. remainder)
        tail = self.buf[self.write_idx:]
        head = self.buf[: self.count - len(tail)]
        return np.concatenate([tail, head]) if len(head) else tail.copy()

    @staticmethod
    def _pad_tile_repeat(audio: np.ndarray, target: int) -> np.ndarray:
        if len(audio) == 0:
            return np.zeros(target, dtype=np.float32)
        reps = int(np.ceil(target / len(audio)))
        padded = np.tile(audio, reps)
        return padded[:target]


# ---------------------------------------------------------------------------
# Latency tracking
# ---------------------------------------------------------------------------

class LatencyTracker:
    """Per-stage latency samples with P95 reporting."""

    def __init__(self, max_samples: int = 500):
        self.max_samples = max_samples
        self._samples: dict[str, list[float]] = {}

    def record(self, stage: str, latency_ms: float) -> None:
        lst = self._samples.setdefault(stage, [])
        lst.append(float(latency_ms))
        if len(lst) > self.max_samples:
            del lst[: len(lst) - self.max_samples]

    def p95(self, stage: str) -> float:
        samples = self._samples.get(stage, [])
        if not samples:
            return 0.0
        return float(np.percentile(samples, 95))

    def summary(self) -> dict:
        return {
            stage: {
                "p95_ms": round(self.p95(stage), 3),
                "count": len(self._samples.get(stage, [])),
            }
            for stage in self._samples
        }


# ---------------------------------------------------------------------------
# Call session
# ---------------------------------------------------------------------------

@dataclass
class CallSession:
    """All state for one live call."""

    session_id: str
    call_start_ts: float
    identity_status: str = IDENTITY_UNVERIFIED
    window_samples: int = WINDOW_SAMPLES
    hop_samples: int = HOP_SAMPLES
    buffer_capacity: int = int(DEFAULT_BUFFER_SECONDS * TARGET_SR)

    # rolling transcript + spans
    transcript_history: list[str] = field(default_factory=list)
    critical_spans: list[dict] = field(default_factory=list)

    # latest pipeline outputs
    latest_audio_result: dict | None = None
    latest_fraud_prediction: dict | None = None
    latest_decision: dict | None = None
    # object references for policy re-evaluation (identity re-check)
    last_fraud_obj: object | None = None
    last_spans_obj: list = field(default_factory=list)
    last_uncertainty: dict = field(default_factory=dict)

    # audio ring buffer + remote/local track isolation
    remote_buffer: RingBuffer = field(init=False)
    local_buffer: RingBuffer = field(init=False)
    audio_samples_count: int = 0          # remote (detection) samples
    local_samples_count: int = 0          # recipient samples (isolated)
    last_window_end: int = 0

    # async plumbing
    audio_queue: asyncio.Queue = field(init=False)
    asr_queue: asyncio.Queue = field(init=False)
    event_queue: asyncio.Queue = field(init=False)   # emitted events (capture)
    ws_clients: set = field(default_factory=set)

    # versioning / events for deterministic waiting
    audio_version: int = 0
    decision_version: int = 0
    audio_event: asyncio.Event = field(init=False)
    decision_event: asyncio.Event = field(init=False)

    # latency
    latency: LatencyTracker = field(default_factory=LatencyTracker)

    # demo / mock configuration
    mock_spoof_prob: float = 0.0
    demo_id: str | None = None
    running: bool = False
    task_handles: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.remote_buffer = RingBuffer(self.buffer_capacity)
        self.local_buffer = RingBuffer(self.buffer_capacity)
        self.audio_queue = asyncio.Queue(maxsize=256)
        self.asr_queue = asyncio.Queue(maxsize=256)
        self.event_queue = asyncio.Queue(maxsize=1024)
        self.audio_event = asyncio.Event()
        self.decision_event = asyncio.Event()

    # -- remote vs local track isolation ----------------------------------
    def push_remote_audio(self, samples) -> int:
        """Route remote caller audio into the AI detection branches.

        Only remote caller audio reaches the ring buffer / AASIST / ASR.
        Local recipient audio is never fed to detection.
        """
        n = self.remote_buffer.push(samples)
        self.audio_samples_count = self.remote_buffer.total_written
        return n

    def push_local_audio(self, samples) -> int:
        """Store recipient audio in an isolated buffer (not used by detection)."""
        n = self.local_buffer.push(samples)
        self.local_samples_count = self.local_buffer.total_written
        return n

    def remote_window(self) -> np.ndarray:
        return self.remote_buffer.get_window(self.window_samples)

    # -- transcript --------------------------------------------------------
    def append_transcript(self, text: str) -> None:
        if text:
            self.transcript_history.append(text)

    def add_spans(self, spans: list[dict]) -> None:
        for s in spans:
            # avoid duplicate identical spans in the rolling history
            if s not in self.critical_spans:
                self.critical_spans.append(s)

    # -- event emission ---------------------------------------------------
    def emit(self, event_type: str, payload: dict) -> dict:
        event = {"type": event_type, "session_id": self.session_id, **payload}
        self.event_queue.put_nowait(event)
        return event

    def _bump(self, kind: str) -> None:
        if kind == "audio":
            self.audio_version += 1
            self.audio_event.set()
        elif kind == "decision":
            self.decision_version += 1
            self.decision_event.set()

    # -- waiting helpers (deterministic) ---------------------------------
    async def wait_for_audio(self, version: int, timeout: float = 5.0) -> bool:
        """Wait until audio_version reaches `version` (polling, race-safe)."""
        if self.audio_version >= version:
            return True
        deadline = asyncio.get_event_loop().time() + timeout
        while self.audio_version < version:
            if asyncio.get_event_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.005)
        return True

    async def wait_for_decision(self, version: int, timeout: float = 5.0) -> bool:
        """Wait until decision_version reaches `version` (polling, race-safe)."""
        if self.decision_version >= version:
            return True
        deadline = asyncio.get_event_loop().time() + timeout
        while self.decision_version < version:
            if asyncio.get_event_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.005)
        return True

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "call_start_ts": self.call_start_ts,
            "identity_status": self.identity_status,
            "audio_samples_count": self.audio_samples_count,
            "local_samples_count": self.local_samples_count,
            "transcript_history": list(self.transcript_history),
            "critical_spans": list(self.critical_spans),
            "latest_audio_result": self.latest_audio_result,
            "latest_fraud_prediction": self.latest_fraud_prediction,
            "latest_decision": self.latest_decision,
            "latency": self.latency.summary(),
            "demo_id": self.demo_id,
            "running": self.running,
        }


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

class SessionManager:
    """Creates and tracks live call sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, CallSession] = {}
        self._lock = asyncio.Lock()

    async def create_session(
        self,
        identity_status: str = IDENTITY_UNVERIFIED,
        window_samples: int = WINDOW_SAMPLES,
        hop_samples: int = HOP_SAMPLES,
    ) -> CallSession:
        session_id = str(uuid.uuid4())
        session = CallSession(
            session_id=session_id,
            call_start_ts=time.time(),
            identity_status=identity_status,
            window_samples=window_samples,
            hop_samples=hop_samples,
        )
        async with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> CallSession | None:
        return self._sessions.get(session_id)

    async def verify_identity(self, session_id: str, status: str,
                              method: str = "") -> CallSession | None:
        """Set identity status. Independent of audio authenticity."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if status not in {IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_FAILED}:
            raise ValueError(
                f"invalid identity status '{status}' "
                f"(choose VERIFIED/UNVERIFIED/FAILED)"
            )
        # strictly decoupled: never touch audio authenticity
        session.identity_status = status
        session.emit("identity_update", {"status": status, "method": method})
        return session

    async def close_session(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.running = False
        for t in session.task_handles:
            t.cancel()
        return True

    def all_sessions(self) -> list[CallSession]:
        return list(self._sessions.values())
