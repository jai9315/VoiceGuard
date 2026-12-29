#!/usr/bin/env python3
"""
VoiceGuard real-time FastAPI backend (Phase 5A).

Wires the Phase 3-4 modules (Audio Spoof, Streaming ASR, Critical-Span
Extractor, Fraud Classifier, Uncertainty-Aware Policy Engine) into a live
call pipeline.

Endpoints:
- POST /api/sessions                       create a call session
- WS  /ws/signaling/{session_id}/{role}    WebRTC SDP/ICE relay
- WS  /ws/audio/{session_id}                binary PCM audio -> JSON events
- POST /api/sessions/{id}/verify-identity  independent identity verification
- POST /api/sessions/{id}/replay-demo/{id} deterministic SIH demo replay
- GET  /api/evaluation/summary             experiment metrics dashboard data

Runs with 4 GB VRAM safety (mock backends when no GPU) and is fully
offline-testable. CORS is enabled for the React frontend on localhost:5173.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.session_manager import (  # noqa: E402
    SessionManager, IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_FAILED,
)
from backend.pipeline_workers import (  # noqa: E402
    PipelineWorkers, DEMO_SCENARIOS, get_audio_backend, get_fraud_backend,
)
from models.decision_engine.policy_engine import (  # noqa: E402
    PolicyEngine, UncertaintyEvidence,
)

DEMO_MODE = os.environ.get("VOICEGUARD_MODE", "").lower() == "demo"
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# ---------------------------------------------------------------------------
# App + shared resources
# ---------------------------------------------------------------------------

app = FastAPI(title="VoiceGuard Backend", version="0.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session_manager = SessionManager()
pipeline = PipelineWorkers(
    audio_backend=get_audio_backend(demo_mode=DEMO_MODE),
    fraud_backend=get_fraud_backend(),
    policy=PolicyEngine(),
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class SessionCreate(BaseModel):
    identity_status: str = IDENTITY_UNVERIFIED


class IdentityVerify(BaseModel):
    status: str
    method: str = ""


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@app.post("/api/sessions")
async def create_session(body: SessionCreate | None = None):
    """Create a new call session and return its session_id."""
    body = body or SessionCreate()
    session = await session_manager.create_session(
        identity_status=body.identity_status,
    )
    await pipeline.start(session)
    return {
        "session_id": session.session_id,
        "identity_status": session.identity_status,
        "call_start_ts": session.call_start_ts,
    }


@app.post("/api/sessions/{session_id}/verify-identity")
async def verify_identity(session_id: str, body: IdentityVerify):
    """Independent identity verification.

    Re-evaluates the policy engine with the new identity status WITHOUT
    touching audio authenticity (identity is strictly decoupled from A).
    """
    session = session_manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if body.status not in {IDENTITY_VERIFIED, IDENTITY_UNVERIFIED, IDENTITY_FAILED}:
        raise HTTPException(status_code=400, detail="invalid identity status")

    session.identity_status = body.status
    session.emit("identity_update", {"status": body.status, "method": body.method})

    # Re-evaluate the policy with existing A / F / U and the new identity.
    if session.last_fraud_obj is not None:
        spoof = session.mock_spoof_prob
        if session.latest_audio_result:
            spoof = float(session.latest_audio_result.get(
                "spoof_prob", session.mock_spoof_prob))
        u = session.last_uncertainty
        decision = pipeline.policy.decide_from_inputs(
            spoof_prob=spoof,
            is_available=True,
            prediction=session.last_fraud_obj,
            spans=session.last_spans_obj,
            identity=body.status,
            critical_span_confidence=u.get("conf", 1.0),
            nbest_disagreement=u.get("nbest", False),
            ambiguous_span_types=u.get("ambiguous", []),
        )
        session.latest_decision = decision.to_dict()
        session.emit("decision_update", decision.to_dict())

    return {
        "session_id": session.session_id,
        "identity_status": session.identity_status,
        "identity_method": body.method,
        "decision": session.latest_decision,
    }


@app.post("/api/sessions/{session_id}/replay-demo/{demo_id}")
async def replay_demo(session_id: str, demo_id: str):
    """Replay a SIH demo through the exact same WebSocket event pipeline."""
    session = session_manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if demo_id not in DEMO_SCENARIOS:
        raise HTTPException(status_code=400, detail=f"unknown demo_id '{demo_id}'")

    if not session.running:
        await pipeline.start(session)
    result = await pipeline.run_demo(session, demo_id)
    return result


# ---------------------------------------------------------------------------
# WebRTC signaling relay
# ---------------------------------------------------------------------------

# Per session: {role: websocket} for SDP offer/answer + ICE relay.
_signaling_peers: dict[str, dict[str, WebSocket]] = {}


@app.websocket("/ws/signaling/{session_id}/{role}")
async def signaling(websocket: WebSocket, session_id: str, role: str):
    """Lightweight WebRTC signaling relay between caller and recipient."""
    await websocket.accept()
    peers = _signaling_peers.setdefault(session_id, {})
    peers[role] = websocket
    other = "recipient" if role == "caller" else "caller"
    try:
        while True:
            msg = await websocket.receive_text()
            # relay to the other peer if present
            target = peers.get(other)
            if target is not None:
                try:
                    await target.send_text(msg)
                except Exception:
                    pass
    except WebSocketDisconnect:
        pass
    finally:
        peers.pop(role, None)
        if not peers:
            _signaling_peers.pop(session_id, None)


# ---------------------------------------------------------------------------
# Live audio WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/ws/audio/{session_id}")
async def audio_stream(websocket: WebSocket, session_id: str):
    """Accept binary 16 kHz PCM audio (remote caller track) and stream
    back live JSON events (audio_update, transcript_update, decision_update,
    latency_metrics)."""
    await websocket.accept()
    session = session_manager.get(session_id)
    if session is None:
        await websocket.close(code=1008, reason="session not found")
        return

    session.ws_clients.add(websocket)
    if not session.running:
        await pipeline.start(session)

    async def drain_events() -> list[dict]:
        events = []
        while not session.event_queue.empty():
            events.append(session.event_queue.get_nowait())
        return events

    try:
        while True:
            msg = await websocket.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                chunk = np.frombuffer(msg["bytes"], dtype=np.float32)
                before_decision = session.decision_version
                pipeline.feed_audio(session, chunk, feed_asr=True)
                # Wait for Worker A + Worker B to finish this chunk (i.e. a
                # NEW decision) before draining the event queue.
                await session.wait_for_decision(before_decision + 1, timeout=5.0)
                for event in await drain_events():
                    try:
                        await websocket.send_json(event)
                    except Exception:
                        break
            elif msg.get("text") is not None:
                # control message (e.g. JSON commands); ignore for now
                continue
    except WebSocketDisconnect:
        pass
    finally:
        session.ws_clients.discard(websocket)
        await pipeline.stop(session)


# ---------------------------------------------------------------------------
# Evaluation dashboard
# ---------------------------------------------------------------------------

_EXPERIMENT_FILES = {
    "e0": Path(_REPO_ROOT) / "experiments" / "e0_e1_audio" / "e0_results.json",
    "e1": Path(_REPO_ROOT) / "experiments" / "e0_e1_audio" / "e1_results.json",
    "e2": Path(_REPO_ROOT) / "experiments" / "e2_e3_asr_fraud" / "e2_results.json",
    "e3": Path(_REPO_ROOT) / "experiments" / "e2_e3_asr_fraud" / "e3_results.json",
    "e4_e5": Path(_REPO_ROOT) / "experiments" / "e4_e5_policy" / "e4_e5_results.json",
}


@app.get("/api/evaluation/summary")
async def evaluation_summary():
    """Load experiment result files; return clean placeholders for missing."""
    out = {}
    for name, path in _EXPERIMENT_FILES.items():
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    out[name] = {"status": "available", "data": json.load(f)}
            except Exception as exc:
                out[name] = {"status": "error", "detail": str(exc)}
        else:
            out[name] = {"status": "not_run", "data": None}
    return {"experiments": out}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "demo_mode": DEMO_MODE,
        "active_sessions": len(session_manager.all_sessions()),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
