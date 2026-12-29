"""Unit and integration tests for the VoiceGuard Phase 5A real-time backend.

No GPU / no torch required.  The backend runs in ``VOICEGUARD_MODE=demo``
(default when CUDA or the AASIST checkpoint is absent), so the audio branch is
served by ``MockAudioBackend`` and the fraud branch by
``HeuristicFraudClassifier`` -- fully deterministic.

Covers (per Phase 5A requirements):
  * POST /api/sessions creates a session + starts the pipeline
  * POST /api/sessions/{id}/verify-identity updates identity and re-evals
  * WS /ws/audio/{id} ingests binary PCM and returns ``decision_update``
  * POST /api/sessions/{id}/replay-demo/{demo_id} fires all 5 SIH demos with
    the exact expected ``DecisionResult.action``
  * GET /api/evaluation/summary returns valid JSON even when files are missing
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure the repo root is importable regardless of cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Force demo mode + fake eval dir for the summary endpoint.
os.environ.setdefault("VOICEGUARD_MODE", "demo")
os.environ["VOICEGUARD_EVAL_DIR"] = str(REPO_ROOT / "tests" / "_nonexistent_evals")

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _create_session(client) -> str:
    r = client.post("/api/sessions", json={"scenario": "test", "mock_spoof_prob": 0.0})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _make_pcm_bytes(seconds: float = 1.0, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32)
    # quiet-ish signal; the mock audio backend ignores content anyway
    x = 0.05 * np.sin(2 * np.pi * 220.0 * t / sr)
    return x.astype(np.float32).tobytes()


# --------------------------------------------------------------------------- #
# Session creation & identity
# --------------------------------------------------------------------------- #
def test_create_session(client):
    sid = _create_session(client)
    assert isinstance(sid, str) and len(sid) > 0
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_verify_identity_updates_status(client):
    sid = _create_session(client)
    r = client.post(
        f"/api/sessions/{sid}/verify-identity",
        json={"status": "VERIFIED", "method": "passive"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["identity_status"] == "VERIFIED"
    assert body["identity_method"] == "passive"
    # decoupled from audio: with no prior audio/fraud there is no decision
    # to re-evaluate, so the policy is NOT touched (decision stays None).
    assert body["decision"] is None


def test_verify_identity_reevals_with_existing_evidence(client):
    """Identity re-check re-runs the policy with existing A/F/U, no audio."""
    sid = _create_session(client)
    # demo_2 sets up a scam prediction + a decision under UNVERIFIED identity
    r = client.post(f"/api/sessions/{sid}/replay-demo/demo_2_genuine_scam")
    assert r.status_code == 200
    before = r.json()["decision"]
    assert before["action"] == "WARN_FRAUD"
    assert before["evidence_summary"]["identity"] == "UNVERIFIED"

    # flip identity to FAILED -> policy re-evaluates, audio untouched
    r2 = client.post(
        f"/api/sessions/{sid}/verify-identity",
        json={"status": "FAILED", "method": "manual"},
    )
    assert r2.status_code == 200, r2.text
    after = r2.json()["decision"]
    assert after is not None
    assert after["evidence_summary"]["identity"] == "FAILED"
    # audio evidence (A) is unchanged: spoof_prob carried from the demo
    assert after["evidence_summary"]["audio"]["spoof_prob"] == \
        before["evidence_summary"]["audio"]["spoof_prob"]


def test_verify_identity_invalid_status(client):
    sid = _create_session(client)
    r = client.post(
        f"/api/sessions/{sid}/verify-identity",
        json={"status": "bogus", "method": "x"},
    )
    assert r.status_code == 400


def test_verify_identity_unknown_session(client):
    r = client.post(
        "/api/sessions/nope/verify-identity",
        json={"status": "verified", "method": "x"},
    )
    assert r.status_code == 404


# --------------------------------------------------------------------------- #
# WebSocket audio ingestion -> decision_update
# --------------------------------------------------------------------------- #
def test_ws_audio_ingestion_emits_decision_update(client):
    sid = _create_session(client)
    with client.websocket_connect(f"/ws/audio/{sid}") as ws:
        ws.send_bytes(_make_pcm_bytes(1.0))
        # Server emits audio_update, transcript_update, decision_update,
        # latency_metrics for one chunk; read until we see the decision.
        events = []
        for _ in range(8):
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "decision_update":
                break
    kinds = {e["type"] for e in events}
    assert "audio_update" in kinds
    assert "transcript_update" in kinds
    assert "decision_update" in kinds
    decision = next(e for e in events if e["type"] == "decision_update")
    assert decision["action"] == "NORMAL"


# --------------------------------------------------------------------------- #
# 5 SIH demo replays -> exact expected actions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "demo_id,expected_action",
    [
        ("demo_1_normal", "NORMAL"),
        ("demo_2_genuine_scam", "WARN_FRAUD"),
        ("demo_3_cloned_benign", "CAUTION_VOICE"),
        ("demo_4_compressed_scam", "CRITICAL_ALERT"),
        ("demo_5_asr_ambiguity", "UNABLE_TO_VERIFY"),
    ],
)
def test_demo_replay_action(client, demo_id, expected_action):
    sid = _create_session(client)
    r = client.post(f"/api/sessions/{sid}/replay-demo/{demo_id}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["demo_id"] == demo_id
    assert body["expected_action"] == expected_action
    events = body["events"]
    decision_events = [e for e in events if e["type"] == "decision_update"]
    assert decision_events, "no decision_update emitted"
    # the decision_update event IS the DecisionResult dict (action at top)
    action = decision_events[-1]["action"]
    assert action == expected_action, f"{demo_id}: {action} != {expected_action}"


def test_demo_replay_unknown_id(client):
    sid = _create_session(client)
    r = client.post(f"/api/sessions/{sid}/replay-demo/no_such_demo")
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# Evaluation summary
# --------------------------------------------------------------------------- #
def test_evaluation_summary_missing_files(client):
    r = client.get("/api/evaluation/summary")
    assert r.status_code == 200, r.text
    data = r.json()
    assert isinstance(data, dict)
    exps = data["experiments"]
    # all five experiment keys present, each with a clean status field
    for key in ("e0", "e1", "e2", "e3", "e4_e5"):
        assert key in exps
        assert "status" in exps[key]
    # missing-file experiments fall back to not_run with no errors
    assert exps["e0"]["status"] == "not_run"
    assert exps["e4_e5"]["status"] == "not_run"


def test_evaluation_summary_with_valid_and_bad_files(client, monkeypatch):
    import backend.main as main_mod

    tmp = Path(os.environ["TMPDIR"]) if "TMPDIR" in os.environ else Path("/tmp")
    valid = tmp / "_vg_valid.json"
    valid.write_text(json.dumps({"ok": 1}), encoding="utf-8")
    bad = tmp / "_vg_bad.json"
    bad.write_text("{ not valid json", encoding="utf-8")

    monkeypatch.setattr(
        main_mod, "_EXPERIMENT_FILES",
        {
            "e0": valid,
            "e1": bad,
            "e2": tmp / "_vg_missing.json",
            "e3": valid,
            "e4_e5": valid,
        },
    )
    r = client.get("/api/evaluation/summary")
    assert r.status_code == 200
    exps = r.json()["experiments"]
    assert exps["e0"]["status"] == "available"          # valid JSON loaded
    assert exps["e1"]["status"] == "error"              # malformed JSON handled
    assert exps["e2"]["status"] == "not_run"            # missing file
    assert exps["e3"]["status"] == "available"
    assert exps["e4_e5"]["status"] == "available"
