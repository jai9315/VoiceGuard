# VoiceGuard

**Real-time voice-spoof & fraud detection for live calls.** VoiceGuard fuses
audio authenticity (AASIST), streaming ASR, a critical-span extractor, a fraud-
intent classifier, and an uncertainty-aware policy engine into a single live-call
pipeline, surfaced through a dark-mode cybersecurity dashboard with WebRTC.

The central research insight: **audio authenticity alone is insufficient.**
A *genuine* voice can still be a scam (Demo 2), and uncertain ASR must not
trigger hard alerts (Demo 5). VoiceGuard keeps four evidence layers independent
— **A** (audio), **F** (fraud), **I** (identity), **U** (ASR uncertainty) —
and fuses them into advisory, never auto-terminating, decisions.

---

## Architecture

```
 ┌────────────────────────────┐        ┌───────────────────────────────┐
 │  React 4-View Dashboard    │        │  FastAPI backend (backend/)    │
 │  (frontend/, Vite+React)   │◄──────►│  WS /ws/audio + /ws/signaling │
 │  Live · Transcript ·       │  JSON  │  REST /api/sessions, /evaluation│
 │  Alert · Evaluation        │ events │  PipelineWorkers (async)      │
 └────────────────────────────┘        └───────────────┬───────────────┘
                                                        │
        ┌───────────────────────────────────────────────┼────────────────┐
        │                  models/ (Phase 1–4)          ▼                │
        │   audio_spoof/   AASISTWrapper (4.04s window, 1s hop)          │
        │   asr_stream/    streaming ASR adapters                        │
        │   fraud_intent/  CriticalSpanExtractor (7 types) +            │
        │                  Heuristic / XLMR FraudClassifier            │
        │   decision_engine/ ConfidenceCalibrator + PolicyEngine       │
        │                  (6 actions, {A,F,I,U} fusion)                │
        └───────────────────────────────────────────────────────────────┘
                         experiments/ (E0–E5) + data/ (annotations)
```

**Pipeline:** remote caller 16 kHz PCM → ring buffer (4.04 s window) →
**Worker A** (AASIST audio authenticity) → **Worker B** (ASR → critical spans →
fraud classifier) → **Decision Fusion** (PolicyEngine over {A, F, I, U}) →
unified JSON events (`audio_update`, `transcript_update`, `decision_update`,
`latency_metrics`) streamed to the dashboard over WebSocket.

**Identity is strictly decoupled** from audio: a genuine voice never
auto-verifies identity. All decisions are **advisory** — VoiceGuard never
auto-terminates a call.

## Repository map

```
VoiceGuard/
├─ README.md                      # this file
├─ SIH_DEMO_RUNBOOK.md            # live demo + judge Q&A (Phase 6)
├─ run_all_tests.py               # single-command test runner (Phase 6)
├─ setup_voiceguard.ps1           # Windows one-shot setup (venvs + deps)
├─ verify_env.py                  # ML env verification (torch/CUDA/ffmpeg)
├─ requirements-app.txt           # FastAPI backend + WebRTC deps
├─ requirements-ml.txt            # torch/ML/MLflow deps
├─ backend/                       # Phase 5A — FastAPI real-time backend
│  ├─ session_manager.py          #   RingBuffer, CallSession, latency tracking
│  ├─ pipeline_workers.py         #   Worker A/B, decision fusion, demo replay
│  ├─ main.py                     #   app, REST + WebSocket endpoints
│  └─ test_backend.py             #   TestClient tests (no GPU)
├─ frontend/                      # Phase 5B — React 4-View dashboard
│  ├─ src/api/voiceguardClient.js #   HTTP + WebSocket client
│  ├─ src/audio/pcmStreamer.js    #   16 kHz caller-track PCM streamer
│  ├─ src/context/SessionContext.jsx
│  ├─ src/components/             #   gauges, banners, evidence, etc.
│  ├─ src/views/                  #   LiveCall, Transcript, SecurityAlert, Evaluation
│  └─ README.md
├─ models/                        # Phase 1–4
│  ├─ audio_spoof/                #   AASISTWrapper, AudioSpoofResult
│  ├─ asr_stream/                 #   streaming ASR adapters
│  ├─ fraud_intent/               #   CriticalSpanExtractor, FraudClassifier
│  └─ decision_engine/            #   Calibration + PolicyEngine
├─ experiments/                   # E0–E5 research evaluation
│  ├─ e0_e1_audio/                #   AASIST clean + channel degradation
│  ├─ e2_e3_asr_fraud/            #   ASR error propagation + language breakdown
│  ├─ e4_e5_policy/               #   2×2 matrix, B0–B4, lead time, CIs
│  ├─ run_full_evaluation.py      #   Phase 6 — full pipeline orchestrator
│  └─ FINAL_EVALUATION_REPORT.md  #   aggregated report (generated)
└─ data/
   ├─ annotations/                # schema + validate_annotations.py (leakage audit)
   └─ scripts_24.json             # call scripts
```

## Quickstart

### 1. Setup (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_voiceguard.ps1
# Creates .venv_app (backend) and .venv_ml (torch/ML) and installs requirements.
```

### 2. Test

```powershell
# All suites (audio, fraud, decision engine, backend)
python run_all_tests.py

# Add the frontend production build
python run_all_tests.py --with-frontend
```

### 3. Run the app

**Backend** (two PowerShell windows):

```powershell
# Window A
.\.venv_app\Scripts\Activate.ps1
$env:VOICEGUARD_MODE = "demo"          # offline mock mode (no GPU needed)
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Window B
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. See `SIH_DEMO_RUNBOOK.md` for the full live
demo script. Drop `VOICEGUARD_MODE=demo` and use `.venv_ml` for real AASIST/XLMR
on a 4 GB GPU machine.

### 4. Run experiments

```powershell
# Full evaluation pipeline (validates annotations, then E0→E5)
python experiments/run_full_evaluation.py `
    --annotations-dir data/annotations `
    --e2-input data/e2_samples.json `
    --e3-input data/e3_samples.json `
    --e4e5-input data/conversations.json `
    --backend heuristic --device auto --n-boot 200
# Aggregates into experiments/FINAL_EVALUATION_REPORT.md
```

Individual experiment runners live under `experiments/*/run_*.py` and accept
their own flags (see each file's `--help`).

## The 6 decision actions

| Action | Meaning |
|---|---|
| `NORMAL` | No threat detected |
| `VERIFY` | Verify before acting |
| `CAUTION_VOICE` | Synthetic voice, benign content — caution only |
| `WARN_FRAUD` | Fraud risk (genuine voice can still be a scam) |
| `CRITICAL_ALERT` | High-confidence scam (synthetic + sensitive request) |
| `UNABLE_TO_VERIFY` | Uncertain ASR — refuse hard action, request clarification |

## Scope & limitations

- **Advisory only.** VoiceGuard recommends actions; it never auto-terminates
  calls or executes on the user's behalf.
- **Demo mode is offline.** With `VOICEGUARD_MODE=demo` (or no GPU/checkpoint),
  audio authenticity is served by a deterministic mock and fraud by the
  heuristic classifier. Real AASIST-L / XLMR inference requires `.venv_ml` and
  the 4 GB GPU machine with weights in `models/audio_spoof/weights/`.
- **ICFD-31k is not `te-en` training data.** It is a multilingual out-of-domain
  probe only; `te-en`/`hi-en` evaluation uses the VoiceGuard annotated data.
- **AASIST is domain-sensitive.** Clean RVC/Indic clones can show out-of-domain
  EER drops; E0 vs. E1 separates domain from channel-degradation causes.
- **Small pilots give directional confidence.** Few-conversation runs report
  clustered-bootstrap 95% CIs, not population-level claims.
- **B3 requires genuine N-best.** If the ASR backend provides no N-best
  hypotheses, the B3 baseline is skipped gracefully (never fabricated).
- **No real-time audio is stored/logged** beyond the in-memory rolling window
  needed for inference.
