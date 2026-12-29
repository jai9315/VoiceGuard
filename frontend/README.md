# VoiceGuard Frontend — Phase 5B

React 4-View cybersecurity dashboard + WebRTC frontend for VoiceGuard, wired to
the FastAPI backend (`http://localhost:8000` / `ws://localhost:8000`).

Built with **Vite + React 18 + Tailwind CSS** (dark-mode console theme) and
**Recharts** for the evaluation charts. No heavy UI framework.

## The 4 Primary Views

| View | What it shows |
|---|---|
| **Live Call** (`LiveCallView`) | Call timer, Start/End, WebRTC peer role (`Caller`/`Recipient`), 16 kHz caller-track PCM streamer, **Audio Authenticity Gauge** (`spoof_prob`, `bonafide_logit`, model variant), **Streaming Risk Status Banner** (all 6 actions), **Identity Verification Panel** (decoupled from audio), **Live Latency Strip** (latest + P95). |
| **Transcript** (`TranscriptView`) | Rolling transcript with inline color-coded highlights for all 7 critical span types, normalized values (e.g. `paanch hazaar → 5000`), and active fraud-intent labels with probabilities. |
| **Alert & Evidence** (`SecurityAlertView`) | Explains *why* the current alert triggered by separating the four evidence layers `{A, F, I, U}`, lists `reasons` and `recommended_user_action` (advisory — never auto-terminates). |
| **Evaluation** (`EvaluationView`) | Renders `/api/evaluation/summary`: E0/E1 AASIST EER + channel degradation, E2/E3 `te-en` vs `hi-en` WER/CSER/DFR, E4/E5 2×2 cross-layer matrix + B0–B4 comparison + warning lead time + false interruptions. Clean "Not yet run" empty state for missing result files. |

A persistent top **session status indicator** and a **SIH Demo Replay Bar**
(one-click buttons for all 5 demos) sit above the active view.

## API / WebSocket client

`src/api/voiceguardClient.js` centralizes all backend access:

- `createSession()` → `POST /api/sessions`
- `verifyIdentity(sessionId, status, method)` → `POST /api/sessions/{id}/verify-identity`
- `replayDemo(sessionId, demoId)` → `POST /api/sessions/{id}/replay-demo/{demo_id}`
- `getEvaluationSummary()` → `GET /api/evaluation/summary`
- `AudioSocketManager` — `/ws/audio/{session_id}` (binary 16 kHz PCM in, JSON events out)
- `SignalingSocketManager` — `/ws/signaling/{session_id}/{role}` (WebRTC SDP/ICE relay)

The base URL comes from `VITE_API_URL` (default `http://localhost:8000`).

## Audio streaming

`src/audio/pcmStreamer.js` captures the microphone via the Web Audio API
(`ScriptProcessorNode`), resamples to **16 kHz**, and forwards **only the
remote caller's track** to `/ws/audio/{session_id}`. The local recipient's
track is never analyzed.

## Run backend + frontend side by side

### 1. Backend (FastAPI)

From the repo root, in the app virtualenv:

```bash
pip install -r requirements-app.txt
VOICEGUARD_MODE=demo python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

`VOICEGUARD_MODE=demo` makes the backend fully offline (mock AASIST + heuristic
fraud), so the dashboard works without a GPU. Drop the env var (and install
`requirements-ml.txt`) to run real AASIST/XLMR on a 4 GB GPU machine.

Verify it is up:

```bash
curl http://localhost:8000/api/health
```

### 2. Frontend (Vite dev server)

```bash
cd frontend
npm install
cp .env.example .env        # optional; defaults to http://localhost:8000
npm run dev
```

Open **http://localhost:5173**.

The Vite dev server proxies `/api` and `/ws` to the backend (see
`vite.config.js`), so the browser can use relative URLs — no hard-coded
`localhost` calls from browser-facing code.

### 3. Production build

```bash
cd frontend
npm run build              # outputs to frontend/dist
npm run preview            # serve the built bundle
```

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000` | Backend base URL for API + WS. |

## Project layout

```
frontend/
├─ index.html
├─ vite.config.js            # dev proxy + host allowlist
├─ tailwind.config.js        # dark cybersecurity palette
├─ src/
│  ├─ main.jsx
│  ├─ App.jsx                # nav + view switching
│  ├─ index.css              # Tailwind + component classes
│  ├─ api/voiceguardClient.js
│  ├─ audio/pcmStreamer.js
│  ├─ context/SessionContext.jsx   # shared session state
│  ├─ components/             # TopNav, SessionStatus, DemoReplayBar,
│  │                          # AudioGauge, RiskBanner, IdentityPanel,
│  │                          # LatencyStrip, SpanPill, SpanHighlight,
│  │                          # EvidenceBreakdown
│  └─ views/                  # LiveCallView, TranscriptView,
│                             # SecurityAlertView, EvaluationView
└─ README.md
```
