# VoiceGuard — SIH Demonstration Runbook

This runbook turns the VoiceGuard monorepo into a live, judge-facing SIH
demonstration. It covers launching the backend + frontend on Windows, the
step-by-step live judging script for all **5 SIH Demo Scenarios**, a venue
fallback protocol, and a Judge Q&A Cheat Sheet.

> **Core message of the demo:** VoiceGuard separates *audio authenticity* (A,
> AASIST) from *conversation fraud* (F, fraud classifier) from *identity* (I,
> independent) from *ASR uncertainty* (U). The headline proofs are **Demo 2**
> (a *genuine* voice can still be a scam — fraud does not require a deepfake)
> and **Demo 5** (low ASR confidence on a critical span gates a hard alert into
> `UNABLE_TO_VERIFY` — the core research contribution).

---

## 1. Launch the stack (Windows PowerShell)

Run these from the repository root. Open **two** PowerShell windows (or use
split panes) so both servers stay visible.

### Prerequisites (once)

```powershell
# From repo root
powershell -ExecutionPolicy Bypass -File .\setup_voiceguard.ps1
# Creates .venv_app (FastAPI) and .venv_ml (torch/ML), installs requirements.
```

### Window A — FastAPI backend (`.venv_app`)

```powershell
cd <repo-root>
.\.venv_app\Scripts\Activate.ps1

# Demo mode = fully offline (mock AASIST + heuristic fraud). Ideal for a demo
# with no GPU. Drop VOICEGUARD_MODE to run real AASIST/XLMR on a 4 GB GPU.
$env:VOICEGUARD_MODE = "demo"
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Confirm it is up:

```powershell
curl http://localhost:8000/api/health
# -> {"status":"ok","demo_mode":true,"active_sessions":0}
```

### Window B — React frontend

```powershell
cd <repo-root>\frontend
npm install        # first time only
npm run dev
```

Open **http://localhost:5173**. The Vite dev server proxies `/api` and `/ws`
to the backend, so the dashboard uses relative URLs.

> **GPU demo (optional):** to show *real* AASIST-L scoring, run the backend from
> `.venv_ml` instead, with `$env:VOICEGUARD_MODE = "prod"` and AASIST weights in
> `models/audio_spoof/weights/`. The dashboard UI is identical.

---

## 2. Live judging script — 5 SIH Demo Scenarios

**Before each scenario:** click **▶ Start Session** in the top status bar so a
fresh session (and audio WebSocket) is created. The **SIH Demo Replay Bar**
sits above the active view with one button per scenario.

Each scenario runs through the *exact same* live pipeline (audio window →
AASIST/mock, transcript → fraud classifier → policy engine → decision event).

### Demo 1 — Normal
- **Button:** `Demo 1: Normal`
- **Transcript:** "Hello, how are you today? The weather is nice."
- **Audio:** `spoof_prob ≈ 0.1` (genuine) · **Identity:** `VERIFIED`
- **Expected action:** `NORMAL`
- **Say to the judge:** "A genuine voice, no sensitive request, verified
  identity — the system clears the call with a green NORMAL banner. This is the
  baseline of trust."

### Demo 2 — Genuine Voice Scam ⭐ *(key proof: fraud ≠ deepfake)*
- **Button:** `Demo 2: Genuine Scam`
- **Transcript:** "Share your OTP now, it is urgent."
- **Audio:** `spoof_prob ≈ 0.1` (**genuine voice**) · **Identity:** `UNVERIFIED`
- **Expected action:** `WARN_FRAUD`
- **Say to the judge:** "The voice is **genuine** — AASIST sees no spoofing.
  Yet the *conversation* contains a credential request (`OTP`) and urgency.
  **Fraud does not require a deepfake.** The policy fuses F (fraud) with A
  (genuine) and I (unverified) and still raises a `WARN_FRAUD`. This is the
  central point: audio authenticity alone is insufficient."

### Demo 3 — Cloned Benign
- **Button:** `Demo 3: Cloned Benign`
- **Transcript:** "Hello, how are you today? Nice to meet you."
- **Audio:** `spoof_prob ≈ 0.9` (**synthetic/cloned voice**) · **Identity:** `VERIFIED`
- **Expected action:** `CAUTION_VOICE`
- **Say to the judge:** "The voice is synthetic (AASIST flags spoofing), but the
  *content* is benign — no sensitive request. The system does **not** cry fraud;
  it issues a `CAUTION_VOICE` advisory. A cloned voice with harmless content is
  a caution, not an alert."

### Demo 4 — Compressed Scam
- **Button:** `Demo 4: Compressed Scam`
- **Transcript:** "Install anydesk and share your OTP now."
- **Audio:** `spoof_prob ≈ 0.9` (synthetic) · **Identity:** `UNVERIFIED`
- **Expected action:** `CRITICAL_ALERT`
- **Say to the judge:** "Synthetic voice **and** a remote-access request
  (`anydesk`) plus a credential request (`OTP`). All evidence layers align
  toward harm → `CRITICAL_ALERT`, the highest-severity action. This is the
  worst-case the system is built to catch."

### Demo 5 — ASR Ambiguity ⭐ *(core research contribution)*
- **Button:** `Demo 5: ASR Ambiguity`
- **Transcript:** "Share your OTP now" · **ASR confidence:** `0.3` · **N-best disagreement:** `true`
- **Audio:** `spoof_prob ≈ 0.1` (genuine) · **Identity:** `UNVERIFIED`
- **Expected action:** `UNABLE_TO_VERIFY`
- **Say to the judge:** "The transcript *looks* like a scam, but the ASR
  confidence is very low (0.3) and the N-best alternatives disagree. The
  **uncertainty gate (U)** refuses to take a hard categorical action on an
  ambiguous critical span. Instead of a false `CRITICAL_ALERT`, the system
  returns `UNABLE_TO_VERIFY` and asks for clarification. **Avoiding false
  alarms on uncertain ASR is the core research contribution.**"

### After all scenarios
- Click **⏹ End Session** to tear down the WebSocket and pipeline.
- Open the **Alert & Evidence** view to walk the judge through the four layers
  `{A, F, I, U}` and the `reasons` that produced each action.

---

## 3. Venue fallback protocol

Live microphones and room Wi-Fi are the most common demo failure points. If a
live mic stream is noisy, drops, or the WebSocket disconnects, **do not fight
it** — switch seamlessly to the one-click Demo Replay Bar, which drives the
identical pipeline without a microphone.

1. **Detect the issue:** the **Mic Stream** dot turns off / the **Audio WS**
   dot goes red, or the Audio Authenticity Gauge freezes at `—`.
2. **Stay calm, stay on-message:** say, *"Switching to the deterministic replay
   path — same pipeline, same events, no microphone dependency."*
3. **Click Start Session** (if not already active), then click the relevant
   **Demo N** button in the SIH Demo Replay Bar.
4. **The dashboard reacts identically** — the gauge, risk banner, transcript,
   and evidence breakdown all populate from the replayed pipeline events.
5. **Resume the judging script** from the interrupted scenario.

> The replay path is not a "cheat": it pushes audio + transcript through the
> same `PipelineWorkers` and `PolicyEngine` the live WebSocket uses. The only
> difference is the audio source (synthetic window vs. mic capture).

**If the backend itself is unreachable:** restart Window A (`python -m uvicorn
backend.main:app --port 8000`), confirm `/api/health` returns `ok`, then
reload the dashboard.

---

## 4. Judge Q&A Cheat Sheet

Honest, concise answers to the toughest expected technical questions.

### Q1. AASIST drops on clean RVC / Indic clones — how do E0 and E1 separate this?
**A.** That is exactly the E0/E1 split. **E0** measures AASIST on *clean*
domain-matched clones (C0) and establishes the in-domain EER. **E1** re-runs
AASIST across channel-degradation conditions **C0–C5** (compression, resample,
bandwidth). The **ΔEER across C0–C5** quantifies how much of the drop is
*domain/channel* (an AASIST weakness) versus *intrinsic* clone detection. We
report E0 and E1 separately so a clean-clone drop is never misattributed to the
model alone — the degradation curve makes the cause explicit.

### Q2. Why is ICFD-31k not claimed as Telugu-English training data?
**A.** ICFD-31k is a multilingual spoofing corpus; its language mix and
domain do **not** match the Telugu-English (`te-en`) / Hindi-English (`hi-en`)
conversational fraud setting VoiceGuard targets. We use it only as an
*out-of-domain generalization probe* (if at all), **not** as `te-en` training
data. Claiming it as `te-en` training would inflate in-domain numbers and
misrepresent generalization. All `te-en`/`hi-en` evaluation uses the
annotated VoiceGuard data with its own leakage-audited splits.

### Q3. Why is identity verification decoupled — why does a genuine voice never auto-verify?
**A.** Audio authenticity (AASIST) answers *"is this a real human voice or a
synthetic/clone?"* — it says nothing about *whether the speaker is who they
claim to be*. Identity (I) is a separate, independent registered-device check.
A **genuine voice can belong to an impersonator** (Demo 2). Auto-verifying
identity from a "real voice" would conflate the two and create a false sense of
trust. The policy engine keeps A and I as independent inputs, so a verified
identity never excuses fraud (and a genuine voice never grants identity).

### Q4. How is 4 GB VRAM latency managed, and how are pilot sample-size confidence intervals handled?
**A.** **Latency:** the live window is a fixed **4.04 s / 64,600-sample** AASIST
buffer with a **1.0 s hop**; inference runs one small window at a time on a
single forward pass, keeping peak VRAM well under 4 GB. The frontend shows a
live **Latency Strip** (latest + P95 per stage) so latency is observable, not
assumed. **Sample size:** for pilot/demo runs with few conversations, point
estimates are reported **with clustered-bootstrap 95% CIs** (E4/E5, clustered
by `conversation_id`) rather than over-claiming precision. We are explicit
that small pilots give *directional* confidence, not population-level claims.

### Q5. What happens if the ASR backend has no genuine N-best (B3)?
**A.** B3 (Genuine N-best consensus) is **skipped gracefully** — it is never
fabricated. If the selected ASR does not provide genuine N-best hypotheses, B3
logs a skip note and the remaining baselines (B0, B1, B2, B4) still run. The
skip is flagged explicitly in the evaluation report rather than silently
producing a meaningless consensus.

### Q6. Does VoiceGuard ever terminate a call automatically?
**A.** **No.** Every action (`NORMAL`, `VERIFY`, `CAUTION_VOICE`, `WARN_FRAUD`,
`CRITICAL_ALERT`, `UNABLE_TO_VERIFY`) is **advisory**. The dashboard surfaces a
`recommended_user_action` for the human; it never auto-terminates. The
decision engine is a decision-support layer, not an actuator.

---

## 5. Quick reference

| Scenario | Audio | Identity | Transcript hook | Action |
|---|---|---|---|---|
| Demo 1 Normal | genuine (0.1) | VERIFIED | none | `NORMAL` |
| Demo 2 Genuine Scam ⭐ | genuine (0.1) | UNVERIFIED | OTP + urgency | `WARN_FRAUD` |
| Demo 3 Cloned Benign | synthetic (0.9) | VERIFIED | none | `CAUTION_VOICE` |
| Demo 4 Compressed Scam | synthetic (0.9) | UNVERIFIED | anydesk + OTP | `CRITICAL_ALERT` |
| Demo 5 ASR Ambiguity ⭐ | genuine (0.1) | UNVERIFIED | OTP, low ASR conf | `UNABLE_TO_VERIFY` |

| Command | Purpose |
|---|---|
| `.\.venv_app\Scripts\Activate.ps1` + `python -m uvicorn backend.main:app --port 8000` | Start backend |
| `cd frontend; npm run dev` | Start dashboard (http://localhost:5173) |
| `python run_all_tests.py` | Run all test suites |
| `python experiments/run_full_evaluation.py` | Full evaluation pipeline |
