// VoiceGuard API + WebSocket client.
// Points at VITE_API_URL (default http://localhost:8000). In the Vite dev
// server the /api and /ws paths are proxied to the backend, so relative
// URLs work in the browser regardless of where the app is served.

const API_URL =
  (import.meta.env && import.meta.env.VITE_API_URL) || "http://localhost:8000";

// Derive the WebSocket base from the HTTP base (http->ws, https->wss).
export const WS_URL = API_URL.replace(/^http/, "ws");

// Re-export for callers that want the raw base.
export { API_URL };

async function httpJson(path, options = {}) {
  const res = await fetch(`${API_URL}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch (_) {
      /* ignore non-JSON error bodies */
    }
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json();
}

/* -------------------------------------------------------------------------- */
/* HTTP endpoints                                                             */
/* -------------------------------------------------------------------------- */

export const createSession = (body = {}) =>
  httpJson("/api/sessions", { method: "POST", body: JSON.stringify(body) });

export const verifyIdentity = (sessionId, status, method = "") =>
  httpJson(`/api/sessions/${sessionId}/verify-identity`, {
    method: "POST",
    body: JSON.stringify({ status, method }),
  });

export const replayDemo = (sessionId, demoId) =>
  httpJson(`/api/sessions/${sessionId}/replay-demo/${demoId}`, {
    method: "POST",
  });

export const getEvaluationSummary = () =>
  httpJson("/api/evaluation/summary");

export const getHealth = () => httpJson("/api/health");

/* -------------------------------------------------------------------------- */
/* WebSocket: live audio (binary 16 kHz PCM in, JSON events out)             */
/* -------------------------------------------------------------------------- */

/**
 * AudioSocketManager — connects to /ws/audio/{sessionId}.
 * Sends binary Float32 PCM (16 kHz, remote caller track) and receives
 * JSON text frames: audio_update / transcript_update / decision_update /
 * latency_metrics / identity_update.
 */
export class AudioSocketManager {
  constructor(sessionId, { onMessage, onOpen, onClose, onError } = {}) {
    this.sessionId = sessionId;
    this.onMessage = onMessage || (() => {});
    this.onOpen = onOpen || (() => {});
    this.onClose = onClose || (() => {});
    this.onError = onError || (() => {});
    this.ws = null;
    this.readyState = WebSocket.CONNECTING;
  }

  connect() {
    if (this.ws && this.readyState === WebSocket.OPEN) return this.ws;
    const url = `${WS_URL}/ws/audio/${this.sessionId}`;
    this.ws = new WebSocket(url);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      this.readyState = WebSocket.OPEN;
      this.onOpen();
    };
    this.ws.onmessage = (ev) => {
      // Backend always sends JSON text frames for events.
      if (typeof ev.data === "string") {
        try {
          this.onMessage(JSON.parse(ev.data));
        } catch (err) {
          this.onError(err);
        }
      }
    };
    this.ws.onclose = () => {
      this.readyState = WebSocket.CLOSED;
      this.onClose();
    };
    this.ws.onerror = (err) => {
      this.onError(err);
    };
    return this.ws;
  }

  /** Send a Float32 PCM chunk (16 kHz). */
  sendPcm(float32Array) {
    if (!this.ws || this.readyState !== WebSocket.OPEN) return false;
    // Ensure we send a clean Float32Array view (no offset/stride surprises).
    const view = float32Array instanceof Float32Array
      ? float32Array
      : new Float32Array(float32Array);
    this.ws.send(view.buffer);
    return true;
  }

  close() {
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {
        /* ignore */
      }
    }
    this.ws = null;
    this.readyState = WebSocket.CLOSED;
  }
}

/* -------------------------------------------------------------------------- */
/* WebSocket: WebRTC signaling (SDP/ICE relay between caller/recipient)      */
/* -------------------------------------------------------------------------- */

/**
 * SignalingSocketManager — connects to /ws/signaling/{sessionId}/{role} and
 * relays WebRTC SDP/ICE messages between the two peers. Messages are JSON
 * text frames with a `type` of offer/answer/ice/bye (plus any raw payload).
 */
export class SignalingSocketManager {
  constructor(sessionId, role, { onMessage, onOpen, onClose, onError } = {}) {
    this.sessionId = sessionId;
    this.role = role;
    this.onMessage = onMessage || (() => {});
    this.onOpen = onOpen || (() => {});
    this.onClose = onClose || (() => {});
    this.onError = onError || (() => {});
    this.ws = null;
    this.readyState = WebSocket.CONNECTING;
  }

  connect() {
    if (this.ws && this.readyState === WebSocket.OPEN) return this.ws;
    const url = `${WS_URL}/ws/signaling/${this.sessionId}/${this.role}`;
    this.ws = new WebSocket(url);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      this.readyState = WebSocket.OPEN;
      this.onOpen();
    };
    this.ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          this.onMessage(JSON.parse(ev.data));
        } catch (err) {
          this.onError(err);
        }
      }
    };
    this.ws.onclose = () => {
      this.readyState = WebSocket.CLOSED;
      this.onClose();
    };
    this.ws.onerror = (err) => {
      this.onError(err);
    };
    return this.ws;
  }

  /** Send a signaling message (offer/answer/ice/bye). */
  send(message) {
    if (!this.ws || this.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(message));
    return true;
  }

  close() {
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {
        /* ignore */
      }
    }
    this.ws = null;
    this.readyState = WebSocket.CLOSED;
  }
}

/* The 5 SIH demo scenarios, mirroring backend DEMO_SCENARIOS. */
export const DEMO_SCENARIOS = [
  { id: "demo_1_normal", label: "Demo 1: Normal", expected: "NORMAL" },
  { id: "demo_2_genuine_scam", label: "Demo 2: Genuine Scam", expected: "WARN_FRAUD" },
  { id: "demo_3_cloned_benign", label: "Demo 3: Cloned Benign", expected: "CAUTION_VOICE" },
  { id: "demo_4_compressed_scam", label: "Demo 4: Compressed Scam", expected: "CRITICAL_ALERT" },
  { id: "demo_5_asr_ambiguity", label: "Demo 5: ASR Ambiguity", expected: "UNABLE_TO_VERIFY" },
];
