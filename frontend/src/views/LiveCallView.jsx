import { useEffect, useState, useRef } from "react";
import { useSession } from "../context/SessionContext.jsx";
import AudioGauge from "../components/AudioGauge.jsx";
import RiskBanner from "../components/RiskBanner.jsx";
import IdentityPanel from "../components/IdentityPanel.jsx";
import LatencyStrip from "../components/LatencyStrip.jsx";

// View 1 — Live Call Dashboard.
export default function LiveCallView() {
  const {
    session,
    callActive,
    role,
    streaming,
    audioWsOpen,
    sendSignaling,
    startSession,
    endSession,
    setRole,
    startCallerAudio,
    stopCallerAudio,
  } = useSession();

  const [elapsed, setElapsed] = useState(0);
  const [pcState, setPcState] = useState("idle");
  const pcRef = useRef(null);

  // Call timer.
  useEffect(() => {
    if (!callActive || !session?.callStartTs) {
      setElapsed(0);
      return;
    }
    const tick = () => {
      setElapsed(Math.floor(Date.now() / 1000 - session.callStartTs));
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [callActive, session?.callStartTs]);

  // Minimal WebRTC peer-connection setup, wired through the signaling WS.
  // The Caller creates an offer; the Recipient answers. ICE candidates are
  // relayed. This is functional but gracefully idles without a peer.
  const ensurePC = () => {
    if (pcRef.current) return pcRef.current;
    const pc = new RTCPeerConnection();
    pc.onconnectionstatechange = () => {
      setPcState(pc.connectionState);
    };
    pc.onicecandidate = (e) => {
      if (e.candidate) {
        // relay ICE via the signaling WS (best-effort)
        sendSignaling({ type: "ice", candidate: e.candidate.toJSON() });
      }
    };
    pcRef.current = pc;
    return pc;
  };

  const createOffer = async () => {
    try {
      const pc = ensurePC();
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      sendSignaling({ type: "offer", sdp: pc.localDescription });
      setPcState("offer-sent");
    } catch (e) {
      setPcState("error");
    }
  };

  // Reset PC when role changes or session ends.
  useEffect(() => {
    if (pcRef.current) {
      try {
        pcRef.current.close();
      } catch (_) {
        /* ignore */
      }
      pcRef.current = null;
    }
    setPcState(callActive ? "idle" : "idle");
  }, [role, callActive]);

  const fmt = (s) =>
    `${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(
      Math.floor((s % 3600) / 60)
    ).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;

  return (
    <div className="p-5">
      {/* Call header */}
      <div className="mb-4 flex flex-wrap items-center gap-4">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-vg-muted">
            Call timer
          </div>
          <div className="font-mono text-2xl text-vg-accent">{fmt(elapsed)}</div>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-[10px] uppercase tracking-wider text-vg-muted">
            Peer role
          </span>
          <div className="flex rounded-md border border-vg-line bg-vg-panel2 p-0.5">
            {["Caller", "Recipient"].map((r) => (
              <button
                key={r}
                onClick={() => setRole(r)}
                className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                  role === r
                    ? "bg-vg-accent/20 text-vg-accent"
                    : "text-vg-muted hover:text-vg-text"
                }`}
              >
                {r}
              </button>
            ))}
          </div>
        </div>

        <div className="ml-auto flex items-center gap-2">
          <span
            className={`vg-chip ${
              audioWsOpen
                ? "border-vg-accent/40 bg-vg-accent/10 text-vg-accent"
                : "border-vg-line bg-vg-panel2 text-vg-muted"
            }`}
          >
            {audioWsOpen ? "● Audio linked" : "○ Audio not linked"}
          </span>
          {callActive ? (
            <button
              className="vg-btn-danger"
              onClick={() => {
                stopCallerAudio();
                endSession();
              }}
            >
              ⏹ End Call
            </button>
          ) : (
            <button className="vg-btn-primary" onClick={startSession}>
              ▶ Start Call
            </button>
          )}
        </div>
      </div>

      {/* Mic / remote-track streamer */}
      <div className="mb-4 vg-panel p-4">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-sm font-semibold text-vg-text">
            🎤 Caller-track PCM streamer
          </span>
          <span className="text-xs text-vg-muted">
            {streaming ? "Streaming 16 kHz → /ws/audio" : "Idle"}
          </span>
        </div>
        <div className="flex flex-wrap gap-2">
          {callActive && (
            <>
              {!streaming ? (
                <button className="vg-btn-primary" onClick={startCallerAudio}>
                  🎙 Start caller-track stream
                </button>
              ) : (
                <button className="vg-btn" onClick={stopCallerAudio}>
                  ⏹ Stop stream
                </button>
              )}
              <button className="vg-btn" onClick={createOffer} disabled={!audioWsOpen}>
                📡 Create WebRTC offer
              </button>
              <span className="vg-chip border-vg-line bg-vg-panel2 text-vg-muted">
                PC state: {pcState}
              </span>
            </>
          )}
        </div>
        <p className="mt-2 text-[11px] text-vg-muted">
          Only the remote caller's audio track is forwarded to the audio
          WebSocket for AI detection. The local recipient's track is never
          analyzed.
        </p>
      </div>

      {/* Risk banner */}
      <div className="mb-4">
        <RiskBanner />
      </div>

      {/* Grid of panels */}
      <div className="grid gap-4 lg:grid-cols-3">
        <AudioGauge />
        <IdentityPanel />
        <LatencyStrip />
      </div>
    </div>
  );
}
