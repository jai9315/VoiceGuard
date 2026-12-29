import { useSession } from "../context/SessionContext.jsx";
import { toneClass, IDENTITY_META } from "../lib/constants.js";

// Persistent connection + session status indicator.
export default function SessionStatus() {
  const {
    session,
    identity,
    callActive,
    audioWsOpen,
    signalWsOpen,
    streaming,
    error,
    startSession,
    endSession,
  } = useSession();

  const idMeta = IDENTITY_META[identity.status] || IDENTITY_META.UNVERIFIED;

  return (
    <div className="vg-panel flex flex-wrap items-center gap-3 p-3">
      {/* Session + start/end */}
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              callActive ? "bg-vg-ok animate-pulseRing" : "bg-vg-muted"
            }`}
          />
          <div className="leading-tight">
            <div className="text-xs uppercase tracking-wider text-vg-muted">
              Session
            </div>
            <div className="font-mono text-xs text-vg-text">
              {session?.sessionId ? session.sessionId.slice(0, 18) + "…" : "—"}
            </div>
          </div>
        </div>

        {callActive ? (
          <button className="vg-btn-danger" onClick={endSession}>
            ⏹ End Session
          </button>
        ) : (
          <button className="vg-btn-primary" onClick={startSession}>
            ▶ Start Session
          </button>
        )}
      </div>

      {/* Connection indicators */}
      <div className="ml-auto flex flex-wrap items-center gap-2">
        <Dot label="Audio WS" on={audioWsOpen} tone="accent" />
        <Dot label="Signaling WS" on={signalWsOpen} tone="verify" />
        <Dot label="Mic Stream" on={streaming} tone="ok" />
        <span
          className={`vg-chip ${toneClass(idMeta.tone)}`}
          title="Identity verification is strictly decoupled from audio authenticity"
        >
          👤 {idMeta.label}
          {identity.method ? ` · ${identity.method}` : ""}
        </span>
        {error && (
          <span className="vg-chip text-vg-danger border-vg-danger/40 bg-vg-danger/10" title={error}>
            ⚠ error
          </span>
        )}
      </div>
    </div>
  );
}

function Dot({ label, on, tone }) {
  const toneColor = {
    accent: on ? "bg-vg-accent" : "bg-vg-muted",
    verify: on ? "bg-vg-verify" : "bg-vg-muted",
    ok: on ? "bg-vg-ok" : "bg-vg-muted",
  }[tone];
  return (
    <span
      className={`vg-chip ${on ? "border-vg-line bg-vg-panel2" : "opacity-50"}`}
    >
      <span className={`h-2 w-2 rounded-full ${toneColor} ${on ? "animate-pulseRing" : ""}`} />
      {label}
    </span>
  );
}
