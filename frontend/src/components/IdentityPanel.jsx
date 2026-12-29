import { useState } from "react";
import { useSession } from "../context/SessionContext.jsx";
import { IDENTITY_META, toneClass } from "../lib/constants.js";

// Independent Identity Verification Panel.
// Emphasizes that a genuine voice never auto-verifies identity.
export default function IdentityPanel() {
  const { identity, verifyIdentity, session } = useSession();
  const [busy, setBusy] = useState(false);
  const meta = IDENTITY_META[identity.status] || IDENTITY_META.UNVERIFIED;

  const run = async (status, method) => {
    if (!session) return;
    setBusy(true);
    try {
      await verifyIdentity(status, method);
    } catch (_) {
      /* error surfaced via context */
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="vg-panel p-4">
      <div className="mb-3 flex items-center justify-between">
        <span className="text-sm font-semibold text-vg-text">👤 Identity Verification</span>
        <span className={`vg-chip ${toneClass(meta.tone)}`}>{meta.label}</span>
      </div>

      {identity.method && (
        <div className="mb-3 text-xs text-vg-muted">
          Last method: <span className="font-mono text-vg-text">{identity.method}</span>
        </div>
      )}

      <div className="mb-3 rounded-md border border-vg-warn/30 bg-vg-warn/5 p-2 text-[11px] leading-relaxed text-vg-warn/90">
        ⚠ Identity is <strong>strictly decoupled</strong> from audio authenticity. A
        genuine voice never auto-verifies identity — verification is an
        independent, registered-device check.
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          className="vg-btn"
          disabled={busy || !session}
          onClick={() => run("VERIFIED", "registered-device")}
        >
          ✓ Verify (registered device)
        </button>
        <button
          className="vg-btn"
          disabled={busy || !session}
          onClick={() => run("UNVERIFIED", "none")}
        >
          ○ Mark Unverified
        </button>
        <button
          className="vg-btn-danger"
          disabled={busy || !session}
          onClick={() => run("FAILED", "manual")}
        >
          ✕ Fail Verification
        </button>
      </div>
    </div>
  );
}
