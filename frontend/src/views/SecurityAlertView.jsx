import { useSession } from "../context/SessionContext.jsx";
import EvidenceBreakdown from "../components/EvidenceBreakdown.jsx";
import { ACTION_META, toneClass } from "../lib/constants.js";

// View 3 — Security Alert & Evidence Breakdown.
export default function SecurityAlertView() {
  const { decision } = useSession();
  const action = decision?.action;
  const meta = ACTION_META[action] || { tone: "muted", label: "NO DATA" };

  return (
    <div className="p-5">
      {/* Alert header */}
      <div className="mb-4">
        <div
          className={`vg-panel flex items-center gap-3 border-l-4 p-4 ${
            {
              ok: "border-vg-ok",
              warn: "border-vg-warn",
              crit: "border-vg-crit",
              danger: "border-vg-danger",
              verify: "border-vg-verify",
              muted: "border-vg-line",
            }[meta.tone] || "border-vg-line"
          }`}
        >
          <span className="text-2xl">
            {action === "CRITICAL_ALERT" ? "🚨" : action === "WARN_FRAUD" ? "⚠️" : action === "NORMAL" ? "✅" : action === "UNABLE_TO_VERIFY" ? "❓" : "🛡️"}
          </span>
          <div>
            <div className={`text-lg font-bold tracking-wider ${toneClass(meta.tone)}`}>
              {meta.label}
            </div>
            <div className="text-xs text-vg-muted">{meta.desc}</div>
          </div>
          {decision?.is_scam != null && (
            <span className="ml-auto vg-chip border-vg-line bg-vg-panel2 text-vg-muted">
              is_scam: {String(decision.is_scam)}
            </span>
          )}
        </div>
      </div>

      <EvidenceBreakdown />
    </div>
  );
}
