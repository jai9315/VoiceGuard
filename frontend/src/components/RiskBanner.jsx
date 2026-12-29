import { useSession } from "../context/SessionContext.jsx";
import { ACTION_META, toneClass } from "../lib/constants.js";

// Color-coded streaming risk status banner for all 6 actions.
export default function RiskBanner() {
  const { decision } = useSession();
  const action = decision?.action;
  const meta = ACTION_META[action] || { tone: "muted", label: "NO DATA", desc: "Waiting for audio…" };

  return (
    <div className={`vg-panel overflow-hidden p-4 ${action ? "" : "opacity-80"}`}>
      <div className="flex items-center gap-3">
        <span
          className={`h-3 w-3 rounded-full ${
            action ? "animate-pulseRing" : ""
          } ${
            {
              ok: "bg-vg-ok",
              warn: "bg-vg-warn",
              crit: "bg-vg-crit",
              danger: "bg-vg-danger",
              verify: "bg-vg-verify",
              muted: "bg-vg-muted",
            }[meta.tone] || "bg-vg-muted"
          }`}
        />
        <div className="flex-1">
          <div className="flex items-baseline gap-2">
            <span className={`text-lg font-bold tracking-wider ${toneClass(meta.tone)}`}>
              {meta.label}
            </span>
            <span className="text-xs text-vg-muted">{meta.desc}</span>
          </div>
          {decision?.reasons && decision.reasons.length > 0 && (
            <div className="mt-1 flex flex-wrap gap-1">
              {decision.reasons.slice(0, 4).map((r, i) => (
                <span
                  key={i}
                  className="rounded bg-vg-panel2 px-1.5 py-0.5 text-[11px] text-vg-muted"
                >
                  {r}
                </span>
              ))}
            </div>
          )}
        </div>
        {decision?.severity != null && (
          <div className="text-right">
            <div className="text-[10px] uppercase tracking-wider text-vg-muted">
              Severity
            </div>
            <div className="font-mono text-sm text-vg-text">
              {decision.severity}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
