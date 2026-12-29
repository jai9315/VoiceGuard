import { useSession } from "../context/SessionContext.jsx";
import { fmtPct } from "../lib/constants.js";

// Audio Authenticity Gauge: spoof_prob, bonafide_logit, model variant.
export default function AudioGauge() {
  const { audio, decision } = useSession();

  const spoof = audio?.spoof_prob ?? 0;
  const bona = audio?.bonafide_logit;
  const variant = audio?.model_variant || "aasist-l";
  const isSynth = (decision?.evidence_summary?.audio?.is_synthetic ?? false);

  // Circular gauge (SVG) for spoof_prob.
  const R = 52;
  const C = 2 * Math.PI * R;
  const pct = Math.max(0, Math.min(1, spoof));
  const dash = C * pct;
  const color = pct >= 0.5 ? "#f43f5e" : pct >= 0.25 ? "#f59e0b" : "#22c55e";

  return (
    <div className="vg-panel flex flex-col items-center p-4">
      <div className="mb-3 text-sm font-semibold text-vg-text">
        🎧 Audio Authenticity
      </div>

      <div className="relative flex items-center justify-center">
        <svg width="140" height="140" viewBox="0 0 140 140">
          <circle
            cx="70"
            cy="70"
            r={R}
            fill="none"
            stroke="#243246"
            strokeWidth="10"
          />
          <circle
            cx="70"
            cy="70"
            r={R}
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={`${dash} ${C - dash}`}
            transform="rotate(-90 70 70)"
            style={{ transition: "stroke-dasharray 0.4s ease, stroke 0.4s ease" }}
          />
          <text x="70" y="66" textAnchor="middle" className="fill-vg-text text-lg font-semibold">
            {fmtPct(spoof, 0)}
          </text>
          <text x="70" y="84" textAnchor="middle" className="fill-vg-muted text-[10px] uppercase tracking-wider">
            spoof prob
          </text>
        </svg>
        <div
          className={`absolute rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
            isSynth
              ? "bg-vg-crit/15 text-vg-crit"
              : "bg-vg-ok/15 text-vg-ok"
          }`}
          style={{ bottom: "18px" }}
        >
          {isSynth ? "SYNTHETIC" : "GENUINE"}
        </div>
      </div>

      <div className="mt-3 grid w-full grid-cols-2 gap-2 text-xs">
        <Stat label="bonafide logit" value={bona == null ? "—" : bona.toFixed(2)} mono />
        <Stat label="model variant" value={variant} mono />
        <Stat label="window count" value={audio?.window_count ?? "—"} mono />
        <Stat label="audio latency" value={audio?.latency_ms != null ? `${audio.latency_ms.toFixed(1)} ms` : "—"} mono />
      </div>
    </div>
  );
}

function Stat({ label, value, mono }) {
  return (
    <div className="vg-stat">
      <div className="text-[10px] uppercase tracking-wider text-vg-muted">{label}</div>
      <div className={`text-sm text-vg-text ${mono ? "font-mono" : ""}`}>{value}</div>
    </div>
  );
}
