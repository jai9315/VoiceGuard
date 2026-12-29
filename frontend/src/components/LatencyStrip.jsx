import { useSession } from "../context/SessionContext.jsx";
import { fmtMs } from "../lib/constants.js";

// Live Latency Strip: latest + P95 end-to-end latency per stage.
export default function LatencyStrip() {
  const { latency } = useSession();

  // latency = { audio: { p95_ms, count }, fraud: { p95_ms, count } }
  const stages = Object.entries(latency);

  return (
    <div className="vg-panel p-4">
      <div className="mb-3 text-sm font-semibold text-vg-text">⚡ Live Latency</div>

      {stages.length === 0 ? (
        <p className="text-xs text-vg-muted">No latency samples yet.</p>
      ) : (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {stages.map(([stage, info]) => (
            <div key={stage} className="vg-stat">
              <div className="flex items-center justify-between">
                <span className="text-[10px] uppercase tracking-wider text-vg-muted">
                  {stage}
                </span>
                <span className="text-[10px] text-vg-muted">{info.count} samples</span>
              </div>
              <div className="mt-1 font-mono text-sm text-vg-text">
                P95 {fmtMs(info.p95_ms)}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="mt-2 text-[11px] text-vg-muted">
        End-to-end latency = audio authenticity + fraud classification stages.
      </div>
    </div>
  );
}
