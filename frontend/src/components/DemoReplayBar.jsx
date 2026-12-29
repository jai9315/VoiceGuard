import { useSession } from "../context/SessionContext.jsx";
import { DEMO_SCENARIOS } from "../api/voiceguardClient.js";
import { toneClass, ACTION_META } from "../lib/constants.js";

// SIH Demo Replay Bar — one-click buttons for all 5 demos.
export default function DemoReplayBar() {
  const { session, replayDemo, demoRunning, demoResult } = useSession();

  return (
    <div className="vg-panel p-3">
      <div className="mb-2 flex items-center gap-2">
        <span className="text-sm font-semibold text-vg-text">🎬 SIH Demo Replay</span>
        <span className="text-xs text-vg-muted">
          — replays run through the same live pipeline
        </span>
      </div>

      {!session ? (
        <p className="text-xs text-vg-muted">
          Start a session to replay a demo scenario.
        </p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {DEMO_SCENARIOS.map((d) => {
            const expected = ACTION_META[d.expected] || { tone: "muted" };
            return (
              <button
                key={d.id}
                disabled={demoRunning}
                onClick={() => replayDemo(d.id)}
                className="vg-btn group"
              >
                {d.label}
                <span className={`vg-chip ml-1 ${toneClass(expected.tone)}`}>
                  {d.expected}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {demoRunning && (
        <div className="mt-2 text-xs text-vg-muted">Running demo…</div>
      )}
      {demoResult && !demoRunning && (
        <div className="mt-2 flex items-center gap-2 text-xs">
          <span className="text-vg-muted">Last replay:</span>
          <span className="font-mono text-vg-text">{demoResult.demo_id}</span>
          <span className={`vg-chip ${toneClass((ACTION_META[demoResult.decision?.action] || {}).tone || "muted")}`}>
            {demoResult.decision?.action || "—"}
          </span>
          <span className="text-vg-muted">
            (expected {demoResult.expected_action})
          </span>
        </div>
      )}
    </div>
  );
}
