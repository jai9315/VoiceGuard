import { useSession } from "../context/SessionContext.jsx";
import SpanHighlight from "../components/SpanHighlight.jsx";
import SpanPill from "../components/SpanPill.jsx";
import { LABEL_META, toneClass, SPAN_META } from "../lib/constants.js";

// View 2 — Transcript Analysis.
export default function TranscriptView() {
  const { transcript, spans, decision, identity } = useSession();

  const fraud = decision?.evidence_summary?.fraud;
  const labelProbs = fraud?.label_probs || {};
  const activeLabels = fraud?.active_labels || [];

  return (
    <div className="grid gap-4 p-5 lg:grid-cols-3">
      {/* Transcript stream */}
      <div className="vg-panel flex flex-col lg:col-span-2">
        <div className="vg-panel-header">
          <span className="text-sm font-semibold text-vg-text">📜 Rolling transcript</span>
          <span className="text-xs text-vg-muted">{transcript.length} turns</span>
        </div>
        <div className="max-h-[60vh] space-y-2 overflow-y-auto p-4">
          {transcript.length === 0 ? (
            <p className="text-sm text-vg-muted">
              No transcript yet. Start a call or replay a demo to see live
              transcript analysis.
            </p>
          ) : (
            transcript.map((t, i) => (
              <div key={i} className="vg-stat">
                <div className="mb-1 flex items-center gap-2">
                  <span className="font-mono text-[10px] text-vg-muted">
                    #{String(i + 1).padStart(2, "0")}
                  </span>
                  <span className="text-[10px] text-vg-muted">
                    {new Date(t.ts).toLocaleTimeString()}
                  </span>
                  {t.spans.length > 0 && (
                    <span className="text-[10px] text-vg-accent">
                      {t.spans.length} critical span{t.spans.length > 1 ? "s" : ""}
                    </span>
                  )}
                </div>
                <div className="text-sm leading-relaxed text-vg-text">
                  <SpanHighlight text={t.text} spans={t.spans} />
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      {/* Side column: labels + spans */}
      <div className="space-y-4">
        {/* Active fraud-intent labels with probabilities */}
        <div className="vg-panel p-4">
          <div className="mb-3 text-sm font-semibold text-vg-text">
            🏷️ Fraud-intent labels
          </div>
          {Object.keys(labelProbs).length === 0 ? (
            <p className="text-xs text-vg-muted">No fraud predictions yet.</p>
          ) : (
            <div className="space-y-1.5">
              {Object.entries(labelProbs)
                .filter(([label]) => activeLabels.includes(label))
                .map(([label, prob]) => {
                  const meta = LABEL_META[label] || { tone: "muted", label };
                  return (
                    <div key={label}>
                      <div className="mb-0.5 flex items-center justify-between text-xs">
                        <span className={toneClass(meta.tone)}>{meta.label}</span>
                        <span className="font-mono text-vg-muted">
                          {(prob * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded bg-vg-panel2">
                        <div
                          className={`h-full rounded ${
                            {
                              ok: "bg-vg-ok",
                              warn: "bg-vg-warn",
                              crit: "bg-vg-crit",
                              danger: "bg-vg-danger",
                              verify: "bg-vg-verify",
                              accent: "bg-vg-accent",
                            }[meta.tone] || "bg-vg-muted"
                          }`}
                          style={{ width: `${Math.min(100, prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
            </div>
          )}
        </div>

        {/* Critical spans inventory */}
        <div className="vg-panel p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-sm font-semibold text-vg-text">
              📌 Critical spans
            </span>
            <span className="text-xs text-vg-muted">{spans.length} found</span>
          </div>
          {spans.length === 0 ? (
            <p className="text-xs text-vg-muted">No critical spans extracted.</p>
          ) : (
            <div className="space-y-1.5">
              {spans.map((s, i) => (
                <div key={i} className="flex items-center gap-2">
                  <SpanPill span={s} compact />
                  {s.normalized_value && (
                    <span className="font-mono text-[10px] text-vg-muted">
                      → {s.normalized_value}
                    </span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Span legend */}
        <div className="vg-panel p-4">
          <div className="mb-2 text-sm font-semibold text-vg-text">Legend</div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(SPAN_META).map(([type, meta]) => (
              <span key={type} className={`vg-chip ${toneClass(meta.tone)}`}>
                {meta.label}
              </span>
            ))}
          </div>
          <p className="mt-2 text-[11px] text-vg-muted">
            Identity: {identity.status}
          </p>
        </div>
      </div>
    </div>
  );
}
