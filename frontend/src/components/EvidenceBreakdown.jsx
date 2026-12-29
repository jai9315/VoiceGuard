import { useSession } from "../context/SessionContext.jsx";
import { fmtPct, fmtMs, IDENTITY_META, toneClass } from "../lib/constants.js";

// Security Alert & Evidence Breakdown — separates the four evidence layers
// {A, F, I, U} and lists reasons + recommended user action (advisory only).
export default function EvidenceBreakdown() {
  const { decision } = useSession();
  const ev = decision?.evidence_summary;

  if (!decision) {
    return (
      <div className="p-6 text-center text-sm text-vg-muted">
        Waiting for a decision to analyze. Start a session or replay a demo.
      </div>
    );
  }

  const A = ev?.audio;
  const F = ev?.fraud;
  const I = ev?.identity;
  const U = ev?.uncertainty;
  const idMeta = IDENTITY_META[I] || IDENTITY_META.UNVERIFIED;

  return (
    <div className="p-5">
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <span className="text-sm font-semibold text-vg-text">
          🔍 Why this alert triggered
        </span>
        <span className="text-xs text-vg-muted">
          — four independent evidence layers, fused by the policy engine
        </span>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        {/* A — Audio */}
        <Layer tone="accent" code="A" title="Audio Evidence">
          <Row k="spoof_prob" v={fmtPct(A?.spoof_prob)} />
          <Row k="is_synthetic" v={A?.is_synthetic ? "Yes" : "No"} />
          <Row k="available" v={A?.is_available ? "Yes" : "No"} />
          <Hint>
            AASIST-L live score of the remote caller's 4.04 s window. Pure audio
            authenticity — never influenced by identity.
          </Hint>
        </Layer>

        {/* F — Fraud */}
        <Layer tone="crit" code="F" title="Conversation / Fraud Evidence">
          <Row k="is_scam" v={F?.is_scam ? "Yes" : "No"} />
          <Row k="risk_score" v={fmtPct(F?.risk_score)} />
          <Row k="sensitive request" v={F?.has_sensitive_request ? "Yes" : "No"} />
          <Row k="high fraud" v={F?.high_fraud ? "Yes" : "No"} />
          {F?.active_labels?.length > 0 && (
            <div className="mt-2">
              <div className="text-[10px] uppercase tracking-wider text-vg-muted">
                Active labels
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {F.active_labels.map((l) => (
                  <span key={l} className="vg-chip tone-muted-inner border-vg-line bg-vg-panel2 text-[10px]">
                    {l}
                  </span>
                ))}
              </div>
            </div>
          )}
        </Layer>

        {/* I — Identity */}
        <Layer tone="ok" code="I" title="Identity Status">
          <span
            className={`vg-chip ${toneClass(idMeta.tone)}`}
          >
            {idMeta.label}
          </span>
          <Hint>
            Independent registered-device check. Decoupled from A — a verified
            identity can still be a scam (and vice versa).
          </Hint>
        </Layer>

        {/* U — Uncertainty */}
        <Layer tone="verify" code="U" title="ASR / Critical-Span Uncertainty">
          <Row
            k="span confidence"
            v={fmtPct(U?.critical_span_confidence)}
          />
          <Row k="n-best disagreement" v={U?.nbest_disagreement ? "Yes" : "No"} />
          <Row k="ambiguous" v={U?.ambiguous ? "Yes" : "No"} />
          {U?.ambiguous_span_types?.length > 0 && (
            <div className="mt-2">
              <div className="text-[10px] uppercase tracking-wider text-vg-muted">
                Ambiguous span types
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {U.ambiguous_span_types.map((t) => (
                  <span key={t} className="vg-chip border-vg-line bg-vg-panel2 text-[10px]">
                    {t}
                  </span>
                ))}
              </div>
            </div>
          )}
          <Hint>
            Low span confidence or n-best disagreement gates hard categorical
            actions into UNABLE_TO_VERIFY.
          </Hint>
        </Layer>
      </div>

      {/* reasons + recommended action */}
      <div className="mt-4 grid gap-3 md:grid-cols-2">
        <div className="vg-panel p-3">
          <div className="mb-1.5 text-xs font-semibold text-vg-text">Reasons</div>
          <ul className="space-y-1 text-xs text-vg-muted">
            {(decision.reasons || []).map((r, i) => (
              <li key={i} className="flex gap-1.5">
                <span className="text-vg-accent">›</span>
                <span>{r}</span>
              </li>
            ))}
          </ul>
        </div>
        <div className="vg-panel border-vg-warn/40 bg-vg-warn/5 p-3">
          <div className="mb-1.5 text-xs font-semibold text-vg-warn">
            Recommended user action
          </div>
          <div className="text-sm font-medium text-vg-text">
            {decision.recommended_user_action || "—"}
          </div>
          <div className="mt-2 text-[11px] text-vg-muted">
            ⚑ Advisory only — VoiceGuard never auto-terminates the call.
          </div>
        </div>
      </div>
    </div>
  );
}

function Layer({ tone, code, title, children }) {
  const codeColor = {
    accent: "text-vg-accent border-vg-accent/40 bg-vg-accent/10",
    crit: "text-vg-crit border-vg-crit/40 bg-vg-crit/10",
    ok: "text-vg-ok border-vg-ok/40 bg-vg-ok/10",
    verify: "text-vg-verify border-vg-verify/40 bg-vg-verify/10",
  }[tone];
  return (
    <div className="vg-panel p-3">
      <div className="mb-2 flex items-center gap-2">
        <span className={`vg-chip ${codeColor} font-mono font-bold`}>{code}</span>
        <span className="text-sm font-semibold text-vg-text">{title}</span>
      </div>
      <div className="space-y-1">{children}</div>
    </div>
  );
}

function Row({ k, v }) {
  return (
    <div className="flex items-center justify-between gap-2 text-xs">
      <span className="text-vg-muted">{k}</span>
      <span className="font-mono text-vg-text">{v}</span>
    </div>
  );
}

function Hint({ children }) {
  return <p className="mt-2 text-[11px] leading-relaxed text-vg-muted">{children}</p>;
}
