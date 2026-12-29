// Shared styling + label constants for the VoiceGuard dashboard.

// The 6 DecisionResult.action states → color token + human label.
export const ACTION_META = {
  NORMAL: { label: "NORMAL", tone: "ok", desc: "No threat detected" },
  VERIFY: { label: "VERIFY", tone: "verify", desc: "Verify before acting" },
  CAUTION_VOICE: { label: "CAUTION VOICE", tone: "warn", desc: "Synthetic voice caution" },
  WARN_FRAUD: { label: "WARN FRAUD", tone: "warn", desc: "Fraud risk warning" },
  CRITICAL_ALERT: { label: "CRITICAL ALERT", tone: "crit", desc: "High-confidence scam" },
  UNABLE_TO_VERIFY: { label: "UNABLE TO VERIFY", tone: "verify", desc: "Uncertain — clarify" },
  ERROR: { label: "ERROR", tone: "danger", desc: "Pipeline error" },
};

export const ACTIONS = Object.keys(ACTION_META);

// Critical span types → color + short label.
export const SPAN_META = {
  NEGATION: { label: "NEGATION", tone: "verify" },
  AMOUNT: { label: "AMOUNT", tone: "warn" },
  IDENTITY_CLAIM: { label: "IDENTITY CLAIM", tone: "accent" },
  CREDENTIAL_REQUEST: { label: "CREDENTIAL REQUEST", tone: "danger" },
  PAYMENT_REQUEST: { label: "PAYMENT REQUEST", tone: "crit" },
  REMOTE_ACCESS_REQUEST: { label: "REMOTE ACCESS", tone: "crit" },
  URGENCY_SECRECY: { label: "URGENCY/SECRECY", tone: "warn" },
};

export const SPAN_TYPES = Object.keys(SPAN_META);

// Fraud-intent labels → display color.
export const LABEL_META = {
  SAFE_CONTEXT: { tone: "ok", label: "SAFE CONTEXT" },
  IDENTITY_CLAIM: { tone: "accent", label: "IDENTITY CLAIM" },
  URGENCY_PRESSURE: { tone: "warn", label: "URGENCY PRESSURE" },
  SECRECY_PRESSURE: { tone: "warn", label: "SECRECY PRESSURE" },
  CREDENTIAL_REQUEST: { tone: "danger", label: "CREDENTIAL REQUEST" },
  PAYMENT_REQUEST: { tone: "crit", label: "PAYMENT REQUEST" },
  REMOTE_ACCESS_REQUEST: { tone: "crit", label: "REMOTE ACCESS REQUEST" },
  HARMFUL_ACTION: { tone: "crit", label: "HARMFUL ACTION" },
};

// Identity status → color.
export const IDENTITY_META = {
  VERIFIED: { tone: "ok", label: "VERIFIED" },
  UNVERIFIED: { tone: "muted", label: "UNVERIFIED" },
  FAILED: { tone: "crit", label: "FAILED" },
};

// Tone → Tailwind class bundle (text/bg/border/ring).
export const TONE_CLASSES = {
  ok: "text-vg-ok border-vg-ok/40 bg-vg-ok/10",
  warn: "text-vg-warn border-vg-warn/40 bg-vg-warn/10",
  crit: "text-vg-crit border-vg-crit/40 bg-vg-crit/10",
  danger: "text-vg-danger border-vg-danger/40 bg-vg-danger/10",
  verify: "text-vg-verify border-vg-verify/40 bg-vg-verify/10",
  accent: "text-vg-accent border-vg-accent/40 bg-vg-accent/10",
  muted: "text-vg-muted border-vg-line bg-vg-panel2",
};

export const toneClass = (tone) => TONE_CLASSES[tone] || TONE_CLASSES.muted;

// Format milliseconds.
export const fmtMs = (ms) =>
  ms == null ? "—" : `${Math.round(ms)} ms`;

// Format a fraction as a percentage.
export const fmtPct = (p, digits = 2) =>
  p == null ? "—" : `${(p * 100).toFixed(digits)}%`;

// Format an epoch timestamp into HH:MM:SS.
export const fmtClock = (ts) => {
  if (!ts) return "00:00:00";
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
};
