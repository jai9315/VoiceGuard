import { SPAN_META, toneClass } from "../lib/constants.js";

// A single critical-span pill.
export default function SpanPill({ span, compact = false }) {
  const meta = SPAN_META[span.span_type] || { tone: "muted", label: span.span_type };
  return (
    <span
      className={`vg-chip ${toneClass(meta.tone)} ${compact ? "px-1.5 py-0 text-[10px]" : ""}`}
      title={
        span.normalized_value
          ? `${span.span_type}: ${span.normalized_value}`
          : span.span_type
      }
    >
      <span className="font-semibold">{meta.label}</span>
      {span.normalized_value && (
        <span className="font-mono opacity-80">{span.normalized_value}</span>
      )}
    </span>
  );
}
