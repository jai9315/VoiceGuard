import { SPAN_META, toneClass } from "../lib/constants.js";

// Renders transcript text with inline color-coded highlights for critical
// spans (matched by char_start/char_end). Handles overlaps by assigning each
// character to its earliest-starting span.
export default function SpanHighlight({ text = "", spans = [] }) {
  if (!text) return null;

  // Build a per-character map of the span type (earliest span wins on overlap).
  const charMap = new Array(text.length).fill(null);
  const ordered = [...spans]
    .filter((s) => s.char_start != null && s.char_end != null)
    .sort((a, b) => a.char_start - b.char_start);

  for (const s of ordered) {
    const start = Math.max(0, s.char_start);
    const end = Math.min(text.length, s.char_end);
    for (let i = start; i < end; i++) {
      if (charMap[i] === null) charMap[i] = s;
    }
  }

  // Group consecutive chars with the same span into segments.
  const segments = [];
  let i = 0;
  while (i < text.length) {
    const span = charMap[i];
    let j = i;
    while (j < text.length && charMap[j] === span) j++;
    segments.push({ text: text.slice(i, j), span });
    i = j;
  }

  return (
    <span className="whitespace-pre-wrap break-words">
      {segments.map((seg, idx) =>
        seg.span ? (
          <mark
            key={idx}
            className={`rounded px-1 py-0.5 font-medium ${toneClass(
              (SPAN_META[seg.span.span_type] || { tone: "muted" }).tone
            )} shadow-sm`}
            title={`${seg.span.span_type}${seg.span.normalized_value ? " · " + seg.span.normalized_value : ""}`}
          >
            {seg.text}
          </mark>
        ) : (
          <span key={idx}>{seg.text}</span>
        )
      )}
    </span>
  );
}
