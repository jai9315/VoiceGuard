import { useEffect, useState, useCallback } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Cell,
} from "recharts";
import { getEvaluationSummary } from "../api/voiceguardClient.js";

const CHART_COLORS = ["#38bdf8", "#22d3ee", "#a78bfa", "#f59e0b", "#f43f5e", "#22c55e"];

const EMPTY_HINT = "Not yet run — run the matching script under experiments/ to populate this panel.";

// View 4 — Evaluation Dashboard.
export default function EvaluationView() {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getEvaluationSummary();
      setSummary(data);
    } catch (e) {
      setError(String(e?.message || e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const exps = summary?.experiments || {};

  return (
    <div className="p-5">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-vg-text">📊 Evaluation Dashboard</h2>
          <p className="text-xs text-vg-muted">
            Experiment results loaded from the backend's experiments/ directory.
          </p>
        </div>
        <button className="vg-btn" onClick={load} disabled={loading}>
          {loading ? "⏳ Loading…" : "↻ Refresh"}
        </button>
      </div>

      {error && (
        <div className="mb-3 vg-chip border-vg-danger/40 bg-vg-danger/10 text-vg-danger">
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <ExperimentCard title="E0 — AASIST Clean-Clone EER" exp={exps.e0}>
          {(data) => <E0E1Charts data={data} />}
        </ExperimentCard>

        <ExperimentCard title="E1 — Channel Degradation (C0–C5)" exp={exps.e1}>
          {(data) => <E1Charts data={data} />}
        </ExperimentCard>

        <ExperimentCard title="E2 — ASR Error Propagation (te-en)" exp={exps.e2}>
          {(data) => <E2E3Charts data={data} lang="te-en" />}
        </ExperimentCard>

        <ExperimentCard title="E3 — Language Breakdown (hi-en)" exp={exps.e3}>
          {(data) => <E2E3Charts data={data} lang="hi-en" />}
        </ExperimentCard>

        <ExperimentCard title="E4 — 2×2 Cross-Layer Matrix" exp={exps.e4_e5}>
          {(data) => <E4Matrix data={data} />}
        </ExperimentCard>

        <ExperimentCard title="E5 — Streaming Intervention Timing" exp={exps.e4_e5}>
          {(data) => <E5Charts data={data} />}
        </ExperimentCard>
      </div>
    </div>
  );
}

function ExperimentCard({ title, exp, children }) {
  const status = exp?.status;
  const data = exp?.data;
  const available = status === "available" && data;

  return (
    <div className="vg-panel flex flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <span className="text-sm font-semibold text-vg-text">{title}</span>
        <StatusBadge status={status} />
      </div>
      {!available ? (
        <div className="flex flex-1 items-center rounded-md border border-dashed border-vg-line bg-vg-panel2/40 p-4 text-center">
          <p className="text-xs text-vg-muted">{EMPTY_HINT}</p>
        </div>
      ) : (
        <div className="flex-1">{children(data)}</div>
      )}
    </div>
  );
}

function StatusBadge({ status }) {
  const map = {
    available: { tone: "ok", label: "AVAILABLE" },
    not_run: { tone: "muted", label: "NOT RUN" },
    error: { tone: "danger", label: "ERROR" },
  };
  const m = map[status] || { tone: "muted", label: status || "—" };
  const cls =
    m.tone === "ok"
      ? "text-vg-ok border-vg-ok/40 bg-vg-ok/10"
      : m.tone === "danger"
      ? "text-vg-danger border-vg-danger/40 bg-vg-danger/10"
      : "text-vg-muted border-vg-line bg-vg-panel2";
  return <span className={`vg-chip ${cls}`}>{m.label}</span>;
}

/* ---------- E0 / E1 -------------------------------------------------- */

function extractEerByAttack(data) {
  // data.variants_results = { variant: { attack: { eer_pct, genuine_fpr_pct } } }
  const vr = data?.variants_results || {};
  const firstVariant = Object.values(vr)[0] || {};
  return Object.entries(firstVariant).map(([attack, m]) => ({
    attack,
    eer: m.eer_pct ?? m.eer ?? 0,
    fpr: m.genuine_fpr_pct ?? m.genuine_fpr ?? 0,
  }));
}

function E0E1Charts({ data }) {
  const rows = extractEerByAttack(data);
  if (!rows.length) return <EmptyData />;
  return (
    <div className="space-y-3">
      <ChartCard title="EER by attack type (clean clone)">
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 8, left: -16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2a3d" />
            <XAxis dataKey="attack" tick={{ fill: "#6b7a92", fontSize: 11 }} />
            <YAxis tick={{ fill: "#6b7a92", fontSize: 11 }} unit="%" />
            <Tooltip
              contentStyle={{ background: "#0d1421", border: "1px solid #243246", borderRadius: 6 }}
              labelStyle={{ color: "#dbe4f0" }}
            />
            <Bar dataKey="eer" name="EER %" radius={[4, 4, 0, 0]}>
              {rows.map((_, i) => (
                <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <DataTable
        headers={["Attack", "EER %", "Genuine FPR %"]}
        rows={rows.map((r) => [r.attack, fmtPct(r.eer / 100), fmtPct(r.fpr / 100)])}
      />
    </div>
  );
}

function E1Charts({ data }) {
  const rows = extractEerByAttack(data);
  if (!rows.length) return <EmptyData />;
  return (
    <div className="space-y-3">
      <ChartCard title="EER by attack type (degraded channels)">
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 8, left: -16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2a3d" />
            <XAxis dataKey="attack" tick={{ fill: "#6b7a92", fontSize: 11 }} />
            <YAxis tick={{ fill: "#6b7a92", fontSize: 11 }} unit="%" />
            <Tooltip
              contentStyle={{ background: "#0d1421", border: "1px solid #243246", borderRadius: 6 }}
              labelStyle={{ color: "#dbe4f0" }}
            />
            <Bar dataKey="eer" name="EER %" fill="#f43f5e" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <DataTable
        headers={["Attack", "EER %", "Genuine FPR %"]}
        rows={rows.map((r) => [r.attack, fmtPct(r.eer / 100), fmtPct(r.fpr / 100)])}
      />
    </div>
  );
}

/* ---------- E2 / E3 -------------------------------------------------- */

function extractAsrMetrics(data) {
  return {
    wer: data?.wer?.avg ?? 0,
    cser: data?.cser?.overall ?? 0,
    dfr_fp: data?.dfr?.fp_flip_rate ?? 0,
    dfr_fn: data?.dfr?.fn_flip_rate ?? 0,
    scamRecall: data?.scam_recall ?? 0,
  };
}

function E2E3Charts({ data, lang }) {
  const m = extractAsrMetrics(data);
  return (
    <div className="space-y-3">
      <ChartCard title={`${lang} — WER / CSER / DFR`}>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart
            data={[
              { metric: "WER", value: m.wer },
              { metric: "CSER", value: m.cser },
              { metric: "DFR FP", value: m.dfr_fp },
              { metric: "DFR FN", value: m.dfr_fn },
              { metric: "Scam Recall", value: m.scamRecall },
            ]}
            margin={{ top: 8, right: 12, bottom: 8, left: -16 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2a3d" />
            <XAxis dataKey="metric" tick={{ fill: "#6b7a92", fontSize: 10 }} />
            <YAxis tick={{ fill: "#6b7a92", fontSize: 11 }} />
            <Tooltip
              contentStyle={{ background: "#0d1421", border: "1px solid #243246", borderRadius: 6 }}
              labelStyle={{ color: "#dbe4f0" }}
            />
            <Bar dataKey="value" name="Rate" radius={[4, 4, 0, 0]}>
              {[0, 1, 2, 3, 4].map((i) => (
                <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <DataTable
        headers={["WER", "CSER", "DFR FP", "DFR FN", "Scam Recall"]}
        rows={[[fmtPct(m.wer), fmtPct(m.cser), fmtPct(m.dfr_fp), fmtPct(m.dfr_fn), fmtPct(m.scamRecall)]]}
      />
    </div>
  );
}

/* ---------- E4 / E5 -------------------------------------------------- */

function E4Matrix({ data }) {
  // data = { "Synthetic/Scam": { B0: {n, accuracy, scam_recall}, ... }, ... }
  const cells = Object.entries(data || {});
  if (!cells.length) return <EmptyData />;
  return (
    <div className="space-y-3">
      <DataTable
        headers={["Cell", "Baseline", "n", "Accuracy", "Scam Recall"]}
        rows={cells.flatMap(([cell, baselines]) =>
          Object.entries(baselines).map(([b, m]) => [
            cell,
            b,
            String(m.n),
            fmtPct(m.accuracy),
            fmtPct(m.scam_recall),
          ])
        )}
      />
    </div>
  );
}

function E5Charts({ data }) {
  const baselines = data?.baselines || {};
  const rows = Object.entries(baselines).map(([b, m]) => ({
    baseline: b,
    scamRecall: m.scam_recall ?? 0,
    falseInt: m.false_interruptions_per_100min ?? 0,
    leadTime: m.lead_time ?? 0,
  }));
  if (!rows.length) return <EmptyData />;
  return (
    <div className="space-y-3">
      <ChartCard title="B0–B4 comparison">
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 8, left: -16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e2a3d" />
            <XAxis dataKey="baseline" tick={{ fill: "#6b7a92", fontSize: 11 }} />
            <YAxis tick={{ fill: "#6b7a92", fontSize: 11 }} />
            <Tooltip
              contentStyle={{ background: "#0d1421", border: "1px solid #243246", borderRadius: 6 }}
              labelStyle={{ color: "#dbe4f0" }}
            />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="scamRecall" name="Scam Recall" fill="#38bdf8" radius={[3, 3, 0, 0]} />
            <Bar dataKey="falseInt" name="False Int/100min" fill="#f43f5e" radius={[3, 3, 0, 0]} />
            <Bar dataKey="leadTime" name="Lead Time (s)" fill="#a78bfa" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <DataTable
        headers={["Baseline", "Scam Recall", "False Int/100min", "Lead Time (s)", "n calls"]}
        rows={rows.map((r) => [
          r.baseline,
          fmtPct(r.scamRecall),
          String(Math.round(r.falseInt)),
          String(Math.round(r.leadTime)),
          String(baselines[r.baseline]?.n_calls ?? "—"),
        ])}
      />
    </div>
  );
}

/* ---------- shared bits ---------------------------------------------- */

function ChartCard({ title, children }) {
  return (
    <div>
      <div className="mb-1.5 text-xs font-medium text-vg-muted">{title}</div>
      {children}
    </div>
  );
}

function DataTable({ headers, rows }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="border-b border-vg-line text-left text-vg-muted">
            {headers.map((h) => (
              <th key={h} className="px-2 py-1 font-medium">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-vg-line/50">
              {row.map((cell, j) => (
                <td key={j} className="px-2 py-1 font-mono text-vg-text">{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function EmptyData() {
  return <p className="text-xs text-vg-muted">Data present but no chartable metrics found.</p>;
}

function fmtPct(p) {
  if (p == null || Number.isNaN(p)) return "—";
  return `${(p * 100).toFixed(2)}%`;
}
