// src/components/OriginalityTab.js
// Phase 3: surfaces the Phase 2.6 originality predictions in the UI.
// Auto-loads from /data/originality_gnn.csv + /data/submission.csv (built into
// public/ from notebooks/phase2/). Falls back to file upload if missing.

import React, { useState, useEffect, useMemo, useCallback } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ScatterChart, Scatter, ReferenceLine, Cell,
} from 'recharts';
import {
  Award, AlertCircle, CheckCircle, Sparkles, TrendingUp, FileDown,
} from 'lucide-react';
import Papa from 'papaparse';

const PRED_PATH = '/data/originality_gnn.csv';
const SUB_PATH = '/data/submission.csv';

// Tier breaks from train_originality.py — keep in sync if those change.
const TIER_BREAKS = [0.30, 0.42, 0.55, 0.70];
const TIER_LABELS = ['Derivative', 'Below avg', 'Average', 'Above avg', 'Highly original'];

const fmt = (n, d = 3) => (n === null || n === undefined || Number.isNaN(n) ? '—' : Number(n).toFixed(d));

function tierOf(value) {
  if (value === null || Number.isNaN(value)) return -1;
  for (let i = 0; i < TIER_BREAKS.length; i++) if (value < TIER_BREAKS[i]) return i;
  return TIER_BREAKS.length;
}

function r2Of(preds, truths) {
  if (preds.length < 2) return null;
  const mean = truths.reduce((a, b) => a + b, 0) / truths.length;
  const ssRes = preds.reduce((a, p, i) => a + (truths[i] - p) ** 2, 0);
  const ssTot = truths.reduce((a, y) => a + (y - mean) ** 2, 0);
  if (ssTot === 0) return 0;
  return 1 - ssRes / ssTot;
}

function pairwiseAcc(preds, truths) {
  let correct = 0;
  let total = 0;
  for (let i = 0; i < preds.length; i++) {
    for (let j = i + 1; j < preds.length; j++) {
      if (truths[i] === truths[j]) continue;
      total += 1;
      if ((truths[i] > truths[j]) === (preds[i] > preds[j])) correct += 1;
    }
  }
  return total > 0 ? correct / total : null;
}

export default function OriginalityTab() {
  const [predRows, setPredRows] = useState(null);
  const [subRows, setSubRows] = useState(null);
  const [error, setError] = useState(null);
  const [loadState, setLoadState] = useState('loading'); // loading|ready|missing

  // Try auto-load from public/data; fall back to "missing" state with upload.
  useEffect(() => {
    let cancelled = false;
    async function loadCsv(path) {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`${path} ${res.status}`);
      const text = await res.text();
      const parsed = Papa.parse(text, { header: true, dynamicTyping: true, skipEmptyLines: true });
      return parsed.data;
    }
    (async () => {
      try {
        const [preds, subs] = await Promise.all([loadCsv(PRED_PATH), loadCsv(SUB_PATH)]);
        if (cancelled) return;
        setPredRows(preds);
        setSubRows(subs);
        setLoadState('ready');
      } catch (e) {
        if (cancelled) return;
        setLoadState('missing');
        setError(`${e.message} — upload originality_gnn.csv + submission.csv manually below.`);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const handleUpload = useCallback((kind) => (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const parsed = Papa.parse(e.target.result, { header: true, dynamicTyping: true, skipEmptyLines: true });
      if (kind === 'pred') setPredRows(parsed.data);
      else setSubRows(parsed.data);
      if ((kind === 'pred' ? predRows : true) && (kind === 'sub' ? subRows : true)) {
        // best-effort: as soon as both are loaded show ready
      }
      setLoadState((s) => (predRows && subRows ? 'ready' : s));
      setError(null);
    };
    reader.readAsText(file);
  }, [predRows, subRows]);

  // ── Derived data ────────────────────────────────────────────────────────────
  const summary = useMemo(() => {
    if (!predRows) return null;
    const pred = [];
    const real = [];
    const inGraph = [];
    predRows.forEach(r => {
      if (r.originality_predicted == null || r.originality_real == null) return;
      pred.push(Number(r.originality_predicted));
      real.push(Number(r.originality_real));
      inGraph.push(r.in_graph === true || r.in_graph === 'true');
    });
    const r2 = r2Of(pred, real);
    const pw = pairwiseAcc(pred, real);
    const mae = pred.reduce((a, p, i) => a + Math.abs(real[i] - p), 0) / pred.length;
    const rmse = Math.sqrt(pred.reduce((a, p, i) => a + (real[i] - p) ** 2, 0) / pred.length);
    const within = pred.filter((p, i) => Math.abs(real[i] - p) < 0.10).length / pred.length;
    const inIdx = inGraph.map((g, i) => g ? i : -1).filter(i => i >= 0);
    const outIdx = inGraph.map((g, i) => g ? -1 : i).filter(i => i >= 0);
    return {
      n: pred.length,
      r2_all: r2,
      r2_in: inIdx.length >= 2 ? r2Of(inIdx.map(i => pred[i]), inIdx.map(i => real[i])) : null,
      r2_out: outIdx.length >= 2 ? r2Of(outIdx.map(i => pred[i]), outIdx.map(i => real[i])) : null,
      pairwise: pw,
      mae,
      rmse,
      within,
      n_in: inIdx.length,
      n_out: outIdx.length,
    };
  }, [predRows]);

  const sortedPredictions = useMemo(() => {
    if (!predRows) return [];
    return [...predRows]
      .filter(r => r.originality_predicted != null)
      .sort((a, b) => Number(b.originality_predicted) - Number(a.originality_predicted));
  }, [predRows]);

  const tierCounts = useMemo(() => {
    if (!predRows) return [];
    const buckets = TIER_LABELS.map((l, i) => ({ tier: l, real: 0, predicted: 0, idx: i }));
    predRows.forEach(r => {
      const tReal = tierOf(Number(r.originality_real));
      const tPred = tierOf(Number(r.originality_predicted));
      if (tReal >= 0) buckets[tReal].real += 1;
      if (tPred >= 0) buckets[tPred].predicted += 1;
    });
    return buckets;
  }, [predRows]);

  const scatterData = useMemo(() => {
    if (!predRows) return [];
    return predRows
      .filter(r => r.originality_real != null && r.originality_predicted != null)
      .map(r => ({
        repo: r.repo,
        real: Number(r.originality_real),
        predicted: Number(r.originality_predicted),
        in_graph: r.in_graph === true || r.in_graph === 'true',
      }));
  }, [predRows]);

  const residualHistogram = useMemo(() => {
    if (!predRows) return [];
    const buckets = Array.from({ length: 13 }, (_, i) => ({
      bucket: `${(((i - 6) / 30) - (1 / 30)).toFixed(2)} – ${((i - 6) / 30).toFixed(2)}`,
      mid: (i - 6) / 30,
      count: 0,
    }));
    predRows.forEach(r => {
      if (r.originality_real == null || r.originality_predicted == null) return;
      const res = Number(r.originality_real) - Number(r.originality_predicted);
      const idx = Math.max(0, Math.min(12, Math.floor((res + 0.20) / (0.40 / 12))));
      buckets[idx].count += 1;
    });
    return buckets;
  }, [predRows]);

  // ── Renders ─────────────────────────────────────────────────────────────────
  if (loadState === 'loading') {
    return (
      <div className="space-y-4 bg-white/10 backdrop-blur-lg rounded-xl p-8 border border-white/20 text-center">
        <Sparkles className="mx-auto text-purple-300" size={48} />
        <p className="text-purple-200">Loading Phase 2.6 originality predictions…</p>
      </div>
    );
  }

  if (loadState === 'missing' || !predRows || !subRows) {
    return (
      <div className="space-y-4 bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <div className="flex items-center gap-2 text-amber-300">
          <AlertCircle size={20} />
          <span>{error || 'CSVs not found in public/data/'}</span>
        </div>
        <p className="text-purple-200 text-sm">
          Run <code className="bg-white/10 px-2 py-0.5 rounded">poetry run python notebooks/phase2/predict_originality.py</code>{' '}
          and copy the outputs to <code className="bg-white/10 px-2 py-0.5 rounded">public/data/</code>, or upload them here:
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <label className="block text-purple-200">
            <span className="block mb-1">originality_gnn.csv</span>
            <input type="file" accept=".csv" onChange={handleUpload('pred')}
              className="block w-full text-white border border-white/20 rounded-lg p-2 bg-white/10" />
          </label>
          <label className="block text-purple-200">
            <span className="block mb-1">submission.csv</span>
            <input type="file" accept=".csv" onChange={handleUpload('sub')}
              className="block w-full text-white border border-white/20 rounded-lg p-2 bg-white/10" />
          </label>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* ── Headline metrics ──────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="In-sample R²" value={fmt(summary?.r2_all, 3)} accent="text-emerald-300" />
        <MetricCard label="Pairwise acc" value={fmt(summary?.pairwise, 3)} accent="text-cyan-300" />
        <MetricCard label="Within ±0.10" value={fmt(summary?.within, 3)} accent="text-purple-300" />
        <MetricCard label="MAE" value={fmt(summary?.mae, 4)} accent="text-amber-300" />
      </div>

      {/* ── In-graph vs out-of-graph breakdown ──────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <div className="flex items-center gap-2 mb-3">
          <TrendingUp size={18} className="text-purple-300" />
          <h3 className="text-white font-semibold">Generalisation diagnostic</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-purple-200 text-sm">
          <div className="bg-white/5 rounded-lg p-3">
            <div className="text-xs uppercase tracking-wide text-purple-300">In-graph (n={summary?.n_in})</div>
            <div className="text-2xl font-bold text-white mt-1">{fmt(summary?.r2_in, 3)}</div>
            <div className="text-xs text-purple-300 mt-1">R² on repos with juror data</div>
          </div>
          <div className="bg-white/5 rounded-lg p-3">
            <div className="text-xs uppercase tracking-wide text-purple-300">Out-of-graph (n={summary?.n_out})</div>
            <div className="text-2xl font-bold text-white mt-1">{fmt(summary?.r2_out, 3)}</div>
            <div className="text-xs text-purple-300 mt-1">R² on repos reached only via similarity edges</div>
          </div>
          <div className="bg-white/5 rounded-lg p-3">
            <div className="text-xs uppercase tracking-wide text-purple-300">Gap (in − out)</div>
            <div className="text-2xl font-bold text-white mt-1">
              {fmt((summary?.r2_in ?? 0) - (summary?.r2_out ?? 0), 3)}
            </div>
            <div className="text-xs text-purple-300 mt-1">|gap| &lt; 0.05 ⇒ encoder generalises</div>
          </div>
        </div>
      </div>

      {/* ── Top + bottom tables ──────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <RepoTable
          title="Top 15 — most original"
          icon={<Award size={18} className="text-purple-300" />}
          rows={sortedPredictions.slice(0, 15)}
        />
        <RepoTable
          title="Bottom 10 — most derivative"
          icon={<AlertCircle size={18} className="text-amber-300" />}
          rows={sortedPredictions.slice(-10).reverse()}
        />
      </div>

      {/* ── 5-tier breakdown ──────────────────────────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <h3 className="text-white font-semibold mb-3">5-tier distribution (real vs predicted)</h3>
        <ResponsiveContainer width="100%" height={250}>
          <BarChart data={tierCounts}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
            <XAxis dataKey="tier" stroke="#cbd5e1" />
            <YAxis stroke="#cbd5e1" />
            <Tooltip contentStyle={{ background: 'rgba(0,0,0,0.85)', border: '1px solid #475569', borderRadius: 6 }} />
            <Bar dataKey="real" name="Real labels" fill="#a855f7" />
            <Bar dataKey="predicted" name="Predicted" fill="#22c55e" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* ── Scatter (real vs predicted) ───────────────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <h3 className="text-white font-semibold mb-3">Predicted vs real (close to y=x ⇒ good)</h3>
        <ResponsiveContainer width="100%" height={350}>
          <ScatterChart>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
            <XAxis type="number" dataKey="real" name="Real" domain={[0.2, 0.8]} stroke="#cbd5e1" tickFormatter={(v) => v.toFixed(2)} />
            <YAxis type="number" dataKey="predicted" name="Predicted" domain={[0.2, 0.8]} stroke="#cbd5e1" tickFormatter={(v) => v.toFixed(2)} />
            <Tooltip
              contentStyle={{ background: 'rgba(0,0,0,0.85)', border: '1px solid #475569', borderRadius: 6 }}
              formatter={(v) => Number(v).toFixed(3)}
              labelFormatter={(_, payload) => payload?.[0]?.payload?.repo || ''}
            />
            <ReferenceLine segment={[{ x: 0.22, y: 0.22 }, { x: 0.80, y: 0.80 }]} stroke="#9ca3af" strokeDasharray="4 4" />
            <Scatter data={scatterData.filter(d => d.in_graph)} fill="#7F77DD" name="In-graph" />
            <Scatter data={scatterData.filter(d => !d.in_graph)} fill="#D85A30" name="Out-of-graph" />
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* ── Residual histogram ──────────────────────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <h3 className="text-white font-semibold mb-3">Residuals (real − predicted)</h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={residualHistogram}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
            <XAxis dataKey="mid" tickFormatter={(v) => v.toFixed(2)} stroke="#cbd5e1" />
            <YAxis stroke="#cbd5e1" />
            <Tooltip contentStyle={{ background: 'rgba(0,0,0,0.85)', border: '1px solid #475569', borderRadius: 6 }} />
            <ReferenceLine x={0} stroke="#22c55e" strokeDasharray="4 4" />
            <Bar dataKey="count">
              {residualHistogram.map((b, i) => (
                <Cell key={i} fill={Math.abs(b.mid) < 0.10 ? '#22c55e' : '#ef4444'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="text-xs text-purple-300 mt-2">
          Green bars = within ±0.10 tolerance ({fmt((summary?.within ?? 0) * 100, 1)}% of repos).
        </p>
      </div>

      {/* ── Submission download ──────────────────────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-2">
            <CheckCircle size={18} className="text-emerald-300" />
            <span className="text-white font-semibold">submission.csv ready</span>
            <span className="text-purple-300 text-sm">
              ({subRows.length} rows · weights sum to {fmt(subRows.reduce((s, r) => s + Number(r.weight ?? 0), 0), 6)})
            </span>
          </div>
          <a href={SUB_PATH} download
            className="flex items-center gap-2 bg-purple-600 hover:bg-purple-500 text-white px-4 py-2 rounded-lg transition-colors">
            <FileDown size={16} /> Download submission.csv
          </a>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ label, value, accent }) {
  return (
    <div className="bg-white/10 backdrop-blur-lg rounded-xl p-4 border border-white/20">
      <div className="text-xs uppercase tracking-wide text-purple-300">{label}</div>
      <div className={`text-2xl font-bold mt-1 ${accent}`}>{value}</div>
    </div>
  );
}

function RepoTable({ title, icon, rows }) {
  return (
    <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
      <div className="flex items-center gap-2 mb-3">
        {icon}
        <h3 className="text-white font-semibold">{title}</h3>
      </div>
      <table className="w-full text-sm">
        <thead className="text-purple-300 text-xs uppercase">
          <tr>
            <th className="text-left py-1">Repo</th>
            <th className="text-right py-1">Pred</th>
            <th className="text-right py-1">Real</th>
            <th className="text-right py-1">Δ</th>
          </tr>
        </thead>
        <tbody className="text-purple-100">
          {rows.map((r, i) => (
            <tr key={r.repo + i} className="border-t border-white/10 hover:bg-white/5">
              <td className="py-1 truncate max-w-[14rem]" title={r.repo}>{r.repo}</td>
              <td className="text-right">{fmt(r.originality_predicted)}</td>
              <td className="text-right">{fmt(r.originality_real)}</td>
              <td className="text-right text-purple-300">
                {fmt(Number(r.originality_real) - Number(r.originality_predicted))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
