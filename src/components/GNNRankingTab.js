// src/components/GNNRankingTab.js
// Drop-in tab for the DeepFunding Analyzer – talks to gnn_api.py (port 5050)

import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, LineChart, Line, Legend
} from 'recharts';
import { Play, Upload, Activity, Award, Cpu, AlertCircle, CheckCircle, Clock } from 'lucide-react';

const API = 'http://localhost:5050/api/gnn';

export default function GNNRankingTab({ trainingData }) {
  // ── state ────────────────────────────────────────────────────────────────────
  const [status,    setStatus]    = useState('idle');   // idle|training|done|error
  const [progress,  setProgress]  = useState(0);
  const [log,       setLog]       = useState([]);
  const [results,   setResults]   = useState(null);
  const [error,     setError]     = useState(null);
  const [csvFile,   setCsvFile]   = useState(null);
  const [dataSource, setDataSource] = useState('app'); // 'app' | 'csv'
  const [topN,      setTopN]      = useState(20);

  const logRef   = useRef(null);
  const pollRef  = useRef(null);

  // ── auto-scroll log ──────────────────────────────────────────────────────────
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);

  // ── poll status ──────────────────────────────────────────────────────────────
  const pollStatus = useCallback(async () => {
    try {
      const res  = await fetch(`${API}/status`);
      const data = await res.json();
      setStatus(data.status);
      setProgress(data.progress || 0);
      setLog(data.log || []);
      setResults(data.results || null);
      setError(data.error  || null);

      if (data.status === 'training') {
        pollRef.current = setTimeout(pollStatus, 1500);
      }
    } catch {
      setError('Cannot reach backend (is gnn_api.py running on port 5050?)');
      setStatus('error');
    }
  }, []);

  useEffect(() => () => clearTimeout(pollRef.current), []);

  // ── start training ───────────────────────────────────────────────────────────
  const startTraining = async () => {
    setStatus('training'); setProgress(1); setLog([]); setResults(null); setError(null);

    try {
      let res;

      if (dataSource === 'csv' && csvFile) {
        const form = new FormData();
        form.append('file', csvFile);
        res = await fetch(`${API}/train`, { method: 'POST', body: form });

      } else if (dataSource === 'app' && trainingData.length > 0) {
        res = await fetch(`${API}/train`, {
          method:  'POST',
          headers: { 'Content-Type': 'application/json' },
          body:    JSON.stringify({ rows: trainingData }),
        });

      } else {
        setError('No data available. Upload a CSV or generate data first.');
        setStatus('idle');
        return;
      }

      if (!res.ok) {
        const body = await res.json();
        throw new Error(body.error || `HTTP ${res.status}`);
      }
      pollStatus();

    } catch (e) {
      setError(e.message);
      setStatus('error');
    }
  };

  // ── derived display data ─────────────────────────────────────────────────────
  const topRepos = results
    ? results.ranking.slice(0, topN).map(r => ({
        name:  r.repo.split('/').pop(),
        score: r.score,
        rank:  r.rank,
        full:  r.repo,
      }))
    : [];

  const historyData = results
    ? results.history.train_loss.map((_, i) => ({
        epoch:     i + 1,
        trainLoss: +results.history.train_loss[i].toFixed(4),
        valLoss:   +results.history.val_loss[i].toFixed(4),
        trainAcc:  +(results.history.train_acc[i] * 100).toFixed(2),
        valAcc:    +(results.history.val_acc[i] * 100).toFixed(2),
      }))
    : [];

  // ── status badge ─────────────────────────────────────────────────────────────
  const StatusBadge = () => {
    const map = {
      idle:     { icon: Clock,         color: 'text-purple-300',  label: 'Idle' },
      training: { icon: Activity,      color: 'text-yellow-300',  label: 'Training…' },
      done:     { icon: CheckCircle,   color: 'text-green-400',   label: 'Complete' },
      error:    { icon: AlertCircle,   color: 'text-red-400',     label: 'Error' },
    };
    const { icon: Icon, color, label } = map[status] || map.idle;
    return (
      <span className={`flex items-center gap-1 text-sm font-semibold ${color}`}>
        <Icon size={16} /> {label}
      </span>
    );
  };

  // ── render ───────────────────────────────────────────────────────────────────
  return (
    <div className="space-y-6">

      {/* ── Config card ─────────────────────────────────────────────────────── */}
      <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <Cpu className="text-cyan-400" size={28} />
            <h2 className="text-2xl font-bold text-white">GNN Repository Ranking</h2>
          </div>
          <StatusBadge />
        </div>

        <p className="text-purple-300 text-sm mb-6">
          Trains a <strong className="text-white">GraphSAGE</strong> model on pairwise juror comparisons
          and ranks all repositories by a learned Bradley-Terry strength score.
          Requires <code className="bg-black/30 px-1 rounded">gnn_api.py</code> running.
        </p>

        {/* Data source toggle */}
        <div className="flex gap-3 mb-4">
          <button
            onClick={() => setDataSource('app')}
            className={`flex items-center gap-2 px-5 py-2 rounded-lg font-semibold text-sm transition-all ${
              dataSource === 'app' ? 'bg-cyan-600 text-white' : 'bg-white/10 text-purple-300 hover:bg-white/20'
            }`}
          >
            <Activity size={16} /> Use App Data ({trainingData.length} rows)
          </button>
          <button
            onClick={() => setDataSource('csv')}
            className={`flex items-center gap-2 px-5 py-2 rounded-lg font-semibold text-sm transition-all ${
              dataSource === 'csv' ? 'bg-cyan-600 text-white' : 'bg-white/10 text-purple-300 hover:bg-white/20'
            }`}
          >
            <Upload size={16} /> Upload CSV
          </button>
        </div>

        {dataSource === 'csv' && (
          <div className="mb-4">
            <input
              type="file"
              accept=".csv"
              onChange={e => setCsvFile(e.target.files[0])}
              className="block text-white border border-white/20 rounded-lg p-2 bg-white/10 w-full"
            />
            {csvFile && <p className="text-green-400 text-sm mt-1">✅ {csvFile.name}</p>}
          </div>
        )}

        {dataSource === 'app' && trainingData.length === 0 && (
          <p className="text-yellow-400 text-sm mb-4">
            ⚠️ No data loaded in the app. Go to the Generate tab first, or switch to Upload CSV.
          </p>
        )}

        <button
          onClick={startTraining}
          disabled={status === 'training'}
          className="flex items-center gap-2 px-6 py-3 bg-gradient-to-r from-cyan-600 to-blue-600
                     text-white rounded-lg font-semibold hover:from-cyan-700 hover:to-blue-700
                     disabled:opacity-50 transition-all"
        >
          <Play size={20} />
          {status === 'training' ? 'Training in progress…' : 'Run GNN Training'}
        </button>
      </div>

      {/* ── Progress bar ────────────────────────────────────────────────────── */}
      {(status === 'training' || status === 'done') && (
        <div className="bg-white/10 backdrop-blur-lg rounded-xl p-4 border border-white/20">
          <div className="flex justify-between text-sm text-purple-300 mb-2">
            <span>Progress</span><span>{progress}%</span>
          </div>
          <div className="w-full bg-white/10 rounded-full h-3">
            <div
              className="bg-gradient-to-r from-cyan-500 to-blue-500 h-3 rounded-full transition-all duration-500"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* ── Error ───────────────────────────────────────────────────────────── */}
      {error && (
        <div className="bg-red-900/30 border border-red-500/40 rounded-xl p-4 text-red-300 flex gap-3">
          <AlertCircle size={20} className="shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* ── Live log ─────────────────────────────────────────────────────────── */}
      {log.length > 0 && (
        <div className="bg-black/40 backdrop-blur-lg rounded-xl p-4 border border-white/10">
          <h3 className="text-white font-semibold mb-2 flex items-center gap-2">
            <Activity size={16} className="text-cyan-400" /> Training Log
          </h3>
          <div
            ref={logRef}
            className="font-mono text-xs text-green-300 space-y-0.5 max-h-48 overflow-y-auto"
          >
            {log.map((l, i) => <div key={i}>{l}</div>)}
          </div>
        </div>
      )}

      {/* ── Results ──────────────────────────────────────────────────────────── */}
      {results && (
        <>
          {/* Metrics row */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { label: 'Test Accuracy', value: `${(results.test_acc * 100).toFixed(1)}%`, color: 'text-green-400' },
              { label: 'Test Loss',     value: results.test_loss.toFixed(4),               color: 'text-yellow-400' },
              { label: 'Nodes (Repos)', value: results.num_nodes,                           color: 'text-cyan-400' },
              { label: 'Unique Edges',  value: results.num_edges,                           color: 'text-purple-400' },
            ].map(m => (
              <div key={m.label} className="bg-white/10 backdrop-blur-lg rounded-xl p-4 border border-white/20 text-center">
                <div className={`text-2xl font-bold ${m.color}`}>{m.value}</div>
                <div className="text-purple-300 text-xs mt-1">{m.label}</div>
              </div>
            ))}
          </div>

          {/* Top-N control */}
          <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-xl font-bold text-white flex items-center gap-2">
                <Award className="text-yellow-400" size={22} />
                Top Repositories by GNN Score
              </h3>
              <div className="flex items-center gap-2">
                <label className="text-purple-300 text-sm">Show top</label>
                <select
                  value={topN}
                  onChange={e => setTopN(+e.target.value)}
                  className="bg-white/10 border border-white/20 text-white rounded-lg px-3 py-1 text-sm"
                >
                  {[10, 15, 20, 30].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
            </div>

            <ResponsiveContainer width="100%" height={Math.max(300, topN * 22)}>
              <BarChart data={topRepos} layout="vertical" margin={{ left: 20, right: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                <XAxis type="number" stroke="#fff" tick={{ fontSize: 11 }} />
                <YAxis
                  type="category" dataKey="name" width={130}
                  stroke="#fff" tick={{ fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#1e1b4b', border: '1px solid #ffffff20', borderRadius: 8 }}
                  labelStyle={{ color: '#fff' }}
                  formatter={(v, _, props) => [
                    `${v.toFixed(4)}  (rank #${props.payload.rank})`,
                    props.payload.full
                  ]}
                />
                <Bar dataKey="score" fill="#06b6d4" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Training curves */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
              <h3 className="text-lg font-bold text-white mb-4">Loss over Epochs</h3>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={historyData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                  <XAxis dataKey="epoch" stroke="#fff" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#fff" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1e1b4b', border: '1px solid #ffffff20', borderRadius: 8 }}
                    labelStyle={{ color: '#fff' }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="trainLoss" stroke="#a855f7" dot={false} name="Train Loss" />
                  <Line type="monotone" dataKey="valLoss"   stroke="#ec4899" dot={false} name="Val Loss" />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
              <h3 className="text-lg font-bold text-white mb-4">Accuracy over Epochs (%)</h3>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={historyData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff20" />
                  <XAxis dataKey="epoch" stroke="#fff" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#fff" tick={{ fontSize: 11 }} domain={[0, 100]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1e1b4b', border: '1px solid #ffffff20', borderRadius: 8 }}
                    labelStyle={{ color: '#fff' }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="trainAcc" stroke="#10b981" dot={false} name="Train Acc %" />
                  <Line type="monotone" dataKey="valAcc"   stroke="#3b82f6" dot={false} name="Val Acc %" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Full ranking table */}
          <div className="bg-white/10 backdrop-blur-lg rounded-xl p-6 border border-white/20">
            <h3 className="text-xl font-bold text-white mb-4">Full Ranking Table</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-purple-300 border-b border-white/10">
                    <th className="text-left py-2 px-3">Rank</th>
                    <th className="text-left py-2 px-3">Repository</th>
                    <th className="text-right py-2 px-3">GNN Score</th>
                  </tr>
                </thead>
                <tbody>
                  {results.ranking.map(r => (
                    <tr
                      key={r.rank}
                      className={`border-b border-white/5 hover:bg-white/5 transition-colors ${
                        r.rank <= 3 ? 'text-yellow-300 font-semibold' :
                        r.rank <= 10 ? 'text-white' : 'text-purple-200'
                      }`}
                    >
                      <td className="py-2 px-3">
                        {r.rank <= 3
                          ? ['🥇','🥈','🥉'][r.rank - 1]
                          : `#${r.rank}`}
                      </td>
                      <td className="py-2 px-3 font-mono text-xs">{r.repo}</td>
                      <td className="py-2 px-3 text-right">{r.score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}