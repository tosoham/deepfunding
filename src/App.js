import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ScatterChart, Scatter, Cell
} from 'recharts';
import {
  Download, Upload, Play, TrendingUp,
  Network, Cpu, Zap, Activity, Award, Database,
  Terminal, Layers, BarChart2
} from 'lucide-react';
import GNNRankingTab from './components/GNNRankingTab';
import OriginalityTab from './components/OriginalityTab';

// ── Google Fonts injection ───────────────────────────────────────────────────
const fontLink = document.createElement('link');
fontLink.href = 'https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap';
fontLink.rel = 'stylesheet';
document.head.appendChild(fontLink);

// ── Seed repos ───────────────────────────────────────────────────────────────
const SEED_REPOS = [
  "a16z/helios","alloy-rs/alloy","apeworx/ape","chainsafe/lodestar",
  "consensys/teku","erigontech/erigon","eth-infinitism/account-abstraction",
  "ethereum-lists/chains","ethereum/consensus-specs","ethereum/eips",
  "ethereum/evmone","ethereum/execution-apis","argotorg/fe",
  "ethereum/go-ethereum","ethereum/py-evm","ethereum/remix-project",
  "argotorg/solidity","argotorg/sourcify","ethereum/web3.py",
  "ethers-io/ethers.js","foundry-rs/foundry","grandinetech/grandine",
  "hyperledger-web3j/web3j","hyperledger/besu","nethereum/nethereum",
  "nethermindeth/nethermind","nomicfoundation/hardhat",
  "openzeppelin/openzeppelin-contracts","paradigmxyz/reth",
  "prysmaticlabs/prysm","safe-global/safe-smart-account",
  "scaffold-eth/scaffold-eth-2","sigp/lighthouse","status-im/nimbus-eth2",
  "vyperlang/titanoboa","vyperlang/vyper","wevm/viem",
  "argotorg/hevm","ethdebug/format","argotorg/act",
  "ethpandaops/ethereum-package","ethpandaops/ethereum-helm-charts",
  "ethpandaops/checkpointz","lambdaclass/lambda_ethereum_consensus",
  "erigontech/silkworm"
];

// ── Tier config ───────────────────────────────────────────────────────────────
const TIER_CONFIG = {
  Critical:   { color: '#ff3b3b', bg: 'rgba(255,59,59,0.12)',   glow: '#ff3b3b' },
  Important:  { color: '#ff8c00', bg: 'rgba(255,140,0,0.12)',   glow: '#ff8c00' },
  Moderate:   { color: '#ffd700', bg: 'rgba(255,215,0,0.10)',   glow: '#ffd700' },
  Supporting: { color: '#00e5ff', bg: 'rgba(0,229,255,0.10)',   glow: '#00e5ff' },
  Peripheral: { color: '#4a4a6a', bg: 'rgba(74,74,106,0.10)',   glow: '#4a4a6a' },
};

// ── CSS variables injected globally ──────────────────────────────────────────
const styleTag = document.createElement('style');
styleTag.textContent = `
  :root {
    --bg:      #060608;
    --surface: #0c0c10;
    --panel:   #111118;
    --border:  #1e1e2e;
    --border2: #2a2a3e;
    --text:    #e8e8f0;
    --muted:   #5a5a7a;
    --accent:  #00e5ff;
    --accent2: #7b2fff;
    --green:   #00ff88;
    --red:     #ff3b3b;
    --amber:   #ffb800;
    --mono:    'Space Mono', monospace;
    --sans:    'DM Sans', sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--sans); }

  /* scanline overlay */
  body::before {
    content: '';
    position: fixed; inset: 0; pointer-events: none; z-index: 9999;
    background: repeating-linear-gradient(
      0deg, transparent, transparent 2px,
      rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px
    );
  }

  /* scrollbar */
  ::-webkit-scrollbar { width: 4px; height: 4px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

  /* tab active glow */
  .tab-active {
    background: rgba(0,229,255,0.08) !important;
    color: var(--accent) !important;
    border-color: var(--accent) !important;
    box-shadow: 0 0 16px rgba(0,229,255,0.2), inset 0 0 8px rgba(0,229,255,0.05);
  }

  /* number ticker animation */
  @keyframes tick { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .tick { animation: tick 0.3s ease; }

  /* blink cursor */
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0; } }
  .cursor { display: inline-block; width: 8px; height: 14px; background: var(--accent); animation: blink 1s step-end infinite; vertical-align: middle; margin-left: 2px; }

  /* glow text */
  .glow-cyan  { text-shadow: 0 0 12px rgba(0,229,255,0.6); }
  .glow-green { text-shadow: 0 0 12px rgba(0,255,136,0.6); }
  .glow-red   { text-shadow: 0 0 12px rgba(255,59,59,0.6); }

  /* table row hover */
  .data-row:hover { background: rgba(0,229,255,0.04) !important; }

  /* button hover */
  .btn-primary { transition: all 0.15s; }
  .btn-primary:hover:not(:disabled) {
    box-shadow: 0 0 20px rgba(0,229,255,0.3);
    transform: translateY(-1px);
  }
  .btn-secondary:hover:not(:disabled) {
    background: rgba(255,255,255,0.08) !important;
  }

  /* chart tooltip */
  .recharts-tooltip-wrapper .recharts-default-tooltip {
    background: var(--panel) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 4px !important;
    font-family: var(--mono) !important;
    font-size: 11px !important;
  }

  /* stat card pulse on update */
  @keyframes statPulse {
    0%   { box-shadow: 0 0 0 0 rgba(0,229,255,0.4); }
    70%  { box-shadow: 0 0 0 8px rgba(0,229,255,0); }
    100% { box-shadow: 0 0 0 0 rgba(0,229,255,0); }
  }
  .stat-pulse { animation: statPulse 0.6s ease; }

  /* panel fade-in */
  @keyframes fadeSlide {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .panel-in { animation: fadeSlide 0.25s ease; }

  input[type=number], input[type=file] {
    background: var(--panel) !important;
    border: 1px solid var(--border2) !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 13px;
    border-radius: 4px;
    padding: 8px 12px;
    outline: none;
    transition: border-color 0.15s;
  }
  input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 2px rgba(0,229,255,0.1); }
`;
document.head.appendChild(styleTag);

// ── Reusable sub-components ───────────────────────────────────────────────────

const Panel = ({ children, className = '', style = {} }) => (
  <div className={`panel-in ${className}`} style={{
    background: 'var(--panel)', border: '1px solid var(--border)',
    borderRadius: 6, padding: 24, ...style
  }}>
    {children}
  </div>
);

const SectionTitle = ({ icon: Icon, label, sub }) => (
  <div style={{ marginBottom: 20, display: 'flex', alignItems: 'baseline', gap: 12 }}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      {Icon && <Icon size={16} style={{ color: 'var(--accent)' }} />}
      <span style={{
        fontFamily: 'var(--mono)', fontSize: 13, fontWeight: 700,
        color: 'var(--accent)', letterSpacing: 2, textTransform: 'uppercase'
      }}>{label}</span>
    </div>
    {sub && <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--muted)' }}>{sub}</span>}
  </div>
);

const StatCard = ({ label, value, unit = '', accent = 'var(--accent)', icon: Icon }) => {
  const [animate, setAnimate] = useState(false);
  useEffect(() => { setAnimate(true); const t = setTimeout(() => setAnimate(false), 700); return () => clearTimeout(t); }, [value]);
  return (
    <div className={animate ? 'stat-pulse' : ''} style={{
      background: 'var(--surface)', border: '1px solid var(--border)',
      borderRadius: 4, padding: '16px 20px', position: 'relative', overflow: 'hidden'
    }}>
      <div style={{ position: 'absolute', inset: 0, background: `linear-gradient(135deg, ${accent}06, transparent)` }} />
      <div style={{ fontFamily: 'var(--mono)', fontSize: 10, color: 'var(--muted)', letterSpacing: 2, textTransform: 'uppercase', marginBottom: 8 }}>
        {Icon && <Icon size={10} style={{ display: 'inline', marginRight: 4, color: accent }} />}
        {label}
      </div>
      <div className="tick" style={{ fontFamily: 'var(--mono)', fontSize: 26, fontWeight: 700, color: accent, lineHeight: 1 }}>
        {value}<span style={{ fontSize: 13, color: 'var(--muted)', marginLeft: 4 }}>{unit}</span>
      </div>
    </div>
  );
};

const TierBadge = ({ tier }) => {
  const cfg = TIER_CONFIG[tier] || TIER_CONFIG.Peripheral;
  return (
    <span style={{
      fontFamily: 'var(--mono)', fontSize: 10, fontWeight: 700, letterSpacing: 1,
      padding: '2px 8px', borderRadius: 2,
      background: cfg.bg, color: cfg.color,
      border: `1px solid ${cfg.color}33`,
      textTransform: 'uppercase'
    }}>{tier}</span>
  );
};

const Btn = ({ onClick, disabled, children, variant = 'primary', style = {} }) => (
  <button
    onClick={onClick}
    disabled={disabled}
    className={variant === 'primary' ? 'btn-primary' : 'btn-secondary'}
    style={{
      display: 'inline-flex', alignItems: 'center', gap: 8,
      padding: '10px 20px',
      background: variant === 'primary'
        ? 'linear-gradient(135deg, rgba(0,229,255,0.15), rgba(123,47,255,0.15))'
        : 'transparent',
      border: `1px solid ${variant === 'primary' ? 'var(--accent)' : 'var(--border2)'}`,
      borderRadius: 4,
      color: variant === 'primary' ? 'var(--accent)' : 'var(--muted)',
      fontFamily: 'var(--mono)', fontSize: 12, fontWeight: 700,
      letterSpacing: 1, cursor: disabled ? 'not-allowed' : 'pointer',
      opacity: disabled ? 0.4 : 1,
      ...style
    }}
  >{children}</button>
);

// Tooltip style for Recharts
const ChartTooltipStyle = {
  contentStyle: { background: '#111118', border: '1px solid #2a2a3e', borderRadius: 4, fontFamily: "'Space Mono',monospace", fontSize: 11 },
  labelStyle: { color: '#e8e8f0' }, itemStyle: { color: '#00e5ff' }
};

// ── MAIN COMPONENT ─────────────────────────────────────────────────────────────
const DeepFundingAnalyzer = () => {
  const [trainingData,      setTrainingData]      = useState([]);
  const [criticalityScores, setCriticalityScores] = useState([]);
  const [fundingPriorities, setFundingPriorities] = useState([]);
  const [activeTab,         setActiveTab]         = useState('generate');
  const [numComparisons,    setNumComparisons]     = useState(100);
  const [generating,        setGenerating]         = useState(false);
  const [dataMode,          setDataMode]           = useState('generate');
  const [graphData,         setGraphData]          = useState({ nodes: [], edges: [] });
  const [minEdgeCount,      setMinEdgeCount]       = useState(2);
  const canvasRef           = useRef(null);
  const animationFrameRef   = useRef(null);
  const nodesRef            = useRef([]);
  const [clock,             setClock]              = useState('');

  // Live clock
  useEffect(() => {
    const t = setInterval(() => {
      const d = new Date();
      setClock(`${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')} UTC`);
    }, 1000);
    return () => clearInterval(t);
  }, []);

  // ── File upload ──────────────────────────────────────────────────────────────
  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const text = e.target.result;
      const rows = text.trim().split('\n').filter(r => r.trim().length > 0);
      const parseCSVRow = (row) => {
        const result = []; let current = ''; let inQuotes = false;
        for (let i = 0; i < row.length; i++) {
          const char = row[i];
          if (char === '"') { inQuotes = !inQuotes; }
          else if (char === ',' && !inQuotes) { result.push(current.trim()); current = ''; }
          else { current += char; }
        }
        result.push(current.trim());
        return result;
      };
      const headers = parseCSVRow(rows[0]);
      const data = [];
      for (let i = 1; i < rows.length; i++) {
        const values = parseCSVRow(rows[i]);
        if (values.length < headers.length || values.every(v => !v)) continue;
        const obj = { id: data.length + 1 };
        headers.forEach((h, idx) => {
          let value = values[idx] || '';
          if ((h === 'repo_a' || h === 'repo_b') && value.includes('github.com/')) {
            const match = value.match(/github\.com\/([^/]+\/[^/\s"?#]+)/);
            obj[h] = match ? match[1].trim() : value;
          } else {
            obj[h] = value.replace(/^["']|["']$/g, '').trim();
          }
        });
        if (obj.repo_a && obj.repo_b && obj.choice && obj.multiplier) data.push(obj);
      }
      setTrainingData(data);
    };
    reader.readAsText(file);
  };

  // ── Generate data ────────────────────────────────────────────────────────────
  const generateTrainingData = () => {
    setGenerating(true);
    const data = [];
    const usedPairs = new Set();
    const jurors = ['L1Juror1','L1Juror10','L1Juror11','L1Juror13','L1Juror14','L1Juror15'];
    for (let i = 0; i < numComparisons; i++) {
      let repoA, repoB, parent, pairKey;
      do {
        repoA = SEED_REPOS[Math.floor(Math.random() * SEED_REPOS.length)];
        repoB = SEED_REPOS[Math.floor(Math.random() * SEED_REPOS.length)];
        parent = SEED_REPOS[Math.floor(Math.random() * SEED_REPOS.length)];
        pairKey = `${repoA}-${repoB}-${parent}`;
      } while (repoA === repoB || usedPairs.has(pairKey));
      usedPairs.add(pairKey);
      const choice = Math.random() > 0.5 ? 1 : 2;
      const multiplier = parseFloat((Math.random() * 49 + 1).toFixed(2));
      const juror = jurors[Math.floor(Math.random() * jurors.length)];
      const winner = choice === 1 ? repoA : repoB;
      const reasoningTemplates = [
        `${winner} provides critical infrastructure dependencies to ${parent}`,
        `${winner} has more direct code contributions affecting ${parent}'s core functionality`,
        `${winner} serves as a foundational library heavily used by ${parent}`,
        `Development patterns show ${winner} influences ${parent}'s architecture more significantly`,
        `${winner} has stronger coupling with ${parent} based on dependency analysis`,
      ];
      const reasoning = Math.random() > 0.2 ? reasoningTemplates[Math.floor(Math.random() * reasoningTemplates.length)] : '';
      const date = new Date(2025, 0, Math.floor(Math.random()*31)+1, Math.floor(Math.random()*24), Math.floor(Math.random()*60), Math.floor(Math.random()*60));
      data.push({ id: i+1, timestamp: date.toISOString().replace('T',' ').split('.')[0]+'Z', juror, repo_a: repoA, repo_b: repoB, parent, choice, multiplier, reasoning });
    }
    setTrainingData(data);
    setGenerating(false);
  };

  // ── Score calculation ────────────────────────────────────────────────────────
  const calculateCriticalityScores = () => {
    if (trainingData.length === 0) { alert('Load data first'); return; }
    const scores = {}; const contributions = {};
    SEED_REPOS.forEach(r => { scores[r] = 0; contributions[r] = { wins: 0, total: 0, totalMultiplier: 0 }; });
    trainingData.forEach(row => {
      const winner = (row.choice === 1 || row.choice === '1') ? row.repo_a : row.repo_b;
      const loser  = (row.choice === 1 || row.choice === '1') ? row.repo_b : row.repo_a;
      if (!winner || !loser) return;
      [winner, loser].forEach(r => { if (!(r in scores)) { scores[r] = 0; contributions[r] = { wins: 0, total: 0, totalMultiplier: 0 }; } });
      const mult = Number.isFinite(parseFloat(row.multiplier)) ? parseFloat(row.multiplier) : 1;
      contributions[winner].wins += 1; contributions[winner].total += 1; contributions[winner].totalMultiplier += mult;
      contributions[loser].total += 1;
      scores[winner] += mult * 10; scores[loser] += 2;
    });
    const maxScore = Math.max(...Object.values(scores), 1);
    const scoredRepos = Object.entries(scores).map(([repo, score]) => {
      const c = contributions[repo];
      return {
        repo, rawScore: score,
        normalizedScore: (score / maxScore * 100).toFixed(2),
        winRate: (c.total > 0 ? (c.wins / c.total) * 100 : 0).toFixed(1),
        avgMultiplier: (c.wins > 0 ? c.totalMultiplier / c.wins : 0).toFixed(2),
        totalComparisons: c.total, wins: c.wins
      };
    }).sort((a, b) => b.rawScore - a.rawScore);
    setCriticalityScores(scoredRepos);
    calculateFundingPriorities(scoredRepos);
  };

  const calculateFundingPriorities = (scores) => {
    setFundingPriorities(scores.map((item, index) => {
      const n = parseFloat(item.normalizedScore);
      const tier = n >= 80 ? 'Critical' : n >= 60 ? 'Important' : n >= 40 ? 'Moderate' : n >= 20 ? 'Supporting' : 'Peripheral';
      const fundingLevel = n >= 80 ? 'High Priority' : n >= 60 ? 'Medium-High Priority' : n >= 40 ? 'Medium Priority' : n >= 20 ? 'Low-Medium Priority' : 'Low Priority';
      return { rank: index+1, repo: item.repo, criticalityScore: n, tier, fundingLevel, winRate: item.winRate, avgMultiplier: item.avgMultiplier, recommendedFunding: Math.round((n/100)*(100000-5000)+5000) };
    }));
  };

  // ── Graph ────────────────────────────────────────────────────────────────────
  const buildDependencyGraph = () => {
    if (trainingData.length === 0) { alert('Load data first'); return; }
    const edgeMap = new Map();
    trainingData.forEach(row => {
      const key = `${row.repo_a}->${row.repo_b}`;
      if (!row.repo_a || !row.repo_b) return;
      if (edgeMap.has(key)) { const e = edgeMap.get(key); e.count++; e.totalMultiplier += parseFloat(row.multiplier)||1; }
      else edgeMap.set(key, { source: row.repo_a, target: row.repo_b, count: 1, totalMultiplier: parseFloat(row.multiplier)||1 });
    });
    const edges = Array.from(edgeMap.values()).filter(e => e.count >= minEdgeCount).map(e => ({ ...e, avgMultiplier: e.totalMultiplier/e.count }));
    const nodeSet = new Set(); edges.forEach(e => { nodeSet.add(e.source); nodeSet.add(e.target); });
    const nodeImportance = {}; nodeSet.forEach(n => nodeImportance[n] = 0);
    edges.forEach(e => { nodeImportance[e.target] = (nodeImportance[e.target]||0) + e.count; });
    const maxImp = Math.max(...Object.values(nodeImportance), 1);
    const nodes = Array.from(nodeSet).map(n => ({ id: n, label: n.split('/')[1]||n, importance: nodeImportance[n]/maxImp, size: 8+(nodeImportance[n]/maxImp)*28 }));
    setGraphData({ nodes, edges });
  };

  
const renderGraph = useCallback(() => {
  const canvas = canvasRef.current;
  if (!canvas) return () => {};

  const ctx = canvas.getContext('2d');
  const width = canvas.width = canvas.offsetWidth;
  const height = canvas.height = canvas.offsetHeight;

  const cx = width / 2;
  const cy = height / 2;

  // ─────────────────────────────────────────────
  // INITIALIZE NODES
  // ─────────────────────────────────────────────
  const nodes = graphData.nodes.map((n) => ({
    ...n,
    x: (Math.random() - 0.5) * 800,
    y: (Math.random() - 0.5) * 600,
    z: (Math.random() - 0.5) * 300,
    vx: 0,
    vy: 0,
    vz: 0,
    pulse: Math.random() * Math.PI * 2,
    fixed: false,
  }));

  nodesRef.current = nodes;
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));

  // ─────────────────────────────────────────────
  // INTERACTION
  // ─────────────────────────────────────────────
  let rotation = { x: 0.15, y: 0.15 };
  let isDraggingScene = false;
  let lastMouse = { x: 0, y: 0 };

  const project = (x, y, z) => {
    const scale = 900 / (900 + z);
    return {
      x: cx + x * scale,
      y: cy + y * scale,
      scale,
    };
  };

  const rotate3D = (x, y, z, rx, ry) => {
    const cosY = Math.cos(ry);
    const sinY = Math.sin(ry);

    let x1 = x * cosY - z * sinY;
    let z1 = x * sinY + z * cosY;

    const cosX = Math.cos(rx);
    const sinX = Math.sin(rx);

    let y1 = y * cosX - z1 * sinX;
    let z2 = y * sinX + z1 * cosX;

    return { x: x1, y: y1, z: z2 };
  };

  const getMousePos = (e) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  };

  const onMouseDown = (e) => {
    isDraggingScene = true;
    lastMouse = getMousePos(e);
  };

  const onMouseMove = (e) => {
    const pos = getMousePos(e);

    if (isDraggingScene) {
      rotation.y += (pos.x - lastMouse.x) * 0.004;
      rotation.x += (pos.y - lastMouse.y) * 0.004;
      lastMouse = pos;
    }
  };

  const onMouseUp = () => {
    isDraggingScene = false;
  };

  canvas.addEventListener('mousedown', onMouseDown);
  canvas.addEventListener('mousemove', onMouseMove);
  canvas.addEventListener('mouseup', onMouseUp);
  canvas.addEventListener('mouseleave', onMouseUp);

  // ─────────────────────────────────────────────
  // ANIMATION LOOP
  // ─────────────────────────────────────────────
  let frame = 0;

  const animate = () => {
    // BACKGROUND
    const bg = ctx.createLinearGradient(0, 0, width, height);
    bg.addColorStop(0, '#05060a');
    bg.addColorStop(1, '#0b0d14');

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    // atmospheric glow
    const fog = ctx.createRadialGradient(
      width * 0.5,
      height * 0.4,
      50,
      width * 0.5,
      height * 0.4,
      width
    );

    fog.addColorStop(0, 'rgba(123,47,255,0.08)');
    fog.addColorStop(1, 'rgba(0,0,0,0)');

    ctx.fillStyle = fog;
    ctx.fillRect(0, 0, width, height);

    // ─────────────────────────────────────────────
    // FORCE LAYOUT
    // ─────────────────────────────────────────────
    if (frame < 500) {
      nodes.forEach((n) => {
        if (n.fixed) return;

        nodes.forEach((m) => {
          if (n === m) return;

          const dx = n.x - m.x;
          const dy = n.y - m.y;
          const dz = n.z - m.z;

          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) + 1;

          const repel = 1800 / (dist * dist);

          n.vx += (dx / dist) * repel;
          n.vy += (dy / dist) * repel;
          n.vz += (dz / dist) * repel;
        });

        // center gravity
        n.vx += -n.x * 0.002;
        n.vy += -n.y * 0.002;
        n.vz += -n.z * 0.002;

        // floating motion
        n.vy += Math.sin(frame * 0.01 + n.pulse) * 0.02;

        n.vx *= 0.92;
        n.vy *= 0.92;
        n.vz *= 0.92;

        n.x += n.vx;
        n.y += n.vy;
        n.z += n.vz;
      });

      graphData.edges.forEach((e) => {
        const s = nodeMap.get(e.source);
        const t = nodeMap.get(e.target);

        if (!s || !t) return;

        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dz = t.z - s.z;

        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) + 1;

        const spring = (dist - 160) * 0.012;

        if (!s.fixed) {
          s.vx += (dx / dist) * spring;
          s.vy += (dy / dist) * spring;
          s.vz += (dz / dist) * spring;
        }

        if (!t.fixed) {
          t.vx -= (dx / dist) * spring;
          t.vy -= (dy / dist) * spring;
          t.vz -= (dz / dist) * spring;
        }
      });
    }

    // ─────────────────────────────────────────────
    // DRAW EDGES
    // ─────────────────────────────────────────────
    graphData.edges.forEach((edge) => {
      const s = nodeMap.get(edge.source);
      const t = nodeMap.get(edge.target);

      if (!s || !t) return;

      const rs = rotate3D(s.x, s.y, s.z, rotation.x, rotation.y);
      const rt = rotate3D(t.x, t.y, t.z, rotation.x, rotation.y);

      const ps = project(rs.x, rs.y, rs.z);
      const pt = project(rt.x, rt.y, rt.z);

      // curved cyber edge
      const midX = (ps.x + pt.x) / 2;
      const midY = (ps.y + pt.y) / 2;

      const curveOffset = 20;

      const cpX = midX + (pt.y - ps.y) * 0.08;
      const cpY = midY - (pt.x - ps.x) * 0.08 - curveOffset;

      const gradient = ctx.createLinearGradient(ps.x, ps.y, pt.x, pt.y);

      gradient.addColorStop(0, 'rgba(123,47,255,0.10)');
      gradient.addColorStop(0.5, 'rgba(0,229,255,0.28)');
      gradient.addColorStop(1, 'rgba(123,47,255,0.10)');

      ctx.strokeStyle = gradient;
      ctx.lineWidth = Math.max(0.4, edge.count * 0.25);

      ctx.shadowBlur = 10;
      ctx.shadowColor = 'rgba(0,229,255,0.35)';

      ctx.beginPath();
      ctx.moveTo(ps.x, ps.y);
      ctx.quadraticCurveTo(cpX, cpY, pt.x, pt.y);
      ctx.stroke();

      ctx.shadowBlur = 0;
    });

    // ─────────────────────────────────────────────
    // DRAW NODES
    // ─────────────────────────────────────────────
    const sortedNodes = [...nodes].sort((a, b) => a.z - b.z);

    sortedNodes.forEach((node) => {
      const r = rotate3D(node.x, node.y, node.z, rotation.x, rotation.y);
      const p = project(r.x, r.y, r.z);

      const radius = node.size * p.scale * 0.7;

      // OUTER GLOW
      const glow = ctx.createRadialGradient(
        p.x,
        p.y,
        0,
        p.x,
        p.y,
        radius * 4
      );

      glow.addColorStop(0, 'rgba(120,160,255,0.35)');
      glow.addColorStop(1, 'rgba(0,0,0,0)');

      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius * 4, 0, Math.PI * 2);
      ctx.fill();

      // MAIN NODE
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);

      const nodeGradient = ctx.createRadialGradient(
        p.x - radius * 0.3,
        p.y - radius * 0.3,
        0,
        p.x,
        p.y,
        radius
      );

      nodeGradient.addColorStop(0, 'rgba(180,200,255,0.95)');
      nodeGradient.addColorStop(1, 'rgba(120,140,255,0.85)');

      ctx.fillStyle = nodeGradient;

      ctx.shadowBlur = 18;
      ctx.shadowColor = 'rgba(120,160,255,0.9)';

      ctx.fill();

      ctx.shadowBlur = 0;

      // LABELS ONLY FOR IMPORTANT NODES
      if (node.importance > 0.15 || radius > 10) {
        ctx.fillStyle = 'rgba(230,230,255,0.92)';
        ctx.font = `${Math.max(10, 11 * p.scale)}px 'Space Mono'`;
        ctx.textAlign = 'center';

        ctx.shadowBlur = 8;
        ctx.shadowColor = 'rgba(0,229,255,0.7)';

        ctx.fillText(node.label, p.x, p.y - radius - 10);

        ctx.shadowBlur = 0;
      }
    });

    frame++;
    animationFrameRef.current = requestAnimationFrame(animate);
  };

  animate();

  return () => {
    canvas.removeEventListener('mousedown', onMouseDown);
    canvas.removeEventListener('mousemove', onMouseMove);
    canvas.removeEventListener('mouseup', onMouseUp);
    canvas.removeEventListener('mouseleave', onMouseUp);

    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
  };
}, [graphData]);

useEffect(() => {
  if (activeTab === 'graph' && graphData.nodes.length > 0) {
    const cleanup = renderGraph();
    return cleanup;
  }
}, [activeTab, graphData, renderGraph]);


  // ── Export ────────────────────────────────────────────────────────────────────
  const exportToCSV = (data, filename) => {
    if (!data.length) return;
    const headers = Object.keys(data[0]);
    const csv = [headers.join(','), ...data.map(row => headers.map(h => { const v=row[h]||''; return (String(v).includes(',')||String(v).includes('"')) ? `"${String(v).replace(/"/g,'""')}"` : v; }).join(','))].join('\n');
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv'})); a.download = filename; a.click();
  };
  const exportTrainingData    = () => exportToCSV(trainingData,      'training_data.csv');
  const exportCriticalityScores = () => exportToCSV(criticalityScores, 'criticality_scores.csv');
  const exportFundingPriorities = () => exportToCSV(fundingPriorities, 'funding_priorities.csv');

  // ── Chart helpers ─────────────────────────────────────────────────────────────
  const getTopRepos = () => criticalityScores.slice(0,15).map(r => ({ name:r.repo.split('/')[1], score:parseFloat(r.normalizedScore), winRate:parseFloat(r.winRate) }));
  const getTierDistribution = () => {
    const counts = fundingPriorities.reduce((a,p)=>{a[p.tier]=(a[p.tier]||0)+1;return a;},{});
    return Object.entries(counts).map(([name,value])=>({name,value})).sort((a,b)=>['Critical','Important','Moderate','Supporting','Peripheral'].indexOf(a.name)-['Critical','Important','Moderate','Supporting','Peripheral'].indexOf(b.name));
  };
  const getFundingByTier = () => {
    const funding = fundingPriorities.reduce((a,p)=>{a[p.tier]=(a[p.tier]||0)+p.recommendedFunding;return a;},{});
    return Object.entries(funding).map(([name,value])=>({name,funding:value/1000})).sort((a,b)=>['Critical','Important','Moderate','Supporting','Peripheral'].indexOf(a.name)-['Critical','Important','Moderate','Supporting','Peripheral'].indexOf(b.name));
  };

  // ── Tab config ────────────────────────────────────────────────────────────────
  const TABS = [
    { id:'generate',       label:'Data',        icon:Database },
    { id:'scores',         label:'Scores',      icon:TrendingUp },
    { id:'funding',        label:'Funding',     icon:Award },
    { id:'visualizations', label:'Charts',      icon:BarChart2 },
    { id:'graph',          label:'Graph',       icon:Network },
    { id:'gnn',            label:'GNN',         icon:Cpu },
    { id:'originality',    label:'Originality',  icon:Layers },
  ];

  // ── Render ────────────────────────────────────────────────────────────────────
  return (
    <div style={{ minHeight:'100vh', background:'var(--bg)', fontFamily:'var(--sans)' }}>

      {/* ── TOPBAR ── */}
      <div style={{
        position:'sticky', top:0, zIndex:100,
        background:'rgba(6,6,8,0.95)', backdropFilter:'blur(12px)',
        borderBottom:'1px solid var(--border)',
        display:'flex', alignItems:'center', justifyContent:'space-between',
        padding:'0 32px', height:52
      }}>
        <div style={{ display:'flex', alignItems:'center', gap:16 }}>
          <div style={{ display:'flex', alignItems:'center', gap:8 }}>
            <div style={{ width:8, height:8, borderRadius:'50%', background:'var(--accent)', boxShadow:'0 0 10px var(--accent)' }} />
            <span style={{ fontFamily:'var(--mono)', fontSize:12, fontWeight:700, color:'var(--accent)', letterSpacing:3, textTransform:'uppercase' }}>DeepFunding</span>
          </div>
          <div style={{ width:1, height:20, background:'var(--border)' }} />
          <span style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:1 }}>Ethereum Ecosystem Analyzer</span>
        </div>

        <div style={{ display:'flex', alignItems:'center', gap:24 }}>
          {/* Live stats */}
          {[
            { label:'ROWS', value: trainingData.length || '—', color:'var(--accent)' },
            { label:'REPOS', value: criticalityScores.length || '—', color:'var(--green)' },
            { label:'FUNDED', value: fundingPriorities.filter(p=>p.tier==='Critical').length || '—', color:'var(--red)' },
          ].map(s => (
            <div key={s.label} style={{ display:'flex', alignItems:'center', gap:6 }}>
              <span style={{ fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:2 }}>{s.label}</span>
              <span style={{ fontFamily:'var(--mono)', fontSize:13, fontWeight:700, color:s.color }}>{s.value}</span>
            </div>
          ))}
          <div style={{ width:1, height:20, background:'var(--border)' }} />
          <span style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>{clock}</span>
        </div>
      </div>

      <div style={{ maxWidth:1400, margin:'0 auto', padding:'32px 32px 80px' }}>

        {/* ── HERO STRIP ── */}
        <div style={{
          marginBottom:32, padding:'20px 28px',
          background:'linear-gradient(135deg, rgba(0,229,255,0.04), rgba(123,47,255,0.04))',
          border:'1px solid var(--border)', borderRadius:6,
          display:'flex', alignItems:'center', justifyContent:'space-between', gap:24
        }}>
          <div>
            <div style={{ fontFamily:'var(--mono)', fontSize:22, fontWeight:700, color:'var(--text)', letterSpacing:-0.5, marginBottom:6 }}>
              Repo Criticality <span className="glow-cyan" style={{ color:'var(--accent)' }}>Intelligence</span> System
            </div>
            <div style={{ fontFamily:'var(--sans)', fontSize:13, color:'var(--muted)', lineHeight:1.5 }}>
              Graph neural network analysis of pairwise juror comparisons across the Ethereum open-source ecosystem.
              Bradley-Terry ranking · GraphSAGE encoder · Originality weight prediction
            </div>
          </div>
          <div style={{ display:'flex', gap:12, flexShrink:0 }}>
            <div style={{ textAlign:'center' }}>
              <div style={{ fontFamily:'var(--mono)', fontSize:20, fontWeight:700, color:'var(--accent)' }}>45</div>
              <div style={{ fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:1 }}>SEED REPOS</div>
            </div>
            <div style={{ width:1, background:'var(--border)' }} />
            <div style={{ textAlign:'center' }}>
              <div style={{ fontFamily:'var(--mono)', fontSize:20, fontWeight:700, color:'var(--green)' }}>98</div>
              <div style={{ fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:1 }}>TARGETS</div>
            </div>
            <div style={{ width:1, background:'var(--border)' }} />
            <div style={{ textAlign:'center' }}>
              <div style={{ fontFamily:'var(--mono)', fontSize:20, fontWeight:700, color:'var(--amber)' }}>3677</div>
              <div style={{ fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:1 }}>DEPS</div>
            </div>
          </div>
        </div>

        {/* ── TABS ── */}
        <div style={{ display:'flex', gap:4, marginBottom:24, borderBottom:'1px solid var(--border)', paddingBottom:0 }}>
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={activeTab === id ? 'tab-active' : ''}
              style={{
                display:'flex', alignItems:'center', gap:7,
                padding:'10px 18px',
                background: activeTab === id ? 'rgba(0,229,255,0.08)' : 'transparent',
                border:'1px solid transparent',
                borderBottom: activeTab === id ? '2px solid var(--accent)' : '2px solid transparent',
                borderRadius:'4px 4px 0 0',
                color: activeTab === id ? 'var(--accent)' : 'var(--muted)',
                fontFamily:'var(--mono)', fontSize:11, fontWeight:700,
                letterSpacing:1.5, textTransform:'uppercase',
                cursor:'pointer', transition:'all 0.15s',
                marginBottom:-1
              }}
            >
              <Icon size={13} /> {label}
            </button>
          ))}
        </div>

        {/* ════════════════════════════════════════════════════════ DATA TAB */}
        {activeTab === 'generate' && (
          <div className="panel-in" style={{ display:'grid', gridTemplateColumns:'320px 1fr', gap:20, alignItems:'start' }}>

            {/* Left sidebar */}
            <div style={{ display:'flex', flexDirection:'column', gap:16 }}>
              <Panel>
                <SectionTitle icon={Database} label="Data Source" />
                <div style={{ display:'flex', gap:8, marginBottom:20 }}>
                  {['upload','generate'].map(m => (
                    <button key={m} onClick={() => setDataMode(m)} style={{
                      flex:1, padding:'8px 0',
                      background: dataMode===m ? 'rgba(0,229,255,0.1)' : 'var(--surface)',
                      border:`1px solid ${dataMode===m ? 'var(--accent)' : 'var(--border2)'}`,
                      borderRadius:4, color: dataMode===m ? 'var(--accent)' : 'var(--muted)',
                      fontFamily:'var(--mono)', fontSize:10, fontWeight:700,
                      letterSpacing:1.5, textTransform:'uppercase', cursor:'pointer'
                    }}>
                      {m === 'upload' ? <><Upload size={10} style={{display:'inline',marginRight:4}}/> Upload</> : <><Play size={10} style={{display:'inline',marginRight:4}}/> Generate</>}
                    </button>
                  ))}
                </div>

                {dataMode === 'upload' && (
                  <div>
                    <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:1, marginBottom:8 }}>CSV FILE</div>
                    <input type="file" accept=".csv" onChange={handleFileUpload} style={{ width:'100%' }} />
                    {trainingData.length > 0 && <div style={{ fontFamily:'var(--mono)', fontSize:11, color:'var(--green)', marginTop:10 }}>✓ {trainingData.length} records loaded</div>}
                  </div>
                )}

                {dataMode === 'generate' && (
                  <div>
                    <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:1, marginBottom:8 }}>COMPARISONS</div>
                    <input type="number" value={numComparisons} onChange={e => setNumComparisons(parseInt(e.target.value))} min="10" max="1000" style={{ width:'100%', marginBottom:16 }} />
                    <Btn onClick={generateTrainingData} disabled={generating} style={{ width:'100%', justifyContent:'center' }}>
                      <Zap size={13} /> {generating ? 'GENERATING...' : 'GENERATE DATA'}
                    </Btn>
                  </div>
                )}
              </Panel>

              {trainingData.length > 0 && (
                <Panel>
                  <SectionTitle icon={Activity} label="Actions" />
                  <div style={{ display:'flex', flexDirection:'column', gap:8 }}>
                    <Btn onClick={calculateCriticalityScores} style={{ width:'100%', justifyContent:'center' }}>
                      <TrendingUp size={13} /> CALC SCORES
                    </Btn>
                    <Btn onClick={exportTrainingData} variant="secondary" style={{ width:'100%', justifyContent:'center' }}>
                      <Download size={13} /> EXPORT CSV
                    </Btn>
                  </div>
                </Panel>
              )}
            </div>

            {/* Right — data table */}
            <Panel style={{ padding:0, overflow:'hidden' }}>
              {trainingData.length > 0 ? (
                <>
                  <div style={{ padding:'16px 20px', borderBottom:'1px solid var(--border)', display:'flex', alignItems:'center', justifyContent:'space-between' }}>
                    <span style={{ fontFamily:'var(--mono)', fontSize:11, color:'var(--accent)', letterSpacing:2, textTransform:'uppercase' }}>
                      Comparison Matrix <span style={{ color:'var(--muted)' }}>/ {trainingData.length} rows</span>
                    </span>
                    <span style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>showing first 50</span>
                  </div>
                  <div style={{ overflowX:'auto', overflowY:'auto', maxHeight:560 }}>
                    <table style={{ width:'100%', borderCollapse:'collapse', fontSize:11 }}>
                      <thead>
                        <tr style={{ background:'var(--surface)', position:'sticky', top:0 }}>
                          {['#','Repo A','Repo B','Parent','Choice','Mult'].map(h => (
                            <th key={h} style={{ padding:'10px 14px', textAlign:'left', fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', borderBottom:'1px solid var(--border)' }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {trainingData.slice(0,50).map((row, idx) => (
                          <tr key={idx} className="data-row" style={{ borderBottom:'1px solid rgba(30,30,46,0.6)' }}>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>{idx+1}</td>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:10, color:'var(--text)' }}>{row.repo_a}</td>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:10, color:'var(--text)' }}>{row.repo_b}</td>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>{row.parent}</td>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:11, fontWeight:700, color: String(row.choice) === '1' ? 'var(--accent)' : 'var(--amber)' }}>{row.choice}</td>
                            <td style={{ padding:'8px 14px', fontFamily:'var(--mono)', fontSize:10, color:'var(--green)' }}>{row.multiplier}×</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div style={{ display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'center', height:400, gap:16 }}>
                  <Terminal size={48} style={{ color:'var(--border2)' }} />
                  <div style={{ fontFamily:'var(--mono)', fontSize:13, color:'var(--muted)' }}>
                    awaiting data<span className="cursor" />
                  </div>
                  <div style={{ fontFamily:'var(--mono)', fontSize:11, color:'var(--border2)' }}>Upload a CSV or generate synthetic comparisons</div>
                </div>
              )}
            </Panel>
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ SCORES TAB */}
        {activeTab === 'scores' && (
          <div className="panel-in">
            <div style={{ display:'flex', alignItems:'center', justifyContent:'space-between', marginBottom:20 }}>
              <SectionTitle icon={TrendingUp} label="Criticality Scores" sub={`/ ${criticalityScores.length} repos ranked`} />
              <div style={{ display:'flex', gap:8 }}>
                <Btn onClick={calculateCriticalityScores} disabled={trainingData.length===0}>
                  <Zap size={13} /> RUN SCORING
                </Btn>
                {criticalityScores.length > 0 && (
                  <Btn onClick={exportCriticalityScores} variant="secondary">
                    <Download size={13} /> EXPORT
                  </Btn>
                )}
              </div>
            </div>

            {criticalityScores.length > 0 ? (
              <Panel style={{ padding:0, overflow:'hidden' }}>
                <div style={{ overflowY:'auto', maxHeight:600 }}>
                  <table style={{ width:'100%', borderCollapse:'collapse' }}>
                    <thead>
                      <tr style={{ background:'var(--surface)', position:'sticky', top:0 }}>
                        {['#','Repository','Score','Win Rate','Avg ×','Comparisons','Bar'].map(h => (
                          <th key={h} style={{ padding:'12px 16px', textAlign:'left', fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', borderBottom:'1px solid var(--border)' }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {criticalityScores.map((row, idx) => (
                        <tr key={idx} className="data-row" style={{ borderBottom:'1px solid rgba(30,30,46,0.5)' }}>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--muted)' }}>{idx+1}</td>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--text)' }}>{row.repo}</td>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:13, fontWeight:700, color:'var(--accent)' }}>{row.normalizedScore}</td>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color: parseFloat(row.winRate)>50?'var(--green)':'var(--amber)' }}>{row.winRate}%</td>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--text)' }}>{row.avgMultiplier}×</td>
                          <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--muted)' }}>{row.totalComparisons}</td>
                          <td style={{ padding:'10px 16px', minWidth:120 }}>
                            <div style={{ height:4, background:'var(--border)', borderRadius:2 }}>
                              <div style={{ height:'100%', width:`${row.normalizedScore}%`, background:'linear-gradient(90deg,var(--accent),var(--accent2))', borderRadius:2, transition:'width 0.5s ease' }} />
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            ) : (
              <Panel>
                <div style={{ textAlign:'center', padding:60, color:'var(--muted)', fontFamily:'var(--mono)', fontSize:12 }}>
                  {trainingData.length === 0 ? '← Load data first' : 'Click RUN SCORING to compute'}
                </div>
              </Panel>
            )}
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ FUNDING TAB */}
        {activeTab === 'funding' && (
          <div className="panel-in">
            <div style={{ display:'flex', alignItems:'center', justifyContent:'space-between', marginBottom:20 }}>
              <SectionTitle icon={Award} label="Funding Priorities" sub={`/ ${fundingPriorities.length} projects`} />
              {fundingPriorities.length > 0 && (
                <Btn onClick={exportFundingPriorities} variant="secondary"><Download size={13} /> EXPORT</Btn>
              )}
            </div>

            {fundingPriorities.length > 0 ? (
              <>
                <div style={{ display:'grid', gridTemplateColumns:'repeat(4,1fr)', gap:12, marginBottom:24 }}>
                  <StatCard label="Critical Projects" value={fundingPriorities.filter(p=>p.tier==='Critical').length} icon={Zap} accent="var(--red)" />
                  <StatCard label="Total Funding" value={`$${(fundingPriorities.reduce((s,p)=>s+p.recommendedFunding,0)/1000).toFixed(0)}K`} icon={Award} accent="var(--green)" />
                  <StatCard label="Avg Win Rate" value={`${(fundingPriorities.reduce((s,p)=>s+parseFloat(p.winRate),0)/fundingPriorities.length).toFixed(1)}%`} icon={TrendingUp} accent="var(--accent)" />
                  <StatCard label="Projects Analyzed" value={fundingPriorities.length} icon={Database} accent="var(--amber)" />
                </div>

                <Panel style={{ padding:0, overflow:'hidden' }}>
                  <div style={{ overflowY:'auto', maxHeight:520 }}>
                    <table style={{ width:'100%', borderCollapse:'collapse' }}>
                      <thead>
                        <tr style={{ background:'var(--surface)', position:'sticky', top:0 }}>
                          {['#','Repository','Tier','Score','Funding Level','Recommended'].map(h => (
                            <th key={h} style={{ padding:'12px 16px', textAlign:'left', fontFamily:'var(--mono)', fontSize:9, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', borderBottom:'1px solid var(--border)' }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {fundingPriorities.map(row => (
                          <tr key={row.rank} className="data-row" style={{ borderBottom:'1px solid rgba(30,30,46,0.5)' }}>
                            <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--muted)' }}>{row.rank}</td>
                            <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:11, color:'var(--text)' }}>{row.repo}</td>
                            <td style={{ padding:'10px 16px' }}><TierBadge tier={row.tier} /></td>
                            <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:13, fontWeight:700, color:'var(--accent)' }}>{typeof row.criticalityScore === 'number' ? row.criticalityScore.toFixed(1) : row.criticalityScore}</td>
                            <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>{row.fundingLevel}</td>
                            <td style={{ padding:'10px 16px', fontFamily:'var(--mono)', fontSize:13, fontWeight:700, color:'var(--green)' }}>${(row.recommendedFunding/1000).toFixed(0)}K</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              </>
            ) : (
              <Panel>
                <div style={{ textAlign:'center', padding:60, color:'var(--muted)', fontFamily:'var(--mono)', fontSize:12 }}>
                  Calculate criticality scores first
                </div>
              </Panel>
            )}
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ CHARTS TAB */}
        {activeTab === 'visualizations' && (
          <div className="panel-in">
            <SectionTitle icon={BarChart2} label="Analytics" sub={`/ ${criticalityScores.length} repos`} />
            {criticalityScores.length > 0 ? (
              <div style={{ display:'grid', gridTemplateColumns:'1fr', gap:20 }}>

                <Panel>
                  <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', marginBottom:16 }}>Top 15 by Criticality Score</div>
                  <ResponsiveContainer width="100%" height={340}>
                    <BarChart data={getTopRepos()} margin={{ bottom:60 }}>
                      <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" />
                      <XAxis dataKey="name" angle={-45} textAnchor="end" height={100} tick={{ fill:'#5a5a7a', fontSize:10, fontFamily:"'Space Mono'" }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill:'#5a5a7a', fontSize:10, fontFamily:"'Space Mono'" }} axisLine={false} tickLine={false} />
                      <Tooltip {...ChartTooltipStyle} />
                      <Bar dataKey="score" name="Score" radius={[2,2,0,0]}>
                        {getTopRepos().map((_, i) => <Cell key={i} fill={i===0?'#00e5ff':i<3?'#7b2fff':'#2a2a4e'} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </Panel>

                <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:20 }}>
                  <Panel>
                    <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', marginBottom:16 }}>Score vs Win Rate</div>
                    <ResponsiveContainer width="100%" height={260}>
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" />
                        <XAxis dataKey="score" name="Score" tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <YAxis dataKey="winRate" name="Win Rate" tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <Tooltip {...ChartTooltipStyle} cursor={{ strokeDasharray:'3 3', stroke:'#2a2a3e' }} />
                        <Scatter data={getTopRepos()} fill="#00e5ff" fillOpacity={0.7} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </Panel>

                  <Panel>
                    <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', marginBottom:16 }}>Tier Distribution</div>
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart data={getTierDistribution()}>
                        <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" />
                        <XAxis dataKey="name" tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <YAxis tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <Tooltip {...ChartTooltipStyle} />
                        <Bar dataKey="value" name="Projects" radius={[2,2,0,0]}>
                          {getTierDistribution().map((entry, i) => (
                            <Cell key={i} fill={TIER_CONFIG[entry.name]?.color || '#4a4a6a'} fillOpacity={0.8} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </Panel>

                  <Panel style={{ gridColumn:'1/-1' }}>
                    <div style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)', letterSpacing:2, textTransform:'uppercase', marginBottom:16 }}>Funding Allocation by Tier ($K)</div>
                    <ResponsiveContainer width="100%" height={200}>
                      <BarChart data={getFundingByTier()} layout="vertical">
                        <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" horizontal={false} />
                        <XAxis type="number" tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <YAxis type="category" dataKey="name" width={90} tick={{ fill:'#5a5a7a', fontSize:10 }} axisLine={false} tickLine={false} />
                        <Tooltip {...ChartTooltipStyle} />
                        <Bar dataKey="funding" name="Funding $K" radius={[0,2,2,0]}>
                          {getFundingByTier().map((entry, i) => (
                            <Cell key={i} fill={TIER_CONFIG[entry.name]?.color || '#4a4a6a'} fillOpacity={0.75} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </Panel>
                </div>
              </div>
            ) : (
              <Panel>
                <div style={{ textAlign:'center', padding:80, color:'var(--muted)', fontFamily:'var(--mono)', fontSize:12 }}>
                  No data — calculate criticality scores first
                </div>
              </Panel>
            )}
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ GRAPH TAB */}
        {activeTab === 'graph' && (
          <div className="panel-in">
            <div style={{ display:'flex', alignItems:'center', gap:16, marginBottom:20 }}>
              <SectionTitle icon={Network} label="Dependency Graph" sub={graphData.nodes.length > 0 ? `/ ${graphData.nodes.length} nodes · ${graphData.edges.length} edges` : ''} />
              <div style={{ display:'flex', alignItems:'center', gap:12, marginLeft:'auto' }}>
                <div style={{ display:'flex', alignItems:'center', gap:8 }}>
                  <span style={{ fontFamily:'var(--mono)', fontSize:10, color:'var(--muted)' }}>MIN EDGES</span>
                  <input type="number" value={minEdgeCount} onChange={e=>setMinEdgeCount(parseInt(e.target.value))} min="1" max="10" style={{ width:60 }} />
                </div>
                <Btn onClick={buildDependencyGraph} disabled={trainingData.length===0}>
                  <Network size={13} /> BUILD
                </Btn>
              </div>
            </div>

            {graphData.nodes.length > 0 ? (
              <Panel style={{ padding:0, overflow:'hidden' }}>
                <canvas ref={canvasRef} style={{ width:'100%', height:680, display:'block', cursor:'grab' }} />
                <div style={{ padding:'12px 20px', borderTop:'1px solid var(--border)', display:'flex', gap:24 }}>
                  {[['Drag Nodes','click + drag individual nodes'],['Rotate View','drag background to orbit'],['Depth Cues','brightness = z-depth'],['Size = Importance','in-degree centrality']].map(([k,v])=>(
                    <div key={k}>
                      <div style={{ fontFamily:'var(--mono)', fontSize:9, color:'var(--accent)', letterSpacing:1, textTransform:'uppercase', marginBottom:2 }}>{k}</div>
                      <div style={{ fontFamily:'var(--sans)', fontSize:11, color:'var(--muted)' }}>{v}</div>
                    </div>
                  ))}
                </div>
              </Panel>
            ) : (
              <Panel>
                <div style={{ display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'center', height:400, gap:12 }}>
                  <Network size={48} style={{ color:'var(--border2)' }} />
                  <div style={{ fontFamily:'var(--mono)', fontSize:12, color:'var(--muted)' }}>Load data → click BUILD</div>
                </div>
              </Panel>
            )}
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ ORIGINALITY TAB */}
        {activeTab === 'originality' && (
          <div className="panel-in">
            <OriginalityTab />
          </div>
        )}

        {/* ════════════════════════════════════════════════════════ GNN TAB */}
        {activeTab === 'gnn' && (
          <div className="panel-in">
            <GNNRankingTab trainingData={trainingData} />
          </div>
        )}

      </div>
    </div>
  );
};

export default DeepFundingAnalyzer;