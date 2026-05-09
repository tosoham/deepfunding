// src/components/OriginalityTab.js
// ─────────────────────────────────────────────────────────────────────────────
// Main competition output tab.
// Reads src/data/originality_gnn.json (produced by step5_export_json.py).
// Falls back to hard-coded originality-predictions.csv values so the tab
// works even before the GNN pipeline has been run.
// ─────────────────────────────────────────────────────────────────────────────

import React, { useState, useMemo, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, RadarChart, PolarGrid,
  PolarAngleAxis, Radar,
} from 'recharts';
import { Download, Award, Search, ChevronUp, ChevronDown } from 'lucide-react';

// ── Fallback data (all 98 repos from originality-predictions.csv) ────────────
const FALLBACK_DATA = [
  { repo:"ethpandaops/checkpointz",            originality:0.57 },
  { repo:"argotorg/act",                       originality:0.33 },
  { repo:"ethdebug/format",                    originality:0.74 },
  { repo:"powdr-labs/powdr",                   originality:0.41 },
  { repo:"evmts/tevm-monorepo",                originality:0.28 },
  { repo:"TrueBlocks/trueblocks-core",         originality:0.63 },
  { repo:"shazow/whatsabi",                    originality:0.71 },
  { repo:"chainsafe/lodestar",                 originality:0.59 },
  { repo:"erigontech/silkworm",                originality:0.44 },
  { repo:"ethpandaops/ethereum-helm-charts",   originality:0.36 },
  { repo:"DefiLlama/DefiLlama-Adapters",       originality:0.66 },
  { repo:"blockscout/blockscout",              originality:0.77 },
  { repo:"argotorg/hevm",                      originality:0.22 },
  { repo:"wevm/viem",                          originality:0.48 },
  { repo:"vyperlang/vyper",                    originality:0.80 },
  { repo:"vyperlang/titanoboa",                originality:0.51 },
  { repo:"status-im/nimbus-eth2",              originality:0.39 },
  { repo:"scaffold-eth/scaffold-eth-2",        originality:0.54 },
  { repo:"OffchainLabs/prysm",                 originality:0.31 },
  { repo:"safe-global/safe-smart-account",     originality:0.47 },
  { repo:"paradigmxyz/reth",                   originality:0.78 },
  { repo:"openzeppelin/openzeppelin-contracts",originality:0.26 },
  { repo:"nomicfoundation/hardhat",            originality:0.69 },
  { repo:"nethermindeth/nethermind",           originality:0.62 },
  { repo:"nethereum/nethereum",                originality:0.23 },
  { repo:"hyperledger-web3j/web3j",            originality:0.34 },
  { repo:"grandinetech/grandine",              originality:0.73 },
  { repo:"foundry-rs/foundry",                 originality:0.52 },
  { repo:"ethers-io/ethers.js",                originality:0.58 },
  { repo:"argotorg/sourcify",                  originality:0.40 },
  { repo:"argotorg/solidity",                  originality:0.79 },
  { repo:"remix-project-org/remix-project",    originality:0.46 },
  { repo:"ethereum/go-ethereum",               originality:0.61 },
  { repo:"argotorg/fe",                        originality:0.37 },
  { repo:"ethereum/execution-apis",            originality:0.70 },
  { repo:"ethereum/eips",                      originality:0.25 },
  { repo:"ethereum-lists/chains",              originality:0.56 },
  { repo:"ethereum/consensus-specs",           originality:0.74 },
  { repo:"erigontech/erigon",                  originality:0.43 },
  { repo:"consensys/teku",                     originality:0.67 },
  { repo:"apeworx/ape",                        originality:0.29 },
  { repo:"alloy-rs/alloy",                     originality:0.53 },
  { repo:"a16z/helios",                        originality:0.72 },
  { repo:"swiss-knife-xyz/swiss-knife",        originality:0.38 },
  { repo:"axiom-crypto/snark-verifier",        originality:0.30 },
  { repo:"risc0/risc0-ethereum",               originality:0.76 },
  { repo:"dl-solarity/solidity-lib",           originality:0.55 },
  { repo:"ethstaker/ethstaker-deposit-cli",    originality:0.33 },
  { repo:"OffchainLabs/stylus-sdk-rs",         originality:0.41 },
  { repo:"aestus-relay/mev-boost-relay",       originality:0.46 },
  { repo:"succinctlabs/rsp",                   originality:0.64 },
  { repo:"edb-rs/edb",                         originality:0.71 },
  { repo:"0xMiden/miden-vm",                   originality:0.32 },
  { repo:"holiman/goevmlab",                   originality:0.58 },
  { repo:"Cyfrin/aderyn",                      originality:0.36 },
  { repo:"Commit-Boost/commit-boost-client",   originality:0.79 },
  { repo:"NethermindEth/juno",                 originality:0.50 },
  { repo:"lambdaclass/ethrex",                 originality:0.63 },
  { repo:"succinctlabs/sp1",                   originality:0.49 },
  { repo:"succinctlabs/op-succinct",           originality:0.27 },
  { repo:"a16z/halmos",                        originality:0.68 },
  { repo:"EspressoSystems/jellyfish",          originality:0.44 },
  { repo:"skalenetwork/libBLS",                originality:0.39 },
  { repo:"lambdaclass/lambdaworks",            originality:0.73 },
  { repo:"wealdtech/ethdo",                    originality:0.56 },
  { repo:"dappnode/DAppNode",                  originality:0.31 },
  { repo:"intellij-solidity/intellij-solidity",originality:0.45 },
  { repo:"ChainSafe/bls",                      originality:0.60 },
  { repo:"Plonky3/Plonky3",                    originality:0.35 },
  { repo:"Certora/CertoraProver",              originality:0.77 },
  { repo:"ethstaker/eth-docker",               originality:0.28 },
  { repo:"supranational/blst",                 originality:0.57 },
  { repo:"wighawag/hardhat-deploy",            originality:0.53 },
  { repo:"libp2p/libp2p",                      originality:0.48 },
  { repo:"ethereum/js-ethereum-cryptography",  originality:0.65 },
  { repo:"flashbots/mev-boost-relay",          originality:0.59 },
  { repo:"flashbots/mev-boost",               originality:0.24 },
  { repo:"taikoxyz/taiko-mono",                originality:0.62 },
  { repo:"Vectorized/solady",                  originality:0.40 },
  { repo:"Consensys/gnark-crypto",             originality:0.75 },
  { repo:"l2beat/l2beat",                      originality:0.32 },
  { repo:"protofire/solhint",                  originality:0.55 },
  { repo:"paulmillr/noble-curves",             originality:0.46 },
  { repo:"flashbots/rbuilder",                 originality:0.71 },
  { repo:"arkworks-rs/algebra",                originality:0.58 },
  { repo:"herumi/mcl",                         originality:0.30 },
  { repo:"LFDT-web3j/web3j",                   originality:0.69 },
  { repo:"ethereum/py_ecc",                    originality:0.37 },
  { repo:"lambdaclass/lambda_ethereum_consensus", originality:0.80 },
  { repo:"sigp/lighthouse",                    originality:0.49 },
  { repo:"otterscan/otterscan",                originality:0.22 },
  { repo:"hyperledger/besu",                   originality:0.63 },
  { repo:"ethereum/web3.py",                   originality:0.43 },
  { repo:"eth-infinitism/account-abstraction", originality:0.52 },
  { repo:"smartcontracts/simple-optimism-node",originality:0.57 },
  { repo:"ipsilon/evmone",                     originality:0.27 },
  { repo:"ethpandaops/ethereum-package",       originality:0.61 },
  { repo:"DefiLlama/chainlist",                originality:0.35 },
];

// ── Tier thresholds ───────────────────────────────────────────────────────────
const getTier = (o) =>
  o >= 0.70 ? 'Highly Original'
  : o >= 0.55 ? 'Original'
  : o >= 0.42 ? 'Moderate'
  : 'Derivative';

const TIER_STYLE = {
  'Highly Original': { color:'#00e5ff', bg:'rgba(0,229,255,0.1)',  border:'rgba(0,229,255,0.3)',  dot:'#00e5ff' },
  'Original':        { color:'#00ff88', bg:'rgba(0,255,136,0.08)', border:'rgba(0,255,136,0.25)', dot:'#00ff88' },
  'Moderate':        { color:'#ffb800', bg:'rgba(255,184,0,0.08)', border:'rgba(255,184,0,0.25)', dot:'#ffb800' },
  'Derivative':      { color:'#5a5a7a', bg:'rgba(90,90,122,0.08)', border:'rgba(90,90,122,0.25)', dot:'#5a5a7a' },
};

const SCORE_EXAMPLES = [
  { score:'0.80', label:'Fully original', example:'vyper / lambda_ethereum_consensus' },
  { score:'0.65', label:'Substantial original work', example:'hardhat / blockscout' },
  { score:'0.50', label:'Equal own + dependency work', example:'ethereum wallet' },
  { score:'0.35', label:'Heavy dependency reliance', example:'wrapper / adapter' },
  { score:'0.22', label:'Fork or thin wrapper', example:'otterscan / hevm' },
];

// ── Shared style atoms ────────────────────────────────────────────────────────
const mono = { fontFamily:"'Space Mono',monospace" };
const sans = { fontFamily:"'DM Sans',sans-serif" };

const ChartTip = {
  contentStyle:{ background:'#111118', border:'1px solid #2a2a3e', borderRadius:4, ...mono, fontSize:14 },
  labelStyle:{ color:'#e8e8f0' }, itemStyle:{ color:'#00e5ff' },
};

// ── Sub-components ────────────────────────────────────────────────────────────
const TierPill = ({ tier }) => {
  const s = TIER_STYLE[tier] || TIER_STYLE['Derivative'];
  return (
    <span style={{
      ...mono, fontSize:12, fontWeight:700, letterSpacing:1.5,
      padding:'3px 9px', borderRadius:2,
      background:s.bg, color:s.color, border:`1px solid ${s.border}`,
      textTransform:'uppercase', whiteSpace:'nowrap',
    }}>{tier}</span>
  );
};

const ScoreBar = ({ value, max = 0.80 }) => {
  const pct = Math.round((value / max) * 100);
  const color = value >= 0.70 ? '#00e5ff' : value >= 0.55 ? '#00ff88' : value >= 0.42 ? '#ffb800' : '#5a5a7a';
  return (
    <div style={{ display:'flex', alignItems:'center', gap:8 }}>
      <div style={{ flex:1, height:3, background:'#1e1e2e', borderRadius:2 }}>
        <div style={{ height:'100%', width:`${pct}%`, background:color, borderRadius:2, transition:'width 0.6s cubic-bezier(0.34,1.56,0.64,1)' }} />
      </div>
      <span style={{ ...mono, fontSize:14, fontWeight:700, color, minWidth:36, textAlign:'right' }}>
        {value.toFixed(2)}
      </span>
    </div>
  );
};

// ── Main component ────────────────────────────────────────────────────────────
export default function OriginalityTab() {
  const [rawData,    setRawData]    = useState([]);
  const [search,     setSearch]     = useState('');
  const [tierFilter, setTierFilter] = useState('All');
  const [sortBy,     setSortBy]     = useState('originality');
  const [sortDir,    setSortDir]    = useState('desc');
  const [selected,   setSelected]   = useState(null);
  const [dataSource, setDataSource] = useState('fallback'); // fallback | gnn | upload

  // ── Load data ──────────────────────────────────────────────────────────────
  useEffect(() => {
    // Try to load from src/data/originality_gnn.json (Step 5 output)
    fetch('/data/originality_gnn.json')
      .then(r => { if (!r.ok) throw new Error('not found'); return r.json(); })
      .then(json => {
        const enriched = json.map(d => ({
          repo:        d.repo || d.repo_url || '',
          name:        d.name || (d.repo || '').split('/').pop(),
          originality: parseFloat(d.originality) || 0,
          weight:      d.weight   != null ? parseFloat(d.weight)   : null,
          criticality: d.criticality != null ? parseFloat(d.criticality) : null,
          tier:        d.tier || getTier(parseFloat(d.originality) || 0),
          rank:        d.rank || 0,
        }));
        setRawData(enriched);
        setDataSource('gnn');
      })
      .catch(() => {
        // Fallback to hard-coded data
        const enriched = FALLBACK_DATA.map((d, i) => ({
          ...d,
          name:   d.repo.split('/').pop(),
          tier:   getTier(d.originality),
          rank:   i + 1,
          weight: null,
          criticality: null,
        }));
        setRawData(enriched);
        setDataSource('fallback');
      });
  }, []);

  // ── CSV upload override ────────────────────────────────────────────────────
  const handleUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const rows = ev.target.result.trim().split('\n');
      const headers = rows[0].split(',').map(h => h.trim().replace(/"/g,''));
      const parsed = rows.slice(1).map(row => {
        const vals = row.split(',').map(v => v.trim().replace(/"/g,''));
        const obj = {};
        headers.forEach((h,i) => obj[h] = vals[i] || '');
        const repo = (obj.repo || obj.repo_url || '').replace('https://github.com/','');
        const orig = parseFloat(obj.originality) || 0;
        return {
          repo, name: repo.split('/').pop(),
          originality: orig,
          weight: obj.weight ? parseFloat(obj.weight) : null,
          criticality: obj.criticality ? parseFloat(obj.criticality) : null,
          tier: getTier(orig),
        };
      }).filter(d => d.repo && d.originality > 0);
      const withRanks = [...parsed].sort((a,b)=>b.originality-a.originality).map((d,i)=>({...d,rank:i+1}));
      setRawData(withRanks);
      setDataSource('upload');
    };
    reader.readAsText(file);
  };

  // ── Derived data ───────────────────────────────────────────────────────────
  const enriched = useMemo(() => {
    return rawData.map((d, i) => ({
      ...d,
      weight: d.weight ?? (d.originality / rawData.reduce((s, r) => s + r.originality, 0)),
    }));
  }, [rawData]);

  const filtered = useMemo(() => {
    let data = enriched;
    if (search)     data = data.filter(d => d.repo.toLowerCase().includes(search.toLowerCase()));
    if (tierFilter !== 'All') data = data.filter(d => d.tier === tierFilter);
    data = [...data].sort((a,b) => {
      const va = a[sortBy] ?? 0, vb = b[sortBy] ?? 0;
      return sortDir === 'desc' ? vb - va : va - vb;
    });
    return data;
  }, [enriched, search, tierFilter, sortBy, sortDir]);

  const stats = useMemo(() => {
    if (!enriched.length) return {};
    const origs = enriched.map(d => d.originality);
    const tierCounts = enriched.reduce((acc, d) => { acc[d.tier] = (acc[d.tier]||0)+1; return acc; }, {});
    return {
      total:   enriched.length,
      mean:    origs.reduce((s,v) => s+v, 0) / origs.length,
      max:     Math.max(...origs),
      min:     Math.min(...origs),
      tierCounts,
      weightSum: enriched.reduce((s,d) => s + (d.weight||0), 0),
    };
  }, [enriched]);

  // ── Chart data ─────────────────────────────────────────────────────────────
  const distributionData = useMemo(() => {
    const buckets = {};
    for (let b = 0.20; b <= 0.80; b = Math.round((b+0.05)*100)/100) {
      buckets[b.toFixed(2)] = 0;
    }
    enriched.forEach(d => {
      const bucket = (Math.floor(d.originality / 0.05) * 0.05).toFixed(2);
      if (bucket in buckets) buckets[bucket]++;
    });
    return Object.entries(buckets).map(([range, count]) => ({ range, count }));
  }, [enriched]);

  const top20ChartData = useMemo(() => (
    [...enriched].sort((a,b)=>b.originality-a.originality).slice(0,20).map(d => ({
      name:  d.name,
      score: d.originality,
      tier:  d.tier,
    }))
  ), [enriched]);

  const radarData = useMemo(() => {
    if (!selected) return [];
    const rank = selected.rank || (enriched.findIndex(d=>d.repo===selected.repo)+1);
    return [
      { metric:'Originality', value: selected.originality * 100 },
      { metric:'Weight',      value: (selected.weight||0) * 100 * 10 },
      { metric:'Rank %',      value: (1 - (rank / enriched.length)) * 100 },
      { metric:'vs Mean',     value: Math.min(((selected.originality / (stats.mean||1)) * 50), 100) },
      { metric:'Tier Score',  value: { 'Highly Original':100,'Original':70,'Moderate':40,'Derivative':15 }[selected.tier] || 0 },
    ];
  }, [selected, enriched, stats]);

  // ── Sort toggle ────────────────────────────────────────────────────────────
  const toggleSort = (col) => {
    if (sortBy === col) setSortDir(d => d==='desc'?'asc':'desc');
    else { setSortBy(col); setSortDir('desc'); }
  };
  const SortIcon = ({ col }) => sortBy===col
    ? (sortDir==='desc' ? <ChevronDown size={10}/> : <ChevronUp size={10}/>)
    : null;

  // ── Export ─────────────────────────────────────────────────────────────────
  const exportCSV = () => {
    const headers = ['rank','repo','originality','weight','tier'];
    const rows = [...enriched].sort((a,b)=>b.originality-a.originality)
      .map((d,i) => [i+1, d.repo, d.originality.toFixed(4), (d.weight||0).toFixed(6), d.tier]);
    const csv = [headers, ...rows].map(r=>r.join(',')).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    a.download = 'originality_weights.csv'; a.click();
  };

  const exportSubmission = () => {
    const total = enriched.reduce((s,d)=>s+(d.originality),0);
    const rows  = [...enriched].sort((a,b)=>b.originality-a.originality)
      .map(d => [d.repo, (d.originality/total).toFixed(8)]);
    const csv = [['repo','weight'], ...rows].map(r=>r.join(',')).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    a.download = 'submission.csv'; a.click();
  };

  // ── Render ─────────────────────────────────────────────────────────────────
  if (!enriched.length) {
    return (
      <div style={{ display:'flex', alignItems:'center', justifyContent:'center', height:400, color:'#5a5a7a', ...mono, fontSize:16 }}>
        Loading originality data<span style={{ animation:'blink 1s step-end infinite' }}>_</span>
      </div>
    );
  }

  return (
    <div style={{ display:'flex', flexDirection:'column', gap:20 }}>

      {/* ── DATA SOURCE BANNER ── */}
      <div style={{
        display:'flex', alignItems:'center', justifyContent:'space-between',
        padding:'10px 16px',
        background: dataSource==='gnn' ? 'rgba(0,255,136,0.06)' : dataSource==='upload' ? 'rgba(255,184,0,0.06)' : 'rgba(90,90,122,0.08)',
        border:`1px solid ${dataSource==='gnn'?'rgba(0,255,136,0.2)':dataSource==='upload'?'rgba(255,184,0,0.2)':'rgba(90,90,122,0.2)'}`,
        borderRadius:4,
      }}>
        <div style={{ display:'flex', alignItems:'center', gap:10 }}>
          <div style={{ width:6, height:6, borderRadius:'50%', background: dataSource==='gnn'?'#00ff88':dataSource==='upload'?'#ffb800':'#5a5a7a', boxShadow:`0 0 8px ${dataSource==='gnn'?'#00ff88':dataSource==='upload'?'#ffb800':'#5a5a7a'}` }} />
          <span style={{ ...mono, fontSize:14, color:'#e8e8f0', letterSpacing:1 }}>
            {dataSource==='gnn'   ? 'LIVE GNN OUTPUT — src/data/originality_gnn.json'
            :dataSource==='upload' ? 'UPLOADED CSV — custom data'
            :                        'FALLBACK DATA — originality-predictions.csv (run pipeline to get GNN predictions)'}
          </span>
        </div>
        <label style={{
          ...mono, fontSize:14, color:'#5a5a7a', cursor:'pointer',
          padding:'4px 12px', border:'1px solid #2a2a3e', borderRadius:3,
          letterSpacing:1, textTransform:'uppercase'
        }}>
          ↑ Upload CSV
          <input type="file" accept=".csv" onChange={handleUpload} style={{ display:'none' }} />
        </label>
      </div>

      {/* ── STAT ROW ── */}
      <div style={{ display:'grid', gridTemplateColumns:'repeat(5,1fr)', gap:12 }}>
        {[
          { label:'Total Repos',     value:stats.total,            color:'#e8e8f0', unit:'' },
          { label:'Mean Originality',value:stats.mean?.toFixed(3), color:'#ffb800', unit:'' },
          { label:'Highest',         value:stats.max?.toFixed(2),  color:'#00e5ff', unit:'' },
          { label:'Lowest',          value:stats.min?.toFixed(2),  color:'#5a5a7a', unit:'' },
          { label:'Weight Σ',        value:stats.weightSum?.toFixed(4), color:'#00ff88', unit:'' },
        ].map(s => (
          <div key={s.label} style={{
            background:'#0c0c10', border:'1px solid #1e1e2e', borderRadius:4,
            padding:'14px 18px',
          }}>
            <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:8 }}>{s.label}</div>
            <div style={{ ...mono, fontSize:22, fontWeight:700, color:s.color, lineHeight:1 }}>{s.value}<span style={{ fontSize:12, color:'#5a5a7a', marginLeft:2 }}>{s.unit}</span></div>
          </div>
        ))}
      </div>

      {/* ── TIER COUNTS ── */}
      <div style={{ display:'grid', gridTemplateColumns:'repeat(4,1fr)', gap:8 }}>
        {Object.entries(TIER_STYLE).map(([tier, style]) => (
          <button key={tier} onClick={() => setTierFilter(tierFilter===tier?'All':tier)} style={{
            background: tierFilter===tier ? style.bg : '#0c0c10',
            border:`1px solid ${tierFilter===tier ? style.border : '#1e1e2e'}`,
            borderRadius:4, padding:'12px 16px', cursor:'pointer',
            display:'flex', alignItems:'center', justifyContent:'space-between',
            transition:'all 0.15s',
          }}>
            <div style={{ display:'flex', alignItems:'center', gap:8 }}>
              <div style={{ width:8, height:8, borderRadius:'50%', background:style.dot, boxShadow:`0 0 6px ${style.dot}` }} />
              <span style={{ ...mono, fontSize:14, color:style.color, letterSpacing:1 }}>{tier}</span>
            </div>
            <span style={{ ...mono, fontSize:24, fontWeight:700, color:style.color }}>
              {stats.tierCounts?.[tier] || 0}
            </span>
          </button>
        ))}
      </div>

      {/* ── CHARTS ROW ── */}
      <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:16 }}>

        {/* Distribution histogram */}
        <div style={{ background:'#0c0c10', border:'1px solid #1e1e2e', borderRadius:4, padding:'16px 20px' }}>
          <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:14 }}>Score Distribution</div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={distributionData} barSize={14}>
              <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" vertical={false} />
              <XAxis dataKey="range" tick={{ fill:'#5a5a7a', fontSize:12, fontFamily:"'Space Mono'" }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill:'#5a5a7a', fontSize:12 }} axisLine={false} tickLine={false} />
              <Tooltip {...ChartTip} />
              <Bar dataKey="count" name="Repos" radius={[2,2,0,0]}>
                {distributionData.map((entry,i) => {
                  const v = parseFloat(entry.range);
                  const color = v>=0.70?'#00e5ff':v>=0.55?'#00ff88':v>=0.42?'#ffb800':'#5a5a7a';
                  return <Cell key={i} fill={color} fillOpacity={0.8} />;
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Top 20 bar chart */}
        <div style={{ background:'#0c0c10', border:'1px solid #1e1e2e', borderRadius:4, padding:'16px 20px' }}>
          <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:14 }}>Top 20 Originality Scores</div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={top20ChartData} layout="vertical" barSize={7}>
              <CartesianGrid strokeDasharray="2 4" stroke="#1e1e2e" horizontal={false} />
              <XAxis type="number" domain={[0,0.85]} tick={{ fill:'#5a5a7a', fontSize:12 }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" width={110} tick={{ fill:'#5a5a7a', fontSize:12, fontFamily:"'Space Mono'" }} axisLine={false} tickLine={false} />
              <Tooltip {...ChartTip} formatter={(v)=>[v.toFixed(3),'Originality']} />
              <Bar dataKey="score" radius={[0,2,2,0]}>
                {top20ChartData.map((entry,i) => (
                  <Cell key={i} fill={TIER_STYLE[entry.tier]?.dot || '#5a5a7a'} fillOpacity={0.85} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── REFERENCE SCALE ── */}
      <div style={{ background:'#0c0c10', border:'1px solid #1e1e2e', borderRadius:4, padding:'14px 20px' }}>
        <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:12 }}>
          Score Reference Scale
          <span style={{ ...sans, fontSize:14, color:'#5a5a7a', letterSpacing:0, textTransform:'none', marginLeft:12 }}>
            — weight = how much credit belongs to the repo itself vs its dependencies
          </span>
        </div>
        <div style={{ display:'flex', gap:0, alignItems:'stretch', borderRadius:3, overflow:'hidden', height:28 }}>
          {SCORE_EXAMPLES.map((ex,i) => (
            <div key={i} style={{ flex:1, background:`rgba(${i===0?'90,90,122':i===1?'255,184,0':i===2?'0,255,136':i===3?'0,229,255':i===4?'0,229,255':'90,90,122'},${0.15+i*0.03})`, display:'flex', alignItems:'center', justifyContent:'center', borderRight:i<4?'1px solid #1e1e2e':'none' }}>
              <span style={{ ...mono, fontSize:14, color:'#e8e8f0', fontWeight:700 }}>{ex.score}</span>
            </div>
          ))}
        </div>
        <div style={{ display:'flex', gap:0, marginTop:8 }}>
          {SCORE_EXAMPLES.map((ex,i) => (
            <div key={i} style={{ flex:1, paddingRight:8 }}>
              <div style={{ ...sans, fontSize:14, color:'#e8e8f0', marginBottom:2 }}>{ex.label}</div>
              <div style={{ ...mono, fontSize:12, color:'#5a5a7a' }}>{ex.example}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ── TABLE CONTROLS ── */}
      <div style={{ display:'flex', alignItems:'center', gap:12, flexWrap:'wrap' }}>
        {/* Search */}
        <div style={{ position:'relative', flex:1, minWidth:200 }}>
          <Search size={12} style={{ position:'absolute', left:10, top:'50%', transform:'translateY(-50%)', color:'#5a5a7a' }} />
          <input
            value={search}
            onChange={e=>setSearch(e.target.value)}
            placeholder="Search repos..."
            style={{ width:'100%', paddingLeft:30, height:36, ...mono, fontSize:14 }}
          />
        </div>

        {/* Tier filter pills */}
        <div style={{ display:'flex', gap:6 }}>
          {['All','Highly Original','Original','Moderate','Derivative'].map(t => (
            <button key={t} onClick={()=>setTierFilter(t)} style={{
              ...mono, fontSize:12, letterSpacing:1, textTransform:'uppercase',
              padding:'5px 12px', borderRadius:3, cursor:'pointer',
              background: tierFilter===t ? 'rgba(0,229,255,0.1)' : 'transparent',
              border:`1px solid ${tierFilter===t ? 'var(--accent,#00e5ff)' : '#2a2a3e'}`,
              color: tierFilter===t ? '#00e5ff' : '#5a5a7a',
            }}>{t}</button>
          ))}
        </div>

        <div style={{ display:'flex', gap:6, marginLeft:'auto' }}>
          <button onClick={exportCSV} style={{
            ...mono, fontSize:12, letterSpacing:1, textTransform:'uppercase',
            display:'flex', alignItems:'center', gap:6,
            padding:'8px 14px', borderRadius:3, cursor:'pointer',
            background:'transparent', border:'1px solid #2a2a3e', color:'#5a5a7a',
          }}><Download size={11}/> Export CSV</button>
          <button onClick={exportSubmission} style={{
            ...mono, fontSize:12, letterSpacing:1, textTransform:'uppercase',
            display:'flex', alignItems:'center', gap:6,
            padding:'8px 14px', borderRadius:3, cursor:'pointer',
            background:'rgba(0,229,255,0.08)', border:'1px solid rgba(0,229,255,0.3)', color:'#00e5ff',
          }}><Award size={11}/> Export Submission</button>
        </div>
      </div>

      {/* ── MAIN TABLE + DETAIL PANEL ── */}
      <div style={{ display:'grid', gridTemplateColumns: selected ? '1fr 340px' : '1fr', gap:16, alignItems:'start' }}>

        {/* Table */}
        <div style={{ background:'#0c0c10', border:'1px solid #1e1e2e', borderRadius:4, overflow:'hidden' }}>
          <div style={{ display:'flex', alignItems:'center', justifyContent:'space-between', padding:'12px 18px', borderBottom:'1px solid #1e1e2e' }}>
            <span style={{ ...mono, fontSize:14, color:'#00e5ff', letterSpacing:2, textTransform:'uppercase' }}>
              Originality Weights <span style={{ color:'#5a5a7a' }}>/ {filtered.length} repos</span>
            </span>
            <span style={{ ...mono, fontSize:14, color:'#5a5a7a' }}>click row for details</span>
          </div>
          <div style={{ overflowY:'auto', maxHeight:520 }}>
            <table style={{ width:'100%', borderCollapse:'collapse' }}>
              <thead>
                <tr style={{ background:'#060608', position:'sticky', top:0, zIndex:1 }}>
                  {[
                    { key:'rank',        label:'#'         },
                    { key:'repo',        label:'Repository' },
                    { key:'tier',        label:'Tier'       },
                    { key:'originality', label:'Originality'},
                    { key:'weight',      label:'Weight'     },
                    { key:'bar',         label:'',          noSort:true },
                  ].map(col => (
                    <th key={col.key}
                      onClick={() => !col.noSort && toggleSort(col.key)}
                      style={{
                        padding:'10px 14px', textAlign:'left',
                        ...mono, fontSize:12, color: sortBy===col.key?'#00e5ff':'#5a5a7a',
                        letterSpacing:2, textTransform:'uppercase',
                        borderBottom:'1px solid #1e1e2e',
                        cursor: col.noSort?'default':'pointer',
                        userSelect:'none',
                        whiteSpace:'nowrap',
                      }}>
                      {col.label} <SortIcon col={col.key} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filtered.map((row, idx) => {
                  const isSelected = selected?.repo === row.repo;
                  return (
                    <tr
                      key={row.repo}
                      onClick={() => setSelected(isSelected ? null : row)}
                      style={{
                        borderBottom:'1px solid rgba(30,30,46,0.6)',
                        background: isSelected ? 'rgba(0,229,255,0.05)' : 'transparent',
                        cursor:'pointer', transition:'background 0.1s',
                      }}
                      onMouseEnter={e=>e.currentTarget.style.background=isSelected?'rgba(0,229,255,0.07)':'rgba(255,255,255,0.02)'}
                      onMouseLeave={e=>e.currentTarget.style.background=isSelected?'rgba(0,229,255,0.05)':'transparent'}
                    >
                      <td style={{ padding:'9px 14px', ...mono, fontSize:14, color:'#5a5a7a' }}>
                        {row.rank <= 3
                          ? ['🥇','🥈','🥉'][row.rank-1]
                          : row.rank}
                      </td>
                      <td style={{ padding:'9px 14px', ...mono, fontSize:15, color:'#e8e8f0', maxWidth:220 }}>
                        <div style={{ overflow:'hidden', textOverflow:'ellipsis', whiteSpace:'nowrap' }} title={row.repo}>
                          <span style={{ color:'#5a5a7a' }}>{row.repo.split('/')[0]}/</span>
                          <span style={{ color:isSelected?'#00e5ff':'#e8e8f0', fontWeight:700 }}>{row.repo.split('/')[1] || row.repo}</span>
                        </div>
                      </td>
                      <td style={{ padding:'9px 14px' }}><TierPill tier={row.tier} /></td>
                      <td style={{ padding:'9px 14px', ...mono, fontSize:17, fontWeight:700, color: TIER_STYLE[row.tier]?.dot || '#5a5a7a' }}>
                        {row.originality.toFixed(2)}
                      </td>
                      <td style={{ padding:'9px 14px', ...mono, fontSize:15, color:'#5a5a7a' }}>
                        {(row.weight || 0).toFixed(5)}
                      </td>
                      <td style={{ padding:'9px 14px', minWidth:120 }}>
                        <ScoreBar value={row.originality} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Detail panel */}
        {selected && (
          <div style={{ background:'#0c0c10', border:'1px solid rgba(0,229,255,0.2)', borderRadius:4, overflow:'hidden', position:'sticky', top:70 }}>
            <div style={{ padding:'14px 18px', borderBottom:'1px solid #1e1e2e', display:'flex', alignItems:'center', justifyContent:'space-between' }}>
              <span style={{ ...mono, fontSize:12, color:'#00e5ff', letterSpacing:2, textTransform:'uppercase' }}>Repo Detail</span>
              <button onClick={() => setSelected(null)} style={{ background:'none', border:'none', color:'#5a5a7a', cursor:'pointer', fontSize:16, lineHeight:1 }}>×</button>
            </div>

            <div style={{ padding:'18px' }}>
              {/* Repo name */}
              <div style={{ marginBottom:16 }}>
                <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, marginBottom:4 }}>REPOSITORY</div>
                <div style={{ ...mono, fontSize:17, fontWeight:700, color:'#e8e8f0', wordBreak:'break-all' }}>
                  <span style={{ color:'#5a5a7a' }}>{selected.repo.split('/')[0]}/</span>
                  <span style={{ color:'#00e5ff' }}>{selected.repo.split('/')[1]}</span>
                </div>
                <a href={`https://github.com/${selected.repo}`} target="_blank" rel="noopener noreferrer"
                  style={{ ...mono, fontSize:12, color:'#5a5a7a', textDecoration:'none', letterSpacing:1 }}>
                  ↗ github.com/{selected.repo}
                </a>
              </div>

              {/* Big score */}
              <div style={{ marginBottom:16, padding:'14px', background:'rgba(0,229,255,0.04)', borderRadius:4, border:'1px solid rgba(0,229,255,0.1)', textAlign:'center' }}>
                <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:6 }}>Originality Score</div>
                <div style={{ ...mono, fontSize:52, fontWeight:700, color: TIER_STYLE[selected.tier]?.dot, lineHeight:1 }}>
                  {selected.originality.toFixed(2)}
                </div>
                <div style={{ marginTop:8 }}><TierPill tier={selected.tier} /></div>
              </div>

              {/* Stats grid */}
              {[
                { label:'Rank',   value:`#${selected.rank} of ${enriched.length}` },
                { label:'Weight', value:(selected.weight||0).toFixed(6) },
                { label:'% of Pool', value:`${((selected.originality / stats.mean) * 100 / enriched.length).toFixed(3)}%` },
              ].map(s => (
                <div key={s.label} style={{ display:'flex', justifyContent:'space-between', alignItems:'center', padding:'8px 0', borderBottom:'1px solid #1e1e2e' }}>
                  <span style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:1, textTransform:'uppercase' }}>{s.label}</span>
                  <span style={{ ...mono, fontSize:17, fontWeight:700, color:'#e8e8f0' }}>{s.value}</span>
                </div>
              ))}

              {/* Radar */}
              {radarData.length > 0 && (
                <div style={{ marginTop:16 }}>
                  <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:2, textTransform:'uppercase', marginBottom:8 }}>Profile</div>
                  <ResponsiveContainer width="100%" height={180}>
                    <RadarChart data={radarData}>
                      <PolarGrid stroke="#2a2a3e" />
                      <PolarAngleAxis dataKey="metric" tick={{ fill:'#5a5a7a', fontSize:12, fontFamily:"'Space Mono'" }} />
                      <Radar name={selected.name} dataKey="value" stroke={TIER_STYLE[selected.tier]?.dot||'#00e5ff'} fill={TIER_STYLE[selected.tier]?.dot||'#00e5ff'} fillOpacity={0.15} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              )}

              {/* Interpretation */}
              <div style={{ marginTop:14, padding:'10px 12px', background:'rgba(255,255,255,0.02)', borderRadius:3, border:'1px solid #1e1e2e' }}>
                <div style={{ ...mono, fontSize:12, color:'#5a5a7a', letterSpacing:1, textTransform:'uppercase', marginBottom:6 }}>Interpretation</div>
                <div style={{ ...sans, fontSize:14, color:'#9a9ab0', lineHeight:1.7 }}>
                  {selected.originality >= 0.70
                    ? `${selected.name} is highly original — primary value lies in its own codebase. Dependencies are generic utilities.`
                    : selected.originality >= 0.55
                    ? `${selected.name} does substantial original work while meaningfully relying on key dependencies.`
                    : selected.originality >= 0.42
                    ? `${selected.name} balances original work and dependency usage roughly equally.`
                    : `${selected.name} derives significant value from its dependencies — may be a fork, wrapper, or adapter layer.`}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}