import React from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassCard, StatTile } from '../components/GlassCard';
import type { DatasetSummaryResponse, ModelMetricsResponse, SampleSequence } from '../types/api';

interface Props {
  datasetSummary: DatasetSummaryResponse | null;
  modelMetrics: ModelMetricsResponse | null;
  sampleSequences: SampleSequence[];
  onInspectSequence: (seq: SampleSequence) => void;
}

export const OverviewDashboardPage: React.FC<Props> = ({
  datasetSummary,
  modelMetrics,
  sampleSequences,
  onInspectSequence,
}) => {
  if (!datasetSummary || !modelMetrics) {
    return (
      <GlassCard>
        <p className="text-sm text-slate-400">
          Connect to the FastAPI backend to view real REES46 dataset statistics and experimental benchmarks.
        </p>
      </GlassCard>
    );
  }

  const cs = datasetSummary.cleaned_and_sessionized;
  const rp = datasetSummary.raw_profile;
  const easp = modelMetrics.models.easp_net;
  const lgb = modelMetrics.models.lightgbm;

  const modelBars = Object.entries(modelMetrics.models).map(([name, info]) => ({
    name: name.replace('_', ' '),
    pr_auc: Number(info.test_clean_metrics.pr_auc.toFixed(4)),
    f1: Number(info.test_clean_metrics.f1.toFixed(4)),
    roc_auc: Number(info.test_clean_metrics.roc_auc.toFixed(4)),
  }));

  const dailyChart = rp.daily_summary.map((d) => ({
    date: d.date.slice(5),
    eventsM: Number((d.total_events / 1_000_000).toFixed(2)),
    purchasesK: Number((d.purchases / 1000).toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Overview Dashboard</h1>
          <p className="text-xs text-slate-400">
            All metrics below come directly from verified Phase 1–9 REES46 experiments (`test_clean` n=320,000).
          </p>
        </div>
        <span className="rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-300">
          Source: Actual Experimental Results
        </span>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile
          label="Clean Reconstructed Sessions"
          value={cs.reconstructed_sessions.toLocaleString()}
          sublabel={`From ${rp.total_records.toLocaleString()} raw events`}
          badge="REES46"
          accent="cyan"
        />
        <StatTile
          label="Evaluated Prefix Samples"
          value={datasetSummary.sequence_benchmark.total_prefixes.toLocaleString()}
          sublabel="20% / 40% / 60% / 80% checkpoints"
          badge="Leakage-Free"
          accent="blue"
        />
        <StatTile
          label="Test Purchase Rate"
          value={`${(lgb.test_clean_metrics.positive_rate * 100).toFixed(2)}%`}
          sublabel={`Raw session rate: ${rp.session_positive_rate_pct}%`}
          badge="Imbalanced"
          accent="violet"
        />
        <StatTile
          label="Best Hybrid F1 / 20% PR-AUC"
          value={`${easp.test_clean_metrics.f1.toFixed(4)}`}
          sublabel={`EASP-Net 20% PR-AUC: ${easp.test_clean_by_completion['20%'].pr_auc.toFixed(4)}`}
          badge="EASP-Net"
          accent="emerald"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <GlassCard>
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white">Model Performance Comparison (`test_clean`)</h2>
              <p className="text-xs text-slate-400">PR-AUC &amp; F1 across all 10 trained models</p>
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelBars} margin={{ top: 8, right: 12, left: -12, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} angle={-25} textAnchor="end" interval={0} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={[0, 0.4]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b1020',
                    border: '1px solid rgba(255,255,255,0.15)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="pr_auc" name="PR-AUC" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1-Score" fill="#a78bfa" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-white">Daily REES46 Activity &amp; Nov 15 Outage</h2>
            <p className="text-xs text-slate-400">Events (Millions) vs Purchases (Thousands) across 61 days</p>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dailyChart} margin={{ top: 8, right: 12, left: -12, bottom: 8 }}>
                <defs>
                  <linearGradient id="evGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 10 }} interval={6} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b1020',
                    border: '1px solid rgba(255,255,255,0.15)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                />
                <Area type="monotone" dataKey="eventsM" name="Events (M)" stroke="#38bdf8" fill="url(#evGrad)" />
                <Area type="monotone" dataKey="purchasesK" name="Purchases (K)" stroke="#10b981" fillOpacity={0.1} fill="#10b981" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Real Ground-Truth Test Sequences Feed */}
      <GlassCard>
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Real `test_clean` Customer Sequences</h2>
            <p className="text-xs text-slate-400">Click any sequence to inspect its trajectory &amp; run live prediction/XAI</p>
          </div>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          {sampleSequences.slice(0, 4).map((seq) => (
            <button
              key={seq.session_id}
              type="button"
              onClick={() => onInspectSequence(seq)}
              className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] p-3.5 text-left transition hover:border-cyan-400/40 hover:bg-cyan-500/10"
            >
              <div>
                <div className="font-mono text-xs font-semibold text-white">Session {seq.session_id}</div>
                <div className="mt-1 text-xs text-slate-400">
                  {seq.pre_purchase_len} pre-purchase events ·{' '}
                  {seq.events.slice(0, 4).map((e) => e.event_type.toUpperCase()).join(' → ')}
                  {seq.events.length > 4 ? ' → …' : ''}
                </div>
              </div>
              <span
                className={`rounded-full px-2.5 py-1 text-[10px] font-semibold ${
                  seq.true_future_outcome === 1
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-slate-700/60 text-slate-300'
                }`}
              >
                {seq.true_future_outcome === 1 ? 'Purchased' : 'No Purchase'}
              </span>
            </button>
          ))}
        </div>
      </GlassCard>
    </div>
  );
};
