import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassCard } from '../components/GlassCard';
import type { ModelKey, ModelMetricsResponse } from '../types/api';

interface Props {
  modelMetrics: ModelMetricsResponse | null;
}

const ORDERED_MODELS: ModelKey[] = [
  'logistic_regression',
  'decision_tree',
  'random_forest',
  'xgboost',
  'lightgbm',
  'seqdt',
  'gru',
  'lstm',
  'transformer',
  'easp_net',
];

export const ModelEvaluationPage: React.FC<Props> = ({ modelMetrics }) => {
  const [cmModel, setCmModel] = useState<ModelKey>('easp_net');

  if (!modelMetrics) {
    return (
      <GlassCard>
        <p className="text-sm text-slate-400">Backend offline — experimental evaluation metrics unavailable.</p>
      </GlassCard>
    );
  }

  const stages = ['20%', '40%', '60%', '80%'] as const;
  const earlyChartData = stages.map((stg) => ({
    stage: stg,
    easp_net: modelMetrics.models.easp_net.test_clean_by_completion[stg].pr_auc,
    lightgbm: modelMetrics.models.lightgbm.test_clean_by_completion[stg].pr_auc,
    xgboost: modelMetrics.models.xgboost.test_clean_by_completion[stg].pr_auc,
    transformer: modelMetrics.models.transformer.test_clean_by_completion[stg].pr_auc,
    gru: modelMetrics.models.gru.test_clean_by_completion[stg].pr_auc,
    seqdt: modelMetrics.models.seqdt.test_clean_by_completion[stg].pr_auc,
  }));

  const ablationData = Object.entries(modelMetrics.ablation_and_robustness.easp_net_ablations).map(([name, m]) => ({
    name: name.replace('ablate_', '').replace('variant_', ''),
    pr_auc: m.pr_auc,
    f1: m.f1,
  }));

  const cm = modelMetrics.models[cmModel].test_clean_metrics;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Model Evaluation &amp; Validation</h1>
        <p className="text-xs text-slate-400">
          Verified experimental metrics on customer-disjoint <code className="text-cyan-300">{modelMetrics.evaluation_split}</code>.
        </p>
      </div>

      {/* Master 10-Model Table */}
      <GlassCard className="overflow-x-auto">
        <h2 className="mb-3 text-sm font-semibold text-white">Master 10-Model Benchmark</h2>
        <table className="w-full min-w-[780px] text-left text-xs">
          <thead>
            <tr className="border-b border-white/10 text-slate-400">
              <th className="py-2 pr-3">Model</th>
              <th className="py-2 px-2 text-right">PR-AUC</th>
              <th className="py-2 px-2 text-right">ROC-AUC</th>
              <th className="py-2 px-2 text-right">F1</th>
              <th className="py-2 px-2 text-right">Precision</th>
              <th className="py-2 px-2 text-right">Recall</th>
              <th className="py-2 px-2 text-right">Accuracy</th>
              <th className="py-2 px-2 text-right">20% PR-AUC</th>
              <th className="py-2 pl-2 text-right">Inf (ms/1k)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5 font-mono-num">
            {ORDERED_MODELS.map((mkey) => {
              const entry = modelMetrics.models[mkey];
              const m = entry.test_clean_metrics;
              const p20 = entry.test_clean_by_completion['20%'].pr_auc;
              const highlight = mkey === 'easp_net' || mkey === 'lightgbm';
              return (
                <tr key={mkey} className={highlight ? 'bg-cyan-500/5 text-white' : 'text-slate-300'}>
                  <td className="py-2.5 pr-3 font-sans font-semibold">{mkey}</td>
                  <td className="py-2.5 px-2 text-right font-bold text-cyan-300">{m.pr_auc.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right">{m.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right font-bold text-violet-300">{m.f1.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right">{m.precision.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right">{m.recall.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right">{m.accuracy.toFixed(4)}</td>
                  <td className="py-2.5 px-2 text-right text-emerald-300">{p20.toFixed(4)}</td>
                  <td className="py-2.5 pl-2 text-right">{entry.inference_ms_per_1k_prefixes.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </GlassCard>

      <div className="grid gap-6 lg:grid-cols-2">
        <GlassCard>
          <h2 className="mb-1 text-sm font-semibold text-white">Early Prediction PR-AUC Across Checkpoints (20%–80%)</h2>
          <p className="mb-3 text-xs text-slate-400">EASP-Net leads at 20% early completion (0.1764); LightGBM leads at 60–80%.</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={earlyChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="stage" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={[0.14, 0.36]} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line type="monotone" dataKey="easp_net" name="EASP-Net" stroke="#10b981" strokeWidth={2.5} />
                <Line type="monotone" dataKey="lightgbm" name="LightGBM" stroke="#38bdf8" strokeWidth={2.2} />
                <Line type="monotone" dataKey="transformer" name="Transformer" stroke="#f59e0b" strokeWidth={1.8} />
                <Line type="monotone" dataKey="gru" name="GRU" stroke="#a78bfa" strokeWidth={1.8} />
                <Line type="monotone" dataKey="seqdt" name="SeqDT" stroke="#ec4899" strokeWidth={1.6} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="mb-1 text-sm font-semibold text-white">EASP-Net Architectural Ablation Study</h2>
          <p className="mb-3 text-xs text-slate-400">Controlled 120k train / 80k test ablation isolating each component.</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationData} margin={{ bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} angle={-20} textAnchor="end" interval={0} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }} />
                <Bar dataKey="pr_auc" name="PR-AUC" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1-Score" fill="#a78bfa" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Confusion Matrix & Significance */}
      <div className="grid gap-6 lg:grid-cols-2">
        <GlassCard>
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Confusion Matrix (`test_clean`)</h2>
            <select
              value={cmModel}
              onChange={(e) => setCmModel(e.target.value as ModelKey)}
              className="rounded-lg border border-white/15 bg-[#0b1020] px-3 py-1.5 text-xs text-slate-100"
            >
              {ORDERED_MODELS.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>
          <div className="grid grid-cols-2 gap-3 font-mono-num text-center">
            <div className="rounded-xl border border-white/10 bg-emerald-500/10 p-4">
              <div className="text-[11px] text-slate-400">True Negative (TN)</div>
              <div className="mt-1 text-2xl font-bold text-emerald-300">{cm.tn.toLocaleString()}</div>
            </div>
            <div className="rounded-xl border border-white/10 bg-amber-500/10 p-4">
              <div className="text-[11px] text-slate-400">False Positive (FP)</div>
              <div className="mt-1 text-2xl font-bold text-amber-300">{cm.fp.toLocaleString()}</div>
            </div>
            <div className="rounded-xl border border-white/10 bg-rose-500/10 p-4">
              <div className="text-[11px] text-slate-400">False Negative (FN)</div>
              <div className="mt-1 text-2xl font-bold text-rose-300">{cm.fn.toLocaleString()}</div>
            </div>
            <div className="rounded-xl border border-white/10 bg-cyan-500/15 p-4">
              <div className="text-[11px] text-slate-400">True Positive (TP)</div>
              <div className="mt-1 text-2xl font-bold text-cyan-300">{cm.tp.toLocaleString()}</div>
            </div>
          </div>
        </GlassCard>

        <GlassCard>
          <h2 className="mb-3 text-sm font-semibold text-white">Cross-Dataset &amp; Significance Summary</h2>
          <div className="mb-3 rounded-xl border border-amber-400/25 bg-amber-950/20 p-3 text-xs text-amber-200">
            <strong>Synerise RecSys 2025 Status:</strong> {modelMetrics.cross_dataset.synerise_cross_dataset.status} (schema adapter implemented &amp; unit-tested; files absent locally).
          </div>
          <div className="space-y-2 text-xs">
            {Object.entries(modelMetrics.statistical_significance.paired_significance).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between rounded-lg border border-white/5 bg-white/[0.02] px-3 py-2">
                <span className="font-mono text-[11px] text-slate-300">{k}</span>
                <span className="font-mono-num text-cyan-300">
                  ΔPR-AUC {v.delta_pr_auc_mean >= 0 ? '+' : ''}{v.delta_pr_auc_mean.toFixed(5)} (p={v.delta_pr_auc_p})
                </span>
              </div>
            ))}
          </div>
        </GlassCard>
      </div>
    </div>
  );
};
