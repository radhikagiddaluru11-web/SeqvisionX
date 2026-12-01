import React, { useCallback, useEffect, useState } from 'react';
import { AlertCircle, BrainCircuit, Sparkles } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { GlassCard } from '../components/GlassCard';
import { seqVisionApi } from '../services/api';
import type { ClickEvent, ExplainResponse, ModelMetricsResponse } from '../types/api';

interface Props {
  activeEvents: ClickEvent[];
  activeSessionId: string;
  initialModel: 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt';
  modelMetrics: ModelMetricsResponse | null;
}

export const ExplainableAIPage: React.FC<Props> = ({
  activeEvents,
  activeSessionId,
  initialModel,
  modelMetrics,
}) => {
  const [modelOverride, setModelOverride] = useState<'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt' | null>(null);
  const modelName = modelOverride ?? initialModel;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);

  const fetchExplanation = useCallback(
    async (selected: 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt') => {
      if (!activeEvents.length) return;
      setLoading(true);
      setError(null);
      try {
        const res = await seqVisionApi.explain({
          session_id: activeSessionId,
          model_name: selected,
          events: activeEvents,
          include_counterfactual: true,
        });
        setExplanation(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Explanation request failed');
      } finally {
        setLoading(false);
      }
    },
    [activeEvents, activeSessionId],
  );

  useEffect(() => {
    if (!activeEvents.length) return;
    let cancelled = false;
    seqVisionApi
      .explain({
        session_id: activeSessionId,
        model_name: modelName,
        events: activeEvents,
        include_counterfactual: true,
      })
      .then((res) => {
        if (!cancelled) {
          setError(null);
          setExplanation(res);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Explanation request failed');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeEvents, activeSessionId, modelName]);

  const globalTop = modelMetrics?.explainability.global_shap_lightgbm_top20.slice(0, 12) || [];

  const localBars = explanation
    ? explanation.top_influential_features.map((f) => ({
        name: f.feature,
        contribution: f.contribution,
        value: f.value,
      }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Explainable AI (XAI)</h1>
          <p className="text-xs text-slate-400">
            Live backend-derived TreeSHAP, gradient attributions, event attention &amp; perturbation sensitivity, tree paths, and verified counterfactuals.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={modelName}
            onChange={(e) => setModelOverride(e.target.value as 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt')}
            className="rounded-xl border border-white/15 bg-[#0b1020] px-3.5 py-2 text-xs text-slate-100"
          >
            <option value="easp_net">EASP-Net (Attention + Perturbation + Gate + Tree)</option>
            <option value="lightgbm">LightGBM (Exact TreeSHAP)</option>
            <option value="xgboost">XGBoost (Exact TreeSHAP)</option>
            <option value="seqdt">SeqDT (TreeSHAP + Single-Path Rule)</option>
          </select>
          <button
            type="button"
            onClick={() => void fetchExplanation(modelName)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500/20 px-3.5 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/30"
          >
            <BrainCircuit className="h-3.5 w-3.5" /> {loading ? 'Computing...' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && (
        <GlassCard className="border-rose-500/30 bg-rose-950/20 text-xs text-rose-200">{error}</GlassCard>
      )}

      {explanation && (
        <>
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Local Feature Contributions */}
            <GlassCard>
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-white">Local Feature Contributions ({explanation.model_used})</h2>
                  <p className="text-xs text-slate-400">
                    Probability: <span className="font-mono-num text-cyan-300">{(explanation.predicted_probability * 100).toFixed(1)}%</span> ·{' '}
                    {explanation.prediction_category}
                  </p>
                </div>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={localBars} layout="vertical" margin={{ left: 45, right: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis type="category" dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 10 }} width={145} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }}
                    />
                    <Bar dataKey="contribution" name="Contribution">
                      {localBars.map((entry, idx) => (
                        <Cell key={idx} fill={entry.contribution >= 0 ? '#10b981' : '#f43f5e'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            {/* Event-Level Attributions (EASP-Net) or Global SHAP */}
            <GlassCard>
              <h2 className="mb-1 text-sm font-semibold text-white">
                {explanation.model_used === 'easp_net'
                  ? 'Event-Level Attention vs. Perturbation Sensitivity'
                  : 'Event Timeline & Global TreeSHAP Ranking'}
              </h2>
              <p className="mb-3 text-xs text-slate-400">
                {explanation.model_used === 'easp_net'
                  ? 'Compares α_t attention weights against leave-one-event-out ΔP(purchase).'
                  : 'Top global drivers across 2,000 stratified test_clean prefixes.'}
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  {explanation.model_used === 'easp_net' ? (
                    <BarChart
                      data={explanation.event_contributions.map((e) => ({
                        step: `${e.step}:${e.event_type}`,
                        attn: e.attention_weight ?? 0,
                        delta: e.perturbation_delta_prob ?? 0,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="step" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                      <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }}
                      />
                      <Bar dataKey="attn" name="Attention α_t" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="delta" name="Leave-One-Out ΔP" fill="#10b981" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  ) : (
                    <BarChart data={globalTop} layout="vertical" margin={{ left: 45, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <YAxis type="category" dataKey="feature" tick={{ fill: '#cbd5e1', fontSize: 10 }} width={145} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }}
                      />
                      <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#a78bfa" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  )}
                </ResponsiveContainer>
              </div>
            </GlassCard>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            {/* Adaptive Gate & Tree Path */}
            <GlassCard className="space-y-3">
              <h2 className="text-sm font-semibold text-white">Model Internal Reasoning Trace</h2>
              {explanation.adaptive_gate_weights && (
                <div className="rounded-xl border border-cyan-400/20 bg-cyan-500/10 p-3 text-xs">
                  <div className="font-semibold text-cyan-200">EASP-Net Adaptive Fusion Gate</div>
                  <div className="mt-1 flex justify-between text-slate-300">
                    <span>Sequence Branch Weight (g): <strong className="font-mono-num">{explanation.adaptive_gate_weights.sequence_branch}</strong></span>
                    <span>Summary Branch Weight (1-g): <strong className="font-mono-num">{explanation.adaptive_gate_weights.behavioural_summary_branch}</strong></span>
                  </div>
                </div>
              )}
              {explanation.tree_decision_path && (
                <div className="space-y-1.5 text-xs">
                  <div className="font-semibold text-slate-300">Decision-Tree Routing Trace</div>
                  <div className="max-h-44 space-y-1 overflow-y-auto pr-1">
                    {explanation.tree_decision_path.map((step, i) => (
                      <div key={i} className="rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 font-mono text-[11px] text-slate-300">
                        {JSON.stringify(step)}
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {!explanation.tree_decision_path && !explanation.adaptive_gate_weights && (
                <p className="text-xs text-slate-400">
                  Exact TreeSHAP attributions computed over ensemble trees without path approximation.
                </p>
              )}
            </GlassCard>

            {/* Counterfactual + Limitation */}
            <GlassCard className="space-y-3">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Sparkles className="h-4 w-4 text-emerald-300" /> Model-Verified Counterfactual
              </h2>
              {explanation.counterfactual ? (
                <div className="rounded-xl border border-emerald-400/25 bg-emerald-950/20 p-3.5 text-xs text-slate-200">
                  <div>
                    Original P = <span className="font-mono-num">{(explanation.counterfactual.original_probability * 100).toFixed(1)}%</span> →
                    Counterfactual P = <span className="font-mono-num font-bold text-emerald-300">{(explanation.counterfactual.counterfactual_probability * 100).toFixed(1)}%</span>
                    {' '}(Crosses threshold: {String(explanation.counterfactual.crosses_threshold)})
                  </div>
                  <ul className="mt-2 list-disc pl-4 text-slate-300">
                    {explanation.counterfactual.proposed_behavioural_changes.map((c, idx) => (
                      <li key={idx}>{c}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="text-xs text-slate-400">
                  Sequence already exceeds the decision threshold or counterfactual perturbation was not required.
                </p>
              )}

              <div className="flex items-start gap-2 rounded-xl border border-amber-400/25 bg-amber-950/20 p-3 text-xs text-amber-200/90">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <span>{explanation.limitations}</span>
              </div>
            </GlassCard>
          </div>
        </>
      )}
    </div>
  );
};
