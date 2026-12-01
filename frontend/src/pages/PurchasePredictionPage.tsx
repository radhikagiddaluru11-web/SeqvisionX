import React, { useState } from 'react';
import { BrainCircuit, Plus, Sparkles, Trash2 } from 'lucide-react';
import { GlassCard } from '../components/GlassCard';
import { seqVisionApi } from '../services/api';
import type { ClickEvent, ModelKey, PredictResponse, SampleSequence } from '../types/api';

interface Props {
  sampleSequences: SampleSequence[];
  activeEvents: ClickEvent[];
  activeSessionId: string;
  onUpdateEvents: (events: ClickEvent[], sessionId: string) => void;
  onOpenExplain: (modelName: 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt') => void;
}

const MODEL_OPTIONS: Array<{ value: ModelKey; label: string }> = [
  { value: 'easp_net', label: 'EASP-Net (Proposed Hybrid)' },
  { value: 'lightgbm', label: 'LightGBM (Top GBDT Baseline)' },
  { value: 'xgboost', label: 'XGBoost' },
  { value: 'seqdt', label: 'SeqDT (Proposed Sequence Tree)' },
  { value: 'gru', label: 'GRU Sequence Model' },
  { value: 'lstm', label: 'LSTM Sequence Model' },
  { value: 'transformer', label: 'Transformer Encoder' },
  { value: 'random_forest', label: 'Random Forest' },
  { value: 'decision_tree', label: 'Decision Tree' },
  { value: 'logistic_regression', label: 'Logistic Regression' },
];

export const PurchasePredictionPage: React.FC<Props> = ({
  sampleSequences,
  activeEvents,
  activeSessionId,
  onUpdateEvents,
  onOpenExplain,
}) => {
  const [modelName, setModelName] = useState<ModelKey>('easp_net');
  const [stageLabel, setStageLabel] = useState('observed_prefix');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const runPredict = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await seqVisionApi.predict({
        session_id: activeSessionId,
        model_name: modelName,
        events: activeEvents,
        completion_stage_label: stageLabel,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const addEvent = (etype: 'view' | 'cart') => {
    const last = activeEvents[activeEvents.length - 1];
    const lastTs = last ? new Date(last.event_time.replace(' UTC', 'Z')).getTime() : Date.now();
    const nextTs = new Date(lastTs + 35_000).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    onUpdateEvents(
      [
        ...activeEvents,
        {
          event_time: nextTs,
          event_type: etype,
          product_id: last ? last.product_id : 1004237,
          category_id: last ? last.category_id : 2053013555631,
          category_code: last ? last.category_code : 'electronics.smartphone',
          brand: last ? last.brand : 'apple',
          price: last ? last.price : 799.0,
        },
      ],
      activeSessionId,
    );
  };

  const removeEvent = (idx: number) => {
    if (activeEvents.length <= 1) return;
    onUpdateEvents(
      activeEvents.filter((_, i) => i !== idx),
      activeSessionId,
    );
  };

  const explainableModel: 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt' =
    modelName === 'lightgbm' || modelName === 'xgboost' || modelName === 'seqdt' ? modelName : 'easp_net';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Purchase Prediction</h1>
        <p className="text-xs text-slate-400">
          Select a real REES46 test sequence or customize events to execute live backend inference across trained checkpoints.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <GlassCard className="space-y-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-white">Input Behavioural Sequence ({activeEvents.length} events)</h2>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => addEvent('view')}
                className="inline-flex items-center gap-1 rounded-lg border border-blue-400/30 bg-blue-500/15 px-2.5 py-1.5 text-xs font-semibold text-blue-200 hover:bg-blue-500/25"
              >
                <Plus className="h-3.5 w-3.5" /> Add View
              </button>
              <button
                type="button"
                onClick={() => addEvent('cart')}
                className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/30 bg-emerald-500/15 px-2.5 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25"
              >
                <Plus className="h-3.5 w-3.5" /> Add Cart
              </button>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Load Real `test_clean` Sequence</label>
              <select
                value={sampleSequences.some((s) => s.session_id === activeSessionId) ? activeSessionId : ''}
                onChange={(e) => {
                  const found = sampleSequences.find((s) => s.session_id === e.target.value);
                  if (found) onUpdateEvents(found.events, found.session_id);
                }}
                className="w-full rounded-xl border border-white/15 bg-[#0b1020] px-3 py-2 text-xs text-slate-100"
              >
                <option value="">Custom sequence ({activeSessionId})</option>
                {sampleSequences.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    Session {s.session_id} ({s.events.length} events, outcome={s.true_future_outcome})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Select Trained Model</label>
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value as ModelKey)}
                className="w-full rounded-xl border border-white/15 bg-[#0b1020] px-3 py-2 text-xs text-slate-100"
              >
                {MODEL_OPTIONS.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
            {activeEvents.map((ev, idx) => (
              <div
                key={`${ev.event_time}-${idx}`}
                className="flex items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2.5">
                  <span className="font-mono-num text-slate-500">#{idx + 1}</span>
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                      ev.event_type === 'cart' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-blue-500/20 text-blue-300'
                    }`}
                  >
                    {ev.event_type}
                  </span>
                  <span className="text-slate-200">{ev.category_code}</span>
                  <span className="text-slate-400">({ev.brand})</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="font-mono-num text-slate-300">${ev.price.toFixed(2)}</span>
                  <button
                    type="button"
                    aria-label="Remove event"
                    onClick={() => removeEvent(idx)}
                    className="text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <input
              type="text"
              value={stageLabel}
              onChange={(e) => setStageLabel(e.target.value)}
              placeholder="Checkpoint label (e.g. 60%)"
              className="rounded-xl border border-white/15 bg-[#0b1020] px-3 py-2 text-xs text-slate-200"
            />
            <button
              type="button"
              onClick={() => void runPredict()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-600 px-5 py-2.5 text-xs font-semibold text-white shadow-lg shadow-cyan-500/25 hover:brightness-110 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {loading ? 'Running Inference...' : 'Predict Purchase Intent'}
            </button>
          </div>
          {error && <p className="text-xs text-rose-400">{error}</p>}
        </GlassCard>

        {/* Prediction Output Card */}
        <GlassCard className="flex flex-col justify-between lg:col-span-5">
          {!result ? (
            <div className="flex h-full flex-col items-center justify-center py-12 text-center text-slate-400">
              <Sparkles className="mb-3 h-8 w-8 text-cyan-400/60" />
              <p className="text-sm font-medium text-slate-200">Ready for Real Model Inference</p>
              <p className="mt-1 max-w-xs text-xs text-slate-400">
                Click &ldquo;Predict Purchase Intent&rdquo; to score this sequence via the FastAPI checkpoint service.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold tracking-wider text-cyan-300 uppercase">
                  Model Prediction Output
                </span>
                <span className="rounded-full bg-white/5 px-2.5 py-0.5 font-mono text-[10px] text-slate-300">
                  {result.model_used}
                </span>
              </div>

              <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-5 text-center">
                <div className="text-xs text-slate-400">Estimated Purchase Probability (Not Certainty)</div>
                <div className="mt-1 font-mono-num text-5xl font-extrabold text-cyan-300">
                  {(result.predicted_probability * 100).toFixed(1)}%
                </div>
                <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-blue-500 via-cyan-400 to-emerald-400 transition-all"
                    style={{ width: `${Math.min(100, result.predicted_probability * 100)}%` }}
                  />
                </div>
                <div className="mt-2 flex justify-between text-[11px] text-slate-400">
                  <span>0%</span>
                  <span>Val F1 Threshold: {(result.decision_threshold * 100).toFixed(1)}%</span>
                  <span>100%</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
                  <div className="text-slate-400">Category</div>
                  <div className="mt-1 font-semibold text-white">{result.prediction_category}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
                  <div className="text-slate-400">Confidence Margin</div>
                  <div className="mt-1 font-semibold text-white">{result.prediction_confidence}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
                  <div className="text-slate-400">Prefix Length / Stage</div>
                  <div className="mt-1 font-mono-num text-white">
                    {result.prefix_length} ({result.completion_stage_label})
                  </div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
                  <div className="text-slate-400">Horizon</div>
                  <div className="mt-1 font-mono-num text-white">24h ({result.prediction_horizon_seconds}s)</div>
                </div>
              </div>

              <button
                type="button"
                onClick={() => onOpenExplain(explainableModel)}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-violet-400/35 bg-violet-500/15 py-2.5 text-xs font-semibold text-violet-200 hover:bg-violet-500/25"
              >
                <BrainCircuit className="h-4 w-4" /> Explain This Prediction (SHAP &amp; Sequence XAI)
              </button>
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
};
