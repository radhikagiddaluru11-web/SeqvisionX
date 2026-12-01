import React, { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Clock, Layers } from 'lucide-react';
import { GlassCard } from '../components/GlassCard';
import { seqVisionApi } from '../services/api';
import type { PredictResponse, SampleSequence } from '../types/api';

interface Props {
  sampleSequences: SampleSequence[];
  selectedSequence: SampleSequence | null;
  onSelectSequence: (seq: SampleSequence) => void;
  onSendToPredict: (seq: SampleSequence) => void;
}

export const SequenceAnalysisPage: React.FC<Props> = ({
  sampleSequences,
  selectedSequence,
  onSelectSequence,
  onSendToPredict,
}) => {
  const active = selectedSequence || sampleSequences[0] || null;
  const [ratio, setRatio] = useState<number>(0.6);
  const [checkpointPred, setCheckpointPred] = useState<PredictResponse | null>(null);
  const [loadingPred, setLoadingPred] = useState(false);

  const slicedEvents = useMemo(() => {
    if (!active) return [];
    const prefixLen = Math.max(1, Math.floor(ratio * active.events.length));
    return active.events.slice(0, prefixLen);
  }, [active, ratio]);

  useEffect(() => {
    if (!active || slicedEvents.length === 0) return;
    let cancelled = false;
    seqVisionApi
      .predict({
        session_id: active.session_id,
        model_name: 'easp_net',
        events: slicedEvents,
        completion_stage_label: `${Math.round(ratio * 100)}%`,
      })
      .then((res) => {
        if (!cancelled) setCheckpointPred(res);
      })
      .catch(() => {
        if (!cancelled) setCheckpointPred(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingPred(false);
      });
    return () => {
      cancelled = true;
    };
  }, [active, ratio, slicedEvents]);

  if (!active) {
    return (
      <GlassCard>
        <p className="text-sm text-slate-400">No sample sequences loaded yet.</p>
      </GlassCard>
    );
  }

  const viewsCount = slicedEvents.filter((e) => e.event_type === 'view').length;
  const cartsCount = slicedEvents.filter((e) => e.event_type === 'cart').length;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Sequence Analysis</h1>
          <p className="text-xs text-slate-400">
            Inspect chronological customer clickstreams, inter-event intervals, and partial prefix checkpoints (20%–80%).
          </p>
        </div>
        <select
          value={active.session_id}
          onChange={(e) => {
            const found = sampleSequences.find((s) => s.session_id === e.target.value);
            if (found) onSelectSequence(found);
          }}
          className="rounded-xl border border-white/15 bg-[#0b1020] px-3.5 py-2 text-xs text-slate-100"
        >
          {sampleSequences.map((s) => (
            <option key={s.session_id} value={s.session_id}>
              Session {s.session_id} (len={s.pre_purchase_len}, {s.true_future_outcome ? 'Purchased' : 'No Purchase'})
            </option>
          ))}
        </select>
      </div>

      {/* Checkpoint Selector */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-white">Early Prefix Completion Checkpoint</h2>
            <p className="text-xs text-slate-400">
              Showing <span className="font-mono-num text-cyan-300">{slicedEvents.length}</span> of{' '}
              <span className="font-mono-num text-white">{active.events.length}</span> pre-purchase events (
              {Math.round(ratio * 100)}%)
            </p>
          </div>
          <div className="flex gap-2">
            {[0.2, 0.4, 0.6, 0.8].map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRatio(r)}
                className={`rounded-xl px-3.5 py-1.5 font-mono-num text-xs font-semibold transition ${
                  ratio === r
                    ? 'bg-cyan-500 text-slate-950 shadow-lg shadow-cyan-500/25'
                    : 'border border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
                }`}
              >
                {Math.round(r * 100)}%
              </button>
            ))}
          </div>
        </div>

        {/* Journey Strip */}
        <div className="mt-5 flex flex-wrap items-center gap-2">
          {slicedEvents.map((ev, i) => (
            <React.Fragment key={`${ev.event_time}-${i}`}>
              <div className="rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                      ev.event_type === 'cart' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-blue-500/20 text-blue-300'
                    }`}
                  >
                    {ev.event_type}
                  </span>
                  <span className="font-mono-num text-[11px] text-slate-300">${ev.price.toFixed(2)}</span>
                </div>
                <div className="mt-1 text-[10px] text-slate-400">{ev.category_code}</div>
                <div className="mt-0.5 flex items-center gap-1 text-[10px] text-slate-500">
                  <Clock className="h-3 w-3" /> +{ev.inter_event_sec ?? 0}s
                </div>
              </div>
              {i < slicedEvents.length - 1 && <ArrowRight className="h-3.5 w-3.5 text-slate-500" />}
            </React.Fragment>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-white/10 pt-4">
          <div className="flex flex-wrap gap-6 text-xs">
            <div>
              Observed Views: <span className="font-mono-num font-bold text-white">{viewsCount}</span>
            </div>
            <div>
              Observed Carts: <span className="font-mono-num font-bold text-emerald-300">{cartsCount}</span>
            </div>
            <div>
              Live EASP-Net Prob:{' '}
              <span className="font-mono-num font-bold text-cyan-300">
                {loadingPred ? '...' : checkpointPred ? `${(checkpointPred.predicted_probability * 100).toFixed(1)}%` : 'N/A'}
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onSendToPredict(active)}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 px-4 py-2 text-xs font-semibold text-white"
          >
            <Layers className="h-3.5 w-3.5" /> Inspect in Predictor &amp; XAI
          </button>
        </div>
      </GlassCard>
    </div>
  );
};
