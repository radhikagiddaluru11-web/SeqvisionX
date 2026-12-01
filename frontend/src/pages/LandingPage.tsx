import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  BrainCircuit,
  Clock,
  GitBranch,
  Layers,
  ShieldCheck,
  ShoppingBag,
  Sparkles,
} from 'lucide-react';
import { GlassCard } from '../components/GlassCard';
import type { ModelMetricsResponse, PageId } from '../types/api';

interface Props {
  onNavigate: (page: PageId) => void;
  modelMetrics: ModelMetricsResponse | null;
}

const DEMO_SEQUENCE_STEPS = [
  { step: 1, type: 'VIEW', label: 'electronics.smartphone', price: '$1,081', delta: '0s' },
  { step: 2, type: 'VIEW', label: 'apple · repeat view', price: '$1,081', delta: '+42s' },
  { step: 3, type: 'CART', label: 'add-to-cart focal sku', price: '$1,081', delta: '+18s' },
  { step: 4, type: 'PREDICT', label: '24h purchase horizon', price: 'EASP-Net', delta: 'Early' },
];

export const LandingPage: React.FC<Props> = ({ onNavigate, modelMetrics }) => {
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => setActiveStep((s) => (s + 1) % DEMO_SEQUENCE_STEPS.length), 1800);
    return () => window.clearInterval(id);
  }, []);

  const easp = modelMetrics?.models.easp_net;
  const lgb = modelMetrics?.models.lightgbm;

  return (
    <div className="space-y-12 pb-12">
      {/* Full-Screen Hero */}
      <section className="relative flex min-h-[78vh] flex-col justify-center py-6">
        <div className="grid items-center gap-10 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-7">
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="glass-pill inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-medium text-cyan-300"
            >
              <Sparkles className="h-3.5 w-3.5" />
              REES46 109.95M-Event Benchmark · Leakage-Safe Early Prediction
            </motion.div>

            <motion.h1
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.08 }}
              className="text-4xl font-extrabold tracking-tight text-white sm:text-6xl"
            >
              SEQVISION<span className="bg-gradient-to-r from-cyan-400 via-blue-400 to-violet-400 bg-clip-text text-transparent">X</span>
            </motion.h1>

            <motion.p
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.14 }}
              className="text-xl font-semibold text-slate-200 sm:text-2xl"
            >
              Understand Behaviour. Predict Intent. Explain Decisions.
            </motion.p>

            <motion.p
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.2 }}
              className="max-w-2xl text-sm leading-relaxed text-slate-400 sm:text-base"
            >
              An explainable hybrid sequence classification platform evaluating 10 models—including{' '}
              <span className="text-slate-200 font-medium">EASP-Net</span> and{' '}
              <span className="text-slate-200 font-medium">SeqDT</span>—across progressive 20%, 40%, 60%, and 80%
              pre-purchase browsing prefixes on customer-disjoint REES46 clickstreams.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.26 }}
              className="flex flex-wrap gap-3 pt-2"
            >
              <button
                type="button"
                onClick={() => onNavigate('predict')}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-cyan-500/25 transition hover:brightness-110"
              >
                Launch Live Predictor
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('evaluation')}
                className="glass-pill inline-flex items-center gap-2 rounded-xl px-5 py-3 text-sm font-semibold text-slate-200 transition hover:bg-white/10"
              >
                Explore Experimental Benchmarks
              </button>
              <button
                type="button"
                onClick={() => onNavigate('explain')}
                className="glass-pill inline-flex items-center gap-2 rounded-xl px-5 py-3 text-sm font-semibold text-cyan-300 transition hover:bg-cyan-500/10"
              >
                Inspect XAI Explanations
              </button>
            </motion.div>
          </div>

          {/* Floating Animated Sequence + Prediction Preview */}
          <div className="lg:col-span-5">
            <motion.div
              animate={{ y: [0, -6, 0] }}
              transition={{ duration: 5, repeat: Infinity, ease: 'easeInOut' }}
            >
              <GlassCard className="border-cyan-400/20 p-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold tracking-wider text-cyan-300 uppercase">
                    Illustrative Journey Stream
                  </span>
                  <span className="rounded-full bg-white/5 px-2.5 py-0.5 text-[10px] text-slate-300">
                    Demo Preview
                  </span>
                </div>

                <div className="mt-5 space-y-3">
                  {DEMO_SEQUENCE_STEPS.map((item, idx) => {
                    const isActive = idx === activeStep;
                    return (
                      <div
                        key={item.step}
                        className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 transition-all duration-300 ${
                          isActive
                            ? 'border-cyan-400/45 bg-cyan-500/15 shadow-[0_0_24px_rgba(34,211,238,0.16)]'
                            : 'border-white/5 bg-white/[0.02] text-slate-400'
                        }`}
                      >
                        <div className="flex items-center gap-3">
                          <span
                            className={`rounded-lg px-2 py-0.5 font-mono text-[11px] font-bold ${
                              item.type === 'CART'
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : item.type === 'PREDICT'
                                ? 'bg-violet-500/25 text-violet-200'
                                : 'bg-blue-500/20 text-blue-300'
                            }`}
                          >
                            {item.type}
                          </span>
                          <div>
                            <div className="text-xs font-semibold text-white">{item.label}</div>
                            <div className="text-[11px] text-slate-400">{item.price}</div>
                          </div>
                        </div>
                        <span className="font-mono-num text-xs text-slate-400">{item.delta}</span>
                      </div>
                    );
                  })}
                </div>

                <div className="mt-5 grid grid-cols-2 gap-3 border-t border-white/10 pt-4">
                  <div>
                    <div className="text-[11px] text-slate-400">EASP-Net 20% PR-AUC</div>
                    <div className="font-mono-num text-lg font-bold text-cyan-300">
                      {easp ? easp.test_clean_by_completion['20%'].pr_auc.toFixed(4) : 'API Offline'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-400">LightGBM Overall PR-AUC</div>
                    <div className="font-mono-num text-lg font-bold text-violet-300">
                      {lgb ? lgb.test_clean_metrics.pr_auc.toFixed(4) : 'API Offline'}
                    </div>
                  </div>
                </div>
              </GlassCard>
            </motion.div>
          </div>
        </div>
      </section>

      {/* How It Works & Research Highlights */}
      <section className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {[
          {
            icon: ShieldCheck,
            title: 'Leakage-Safe Preprocessing',
            desc: '109.95M events re-sessionized via 30-min inactivity gap, Nov 14–16 logging outage isolated, and customer-disjoint temporal splits enforced.',
          },
          {
            icon: Clock,
            title: 'Partial Prefix Checkpoints',
            desc: 'Strictly truncates positive sessions before the first purchase timestamp and evaluates at 20%, 40%, 60%, and 80% completion.',
          },
          {
            icon: Layers,
            title: 'Hybrid EASP-Net & SeqDT',
            desc: 'Adaptive prefix-length-aware gate fuses causal GRU representations and 62 behavioural features into a shallow differentiable decision tree head.',
          },
          {
            icon: BrainCircuit,
            title: 'Audited Explainable AI',
            desc: 'Combines exact TreeSHAP, EASP-Net event attention + leave-one-out perturbation sensitivity, tree routing traces, and counterfactuals.',
          },
        ].map((card, i) => (
          <GlassCard key={card.title} hover delay={0.05 * i}>
            <card.icon className="h-6 w-6 text-cyan-300" />
            <h3 className="mt-3 text-sm font-semibold text-white">{card.title}</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{card.desc}</p>
          </GlassCard>
        ))}
      </section>

      {/* Experimental Preview Strip */}
      <GlassCard className="flex flex-col items-start justify-between gap-6 lg:flex-row lg:items-center">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300 uppercase">
            <ShoppingBag className="h-4 w-4" /> Actual Verified Test Results (`test_clean`, n=320,000)
          </div>
          <p className="text-sm text-slate-300">
            EASP-Net leads early prediction (20% PR-AUC{' '}
            <span className="font-mono-num text-cyan-300">
              {easp ? easp.test_clean_by_completion['20%'].pr_auc.toFixed(4) : '—'}
            </span>
            , overall F1{' '}
            <span className="font-mono-num text-cyan-300">{easp ? easp.test_clean_metrics.f1.toFixed(4) : '—'}</span>
            , ROC-AUC{' '}
            <span className="font-mono-num text-cyan-300">
              {easp ? easp.test_clean_metrics.roc_auc.toFixed(4) : '—'}
            </span>
            ), while LightGBM leads overall PR-AUC (
            <span className="font-mono-num text-violet-300">
              {lgb ? lgb.test_clean_metrics.pr_auc.toFixed(4) : '—'}
            </span>
            ).
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('overview')}
          className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-cyan-400/30 bg-cyan-400/10 px-4 py-2.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-400/20"
        >
          <GitBranch className="h-4 w-4" /> Open Overview Dashboard
        </button>
      </GlassCard>

      <footer className="border-t border-white/10 pt-6 text-center text-xs text-slate-500">
        SeqVisionX Research Platform · Built for Reproducible Early Purchase Prediction &amp; Explainable AI
      </footer>
    </div>
  );
};
