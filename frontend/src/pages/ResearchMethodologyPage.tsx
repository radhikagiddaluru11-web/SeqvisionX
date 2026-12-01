import React from 'react';
import { BookOpen, Layers, ShieldAlert, ShieldCheck } from 'lucide-react';
import { GlassCard } from '../components/GlassCard';

export const ResearchMethodologyPage: React.FC = () => (
  <div className="space-y-6">
    <div>
      <h1 className="text-2xl font-bold text-white">Research &amp; Methodology</h1>
      <p className="text-xs text-slate-400">
        Formal problem statement, anti-leakage protocol, proposed SeqDT &amp; EASP-Net hypotheses, and documented limitations.
      </p>
    </div>

    <div className="grid gap-6 lg:grid-cols-2">
      <GlassCard className="space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
          <BookOpen className="h-4 w-4 text-cyan-300" /> Research Objective &amp; Problem Formulation
        </h2>
        <p className="text-xs leading-relaxed text-slate-300">
          Given an observed chronological pre-purchase clickstream prefix S<sub>1:k</sub> ending at cutoff timestamp t<sub>k</sub>,
          SeqVisionX predicts whether the session completes a purchase within a 24-hour prediction horizon H = 86,400s.
          Evaluation is performed across 20%, 40%, 60%, and 80% completion checkpoints over sessions with pre-purchase length L<sub>pre</sub> ≥ 5.
        </p>
      </GlassCard>

      <GlassCard className="space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
          <ShieldCheck className="h-4 w-4 text-emerald-300" /> Four-Barrier Anti-Leakage Protocol
        </h2>
        <ul className="list-disc space-y-1.5 pl-4 text-xs text-slate-300">
          <li><strong>Pre-purchase truncation:</strong> Positive sessions are cut strictly before the first purchase position; zero purchase tokens ever enter inputs.</li>
          <li><strong>30-minute re-sessionization:</strong> Splits 401,299 reused multi-day UUIDs (up to 60.7 days) into coherent 30-min inactivity sessions.</li>
          <li><strong>Chronological + customer-disjoint splits:</strong> Train (Oct 1–24), Val (Oct 25–31), Clean Test (Nov 1–30) with zero user overlap.</li>
          <li><strong>Causal feature exclusion:</strong> Excludes <code>completion_ratio</code> from features so models cannot infer unknown future length k / p.</li>
        </ul>
      </GlassCard>

      <GlassCard className="space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
          <Layers className="h-4 w-4 text-violet-300" /> Proposed Architectures (Hypotheses Tested)
        </h2>
        <div className="space-y-2 text-xs text-slate-300">
          <p>
            <strong>SeqDT:</strong> Prefix-length-balanced CART tree induced over exponential time-decay accumulators (60s/300s/1800s),
            ordered entity-matched transitions, and trajectory trends, with validation-selected pruning and exact TreeSHAP.
          </p>
          <p>
            <strong>EASP-Net:</strong> Combines a causal GRU encoder with masked temporal attention, a 62-feature behavioural MLP,
            a prefix-length-conditioned adaptive gate g(h<sub>seq</sub>, h<sub>tab</sub>, log(1+k)), and a shallow differentiable tree ensemble (M=4, D=3).
          </p>
        </div>
      </GlassCard>

      <GlassCard className="space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
          <ShieldAlert className="h-4 w-4 text-amber-300" /> Honest Limitations &amp; Open Gaps
        </h2>
        <ul className="list-disc space-y-1.5 pl-4 text-xs text-slate-300">
          <li><strong>Trade-off vs. GBDTs:</strong> While EASP-Net leads at 20% PR-AUC (0.1764), overall F1 (0.3296), and ROC-AUC (0.7131), LightGBM retains higher overall PR-AUC (0.2688) and 60–80% ranking.</li>
          <li><strong>Ablation finding:</strong> Removing the differentiable tree head (keeping GRU + Adaptive Gate + Linear head) yielded 0.2757 PR-AUC on the 80k ablation split, isolating the adaptive gate as the primary accuracy driver.</li>
          <li><strong>External dataset:</strong> Synerise RecSys Challenge 2025 files were not present locally, so cross-dataset testing remains pending until downloaded.</li>
          <li><strong>Correlation vs. causation:</strong> SHAP and perturbation attributions explain model sensitivity, not causal buyer intent.</li>
        </ul>
      </GlassCard>
    </div>
  </div>
);
