import React from 'react';
import { motion } from 'framer-motion';

interface GlassCardProps {
  children: React.ReactNode;
  className?: string;
  hover?: boolean;
  delay?: number;
}

export const GlassCard: React.FC<GlassCardProps> = ({
  children,
  className = '',
  hover = false,
  delay = 0,
}) => (
  <motion.div
    initial={{ opacity: 0, y: 12 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ duration: 0.35, delay, ease: [0.22, 1, 0.36, 1] }}
    className={`glass-panel rounded-2xl p-5 ${hover ? 'glass-panel-hover' : ''} ${className}`}
  >
    {children}
  </motion.div>
);

interface StatTileProps {
  label: string;
  value: string;
  sublabel?: string;
  badge?: string;
  accent?: 'cyan' | 'violet' | 'emerald' | 'blue';
}

const ACCENT_MAP = {
  cyan: 'from-cyan-400/20 to-blue-500/10 text-cyan-300 border-cyan-400/20',
  violet: 'from-violet-400/20 to-fuchsia-500/10 text-violet-300 border-violet-400/20',
  emerald: 'from-emerald-400/20 to-teal-500/10 text-emerald-300 border-emerald-400/20',
  blue: 'from-blue-400/20 to-indigo-500/10 text-blue-300 border-blue-400/20',
};

export const StatTile: React.FC<StatTileProps> = ({
  label,
  value,
  sublabel,
  badge,
  accent = 'cyan',
}) => (
  <GlassCard hover className="relative overflow-hidden">
    <div className="flex items-start justify-between gap-2">
      <span className="text-xs font-medium tracking-wider text-slate-400 uppercase">{label}</span>
      {badge && (
        <span className={`rounded-full border bg-gradient-to-r px-2.5 py-0.5 text-[10px] font-semibold ${ACCENT_MAP[accent]}`}>
          {badge}
        </span>
      )}
    </div>
    <div className="mt-2.5 font-mono-num text-2xl font-bold tracking-tight text-white sm:text-3xl">
      {value}
    </div>
    {sublabel && <p className="mt-1.5 text-xs text-slate-400">{sublabel}</p>}
  </GlassCard>
);
