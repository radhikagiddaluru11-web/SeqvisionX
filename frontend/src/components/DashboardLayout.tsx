import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  BrainCircuit,
  Database,
  GitBranch,
  Home,
  LayoutDashboard,
  Menu,
  Sparkles,
  X,
} from 'lucide-react';
import type { HealthResponse, PageId } from '../types/api';

interface DashboardLayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'landing', label: 'Showcase', icon: Home },
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset Explorer', icon: Database },
  { id: 'sequence', label: 'Sequence Analysis', icon: GitBranch },
  { id: 'predict', label: 'Purchase Prediction', icon: Sparkles },
  { id: 'explain', label: 'Explainable AI', icon: BrainCircuit },
  { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { id: 'methodology', label: 'Research & Methods', icon: BookOpen },
];

export const DashboardLayout: React.FC<DashboardLayoutProps> = ({
  activePage,
  onNavigate,
  health,
  children,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleSelect = (id: PageId) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  return (
    <div className="flex min-h-screen text-slate-100">
      {/* Desktop Frosted Sidebar */}
      <aside className="glass-panel sticky top-0 hidden h-screen w-64 shrink-0 flex-col justify-between rounded-none border-y-0 border-l-0 p-4 lg:flex">
        <div>
          <button
            type="button"
            onClick={() => handleSelect('landing')}
            className="mb-7 flex w-full items-center gap-3 rounded-xl px-2 py-1.5 text-left transition hover:bg-white/5"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 via-blue-500 to-violet-600 shadow-lg shadow-cyan-500/25">
              <Activity className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-wider text-white">SEQVISIONX</div>
              <div className="text-[10px] font-medium text-cyan-300/80">Hybrid Intent Platform</div>
            </div>
          </button>

          <nav className="space-y-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activePage === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => handleSelect(id)}
                  className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                    active
                      ? 'border border-cyan-400/25 bg-gradient-to-r from-cyan-500/20 via-blue-500/15 to-violet-500/10 text-white shadow-inner'
                      : 'border border-transparent text-slate-400 hover:bg-white/5 hover:text-slate-200'
                  }`}
                >
                  <Icon className={`h-4 w-4 ${active ? 'text-cyan-300' : 'text-slate-400'}`} />
                  {label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="glass-pill rounded-xl p-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">FastAPI Status</span>
            <span className="inline-flex items-center gap-1.5 font-semibold">
              <span className={`h-2 w-2 rounded-full ${health ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-amber-400'}`} />
              <span className={health ? 'text-emerald-300' : 'text-amber-300'}>
                {health ? 'Live' : 'Offline'}
              </span>
            </span>
          </div>
          {health && (
            <div className="mt-2 space-y-1 text-[11px] text-slate-400">
              <div className="flex justify-between">
                <span>Checkpoints</span>
                <span className="font-mono-num text-slate-200">{health.models_loaded.length}</span>
              </div>
              <div className="flex justify-between">
                <span>Causal Features</span>
                <span className="font-mono-num text-slate-200">{health.num_features}</span>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Header + Drawer */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="glass-panel sticky top-0 z-30 flex items-center justify-between rounded-none border-x-0 border-t-0 px-4 py-3 lg:hidden">
          <button type="button" onClick={() => handleSelect('landing')} className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-600">
              <Activity className="h-4 w-4 text-white" />
            </div>
            <span className="text-sm font-bold tracking-wider">SEQVISIONX</span>
          </button>
          <button
            type="button"
            aria-label="Toggle navigation"
            onClick={() => setMobileOpen((v) => !v)}
            className="rounded-lg border border-white/10 bg-white/5 p-2 text-slate-200"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </header>

        {mobileOpen && (
          <div className="glass-panel fixed inset-x-0 top-14 z-20 mx-3 rounded-2xl p-3 lg:hidden">
            <nav className="grid grid-cols-2 gap-1.5">
              {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => handleSelect(id)}
                  className={`flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-medium ${
                    activePage === id
                      ? 'bg-cyan-500/20 text-white border border-cyan-400/30'
                      : 'text-slate-300 hover:bg-white/5'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 text-cyan-300" />
                  {label}
                </button>
              ))}
            </nav>
          </div>
        )}

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">{children}</main>
      </div>
    </div>
  );
};
