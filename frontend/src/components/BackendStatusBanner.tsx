import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface Props {
  error: string | null;
  loading: boolean;
  onRetry: () => void;
}

export const BackendStatusBanner: React.FC<Props> = ({ error, loading, onRetry }) => {
  if (!error) return null;
  return (
    <div className="glass-panel mb-6 flex flex-col items-start justify-between gap-4 rounded-2xl border-amber-500/30 bg-amber-950/20 p-4 sm:flex-row sm:items-center">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
        <div>
          <p className="text-sm font-semibold text-amber-200">
            FastAPI Backend Unavailable — Live Experimental Data & Inference Paused
          </p>
          <p className="mt-0.5 text-xs text-amber-300/80">
            {error}. Start the backend with{' '}
            <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-amber-200">
              uvicorn api.main:app --port 8000
            </code>
            . SeqVisionX never displays fabricated metrics when the API is offline.
          </p>
        </div>
      </div>
      <button
        type="button"
        onClick={onRetry}
        disabled={loading}
        className="inline-flex items-center gap-2 rounded-xl border border-amber-400/30 bg-amber-400/10 px-3.5 py-2 text-xs font-semibold text-amber-200 transition hover:bg-amber-400/20 disabled:opacity-50"
      >
        <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
        Retry Connection
      </button>
    </div>
  );
};
