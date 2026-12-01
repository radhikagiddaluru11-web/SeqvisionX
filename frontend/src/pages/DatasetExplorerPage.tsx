import React, { useState } from 'react';
import { CheckCircle2, FileSpreadsheet, Play, UploadCloud } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { GlassCard, StatTile } from '../components/GlassCard';
import { seqVisionApi } from '../services/api';
import type { DatasetSummaryResponse, UploadedDatasetMeta } from '../types/api';

interface Props {
  datasetSummary: DatasetSummaryResponse | null;
}

export const DatasetExplorerPage: React.FC<Props> = ({ datasetSummary }) => {
  const [uploading, setUploading] = useState(false);
  const [preprocessing, setPreprocessing] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadedMeta, setUploadedMeta] = useState<UploadedDatasetMeta | null>(null);
  const [preprocessOut, setPreprocessOut] = useState<{
    reconstructed_sessions: number;
    duplicates_removed?: number;
    rows_after_cleaning?: number;
  } | null>(null);

  const handleFile = async (file: File) => {
    setUploading(true);
    setUploadError(null);
    setPreprocessOut(null);
    try {
      const meta = await seqVisionApi.uploadDataset(file);
      setUploadedMeta(meta);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const runPreprocess = async () => {
    if (!uploadedMeta) return;
    setPreprocessing(true);
    setUploadError(null);
    try {
      const res = await seqVisionApi.preprocessDataset(uploadedMeta.dataset_id, 1800);
      setPreprocessOut(res);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Preprocessing failed');
    } finally {
      setPreprocessing(false);
    }
  };

  const rp = datasetSummary?.raw_profile;
  const cs = datasetSummary?.cleaned_and_sessionized;

  const missingData = rp
    ? Object.entries(rp.missing_values).map(([col, info]) => ({
        col,
        pct: info.pct,
        count: info.count,
      }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Dataset Explorer</h1>
        <p className="text-xs text-slate-400">
          Inspect the verified REES46 dataset profile or upload a custom clickstream CSV (up to 25 MB) for live validation &amp; sessionization.
        </p>
      </div>

      {/* Drag & Drop CSV Upload */}
      <GlassCard>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Upload Custom Clickstream CSV</h2>
            <p className="text-xs text-slate-400">
              Required columns: <code className="text-cyan-300">event_time, event_type, product_id, price, user_id</code>
            </p>
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-400/35 bg-cyan-500/15 px-4 py-2.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25">
            <UploadCloud className="h-4 w-4" />
            {uploading ? 'Uploading & Profiling...' : 'Select CSV File'}
            <input
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
              }}
            />
          </label>
        </div>

        {uploadError && (
          <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-950/30 p-3 text-xs text-rose-200">
            {uploadError}
          </div>
        )}

        {uploadedMeta && (
          <div className="mt-4 space-y-3 rounded-xl border border-emerald-400/25 bg-emerald-950/20 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
                <FileSpreadsheet className="h-4 w-4" />
                {uploadedMeta.filename} ({uploadedMeta.total_records.toLocaleString()} rows · {uploadedMeta.unique_users.toLocaleString()} users)
              </div>
              <button
                type="button"
                onClick={() => void runPreprocess()}
                disabled={preprocessing}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/25 px-3 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/35"
              >
                <Play className="h-3.5 w-3.5" />
                {preprocessing ? 'Reconstructing...' : 'Run 30-Min Sessionization'}
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs text-slate-300 sm:grid-cols-4">
              <div>Products: <span className="font-mono-num">{uploadedMeta.unique_products}</span></div>
              <div>Duplicates: <span className="font-mono-num">{uploadedMeta.duplicate_rows}</span></div>
              <div>Mean Price: <span className="font-mono-num">${uploadedMeta.mean_price}</span></div>
              <div>Events: <span className="font-mono-num">{JSON.stringify(uploadedMeta.event_distribution)}</span></div>
            </div>
            {preprocessOut && (
              <div className="flex items-center gap-2 text-xs text-cyan-200">
                <CheckCircle2 className="h-4 w-4 text-cyan-400" />
                Preprocessed {preprocessOut.rows_after_cleaning} valid rows into {preprocessOut.reconstructed_sessions} inactivity-bounded sessions.
              </div>
            )}
          </div>
        )}
      </GlassCard>

      {rp && cs && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatTile label="Raw REES46 Events" value={rp.total_records.toLocaleString()} sublabel="Oct + Nov 2019 (13.67 GB)" accent="cyan" />
            <StatTile label="Unique Customers" value={rp.num_customers.toLocaleString()} sublabel={`${cs.bot_users_filtered.toLocaleString()} bot accounts isolated`} accent="blue" />
            <StatTile label="Reused UUIDs Split" value={cs.uuids_split_by_30m_gap.toLocaleString()} sublabel="Resolved via 30-min inactivity gap" accent="violet" />
            <StatTile label="Exact Duplicates Removed" value={rp.exact_duplicates.toLocaleString()} sublabel={`${cs.zero_price_events_flagged.toLocaleString()} zero-price rows flagged`} accent="emerald" />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <GlassCard>
              <h2 className="mb-3 text-sm font-semibold text-white">Event Type Distribution</h2>
              <div className="space-y-3">
                {rp.event_distribution.map((ev) => (
                  <div key={ev.event_type} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold uppercase text-slate-200">{ev.event_type}</span>
                      <span className="font-mono-num text-slate-300">
                        {ev.count.toLocaleString()} ({ev.pct}%)
                      </span>
                    </div>
                    <div className="h-2.5 overflow-hidden rounded-full bg-white/5">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-500"
                        style={{ width: `${Math.max(2, ev.pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>

            <GlassCard>
              <h2 className="mb-3 text-sm font-semibold text-white">Missing Values (%) by Column</h2>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={missingData} layout="vertical" margin={{ left: 30, right: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis type="category" dataKey="col" tick={{ fill: '#cbd5e1', fontSize: 11 }} width={100} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0b1020', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', fontSize: '12px' }}
                    />
                    <Bar dataKey="pct" name="Missing %" fill="#f472b6" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>
          </div>
        </>
      )}
    </div>
  );
};
