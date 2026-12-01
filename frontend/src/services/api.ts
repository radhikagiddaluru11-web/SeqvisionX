import type {
  ClickEvent,
  DatasetSummaryResponse,
  ExplainResponse,
  HealthResponse,
  ModelKey,
  ModelMetricsResponse,
  PredictResponse,
  SampleSequence,
  UploadedDatasetMeta,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) || '/api';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) msg = errBody.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const seqVisionApi = {
  getHealth: () => requestJson<HealthResponse>('/health'),
  getDatasetSummary: () => requestJson<DatasetSummaryResponse>('/dataset-summary'),
  getModelMetrics: () => requestJson<ModelMetricsResponse>('/model-metrics'),
  getModelInformation: () => requestJson<Record<string, unknown>>('/model-information'),
  getSampleSequences: (limit = 8) =>
    requestJson<{ data_mode: string; sequences: SampleSequence[] }>(`/sample-sequences?limit=${limit}`),

  uploadDataset: async (file: File): Promise<UploadedDatasetMeta> => {
    const form = new FormData();
    form.append('file', file);
    return requestJson<UploadedDatasetMeta>('/upload-dataset', { method: 'POST', body: form });
  },

  preprocessDataset: (datasetId: string | null, inactivityTimeout = 1800) =>
    requestJson<{
      status: string;
      dataset_id?: string;
      rows_before?: number;
      rows_after_cleaning?: number;
      duplicates_removed?: number;
      reconstructed_sessions: number;
      sample_sequences: Array<{ session_id: string; n_events: number; has_purchase: boolean; events: ClickEvent[] }>;
    }>('/preprocess', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: datasetId, inactivity_timeout_seconds: inactivityTimeout }),
    }),

  predict: (payload: {
    session_id: string;
    model_name: ModelKey;
    events: ClickEvent[];
    completion_stage_label?: string;
  }) =>
    requestJson<PredictResponse>('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  explain: (payload: {
    session_id: string;
    model_name: 'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt';
    events: ClickEvent[];
    include_counterfactual?: boolean;
  }) =>
    requestJson<ExplainResponse>('/explain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
