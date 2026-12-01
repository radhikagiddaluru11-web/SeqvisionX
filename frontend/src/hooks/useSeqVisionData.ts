import { useCallback, useEffect, useState } from 'react';
import { seqVisionApi } from '../services/api';
import type {
  DatasetSummaryResponse,
  HealthResponse,
  ModelMetricsResponse,
  SampleSequence,
} from '../types/api';

export interface PlatformDataState {
  health: HealthResponse | null;
  datasetSummary: DatasetSummaryResponse | null;
  modelMetrics: ModelMetricsResponse | null;
  sampleSequences: SampleSequence[];
  loading: boolean;
  error: string | null;
  reload: () => void;
}

export function useSeqVisionData(): PlatformDataState {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasetSummary, setDatasetSummary] = useState<DatasetSummaryResponse | null>(null);
  const [modelMetrics, setModelMetrics] = useState<ModelMetricsResponse | null>(null);
  const [sampleSequences, setSampleSequences] = useState<SampleSequence[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, ds, mm, ss] = await Promise.all([
        seqVisionApi.getHealth(),
        seqVisionApi.getDatasetSummary(),
        seqVisionApi.getModelMetrics(),
        seqVisionApi.getSampleSequences(8),
      ]);
      setHealth(h);
      setDatasetSummary(ds);
      setModelMetrics(mm);
      setSampleSequences(ss.sequences);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to connect to SeqVisionX FastAPI backend.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      seqVisionApi.getHealth(),
      seqVisionApi.getDatasetSummary(),
      seqVisionApi.getModelMetrics(),
      seqVisionApi.getSampleSequences(8),
    ])
      .then(([h, ds, mm, ss]) => {
        if (!cancelled) {
          setError(null);
          setHealth(h);
          setDatasetSummary(ds);
          setModelMetrics(mm);
          setSampleSequences(ss.sequences);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unable to connect to SeqVisionX FastAPI backend.');
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { health, datasetSummary, modelMetrics, sampleSequences, loading, error, reload: load };
}
