import { useState } from 'react';
import { AuroraBackground } from './components/AuroraBackground';
import { BackendStatusBanner } from './components/BackendStatusBanner';
import { DashboardLayout } from './components/DashboardLayout';
import { useSeqVisionData } from './hooks/useSeqVisionData';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { ExplainableAIPage } from './pages/ExplainableAIPage';
import { LandingPage } from './pages/LandingPage';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';
import { OverviewDashboardPage } from './pages/OverviewDashboardPage';
import { PurchasePredictionPage } from './pages/PurchasePredictionPage';
import { ResearchMethodologyPage } from './pages/ResearchMethodologyPage';
import { SequenceAnalysisPage } from './pages/SequenceAnalysisPage';
import type { ClickEvent, PageId, SampleSequence } from './types/api';

const FALLBACK_EVENTS: ClickEvent[] = [
  {
    event_time: '2019-11-05 10:00:00 UTC',
    event_type: 'view',
    product_id: 1004237,
    category_id: 2053013555631,
    category_code: 'electronics.smartphone',
    brand: 'apple',
    price: 1081.98,
    inter_event_sec: 0,
  },
  {
    event_time: '2019-11-05 10:01:15 UTC',
    event_type: 'view',
    product_id: 1004237,
    category_id: 2053013555631,
    category_code: 'electronics.smartphone',
    brand: 'apple',
    price: 1081.98,
    inter_event_sec: 75,
  },
  {
    event_time: '2019-11-05 10:02:00 UTC',
    event_type: 'cart',
    product_id: 1004237,
    category_id: 2053013555631,
    category_code: 'electronics.smartphone',
    brand: 'apple',
    price: 1081.98,
    inter_event_sec: 45,
  },
];

export function App() {
  const [activePage, setActivePage] = useState<PageId>('landing');
  const { health, datasetSummary, modelMetrics, sampleSequences, loading, error, reload } = useSeqVisionData();

  const [selectedSequence, setSelectedSequence] = useState<SampleSequence | null>(null);
  const [customEvents, setCustomEvents] = useState<ClickEvent[] | null>(null);
  const [customSessionId, setCustomSessionId] = useState<string | null>(null);
  const [explainModel, setExplainModel] = useState<'easp_net' | 'lightgbm' | 'xgboost' | 'seqdt'>('easp_net');

  const activeSequence = selectedSequence ?? sampleSequences[0] ?? null;
  const activeEvents = customEvents ?? activeSequence?.events ?? FALLBACK_EVENTS;
  const activeSessionId = customSessionId ?? activeSequence?.session_id ?? 'custom_preview_1';

  const handleSelectSequence = (seq: SampleSequence) => {
    setSelectedSequence(seq);
    setCustomEvents(null);
    setCustomSessionId(null);
  };

  return (
    <>
      <AuroraBackground />
      <DashboardLayout activePage={activePage} onNavigate={setActivePage} health={health}>
        <BackendStatusBanner error={error} loading={loading} onRetry={reload} />

        {activePage === 'landing' && <LandingPage onNavigate={setActivePage} modelMetrics={modelMetrics} />}
        {activePage === 'overview' && (
          <OverviewDashboardPage
            datasetSummary={datasetSummary}
            modelMetrics={modelMetrics}
            sampleSequences={sampleSequences}
            onInspectSequence={(seq) => {
              handleSelectSequence(seq);
              setActivePage('sequence');
            }}
          />
        )}
        {activePage === 'dataset' && <DatasetExplorerPage datasetSummary={datasetSummary} />}
        {activePage === 'sequence' && (
          <SequenceAnalysisPage
            sampleSequences={sampleSequences}
            selectedSequence={selectedSequence}
            onSelectSequence={handleSelectSequence}
            onSendToPredict={(seq) => {
              handleSelectSequence(seq);
              setActivePage('predict');
            }}
          />
        )}
        {activePage === 'predict' && (
          <PurchasePredictionPage
            sampleSequences={sampleSequences}
            activeEvents={activeEvents}
            activeSessionId={activeSessionId}
            onUpdateEvents={(evts, sid) => {
              setCustomEvents(evts);
              setCustomSessionId(sid);
            }}
            onOpenExplain={(m) => {
              setExplainModel(m);
              setActivePage('explain');
            }}
          />
        )}
        {activePage === 'explain' && (
          <ExplainableAIPage
            activeEvents={activeEvents}
            activeSessionId={activeSessionId}
            initialModel={explainModel}
            modelMetrics={modelMetrics}
          />
        )}
        {activePage === 'evaluation' && <ModelEvaluationPage modelMetrics={modelMetrics} />}
        {activePage === 'methodology' && <ResearchMethodologyPage />}
      </DashboardLayout>
    </>
  );
}

export default App;
