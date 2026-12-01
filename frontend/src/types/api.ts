export type PageId =
  | 'landing'
  | 'overview'
  | 'dataset'
  | 'sequence'
  | 'predict'
  | 'explain'
  | 'evaluation'
  | 'methodology';

export type ModelKey =
  | 'easp_net'
  | 'lightgbm'
  | 'xgboost'
  | 'seqdt'
  | 'gru'
  | 'lstm'
  | 'transformer'
  | 'logistic_regression'
  | 'decision_tree'
  | 'random_forest';

export interface ClickEvent {
  event_time: string;
  event_type: 'view' | 'cart';
  product_id: number;
  category_id: number;
  category_code: string;
  brand: string;
  price: number;
  inter_event_sec?: number;
}

export interface ClassificationMetrics {
  n_samples: number;
  n_positives: number;
  positive_rate: number;
  threshold: number;
  pr_auc: number;
  roc_auc: number;
  f1: number;
  precision: number;
  recall: number;
  accuracy: number;
  brier_score: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelMetricEntry {
  fit_seconds: number;
  inference_ms_per_1k_prefixes: number;
  val_metrics: ClassificationMetrics;
  test_clean_metrics: ClassificationMetrics;
  test_outage_metrics: ClassificationMetrics;
  test_clean_by_completion: Record<'20%' | '40%' | '60%' | '80%', ClassificationMetrics>;
}

export interface ModelMetricsResponse {
  data_mode: string;
  evaluation_split: string;
  models: Record<ModelKey, ModelMetricEntry>;
  statistical_significance: {
    paired_significance: Record<
      string,
      {
        delta_pr_auc_mean: number;
        delta_pr_auc_p: number;
        delta_roc_auc_mean: number;
        delta_f1_mean: number;
        mcnemar_p: number;
      }
    >;
  };
  ablation_and_robustness: {
    feature_group_ablations: Record<string, ClassificationMetrics & { num_features: number }>;
    easp_net_ablations: Record<string, ClassificationMetrics & { fit_seconds: number; num_parameters: number }>;
    robustness: {
      missing_metadata_stress_lightgbm: {
        clean: ClassificationMetrics;
        all_cat_brand_missing: ClassificationMetrics;
      };
      prefix_length_cohorts: Record<string, { lightgbm: ClassificationMetrics; easp_net: ClassificationMetrics }>;
    };
  };
  cross_dataset: {
    synerise_cross_dataset: {
      dataset: string;
      status: string;
      expected_dir: string;
    };
    rees46_cross_category_domain_generalisation: Record<
      string,
      { lightgbm: ClassificationMetrics; easp_net: ClassificationMetrics }
    >;
  };
  explainability: {
    consistency_metrics: {
      spearman_lgb_vs_xgb_global_shap: number;
      spearman_lgb_vs_seqdt_global_shap: number;
      spearman_lgb_20pct_vs_80pct: number;
      mean_easp_attention_vs_perturbation_spearman: number;
    };
    global_shap_lightgbm_top20: Array<{ feature: string; mean_abs_shap: number; mean_signed_shap: number }>;
    global_shap_seqdt_top20: Array<{ feature: string; mean_abs_shap: number; mean_signed_shap: number }>;
    permutation_importance_lightgbm_top15: Array<{ feature: string; mean_pr_auc_drop: number; std_pr_auc_drop: number }>;
    easp_gate_by_completion: Record<
      string,
      { sequence_gate_weight: number; tabular_gate_weight: number; mean_tree_routing_entropy: number }
    >;
  };
}

export interface DatasetSummaryResponse {
  data_mode: string;
  dataset_name: string;
  raw_profile: {
    total_records: number;
    num_customers: number;
    num_sessions_raw: number;
    num_products: number;
    num_categories: number;
    num_brands: number;
    event_distribution: Array<{ event_type: string; count: number; pct: number }>;
    missing_values: Record<string, { count: number; pct: number }>;
    exact_duplicates: number;
    session_positive_rate_pct: number;
    daily_summary: Array<{ date: string; total_events: number; views: number; carts: number; purchases: number }>;
  };
  cleaned_and_sessionized: {
    clean_events_non_bot: number;
    clean_users_non_bot: number;
    reconstructed_sessions: number;
    uuids_split_by_30m_gap: number;
    bot_users_filtered: number;
    zero_price_events_flagged: number;
    all_validation_checks_passed: boolean;
    splits: Array<{
      split_name: string;
      n_sessions: number;
      n_users: number;
      purchase_sessions: number;
      purchase_rate_pct: number;
      len_ge_5_sessions: number;
      len_ge_5_purchase_rate_pct: number;
    }>;
  };
  sequence_benchmark: {
    total_prefixes: number;
    vocab_sizes: Record<string, number>;
  };
}

export interface SampleSequence {
  session_id: string;
  true_future_outcome: number;
  pre_purchase_len: number;
  events: ClickEvent[];
  data_mode: string;
}

export interface PredictResponse {
  session_id: string;
  model_used: string;
  predicted_probability: number;
  decision_threshold: number;
  prediction_label: number;
  prediction_category: string;
  prediction_confidence: string;
  prefix_length: number;
  completion_stage_label: string;
  prediction_timestamp: string;
  prediction_horizon_seconds: number;
  explanation_reference_id: string;
  data_mode: string;
}

export interface ExplainResponse {
  session_id: string;
  model_used: string;
  predicted_probability: number;
  decision_threshold: number;
  prediction_category: string;
  prediction_confidence: string;
  top_influential_features: Array<{ feature: string; value: number; contribution: number }>;
  positive_contributions: Array<{ feature: string; value: number; contribution: number }>;
  negative_contributions: Array<{ feature: string; value: number; contribution: number }>;
  event_contributions: Array<{
    step: number;
    event_type: string;
    price: number;
    inter_event_sec: number;
    attention_weight: number | null;
    perturbation_delta_prob: number | null;
  }>;
  adaptive_gate_weights: { sequence_branch: number; behavioural_summary_branch: number } | null;
  tree_decision_path: Array<Record<string, unknown>> | null;
  counterfactual: {
    original_probability: number;
    counterfactual_probability: number;
    decision_threshold: number;
    crosses_threshold: boolean;
    proposed_behavioural_changes: string[];
  } | null;
  limitations: string;
  data_mode: string;
}

export interface UploadedDatasetMeta {
  dataset_id: string;
  filename: string;
  file_size_bytes: number;
  total_records: number;
  unique_users: number;
  unique_sessions: number;
  unique_products: number;
  event_distribution: Record<string, number>;
  missing_values: Record<string, number>;
  duplicate_rows: number;
  unparseable_timestamps: number;
  min_timestamp: string | null;
  max_timestamp: string | null;
  mean_price: number;
  data_mode: string;
}

export interface HealthResponse {
  status: string;
  models_loaded: string[];
  num_features: number;
  process_rss_mb: number;
  uptime_seconds: number;
}
