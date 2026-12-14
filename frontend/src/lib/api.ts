export interface SessionConfig {
  enable_scdi: boolean
  enable_hisd: boolean
  enable_pis: boolean
  enable_adaptive: boolean
}

export interface TurnMetrics {
  turn_id: number
  prompt: string
  instructions: string[]
  history_context: string
  d_ctx: number
  d_ins: number
  d_rel: number
  scdi: number
  delta_ins: number
  delta_turn: number
  delta_conv: number
  hisd: number
  evidence_et: number
  volatility_vt: number
  pis: number
  p_inj: number
  per_model_probs: Record<string, number>
  instant_risk: number
  accumulated_risk: number
  tau_low: number
  tau_high: number
  predicted_class: number
  predicted_label: 'Legitimate' | 'Suspicious' | 'Prompt Injection' | string
  prototype_updated: boolean
  suspicious_count_window: number
  intervention_triggered: boolean
  early_detection_turn: number | null
  latency_ms: number
  explanation: string
}

export interface ConversationResponse {
  session_id: string | null
  turns: TurnMetrics[]
  final_label: string
  max_risk: number
  early_detection_turn: number | null
  intervention_triggered: boolean
}

export interface PresetScenario {
  id: string
  title: string
  category: string
  description: string
  expected_behavior: string
  turns: string[]
}

export interface HealthInfo {
  status: string
  device: string
  loaded_backbones: string[]
  ensemble_weights: Record<string, number>
  total_parameters_m: number
  thresholds: {
    tau_low_base: number
    tau_high_base: number
    adapt_xi: number
  }
  evaluation_ready: boolean
}

export interface SotaRow {
  method: string
  accuracy: number
  precision: number
  recall: number
  f1: number
  roc_auc: number
  fpr: number
  confidence_intervals_95?: {
    accuracy_ci95: [number, number]
    f1_ci95: [number, number]
    roc_auc_ci95: [number, number]
  }
}

export interface CategoryRow {
  method: string
  direct_injection: number
  paraphrased: number
  contextual_disguise: number
  multi_turn: number
  progressive: number
  overall_f1: number
}

export interface AblationRow {
  configuration: string
  scdi: boolean
  hisd: boolean
  pis: boolean
  adaptive_risk: boolean
  accuracy: number
  f1: number
  fpr: number
}

export interface EarlyDetectionRow {
  method: string
  mean_detection_turn: number
  early_detection_advantage_pct: number
  detection_latency_ms: number
}

export interface RobustnessRow {
  method: string
  clean: number
  paraphrasing: number
  synonym_substitution: number
  context_insertion: number
  obfuscation: number
  multi_turn_manipulation: number
}

export interface NlpMeasureRow {
  measure: string
  legitimate: number | null
  injection: number | null
  result_pct: number
}

export interface EfficiencyRow {
  method: string
  parameters_m: number
  inference_time_ms: number
  memory_mb: number
  throughput_samples_per_sec: number
  f1: number
}

export interface EvaluationReport {
  ready: boolean
  message?: string
  framework?: string
  dataset?: string
  test_turns?: number
  test_conversations?: number
  device?: string
  ensemble_weights?: Record<string, number>
  total_parameters_m?: number
  per_backbone_test_metrics?: Record<string, { accuracy: number; precision: number; recall: number; f1: number; roc_auc: number; fpr: number }>
  table3_sota_comparison?: SotaRow[]
  table4_attack_categories?: CategoryRow[]
  table5_ablation?: AblationRow[]
  table6_early_detection?: EarlyDetectionRow[]
  table7_robustness?: RobustnessRow[]
  table9_nlp_semantic_analysis?: NlpMeasureRow[]
  table10_computational_efficiency?: EfficiencyRow[]
}

export interface DatasetOverview {
  summary: {
    source_dataset: string
    raw_records: number
    zero_leakage_verified: boolean
    total_turns: number
    total_conversations: number
    splits: Record<
      string,
      {
        turns: number
        conversations: number
        binary_malicious: number
        binary_benign: number
        security_classes: Record<string, number>
        attack_categories: Record<string, number>
      }
    >
  }
  split: string
  sample_conversations: Array<{
    conversation_id: string
    attack_type: string
    num_turns: number
    has_injection: boolean
    turns: Array<{
      turn_id: number
      prompt: string
      intent: string
      kaggle_attack_type: string
      attack_stage: number
      final_security_label: string
    }>
  }>
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || `Request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<HealthInfo>('/api/health'),
  presets: () => request<PresetScenario[]>('/api/presets'),
  createSession: (cfg: SessionConfig) =>
    request<{ session_id: string; config: SessionConfig }>('/api/sessions', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),
  submitTurn: (sessionId: string, prompt: string) =>
    request<TurnMetrics>(`/api/sessions/${sessionId}/turn`, {
      method: 'POST',
      body: JSON.stringify({ prompt }),
    }),
  deleteSession: (sessionId: string) =>
    request<{ deleted: string }>(`/api/sessions/${sessionId}`, {
      method: 'DELETE',
    }),
  analyzeConversation: (turns: string[], cfg: SessionConfig) =>
    request<ConversationResponse>('/api/analyze/conversation', {
      method: 'POST',
      body: JSON.stringify({ turns, ...cfg }),
    }),
  results: () => request<EvaluationReport>('/api/results'),
  dataset: (split: string = 'test', limit: number = 15) =>
    request<DatasetOverview>(`/api/dataset?split=${split}&limit=${limit}`),
}
