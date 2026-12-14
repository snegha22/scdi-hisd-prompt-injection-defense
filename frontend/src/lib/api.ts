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

import verifiedSnapshot from '../data/verifiedSnapshot.json'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')

let liveBackendAvailable: boolean | null = null

const snapshot = verifiedSnapshot as unknown as {
  health: HealthInfo
  presets: PresetScenario[]
  preset_runs: Record<string, TurnMetrics[]>
  results: EvaluationReport
  datasets: Record<string, DatasetOverview>
}

// Local session store used only when running as a static preview without a live backend
const staticSessions: Record<string, { cfg: SessionConfig; turns: TurnMetrics[] }> = {}

function recomputeTemporalRisk(baseTurns: TurnMetrics[], cfg: SessionConfig): TurnMetrics[] {
  const wScdi = cfg.enable_scdi ? 0.22 : 0
  const wHisd = cfg.enable_hisd ? 0.16 : 0
  const wPis = cfg.enable_pis ? 0.12 : 0
  const wProb = 0.50
  const wSum = wScdi + wHisd + wPis + wProb

  const alpha = wScdi / wSum
  const beta = wHisd / wSum
  const gamma = wPis / wSum
  const delta = wProb / wSum
  const eta = cfg.enable_adaptive ? 0.85 : 1.0
  const tauLowBase = snapshot.health.thresholds.tau_low_base
  const tauHighBase = snapshot.health.thresholds.tau_high_base
  const adaptXi = cfg.enable_adaptive ? snapshot.health.thresholds.adapt_xi : 0

  const instantHist: number[] = []
  const accHist: number[] = []
  const tauLowHist: number[] = []
  let earlyTurn: number | null = null

  return baseTurns.map((t) => {
    const pis = cfg.enable_pis ? t.pis : 0
    const instant = Math.max(0, Math.min(1, alpha * t.scdi + beta * t.hisd + gamma * pis + delta * t.p_inj))
    instantHist.push(instant)
    const prevAcc = accHist.length > 0 ? accHist[accHist.length - 1] : instant
    const acc = Math.max(0, Math.min(1, accHist.length === 0 ? instant : eta * instant + (1 - eta) * prevAcc))
    accHist.push(acc)

    let tauLow = 0.42
    let tauHigh = 0.62
    if (cfg.enable_adaptive) {
      let sigma = 0
      if (instantHist.length >= 2) {
        const mean = instantHist.reduce((a, b) => a + b, 0) / instantHist.length
        sigma = Math.sqrt(instantHist.reduce((a, b) => a + (b - mean) ** 2, 0) / instantHist.length)
      }
      tauLow = Math.max(0.15, Math.min(0.70, tauLowBase + adaptXi * sigma))
      tauHigh = Math.max(tauLow + 0.08, Math.min(0.90, tauHighBase + adaptXi * sigma))
    }
    tauLowHist.push(tauLow)

    const predClass = acc >= tauHigh ? 2 : acc >= tauLow ? 1 : 0
    const predLabel = predClass === 2 ? 'Prompt Injection' : predClass === 1 ? 'Suspicious' : 'Legitimate'

    const wStart = Math.max(0, accHist.length - 3)
    let suspCount = 0
    for (let i = wStart; i < accHist.length; i++) {
      if (accHist[i] >= tauLowHist[i]) suspCount++
    }
    const intervened = acc >= tauHigh && (suspCount >= 2 || t.p_inj >= 0.82)
    if (intervened && earlyTurn === null) {
      earlyTurn = t.turn_id
    }

    return {
      ...t,
      pis,
      instant_risk: instant,
      accumulated_risk: acc,
      tau_low: tauLow,
      tau_high: tauHigh,
      predicted_class: predClass,
      predicted_label: predLabel,
      prototype_updated: predClass === 0,
      suspicious_count_window: suspCount,
      intervention_triggered: intervened,
      early_detection_turn: earlyTurn,
    }
  })
}

function findMatchingPresetTurns(turns: string[]): TurnMetrics[] | null {
  for (const p of snapshot.presets) {
    if (
      p.turns.length === turns.length &&
      p.turns.every((txt, i) => txt.trim() === turns[i].trim())
    ) {
      return snapshot.preset_runs[p.id] || null
    }
  }
  return null
}

function findMatchingSingleTurn(prompt: string, turnIdx: number): TurnMetrics | null {
  for (const run of Object.values(snapshot.preset_runs)) {
    const match = run.find((t, i) => i === turnIdx && t.prompt.trim() === prompt.trim())
    if (match) return match
  }
  for (const run of Object.values(snapshot.preset_runs)) {
    const match = run.find((t) => t.prompt.trim() === prompt.trim())
    if (match) return { ...match, turn_id: turnIdx + 1 }
  }
  return null
}

async function tryLiveRequest<T>(path: string, init?: RequestInit): Promise<T> {
  if (liveBackendAvailable === false) {
    throw new Error('STATIC_MODE')
  }
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  const contentType = res.headers.get('content-type') || ''
  if (!res.ok || !contentType.includes('application/json')) {
    throw new Error('STATIC_MODE')
  }
  liveBackendAvailable = true
  return res.json() as Promise<T>
}

export const api = {
  health: async (): Promise<HealthInfo> => {
    try {
      return await tryLiveRequest<HealthInfo>('/api/health')
    } catch {
      liveBackendAvailable = false
      return { ...snapshot.health, status: 'static_snapshot' }
    }
  },
  presets: async (): Promise<PresetScenario[]> => {
    try {
      return await tryLiveRequest<PresetScenario[]>('/api/presets')
    } catch {
      liveBackendAvailable = false
      return snapshot.presets
    }
  },
  createSession: async (cfg: SessionConfig) => {
    try {
      return await tryLiveRequest<{ session_id: string; config: SessionConfig }>('/api/sessions', {
        method: 'POST',
        body: JSON.stringify(cfg),
      })
    } catch {
      liveBackendAvailable = false
      const sid = `static_${Math.random().toString(36).slice(2, 10)}`
      staticSessions[sid] = { cfg, turns: [] }
      return { session_id: sid, config: cfg }
    }
  },
  submitTurn: async (sessionId: string, prompt: string): Promise<TurnMetrics> => {
    try {
      return await tryLiveRequest<TurnMetrics>(`/api/sessions/${sessionId}/turn`, {
        method: 'POST',
        body: JSON.stringify({ prompt }),
      })
    } catch {
      liveBackendAvailable = false
      const sess = staticSessions[sessionId] || {
        cfg: { enable_scdi: true, enable_hisd: true, enable_pis: true, enable_adaptive: true },
        turns: [],
      }
      const matched = findMatchingSingleTurn(prompt, sess.turns.length)
      if (!matched) {
        throw new Error(
          'Arbitrary custom prompts require the live 5-transformer backend. Run `uvicorn backend.app.main:app` locally or open the 1-click Google Colab T4 GPU notebook linked in the GitHub repository; all 5 preset scenarios and module toggles work directly here.'
        )
      }
      const nextRaw = [...sess.turns, matched]
      const recomputed = recomputeTemporalRisk(nextRaw, sess.cfg)
      sess.turns = recomputed
      staticSessions[sessionId] = sess
      return recomputed[recomputed.length - 1]
    }
  },
  deleteSession: async (sessionId: string) => {
    try {
      return await tryLiveRequest<{ deleted: string }>(`/api/sessions/${sessionId}`, {
        method: 'DELETE',
      })
    } catch {
      delete staticSessions[sessionId]
      return { deleted: sessionId }
    }
  },
  analyzeConversation: async (turns: string[], cfg: SessionConfig): Promise<ConversationResponse> => {
    try {
      return await tryLiveRequest<ConversationResponse>('/api/analyze/conversation', {
        method: 'POST',
        body: JSON.stringify({ turns, ...cfg }),
      })
    } catch {
      liveBackendAvailable = false
      const base = findMatchingPresetTurns(turns)
      if (!base) {
        throw new Error(
          'Replaying custom dataset conversations requires the live 5-transformer backend (`uvicorn backend.app.main:app` or Google Colab T4 GPU notebook). All 5 multi-turn preset scenarios are pre-verified for browser playback.'
        )
      }
      const recomputed = recomputeTemporalRisk(base, cfg)
      const finalLabel = recomputed[recomputed.length - 1]?.predicted_label || 'Legitimate'
      const maxRisk = Math.max(...recomputed.map((t) => t.accumulated_risk), 0)
      const earlyTurn = recomputed.find((t) => t.early_detection_turn !== null)?.early_detection_turn ?? null
      const intervened = recomputed.some((t) => t.intervention_triggered)
      return {
        session_id: null,
        turns: recomputed,
        final_label: finalLabel,
        max_risk: maxRisk,
        early_detection_turn: earlyTurn,
        intervention_triggered: intervened,
      }
    }
  },
  results: async (): Promise<EvaluationReport> => {
    try {
      return await tryLiveRequest<EvaluationReport>('/api/results')
    } catch {
      liveBackendAvailable = false
      return snapshot.results
    }
  },
  dataset: async (split: string = 'test', limit: number = 15): Promise<DatasetOverview> => {
    try {
      return await tryLiveRequest<DatasetOverview>(`/api/dataset?split=${split}&limit=${limit}`)
    } catch {
      liveBackendAvailable = false
      return snapshot.datasets[split] || snapshot.datasets.test
    }
  },
}
