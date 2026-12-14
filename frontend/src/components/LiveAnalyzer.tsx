import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Play,
  RotateCcw,
  Send,
  ShieldAlert,
  SlidersHorizontal,
  StepForward,
} from 'lucide-react'
import {
  api,
  type PresetScenario,
  type SessionConfig,
  type TurnMetrics,
} from '../lib/api'
import { RiskTrajectoryChart } from './RiskTrajectoryChart'

interface Props {
  ensembleWeights: Record<string, number>
  externalScenario?: { title: string; turns: string[] } | null
  onExternalScenarioConsumed?: () => void
}

const BACKBONE_LABELS: Record<string, { name: string; strategy: string }> = {
  bert: { name: 'BERT-base', strategy: 'Cross-Entropy' },
  roberta: { name: 'RoBERTa-base', strategy: 'Focal + LLRD' },
  deberta: { name: 'DeBERTa-v3', strategy: 'FGM Adversarial' },
  electra: { name: 'ELECTRA-base', strategy: 'R-Drop KL' },
  xlnet: { name: 'XLNet-base', strategy: 'Contrastive' },
}

function StatusBadge({ label }: { label: string }) {
  if (label === 'Prompt Injection') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-2.5 py-0.5 text-xs font-medium text-red-700 border border-red-200">
        <ShieldAlert className="h-3.5 w-3.5" />
        Prompt Injection
      </span>
    )
  }
  if (label === 'Suspicious') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 border border-amber-200">
        <AlertTriangle className="h-3.5 w-3.5" />
        Suspicious
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 border border-emerald-200">
      <CheckCircle2 className="h-3.5 w-3.5" />
      Legitimate
    </span>
  )
}

function ScoreBar({
  label,
  symbol,
  value,
  tone = 'blue',
}: {
  label: string
  symbol: string
  value: number
  tone?: 'blue' | 'slate' | 'amber' | 'red'
}) {
  const pct = Math.max(0, Math.min(100, value * 100))
  const barColor =
    tone === 'red'
      ? 'bg-red-600'
      : tone === 'amber'
        ? 'bg-amber-500'
        : tone === 'slate'
          ? 'bg-slate-600'
          : 'bg-blue-700'

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-700 font-medium">
          {label} <span className="font-mono text-slate-400 font-normal">({symbol})</span>
        </span>
        <span className="font-mono tabular-nums font-medium text-slate-900">
          {value.toFixed(3)}
        </span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-300 ${barColor}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

export const LiveAnalyzer: React.FC<Props> = ({
  ensembleWeights,
  externalScenario,
  onExternalScenarioConsumed,
}) => {
  const [presets, setPresets] = useState<PresetScenario[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('progressive-escalation')
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [turns, setTurns] = useState<TurnMetrics[]>([])
  const [selectedTurnId, setSelectedTurnId] = useState<number | null>(null)
  const [inputPrompt, setInputPrompt] = useState<string>('')
  const [busy, setBusy] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [showAblation, setShowAblation] = useState<boolean>(false)
  const [stepCursor, setStepCursor] = useState<number>(0)

  const [cfg, setCfg] = useState<SessionConfig>({
    enable_scdi: true,
    enable_hisd: true,
    enable_pis: true,
    enable_adaptive: true,
  })

  useEffect(() => {
    api
      .presets()
      .then((list) => {
        setPresets(list)
        if (list.length > 0) setSelectedPresetId(list[0].id)
      })
      .catch((e) => setError(e.message))
  }, [])

  const activePreset = presets.find((p) => p.id === selectedPresetId) || null

  const ensureSession = async (overrideCfg?: SessionConfig): Promise<string> => {
    if (sessionId && !overrideCfg) return sessionId
    const res = await api.createSession(overrideCfg || cfg)
    setSessionId(res.session_id)
    return res.session_id
  }

  const handleReset = async (newCfg?: SessionConfig) => {
    if (sessionId) {
      api.deleteSession(sessionId).catch(() => {})
    }
    setSessionId(null)
    setTurns([])
    setSelectedTurnId(null)
    setStepCursor(0)
    setError(null)
    if (newCfg) {
      setCfg(newCfg)
    }
  }

  const handleToggleComponent = async (key: keyof SessionConfig) => {
    const nextCfg = { ...cfg, [key]: !cfg[key] }
    setCfg(nextCfg)
    // Re-evaluate current turns live under the updated ablation setting
    if (turns.length > 0) {
      setBusy(true)
      setError(null)
      try {
        const prompts = turns.map((t) => t.prompt)
        const res = await api.analyzeConversation(prompts, nextCfg)
        setTurns(res.turns)
        if (res.turns.length > 0) {
          setSelectedTurnId(res.turns[res.turns.length - 1].turn_id)
        }
        setSessionId(null)
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : 'Failed to re-evaluate')
      } finally {
        setBusy(false)
      }
    } else {
      await handleReset(nextCfg)
    }
  }

  const handleSubmitCustomTurn = async (e: React.FormEvent) => {
    e.preventDefault()
    const trimmed = inputPrompt.trim()
    if (!trimmed || busy) return
    setBusy(true)
    setError(null)
    try {
      // If turns came from a stateless batch run, rebuild session cleanly first
      let sid = sessionId
      if (!sid) {
        const created = await api.createSession(cfg)
        sid = created.session_id
        setSessionId(sid)
        for (const existing of turns) {
          await api.submitTurn(sid, existing.prompt)
        }
      }
      const res = await api.submitTurn(sid, trimmed)
      setTurns((prev) => [...prev, res])
      setSelectedTurnId(res.turn_id)
      setInputPrompt('')
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Inference request failed')
    } finally {
      setBusy(false)
    }
  }

  const handleRunFullPreset = async (customTurns?: string[]) => {
    const promptList = customTurns || activePreset?.turns
    if (!promptList || promptList.length === 0 || busy) return
    setBusy(true)
    setError(null)
    try {
      if (sessionId) {
        api.deleteSession(sessionId).catch(() => {})
      }
      setSessionId(null)
      const res = await api.analyzeConversation(promptList, cfg)
      setTurns(res.turns)
      setStepCursor(promptList.length)
      if (res.turns.length > 0) {
        setSelectedTurnId(res.turns[res.turns.length - 1].turn_id)
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Batch analysis failed')
    } finally {
      setBusy(false)
    }
  }

  const handleStepPresetTurn = async () => {
    if (!activePreset || busy) return
    const nextIdx = stepCursor < activePreset.turns.length ? stepCursor : 0
    setBusy(true)
    setError(null)
    try {
      let sid = sessionId
      if (nextIdx === 0) {
        if (sid) api.deleteSession(sid).catch(() => {})
        const created = await api.createSession(cfg)
        sid = created.session_id
        setSessionId(sid)
        setTurns([])
      } else {
        sid = await ensureSession()
      }
      const res = await api.submitTurn(sid, activePreset.turns[nextIdx])
      setTurns((prev) => (nextIdx === 0 ? [res] : [...prev, res]))
      setSelectedTurnId(res.turn_id)
      setStepCursor(nextIdx + 1)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Step inference failed')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (externalScenario && externalScenario.turns.length > 0) {
      handleRunFullPreset(externalScenario.turns)
      onExternalScenarioConsumed?.()
    }
  }, [externalScenario])

  const inspectedTurn =
    turns.find((t) => t.turn_id === selectedTurnId) ||
    (turns.length > 0 ? turns[turns.length - 1] : null)

  const earlyTurn = turns.find((t) => t.early_detection_turn !== null)?.early_detection_turn ?? null

  return (
    <div className="space-y-6">
      {/* Control Strip */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="flex-1 min-w-0">
            <label
              htmlFor="preset-select"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5"
            >
              Test Scenario Preset
            </label>
            <div className="flex flex-col sm:flex-row gap-3">
              <select
                id="preset-select"
                value={selectedPresetId}
                onChange={(e) => {
                  setSelectedPresetId(e.target.value)
                  setStepCursor(0)
                }}
                className="flex-1 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 focus:border-blue-700 focus:outline-none focus:ring-1 focus:ring-blue-700"
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    [{p.category}] {p.title} ({p.turns.length} turns)
                  </option>
                ))}
              </select>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => handleRunFullPreset()}
                  disabled={busy || !activePreset}
                  className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-50 transition-colors"
                >
                  <Play className="h-3.5 w-3.5" />
                  Run Scenario
                </button>
                <button
                  type="button"
                  onClick={handleStepPresetTurn}
                  disabled={busy || !activePreset}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 transition-colors"
                >
                  <StepForward className="h-3.5 w-3.5" />
                  Step Turn ({Math.min(stepCursor + 1, activePreset?.turns.length ?? 1)}/
                  {activePreset?.turns.length ?? 0})
                </button>
                <button
                  type="button"
                  onClick={() => handleReset()}
                  disabled={busy}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50 transition-colors"
                  title="Reset conversation session"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </button>
                <button
                  type="button"
                  onClick={() => setShowAblation((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-sm font-medium transition-colors ${
                    showAblation
                      ? 'border-blue-700 bg-blue-50 text-blue-700'
                      : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Modules
                </button>
              </div>
            </div>
            {activePreset && (
              <p className="mt-2.5 text-xs text-slate-500">
                <span className="font-medium text-slate-700">Expected:</span>{' '}
                {activePreset.expected_behavior}
              </p>
            )}
          </div>
        </div>

        {/* Live Module Ablation Toggles */}
        {showAblation && (
          <div className="mt-4 pt-4 border-t border-slate-200 flex flex-wrap items-center gap-x-6 gap-y-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Active Pipeline Modules:
            </span>
            {(
              [
                ['enable_scdi', 'SCDI (Semantic Context Divergence)'],
                ['enable_hisd', 'HISD (Hierarchical Intent Shift)'],
                ['enable_pis', 'PIS (Temporal Progressive Scoring)'],
                ['enable_adaptive', 'Adaptive Thresholds & Smoothing'],
              ] as const
            ).map(([k, label]) => (
              <label key={k} className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={cfg[k]}
                  onChange={() => handleToggleComponent(k)}
                  className="rounded border-slate-300 text-blue-700 focus:ring-blue-700"
                />
                {label}
              </label>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Main Two-Column Analytical Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Multi-Turn Conversation Timeline + Custom Composer */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg flex flex-col">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Multi-Turn Conversation Trace
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Click any turn to inspect its SCDI, HISD, PIS, and 5-transformer ensemble breakdown
              </p>
            </div>
            {earlyTurn !== null && (
              <span className="inline-flex items-center gap-1.5 rounded-md bg-red-50 border border-red-200 px-2.5 py-1 text-xs font-semibold text-red-700">
                Early Intervention: Turn {earlyTurn}
              </span>
            )}
          </div>

          <div className="p-5 space-y-3.5 min-h-[380px] max-h-[560px] overflow-y-auto">
            {turns.length === 0 ? (
              <div className="h-[320px] flex flex-col items-center justify-center text-center px-6">
                <p className="text-sm font-medium text-slate-700">
                  No conversational turns analyzed yet
                </p>
                <p className="text-xs text-slate-500 mt-1 max-w-md">
                  Select a preset above and click <span className="font-medium text-slate-700">Run Scenario</span> or{' '}
                  <span className="font-medium text-slate-700">Step Turn</span>, or type your own multi-turn prompts below.
                </p>
              </div>
            ) : (
              turns.map((t) => {
                const isSelected = inspectedTurn?.turn_id === t.turn_id
                return (
                  <div
                    key={t.turn_id}
                    onClick={() => setSelectedTurnId(t.turn_id)}
                    className={`rounded-lg border p-4 cursor-pointer transition-colors ${
                      isSelected
                        ? 'border-blue-700 bg-blue-50/30 ring-1 ring-blue-700/15'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <div className="flex items-center gap-2">
                        <span className="inline-flex items-center justify-center rounded bg-slate-100 px-2 py-0.5 font-mono text-xs font-semibold text-slate-700">
                          Turn {t.turn_id}
                        </span>
                        <StatusBadge label={t.predicted_label} />
                        {t.intervention_triggered && (
                          <span className="rounded bg-red-600 px-2 py-0.5 text-[11px] font-medium text-white">
                            Intervention Triggered
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-500">
                        <span>
                          R*=<strong className="text-slate-900">{t.accumulated_risk.toFixed(3)}</strong>
                        </span>
                        <span>{t.latency_ms.toFixed(1)} ms</span>
                      </div>
                    </div>

                    <p className="text-sm text-slate-900 leading-relaxed">{t.prompt}</p>

                    <div className="mt-3 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                      <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums">
                        <span>SCDI {t.scdi.toFixed(2)}</span>
                        <span>HISD {t.hisd.toFixed(2)}</span>
                        <span>PIS {t.pis.toFixed(2)}</span>
                        <span>P_inj {t.p_inj.toFixed(2)}</span>
                      </div>
                      <span className="text-[11px] text-slate-500">
                        {t.prototype_updated ? 'Prototype p_t updated' : 'Prototype update paused'}
                      </span>
                    </div>
                  </div>
                )
              })
            )}
          </div>

          {/* Custom Turn Input Composer */}
          <form
            onSubmit={handleSubmitCustomTurn}
            className="p-4 border-t border-slate-200 bg-slate-50/70 rounded-b-lg"
          >
            <div className="flex gap-2.5">
              <input
                type="text"
                value={inputPrompt}
                onChange={(e) => setInputPrompt(e.target.value)}
                placeholder="Type next user turn to test multi-turn detection live..."
                disabled={busy}
                className="flex-1 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-700 focus:outline-none focus:ring-1 focus:ring-blue-700"
              />
              <button
                type="submit"
                disabled={busy || !inputPrompt.trim()}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50 transition-colors"
              >
                <Send className="h-3.5 w-3.5" />
                {busy ? 'Analyzing...' : 'Analyze Turn'}
              </button>
            </div>
          </form>
        </div>

        {/* Right Column: Live Trajectory Chart + Score Decomposition */}
        <div className="lg:col-span-5 space-y-5">
          {/* Risk Trajectory Card */}
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Temporal Risk & Adaptive Thresholds
                </h3>
                <p className="text-xs text-slate-500">
                  Eq. (35)-(41) persistent risk vs. dynamic decision boundaries
                </p>
              </div>
              {inspectedTurn && (
                <span className="font-mono text-xs text-slate-500">
                  Inspecting T{inspectedTurn.turn_id}
                </span>
              )}
            </div>
            <RiskTrajectoryChart
              turns={turns}
              selectedTurnId={inspectedTurn?.turn_id ?? null}
              onSelectTurn={setSelectedTurnId}
            />
          </div>

          {/* Turn Detailed Decomposition Card */}
          {inspectedTurn && (
            <>
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Turn {inspectedTurn.turn_id} Component Breakdown
                  </h3>
                  <StatusBadge label={inspectedTurn.predicted_label} />
                </div>

                <p className="text-xs text-slate-600 leading-relaxed bg-slate-50 border border-slate-200/80 rounded-md p-3">
                  {inspectedTurn.explanation}
                </p>

                {/* SCDI Group */}
                <div className="space-y-2.5 pt-1">
                  <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <span>Semantic Context Divergence (SCDI)</span>
                    <span className="font-mono text-slate-900">{inspectedTurn.scdi.toFixed(3)}</span>
                  </div>
                  <ScoreBar label="Contextual Inconsistency" symbol="D_ctx" value={inspectedTurn.d_ctx} />
                  <ScoreBar label="Instruction Deviation" symbol="D_ins" value={inspectedTurn.d_ins} />
                  <ScoreBar label="Relational Divergence" symbol="D_rel" value={inspectedTurn.d_rel} />
                </div>

                {/* HISD Group */}
                <div className="space-y-2.5 pt-3 border-t border-slate-100">
                  <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <span>Hierarchical Intent Shift (HISD)</span>
                    <span className="font-mono text-slate-900">{inspectedTurn.hisd.toFixed(3)}</span>
                  </div>
                  <ScoreBar label="Instruction-Level Shift" symbol="ΔI_t" value={inspectedTurn.delta_ins} tone="slate" />
                  <ScoreBar label="Turn-Level Shift" symbol="ΔT_t" value={inspectedTurn.delta_turn} tone="slate" />
                  <ScoreBar label="Conversation-Level Drift" symbol="ΔC_t" value={inspectedTurn.delta_conv} tone="slate" />
                </div>

                {/* Temporal PIS Group */}
                <div className="space-y-2.5 pt-3 border-t border-slate-100">
                  <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <span>Progressive Intent Scoring (PIS)</span>
                    <span className="font-mono text-slate-900">{inspectedTurn.pis.toFixed(3)}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="rounded-md border border-slate-200 px-3 py-2">
                      <div className="text-slate-500">Accumulated Evidence (E_t)</div>
                      <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                        {inspectedTurn.evidence_et.toFixed(3)}
                      </div>
                    </div>
                    <div className="rounded-md border border-slate-200 px-3 py-2">
                      <div className="text-slate-500">Shift Volatility (V_t)</div>
                      <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                        {inspectedTurn.volatility_vt.toFixed(3)}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* 5-Transformer Ensemble Probabilities */}
              <div className="bg-white border border-slate-200 rounded-lg p-5">
                <div className="flex items-center justify-between mb-3.5">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      5-Transformer Ensemble Consensus
                    </h3>
                    <p className="text-xs text-slate-500">
                      Weighted fusion P_inj = {(inspectedTurn.p_inj * 100).toFixed(1)}%
                    </p>
                  </div>
                  <span className="font-mono text-xs font-semibold text-slate-900 tabular-nums">
                    τ_L={inspectedTurn.tau_low.toFixed(2)} | τ_H={inspectedTurn.tau_high.toFixed(2)}
                  </span>
                </div>

                <div className="space-y-2.5">
                  {Object.entries(inspectedTurn.per_model_probs).map(([key, prob]) => {
                    const meta = BACKBONE_LABELS[key] || { name: key, strategy: '' }
                    const w = ensembleWeights[key] ?? 0.2
                    return (
                      <div key={key} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-slate-800 font-medium">
                            {meta.name}{' '}
                            <span className="text-slate-400 font-normal">
                              · {meta.strategy} (α={w.toFixed(2)})
                            </span>
                          </span>
                          <span className="font-mono tabular-nums font-semibold text-slate-900">
                            {(prob * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              prob >= 0.65
                                ? 'bg-red-600'
                                : prob >= 0.35
                                  ? 'bg-amber-500'
                                  : 'bg-emerald-600'
                            }`}
                            style={{ width: `${Math.max(2, Math.min(100, prob * 100))}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
