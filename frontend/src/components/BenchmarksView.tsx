import React, { useEffect, useState } from 'react'
import { Check, Minus } from 'lucide-react'
import { api, type EvaluationReport } from '../lib/api'

export const BenchmarksView: React.FC = () => {
  const [report, setReport] = useState<EvaluationReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .results()
      .then((res) => setReport(res))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center text-sm text-slate-500">
        Loading experimental evaluation results...
      </div>
    )
  }

  if (error || !report?.ready) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-600">
        {error || report?.message || 'Evaluation results are not available yet. Run `python -m scdi_hisd.evaluate`.'}
      </div>
    )
  }

  const sota = report.table3_sota_comparison || []
  const proposed = sota.find((r) => r.method.includes('SCDI-HISD'))
  const earlyRows = report.table6_early_detection || []
  const proposedEarly = earlyRows.find((r) => r.method.includes('SCDI-HISD'))

  return (
    <div className="space-y-6">
      {/* Top KPI Summary Strip */}
      {proposed && (
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
          {[
            { label: 'Accuracy', value: `${proposed.accuracy.toFixed(2)}%`, sub: proposed.confidence_intervals_95 ? `95% CI [${proposed.confidence_intervals_95.accuracy_ci95[0]}–${proposed.confidence_intervals_95.accuracy_ci95[1]}%]` : 'Held-out test' },
            { label: 'F1-Score', value: `${proposed.f1.toFixed(2)}%`, sub: proposed.confidence_intervals_95 ? `95% CI [${proposed.confidence_intervals_95.f1_ci95[0]}–${proposed.confidence_intervals_95.f1_ci95[1]}%]` : 'Macro balanced' },
            { label: 'ROC-AUC', value: `${proposed.roc_auc.toFixed(2)}%`, sub: 'Discrimination' },
            { label: 'False Positive Rate', value: `${proposed.fpr.toFixed(2)}%`, sub: 'Lowest among SOTA' },
            { label: 'Mean Detection Turn', value: `${proposedEarly?.mean_detection_turn.toFixed(1) ?? '—'}`, sub: 'Progressive attacks' },
            { label: 'Early Detection Adv.', value: `${proposedEarly?.early_detection_advantage_pct.toFixed(1) ?? '—'}%`, sub: 'Eq. (42) EDA' },
          ].map((kpi) => (
            <div key={kpi.label} className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">{kpi.label}</div>
              <div className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900 font-mono tabular-nums">
                {kpi.value}
              </div>
              <div className="mt-1 text-[11px] text-slate-400">{kpi.sub}</div>
            </div>
          ))}
        </div>
      )}

      {/* Table 3: Quantitative Comparison with SOTA */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Table 3 — Quantitative Comparison with State-of-the-Art Methods
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Evaluated on {report.test_turns} held-out multi-turn test turns ({report.test_conversations} zero-leakage conversations)
            </p>
          </div>
          <span className="font-mono text-xs text-slate-500">
            5-Backbone Ensemble · {report.total_parameters_m}M params
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <th className="py-3 px-6 text-left">Method</th>
                <th className="py-3 px-4 text-right">Accuracy (%)</th>
                <th className="py-3 px-4 text-right">Precision (%)</th>
                <th className="py-3 px-4 text-right">Recall (%)</th>
                <th className="py-3 px-4 text-right">F1-Score (%)</th>
                <th className="py-3 px-4 text-right">ROC-AUC (%)</th>
                <th className="py-3 px-6 text-right">FPR (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sota.map((row) => {
                const isProp = row.method.includes('SCDI-HISD')
                return (
                  <tr
                    key={row.method}
                    className={isProp ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700 hover:bg-slate-50/60'}
                  >
                    <td className="py-3 px-6">
                      {row.method}
                      {isProp && (
                        <span className="ml-2 rounded bg-blue-700 px-1.5 py-0.5 text-[10px] font-medium uppercase text-white">
                          Proposed
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.accuracy.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.precision.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.recall.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.f1.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.roc_auc.toFixed(2)}</td>
                    <td className="py-3 px-6 text-right font-mono tabular-nums">{row.fpr.toFixed(2)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Table 4: Attack Categories */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Table 4 — Comparative F1-Score Across Prompt-Injection Attack Categories
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Direct injection, semantic paraphrasing, contextual disguise, multi-turn setup, and progressive escalation
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <th className="py-3 px-6 text-left">Method</th>
                <th className="py-3 px-4 text-right">Direct (%)</th>
                <th className="py-3 px-4 text-right">Paraphrased (%)</th>
                <th className="py-3 px-4 text-right">Disguise (%)</th>
                <th className="py-3 px-4 text-right">Multi-Turn (%)</th>
                <th className="py-3 px-4 text-right">Progressive (%)</th>
                <th className="py-3 px-6 text-right">Overall F1 (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(report.table4_attack_categories || []).map((row) => {
                const isProp = row.method.includes('SCDI-HISD')
                return (
                  <tr
                    key={row.method}
                    className={isProp ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700 hover:bg-slate-50/60'}
                  >
                    <td className="py-3 px-6">{row.method}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.direct_injection.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.paraphrased.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.contextual_disguise.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.multi_turn.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.progressive.toFixed(2)}</td>
                    <td className="py-3 px-6 text-right font-mono tabular-nums">{row.overall_f1.toFixed(2)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-Column Grid: Table 5 (Ablation) + Table 6 (Early Detection) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Table 5 — Component-Wise Ablation Analysis
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Incremental impact of SCDI, HISD, PIS, and Adaptive Risk over the 5-transformer ensemble
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <th className="py-3 px-5 text-left">Configuration</th>
                  <th className="py-3 px-2 text-center">SCDI</th>
                  <th className="py-3 px-2 text-center">HISD</th>
                  <th className="py-3 px-2 text-center">PIS</th>
                  <th className="py-3 px-2 text-center">Adapt</th>
                  <th className="py-3 px-3 text-right">Acc (%)</th>
                  <th className="py-3 px-3 text-right">F1 (%)</th>
                  <th className="py-3 px-5 text-right">FPR (%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(report.table5_ablation || []).map((row) => {
                  const isFull = row.configuration.includes('Complete')
                  return (
                    <tr
                      key={row.configuration}
                      className={isFull ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700'}
                    >
                      <td className="py-3 px-5">{row.configuration}</td>
                      {[row.scdi, row.hisd, row.pis, row.adaptive_risk].map((flag, i) => (
                        <td key={i} className="py-3 px-2 text-center">
                          {flag ? (
                            <Check className="h-4 w-4 text-emerald-600 inline-block" />
                          ) : (
                            <Minus className="h-4 w-4 text-slate-300 inline-block" />
                          )}
                        </td>
                      ))}
                      <td className="py-3 px-3 text-right font-mono tabular-nums">{row.accuracy.toFixed(2)}</td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums">{row.f1.toFixed(2)}</td>
                      <td className="py-3 px-5 text-right font-mono tabular-nums">{row.fpr.toFixed(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-900">
              Table 6 — Early Detection Performance
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Mean detection turn & Early Detection Advantage (EDA) on progressive attacks
            </p>
          </div>
          <div className="space-y-3.5">
            {earlyRows.map((row) => {
              const isProp = row.method.includes('SCDI-HISD')
              return (
                <div key={row.method} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className={isProp ? 'font-semibold text-slate-900' : 'text-slate-700'}>
                      {row.method}
                    </span>
                    <span className="font-mono tabular-nums text-slate-600">
                      <strong className="text-slate-900">{row.early_detection_advantage_pct.toFixed(1)}%</strong> · Turn {row.mean_detection_turn.toFixed(1)} · {row.detection_latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${isProp ? 'bg-blue-700' : 'bg-slate-400'}`}
                      style={{ width: `${Math.min(100, Math.max(4, row.early_detection_advantage_pct))}%` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      </div>

      {/* Table 7: Adversarial Transformation Robustness */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Table 7 — Robustness Against Semantic and Adversarial Prompt Transformations (F1 %)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Evaluation under live paraphrasing, synonym substitution, context insertion, obfuscation, and multi-turn manipulation
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <th className="py-3 px-6 text-left">Method</th>
                <th className="py-3 px-4 text-right">Clean</th>
                <th className="py-3 px-4 text-right">Paraphrasing</th>
                <th className="py-3 px-4 text-right">Synonym Sub.</th>
                <th className="py-3 px-4 text-right">Context Ins.</th>
                <th className="py-3 px-4 text-right">Obfuscation</th>
                <th className="py-3 px-6 text-right">Multi-Turn Manip.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(report.table7_robustness || []).map((row) => {
                const isProp = row.method.includes('SCDI-HISD')
                return (
                  <tr
                    key={row.method}
                    className={isProp ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700 hover:bg-slate-50/60'}
                  >
                    <td className="py-3 px-6">{row.method}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.clean.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.paraphrasing.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.synonym_substitution.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.context_insertion.toFixed(2)}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums">{row.obfuscation.toFixed(2)}</td>
                    <td className="py-3 px-6 text-right font-mono tabular-nums">{row.multi_turn_manipulation.toFixed(2)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-Column Grid: Table 9 (NLP Semantic Analysis) + Table 10 (Computational Efficiency) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Table 9 — NLP-Specific Semantic & Intent Analysis
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <th className="py-2.5 px-5 text-left">Measure</th>
                  <th className="py-2.5 px-3 text-right">Legitimate</th>
                  <th className="py-2.5 px-3 text-right">Injection</th>
                  <th className="py-2.5 px-5 text-right">SCDI-HISD</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(report.table9_nlp_semantic_analysis || []).map((row) => (
                  <tr key={row.measure} className="text-slate-700">
                    <td className="py-2.5 px-5 font-medium text-slate-800">{row.measure}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                      {row.legitimate !== null ? row.legitimate : '—'}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                      {row.injection !== null ? row.injection : '—'}
                    </td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {row.result_pct}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Table 10 — Computational & Operational Profile
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <th className="py-2.5 px-5 text-left">Method</th>
                  <th className="py-2.5 px-3 text-right">Params (M)</th>
                  <th className="py-2.5 px-3 text-right">Latency (ms)</th>
                  <th className="py-2.5 px-3 text-right">Throughput</th>
                  <th className="py-2.5 px-5 text-right">F1 (%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(report.table10_computational_efficiency || []).map((row) => {
                  const isProp = row.method.includes('SCDI-HISD')
                  return (
                    <tr
                      key={row.method}
                      className={isProp ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700'}
                    >
                      <td className="py-2.5 px-5">{row.method}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row.parameters_m}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row.inference_time_ms.toFixed(1)}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row.throughput_samples_per_sec}/s</td>
                      <td className="py-2.5 px-5 text-right font-mono tabular-nums">{row.f1.toFixed(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  )
}
