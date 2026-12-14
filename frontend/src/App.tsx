import React, { useEffect, useState } from 'react'
import { Activity, BarChart3, Database, Shield } from 'lucide-react'
import { api, type HealthInfo } from './lib/api'
import { LiveAnalyzer } from './components/LiveAnalyzer'
import { BenchmarksView } from './components/BenchmarksView'
import { DatasetView } from './components/DatasetView'

type TabKey = 'analyzer' | 'benchmarks' | 'dataset'

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('analyzer')
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [externalScenario, setExternalScenario] = useState<{
    title: string
    turns: string[]
  } | null>(null)

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h)
        setHealthError(null)
      })
      .catch(() => {
        setHealthError('Backend API offline — start uvicorn on port 8000')
      })
  }, [])

  const handleTestFromDataset = (title: string, turns: string[]) => {
    setExternalScenario({ title, turns })
    setActiveTab('analyzer')
  }

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col">
      {/* Crisp White Top Header */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-[1320px] mx-auto px-6 h-16 flex items-center justify-between gap-4">
          {/* Brand Identity */}
          <div className="flex items-center gap-3">
            <div className="h-8 w-8 rounded-md bg-slate-900 text-white flex items-center justify-center">
              <Shield className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-900">
                  SCDI-HISD
                </span>
                <span className="hidden sm:inline-block text-slate-300">|</span>
                <span className="hidden sm:inline-block text-xs text-slate-500">
                  Multi-Turn Prompt Injection Defense
                </span>
              </div>
            </div>
          </div>

          {/* Primary Navigation */}
          <nav className="flex items-center gap-1">
            {(
              [
                ['analyzer', 'Live Analyzer', Activity],
                ['benchmarks', 'Evaluation Results', BarChart3],
                ['dataset', 'Dataset Inspector', Database],
              ] as const
            ).map(([key, label, Icon]) => {
              const active = activeTab === key
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setActiveTab(key)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-2 text-sm font-medium transition-colors ${
                    active
                      ? 'bg-slate-100 text-slate-900'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              )
            })}
          </nav>

          {/* Runtime Hardware Status Pill */}
          <div className="hidden lg:flex items-center gap-2">
            {health ? (
              <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-600">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                <span className="font-medium text-slate-800">
                  {health.status === 'static_snapshot'
                    ? 'Verified GPU Demo'
                    : `${health.loaded_backbones.length} Backbones`}
                </span>
                <span className="text-slate-300">·</span>
                <span className="font-mono uppercase">{health.device}</span>
                <span className="text-slate-300">·</span>
                <span className="font-mono">{health.total_parameters_m}M</span>
              </div>
            ) : (
              <div className="inline-flex items-center gap-2 rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs text-amber-800">
                <span className="h-2 w-2 rounded-full bg-amber-500" />
                <span>{healthError || 'Connecting...'}</span>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1320px] w-full mx-auto px-6 py-7">
        {activeTab === 'analyzer' && (
          <LiveAnalyzer
            ensembleWeights={health?.ensemble_weights || {}}
            externalScenario={externalScenario}
            onExternalScenarioConsumed={() => setExternalScenario(null)}
          />
        )}
        {activeTab === 'benchmarks' && <BenchmarksView />}
        {activeTab === 'dataset' && (
          <DatasetView onTestConversation={handleTestFromDataset} />
        )}
      </main>

      {/* Minimal Engineering Footer */}
      <footer className="border-t border-slate-200 bg-white mt-auto">
        <div className="max-w-[1320px] mx-auto px-6 py-3.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Semantic Context Divergence Index (SCDI) &amp; Hierarchical Intent Shift Detection (HISD)
          </span>
          <span className="font-mono">
            BERT · RoBERTa · DeBERTa-v3 · ELECTRA · XLNet
          </span>
        </div>
      </footer>
    </div>
  )
}
