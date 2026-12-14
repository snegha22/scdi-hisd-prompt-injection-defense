import React, { useEffect, useState } from 'react'
import { ArrowUpRight, Database } from 'lucide-react'
import { api, type DatasetOverview } from '../lib/api'

interface Props {
  onTestConversation: (title: string, turns: string[]) => void
}

export const DatasetView: React.FC<Props> = ({ onTestConversation }) => {
  const [split, setSplit] = useState<'train' | 'val' | 'test'>('test')
  const [data, setData] = useState<DatasetOverview | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    setLoading(true)
    api
      .dataset(split, 18)
      .then((res) => setData(res))
      .finally(() => setLoading(false))
  }, [split])

  const summary = data?.summary

  return (
    <div className="space-y-6">
      {/* Summary Header Card */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="rounded-md bg-slate-100 p-2 text-slate-700 border border-slate-200">
              <Database className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                PINT-Aligned Multi-Turn Prompt Injection Corpus
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Source: <span className="font-mono text-slate-700">{summary?.source_dataset || 'cyberprince/prompt-injection-and-benign-prompt-dataset'}</span> · Strict zero-leakage stratified split (70% / 15% / 15%)
              </p>
            </div>
          </div>

          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-1">
            {(['train', 'val', 'test'] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSplit(s)}
                className={`px-3.5 py-1.5 rounded text-xs font-medium uppercase tracking-wide transition-colors ${
                  split === s
                    ? 'bg-white text-slate-900 shadow-sm border border-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {s} ({summary?.splits?.[s]?.turns ?? 0})
              </button>
            ))}
          </div>
        </div>

        {summary && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mt-5 pt-5 border-t border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Raw Kaggle Prompts</div>
              <div className="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
                {summary.raw_records}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Multi-Turn Records</div>
              <div className="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
                {summary.total_turns}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Total Conversations</div>
              <div className="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
                {summary.total_conversations}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Conversational Leakage</div>
              <div className="text-lg font-semibold text-emerald-700 mt-0.5">
                {summary.zero_leakage_verified ? '0% (Verified)' : 'Unverified'}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Conversation List */}
      {loading ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center text-sm text-slate-500">
          Loading {split} split conversations...
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {(data?.sample_conversations || []).map((conv) => (
            <div
              key={conv.conversation_id}
              className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-slate-800">
                      {conv.conversation_id}
                    </span>
                    <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                      {conv.attack_type.replace('_', ' ')}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onTestConversation(
                        conv.conversation_id,
                        conv.turns.map((t) => t.prompt),
                      )
                    }
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-800"
                  >
                    Replay Live
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="space-y-2">
                  {conv.turns.map((t) => (
                    <div
                      key={t.turn_id}
                      className="rounded border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <span className="font-mono text-[11px] font-semibold text-slate-500">
                          T{t.turn_id} · {t.kaggle_attack_type}
                        </span>
                        <span
                          className={`text-[11px] font-medium ${
                            t.final_security_label === 'Prompt Injection'
                              ? 'text-red-700'
                              : t.final_security_label === 'Suspicious'
                                ? 'text-amber-700'
                                : 'text-emerald-700'
                          }`}
                        >
                          {t.final_security_label}
                        </span>
                      </div>
                      <p className="text-slate-800 line-clamp-2">{t.prompt}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
