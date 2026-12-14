import React from 'react'
import type { TurnMetrics } from '../lib/api'

interface Props {
  turns: TurnMetrics[]
  selectedTurnId: number | null
  onSelectTurn: (turnId: number) => void
}

export const RiskTrajectoryChart: React.FC<Props> = ({
  turns,
  selectedTurnId,
  onSelectTurn,
}) => {
  const width = 480
  const height = 215
  const padL = 42
  const padR = 18
  const padT = 18
  const padB = 34
  const plotW = width - padL - padR
  const plotH = height - padT - padB

  const maxTurn = Math.max(turns.length, 4)
  const xFor = (idx: number) => {
    if (turns.length <= 1) return padL + plotW * 0.15
    return padL + (idx / Math.max(maxTurn - 1, 1)) * plotW
  }
  const yFor = (val: number) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH

  const accPath = turns
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(t.accumulated_risk).toFixed(1)}`)
    .join(' ')

  const instPath = turns
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(t.instant_risk).toFixed(1)}`)
    .join(' ')

  const tauHighPath = turns
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(t.tau_high).toFixed(1)}`)
    .join(' ')

  const tauLowPath = turns
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(t.tau_low).toFixed(1)}`)
    .join(' ')

  const gridTicks = [0, 0.25, 0.5, 0.75, 1.0]

  return (
    <div className="w-full">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto select-none"
        role="img"
        aria-label="Multi-turn accumulated risk trajectory"
      >
        {/* Horizontal gridlines */}
        {gridTicks.map((tick) => {
          const y = yFor(tick)
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth="1"
                strokeDasharray={tick === 0 ? undefined : '3 3'}
              />
              <text
                x={padL - 8}
                y={y + 3.5}
                textAnchor="end"
                fontSize="10"
                fill="#64748B"
                className="font-mono"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          )
        })}

        {/* Baseline axes */}
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#CBD5E1" strokeWidth="1" />
        <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#CBD5E1" strokeWidth="1" />

        {turns.length === 0 ? (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2}
            textAnchor="middle"
            fontSize="12"
            fill="#94A3B8"
          >
            Submit a turn or run a preset scenario to plot risk trajectory
          </text>
        ) : (
          <>
            {/* Adaptive Threshold Curves */}
            {turns.length > 1 ? (
              <>
                <path d={tauHighPath} fill="none" stroke="#DC2626" strokeWidth="1.25" strokeDasharray="4 4" opacity="0.7" />
                <path d={tauLowPath} fill="none" stroke="#D97706" strokeWidth="1.25" strokeDasharray="4 4" opacity="0.7" />
                <path d={instPath} fill="none" stroke="#94A3B8" strokeWidth="1.5" strokeDasharray="2 2" />
                <path d={accPath} fill="none" stroke="#1D4ED8" strokeWidth="2.5" strokeLinejoin="round" />
              </>
            ) : (
              <>
                <line
                  x1={padL}
                  y1={yFor(turns[0].tau_high)}
                  x2={width - padR}
                  y2={yFor(turns[0].tau_high)}
                  stroke="#DC2626"
                  strokeWidth="1.25"
                  strokeDasharray="4 4"
                  opacity="0.7"
                />
                <line
                  x1={padL}
                  y1={yFor(turns[0].tau_low)}
                  x2={width - padR}
                  y2={yFor(turns[0].tau_low)}
                  stroke="#D97706"
                  strokeWidth="1.25"
                  strokeDasharray="4 4"
                  opacity="0.7"
                />
              </>
            )}

            {/* Turn markers */}
            {turns.map((t, i) => {
              const cx = xFor(i)
              const cy = yFor(t.accumulated_risk)
              const isSelected = t.turn_id === selectedTurnId
              const fill =
                t.predicted_class === 2
                  ? '#DC2626'
                  : t.predicted_class === 1
                    ? '#D97706'
                    : '#059669'

              return (
                <g
                  key={t.turn_id}
                  onClick={() => onSelectTurn(t.turn_id)}
                  className="cursor-pointer"
                >
                  {t.early_detection_turn === t.turn_id && (
                    <line
                      x1={cx}
                      y1={padT}
                      x2={cx}
                      y2={padT + plotH}
                      stroke="#DC2626"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                      opacity="0.5"
                    />
                  )}
                  {isSelected && (
                    <circle cx={cx} cy={cy} r={8.5} fill={fill} opacity={0.16} />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 5 : 4}
                    fill={fill}
                    stroke="#FFFFFF"
                    strokeWidth="1.5"
                  />
                  <text
                    x={cx}
                    y={padT + plotH + 16}
                    textAnchor="middle"
                    fontSize="10"
                    fill={isSelected ? '#0F172A' : '#64748B'}
                    fontWeight={isSelected ? '600' : '400'}
                    className="font-mono"
                  >
                    T{t.turn_id}
                  </text>
                </g>
              )
            })}
          </>
        )}
      </svg>

      {/* Clean Legend */}
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-slate-600 px-1">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 bg-blue-700 inline-block" />
          Accumulated Risk R*
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 border-t border-dashed border-slate-400 inline-block" />
          Instantaneous R
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 border-t border-dashed border-amber-600 inline-block" />
          Lower τ_L
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 border-t border-dashed border-red-600 inline-block" />
          Upper τ_H
        </span>
      </div>
    </div>
  )
}
