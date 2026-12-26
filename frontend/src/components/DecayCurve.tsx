import React from "react";
import type { SweepResponse } from "../types";

interface DecayCurveProps {
  sweep: SweepResponse | null;
  activeStrokePct: number;
  currentBatchAcc: { mlp: number; snn: number } | null;
}

const W = 520;
const H = 240;
const PAD_L = 46;
const PAD_R = 18;
const PAD_T = 18;
const PAD_B = 34;

export const DecayCurve: React.FC<DecayCurveProps> = ({
  sweep,
  activeStrokePct,
  currentBatchAcc,
}) => {
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const xScale = (pct: number) => PAD_L + (pct / 0.5) * plotW;
  const yScale = (acc: number) => PAD_T + (1 - acc) * plotH;

  const buildPath = (levels: number[], accs: number[]) =>
    levels
      .map((lv, idx) => {
        const x = xScale(lv);
        const y = yScale(accs[idx]);
        return `${idx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");

  const activeX = xScale(Math.max(0, Math.min(0.5, activeStrokePct)));

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>Accuracy Decay Curve (200-Sample Subset)</h3>
          <p className="card-sub">
            {currentBatchAcc
              ? `Current: MLP ${(currentBatchAcc.mlp * 100).toFixed(1)}% · SNN ${(currentBatchAcc.snn * 100).toFixed(1)}%`
              : "Run Decay Sweep to compare robustness across 0%–50% stroke."}
          </p>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="decay-svg">
        {/* Horizontal gridlines */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = yScale(tick);
          return (
            <g key={`y-${tick}`}>
              <line
                x1={PAD_L}
                y1={y}
                x2={W - PAD_R}
                y2={y}
                stroke="rgba(148, 163, 184, 0.16)"
                strokeWidth={1}
              />
              <text
                x={PAD_L - 8}
                y={y + 4}
                textAnchor="end"
                className="axis-text"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}

        {/* Vertical gridlines */}
        {[0, 0.1, 0.2, 0.3, 0.4, 0.5].map((lv) => {
          const x = xScale(lv);
          return (
            <g key={`x-${lv}`}>
              <line
                x1={x}
                y1={PAD_T}
                x2={x}
                y2={H - PAD_B}
                stroke="rgba(148, 163, 184, 0.12)"
                strokeWidth={1}
              />
              <text
                x={x}
                y={H - 12}
                textAnchor="middle"
                className="axis-text"
              >
                {Math.round(lv * 100)}%
              </text>
            </g>
          );
        })}

        {/* Active global_stroke_pct vertical reference line */}
        <line
          x1={activeX}
          y1={PAD_T}
          x2={activeX}
          y2={H - PAD_B}
          stroke="#f59e0b"
          strokeWidth={1.6}
          strokeDasharray="5 4"
        />
        <text
          x={activeX}
          y={PAD_T + 10}
          textAnchor="middle"
          fill="#fbbf24"
          fontSize="10"
          fontFamily="ui-monospace, monospace"
        >
          {Math.round(activeStrokePct * 100)}%
        </text>

        {/* Curves */}
        {sweep && sweep.levels.length > 0 && (
          <>
            <path
              d={buildPath(sweep.levels, sweep.mlp_acc)}
              fill="none"
              stroke="#60a5fa"
              strokeWidth={2.4}
            />
            <path
              d={buildPath(sweep.levels, sweep.snn_acc)}
              fill="none"
              stroke="#34d399"
              strokeWidth={2.4}
            />
            {sweep.levels.map((lv, idx) => (
              <g key={`pts-${lv}`}>
                <circle
                  cx={xScale(lv)}
                  cy={yScale(sweep.mlp_acc[idx])}
                  r={3.5}
                  fill="#60a5fa"
                >
                  <title>{`Stroke ${Math.round(lv * 100)}% | MLP: ${(sweep.mlp_acc[idx] * 100).toFixed(1)}%`}</title>
                </circle>
                <circle
                  cx={xScale(lv)}
                  cy={yScale(sweep.snn_acc[idx])}
                  r={3.5}
                  fill="#34d399"
                >
                  <title>{`Stroke ${Math.round(lv * 100)}% | SNN: ${(sweep.snn_acc[idx] * 100).toFixed(1)}%`}</title>
                </circle>
              </g>
            ))}
          </>
        )}
      </svg>

      <div className="legend-row">
        <span className="legend-item">
          <span className="dot dot-blue" /> Dense MLP
        </span>
        <span className="legend-item">
          <span className="dot dot-green" /> LIF SNN
        </span>
        <span className="legend-item">
          <span className="dot dot-amber" /> Active Stroke %
        </span>
      </div>
    </div>
  );
};

