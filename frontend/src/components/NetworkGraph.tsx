import React, { useState } from "react";
import type { MasksResult, MLPResult, SNNResult } from "../types";

interface NetworkGraphProps {
  mlp: MLPResult;
  snn: SNNResult;
  masks: MasksResult;
  severedEdges: [number, number][];
  severMode: boolean;
  onToggleH1: (idx: number) => void;
  onToggleH2: (idx: number) => void;
  onToggleSeverEdge: (h1Idx: number, h2Idx: number) => void;
}

const SVG_W = 460;
const SVG_H = 404;

const X_IN = 36;
const X_H1 = 156;
const X_H2 = 286;
const X_OUT = 406;

const PAD_IN = 42;
const PAD_H1 = 30;
const PAD_H2 = 34;
const PAD_OUT = 42;

function yPos(index: number, total: number, padY = 20): number {
  const usable = SVG_H - padY * 2;
  if (total <= 1) return SVG_H / 2;
  return padY + (index / (total - 1)) * usable;
}

function activationColor(value: number, maxVal: number, isSnn: boolean): string {
  const norm = maxVal > 0 ? Math.min(1, Math.max(0, value / maxVal)) : 0;
  if (isSnn) {
    // Slate -> Emerald/Cyan
    const r = Math.round(30 + norm * 22);
    const g = Math.round(41 + norm * 170);
    const b = Math.round(59 + norm * 120);
    return `rgb(${r}, ${g}, ${b})`;
  }
  // Slate -> Indigo/Sky
  const r = Math.round(30 + norm * 30);
  const g = Math.round(41 + norm * 120);
  const b = Math.round(59 + norm * 185);
  return `rgb(${r}, ${g}, ${b})`;
}

interface SingleGraphProps {
  title: string;
  subtitle: string;
  pred: number;
  h1Vals: number[];
  h2Vals: number[];
  outVals: number[];
  masks: MasksResult;
  severedEdges: [number, number][];
  severMode: boolean;
  pendingH1: number | null;
  isSnn: boolean;
  onClickH1: (idx: number) => void;
  onClickH2: (idx: number) => void;
}

const SingleNetworkSVG: React.FC<SingleGraphProps> = ({
  title,
  subtitle,
  pred,
  h1Vals,
  h2Vals,
  outVals,
  masks,
  severedEdges,
  severMode,
  pendingH1,
  isSnn,
  onClickH1,
  onClickH2,
}) => {
  const maxH1 = isSnn ? 1.0 : Math.max(1e-3, ...h1Vals);
  const maxH2 = isSnn ? 1.0 : Math.max(1e-3, ...h2Vals);
  const maxOut = isSnn ? Math.max(1, ...outVals) : 1.0;

  const severedSet = new Set(severedEdges.map(([a, b]) => `${a}-${b}`));

  // Render sparse representative background edges for visual clarity
  const bgEdgesInH1: React.ReactNode[] = [];
  for (let i = 0; i < 14; i += 2) {
    const y1 = yPos(i, 14, PAD_IN);
    for (let j = 0; j < 32; j += 4) {
      const y2 = yPos(j, 32, PAD_H1);
      const alive = masks.h1[j] > 0.5;
      bgEdgesInH1.push(
        <line
          key={`in-${i}-${j}`}
          x1={X_IN}
          y1={y1}
          x2={X_H1}
          y2={y2}
          stroke={alive ? "rgba(148, 163, 184, 0.10)" : "rgba(239, 68, 68, 0.08)"}
          strokeWidth={1}
        />
      );
    }
  }

  const edgesH1H2: React.ReactNode[] = [];
  for (let i = 0; i < 32; i++) {
    const y1 = yPos(i, 32, PAD_H1);
    const alive1 = masks.h1[i] > 0.5;
    for (let j = 0; j < 16; j++) {
      const isSevered = severedSet.has(`${i}-${j}`);
      // Draw all severed edges + a clean subset of active edges
      if (!isSevered && (i + j) % 4 !== 0) continue;
      const y2 = yPos(j, 16, PAD_H2);
      const alive2 = masks.h2[j] > 0.5;
      edgesH1H2.push(
        <line
          key={`h12-${i}-${j}`}
          x1={X_H1}
          y1={y1}
          x2={X_H2}
          y2={y2}
          stroke={
            isSevered
              ? "#ef4444"
              : alive1 && alive2
                ? "rgba(148, 163, 184, 0.14)"
                : "rgba(239, 68, 68, 0.06)"
          }
          strokeWidth={isSevered ? 1.8 : 0.9}
          strokeDasharray={isSevered ? "4 3" : undefined}
        />
      );
    }
  }

  const edgesH2Out: React.ReactNode[] = [];
  for (let i = 0; i < 16; i += 2) {
    const y1 = yPos(i, 16, PAD_H2);
    for (let j = 0; j < 10; j++) {
      const y2 = yPos(j, 10, PAD_OUT);
      const alive = masks.h2[i] > 0.5;
      edgesH2Out.push(
        <line
          key={`h2o-${i}-${j}`}
          x1={X_H2}
          y1={y1}
          x2={X_OUT}
          y2={y2}
          stroke={alive ? "rgba(148, 163, 184, 0.13)" : "rgba(239, 68, 68, 0.06)"}
          strokeWidth={0.9}
        />
      );
    }
  }

  return (
    <div className="graph-box">
      <div className="graph-box-header">
        <div>
          <h4>{title}</h4>
          <span className="graph-sub">{subtitle}</span>
        </div>
        <div className={`pred-pill ${isSnn ? "pred-snn" : "pred-mlp"}`}>
          Pred: <strong>{pred}</strong>
        </div>
      </div>

      <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} className="network-svg">
        {/* Layer Labels */}
        <text x={X_IN} y={14} textAnchor="middle" className="layer-label">
          Input (196)
        </text>
        <text x={X_H1} y={14} textAnchor="middle" className="layer-label">
          h1 (32)
        </text>
        <text x={X_H2} y={14} textAnchor="middle" className="layer-label">
          h2 (16)
        </text>
        <text x={X_OUT} y={14} textAnchor="middle" className="layer-label">
          Out (10)
        </text>

        {/* Edges */}
        {bgEdgesInH1}
        {edgesH1H2}
        {edgesH2Out}

        {/* Input Column (14 summary nodes representing 14x14) */}
        {Array.from({ length: 14 }, (_, i) => (
          <circle
            key={`in-node-${i}`}
            cx={X_IN}
            cy={yPos(i, 14, PAD_IN)}
            r={4.2}
            fill="#475569"
            stroke="#94a3b8"
            strokeWidth={0.8}
          />
        ))}

        {/* h1 Nodes (32) */}
        {h1Vals.map((val, i) => {
          const cy = yPos(i, 32, PAD_H1);
          const alive = masks.h1[i] > 0.5;
          const isPending = severMode && pendingH1 === i;
          return (
            <g
              key={`h1-${i}`}
              className="clickable-node"
              onClick={() => onClickH1(i)}
            >
              <title>
                h1[{i}] | {alive ? `Active (${val.toFixed(3)})` : "LESIONED"}
              </title>
              <circle
                cx={X_H1}
                cy={cy}
                r={isPending ? 6.2 : 4.6}
                fill={alive ? activationColor(val, maxH1, isSnn) : "#450a0a"}
                stroke={
                  isPending
                    ? "#f59e0b"
                    : alive
                      ? "#cbd5e1"
                      : "#ef4444"
                }
                strokeWidth={isPending ? 2 : 1.1}
              />
              {!alive && (
                <path
                  d={`M ${X_H1 - 3} ${cy - 3} L ${X_H1 + 3} ${cy + 3} M ${X_H1 + 3} ${cy - 3} L ${X_H1 - 3} ${cy + 3}`}
                  stroke="#f87171"
                  strokeWidth={1.3}
                />
              )}
            </g>
          );
        })}

        {/* h2 Nodes (16) */}
        {h2Vals.map((val, i) => {
          const cy = yPos(i, 16, PAD_H2);
          const alive = masks.h2[i] > 0.5;
          return (
            <g
              key={`h2-${i}`}
              className="clickable-node"
              onClick={() => onClickH2(i)}
            >
              <title>
                h2[{i}] | {alive ? `Active (${val.toFixed(3)})` : "LESIONED"}
              </title>
              <circle
                cx={X_H2}
                cy={cy}
                r={6.4}
                fill={alive ? activationColor(val, maxH2, isSnn) : "#450a0a"}
                stroke={alive ? "#cbd5e1" : "#ef4444"}
                strokeWidth={1.2}
              />
              {!alive && (
                <path
                  d={`M ${X_H2 - 3.6} ${cy - 3.6} L ${X_H2 + 3.6} ${cy + 3.6} M ${X_H2 + 3.6} ${cy - 3.6} L ${X_H2 - 3.6} ${cy + 3.6}`}
                  stroke="#f87171"
                  strokeWidth={1.5}
                />
              )}
            </g>
          );
        })}

        {/* Output Nodes (10) */}
        {outVals.map((val, i) => {
          const cy = yPos(i, 10, PAD_OUT);
          const isWinner = i === pred;
          const barW = Math.max(2, (val / maxOut) * 34);
          return (
            <g key={`out-${i}`}>
              <circle
                cx={X_OUT}
                cy={cy}
                r={7.5}
                fill={isWinner ? (isSnn ? "#10b981" : "#3b82f6") : "#1e293b"}
                stroke={isWinner ? "#f8fafc" : "#64748b"}
                strokeWidth={isWinner ? 1.8 : 1}
              />
              <text
                x={X_OUT}
                y={cy + 3.5}
                textAnchor="middle"
                className="out-digit"
              >
                {i}
              </text>
              <rect
                x={X_OUT + 13}
                y={cy - 4}
                width={barW}
                height={8}
                rx={2}
                fill={isWinner ? (isSnn ? "#34d399" : "#60a5fa") : "#475569"}
              />
            </g>
          );
        })}
      </svg>
    </div>
  );
};

export const NetworkGraph: React.FC<NetworkGraphProps> = ({
  mlp,
  snn,
  masks,
  severedEdges,
  severMode,
  onToggleH1,
  onToggleH2,
  onToggleSeverEdge,
}) => {
  const [pendingH1, setPendingH1] = useState<number | null>(null);

  const handleH1Click = (idx: number) => {
    if (severMode) {
      setPendingH1((prev) => (prev === idx ? null : idx));
    } else {
      onToggleH1(idx);
    }
  };

  const handleH2Click = (idx: number) => {
    if (severMode) {
      if (pendingH1 !== null) {
        onToggleSeverEdge(pendingH1, idx);
        setPendingH1(null);
      }
    } else {
      onToggleH2(idx);
    }
  };

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>Side-by-Side Network Topology (196 → 32 → 16 → 10)</h3>
          <p className="card-sub">
            {severMode
              ? pendingH1 === null
                ? "Sever Edge Mode: Click an h1 node, then click an h2 node to sever/restore."
                : `Sever Edge Mode: Selected h1[${pendingH1}] — now click an h2 node.`
              : "Click any hidden node (h1 or h2) to ablate/restore across both networks simultaneously."}
          </p>
        </div>
      </div>

      <div className="graphs-grid">
        <SingleNetworkSVG
          title="Dense MLP (ReLU)"
          subtitle="Continuous activations + softmax"
          pred={mlp.pred}
          h1Vals={mlp.h1}
          h2Vals={mlp.h2}
          outVals={mlp.probs}
          masks={masks}
          severedEdges={severedEdges}
          severMode={severMode}
          pendingH1={pendingH1}
          isSnn={false}
          onClickH1={handleH1Click}
          onClickH2={handleH2Click}
        />
        <SingleNetworkSVG
          title="LIF Spiking Neural Net"
          subtitle="snnTorch Leaky (β=0.9, T=20)"
          pred={snn.pred}
          h1Vals={snn.rates_h1}
          h2Vals={snn.rates_h2}
          outVals={snn.spike_counts}
          masks={masks}
          severedEdges={severedEdges}
          severMode={severMode}
          pendingH1={pendingH1}
          isSnn={true}
          onClickH1={handleH1Click}
          onClickH2={handleH2Click}
        />
      </div>
    </div>
  );
};

