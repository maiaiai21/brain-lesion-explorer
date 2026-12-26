import React, { useEffect, useRef, useState } from "react";

interface SpikeRasterProps {
  rasterH1: number[][]; // [20][32]
  rasterH2: number[][]; // [20][16]
  maskH1: number[]; // [32]
  maskH2: number[]; // [16]
}

type LayerView = "h1" | "h2";

export const SpikeRaster: React.FC<SpikeRasterProps> = ({
  rasterH1,
  rasterH2,
  maskH1,
  maskH2,
}) => {
  const [layer, setLayer] = useState<LayerView>("h1");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const raster = layer === "h1" ? rasterH1 : rasterH2;
  const mask = layer === "h1" ? maskH1 : maskH2;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || raster.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const T = raster.length; // 20
    const N = raster[0]?.length ?? 0; // 32 or 16
    const width = canvas.width;
    const height = canvas.height;
    const padLeft = 50;
    const padRight = 14;
    const padTop = 12;
    const padBottom = 38;

    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const cellW = plotW / T;
    const cellH = plotH / N;

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, width, height);

    // Horizontal shading for lesioned neurons
    for (let n = 0; n < N; n++) {
      const y = padTop + n * cellH;
      if (mask[n] === 0) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.20)";
        ctx.fillRect(padLeft, y, plotW, cellH);
        ctx.fillStyle = "#ef4444";
        ctx.fillRect(padLeft - 6, y + 1, 4, Math.max(2, cellH - 2));
      } else if (n % 2 === 0) {
        ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
        ctx.fillRect(padLeft, y, plotW, cellH);
      }
    }

    // Vertical time step grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let t = 0; t <= T; t++) {
      const x = padLeft + t * cellW;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
    }

    // Spike markers
    for (let t = 0; t < T; t++) {
      for (let n = 0; n < N; n++) {
        if (raster[t][n] > 0.5) {
          const x = padLeft + t * cellW + cellW * 0.2;
          const y = padTop + n * cellH + cellH * 0.18;
          ctx.fillStyle = layer === "h1" ? "#38bdf8" : "#34d399";
          ctx.fillRect(x, y, Math.max(3, cellW * 0.6), Math.max(2, cellH * 0.64));
        }
      }
    }

    // Axes tick labels
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    for (let t = 0; t < T; t += 2) {
      const x = padLeft + (t + 0.5) * cellW;
      ctx.fillText(String(t), x, padTop + plotH + 14);
    }

    // X-axis title
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.fillText("Time Step t (0–19)", padLeft + plotW / 2, height - 6);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    const step = N > 20 ? 4 : 2;
    for (let n = 0; n < N; n += step) {
      const y = padTop + (n + 0.7) * cellH;
      ctx.fillText(String(n), padLeft - 10, y);
    }

    // Y-axis title (rotated)
    ctx.save();
    ctx.translate(14, padTop + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.fillText(`${layer} Neuron Index (0–${N - 1})`, 0, 0);
    ctx.restore();
  }, [layer, mask, raster]);

  const totalSpikes = raster.reduce(
    (acc, row) => acc + row.reduce((s, v) => s + (v > 0.5 ? 1 : 0), 0),
    0
  );

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>SNN Spike Raster Plot ({layer})</h3>
          <p className="card-sub">
            Firing activity of {layer === "h1" ? "32 h1" : "16 h2"} LIF neurons across 20 time steps ({totalSpikes} total spikes)
          </p>
        </div>
        <div className="tab-group">
          <button
            type="button"
            className={`tab-btn ${layer === "h1" ? "active" : ""}`}
            onClick={() => setLayer("h1")}
          >
            h1 (32)
          </button>
          <button
            type="button"
            className={`tab-btn ${layer === "h2" ? "active" : ""}`}
            onClick={() => setLayer("h2")}
          >
            h2 (16)
          </button>
        </div>
      </div>
      <canvas ref={canvasRef} width={520} height={240} className="raster-canvas" />
      <div className="legend-row">
        <span className="legend-item">
          <span className="dot dot-cyan" /> Spike = 1
        </span>
        <span className="legend-item">
          <span className="dot dot-red" /> Lesioned neuron (silenced)
        </span>
      </div>
    </div>
  );
};

