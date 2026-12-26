import React, { useCallback, useEffect, useRef, useState } from "react";

interface DrawPadProps {
  onSend: (flatPixels: number[]) => void;
  activeCustom: boolean;
}

const GRID_SIZE = 14;
const CANVAS_PX = 168; // 12px per cell

export const DrawPad: React.FC<DrawPadProps> = ({ onSend, activeCustom }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [grid, setGrid] = useState<number[]>(() => new Array(GRID_SIZE * GRID_SIZE).fill(0));
  const drawingRef = useRef(false);

  const renderGrid = useCallback((pixels: number[]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cellSize = CANVAS_PX / GRID_SIZE;
    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const val = pixels[y * GRID_SIZE + x];
        if (val > 0.01) {
          const lum = Math.round(val * 255);
          ctx.fillStyle = `rgb(${lum}, ${lum}, ${lum})`;
          ctx.fillRect(x * cellSize, y * cellSize, cellSize, cellSize);
        }
      }
    }

    // Subtle gridlines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i < GRID_SIZE; i++) {
      const p = i * cellSize;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, CANVAS_PX);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(CANVAS_PX, p);
      ctx.stroke();
    }
  }, []);

  useEffect(() => {
    renderGrid(grid);
  }, [grid, renderGrid]);

  const paintAt = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const gx = Math.floor(((clientX - rect.left) / rect.width) * GRID_SIZE);
    const gy = Math.floor(((clientY - rect.top) / rect.height) * GRID_SIZE);
    if (gx < 0 || gx >= GRID_SIZE || gy < 0 || gy >= GRID_SIZE) return;

    setGrid((prev) => {
      const next = [...prev];
      // Soft 3x3 brush kernel
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = gx + dx;
          const ny = gy + dy;
          if (nx >= 0 && nx < GRID_SIZE && ny >= 0 && ny < GRID_SIZE) {
            const dist = Math.abs(dx) + Math.abs(dy);
            const boost = dist === 0 ? 1.0 : dist === 1 ? 0.45 : 0.15;
            const idx = ny * GRID_SIZE + nx;
            next[idx] = Math.min(1.0, Math.max(next[idx], boost));
          }
        }
      }
      return next;
    });
  };

  const handleClear = () => {
    setGrid(new Array(GRID_SIZE * GRID_SIZE).fill(0));
  };

  return (
    <div className="drawpad-card">
      <div className="drawpad-header">
        <span>Draw Digit (14×14)</span>
        {activeCustom && <span className="badge-custom">Custom Active</span>}
      </div>
      <canvas
        ref={canvasRef}
        width={CANVAS_PX}
        height={CANVAS_PX}
        className="drawpad-canvas"
        onPointerDown={(e) => {
          drawingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          paintAt(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (drawingRef.current) {
            paintAt(e.clientX, e.clientY);
          }
        }}
        onPointerUp={() => {
          drawingRef.current = false;
        }}
        onPointerLeave={() => {
          drawingRef.current = false;
        }}
      />
      <div className="drawpad-actions">
        <button type="button" className="btn btn-secondary" onClick={handleClear}>
          Clear
        </button>
        <button type="button" className="btn btn-primary" onClick={() => onSend(grid)}>
          Send
        </button>
      </div>
    </div>
  );
};

