import React, { useEffect, useRef } from "react";
import type { SampleItem } from "../types";
import { DrawPad } from "./DrawPad";

interface ControlPanelProps {
  samples: SampleItem[];
  selectedSampleId: number | null;
  customImage: number[] | null;
  globalStrokePct: number;
  noiseStd: number;
  seed: number;
  killedH1Count: number;
  killedH2Count: number;
  severedCount: number;
  severMode: boolean;
  isSweeping: boolean;
  onSelectSample: (id: number) => void;
  onSendCustomImage: (flatPixels: number[]) => void;
  onChangeStrokePct: (pct: number) => void;
  onChangeNoiseStd: (std: number) => void;
  onChangeSeed: (seed: number) => void;
  onRandomizeSeed: () => void;
  onResetHeal: () => void;
  onRunSweep: () => void;
  onToggleSeverMode: () => void;
}

const SampleThumb: React.FC<{
  sample: SampleItem;
  selected: boolean;
  onClick: () => void;
}> = ({ sample, selected, onClick }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const imgData = ctx.createImageData(14, 14);
    for (let y = 0; y < 14; y++) {
      for (let x = 0; x < 14; x++) {
        const val = Math.round(sample.pixels[y][x] * 255);
        const offset = (y * 14 + x) * 4;
        imgData.data[offset] = val;
        imgData.data[offset + 1] = val;
        imgData.data[offset + 2] = val;
        imgData.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [sample]);

  return (
    <button
      type="button"
      className={`sample-thumb ${selected ? "selected" : ""}`}
      onClick={onClick}
      title={`Sample #${sample.id} (Label: ${sample.label})`}
    >
      <canvas ref={canvasRef} width={14} height={14} className="sample-canvas" />
      <span className="sample-label">{sample.label}</span>
    </button>
  );
};

export const ControlPanel: React.FC<ControlPanelProps> = ({
  samples,
  selectedSampleId,
  customImage,
  globalStrokePct,
  noiseStd,
  seed,
  killedH1Count,
  killedH2Count,
  severedCount,
  severMode,
  isSweeping,
  onSelectSample,
  onSendCustomImage,
  onChangeStrokePct,
  onChangeNoiseStd,
  onChangeSeed,
  onRandomizeSeed,
  onResetHeal,
  onRunSweep,
  onToggleSeverMode,
}) => {
  return (
    <aside className="control-panel">
      <div className="panel-section">
        <h2 className="panel-title">Lesion &amp; Stroke Controls</h2>

        <label className="slider-label">
          <div className="slider-row">
            <span>Global Stroke Severity</span>
            <span className="mono-val">{Math.round(globalStrokePct * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.5}
            step={0.05}
            value={globalStrokePct}
            onChange={(e) => onChangeStrokePct(parseFloat(e.target.value))}
          />
          <span className="control-help">
            Randomly silences this percentage of hidden neurons in both networks using the stroke seed.
          </span>
        </label>

        <label className="slider-label">
          <div className="slider-row">
            <span>Synaptic / Current Noise (σ)</span>
            <span className="mono-val">{noiseStd.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={1.0}
            step={0.05}
            value={noiseStd}
            onChange={(e) => onChangeNoiseStd(parseFloat(e.target.value))}
          />
          <span className="control-help">
            Injects zero-mean Gaussian noise (std σ) into hidden-layer currents and pre-activations.
          </span>
        </label>

        <div className="seed-row">
          <label className="seed-label">
            <span>Stroke Seed</span>
            <input
              type="number"
              className="seed-input"
              value={seed}
              onChange={(e) => {
                const parsed = parseInt(e.target.value, 10);
                onChangeSeed(Number.isNaN(parsed) ? 0 : parsed);
              }}
            />
          </label>
          <button type="button" className="btn btn-secondary" onClick={onRandomizeSeed}>
            Randomize Stroke Seed
          </button>
        </div>

        <div className="button-grid">
          <button
            type="button"
            className={`btn ${severMode ? "btn-warning" : "btn-secondary"}`}
            onClick={onToggleSeverMode}
          >
            {severMode ? "Sever Edge: ON" : "Sever Edge Mode"}
          </button>
          <button type="button" className="btn btn-danger" onClick={onResetHeal}>
            Reset / Heal
          </button>
        </div>

        <button
          type="button"
          className="btn btn-primary btn-full"
          onClick={onRunSweep}
          disabled={isSweeping}
        >
          {isSweeping ? "Running Decay Sweep..." : "Run Decay Sweep"}
        </button>

        <div className="lesion-summary">
          <span>Killed h1: {killedH1Count}</span>
          <span>Killed h2: {killedH2Count}</span>
          <span>Severed edges: {severedCount}</span>
        </div>
      </div>

      <div className="panel-section">
        <h3 className="panel-subtitle">MNIST Test Samples (14×14)</h3>
        <div className="samples-strip">
          {samples.map((s) => (
            <SampleThumb
              key={s.id}
              sample={s}
              selected={customImage === null && selectedSampleId === s.id}
              onClick={() => onSelectSample(s.id)}
            />
          ))}
        </div>
      </div>

      <div className="panel-section">
        <DrawPad onSend={onSendCustomImage} activeCustom={customImage !== null} />
      </div>
    </aside>
  );
};

