import React, { useCallback, useEffect, useState } from "react";
import { fetchSamples, runSweep, simulateLesion } from "./api/client";
import { ControlPanel } from "./components/ControlPanel";
import { DecayCurve } from "./components/DecayCurve";
import { NetworkGraph } from "./components/NetworkGraph";
import { SpikeRaster } from "./components/SpikeRaster";
import type { SampleItem, SimulateResponse, SweepResponse } from "./types";

const SWEEP_LEVELS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5];

export const App: React.FC = () => {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<number | null>(0);
  const [customImage, setCustomImage] = useState<number[] | null>(null);

  const [killedH1, setKilledH1] = useState<number[]>([]);
  const [killedH2, setKilledH2] = useState<number[]>([]);
  const [severEdges, setSeverEdges] = useState<[number, number][]>([]);
  const [globalStrokePct, setGlobalStrokePct] = useState<number>(0.0);
  const [noiseStd, setNoiseStd] = useState<number>(0.0);
  const [seed, setSeed] = useState<number>(42);
  const [severMode, setSeverMode] = useState<boolean>(false);

  const [simResult, setSimResult] = useState<SimulateResponse | null>(null);
  const [sweepResult, setSweepResult] = useState<SweepResponse | null>(null);
  const [isSweeping, setIsSweeping] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchSamples(12)
      .then((items) => {
        if (!cancelled) {
          setSamples(items);
          if (items.length > 0) {
            setSelectedSampleId(items[0].id);
          }
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load samples");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    simulateLesion({
      sample_id: customImage ? null : selectedSampleId,
      custom_image: customImage,
      killed_h1: killedH1,
      killed_h2: killedH2,
      sever_h1_to_h2: severEdges,
      global_stroke_pct: globalStrokePct,
      noise_std: noiseStd,
      seed,
    })
      .then((res) => {
        if (!cancelled) {
          setSimResult(res);
          setError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Simulation failed");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    selectedSampleId,
    customImage,
    killedH1,
    killedH2,
    severEdges,
    globalStrokePct,
    noiseStd,
    seed,
  ]);

  const handleRunSweep = useCallback(() => {
    setIsSweeping(true);
    runSweep({
      levels: SWEEP_LEVELS,
      noise_std: noiseStd,
      seed,
    })
      .then((res) => {
        setSweepResult(res);
        setError(null);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : "Sweep failed");
      })
      .finally(() => {
        setIsSweeping(false);
      });
  }, [noiseStd, seed]);

  useEffect(() => {
    handleRunSweep();
  }, [handleRunSweep]);

  const handleToggleH1 = (idx: number) => {
    setKilledH1((prev) =>
      prev.includes(idx) ? prev.filter((id) => id !== idx) : [...prev, idx]
    );
  };

  const handleToggleH2 = (idx: number) => {
    setKilledH2((prev) =>
      prev.includes(idx) ? prev.filter((id) => id !== idx) : [...prev, idx]
    );
  };

  const handleToggleSeverEdge = (h1Idx: number, h2Idx: number) => {
    setSeverEdges((prev) => {
      const exists = prev.some(([a, b]) => a === h1Idx && b === h2Idx);
      if (exists) {
        return prev.filter(([a, b]) => !(a === h1Idx && b === h2Idx));
      }
      return [...prev, [h1Idx, h2Idx]];
    });
  };

  const handleResetHeal = () => {
    setKilledH1([]);
    setKilledH2([]);
    setSeverEdges([]);
    setGlobalStrokePct(0.0);
    setNoiseStd(0.0);
    setSeverMode(false);
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div>
          <h1>Brain Lesion &amp; Stroke Explorer</h1>
          <p className="subtitle">
            Real-time non-destructive ablation, stroke masking &amp; noise robustness: Dense MLP vs. LIF SNN
          </p>
        </div>
        {simResult && (
          <div className="metrics-strip">
            <div className="metric-pill">
              <span className="metric-label">MLP Batch Acc</span>
              <strong className="metric-mlp">
                {(simResult.batch_accuracy.mlp * 100).toFixed(1)}%
              </strong>
            </div>
            <div className="metric-pill">
              <span className="metric-label">SNN Batch Acc</span>
              <strong className="metric-snn">
                {(simResult.batch_accuracy.snn * 100).toFixed(1)}%
              </strong>
            </div>
          </div>
        )}
      </header>

      {error && <div className="error-banner">{error}</div>}

      <main className="main-layout">
        <ControlPanel
          samples={samples}
          selectedSampleId={selectedSampleId}
          customImage={customImage}
          globalStrokePct={globalStrokePct}
          noiseStd={noiseStd}
          seed={seed}
          killedH1Count={killedH1.length}
          killedH2Count={killedH2.length}
          severedCount={severEdges.length}
          severMode={severMode}
          isSweeping={isSweeping}
          onSelectSample={(id) => {
            setCustomImage(null);
            setSelectedSampleId(id);
          }}
          onSendCustomImage={(pixels) => setCustomImage(pixels)}
          onChangeStrokePct={setGlobalStrokePct}
          onChangeNoiseStd={setNoiseStd}
          onChangeSeed={setSeed}
          onRandomizeSeed={() => setSeed(Math.floor(Math.random() * 100000))}
          onResetHeal={handleResetHeal}
          onRunSweep={handleRunSweep}
          onToggleSeverMode={() => setSeverMode((m) => !m)}
        />

        <section className="visual-pane">
          {simResult ? (
            <>
              <NetworkGraph
                mlp={simResult.mlp}
                snn={simResult.snn}
                masks={simResult.masks}
                severedEdges={severEdges}
                severMode={severMode}
                onToggleH1={handleToggleH1}
                onToggleH2={handleToggleH2}
                onToggleSeverEdge={handleToggleSeverEdge}
              />

              <div className="bottom-grid">
                <SpikeRaster
                  rasterH1={simResult.snn.raster_h1}
                  rasterH2={simResult.snn.raster_h2}
                  maskH1={simResult.masks.h1}
                  maskH2={simResult.masks.h2}
                />
                <DecayCurve
                  sweep={sweepResult}
                  activeStrokePct={globalStrokePct}
                  currentBatchAcc={simResult.batch_accuracy}
                />
              </div>
            </>
          ) : (
            <div className="loading-card">Loading simulation state...</div>
          )}
        </section>
      </main>
    </div>
  );
};

export default App;

