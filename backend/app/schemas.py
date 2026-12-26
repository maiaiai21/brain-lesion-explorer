from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field


class SampleItem(BaseModel):
    id: int
    label: int
    pixels: list[list[float]]


class SamplesResponse(BaseModel):
    samples: list[SampleItem]


class SimulateRequest(BaseModel):
    sample_id: int | None = 0
    custom_image: Annotated[list[float], Field(min_length=196, max_length=196)] | None = None
    killed_h1: list[int] = Field(default_factory=list)
    killed_h2: list[int] = Field(default_factory=list)
    sever_h1_to_h2: list[tuple[int, int]] = Field(default_factory=list)
    global_stroke_pct: float = Field(default=0.0, ge=0.0, le=0.5)
    noise_std: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 42


class MLPResult(BaseModel):
    pred: int
    probs: list[float]
    h1: list[float]
    h2: list[float]


class SNNResult(BaseModel):
    pred: int
    spike_counts: list[float]
    rates_h1: list[float]
    rates_h2: list[float]
    raster_h1: list[list[float]]
    raster_h2: list[list[float]]


class MasksResult(BaseModel):
    h1: list[float]
    h2: list[float]


class BatchAccuracyResult(BaseModel):
    mlp: float
    snn: float


class SimulateResponse(BaseModel):
    mlp: MLPResult
    snn: SNNResult
    masks: MasksResult
    batch_accuracy: BatchAccuracyResult


class SweepRequest(BaseModel):
    levels: list[float] = Field(
        default_factory=lambda: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    )
    noise_std: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 42


class SweepResponse(BaseModel):
    levels: list[float]
    mlp_acc: list[float]
    snn_acc: list[float]

