from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.masking import LesionConfig
from app.models import DenseMLP, SpikingLIFNet
from app.schemas import (
    BatchAccuracyResult,
    MasksResult,
    MLPResult,
    SampleItem,
    SamplesResponse,
    SimulateRequest,
    SimulateResponse,
    SNNResult,
    SweepRequest,
    SweepResponse,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class AppState:
    def __init__(self) -> None:
        self.mlp: DenseMLP | None = None
        self.snn: SpikingLIFNet | None = None
        self.test_images: torch.Tensor | None = None
        self.test_labels: torch.Tensor | None = None
        self.sweep_cache: dict[tuple[tuple[float, ...], float, int], SweepResponse] = {}


state = AppState()


def load_artifacts() -> None:
    mlp_path = ARTIFACTS_DIR / "mlp_weights.pth"
    snn_path = ARTIFACTS_DIR / "snn_weights.pth"
    subset_path = ARTIFACTS_DIR / "test_subset.pt"

    if not (mlp_path.exists() and snn_path.exists() and subset_path.exists()):
        raise RuntimeError(
            f"Missing artifacts in {ARTIFACTS_DIR}. Run `python -m app.train` first."
        )

    mlp = DenseMLP()
    mlp.load_state_dict(torch.load(mlp_path, map_location="cpu", weights_only=True))
    mlp.eval()

    snn = SpikingLIFNet()
    snn.load_state_dict(torch.load(snn_path, map_location="cpu", weights_only=True))
    snn.eval()

    subset: dict[str, Any] = torch.load(subset_path, map_location="cpu", weights_only=True)
    state.mlp = mlp
    state.snn = snn
    state.test_images = subset["images"].to(torch.float32)
    state.test_labels = subset["labels"].to(torch.long)
    state.sweep_cache.clear()


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Brain Lesion & Stroke Explorer API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_loaded() -> tuple[DenseMLP, SpikingLIFNet, torch.Tensor, torch.Tensor]:
    if (
        state.mlp is None
        or state.snn is None
        or state.test_images is None
        or state.test_labels is None
    ):
        load_artifacts()
    assert state.mlp is not None
    assert state.snn is not None
    assert state.test_images is not None
    assert state.test_labels is not None
    return state.mlp, state.snn, state.test_images, state.test_labels


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/samples", response_model=SamplesResponse)
def get_samples(limit: int = Query(default=12, ge=1, le=200)) -> SamplesResponse:
    _, _, images, labels = _ensure_loaded()
    count = min(limit, images.size(0))
    items: list[SampleItem] = []
    for idx in range(count):
        pixels = images[idx].view(14, 14).tolist()
        items.append(SampleItem(id=idx, label=int(labels[idx].item()), pixels=pixels))
    return SamplesResponse(samples=items)


@app.post("/api/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest) -> SimulateResponse:
    mlp, snn, test_images, test_labels = _ensure_loaded()

    if req.custom_image is not None:
        x_single = torch.tensor(req.custom_image, dtype=torch.float32).clamp(0.0, 1.0).view(1, 196)
    else:
        sid = 0 if req.sample_id is None else req.sample_id
        if sid < 0 or sid >= test_images.size(0):
            raise HTTPException(status_code=400, detail=f"sample_id must be in [0, {test_images.size(0) - 1}]")
        x_single = test_images[sid : sid + 1]

    lesion = LesionConfig(
        killed_h1=req.killed_h1,
        killed_h2=req.killed_h2,
        sever_h1_to_h2=req.sever_h1_to_h2,
        global_stroke_pct=req.global_stroke_pct,
        noise_std=req.noise_std,
        seed=req.seed,
    )

    with torch.inference_mode():
        mlp_out = mlp.forward_with_details(x_single, lesion=lesion)
        snn_out = snn.forward_with_details(x_single, lesion=lesion)

        # Batch accuracy on the 200-sample test subset under the exact same LesionConfig
        mlp_batch_logits = mlp(test_images, lesion=lesion)
        snn_batch_counts = snn(test_images, lesion=lesion)

    mlp_acc = float((mlp_batch_logits.argmax(dim=-1) == test_labels).float().mean().item())
    snn_acc = float((snn_batch_counts.argmax(dim=-1) == test_labels).float().mean().item())

    return SimulateResponse(
        mlp=MLPResult(
            pred=int(mlp_out["probs"][0].argmax().item()),
            probs=[float(v) for v in mlp_out["probs"][0].tolist()],
            h1=[float(v) for v in mlp_out["h1"][0].tolist()],
            h2=[float(v) for v in mlp_out["h2"][0].tolist()],
        ),
        snn=SNNResult(
            pred=int(snn_out["spike_counts"][0].argmax().item()),
            spike_counts=[float(v) for v in snn_out["spike_counts"][0].tolist()],
            rates_h1=[float(v) for v in snn_out["rates_h1"][0].tolist()],
            rates_h2=[float(v) for v in snn_out["rates_h2"][0].tolist()],
            raster_h1=[[float(x) for x in row] for row in snn_out["raster_h1"].tolist()],
            raster_h2=[[float(x) for x in row] for row in snn_out["raster_h2"].tolist()],
        ),
        masks=MasksResult(
            h1=[float(v) for v in mlp_out["mask_h1"][0].tolist()],
            h2=[float(v) for v in mlp_out["mask_h2"][0].tolist()],
        ),
        batch_accuracy=BatchAccuracyResult(
            mlp=mlp_acc,
            snn=snn_acc,
        ),
    )


@app.post("/api/sweep", response_model=SweepResponse)
def sweep(req: SweepRequest) -> SweepResponse:
    mlp, snn, test_images, test_labels = _ensure_loaded()

    cache_key = (tuple(float(lv) for lv in req.levels), float(req.noise_std), int(req.seed))
    if cache_key in state.sweep_cache:
        return state.sweep_cache[cache_key]

    mlp_accs: list[float] = []
    snn_accs: list[float] = []

    with torch.inference_mode():
        for lv in req.levels:
            clamped = max(0.0, min(0.5, float(lv)))
            lesion = LesionConfig(
                global_stroke_pct=clamped,
                noise_std=req.noise_std,
                seed=req.seed,
            )
            mlp_logits = mlp(test_images, lesion=lesion)
            snn_counts = snn(test_images, lesion=lesion)

            mlp_accs.append(float((mlp_logits.argmax(dim=-1) == test_labels).float().mean().item()))
            snn_accs.append(float((snn_counts.argmax(dim=-1) == test_labels).float().mean().item()))

    res = SweepResponse(
        levels=[float(lv) for lv in req.levels],
        mlp_acc=mlp_accs,
        snn_acc=snn_accs,
    )
    state.sweep_cache[cache_key] = res
    return res

