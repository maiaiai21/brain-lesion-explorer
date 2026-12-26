from __future__ import annotations

import torch
from fastapi.testclient import TestClient

from app.main import app, load_artifacts, state
from app.masking import LesionConfig


def test_baseline_and_non_destructive_lesioning() -> None:
    load_artifacts()
    assert state.mlp is not None
    assert state.snn is not None
    assert state.test_images is not None
    assert state.test_labels is not None

    fc1_before = state.mlp.fc1.weight.clone()
    fc2_before = state.mlp.fc2.weight.clone()
    snn_fc2_before = state.snn.fc2.weight.clone()

    with torch.inference_mode():
        base_mlp = state.mlp(state.test_images, lesion=LesionConfig())
        base_snn = state.snn(state.test_images, lesion=LesionConfig())
        base_mlp_acc = float((base_mlp.argmax(dim=-1) == state.test_labels).float().mean().item())
        base_snn_acc = float((base_snn.argmax(dim=-1) == state.test_labels).float().mean().item())

        assert base_mlp_acc >= 0.85
        assert base_snn_acc >= 0.85

        # Kill all neurons in h1 -> zeroes h1 activations/spikes
        kill_all = LesionConfig(killed_h1=list(range(32)), sever_h1_to_h2=[(0, 0), (3, 2)])
        mlp_killed = state.mlp.forward_with_details(state.test_images[:1], lesion=kill_all)
        snn_killed = state.snn.forward_with_details(state.test_images[:1], lesion=kill_all)

        assert torch.all(mlp_killed["h1"] == 0.0)
        assert torch.all(snn_killed["rates_h1"] == 0.0)
        assert torch.all(snn_killed["raster_h1"] == 0.0)

        # Weights must never be mutated
        assert torch.equal(state.mlp.fc1.weight, fc1_before)
        assert torch.equal(state.mlp.fc2.weight, fc2_before)
        assert torch.equal(state.snn.fc2.weight, snn_fc2_before)

        # Subsequent reset restores baseline predictions
        restored_mlp = state.mlp(state.test_images, lesion=LesionConfig())
        restored_snn = state.snn(state.test_images, lesion=LesionConfig())
        assert torch.equal(restored_mlp.argmax(dim=-1), base_mlp.argmax(dim=-1))
        assert torch.equal(restored_snn.argmax(dim=-1), base_snn.argmax(dim=-1))


def test_api_endpoints() -> None:
    with TestClient(app) as client:
        samples_resp = client.get("/api/samples?limit=12")
        assert samples_resp.status_code == 200
        samples = samples_resp.json()["samples"]
        assert len(samples) == 12
        assert len(samples[0]["pixels"]) == 14
        assert len(samples[0]["pixels"][0]) == 14

        sim_resp = client.post(
            "/api/simulate",
            json={
                "sample_id": 0,
                "custom_image": None,
                "killed_h1": [0, 4],
                "killed_h2": [],
                "sever_h1_to_h2": [[4, 2]],
                "global_stroke_pct": 0.2,
                "noise_std": 0.0,
                "seed": 42,
            },
        )
        assert sim_resp.status_code == 200
        data = sim_resp.json()
        assert len(data["mlp"]["probs"]) == 10
        assert len(data["mlp"]["h1"]) == 32
        assert len(data["mlp"]["h2"]) == 16
        assert len(data["snn"]["spike_counts"]) == 10
        assert len(data["snn"]["rates_h1"]) == 32
        assert len(data["snn"]["rates_h2"]) == 16
        assert len(data["snn"]["raster_h1"]) == 20
        assert len(data["snn"]["raster_h1"][0]) == 32
        assert len(data["snn"]["raster_h2"]) == 20
        assert len(data["snn"]["raster_h2"][0]) == 16
        assert len(data["masks"]["h1"]) == 32
        assert len(data["masks"]["h2"]) == 16
        assert data["masks"]["h1"][0] == 0.0
        assert data["masks"]["h1"][4] == 0.0
        assert 0.0 <= data["batch_accuracy"]["mlp"] <= 1.0
        assert 0.0 <= data["batch_accuracy"]["snn"] <= 1.0

        sweep_resp = client.post(
            "/api/sweep",
            json={
                "levels": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
                "noise_std": 0.0,
                "seed": 42,
            },
        )
        assert sweep_resp.status_code == 200
        sweep_data = sweep_resp.json()
        assert len(sweep_data["levels"]) == 11
        assert len(sweep_data["mlp_acc"]) == 11
        assert len(sweep_data["snn_acc"]) == 11

