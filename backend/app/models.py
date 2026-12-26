from __future__ import annotations

from typing import TypedDict

import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.masking import LesionConfig, get_severed_fc2_weight, make_neuron_mask

INPUT_DIM = 196
H1_DIM = 32
H2_DIM = 16
OUT_DIM = 10
NUM_STEPS = 20


class MLPDetailedOutput(TypedDict):
    logits: torch.Tensor
    probs: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor
    mask_h1: torch.Tensor
    mask_h2: torch.Tensor


class SNNDetailedOutput(TypedDict):
    spike_counts: torch.Tensor
    rates_h1: torch.Tensor
    rates_h2: torch.Tensor
    raster_h1: torch.Tensor
    raster_h2: torch.Tensor
    mask_h1: torch.Tensor
    mask_h2: torch.Tensor


def _build_masks(
    lesion: LesionConfig | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if lesion is None:
        return (
            torch.ones((1, H1_DIM), dtype=torch.float32, device=device),
            torch.ones((1, H2_DIM), dtype=torch.float32, device=device),
        )
    mask_h1 = make_neuron_mask(
        H1_DIM,
        lesion.killed_h1,
        lesion.global_stroke_pct,
        seed=lesion.seed,
        device=device,
    )
    mask_h2 = make_neuron_mask(
        H2_DIM,
        lesion.killed_h2,
        lesion.global_stroke_pct,
        seed=lesion.seed + 10007,
        device=device,
    )
    return mask_h1, mask_h2


def _make_noise_generator(
    lesion: LesionConfig | None,
    device: torch.device,
) -> torch.Generator | None:
    if lesion is None or lesion.noise_std <= 0.0:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(lesion.seed + 20011)
    return gen


class DenseMLP(nn.Module):
    """Standard 196 -> 32 -> 16 -> 10 ReLU MLP with non-destructive lesioning."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, H1_DIM)
        self.fc2 = nn.Linear(H1_DIM, H2_DIM)
        self.fc3 = nn.Linear(H2_DIM, OUT_DIM)

    def forward_with_details(
        self,
        x: torch.Tensor,
        lesion: LesionConfig | None = None,
    ) -> MLPDetailedOutput:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        mask_h1, mask_h2 = _build_masks(lesion, x.device)
        noise_std = lesion.noise_std if lesion is not None else 0.0
        gen = _make_noise_generator(lesion, x.device)

        cur1 = self.fc1(x)
        if noise_std > 0.0:
            noise1 = torch.randn(cur1.shape, generator=gen, device=cur1.device, dtype=cur1.dtype)
            cur1 = cur1 + noise1 * noise_std
        h1 = F.relu(cur1) * mask_h1

        w2 = (
            get_severed_fc2_weight(self.fc2.weight, lesion.sever_h1_to_h2)
            if lesion is not None
            else self.fc2.weight
        )
        cur2 = F.linear(h1, w2, self.fc2.bias)
        if noise_std > 0.0:
            noise2 = torch.randn(cur2.shape, generator=gen, device=cur2.device, dtype=cur2.dtype)
            cur2 = cur2 + noise2 * noise_std
        h2 = F.relu(cur2) * mask_h2

        logits = self.fc3(h2)
        probs = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "h1": h1,
            "h2": h2,
            "mask_h1": mask_h1,
            "mask_h2": mask_h2,
        }

    def forward(
        self,
        x: torch.Tensor,
        lesion: LesionConfig | None = None,
    ) -> torch.Tensor:
        return self.forward_with_details(x, lesion=lesion)["logits"]


class SpikingLIFNet(nn.Module):
    """196 -> 32 -> 16 -> 10 Leaky Integrate-and-Fire SNN using snnTorch."""

    def __init__(self, num_steps: int = NUM_STEPS, beta: float = 0.9) -> None:
        super().__init__()
        self.num_steps = num_steps
        spike_grad = surrogate.fast_sigmoid()

        self.fc1 = nn.Linear(INPUT_DIM, H1_DIM)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2 = nn.Linear(H1_DIM, H2_DIM)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc3 = nn.Linear(H2_DIM, OUT_DIM)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward_with_details(
        self,
        x: torch.Tensor,
        lesion: LesionConfig | None = None,
    ) -> SNNDetailedOutput:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        batch_size = x.size(0)
        device = x.device
        dtype = x.dtype

        mask_h1, mask_h2 = _build_masks(lesion, device)
        noise_std = lesion.noise_std if lesion is not None else 0.0
        gen = _make_noise_generator(lesion, device)

        w2 = (
            get_severed_fc2_weight(self.fc2.weight, lesion.sever_h1_to_h2)
            if lesion is not None
            else self.fc2.weight
        )

        # Fresh zero membrane states at the start of every forward pass
        mem1 = torch.zeros((batch_size, H1_DIM), device=device, dtype=dtype)
        mem2 = torch.zeros((batch_size, H2_DIM), device=device, dtype=dtype)
        mem3 = torch.zeros((batch_size, OUT_DIM), device=device, dtype=dtype)

        spk1_rec: list[torch.Tensor] = []
        spk2_rec: list[torch.Tensor] = []
        spk3_sum = torch.zeros((batch_size, OUT_DIM), device=device, dtype=dtype)
        spk1_sum = torch.zeros((batch_size, H1_DIM), device=device, dtype=dtype)
        spk2_sum = torch.zeros((batch_size, H2_DIM), device=device, dtype=dtype)

        base_cur1 = self.fc1(x)

        for _ in range(self.num_steps):
            cur1 = base_cur1
            if noise_std > 0.0:
                noise1 = torch.randn(cur1.shape, generator=gen, device=device, dtype=dtype)
                cur1 = cur1 + noise1 * noise_std
            spk1, mem1 = self.lif1(cur1, mem1)
            spk1 = spk1 * mask_h1
            mem1 = mem1 * mask_h1

            cur2 = F.linear(spk1, w2, self.fc2.bias)
            if noise_std > 0.0:
                noise2 = torch.randn(cur2.shape, generator=gen, device=device, dtype=dtype)
                cur2 = cur2 + noise2 * noise_std
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2 = spk2 * mask_h2
            mem2 = mem2 * mask_h2

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            spk1_sum = spk1_sum + spk1
            spk2_sum = spk2_sum + spk2
            spk3_sum = spk3_sum + spk3
            spk1_rec.append(spk1[0])
            spk2_rec.append(spk2[0])

        return {
            "spike_counts": spk3_sum,
            "rates_h1": spk1_sum / float(self.num_steps),
            "rates_h2": spk2_sum / float(self.num_steps),
            "raster_h1": torch.stack(spk1_rec, dim=0),
            "raster_h2": torch.stack(spk2_rec, dim=0),
            "mask_h1": mask_h1,
            "mask_h2": mask_h2,
        }

    def forward(
        self,
        x: torch.Tensor,
        lesion: LesionConfig | None = None,
    ) -> torch.Tensor:
        return self.forward_with_details(x, lesion=lesion)["spike_counts"]

