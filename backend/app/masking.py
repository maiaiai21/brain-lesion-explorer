from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

import torch


@dataclass
class LesionConfig:
    """Non-destructive lesion and stroke perturbation configuration."""

    killed_h1: list[int] = field(default_factory=list)
    killed_h2: list[int] = field(default_factory=list)
    sever_h1_to_h2: list[tuple[int, int]] = field(default_factory=list)
    global_stroke_pct: float = 0.0
    noise_std: float = 0.0
    seed: int = 42


def make_neuron_mask(
    n_neurons: int,
    killed_ids: Sequence[int],
    stroke_pct: float,
    seed: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a binary 1.0/0.0 mask of shape [1, n_neurons].

    Explicit ``killed_ids`` are always 0.0. ``stroke_pct`` (0.0 to 0.5) zeroes
    ``round(n_neurons * stroke_pct)`` additional indices using a deterministic
    seeded RNG so MLP and SNN receive identical masks.
    """
    mask = torch.ones((1, n_neurons), dtype=torch.float32, device=device)

    valid_killed = {idx for idx in killed_ids if 0 <= idx < n_neurons}
    for idx in valid_killed:
        mask[0, idx] = 0.0

    clamped_pct = max(0.0, min(0.5, float(stroke_pct)))
    n_stroke = round(n_neurons * clamped_pct)
    if n_stroke > 0:
        available = [i for i in range(n_neurons) if i not in valid_killed]
        rng = random.Random(seed)
        k = min(n_stroke, len(available))
        for idx in rng.sample(available, k):
            mask[0, idx] = 0.0

    return mask


def get_severed_fc2_weight(
    fc2_weight: torch.Tensor,
    sever_h1_to_h2: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Return fc2 weight with specified (h1_idx, h2_idx) connections zeroed.

    Clones ``fc2_weight`` only when ``sever_h1_to_h2`` is non-empty so stored
    model weights are never mutated in place.
    """
    if not sever_h1_to_h2:
        return fc2_weight

    w = fc2_weight.clone()
    out_dim, in_dim = w.shape
    for pair in sever_h1_to_h2:
        if len(pair) != 2:
            continue
        h1_idx, h2_idx = int(pair[0]), int(pair[1])
        if 0 <= h1_idx < in_dim and 0 <= h2_idx < out_dim:
            w[h2_idx, h1_idx] = 0.0
    return w

