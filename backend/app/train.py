from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.models import DenseMLP, SpikingLIFNet

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_dataloaders(batch_size: int = 128) -> tuple[DataLoader, DataLoader, datasets.MNIST]:
    transform = transforms.Compose([
        transforms.Resize((14, 14)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    return train_loader, test_loader, test_ds


def export_test_subset(test_ds: datasets.MNIST, n_samples: int = 200, seed: int = 42) -> None:
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(test_ds), generator=gen)[:n_samples]
    images = []
    labels = []
    for idx in indices.tolist():
        img, label = test_ds[idx]
        images.append(img.view(-1))
        labels.append(int(label))

    subset = {
        "images": torch.stack(images, dim=0).to(torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
    out_path = ARTIFACTS_DIR / "test_subset.pt"
    torch.save(subset, out_path)
    print(f"Saved test subset ({n_samples} samples) to {out_path}")


@torch.inference_mode()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.view(x.size(0), -1).to(device)
        y = y.to(device)
        out = model(x)
        preds = out.argmax(dim=-1)
        correct += int((preds == y).sum().item())
        total += y.size(0)
    return correct / max(1, total)


def train_mlp(
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 15,
) -> DenseMLP:
    model = DenseMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.view(x.size(0), -1).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)

        acc = evaluate_accuracy(model, test_loader, device)
        print(f"[MLP] Epoch {epoch:02d}/{epochs} | loss={total_loss / len(train_loader.dataset):.4f} | test_acc={acc:.4f}")

    return model


def train_snn(
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 15,
) -> SpikingLIFNet:
    model = SpikingLIFNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.view(x.size(0), -1).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            spike_counts = model(x)
            loss = criterion(spike_counts, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)

        acc = evaluate_accuracy(model, test_loader, device)
        print(f"[SNN] Epoch {epoch:02d}/{epochs} | loss={total_loss / len(train_loader.dataset):.4f} | test_acc={acc:.4f}")

    return model


def main() -> None:
    set_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_loader, test_loader, test_ds = get_dataloaders()
    export_test_subset(test_ds, n_samples=200, seed=42)

    mlp = train_mlp(train_loader, test_loader, device, epochs=15)
    mlp_acc = evaluate_accuracy(mlp, test_loader, device)
    torch.save(mlp.cpu().state_dict(), ARTIFACTS_DIR / "mlp_weights.pth")
    print(f"Saved mlp_weights.pth (full MNIST test acc: {mlp_acc:.4%})")

    snn = train_snn(train_loader, test_loader, device, epochs=15)
    snn_acc = evaluate_accuracy(snn, test_loader, device)
    torch.save(snn.cpu().state_dict(), ARTIFACTS_DIR / "snn_weights.pth")
    print(f"Saved snn_weights.pth (full MNIST test acc: {snn_acc:.4%})")


if __name__ == "__main__":
    main()

