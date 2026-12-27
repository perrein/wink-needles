"""Trains the model on images made by `images.py`, best on a graphics card.

    pip install torch numpy
    python train.py images.npz weights.npz

The answer is one of 100 positions. It is learned as a hill around the right one: a model that hesitates between
the two ends of a needle then picks one of them, instead of the middle of both.
"""

import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import log_softmax, pad

# Filters and step of each layer of 3 x 3. The last one, of 4 x 4, looks at the whole image.
LAYERS = [(16, 2), (32, 1), (48, 2), (64, 2)]
LAST = 48
POSITIONS = 100
HILL = 1.3
EPOCHS = 25
BATCH = 512


class Pad(nn.Module):
    """As TensorFlow does it."""

    def __init__(self, step):
        super().__init__()
        self.sides = (0, 1, 0, 1) if step == 2 else (1, 1, 1, 1)

    def forward(self, x):
        return pad(x, self.sides)


def build():
    layers, channels = [], 3
    for filters, step in LAYERS:
        layers += [Pad(step), nn.Conv2d(channels, filters, 3, step, bias=False), nn.BatchNorm2d(filters, momentum=0.05)]
        layers += [nn.ReLU()]
        channels = filters
    layers += [nn.Conv2d(channels, LAST, 4, bias=False), nn.BatchNorm2d(LAST, momentum=0.05), nn.ReLU()]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(LAST, POSITIONS))


def main():
    source, target = sys.argv[1:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    data = np.load(source)
    images, turns = (torch.from_numpy(data[name]).to(device) for name in ("images", "turns"))
    model = build().to(device)
    steps = len(images) // BATCH
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    rate = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, EPOCHS * steps, pct_start=0.1)
    positions = torch.arange(POSITIONS, device=device) / POSITIONS

    start = time.time()
    for epoch in range(EPOCHS):
        total, order = torch.zeros((), device=device), torch.randperm(len(images), device=device)
        for step in range(steps):
            chosen = order[step * BATCH :][:BATCH]
            pixels = images[chosen].permute(0, 3, 1, 2).float() / 255
            distance = (positions - turns[chosen][:, None] + 0.5) % 1 - 0.5
            hill = torch.exp(-((distance * POSITIONS / HILL) ** 2) / 2)
            hill /= hill.sum(1, keepdim=True)
            with torch.autocast(device, torch.bfloat16):
                answers = model(pixels)
            loss = -(hill * log_softmax(answers.float(), 1)).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            rate.step()
            total += loss.detach()
        print(f"{epoch + 1}/{EPOCHS}: {float(total) / steps:.4f}, {time.time() - start:.0f} s", flush=True)
    np.savez(target, **{name: value.cpu().numpy() for name, value in model.state_dict().items()})


if __name__ == "__main__":
    main()
