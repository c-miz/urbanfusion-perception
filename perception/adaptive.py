"""A multi-view regressor with a per-location, per-target simplex gate and matched ablations."""

import torch
from torch import nn
import torch.nn.functional as F

TAGS9 = ["svi_matched", "joint", "constant", "adaptive", "adaptive_norm"]


def features9(x, tag):
    s, c, u, r = [x[k] for k in ("s", "shared", "u", "residual")]
    if tag == "svi_matched":
        return [s, s, s]
    return [s if tag == "joint" else r, c, u]


class Adaptive(nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.18),
                    nn.Linear(768, 192, bias=False),
                    nn.BatchNorm1d(192),
                    nn.GELU(),
                    nn.Dropout(0.40),
                    nn.Linear(192, 96, bias=False),
                    nn.BatchNorm1d(96),
                    nn.GELU(),
                )
                for _ in range(3)
            ]
        )
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Dropout(0.25), nn.Linear(96, 6)) for _ in range(3)]
        )
        self.gate = nn.Sequential(nn.Linear(288, 48), nn.GELU(), nn.Linear(48, 18))
        self.offset = nn.Parameter(torch.zeros((1, 3, 6)))
        self.merge = nn.Sequential(nn.Dropout(0.35), nn.Linear(288, 6))

    def forward(self, x):
        z = [layer(v) for layer, v in zip(self.layers, x)]
        h = torch.cat(z, 1)
        gate = self.gate(h).view(-1, 3, 6)
        if self.tag == "constant":
            gate = gate * 0.0
        w = torch.softmax(gate + self.offset, dim=1)
        e = torch.stack([m(f) for m, f in zip(self.experts, z)], 1)
        return (e * w).sum(1) + 0.35 * self.merge(h), e, w


def preprocess(x, tag, norm):
    out = []
    for v, z in zip(features9(x, tag), norm):
        q = ((v - z[0]) / z[1]).clamp(-6.0, 6.0)
        if tag == "adaptive_norm":
            q = F.normalize(q, dim=1) * 768**0.5
        out.append(q)
    return out


@torch.no_grad()
def infer9(model, xx):
    preds = []
    weights = []
    for i in range(0, len(xx[0]), 1024):
        p, e, w = model([a[i : i + 1024] for a in xx])
        preds.append(p)
        weights.append(w)
    return torch.cat(preds), torch.cat(weights)
