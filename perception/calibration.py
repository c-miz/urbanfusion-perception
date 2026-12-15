"""Target city adjustment. Fit only on labelled training rows, with separate L2 penalties."""

import torch
import numpy as np


class Shrinkage:
    def __init__(self, variant="full"):
        if variant not in ["full", "city", "plain", "scale"]:
            raise ValueError(variant)
        self.variant = variant

    def matrix(self, x, city, pred):
        keys = np.asarray(city).astype(str)
        cols = [x.new_ones(len(x), 1) / 1200**0.5]
        if self.variant != "city":
            cols.append((x - self.mean) / self.sd / 100000**0.5)
        if self.variant != "plain":
            code = keys[:, None] == self.names[None, :]
            cols.append(
                torch.as_tensor(code, device=x.device, dtype=x.dtype) / 300**0.5
            )
        if self.variant == "scale":
            cols.append((pred - self.m) / self.s / 3000**0.5)
        return torch.cat(cols, 1)

    def fit(self, x, city, err, pred):
        self.names = np.unique(np.asarray(city).astype(str))
        self.mean = x.mean(0)
        self.sd = x.std(0, unbiased=False).clamp_min(1.0e-6)
        self.m = pred.mean(0)
        self.s = pred.std(0, unbiased=False).clamp_min(1.0e-6)
        A = self.matrix(x, city, pred)
        gram = A.T @ A
        gram.diagonal().add_(1.0)
        self.W = torch.linalg.solve(gram, A.T @ err)
        return self

    def adjust(self, x, city, pred):
        return self.matrix(x, city, pred) @ self.W
