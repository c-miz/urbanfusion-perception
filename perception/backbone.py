"""T4-only UrbanFusion, adapted from DominikM198/UrbanFusion (MIT).

The coordinate token is zero before the positional embedding is added.
It stays in the attention sequence and participates in mean pooling.
"""

import torch
from torch import nn
from torch.nn import functional as F

DIMS = (768, 384, 2304, 384)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 3 * 768)
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        n, l, _ = x.shape
        q, k, v = self.qkv(x).reshape(n, l, 3, 8, 96).permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v)
        return self.proj(h.transpose(1, 2).reshape(n, l, 768))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Backbone(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.sensors = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 768), nn.LayerNorm(768), nn.GELU()) for d in DIMS
        )
        self.blocks = nn.Sequential(Block())
        self.positional_embedding = nn.Parameter(torch.zeros(1, 5, 768))
        self.load_state_dict(state, strict=True)

    def forward(self, batch):
        tokens = [torch.zeros_like(batch[0])]
        tokens.extend(m(x) for m, x in zip(self.sensors, batch))
        return self.blocks(torch.stack(tokens, 1) + self.positional_embedding).mean(1)


class Detail(nn.Module):
    """Project the fine-tuned fusion features and sensor-specific detail bases."""

    def __init__(self, info):
        super().__init__()
        self.rank = info["rank"]
        self.weight = info["weight"]
        self.register_buffer("rotation", info["params"]["rotation"])
        for key, values in info["params"].items():
            if key == "rotation":
                continue
            for j, v in enumerate(values):
                self.register_buffer(f"{key}_{j}", v)

    def project(self, h, key, width):
        mu, A, e = [getattr(self, f"{key}_{j}") for j in range(3)]
        return ((h - mu) @ A[:, :width]) / e[:width].sum().sqrt().clamp_min(1e-8)

    def forward(self, h, batch):
        base = self.project(h, "uf_0", self.rank)
        total = 768 - self.rank
        sizes = [round(total * a / 100) for a in (66, 18, 12, 4)]
        sizes[0] += total - sum(sizes)
        parts = []
        for i, (raw, n) in enumerate(zip(batch, sizes), 1):
            x = raw[:, -768:] if i == 3 else raw
            parts.append((n / total) ** 0.5 * self.project(x, f"raw_{i}", n))
        combined = torch.cat(
            [base * (1 - self.weight) ** 0.5, torch.cat(parts, 1) * self.weight**0.5], 1
        )
        return combined @ self.rotation
