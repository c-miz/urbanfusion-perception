"""Eight independently parameterized subspaces of one 768-d perception encoder."""

import torch
from torch import nn
import torch.nn.functional as F

TAGS10 = ["street8", "urban8", "gate8", "shared8", "resid8"]


def inputs10(q, tag):
    if tag == "street8":
        return q["s"], q["s"]
    if tag == "resid8":
        return q["residual"], q["shared"]
    if tag == "shared8":
        return q["s"], q["shared"]
    return q["s"], q["u"]


class GroupLinear(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.w = nn.Parameter(torch.empty(8, d, k).uniform_(-(d**-0.5), d**-0.5))

    def forward(self, x):
        return torch.bmm(x.transpose(0, 1), self.w).transpose(0, 1)


class Parallel10(nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.first = GroupLinear(768, 192)
        self.side = GroupLinear(768, 192)
        self.bn1 = nn.BatchNorm1d(8 * 192)
        self.second = GroupLinear(192, 96)
        self.bn2 = nn.BatchNorm1d(768)
        self.last = GroupLinear(96, 6)
        self.bias = nn.Parameter(torch.zeros(8, 6))

    def forward(self, x, c, features=False):
        h = self.first(
            F.dropout(x[:, None, :].expand(-1, 8, -1), 0.18, training=self.training)
        )
        f = self.side(
            F.dropout(c[:, None, :].expand(-1, 8, -1), 0.30, training=self.training)
        )
        if self.tag == "gate8":
            scale = 0.50 * torch.sigmoid((h * f).mean(-1, keepdim=True) * 6)
        else:
            scale = 0.25
        z = h + scale * f
        z = F.gelu(self.bn1(z.flatten(1))).reshape(-1, 8, 192)
        z = self.second(F.dropout(z, 0.40, training=self.training))
        z = F.gelu(self.bn2(z.flatten(1)))
        if features:
            return z
        return (
            self.last(F.dropout(z.reshape(-1, 8, 96), 0.30, training=self.training))
            + self.bias
        )


def norm10(q, tag, norm):
    return tuple(
        ((x - z[0]) / z[1]).clamp(-6, 6) for x, z in zip(inputs10(q, tag), norm)
    )


@torch.no_grad()
def predict10(net, v, features=False):
    net.eval()
    return torch.cat(
        [
            net(*[a[i : i + 512] for a in v], features=features)
            for i in range(0, len(v[0]), 512)
        ]
    )
