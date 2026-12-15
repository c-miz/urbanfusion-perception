"""Source-city ridge and neural predictions used by the final combination."""

import torch
from torch import nn

OUTCOMES = (
    "cleaner_multicity",
    "depressing_multicity",
    "more_beautiful",
    "safer_multicity",
    "livelier_multicity",
    "wealthy_multicity",
)
SELECTORS = {
    "uf_mlp": ["original"],
    "svi_mlp": ["raw_svi"],
    "delta_mlp": ["delta"],
    "fusion": ["raw_svi", "delta", "rs", "osm", "poi"],
    "fusion_pair": ["raw_svi", "delta", "rs", "osm", "poi"],
}


class Head8(nn.Module):
    def __init__(self, dims):
        super().__init__()
        widths = [256] if len(dims) == 1 else [144, 48, 24, 24, 16]
        self.parts = nn.ModuleList([nn.Linear(d, n) for d, n in zip(dims, widths)])
        self.out = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.out(torch.cat([p(v) for p, v in zip(self.parts, x)], -1))


class PerceptionHeads(nn.Module):
    def __init__(self, obj):
        super().__init__()
        self.register_buffer("mu", obj["mu"])
        self.register_buffer("sd", obj["sd"])
        self.layers = nn.ModuleDict()
        for name, m in obj["heads"].items():
            net = Head8([len(obj["norm"][k][0]) for k in SELECTORS[name]])
            net.load_state_dict(m["state"], strict=True)
            self.layers[name] = net
        for k, (m, s) in obj["norm"].items():
            self.register_buffer("mean_" + k, m)
            self.register_buffer("std_" + k, s)
        self.linear = list(obj["ridge"])
        for name, rr in obj["ridge"].items():
            for j, t in enumerate(rr):
                self.register_buffer(name + str(j), t)
        self.mix = {}
        for tag, (names, w) in obj["blend"].items():
            self.register_buffer("mix_" + tag, w)
            self.mix[tag] = names
        self.eval()

    def forward(self, inputs):
        out = {}
        for k in self.linear:
            m, s, w, t = (getattr(self, k + str(j)) for j in range(4))
            out[k] = (inputs[k].double() - m) / s @ w + t
        x = {
            k: ((v - getattr(self, "mean_" + k)) / getattr(self, "std_" + k)).clamp(
                -6, 6
            )
            for k, v in inputs.items()
        }
        for name, net in self.layers.items():
            out[name] = net([x[k] for k in SELECTORS[name]]) * self.sd + self.mu
        for tag, names in self.mix.items():
            out[tag] = (
                torch.stack([out[k].double() for k in names], -1)
                * getattr(self, "mix_" + tag)
            ).sum(-1)
        return out
