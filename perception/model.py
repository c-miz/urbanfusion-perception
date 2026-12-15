"""Frozen models operating on four precomputed PP2-M feature matrices."""

from pathlib import Path
import torch
from torch import nn
from .backbone import Backbone, Detail, DIMS
from .heads import PerceptionHeads, OUTCOMES
from .adaptive import Adaptive, preprocess
from .parallel import Parallel10, TAGS10, norm10


class Projection(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer("matrix", m["map"])
        for name, norm in m["norm"].items():
            self.register_buffer("norm_" + name, norm)

    def forward(self, x):
        def z(k):
            a = getattr(self, "norm_" + k)
            return ((x[k] - a[0]) / a[1]).clamp(-8.0, 8.0)

        c = torch.cat(
            [z(k) / (x[k].shape[1] / 768.0) ** 0.5 for k in ("rs", "osm", "poi")], 1
        )
        shared = c @ self.matrix
        s = z("raw_svi")
        return dict(s=s, u=z("original"), shared=shared, residual=s - shared)


class Scorer(nn.Module):
    def __init__(self, m):
        super().__init__()
        tag = self.tag = m["tag"]
        self.net = Parallel10(tag) if tag in TAGS10 else Adaptive(tag)
        self.net.load_state_dict(m["state"], strict=True)
        for k in ["mu", "sd"]:
            self.register_buffer(k, m[k])
        self.register_buffer("norm", torch.stack(m["norm"]))
        self.eval()

    def forward(self, q, features=False):
        if self.tag in TAGS10:
            v = norm10(q, self.tag, self.norm)
            if features:
                return self.net(*v, features=True)
            p = self.net(*v).mean(1)
        else:
            p, _, _ = self.net(preprocess(q, self.tag, self.norm))
        return p * self.sd + self.mu


def mix(pred, names, weights):
    return (torch.stack([pred[k].double() for k in names], -1) * weights).sum(-1)


class CityPerception(nn.Module):
    """Load a frozen model. Variants: full (Mix10), equal (three heads), urban8."""

    def __init__(self, weights="weights", variant="full", parallel_path=None):
        super().__init__()
        if variant not in ("full", "equal", "urban8"):
            raise ValueError("variant must be full, equal or urban8")
        self.variant = variant

        def read(name):
            return torch.load(
                Path(weights) / (name + ".pt"), weights_only=True, map_location="cpu"
            )

        self.original = Backbone(read("backbone"))
        ctx = read("context")
        top = (
            read("parallel")
            if parallel_path is None
            else torch.load(parallel_path, weights_only=True, map_location="cpu")
        )
        self.projection = Projection(ctx["project"])
        tags = {
            "urban8": ["urban8"],
            "equal": ["street8", "urban8", "shared8"],
            "full": TAGS10,
        }[variant]
        self.experts = nn.ModuleDict()
        if variant == "full":
            self.adapted = Backbone(read("adapted"))
            info = read("detail")
            self.detail = Detail(info)
            self.heads = PerceptionHeads(info["heads"])
            for k, v in ctx["experts"].items():
                self.experts[k] = Scorer(v)
            self.names, w = top["mix"]
            if (
                w.shape != (6, len(self.names))
                or not torch.isfinite(w).all()
                or w.min() < 0
                or not torch.allclose(w.sum(1), w.new_ones(6))
            ):
                raise ValueError("Invalid six-task blend")
            self.register_buffer("blend", w)
        for k in tags:
            self.experts[k] = Scorer(top["experts"][k])
        self.eval()
        self.requires_grad_(False)

    def encode(self, batch):
        n = len(batch[0])
        if (
            n < 1
            or len(batch) != 4
            or any(
                z.shape != (n, d) or z.dtype != torch.float32
                for z, d in zip(batch, DIMS)
            )
        ):
            raise ValueError(
                "Expected four aligned float32 matrices with 768, 384, 2304 and 384 columns"
            )
        x = dict(zip(["raw_svi", "rs", "osm", "poi"], batch))
        x["original"] = self.original(batch)
        return x, self.projection(x)

    def previous(self, x, batch, q):
        x["delta"] = self.detail(self.adapted(batch), batch)
        pred = self.heads(x)
        for k, m in self.experts.items():
            if k not in TAGS10:
                pred[k] = m(q)
        return pred

    @torch.inference_mode()
    def forward(self, svi, rs, osm, poi, *, features=False, all_scores=False):
        batch = (svi, rs, osm, poi)
        x, q = self.encode(batch)
        if features:
            return self.experts["urban8"](q, features=True)
        pred = self.previous(x, batch, q) if self.variant == "full" else {}
        for k, m in self.experts.items():
            if k in TAGS10:
                pred[k] = m(q)
        if self.variant == "full":
            score = mix(pred, self.names, self.blend)
        elif self.variant == "equal":
            score = torch.stack([v.double() for v in pred.values()]).mean(0)
        else:
            score = pred["urban8"]
        if all_scores:
            return {**pred, self.variant: score}
        return score
