"""Refit the five parallel perception heads and the 18-way simplex blend.

Input is a PP2-M H5 file and a separate source-only train/dev split.
The pretrained encoders, shared map and earlier predictors stay frozen.
"""

import argparse
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from . import CityPerception
from .parallel import TAGS10, Parallel10, inputs10, norm10, predict10
from .predict import KEYS


def fit_blend(y, pred, names):
    bank = np.stack([pred[k] for k in names], axis=-1)
    weights = []
    m = len(names)
    for j in range(6):
        e = (bank[:, j] - y[:, j, None]) / y[:, j].std()
        cov = e.T @ e / len(e) + np.eye(m) * 0.001
        fit = minimize(
            lambda w: w @ cov @ w,
            np.ones(m) / m,
            jac=lambda w: 2 * cov @ w,
            method="SLSQP",
            bounds=[(0, 1)] * m,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1e-11},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        weights.append(fit.x)
    return torch.tensor(np.stack(weights))


def read_split(path):
    with np.load(path, allow_pickle=False) as f:
        tr = f["train_ids"]
        dev = f["dev_ids"]
        ids = np.concatenate([tr, dev])
        y = np.concatenate([f["train_y"], f["dev_y"]]).astype(float)
        if (
            "train_city" in f
            and "dev_city" in f
            and np.intersect1d(f["train_city"], f["dev_city"]).size
        ):
            raise ValueError("Overlapping source cities")
        if (
            len(tr) < 2
            or len(dev) < 2
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError(
                "Source train and dev must contain disjoint, unique H5 indices"
            )
        if (
            f["train_y"].shape != (len(tr), 6)
            or f["dev_y"].shape != (len(dev), 6)
            or not np.isfinite(y).all()
            or any((a.std(0) == 0).any() for a in (y[: len(tr)], y[len(tr) :]))
        ):
            raise ValueError(
                "Expected six aligned, nonconstant finite targets in each split"
            )
    return ids, len(tr), y


@torch.no_grad()
def prepare(h5, model, ids, n, device):
    order = np.argsort(ids)
    sorted_ids = ids[order]
    inverse = np.argsort(order)
    arrays = []
    with h5py.File(h5, "r") as src:
        for name in KEYS:
            ds = src[name]
            if sorted_ids[-1] >= len(ds):
                raise IndexError("Invalid H5 row")
            x = np.empty((len(ids), ds.shape[1]), dtype="f4")
            for st in range(0, len(ds), 4096):
                l, r = np.searchsorted(sorted_ids, [st, st + 4096])
                if r > l:
                    x[l:r] = ds[st : st + 4096][sorted_ids[l:r] - st]
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite entries in {name}")
            arrays.append(torch.as_tensor(x[inverse]))
    q = {}
    scores = {}
    for a, b in [(0, n), (n, len(ids))]:
        for i in range(a, b, 512):
            batch = [v[i : min(i + 512, b)].to(device) for v in arrays]
            x, part = model.encode(batch)
            for k, v in part.items():
                q.setdefault(k, []).append(v)
            if a == n:
                for k, v in model.previous(x, batch, part).items():
                    scores.setdefault(k, []).append(v.cpu().numpy())
    return {k: torch.cat(v) for k, v in q.items()}, {
        k: np.concatenate(v) for k, v in scores.items()
    }


def fit_head(tag, q, y, n, epochs):
    device = y.device
    truth = y[n:].cpu().numpy()
    mu = y[:n].mean(0).float()
    sd = y[:n].std(0).float()
    target = (y.float() - mu) / sd
    norm = [
        torch.stack([x[:n].mean(0), x[:n].std(0).clamp_min(1.0e-6)])
        for x in inputs10(q, tag)
    ]
    z = norm10(q, tag, norm)
    torch.manual_seed(91214)
    net = Parallel10(tag).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.03, fused=device.type == "cuda"
    )
    best = -np.inf
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(n, device=device)
        opt.param_groups[0]["lr"] = 0.002 * (0.55 + 0.45 * np.cos(epoch * np.pi / 18))
        chunks = list(order.split(512))
        if len(chunks[-1]) == 1:
            chunks[-2:] = [torch.cat(chunks[-2:])]
        for idx in chunks:
            pred = net(z[0][idx], z[1][idx])
            loss = 0.75 * (
                pred - target[idx, None, :]
            ).square().mean() + 0.25 * F.mse_loss(pred.mean(1), target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        p = (predict10(net, [v[n:] for v in z]).mean(1) * sd + mu).cpu().numpy()
        score = (
            100
            * (
                1 - ((p - truth) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)
            ).mean()
        )
        if score > best:
            best = score
            chosen = p
            state = dict(
                tag=tag,
                norm=[v.cpu() for v in norm],
                mu=mu.cpu(),
                sd=sd.cpu(),
                state={
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                },
                epoch=epoch + 1,
            )
    if not np.isfinite(best):
        raise RuntimeError(f"No finite validation score for {tag}")
    print(tag, state["epoch"], round(best, 5), flush=True)
    return state, chosen


def train(args):
    if not 1 <= args.epochs <= 18:
        raise ValueError("Pass 1 to 18 epochs")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(3)
    model = CityPerception(args.weights).to(device)
    ids, n, y = read_split(args.split)
    q, p = prepare(args.h5, model, ids, n, device)
    names = model.names
    del model
    targets = torch.as_tensor(y, device=device)
    experts = {}
    for tag in TAGS10:
        experts[tag], p[tag] = fit_head(tag, q, targets, n, args.epochs)
    w = fit_blend(y[n:], p, names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save({"experts": experts, "mix": (names, w)}, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h5", type=Path)
    ap.add_argument("split", type=Path)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--output", type=Path, default=Path("runs/parallel.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=18)
    train(ap.parse_args())
