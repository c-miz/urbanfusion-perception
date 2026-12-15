"""Score the four PP2-M feature matrices in HDF5 row order."""

import argparse
import csv
from pathlib import Path
import h5py
import torch
from . import CityPerception, OUTCOMES
from .backbone import DIMS

KEYS = ("SVI", "sentinel2", "OSM", "POI")


def run(args):
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Choose a positive batch size and row count")
    model = CityPerception(args.weights, args.variant).to(args.device)
    with h5py.File(args.input, "r") as data:
        n = len(data[KEYS[0]])
        if not n or any(data[k].shape != (n, d) for k, d in zip(KEYS, DIMS)):
            raise ValueError("Invalid input feature dimensions")
        n = min(args.limit, n) if args.limit else n
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["row", *OUTCOMES])
            for i in range(0, n, args.batch):
                batch = [
                    torch.as_tensor(
                        data[k][i : min(i + args.batch, n)],
                        device=args.device,
                        dtype=torch.float32,
                    )
                    for k in KEYS
                ]
                scores = model(*batch)
                if not torch.isfinite(scores).all():
                    raise ValueError(f"Non-finite predictions in batch at row {i}")
                writer.writerows([i + j, *v] for j, v in enumerate(scores.tolist()))
    print(f"Wrote {n} rows to {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--limit", type=int)
    p.add_argument("--variant", choices=["full", "urban8", "equal"], default="full")
    p.add_argument("--weights", default="weights")
    run(p.parse_args())
