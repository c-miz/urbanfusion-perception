"""Compare every prediction with the original saved experiment in a local research workspace."""

from pathlib import Path
import argparse
import torch
import numpy as np
import h5py
from perception import CityPerception


def compare(root, device, folder, limit):
    h5 = (
        root
        / "h5_files/svi_data/place-pulse-2.0/01_06_2025_legendre_polys_10_bge-small-en-v1.5.h5"
    )
    records = root / "outputs/anchor_transfer_v1/phase10"
    model = CityPerception(folder).to(device)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    for split in ["transfer", "holdout"]:
        with np.load(records / (split + ".npz")) as a:
            rows = a["ids"]
            names = a["models"].tolist()
            ref = {k: a["pred"][:, :, names.index(k)] for k in ["mix10", "urban8"]}
            y = a["y"]
        with np.load(records / ("budget_" + split + ".npz")) as a:
            np.testing.assert_array_equal(a["ids"], rows)
            ref["equal"] = a["pred"][:, :, a["models"].tolist().index("multi_equal")]
        order = np.argsort(rows)[:limit]
        ids = rows[order]
        vals = {k: [] for k in ref}
        with h5py.File(h5, "r") as f:
            matrices = []
            for k in ["SVI", "sentinel2", "OSM", "POI"]:
                ds = f[k]
                parts = []
                for start in range(0, len(ds), 4096):
                    left, right = np.searchsorted(ids, [start, start + 4096])
                    if right > left:
                        parts.append(ds[start : start + 4096][ids[left:right] - start])
                matrices.append(
                    torch.as_tensor(np.concatenate(parts), dtype=torch.float32)
                )
        for start in range(0, len(ids), 256):
            batch = [v[start : start + 256].to(device) for v in matrices]
            pred = model(*batch, all_scores=True)
            vals["mix10"].append(pred["full"].cpu().numpy())
            vals["urban8"].append(pred["urban8"].cpu().numpy())
            vals["equal"].append(
                torch.stack(
                    [pred[k].double() for k in ["street8", "urban8", "shared8"]]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
        for name, col in vals.items():
            x = np.concatenate(col).astype(float)
            yy = y[order].astype(float)
            score = (
                100
                * (1 - ((x - yy) ** 2).sum(0) / ((yy - yy.mean(0)) ** 2).sum(0)).mean()
            )
            err = np.max(abs(x - ref[name][order]))
            print(
                split,
                len(x),
                name,
                "R2x100",
                round(score, 6),
                "max_absolute_error",
                err,
                flush=True,
            )
            np.testing.assert_allclose(x, ref[name][order], rtol=0, atol=5e-4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default="weights")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    compare(args.project, args.device, args.weights, args.limit)
