"""Extract just the tensors needed for the four-input perception model."""

import argparse
import hashlib
from pathlib import Path
import torch

CHECKPOINT_SHA256 = "e42a55db76e433a92098b272e25d2303b366be6bf27afe7d73075a9c33bccf52"
SENSORS = (
    "encoders.1.head.",
    "encoders.2.visual.head.",
    "encoders.3.head.",
    "encoders.4.head_projection.",
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(state):
    result = {}
    for key, value in state.items():
        k = key.removeprefix("model.")
        if k.startswith(("blocks.0.", "positional_embedding")):
            result[k] = value.detach().clone()
        for i, prefix in enumerate(SENSORS):
            if k.startswith(prefix):
                result["sensors." + str(i) + "." + k[len(prefix) :]] = (
                    value.detach().clone()
                )
    assert len(result) == 29
    return result


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def export(project, folder):
    folder.mkdir(exist_ok=True, parents=True)
    root = project / "outputs/anchor_transfer_v1"
    files = []

    def write(obj, name):
        dst = folder / name
        if dst.exists():
            raise FileExistsError(dst)
        torch.save(obj, dst)
        files.append(dst)
        print(name, dst.stat().st_size, flush=True)

    src = project / "checkpoints/UrbanFusion.ckpt"
    if digest(src) != CHECKPOINT_SHA256:
        raise ValueError("Unrecognized upstream checkpoint")
    state = torch.load(src, map_location="cpu", weights_only=False, mmap=True)[
        "state_dict"
    ]
    write(extract(state), "backbone.pt")
    del state
    delta = load(root / "phase7/delta.pt")
    params = {
        key: delta["params"][key]
        for key in ("rotation", "raw_1", "raw_2", "raw_3", "raw_4", "uf_0")
    }
    write(extract(delta["state"]), "adapted.pt")
    write(
        {
            "rank": delta["rank"],
            "weight": delta["weight"],
            "params": params,
            "heads": load(root / "phase8/heads.pt"),
        },
        "detail.pt",
    )
    net9 = {}
    net10 = {}
    for table, base, names in [
        (
            net9,
            root / "phase9/cache",
            ["svi_matched", "joint", "constant", "adaptive", "adaptive_norm"],
        ),
        (net10, root / "phase10", ["street8", "urban8", "gate8", "shared8", "resid8"]),
    ]:
        for name in names:
            m = load(base / (name + ".pt"))
            table[name] = {k: m[k] for k in ("state", "norm", "mu", "sd", "tag")}
    write(
        {"project": load(root / "phase9/projection.pt"), "experts": net9}, "context.pt"
    )
    write(
        {"experts": net10, "mix": load(root / "phase10/combination.pt")["mix10"]},
        "parallel.pt",
    )
    (folder / "SHA256SUMS").write_text(
        "".join(f"{digest(f)}  {f.name}\n" for f in files), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--out", type=Path, default=Path("weights"))
    args = parser.parse_args()
    export(args.project, args.out)
