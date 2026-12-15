"""Download, or locally verify, the five model files associated with this version."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

REPO = "c-miz/urbanfusion-perception"
TAG = "v1.0.0"
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder, fetch=False):
    entries = [line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()]
    missing = []
    for wanted, name in entries:
        path = folder / name
        if path.is_file():
            if digest(path) != wanted:
                raise RuntimeError(
                    f"Unexpected checksum for {path}. Preserve custom weights in a separate directory."
                )
        else:
            missing.append((wanted, name))
    if missing:
        if not fetch:
            raise FileNotFoundError("Run python -m tools.weights --download first")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as d:
            cmd = ["gh", "release", "download", TAG, "--repo", REPO, "--dir", d]
            for _, name in missing:
                cmd.extend(["--pattern", name])
            subprocess.run(cmd, check=True)
            for wanted, name in missing:
                if digest(Path(d) / name) != wanted:
                    raise RuntimeError(f"Invalid release file {name}")
            for _, name in missing:
                (Path(d) / name).rename(folder / name)
    print(f"Verified {len(entries)} model files in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dir", type=Path, default=Path("weights"))
    args = parser.parse_args()
    verify(args.dir, args.download)
