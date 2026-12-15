"""End-to-end IO check on artificial features. No research data used."""

import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import h5py
import numpy as np
import torch
from perception import CityPerception
from perception.backbone import DIMS
from perception.predict import KEYS, run
from perception.train import train, read_split


class TrainingTests(unittest.TestCase):
    def test_retrain_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h5 = root / "test.h5"
            split = root / "split.npz"
            new = root / "new.pt"
            g = np.random.default_rng(9)
            with h5py.File(h5, "w") as f:
                for key, d in zip(KEYS, DIMS):
                    f[key] = g.normal(size=(32, d)).astype("f4")
            np.savez(
                split,
                train_ids=np.arange(20),
                dev_ids=np.arange(20, 32),
                train_y=g.normal(size=(20, 6)),
                dev_y=g.normal(size=(12, 6)),
            )
            train(
                SimpleNamespace(
                    h5=h5,
                    split=split,
                    device="cpu",
                    weights="weights",
                    epochs=1,
                    output=new,
                )
            )
            m = CityPerception(parallel_path=new)
            with h5py.File(h5) as f:
                batch = [torch.from_numpy(f[k][:5]) for k in KEYS]
            self.assertTrue(torch.isfinite(m(*batch)).all())
            out = root / "test.csv"
            run(
                SimpleNamespace(
                    input=h5,
                    output=out,
                    device="cpu",
                    weights="weights",
                    variant="full",
                    batch=3,
                    limit=5,
                )
            )
            with out.open() as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual(len(rows[0]), 7)
            np.savez(
                split,
                train_ids=np.arange(20),
                dev_ids=np.arange(12),
                train_y=g.normal(size=(20, 6)),
                dev_y=g.normal(size=(12, 6)),
            )
            with self.assertRaises(ValueError):
                read_split(split)
