import unittest
import torch
from perception import CityPerception, OUTCOMES
from perception.backbone import DIMS


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(12)
        cls.batch = [torch.randn(4, d, generator=generator) for d in DIMS]
        cls.model = CityPerception()

    def test_combination(self):
        m = self.model
        self.assertEqual(len(OUTCOMES), 6)
        self.assertEqual(len(m.names), 18)
        scores = m(*self.batch, all_scores=True)
        expected = (
            torch.stack([scores[k].double() for k in m.names], -1) * m.blend
        ).sum(-1)
        torch.testing.assert_close(expected, m(*self.batch))
        self.assertEqual(expected.shape, (4, 6))
        self.assertTrue(torch.isfinite(expected).all())
        torch.testing.assert_close(
            m(*[x[:1] for x in self.batch]), expected[:1], atol=5e-5, rtol=1e-5
        )

    def test_variants(self):
        scores = self.model(*self.batch, all_scores=True)
        expected = torch.stack(
            [scores[k].double() for k in ("street8", "urban8", "shared8")]
        ).mean(0)
        torch.testing.assert_close(
            CityPerception(variant="equal")(*self.batch), expected
        )
        torch.testing.assert_close(
            CityPerception(variant="urban8")(*self.batch), scores["urban8"]
        )
        self.assertEqual(self.model(*self.batch, features=True).shape, (4, 768))

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.model(self.batch[0][:, :10], *self.batch[1:])
        with self.assertRaises(ValueError):
            CityPerception(variant="unknown")
