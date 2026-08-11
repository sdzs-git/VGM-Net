from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class InferenceTests(unittest.TestCase):
    def test_unified_routing_matches_mixed_example(self) -> None:
        from vgmnet.predictor import VGMNetPredictor

        inputs = pd.read_csv(ROOT / "examples" / "example_input.csv")
        expected = pd.read_csv(ROOT / "examples" / "expected_output.csv")
        predictor = VGMNetPredictor(device="cpu")
        actual = predictor.predict_dataframe(inputs)
        np.testing.assert_allclose(
            actual.to_numpy(),
            expected.to_numpy(),
            rtol=2e-5,
            atol=2e-5,
        )
        self.assertEqual(predictor.last_model_counts, {"VGM-Net": 1, "GM-Net": 2})

    def test_all_nonpositive_vtec_values_use_identical_gmnet_features(self) -> None:
        from vgmnet.predictor import VGMNetPredictor

        source = pd.read_csv(ROOT / "examples" / "example_input.csv").iloc[[0]]
        inputs = pd.concat([source, source], ignore_index=True)
        inputs.loc[0, "GIMVTEC"] = 0.0
        inputs.loc[1, "GIMVTEC"] = -999.0
        predictor = VGMNetPredictor(device="cpu")
        actual = predictor.predict_dataframe(inputs)
        np.testing.assert_allclose(
            actual.iloc[0].to_numpy(),
            actual.iloc[1].to_numpy(),
            rtol=1e-6,
            atol=1e-5,
        )
        self.assertEqual(predictor.last_model_counts, {"VGM-Net": 0, "GM-Net": 2})


if __name__ == "__main__":
    unittest.main()
