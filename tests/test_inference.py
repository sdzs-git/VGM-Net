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
    def test_released_checkpoint_matches_example(self) -> None:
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


if __name__ == "__main__":
    unittest.main()

