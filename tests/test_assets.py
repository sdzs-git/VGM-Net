from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "vgmnet" / "assets"


class AssetTests(unittest.TestCase):
    def test_checkpoint_checksum(self) -> None:
        config = json.loads((ASSETS / "model_config.json").read_text())
        digest = hashlib.sha256(
            (ASSETS / config["checkpoint_file"]).read_bytes()
        ).hexdigest()
        self.assertEqual(digest, config["checkpoint_sha256"])

    def test_scaler_dimensions_and_order(self) -> None:
        config = json.loads((ASSETS / "model_config.json").read_text())
        scalers = json.loads((ASSETS / "scalers.json").read_text())
        self.assertEqual(scalers["feature_cols"], config["feature_columns"])
        self.assertEqual(scalers["target_cols"], config["target_columns"])
        self.assertEqual(len(scalers["x_scaler"]["mean"]), 13)
        self.assertEqual(len(scalers["x_scaler"]["std"]), 13)
        self.assertEqual(len(scalers["y_scaler_train_space"]["mean"]), 5)
        self.assertEqual(len(scalers["y_scaler_train_space"]["std"]), 5)


if __name__ == "__main__":
    unittest.main()

