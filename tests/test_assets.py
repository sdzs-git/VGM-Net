from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "vgmnet" / "assets"


class AssetTests(unittest.TestCase):
    MODEL_ASSETS = (
        ("model_config.json", "scalers.json", 13),
        ("gmnet_config.json", "gmnet_scalers.json", 12),
    )

    def test_checkpoint_checksums(self) -> None:
        for config_name, _, _ in self.MODEL_ASSETS:
            with self.subTest(config=config_name):
                config = json.loads((ASSETS / config_name).read_text())
                digest = hashlib.sha256(
                    (ASSETS / config["checkpoint_file"]).read_bytes()
                ).hexdigest()
                self.assertEqual(digest, config["checkpoint_sha256"])

    def test_scaler_dimensions_and_order(self) -> None:
        for config_name, scaler_name, feature_count in self.MODEL_ASSETS:
            with self.subTest(config=config_name):
                config = json.loads((ASSETS / config_name).read_text())
                scalers = json.loads((ASSETS / scaler_name).read_text())
                self.assertEqual(scalers["feature_cols"], config["feature_columns"])
                self.assertEqual(scalers["target_cols"], config["target_columns"])
                self.assertEqual(len(scalers["x_scaler"]["mean"]), feature_count)
                self.assertEqual(len(scalers["x_scaler"]["std"]), feature_count)
                self.assertEqual(len(scalers["y_scaler_train_space"]["mean"]), 5)
                self.assertEqual(len(scalers["y_scaler_train_space"]["std"]), 5)


if __name__ == "__main__":
    unittest.main()
