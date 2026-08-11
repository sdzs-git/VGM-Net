from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vgmnet.features import (  # noqa: E402
    GMNET_FEATURE_COLUMNS,
    VGMNET_FEATURE_COLUMNS,
    InputValidationError,
    build_model_features,
)


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.read_csv(ROOT / "examples" / "example_input.csv")

    def test_feature_order_and_shape(self) -> None:
        features = build_model_features(self.frame, include_vtec=True)
        self.assertEqual(list(features.columns), VGMNET_FEATURE_COLUMNS)
        self.assertEqual(features.shape, (3, 13))
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_gmnet_feature_order_excludes_vtec(self) -> None:
        features = build_model_features(self.frame, include_vtec=False)
        self.assertEqual(list(features.columns), GMNET_FEATURE_COLUMNS)
        self.assertEqual(features.shape, (3, 12))
        self.assertNotIn("GIMVTEC", features.columns)

    def test_zero_and_negative_vtec_are_valid_routing_sentinels(self) -> None:
        routed = self.frame.copy()
        routed.loc[0, "GIMVTEC"] = 0.0
        routed.loc[1, "GIMVTEC"] = -1.0
        features = build_model_features(routed, include_vtec=True)
        self.assertEqual(float(features.loc[0, "GIMVTEC"]), 0.0)
        self.assertEqual(float(features.loc[1, "GIMVTEC"]), -1.0)

    def test_equivalent_utc_offsets_produce_same_time_features(self) -> None:
        first = self.frame.iloc[[0]].copy()
        second = first.copy()
        first.loc[:, "UT_DateTime"] = "2014-01-07T00:00:00Z"
        second.loc[:, "UT_DateTime"] = "2014-01-07T08:00:00+08:00"
        first_features = build_model_features(first, include_vtec=True)
        second_features = build_model_features(second, include_vtec=True)
        np.testing.assert_allclose(
            first_features.iloc[0, :4],
            second_features.iloc[0, :4],
            rtol=0.0,
            atol=1e-7,
        )

    def test_missing_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(InputValidationError, "GIMVTEC"):
            build_model_features(
                self.frame.drop(columns=["GIMVTEC"]), include_vtec=True
            )

    def test_out_of_range_kp_is_rejected(self) -> None:
        invalid = self.frame.copy()
        invalid.loc[0, "Kp"] = 10.0
        with self.assertRaisesRegex(InputValidationError, "Kp"):
            build_model_features(invalid, include_vtec=True)


if __name__ == "__main__":
    unittest.main()
