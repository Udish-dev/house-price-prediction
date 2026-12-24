"""Unit tests for the House Price Prediction System pipeline."""

import unittest

import pandas as pd

import train_model as tm


class TestHousePricePipeline(unittest.TestCase):
    def test_no_target_leakage_in_model_features(self):
        self.assertNotIn("price_lakhs", tm.MODEL_FEATURES)
        self.assertNotIn("price_per_sqft", tm.MODEL_FEATURES)
        self.assertNotIn("listing_id", tm.MODEL_FEATURES)

    def test_add_engineered_features(self):
        sample = pd.DataFrame(
            [
                {
                    "area_sqft": 1200,
                    "bhk": 2,
                    "bathrooms": 2,
                    "floor_number": 5,
                    "total_floors": 10,
                    "has_balcony": 1,
                    "has_lift": 1,
                    "has_security": 1,
                    "parking_spaces": 1,
                }
            ]
        )
        out = tm.add_engineered_features(sample)
        self.assertAlmostEqual(float(out["floor_ratio"].iloc[0]), 0.5)
        self.assertAlmostEqual(float(out["bath_per_bhk"].iloc[0]), 1.0)
        self.assertEqual(float(out["amenities_score"].iloc[0]), 4.0)

    def test_build_candidate_models_includes_linear_regression(self):
        models = tm.build_candidate_models()
        self.assertIn("Linear Regression", models)
        self.assertEqual(len(models), 4)

    def test_format_price_lakhs(self):
        self.assertEqual(tm.format_price_lakhs(84.5), "Rs. 84.50 L")
        self.assertEqual(tm.format_price_lakhs(125.0), "Rs. 1.25 Cr")

    def test_load_and_clean_data_removes_bad_rows(self):
        cleaned, audit = tm.load_and_clean_data()
        self.assertGreater(audit["duplicates_removed"], 0)
        self.assertGreater(audit["domain_outliers_removed"], 0)
        self.assertGreater(len(cleaned), 2000)
        self.assertTrue((cleaned["area_sqft"] >= 250).all())
        self.assertTrue((cleaned["price_lakhs"] >= 10).all())


if __name__ == "__main__":
    unittest.main()
