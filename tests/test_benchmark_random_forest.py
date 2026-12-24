import unittest

import numpy as np
import pandas as pd

from benchmark_models import fit_model, predict_probabilities


class RandomForestBenchmarkTests(unittest.TestCase):
    def test_random_forest_fits_with_weights_and_returns_probabilities(self) -> None:
        features = pd.DataFrame(
            {
                "age": [23.0, 31.0, 42.0, 51.0, 29.0, 38.0, 47.0, 56.0],
                "RIAGENDR": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, np.nan, 2.0],
            }
        )
        target = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        weights = np.array([1.0, 1.5, 1.0, 1.5, 1.0, 1.5, 1.0, 1.5])

        model = fit_model(
            "random_forest",
            features,
            target,
            weights,
            seed=42,
            latent_dim=16,
            epochs=1,
        )
        probabilities = predict_probabilities(model, features)

        self.assertEqual(model["kind"], "random_forest")
        self.assertEqual(probabilities.shape, (len(features), 2))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
