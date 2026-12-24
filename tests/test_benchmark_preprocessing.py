import unittest

import numpy as np
import pandas as pd

from benchmark_models import build_preprocessor


class BenchmarkPreprocessorTests(unittest.TestCase):
    def test_numeric_category_columns_and_missing_values_are_encoded(self) -> None:
        features = pd.DataFrame(
            {
                "age": [30.0, 40.0, 50.0],
                "RIAGENDR": [1.0, 2.0, np.nan],
            }
        )

        encoded = build_preprocessor(features).fit_transform(features)

        self.assertEqual(encoded.shape[0], len(features))
        self.assertTrue(np.isfinite(encoded).all())


if __name__ == "__main__":
    unittest.main()
