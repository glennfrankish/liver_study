import unittest

import numpy as np
import pandas as pd

from liver_study import add_masld_outcome


def participant(**overrides: object) -> pd.DataFrame:
    row: dict[str, object] = {
        "LUXCAPM": 280.0,
        "LUAXSTAT": 1,
        "RIAGENDR": 1,
        "RIDRETH3": 3,
        "BMXBMI": 22.0,
        "BMXWAIST": 85.0,
        "BPXOSY1": 120.0,
        "BPXOSY2": 120.0,
        "BPXOSY3": 120.0,
        "BPXODI1": 80.0,
        "BPXODI2": 80.0,
        "BPXODI3": 80.0,
        "BPQ020": 2,
        "BPQ050A": np.nan,
        "BPQ080": 2,
        "BPQ100D": np.nan,
        "DIQ010": 2,
        "LBXGH": 5.2,
        "LBXTR": 100.0,
        "LBDHDD": 50.0,
        "ALQ111": 1,
        "ALQ121": 4,
        "ALQ130": 1,
    }
    row.update(overrides)
    return pd.DataFrame([row])


class MasldOutcomeTests(unittest.TestCase):
    def test_requires_steatosis_metabolic_risk_and_low_alcohol(self) -> None:
        df = participant(BMXBMI=30.0)

        result = add_masld_outcome(df)

        self.assertEqual(result.loc[0, "MASLD"], "masld")
        self.assertEqual(result.loc[0, "MASLD_STATUS"], "masld")

    def test_no_steatosis_is_negative_even_when_other_fields_are_missing(self) -> None:
        df = participant(
            LUXCAPM=260.0,
            BMXBMI=np.nan,
            BMXWAIST=np.nan,
            ALQ121=np.nan,
            ALQ130=np.nan,
        )

        result = add_masld_outcome(df)

        self.assertEqual(result.loc[0, "MASLD"], "not_masld")
        self.assertEqual(result.loc[0, "MASLD_STATUS"], "no_steatosis")

    def test_high_alcohol_steatosis_is_not_classified_as_masld(self) -> None:
        df = participant(BMXBMI=30.0, ALQ121=1, ALQ130=3)

        result = add_masld_outcome(df)

        self.assertEqual(result.loc[0, "MASLD"], "not_masld")
        self.assertEqual(result.loc[0, "MASLD_STATUS"], "above_masld_alcohol_range")

    def test_steatosis_without_cardiometabolic_risk_is_negative(self) -> None:
        result = add_masld_outcome(participant())

        self.assertEqual(result.loc[0, "MASLD"], "not_masld")
        self.assertEqual(result.loc[0, "MASLD_STATUS"], "no_cardiometabolic_risk")

    def test_indeterminate_cardiometabolic_status_is_excluded(self) -> None:
        df = participant(
            LBXTR=np.nan,
            BPQ080=1,
            BPQ100D=np.nan,
        )

        result = add_masld_outcome(df)

        self.assertTrue(pd.isna(result.loc[0, "MASLD"]))
        self.assertEqual(
            result.loc[0, "MASLD_STATUS"],
            "indeterminate_cardiometabolic_risk",
        )

    def test_incomplete_elastography_is_indeterminate(self) -> None:
        df = participant(LUAXSTAT=2)

        result = add_masld_outcome(df)

        self.assertTrue(pd.isna(result.loc[0, "MASLD"]))
        self.assertEqual(result.loc[0, "MASLD_STATUS"], "invalid_elastography")


if __name__ == "__main__":
    unittest.main()
