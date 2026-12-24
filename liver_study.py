from pathlib import Path
import urllib.request
import urllib.error
import pandas as pd
import numpy as np

CYCLE_CONFIG = {
    "2017-2020": {
        "base_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles",
        "prefix": "P_",
        "suffix": "",
    },
    "2021-2023": {
        "base_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles",
        "prefix": "",
        "suffix": "_L",
    },
}

MASLD_CAP_THRESHOLD = 274.0


def _numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def _flag_at_threshold(
    values: pd.Series,
    threshold: pd.Series | float,
    *,
    inclusive: bool = True,
) -> pd.Series:
    valid = values.notna() & pd.Series(threshold, index=values.index).notna()
    result = pd.Series(pd.NA, index=values.index, dtype="boolean")
    if inclusive:
        result.loc[valid] = values.loc[valid].ge(
            pd.Series(threshold, index=values.index).loc[valid]
        )
    else:
        result.loc[valid] = values.loc[valid].lt(
            pd.Series(threshold, index=values.index).loc[valid]
        )
    return result


def _three_state_or(*flags: pd.Series) -> pd.Series:
    values = pd.concat([flag.astype("boolean") for flag in flags], axis=1)
    any_positive = values.eq(True).any(axis=1)
    all_negative = values.notna().all(axis=1) & values.eq(False).all(axis=1)
    result = pd.Series(pd.NA, index=values.index, dtype="boolean")
    result.loc[any_positive] = True
    result.loc[all_negative] = False
    return result


def _masld_alcohol_grams_per_week(df: pd.DataFrame) -> pd.Series:
    frequency_days_per_week = _numeric_column(df, "ALQ121").map(
        {
            1: 7.0,
            2: 6.5,
            3: 3.5,
            4: 2.0,
            5: 1.0,
            6: 2.5 / 4.345,
            7: 1.0 / 4.345,
            8: 9.0 / 52.0,
            9: 4.5 / 52.0,
            10: 1.5 / 52.0,
        }
    )
    drinks_per_drinking_day = _numeric_column(df, "ALQ130")
    result = frequency_days_per_week * drinks_per_drinking_day * 14.0
    no_lifetime_drinking = _numeric_column(df, "ALQ111").eq(2)
    no_recent_drinking = _numeric_column(df, "ALQ121").eq(0)
    result = result.mask(no_lifetime_drinking | no_recent_drinking, 0.0)
    return result.mask(drinks_per_drinking_day.eq(15))


def add_masld_outcome(
    df: pd.DataFrame,
    cap_threshold: float = MASLD_CAP_THRESHOLD,
) -> pd.DataFrame:
    """Add an auditable, fasting-subsample MASLD outcome to an NHANES cohort."""
    required_columns = {
        "LUXCAPM",
        "LUAXSTAT",
        "RIAGENDR",
        "RIDRETH3",
        "BMXBMI",
        "BMXWAIST",
        "BPXOSY1",
        "BPXOSY2",
        "BPXOSY3",
        "BPXODI1",
        "BPXODI2",
        "BPXODI3",
        "BPQ020",
        "BPQ050A",
        "BPQ080",
        "BPQ100D",
        "DIQ010",
        "LBXGH",
        "LBXTR",
        "LBDHDD",
        "ALQ111",
        "ALQ121",
        "ALQ130",
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"MASLD outcome is missing required NHANES fields: {missing_columns}")

    outcome = pd.Series(pd.NA, index=df.index, dtype="string")
    status = pd.Series("invalid_elastography", index=df.index, dtype="string")
    complete_exam = _numeric_column(df, "LUAXSTAT").eq(1)
    cap = _numeric_column(df, "LUXCAPM")
    valid_cap = complete_exam & cap.notna()
    steatosis = valid_cap & cap.ge(cap_threshold)

    outcome.loc[valid_cap & ~steatosis] = "not_masld"
    status.loc[valid_cap & ~steatosis] = "no_steatosis"

    sex = _numeric_column(df, "RIAGENDR")
    race = _numeric_column(df, "RIDRETH3")
    is_asian = race.eq(6)

    bmi_threshold = pd.Series(25.0, index=df.index)
    bmi_threshold.loc[is_asian] = 23.0
    bmi_threshold.loc[race.isna()] = np.nan
    bmi_risk = _flag_at_threshold(_numeric_column(df, "BMXBMI"), bmi_threshold)

    waist_threshold = pd.Series(np.nan, index=df.index, dtype="float64")
    waist_threshold.loc[sex.eq(1) & ~is_asian] = 94.0
    waist_threshold.loc[sex.eq(1) & is_asian] = 90.0
    waist_threshold.loc[sex.eq(2)] = 80.0
    waist_risk = _flag_at_threshold(_numeric_column(df, "BMXWAIST"), waist_threshold)
    adiposity_risk = _three_state_or(bmi_risk, waist_risk)

    diabetes = _numeric_column(df, "DIQ010")
    diabetes_risk = pd.Series(pd.NA, index=df.index, dtype="boolean")
    diabetes_risk.loc[diabetes.eq(1) | diabetes.eq(3)] = True
    diabetes_risk.loc[diabetes.eq(2)] = False
    glycemic_risk = _three_state_or(
        _flag_at_threshold(_numeric_column(df, "LBXGH"), 5.7),
        diabetes_risk,
    )

    systolic_columns = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
    diastolic_columns = ["BPXODI1", "BPXODI2", "BPXODI3"]
    mean_systolic = df[systolic_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    mean_diastolic = df[diastolic_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    measured_bp_high = _three_state_or(
        _flag_at_threshold(mean_systolic, 130.0),
        _flag_at_threshold(mean_diastolic, 85.0),
    )
    hypertension_medication = pd.Series(pd.NA, index=df.index, dtype="boolean")
    bp_meds = _numeric_column(df, "BPQ050A")
    bp_history = _numeric_column(df, "BPQ020")
    hypertension_medication.loc[bp_meds.eq(1)] = True
    hypertension_medication.loc[bp_meds.eq(2) | bp_history.eq(2)] = False
    blood_pressure_risk = _three_state_or(
        measured_bp_high,
        hypertension_medication,
    )

    high_triglycerides = _flag_at_threshold(_numeric_column(df, "LBXTR"), 150.0)
    hdl_threshold = pd.Series(np.nan, index=df.index, dtype="float64")
    hdl_threshold.loc[sex.eq(1)] = 40.0
    hdl_threshold.loc[sex.eq(2)] = 50.0
    low_hdl = _flag_at_threshold(
        _numeric_column(df, "LBDHDD"),
        hdl_threshold,
        inclusive=False,
    )
    lipid_medication = pd.Series(pd.NA, index=df.index, dtype="boolean")
    lipid_meds = _numeric_column(df, "BPQ100D")
    high_cholesterol_history = _numeric_column(df, "BPQ080")
    lipid_medication.loc[lipid_meds.eq(1)] = True
    lipid_medication.loc[lipid_meds.eq(2) | high_cholesterol_history.eq(2)] = False
    dyslipidemia_risk = _three_state_or(
        high_triglycerides,
        low_hdl,
        lipid_medication,
    )
    cardiometabolic_risk = _three_state_or(
        adiposity_risk,
        glycemic_risk,
        blood_pressure_risk,
        dyslipidemia_risk,
    )

    alcohol_g_per_week = _masld_alcohol_grams_per_week(df)
    alcohol_limit = pd.Series(np.nan, index=df.index, dtype="float64")
    alcohol_limit.loc[sex.eq(1)] = 210.0
    alcohol_limit.loc[sex.eq(2)] = 140.0
    alcohol_is_masld_range = (
        alcohol_g_per_week.notna()
        & alcohol_limit.notna()
        & alcohol_g_per_week.lt(alcohol_limit)
    )
    alcohol_is_above_masld_range = (
        alcohol_g_per_week.notna()
        & alcohol_limit.notna()
        & alcohol_g_per_week.ge(alcohol_limit)
    )

    above_alcohol_limit = steatosis & alcohol_is_above_masld_range
    outcome.loc[above_alcohol_limit] = "not_masld"
    status.loc[above_alcohol_limit] = "above_masld_alcohol_range"

    within_alcohol_limit = steatosis & alcohol_is_masld_range
    masld_cases = within_alcohol_limit & cardiometabolic_risk.eq(True).fillna(False)
    outcome.loc[masld_cases] = "masld"
    status.loc[masld_cases] = "masld"
    no_risk = within_alcohol_limit & cardiometabolic_risk.eq(False).fillna(False)
    outcome.loc[no_risk] = "not_masld"
    status.loc[no_risk] = "no_cardiometabolic_risk"
    alcohol_classified = alcohol_is_masld_range | alcohol_is_above_masld_range
    unknown_alcohol = steatosis & ~alcohol_classified
    status.loc[unknown_alcohol] = "indeterminate_alcohol"
    unknown_risk = within_alcohol_limit & cardiometabolic_risk.isna()
    status.loc[unknown_risk] = "indeterminate_cardiometabolic_risk"

    result = df.copy()
    result["MASLD"] = outcome
    result["MASLD_STATUS"] = status
    result["MASLD_CMR_RISK"] = cardiometabolic_risk
    result["MASLD_ESTIMATED_ALCOHOL_G_PER_WEEK"] = alcohol_g_per_week
    return result


def download_nhanes_file(
    filename: str,
    base_url: str,
    cache_dir: Path = Path("nhanes_cache"),
    force_refresh: bool = False,
) -> Path:
    """Download an NHANES .xpt file from the CDC and cache it locally."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / filename

    if local_path.exists() and not force_refresh:
        print(f"[cache] Using local file: {local_path}")
        return local_path

    url = f"{base_url}/{filename}"
    tmp_path = local_path.with_suffix(".xpt.part")
    print(f"[download] Fetching {url} ...")

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            while chunk := resp.read(1024 * 64):
                out.write(chunk)
        tmp_path.replace(local_path)
        print(f"[saved] Cached to: {local_path}")
    except (urllib.error.URLError, TimeoutError, OSError):
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return local_path


def load_nhanes_liver_cohort(
    cycle: str = "2017-2020",
    cache_dir: str | Path = "nhanes_cache",
    force_refresh: bool = False,
    include_masld: bool | None = None,
) -> pd.DataFrame:
    """Load examined adults, optional predictors, and optionally derive MASLD outcome."""
    if cycle not in CYCLE_CONFIG:
        raise ValueError(f"Unsupported cycle '{cycle}'. Choose from: {list(CYCLE_CONFIG)}")
    if include_masld is None:
        include_masld = cycle == "2017-2020"
    if include_masld and cycle != "2017-2020":
        raise ValueError("The current MASLD outcome definition is supported for cycle '2017-2020' only")

    cfg = CYCLE_CONFIG[cycle]
    cache_path = Path(cache_dir)

    components = ["DEMO", "LUX", "BIOPRO", "CBC", "BMX", "MCQ"]
    if include_masld:
        components.extend(
            ["ALQ", "DIQ", "BPXO", "BPQ", "GHB", "HDL", "TRIGLY"]
        )
    tables = {}
    for name in components:
        fname = f"{cfg['prefix']}{name}{cfg['suffix']}.xpt"
        fpath = download_nhanes_file(
            filename=fname,
            base_url=cfg["base_url"],
            cache_dir=cache_path,
            force_refresh=force_refresh,
        )
        tables[name] = pd.read_sas(fpath, encoding="infer")

    def select_columns(table_name: str, columns: list[str]) -> pd.DataFrame:
        table = tables[table_name]
        available = ["SEQN", *[column for column in columns if column in table.columns]]
        return table[[column for column in available if column in table.columns]]

    df = (
        select_columns(
            "DEMO",
            [
                "RIDAGEYR",
                "RIAGENDR",
                "RIDSTATR",
                "RIDRETH3",
                "DMDEDUC2",
                "INDFMPIR",
                "WTMECPRP",
                "WTMEC2YR",
                "SDMVSTRA",
                "SDMVPSU",
            ],
        )
        .merge(tables["LUX"], on="SEQN", how="left")
        .merge(
            select_columns(
                "BIOPRO",
                ["LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAPSI", "LBXSTB"],
            ),
            on="SEQN",
            how="left",
        )
        .merge(select_columns("CBC", ["LBXPLTSI"]), on="SEQN", how="left")
        .merge(
            select_columns("BMX", ["BMXWT", "BMXHT", "BMXBMI", "BMXWAIST"]),
            on="SEQN",
            how="left",
        )
    )
    if include_masld:
        df = (
            df.merge(
                select_columns("BPXO", [
                    "BPXOSY1",
                    "BPXOSY2",
                    "BPXOSY3",
                    "BPXODI1",
                    "BPXODI2",
                    "BPXODI3",
                ]),
                on="SEQN",
                how="left",
            )
            .merge(
                select_columns("BPQ", [
                    "BPQ020",
                    "BPQ050A",
                    "BPQ080",
                    "BPQ100D",
                ]),
                on="SEQN",
                how="left",
            )
            .merge(select_columns("DIQ", ["DIQ010"]), on="SEQN", how="left")
            .merge(select_columns("GHB", ["LBXGH"]), on="SEQN", how="left")
            .merge(select_columns("HDL", ["LBDHDD"]), on="SEQN", how="left")
            .merge(
                select_columns("TRIGLY", ["LBXTR", "WTSAFPRP"]),
                on="SEQN",
                how="left",
            )
            .merge(
                select_columns("ALQ", ["ALQ111", "ALQ121", "ALQ130"]),
                on="SEQN",
                how="left",
            )
        )

    df = df[df["RIDSTATR"].eq(2) & df["RIDAGEYR"].ge(18)].copy()

    mcq_columns = [
        column
        for column in tables["MCQ"].columns
        if column == "SEQN"
        or str(column).upper().startswith(("MCQ160L", "MCQ510"))
    ]
    df = df.merge(
        tables["MCQ"][mcq_columns],
        on="SEQN",
        how="left",
    )

    mcq_subtypes = [
        column
        for column in mcq_columns
        if str(column).upper().startswith("MCQ510")
    ]
    if mcq_subtypes:
        subtype_answers = df[mcq_subtypes].apply(
            lambda value: pd.to_numeric(value, errors="coerce").eq(1),
            axis=0,
        )
        df["diagnosis_type"] = subtype_answers.apply(
            lambda row: ";".join(
                column
                for column in mcq_subtypes
                if bool(row[column])
            ),
            axis=1,
        )
    elif "MCQ160L" in df.columns:
        df["diagnosis_type"] = pd.Series(pd.NA, index=df.index, dtype="object")
    else:
        df["diagnosis_type"] = pd.Series(pd.NA, index=df.index, dtype="object")

    if "MCQ160L" in df.columns:
        liver_condition = pd.to_numeric(df["MCQ160L"], errors="coerce")
        df.loc[df["diagnosis_type"].eq("") & liver_condition.eq(1), "diagnosis_type"] = (
            "unspecified_liver_condition"
        )
        df.loc[df["diagnosis_type"].eq("") & liver_condition.eq(2), "diagnosis_type"] = (
            "no_liver_condition"
        )
        df.loc[df["diagnosis_type"].eq("") & liver_condition.isna(), "diagnosis_type"] = pd.NA

    required_for_fib4 = {"RIDAGEYR", "LBXSASSI", "LBXPLTSI", "LBXSATSI"}
    if required_for_fib4.issubset(df.columns):
        ast = pd.to_numeric(df["LBXSASSI"], errors="coerce")
        alt = pd.to_numeric(df["LBXSATSI"], errors="coerce")
        platelets = pd.to_numeric(df["LBXPLTSI"], errors="coerce")
        age = pd.to_numeric(df["RIDAGEYR"], errors="coerce")
        denominator = platelets * np.sqrt(alt)
        df["FIB4"] = np.where(
            (denominator > 0) & ast.notna() & alt.notna() & platelets.notna(),
            (age * ast) / denominator,
            np.nan,
        )

    return add_masld_outcome(df) if include_masld else df


if __name__ == "__main__":
    cohort = load_nhanes_liver_cohort()
    print(f"Loaded {len(cohort)} participants")