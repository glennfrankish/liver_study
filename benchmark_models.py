import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from tabpfn import TabPFNClassifier
from tabpfn.errors import TabPFNLicenseError
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from liver_study import MASLD_CAP_THRESHOLD, load_nhanes_liver_cohort
from train_autoencoder import TabularAutoencoder, encode


MODEL_NAMES = ("logistic", "random_forest", "catboost", "tabpfn", "autoencoder")
CATEGORICAL_COLUMNS = {"RIAGENDR", "RIDRETH3", "DMDEDUC2"}
WEIGHT_CANDIDATES = ("WTMECPRP", "WTMEC2YR")
DESIGN_COLUMNS = ("SDMVSTRA", "SDMVPSU")
EXCLUDED_FEATURES = {
    "SEQN",
    "RIDSTATR",
    "SDDSRVYR",
    "WTMECPRP",
    "WTMEC2YR",
    "WTSAFPRP",
    "SDMVSTRA",
    "SDMVPSU",
    "MCQ160L",
    "diagnosis_type",
    "FIB4",
    "LBXTR",
    "LBDHDD",
    "LBXGH",
    "ALQ111",
    "ALQ121",
    "ALQ130",
    "DIQ010",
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
    "MASLD",
    "MASLD_STATUS",
    "MASLD_CMR_RISK",
    "MASLD_ESTIMATED_ALCOHOL_G_PER_WEEK",
}


def stringify_categories(values: np.ndarray) -> np.ndarray:
    categories = np.asarray(values, dtype=object)
    missing = pd.isna(categories)
    result = np.empty(categories.shape, dtype=object)
    result[missing] = np.nan
    result[~missing] = categories[~missing].astype(str)
    return result


def build_target(df: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "masld":
        if "MASLD" not in df:
            raise ValueError("MASLD outcome is required; load the cohort with include_masld=True")
        return df["MASLD"].astype("string")
    liver_condition = pd.to_numeric(df["MCQ160L"], errors="coerce")
    if mode == "binary":
        return liver_condition.map({1: "liver_condition", 2: "no_liver_condition"})
    if mode == "diagnosis":
        target = df["diagnosis_type"].astype("string").str.strip()
        target = target.mask(target.eq("") | target.isna())
        return target.where(liver_condition.eq(1))
    raise ValueError(f"Unknown target mode: {mode}")


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical = [
        column
        for column in features.columns
        if column in CATEGORICAL_COLUMNS
        or not pd.api.types.is_numeric_dtype(features[column])
    ]
    numeric = [column for column in features.columns if column not in categorical]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "stringify",
                            FunctionTransformer(
                                stringify_categories,
                                feature_names_out="one-to-one",
                            ),
                        ),
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__MISSING__",
                                keep_empty_features=True,
                            ),
                        ),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers)


def as_categorical_frame(features: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    result = features.copy()
    for column in categorical:
        values = result[column].astype("string").str.strip()
        result[column] = values.mask(values.eq(""), pd.NA).fillna("__MISSING__").astype(str)
    return result


def categorical_features(features: pd.DataFrame) -> list[str]:
    return [
        column
        for column in features.columns
        if column in CATEGORICAL_COLUMNS
        or not pd.api.types.is_numeric_dtype(features[column])
    ]


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    mean = weights.mean()
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("Survey weights must have a positive finite mean")
    return weights / mean


def fit_autoencoder(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    train_weights: np.ndarray,
    validation_weights: np.ndarray,
    latent_dim: int,
    epochs: int,
) -> tuple[TabularAutoencoder, list[float]]:
    torch.manual_seed(42)
    model = TabularAutoencoder(train_x.shape[1], latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_tensor = torch.tensor(train_x, dtype=torch.float32)
    validation_tensor = torch.tensor(validation_x, dtype=torch.float32)
    train_weight_tensor = torch.tensor(normalize_weights(train_weights), dtype=torch.float32)
    validation_weight_tensor = torch.tensor(
        normalize_weights(validation_weights), dtype=torch.float32
    )
    loader = DataLoader(
        TensorDataset(train_tensor, train_weight_tensor),
        batch_size=64,
        shuffle=True,
    )

    history = []
    best_state = None
    best_loss = float("inf")
    stale_epochs = 0
    for _ in range(epochs):
        model.train()
        for batch, batch_weights in loader:
            optimizer.zero_grad()
            squared_error = (model(batch) - batch).pow(2).mean(dim=1)
            loss = (squared_error * batch_weights).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_error = (model(validation_tensor) - validation_tensor).pow(2).mean(dim=1)
            validation_loss = float(
                (validation_error * validation_weight_tensor).mean().item()
            )
        history.append(validation_loss)
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 8:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def fit_model(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    weights: np.ndarray,
    seed: int,
    latent_dim: int,
    epochs: int,
    validation_indices: np.ndarray | None = None,
) -> dict:
    categories = categorical_features(x_train)
    sample_weights = normalize_weights(weights)

    if model_name == "catboost":
        model = CatBoostClassifier(
            iterations=350,
            depth=4,
            learning_rate=0.04,
            loss_function="Logloss" if len(np.unique(y_train)) == 2 else "MultiClass",
            random_seed=seed,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(
            as_categorical_frame(x_train, categories),
            y_train,
            cat_features=categories,
            sample_weight=sample_weights,
        )
        return {"kind": "catboost", "estimator": model, "categories": categories}

    if model_name == "tabpfn":
        model = TabPFNClassifier(
            n_estimators=4,
            device="cpu",
            random_state=seed,
            n_preprocessing_jobs=1,
            show_progress_bar=False,
            categorical_features_indices=[
                x_train.columns.get_loc(column) for column in categories
            ],
        )
        model.fit(
            as_categorical_frame(x_train, categories),
            y_train,
            sample_weight=sample_weights,
        )
        return {"kind": "tabpfn", "estimator": model, "categories": categories}

    preprocessor = build_preprocessor(x_train)
    if model_name == "logistic":
        encoded_train = preprocessor.fit_transform(x_train).astype(np.float32)
        model = LogisticRegression(max_iter=1500, random_state=seed)
        model.fit(encoded_train, y_train, sample_weight=sample_weights)
        return {"kind": "logistic", "preprocessor": preprocessor, "estimator": model}

    if model_name == "random_forest":
        encoded_train = preprocessor.fit_transform(x_train).astype(np.float32)
        model = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=5,
            n_jobs=4,
            random_state=seed,
        )
        model.fit(encoded_train, y_train, sample_weight=sample_weights)
        return {
            "kind": "random_forest",
            "preprocessor": preprocessor,
            "estimator": model,
        }

    if model_name != "autoencoder":
        raise ValueError(f"Unsupported model: {model_name}")
    if validation_indices is None or len(validation_indices) == 0:
        raise ValueError("Autoencoder training requires validation rows")
    x_validation = x_train.iloc[validation_indices]
    validation_weights = weights[validation_indices]
    train_mask = np.ones(len(x_train), dtype=bool)
    train_mask[validation_indices] = False
    train_encoded = preprocessor.fit_transform(x_train.iloc[train_mask]).astype(np.float32)
    validation_encoded = preprocessor.transform(x_validation).astype(np.float32)
    model, _ = fit_autoencoder(
        train_encoded,
        validation_encoded,
        weights[train_mask],
        validation_weights,
        latent_dim,
        epochs,
    )
    all_encoded = preprocessor.transform(x_train).astype(np.float32)
    latent_train = encode(model, all_encoded)
    classifier = LogisticRegression(max_iter=1500, random_state=seed)
    classifier.fit(latent_train, y_train, sample_weight=sample_weights)
    return {
        "kind": "autoencoder",
        "preprocessor": preprocessor,
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "input_dim": train_encoded.shape[1],
        "latent_dim": latent_dim,
        "classifier": classifier,
    }


def predict_probabilities(bundle: dict, features: pd.DataFrame) -> np.ndarray:
    kind = bundle["kind"]
    if kind == "ensemble":
        member_probabilities = [
            predict_probabilities(member, features)
            for member in bundle["members"]
        ]
        return np.mean(member_probabilities, axis=0)

    categories = bundle.get("categories", [])
    if kind in {"catboost", "tabpfn"}:
        model_features = as_categorical_frame(features, categories)
        estimator = bundle["estimator"]
        probabilities = estimator.predict_proba(model_features)
        classes = estimator.classes_.astype(int)
    else:
        encoded = bundle["preprocessor"].transform(features).astype(np.float32)
        if kind == "autoencoder":
            model = TabularAutoencoder(bundle["input_dim"], bundle["latent_dim"])
            model.load_state_dict(bundle["state_dict"])
            model.eval()
            latent = encode(model, encoded)
            estimator = bundle["classifier"]
        else:
            estimator = bundle["estimator"]
            latent = encoded
        probabilities = estimator.predict_proba(latent)
        classes = estimator.classes_.astype(int)

    ordered = np.zeros((len(features), len(classes)), dtype=np.float64)
    for source_index, class_id in enumerate(classes):
        ordered[:, class_id] = probabilities[:, source_index]
    row_sums = ordered.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0):
        raise ValueError("A classifier returned invalid probability rows")
    ordered /= row_sums
    return ordered


def choose_binary_threshold(
    y_true: np.ndarray,
    positive_probability: np.ndarray,
    weights: np.ndarray,
    positive_index: int,
) -> float:
    binary_truth = (y_true == positive_index).astype(int)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], positive_probability)))
    scores = []
    for threshold in candidates:
        prediction = (positive_probability >= threshold).astype(int)
        scores.append(
            balanced_accuracy_score(binary_truth, prediction, sample_weight=weights)
        )
    best_score = max(scores)
    best = candidates[np.isclose(scores, best_score)]
    return float(best[np.argmin(np.abs(best - 0.5))])


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    classes: list[str],
    positive_index: int | None,
    threshold: float | None = None,
) -> dict:
    if positive_index is not None:
        positive_truth = (y_true == positive_index).astype(int)
        positive_probability = probabilities[:, positive_index]
        positive_prediction = positive_probability >= (0.5 if threshold is None else threshold)
        prediction = np.where(positive_prediction, positive_index, 1 - positive_index)
        matrix = confusion_matrix(
            positive_truth,
            positive_prediction.astype(int),
            labels=[1, 0],
            sample_weight=weights,
        )
        try:
            auc = float(roc_auc_score(positive_truth, positive_probability, sample_weight=weights))
        except ValueError:
            auc = None
        try:
            ap = float(
                average_precision_score(
                    positive_truth,
                    positive_probability,
                    sample_weight=weights,
                )
            )
        except ValueError:
            ap = None
        return {
            "accuracy": float(accuracy_score(y_true, prediction, sample_weight=weights)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, prediction, sample_weight=weights)
            ),
            "macro_f1": float(
                f1_score(y_true, prediction, average="macro", sample_weight=weights, zero_division=0)
            ),
            "positive_precision": float(
                precision_score(positive_truth, positive_prediction, sample_weight=weights, zero_division=0)
            ),
            "positive_recall": float(
                recall_score(positive_truth, positive_prediction, sample_weight=weights, zero_division=0)
            ),
            "positive_specificity": float(
                confusion_matrix(
                    positive_truth,
                    positive_prediction.astype(int),
                    labels=[1, 0],
                    sample_weight=weights,
                )[1, 1]
                / max(
                    confusion_matrix(
                        positive_truth,
                        positive_prediction.astype(int),
                        labels=[1, 0],
                        sample_weight=weights,
                    )[1].sum(),
                    1e-12,
                )
            ),
            "positive_prevalence": float(np.average(positive_truth, weights=weights)),
            "average_precision": ap,
            "roc_auc": auc,
            "brier_score": float(
                brier_score_loss(positive_truth, positive_probability, sample_weight=weights)
            ),
            "log_loss": float(
                log_loss(y_true, probabilities, labels=list(range(len(classes))), sample_weight=weights)
            ),
            "confusion_matrix_weighted": matrix.tolist(),
            "threshold": float(0.5 if threshold is None else threshold),
            "classes": classes,
        }

    prediction = probabilities.argmax(axis=1)
    one_hot = np.eye(len(classes))[y_true]
    return {
        "accuracy": float(accuracy_score(y_true, prediction, sample_weight=weights)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, prediction, sample_weight=weights)
        ),
        "macro_f1": float(
            f1_score(y_true, prediction, average="macro", sample_weight=weights, zero_division=0)
        ),
        "brier_score": float(np.average(((probabilities - one_hot) ** 2).sum(axis=1), weights=weights)),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=list(range(len(classes))), sample_weight=weights)
        ),
        "confusion_matrix_weighted": confusion_matrix(
            y_true,
            prediction,
            labels=list(range(len(classes))),
            sample_weight=weights,
        ).tolist(),
        "classes": classes,
    }


def make_psu_groups(df: pd.DataFrame) -> np.ndarray:
    missing = [column for column in DESIGN_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"Missing NHANES survey design fields: {missing}")
    return (
        df["SDMVSTRA"].astype("string")
        + "-"
        + df["SDMVPSU"].astype("string")
    ).to_numpy()


def tabpfn_license_status() -> str | None:
    probe = TabPFNClassifier(
        n_estimators=1,
        device="cpu",
        random_state=42,
        n_preprocessing_jobs=1,
        show_progress_bar=False,
    )
    try:
        probe.fit(np.array([[0.0], [1.0], [0.5], [0.2]]), np.array([0, 1, 0, 1]))
    except TabPFNLicenseError:
        return "Not run: TabPFN model-weight license acceptance is required."
    return None


def build_results_markdown(metadata: dict) -> str:
    target_mode = metadata["target_mode"]
    is_binary = target_mode in {"binary", "masld"}
    if target_mode == "masld":
        target_label = (
            f"Operationalized MASLD (CAP ≥{metadata['cap_threshold']:.0f} dB/m, "
            "at least one cardiometabolic risk criterion, and alcohol below the "
            "sex-specific MASLD threshold)"
        )
    elif target_mode == "binary":
        target_label = "Self-reported ever-diagnosed liver condition (MCQ160L)"
    else:
        target_label = "Subtype among participants reporting a liver condition (MCQ160L=1)"
    lines = [
        (
            "# NHANES MASLD model benchmark"
            if target_mode == "masld"
            else "# NHANES liver-outcome model benchmark"
        ),
        "",
        f"Run date: {metadata['run_date']}",
        "",
        "## Task and data",
        "",
        f"- Target: {target_label}. This is a cross-sectional operational phenotype, not a future clinical diagnosis.",
        f"- Eligible rows with a valid target and survey weight: {metadata['rows']:,}.",
        f"- Development rows: {metadata['development_rows']:,}; locked PSU-group test rows: {metadata['test_rows']:,}.",
        f"- Survey weight used: `{metadata['survey_weight']}`. Evaluation uses weighted metrics; folds and test split keep masked PSU groups intact.",
        f"- CV: {metadata['cv_repeats']} repeats of {metadata['cv_splits']}-fold stratified group CV on development data.",
        "- Weighting supports population-weighted point metrics, but these results do not include design-based confidence intervals.",
        "- No model input includes outcome-derived fields.",
        "",
        "## Changes implemented",
        "",
        "- The cohort represents examined adults; optional component data are left-joined and survey design variables are retained.",
        "- Predictors exclude CAP, metabolic-risk criteria, alcohol variables, and other outcome-derived fields to avoid target leakage.",
        (
            "- MASLD analysis requires a complete LUX exam and the fasting subsample; it uses `WTSAFPRP`."
            if target_mode == "masld"
            else "- The model uses `WTMECPRP` for the combined 2017–March 2020 MEC sample."
        ),
        "- Train/test and CV folds keep each masked PSU together; model fitting and reported evaluation metrics use MEC sample weights.",
        "- Numeric features use training-fold median imputation, scaling, and missingness indicators; categorical features are explicitly encoded/handled.",
        "- Benchmarks compare regularized logistic regression, a random forest baseline, CatBoost, and the autoencoder-plus-logistic model.",
        "- Binary tasks, including MASLD, are selected by out-of-fold average precision; the operating threshold is selected from development OOF predictions. Subtype tasks use macro F1.",
        "- Reports include prevalence-sensitive and calibration metrics, and binary subgroup sensitivity/specificity by sex and race/ethnicity.",
        "- Run MASLD with `python train_autoencoder.py --target masld`; legacy outcomes remain available with `--target binary` or `--target diagnosis`.",
        "",
        "## Model comparison",
        "",
        "| Model | CV selection metric | CV balanced accuracy | Test accuracy | Test balanced accuracy | Test macro F1 | Test average precision | Test ROC AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def format_metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    for name, model_result in metadata["models"].items():
        cv = model_result["cv_oof"]
        test = model_result["test"]
        selection_value = cv.get(metadata["selection_metric"])
        average_precision = test.get("average_precision")
        roc_auc = test.get("roc_auc")
        lines.append(
            f"| {name} | {metadata['selection_metric']}={selection_value:.3f} | "
            f"{cv['balanced_accuracy']:.3f} | {test['accuracy']:.3f} | "
            f"{test['balanced_accuracy']:.3f} | "
            f"{test['macro_f1']:.3f} | "
            f"{'n/a' if average_precision is None else f'{average_precision:.3f}'} | "
            f"{'n/a' if roc_auc is None else f'{roc_auc:.3f}'} |"
        )
    if is_binary:
        lines.extend(
            [
                "",
                "### MASLD outcome details" if target_mode == "masld" else "### Binary outcome details",
                "",
                f"- Test positive prevalence (survey-weighted): {metadata['test_prevalence_weighted']:.1%}.",
                f"- Majority-class test accuracy: {metadata['majority_class_accuracy']:.1%}; this is a prevalence baseline, not a useful detector.",
                f"- Selected model: **{metadata['selected_model']}**, chosen using development-set cross-validated {metadata['selection_metric']} (not test results).",
                f"- Its validation-selected threshold was {metadata['selected_threshold']:.3f}; test sensitivity/recall was {metadata['selected_test']['positive_recall']:.1%}, precision {metadata['selected_test']['positive_precision']:.1%}.",
                "- The selected model is chosen by development CV average precision. Model rankings differ across CV, test metrics, and operating points, so there is no robust winner yet; do not select a model from the locked-test results.",
            ]
        )
        if target_mode == "masld":
            lines.extend(
                [
                    f"- CAP threshold: {metadata['cap_threshold']:.0f} dB/m; complete elastography exams only.",
                    "- Cardiometabolic risk is present for BMI ≥25 (≥23 for non-Hispanic Asian adults), waist ≥94 cm for men (≥90 cm for Asian men) or ≥80 cm for women, HbA1c ≥5.7% or diabetes/borderline diabetes, measured BP ≥130/85 mmHg or treatment, or triglycerides ≥150 mg/dL, HDL <40 mg/dL for men/<50 mg/dL for women, or lipid treatment.",
                    "- Alcohol is below the MASLD threshold at <140 g/week for women or <210 g/week for men. Weekly intake is estimated from ALQ frequency midpoints × average drinks per drinking day × 14 g per standard drink; ALQ values of 15+ drinks/day are indeterminate.",
                    "- The MASLD cohort is the classifiable fasting/LUX intersection, not all examined MEC adults. It is an operational survey phenotype, not a clinically adjudicated diagnosis.",
                    f"- Fasting-subsample outcome-status audit: {', '.join(f'{name}={count}' for name, count in metadata['target_status_counts'].items())}.",
                ]
            )
        else:
            lines.append("- The positive-only subtype comparison is recorded separately in [diagnosis_results.md](./diagnosis_results.md).")
        lines.extend(
            [
                "",
                "### Subgroup check",
                "",
                "| Group variable | Group | N | Weighted prevalence | Sensitivity | Specificity |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "### Subtype outcome details",
                "",
                f"- Only participants with `MCQ160L=1` and an observed subtype label are included ({metadata['rows']:,} total; {metadata['test_rows']:,} locked-test rows).",
                f"- Observed labels: {', '.join(f'{name}={count}' for name, count in metadata['class_counts'].items())}.",
                "- This is a small self-reported subtype cohort; test metrics have high sampling uncertainty and should be treated as exploratory.",
            ]
        )
    if is_binary:
        for variable, groups in metadata["subgroup_metrics"].items():
            for group, values in groups.items():
                lines.append(
                    f"| {variable} | {group} | {values['rows']} | "
                    f"{format_metric(values['weighted_prevalence'])} | "
                    f"{format_metric(values['sensitivity'])} | "
                    f"{format_metric(values['specificity'])} |"
                )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- Compare models using cross-validation only; the locked test set is for final reporting.",
            (
                "- The target is derived from transient elastography, cardiometabolic measures, and self-reported alcohol intake; it is not clinically adjudicated."
                if target_mode == "masld"
                else "- The reported target is questionnaire response, not verified liver disease or incident disease."
            ),
            "- NHANES weights/design variables improve population relevance, but this benchmark is not a full survey-sampling variance analysis.",
            "- Results are exploratory and are not for clinical use. External validation and clinical outcome adjudication are needed.",
            "- These model settings were benchmarked with fixed modest configurations; they were not exhaustively tuned.",
            "",
            "## Models not run",
            "",
        ]
    )
    if metadata["skipped_models"]:
        for model_name, reason in metadata["skipped_models"].items():
            lines.append(f"- `{model_name}`: {reason}")
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Literature and data documentation",
            "",
            "- Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815).",
            "- McElfresh et al. (NeurIPS Datasets and Benchmarks 2023), [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://arxiv.org/abs/2305.02997).",
            "- Rinella et al. (2023), [A multisociety Delphi consensus statement on new fatty liver disease nomenclature](https://pubmed.ncbi.nlm.nih.gov/37363821/).",
            "- CDC NHANES 2017–March 2020 codebooks: [LUX](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_LUX.htm), [TRIGLY and fasting weight](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_TRIGLY.htm), [alcohol](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_ALQ.htm), [blood pressure and cholesterol](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPQ.htm), [blood pressure measurement](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPXO.htm), [diabetes](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DIQ.htm), [glycohemoglobin](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_GHB.htm), [HDL](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_HDL.htm), and [demographics/weights](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.htm).",
            "",
        ]
    )
    return "\n".join(lines)


def train_benchmark(
    target_mode: str = "masld",
    artifact_dir: str | Path = "benchmark_masld_artifacts",
    results_file: str | Path = "results.md",
    cv_splits: int = 3,
    cv_repeats: int = 2,
    epochs: int = 35,
    latent_dim: int = 16,
) -> dict:
    df = load_nhanes_liver_cohort(include_masld=target_mode == "masld")
    weight_candidates = (
        ("WTSAFPRP",) if target_mode == "masld" else WEIGHT_CANDIDATES
    )
    weight_column = next(
        (column for column in weight_candidates if column in df.columns),
        None,
    )
    if weight_column is None:
        raise ValueError(f"No supported survey weight found: {weight_candidates}")

    target = build_target(df, target_mode)
    design_groups = make_psu_groups(df)
    weight = pd.to_numeric(df[weight_column], errors="coerce")
    target_status_counts = (
        df.loc[weight.notna() & np.isfinite(weight) & weight.gt(0), "MASLD_STATUS"]
        .value_counts(dropna=False)
        .astype(int)
        .to_dict()
        if target_mode == "masld"
        else {}
    )
    valid = target.notna() & weight.notna() & np.isfinite(weight) & weight.gt(0)
    df = df.loc[valid].copy()
    target = target.loc[valid].astype(str)
    weights = weight.loc[valid].to_numpy(dtype=np.float64)
    design_groups = design_groups[valid.to_numpy()]
    features = df.drop(
        columns=[column for column in EXCLUDED_FEATURES if column in df.columns],
        errors="ignore",
    )
    if target_mode == "masld":
        target_source_prefixes = (
            "LUX",
            "LUA",
            "BMX",
            "BPXO",
            "BPQ",
            "ALQ",
            "DIQ",
        )
        features = features.loc[
            :,
            ~features.columns.astype(str).str.upper().str.startswith(target_source_prefixes),
        ]
    features = features.loc[:, ~features.columns.astype(str).str.upper().str.startswith("MCQ510")]
    feature_columns = features.columns.tolist()

    classes = sorted(target.unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"Need at least two target classes; found {classes}")
    class_to_id = {label: index for index, label in enumerate(classes)}
    y = target.map(class_to_id).to_numpy(dtype=np.int64)
    positive_class = {
        "masld": "masld",
        "binary": "liver_condition",
    }.get(target_mode)
    positive_index = class_to_id.get(positive_class) if positive_class is not None else None
    if target_mode in {"binary", "masld"} and positive_index is None:
        raise ValueError(f"Binary target did not include the positive class: {positive_class}")
    if np.min(np.bincount(y)) < cv_splits:
        raise ValueError("Every target class must have at least cv_splits observations")

    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    development_idx, test_idx = next(outer.split(features, y, groups=design_groups))
    x_development = features.iloc[development_idx].reset_index(drop=True)
    y_development = y[development_idx]
    w_development = weights[development_idx]
    groups_development = design_groups[development_idx]
    x_test = features.iloc[test_idx].reset_index(drop=True)
    y_test = y[test_idx]
    w_test = weights[test_idx]
    df_test = df.iloc[test_idx].reset_index(drop=True)

    skipped_models = {}
    tabpfn_reason = tabpfn_license_status()
    if tabpfn_reason:
        skipped_models["tabpfn"] = tabpfn_reason
        print(f"[skip] TabPFN: {tabpfn_reason}")
    active_models = [name for name in MODEL_NAMES if name not in skipped_models]

    oof_sums = {
        name: np.zeros((len(x_development), len(classes)), dtype=np.float64)
        for name in active_models
    }
    oof_counts = np.zeros(len(x_development), dtype=np.int64)
    fold_metric_rows = {name: [] for name in active_models}
    cv_bundles = {name: [] for name in active_models}

    for repeat in range(cv_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=100 + repeat,
        )
        for fold, (train_idx, validation_idx) in enumerate(
            splitter.split(x_development, y_development, groups=groups_development)
        ):
            if len(np.unique(y_development[train_idx])) != len(classes):
                raise ValueError(f"CV fold {fold} lacks at least one class in training")
            for model_name in active_models:
                internal_validation = None
                if model_name == "autoencoder":
                    generator = np.random.default_rng(1000 + repeat * cv_splits + fold)
                    internal_validation = generator.choice(
                        len(train_idx),
                        size=max(1, int(round(len(train_idx) * 0.15))),
                        replace=False,
                    )
                bundle = fit_model(
                    model_name,
                    x_development.iloc[train_idx],
                    y_development[train_idx],
                    w_development[train_idx],
                    seed=1000 + repeat * cv_splits + fold,
                    latent_dim=latent_dim,
                    epochs=epochs,
                    validation_indices=internal_validation,
                )
                cv_bundles[model_name].append(bundle)
                fold_probabilities = predict_probabilities(
                    bundle,
                    x_development.iloc[validation_idx],
                )
                oof_sums[model_name][validation_idx] += fold_probabilities
                oof_counts[validation_idx] += 1
                fold_metric_rows[model_name].append(
                    calculate_metrics(
                        y_development[validation_idx],
                        fold_probabilities,
                        w_development[validation_idx],
                        classes,
                        positive_index,
                    )
                )
            oof_counts[validation_idx] += 1

    if np.any(oof_counts == 0):
        raise RuntimeError("Some development rows did not receive an out-of-fold prediction")
    oof_probabilities = {}
    for name in active_models:
        averaged = oof_sums[name] / oof_counts[:, None]
        averaged /= averaged.sum(axis=1, keepdims=True)
        oof_probabilities[name] = averaged

    selection_metric = "average_precision" if positive_index is not None else "macro_f1"
    model_results = {}
    thresholds = {}
    for model_name, probabilities in oof_probabilities.items():
        threshold = None
        if positive_index is not None:
            threshold = choose_binary_threshold(
                y_development,
                probabilities[:, positive_index],
                w_development,
                positive_index,
            )
            thresholds[model_name] = threshold
        model_results[model_name] = {
            "cv_oof": calculate_metrics(
                y_development,
                probabilities,
                w_development,
                classes,
                positive_index,
                threshold,
            ),
            "cv_fold_balanced_accuracy_mean": float(
                np.mean([row["balanced_accuracy"] for row in fold_metric_rows[model_name]])
            ),
            "cv_fold_balanced_accuracy_std": float(
                np.std([row["balanced_accuracy"] for row in fold_metric_rows[model_name]])
            ),
        }

    selected_model = max(
        active_models,
        key=lambda name: model_results[name]["cv_oof"][selection_metric],
    )
    final_bundles = {}
    test_probabilities = {}
    for model_name in active_models:
        bundle = {"kind": "ensemble", "members": cv_bundles[model_name]}
        final_bundles[model_name] = bundle
        test_probabilities[model_name] = predict_probabilities(bundle, x_test)
        threshold = thresholds.get(model_name)
        model_results[model_name]["test"] = calculate_metrics(
            y_test,
            test_probabilities[model_name],
            w_test,
            classes,
            positive_index,
            threshold,
        )

    total_development_weight = normalize_weights(w_development)
    majority_index = int(
        np.argmax(
            np.bincount(
                y_development,
                weights=total_development_weight,
                minlength=len(classes),
            )
        )
    )
    majority_probabilities = np.zeros((len(y_test), len(classes)), dtype=np.float64)
    majority_probabilities[:, majority_index] = 1.0
    majority_test_prediction = majority_probabilities.argmax(axis=1)
    majority_class_accuracy = float(
        accuracy_score(y_test, majority_test_prediction, sample_weight=w_test)
    )

    subgroup_metrics = {}
    if positive_index is not None:
        selected_probability = test_probabilities[selected_model]
        selected_threshold = thresholds[selected_model]
        selected_prediction = (
            selected_probability[:, positive_index] >= selected_threshold
        ).astype(int)
        for column in ("RIAGENDR", "RIDRETH3"):
            if column not in df_test.columns:
                continue
            subgroup_metrics[column] = {}
            for group_value, indices in df_test.groupby(column, dropna=False).groups.items():
                row_indices = np.asarray(list(indices), dtype=int)
                group_y = (y_test[row_indices] == positive_index).astype(int)
                group_pred = selected_prediction[row_indices]
                group_weights = w_test[row_indices]
                tn_fp_fn_tp = confusion_matrix(
                    group_y,
                    group_pred,
                    labels=[1, 0],
                    sample_weight=group_weights,
                )
                sensitivity = (
                    tn_fp_fn_tp[0, 0] / tn_fp_fn_tp[0].sum()
                    if tn_fp_fn_tp[0].sum() > 0
                    else None
                )
                specificity = (
                    tn_fp_fn_tp[1, 1] / tn_fp_fn_tp[1].sum()
                    if tn_fp_fn_tp[1].sum() > 0
                    else None
                )
                subgroup_metrics[column][str(group_value)] = {
                    "rows": int(len(row_indices)),
                    "weighted_prevalence": float(np.average(group_y, weights=group_weights)),
                    "sensitivity": None if sensitivity is None else float(sensitivity),
                    "specificity": None if specificity is None else float(specificity),
                }

    test_prevalence_weighted = (
        float(np.average(y_test == positive_index, weights=w_test))
        if positive_index is not None
        else None
    )
    metadata = {
        "run_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_mode": target_mode,
        "target_names": classes,
        "positive_class": positive_class,
        "survey_weight": weight_column,
        "survey_design_columns": list(DESIGN_COLUMNS),
        "feature_columns": feature_columns,
        "rows": int(len(features)),
        "class_counts": target.value_counts().sort_index().astype(int).to_dict(),
        "target_status_counts": target_status_counts,
        "cap_threshold": MASLD_CAP_THRESHOLD if target_mode == "masld" else None,
        "development_rows": int(len(x_development)),
        "test_rows": int(len(x_test)),
        "cv_splits": cv_splits,
        "cv_repeats": cv_repeats,
        "selection_metric": selection_metric,
        "selected_model": selected_model,
        "selected_threshold": thresholds.get(selected_model),
        "selected_test": model_results[selected_model]["test"],
        "test_prevalence_weighted": test_prevalence_weighted,
        "majority_class_accuracy": majority_class_accuracy,
        "subgroup_metrics": subgroup_metrics,
        "models": model_results,
        "skipped_models": skipped_models,
    }

    artifacts = Path(artifact_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, bundle in final_bundles.items():
        joblib.dump(bundle, artifacts / f"{name}.joblib")
    joblib.dump(final_bundles[selected_model], artifacts / "selected_model.joblib")
    (artifacts / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results_path = Path(results_file)
    results_path.write_text(build_results_markdown(metadata), encoding="utf-8")
    return metadata


def predict_outcomes(
    input_df: pd.DataFrame,
    artifact_dir: str | Path = "benchmark_masld_artifacts",
) -> pd.DataFrame:
    artifacts = Path(artifact_dir)
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    bundle = joblib.load(artifacts / "selected_model.joblib")
    features = input_df.reindex(columns=metadata["feature_columns"])
    probabilities = predict_probabilities(bundle, features)
    classes = metadata["target_names"]
    positive_class = metadata.get("positive_class")
    positive_index = classes.index(positive_class) if positive_class in classes else None
    if positive_index is not None:
        threshold = metadata["selected_threshold"]
        predictions = np.where(
            probabilities[:, positive_index] >= threshold,
            positive_index,
            1 - positive_index,
        )
    else:
        predictions = probabilities.argmax(axis=1)

    output = pd.DataFrame(index=input_df.index)
    output["predicted_outcome"] = [classes[index] for index in predictions]
    for index, name in enumerate(classes):
        output[f"probability_{name}"] = probabilities[:, index]
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Survey-aware NHANES model benchmark")
    parser.add_argument("--target", choices=["masld", "binary", "diagnosis"], default="masld")
    parser.add_argument("--artifact-dir")
    parser.add_argument("--results-file")
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--cv-repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--latent-dim", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    artifact_defaults = {
        "masld": "benchmark_masld_artifacts",
        "binary": "benchmark_artifacts",
        "diagnosis": "benchmark_diagnosis_artifacts",
    }
    results_defaults = {
        "masld": "results.md",
        "binary": "binary_results.md",
        "diagnosis": "diagnosis_results.md",
    }
    result = train_benchmark(
        target_mode=args.target,
        artifact_dir=args.artifact_dir or artifact_defaults[args.target],
        results_file=args.results_file or results_defaults[args.target],
        cv_splits=args.cv_splits,
        cv_repeats=args.cv_repeats,
        epochs=args.epochs,
        latent_dim=args.latent_dim,
    )
    print(json.dumps(result, indent=2))
