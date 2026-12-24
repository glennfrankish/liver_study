import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from liver_study import load_nhanes_liver_cohort


class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16):
        super().__init__()
        hidden_dim = max(latent_dim * 2, min(128, input_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def build_target(df: pd.DataFrame, target_mode: str) -> pd.Series:
    if target_mode == "masld":
        if "MASLD" not in df:
            raise ValueError("MASLD outcome is required; load the cohort with include_masld=True")
        return df["MASLD"].astype("string")

    if target_mode == "binary":
        if "MCQ160L" not in df:
            raise ValueError("MCQ160L is required for binary classification")
        target = pd.to_numeric(df["MCQ160L"], errors="coerce")
        return target.map({1: "liver_condition", 2: "no_liver_condition"})

    if target_mode == "diagnosis":
        if "diagnosis_type" not in df:
            raise ValueError("diagnosis_type is required for diagnosis classification")
        target = df["diagnosis_type"].astype("string").str.strip()
        liver_condition = pd.to_numeric(df["MCQ160L"], errors="coerce")
        target = target.where(liver_condition.eq(1))
        return target.mask(target.eq("") | target.isna())

    raise ValueError("target_mode must be 'masld', 'binary', or 'diagnosis'")


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    excluded = {
        "SEQN",
        "RIDSTATR",
        "SDDSRVYR",
        "WTMECPRP",
        "WTMEC2YR",
        "SDMVSTRA",
        "SDMVPSU",
        "MCQ160L",
        "diagnosis_type",
        "FIB4",
        "WTSAFPRP",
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
    feature_columns = [
        column
        for column in df.columns
        if column not in excluded
        and not str(column).upper().startswith("MCQ510")
        and not str(column).upper().startswith(
            ("LUX", "LUA", "BMX", "BPXO", "BPQ", "ALQ", "DIQ")
        )
    ]
    return df[feature_columns].copy(), feature_columns


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical_names = {"RIAGENDR", "RIDRETH3", "DMDEDUC2"}
    categorical_columns = [
        column
        for column in features.columns
        if column in categorical_names or not pd.api.types.is_numeric_dtype(features[column])
    ]
    numeric_columns = [
        column for column in features.columns if column not in categorical_columns
    ]

    transformers = []
    if numeric_columns:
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
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__MISSING__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers)


def train_autoencoder(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    latent_dim: int,
    epochs: int,
) -> tuple[TabularAutoencoder, list[float]]:
    torch.manual_seed(42)
    np.random.seed(42)

    model = TabularAutoencoder(train_x.shape[1], latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.MSELoss()

    train_tensor = torch.tensor(train_x, dtype=torch.float32)
    validation_tensor = torch.tensor(validation_x, dtype=torch.float32)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=64, shuffle=True)

    history = []
    best_state = None
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    model.train()
    for epoch in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = loss_function(reconstructed, batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = loss_function(
                model(validation_tensor),
                validation_tensor,
            ).item()
        model.train()

        history.append(validation_loss)
        if validation_loss < best_validation_loss - 1e-5:
            best_validation_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 8:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def encode(model: TabularAutoencoder, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        tensor = torch.tensor(x, dtype=torch.float32)
        return model.encode(tensor).numpy()


def reconstruction_errors(model: TabularAutoencoder, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        tensor = torch.tensor(x, dtype=torch.float32)
        reconstructed = model(tensor)
        return ((reconstructed - tensor).pow(2).mean(dim=1)).numpy()


def classification_metrics(
    target_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    labels = list(range(len(target_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=labels)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classes": target_names,
    }


def train(
    target_mode: str = "masld",
    artifact_dir: str | Path | None = None,
    epochs: int = 35,
    latent_dim: int = 16,
    results_file: str | Path | None = None,
    cv_splits: int = 3,
    cv_repeats: int = 2,
) -> dict:
    from benchmark_models import train_benchmark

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
    if target_mode not in artifact_defaults:
        raise ValueError(f"Unknown target mode: {target_mode}")
    return train_benchmark(
        target_mode=target_mode,
        artifact_dir=artifact_dir or artifact_defaults[target_mode],
        epochs=epochs,
        latent_dim=latent_dim,
        results_file=results_file or results_defaults[target_mode],
        cv_splits=cv_splits,
        cv_repeats=cv_repeats,
    )


def predict_diagnosis(
    input_df: pd.DataFrame,
    artifact_dir: str | Path = "benchmark_artifacts",
) -> pd.DataFrame:
    from benchmark_models import predict_outcomes

    return predict_outcomes(input_df, artifact_dir)


def predict_masld(
    input_df: pd.DataFrame,
    artifact_dir: str | Path = "benchmark_masld_artifacts",
) -> pd.DataFrame:
    from benchmark_models import predict_outcomes

    return predict_outcomes(input_df, artifact_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark NHANES liver-outcome models")
    parser.add_argument("--target", choices=["masld", "binary", "diagnosis"], default="masld")
    parser.add_argument("--artifact-dir")
    parser.add_argument("--results-file")
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--cv-repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--latent-dim", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = train(
        target_mode=arguments.target,
        artifact_dir=arguments.artifact_dir,
        epochs=arguments.epochs,
        latent_dim=arguments.latent_dim,
        results_file=arguments.results_file,
        cv_splits=arguments.cv_splits,
        cv_repeats=arguments.cv_repeats,
    )
    print(json.dumps(result, indent=2))
