from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler


@dataclass
class DatasetSplits:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_dataset(csv_path: Path, feature_cols: List[str], label_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")
    df = pd.read_csv(csv_path)
    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing expected feature columns: {missing_features}")
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")
    x = df[feature_cols].copy()
    y = df[label_col].copy()
    return x, y


def build_preprocessor(feature_cols: List[str], scaler: str = "standard") -> ColumnTransformer:
    scaler_step = StandardScaler() if scaler == "standard" else MinMaxScaler()
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler_step),
        ]
    )
    return ColumnTransformer([
        ("numeric", numeric_pipeline, feature_cols),
    ])


def split_data(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
) -> DatasetSplits:
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_relative = val_size / (1 - test_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=val_relative, stratify=y_temp, random_state=random_state
    )
    return DatasetSplits(x_train, x_val, x_test, y_train, y_val, y_test)


def persist_splits(splits: DatasetSplits, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits.x_train.assign(label=splits.y_train).to_csv(out_dir / "train.csv", index=False)
    splits.x_val.assign(label=splits.y_val).to_csv(out_dir / "val.csv", index=False)
    splits.x_test.assign(label=splits.y_test).to_csv(out_dir / "test.csv", index=False)
