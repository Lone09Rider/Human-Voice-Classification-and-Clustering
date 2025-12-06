from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


@dataclass
class ClassifierResult:
    name: str
    model: Pipeline
    metrics: Dict[str, float]
    confusion: np.ndarray


@dataclass
class ClusterResult:
    name: str
    model: Pipeline
    labels: np.ndarray
    silhouette: float | None


def build_clusterers(preprocessor: Pipeline, cfg: dict) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {}
    if "kmeans" in cfg:
        km_cfg = cfg["kmeans"]
        models["kmeans"] = Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "model",
                    KMeans(
                        n_clusters=km_cfg.get("n_clusters", 2),
                        n_init=km_cfg.get("n_init", 10),
                        random_state=km_cfg.get("random_state", 42),
                    ),
                ),
            ]
        )
    if "dbscan" in cfg:
        db_cfg = cfg["dbscan"]
        models["dbscan"] = Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "model",
                    DBSCAN(
                        eps=db_cfg.get("eps", 0.5),
                        min_samples=db_cfg.get("min_samples", 5),
                    ),
                ),
            ]
        )
    return models


def build_classifiers(preprocessor: Pipeline, cfg: dict) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {}
    if "random_forest" in cfg:
        rf_cfg = cfg["random_forest"]
        models["random_forest"] = Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=rf_cfg.get("n_estimators", 300),
                        max_depth=rf_cfg.get("max_depth"),
                        random_state=rf_cfg.get("random_state", 42),
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if "linear_svm" in cfg:
        svm_cfg = cfg["linear_svm"]
        models["linear_svm"] = Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "model",
                    SVC(
                        kernel=svm_cfg.get("kernel", "linear"),
                        C=svm_cfg.get("C", 1.0),
                        probability=svm_cfg.get("probability", True),
                        random_state=svm_cfg.get("random_state", 42),
                    ),
                ),
            ]
        )
    return models


def evaluate_classifier(model: Pipeline, x: pd.DataFrame, y: pd.Series) -> Tuple[Dict[str, float], np.ndarray]:
    preds = model.predict(x)
    metrics = {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
    }
    return metrics, confusion_matrix(y, preds)


def evaluate_clusterer(model: Pipeline, x: pd.DataFrame) -> Tuple[np.ndarray, float | None]:
    labels = model.fit_predict(x)
    model_step = model.named_steps["model"]
    prep = model.named_steps["prep"]
    try:
        transformed = prep.transform(x)
    except Exception:
        transformed = x
    unique = np.unique(labels)
    silhouette = None
    if len(unique) > 1 and (len(unique) > 1 or -1 not in unique):
        try:
            silhouette = float(silhouette_score(transformed, labels))
        except Exception:
            silhouette = None
    return labels, silhouette
