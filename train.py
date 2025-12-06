from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import load_dataset, build_preprocessor, split_data, persist_splits
from src.models import build_clusterers, build_classifiers, evaluate_classifier, evaluate_clusterer
from src.utils import load_yaml, save_json, save_joblib


ROOT = Path(__file__).resolve().parent
CFG_FEATURES = ROOT / "config" / "features.yaml"
CFG_MODELS = ROOT / "config" / "models.yaml"


def main() -> None:
    features_cfg = load_yaml(CFG_FEATURES)
    models_cfg = load_yaml(CFG_MODELS)

    selected_features = features_cfg.get("selected_features", features_cfg["all_features"])
    feature_cols = selected_features
    label_col = features_cfg["label_column"]

    csv_path = ROOT / models_cfg["io"]["raw_csv"]
    processed_dir = ROOT / models_cfg["io"]["processed_dir"]
    scaler_path = ROOT / models_cfg["io"]["scaler_path"]
    classifier_path = ROOT / models_cfg["io"]["classifier_path"]
    clusterer_path = ROOT / models_cfg["io"]["clusterer_path"]
    feature_order_path = ROOT / models_cfg["io"]["feature_order_path"]

    x, y = load_dataset(csv_path, feature_cols, label_col)
    splits = split_data(
        x,
        y,
        test_size=features_cfg["split"]["test_size"],
        val_size=features_cfg["split"]["val_size"],
        random_state=features_cfg["split"]["random_state"],
    )
    persist_splits(splits, processed_dir)

    preprocessor = build_preprocessor(feature_cols, scaler=features_cfg.get("scaler", "standard"))

    clusterers = build_clusterers(preprocessor, models_cfg.get("clustering", {}))
    cluster_metrics = {}
    for name, model in clusterers.items():
        labels, silhouette = evaluate_clusterer(model, splits.x_train)
        cluster_metrics[name] = {
            "silhouette": silhouette,
            "n_clusters": int(len(set(labels))),
        }
        save_joblib(model, ROOT / f"artifacts/{name}_clusterer.pkl")

    classifiers = build_classifiers(preprocessor, models_cfg.get("classification", {}))
    classifier_results = {}
    best_model_name = None
    best_f1 = -1.0
    best_model = None
    for name, model in classifiers.items():
        model.fit(splits.x_train, splits.y_train)
        val_metrics, val_conf = evaluate_classifier(model, splits.x_val, splits.y_val)
        test_metrics, test_conf = evaluate_classifier(model, splits.x_test, splits.y_test)
        classifier_results[name] = {
            "val": {**val_metrics, "confusion": val_conf.tolist()},
            "test": {**test_metrics, "confusion": test_conf.tolist()},
        }
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_model_name = name
            best_model = model

    if best_model is None:
        raise RuntimeError("No classifier was trained; check configuration")

    save_joblib(best_model, classifier_path)
    save_joblib(preprocessor, scaler_path)
    save_json({"feature_order": feature_cols, "selected_features": selected_features}, feature_order_path)

    metrics_out = {
        "cluster_metrics": cluster_metrics,
        "classifier_metrics": classifier_results,
        "best_classifier": best_model_name,
    }
    save_json(metrics_out, ROOT / "artifacts" / "metrics.json")

    print(f"Saved best classifier: {best_model_name} -> {classifier_path}")
    print("Cluster metrics:", cluster_metrics)
    print("Classifier metrics:", {k: v["val"] for k, v in classifier_results.items()})


if __name__ == "__main__":
    main()
