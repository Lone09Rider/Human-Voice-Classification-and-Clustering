from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.utils import load_yaml, load_joblib

ROOT = Path(__file__).resolve().parent
CFG_FEATURES = ROOT / "config" / "features.yaml"
ARTIFACTS = ROOT / "artifacts"


@st.cache_data
def load_feature_cfg() -> Dict:
    return load_yaml(CFG_FEATURES)


@st.cache_resource
def load_artifacts():
    clf_path = ARTIFACTS / "classifier.pkl"
    cluster_path = ARTIFACTS / "kmeans_clusterer.pkl"
    classifier = load_joblib(clf_path) if clf_path.exists() else None
    clusterer = load_joblib(cluster_path) if cluster_path.exists() else None
    return classifier, clusterer


def collect_inputs(feature_names: List[str]) -> pd.DataFrame:
    values = {}
    for name in feature_names:
        values[name] = st.number_input(name, value=0.0, format="%.4f")
    return pd.DataFrame([values])


def main():
    st.title("Human Voice Classification and Clustering")
    st.write("Enter numerical audio features to get cluster and gender predictions.")

    cfg = load_feature_cfg()
    selected_features: List[str] = cfg.get("selected_features", cfg.get("all_features", []))
    classifier, clusterer = load_artifacts()

    user_df = collect_inputs(selected_features)

    if st.button("Predict"):
        if classifier is None:
            st.error("Classifier artifact not found. Run train.py first.")
        else:
            preds = classifier.predict(user_df)[0]
            proba = None
            try:
                proba = classifier.predict_proba(user_df)[0][1]
            except Exception:
                proba = None
            st.success(f"Gender prediction: {'male' if preds == 1 else 'female'}")
            if proba is not None:
                st.info(f"Confidence (class 1): {proba:.3f}")

        if clusterer is None:
            st.warning("Clusterer artifact not found. Train to enable clustering output.")
        else:
            try:
                cluster_label = clusterer.predict(user_df)[0]
                st.write(f"Cluster assignment: {cluster_label}")
            except Exception as exc:
                st.warning(f"Cluster prediction unavailable: {exc}")

    st.caption("Ensure artifacts/classifier.pkl exists by running train.py after placing the dataset.")


if __name__ == "__main__":
    main()
