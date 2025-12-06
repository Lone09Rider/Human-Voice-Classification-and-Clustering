# Human Voice Classification and Clustering

End-to-end project to clean a voice-feature dataset, train clustering and classification models, and serve predictions through a Streamlit UI where users can manually enter numerical audio features.

## Repository layout
- `data/raw/` — place `human_voice_clustering.zip` (or extracted CSV) here.
- `data/processed/` — train/validation/test splits written here.
- `artifacts/` — persisted scalers and trained models.
- `src/` — Python package with data prep, modeling, and evaluation utilities.
- `config/` — configuration for features, paths, and model settings.
- `app.py` — Streamlit app for manual feature entry and predictions.

## Quickstart
1. Install dependencies (inside the existing venv):
   ```powershell
   "${PWD}/.venv/Scripts/python.exe" -m pip install -r requirements.txt
   ```
2. Place the dataset CSV in `data/raw/voice_features.csv` (columns per `config/features.yaml`).
3. Run preprocessing and model training:
   ```powershell
   "${PWD}/.venv/Scripts/python.exe" train.py
   ```
4. Launch the Streamlit app after training artifacts exist:
   ```powershell
   "${PWD}/.venv/Scripts/streamlit.exe" run app.py
   ```

## Notes
- Top 20 features are selected for the UI input; adjust in `config/features.yaml`.
- Models: KMeans + DBSCAN for clustering; RandomForest + LinearSVM for classification. Extend in `src/models.py`.
- Metrics: accuracy, precision, recall, F1, confusion matrix (classification); silhouette (clustering).
