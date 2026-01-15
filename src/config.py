# src/config.py
from pathlib import Path

# Root project = folder yang berisi app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Path data & model
DATA_PATH = PROJECT_ROOT / "data" / "modified-spotify-dataset.csv"

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"

# Target
TARGET_COL = "is_dance_hit"

# Fitur X yang disarankan (aman & mudah dijelaskan)
FEATURE_COLS = [
    "danceability",
    "energy",
    "tempo",
    "loudness",
    "valence",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "duration_log",  # kalau tidak ada, nanti fallback ke duration_ms
]
