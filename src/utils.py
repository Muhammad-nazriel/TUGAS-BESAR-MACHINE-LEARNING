# src/utils.py
import pandas as pd

def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load dataset CSV."""
    return pd.read_csv(csv_path)

def ensure_features(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """
    Pastikan fitur tersedia.
    - Jika duration_log tidak ada tetapi duration_ms ada, ganti.
    - Buang fitur yang tidak tersedia.
    """
    cols = feature_cols.copy()

    if "duration_log" in cols and "duration_log" not in df.columns:
        if "duration_ms" in df.columns:
            cols[cols.index("duration_log")] = "duration_ms"
        else:
            cols.remove("duration_log")

    cols = [c for c in cols if c in df.columns]
    return cols

def validate_target(df: pd.DataFrame, target_col: str) -> None:
    """Validasi kolom target ada dan isinya biner."""
    if target_col not in df.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan di dataset.")

    uniq = sorted(df[target_col].dropna().unique().tolist())
    if len(uniq) != 2:
        raise ValueError(
            f"Target '{target_col}' tidak terlihat biner. Unique values: {uniq}"
        )
