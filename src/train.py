# src/train.py
import json
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import DATA_PATH, MODEL_DIR, MODEL_PATH, META_PATH, TARGET_COL, FEATURE_COLS
from src.utils import load_dataset, ensure_features, validate_target

def build_preprocess(numeric_features: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features)],
        remainder="drop",
        verbose_feature_names_out=False
    )
    return preprocessor

def try_build_xgboost():
    """Coba pakai XGBoost, kalau gagal return None."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )
    except Exception:
        return None

def evaluate_model(pipe: Pipeline, X_test, y_test):
    y_pred = pipe.predict(X_test)
    f1 = f1_score(y_test, y_pred)

    auc = np.nan
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)

    return float(f1), float(auc)

def main():
    df = load_dataset(str(DATA_PATH))
    validate_target(df, TARGET_COL)

    used_features = ensure_features(df, FEATURE_COLS)
    if len(used_features) < 5:
        raise ValueError(f"Fitur yang tersedia kurang dari 5. Fitur tersedia: {used_features}")

    X = df[used_features].copy()
    y = df[TARGET_COL].copy()

    # split stratify cocok untuk klasifikasi biner
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = build_preprocess(used_features)

    # Baseline
    baseline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    # Advanced
    xgb = try_build_xgboost()
    if xgb is not None:
        advanced_name = "XGBoost"
        advanced_model = xgb
    else:
        advanced_name = "RandomForest (fallback)"
        advanced_model = RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

    advanced = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", advanced_model)
    ])

    # Train
    baseline.fit(X_train, y_train)
    advanced.fit(X_train, y_train)

    # Evaluate (pakai F1 karena bisa saja imbalance)
    b_f1, b_auc = evaluate_model(baseline, X_test, y_test)
    a_f1, a_auc = evaluate_model(advanced, X_test, y_test)

    results = {
        "features_used": used_features,
        "baseline": {"name": "LogisticRegression", "f1": b_f1, "auc": b_auc},
        "advanced": {"name": advanced_name, "f1": a_f1, "auc": a_auc},
    }

    # pilih terbaik by F1
    if a_f1 >= b_f1:
        best = advanced
        best_name = advanced_name
    else:
        best = baseline
        best_name = "LogisticRegression"

    results["best_model"] = {"name": best_name, "selected_by": "F1-score"}

    # Save model + metadata
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("✅ Training selesai. Ringkasan hasil:")
    print(json.dumps(results, indent=2))
    print(f"✅ Model tersimpan di: {MODEL_PATH}")
    print(f"✅ Metadata tersimpan di: {META_PATH}")

if __name__ == "__main__":
    main()
