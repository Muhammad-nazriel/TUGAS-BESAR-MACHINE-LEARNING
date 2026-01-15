# src/evaluate.py
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    roc_auc_score
)

from src.config import DATA_PATH, MODEL_PATH, TARGET_COL, FEATURE_COLS
from src.utils import load_dataset, ensure_features, validate_target


def main():
    df = load_dataset(str(DATA_PATH))
    validate_target(df, TARGET_COL)

    used_features = ensure_features(df, FEATURE_COLS)
    X = df[used_features].copy()
    y = df[TARGET_COL].copy()

    # split supaya evaluasi fair
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(MODEL_PATH)

    # Prediksi kelas
    y_pred = model.predict(X_test)
    print("=== Classification Report (Test Set) ===")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(values_format="d")
    plt.title("Confusion Matrix (Test Set)")
    plt.show()

    # ROC Curve + AUC (pakai score probabilitas)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]  # probabilitas kelas 1
        auc = roc_auc_score(y_test, y_score)
        print(f"ROC-AUC (Test Set): {auc:.4f}")

        RocCurveDisplay.from_predictions(y_test, y_score)
        plt.title("ROC Curve (Test Set)")
        plt.show()
    else:
        print("Model tidak memiliki predict_proba, ROC Curve tidak dibuat.")


if __name__ == "__main__":
    main()
