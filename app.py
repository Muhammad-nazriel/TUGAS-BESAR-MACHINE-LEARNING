# app.py (DEPLOY-SAFE + FIX predict_proba untuk Pipeline/ColumnTransformer)
import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
import math

# ===== Path =====
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model" / "best_model.joblib"
META_PATH  = PROJECT_ROOT / "model" / "metadata.json"

st.set_page_config(page_title="Spotify Dance Hit Predictor", page_icon="🎵", layout="centered")

# ===== Spotify-like CSS =====
SPOTIFY_CSS = """
<style>
:root {
  --bg: #121212;
  --panel: #181818;
  --text: #EAEAEA;
  --muted: #B3B3B3;
  --green: #1DB954;
  --border: #2A2A2A;
  --yellow: #F9C74F;
}

html, body, [class*="css"]  {
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

.block-container {
  padding-top: 2rem;
  max-width: 980px;
}

h1, h2, h3, h4 { color: var(--text) !important; }
.small-muted { color: var(--muted); }

.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 16px 18px;
  margin-bottom: 14px;
}

.badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  font-size: 0.85rem;
  background: #2A2A2A;
  color: var(--muted);
  margin-right: 6px;
}

.stButton>button {
  background: var(--green) !important;
  color: #0B0B0B !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 10px 18px !important;
  font-weight: 800 !important;
}
.stButton>button:hover { filter: brightness(1.05); }

.success-box {
  background: rgba(29, 185, 84, 0.12);
  border: 1px solid rgba(29, 185, 84, 0.35);
  border-radius: 14px;
  padding: 14px 16px;
}
.warn-box {
  background: rgba(249, 199, 79, 0.10);
  border: 1px solid rgba(249, 199, 79, 0.35);
  border-radius: 14px;
  padding: 14px 16px;
}
hr { border-color: var(--border); }
</style>
"""
st.markdown(SPOTIFY_CSS, unsafe_allow_html=True)

# ===== Load model + metadata =====
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta

@st.cache_data
def load_feature_ranges(features):
    """
    Range default agar DEPLOY tidak butuh CSV.
    Cocok untuk fitur audio Spotify yang umum.
    """
    stats = {}
    for col in features:
        if col == "tempo":
            stats[col] = {"p1": 60.0, "p99": 200.0, "median": 120.0}
        elif col == "loudness":
            stats[col] = {"p1": -30.0, "p99": 0.0, "median": -10.0}
        elif col == "duration_ms":
            stats[col] = {"p1": 60000.0, "p99": 420000.0, "median": 200000.0}
        elif col == "duration_log":
            stats[col] = {"p1": 10.0, "p99": 13.0, "median": 12.0}
        else:
            stats[col] = {"p1": 0.0, "p99": 1.0, "median": 0.5}
    return stats

model, meta = load_artifacts()
features = meta.get("features_used", [])

if not features:
    st.error("metadata.json tidak berisi 'features_used'. Pastikan file model/metadata.json benar.")
    st.stop()

ranges = load_feature_ranges(features)

# ===== Header =====
model_name = meta.get("best_model", {}).get("name", "Unknown")
selected_by = meta.get("best_model", {}).get("selected_by", "Unknown")

st.markdown(
    f"""
    <div class="card">
      <h1 style="margin:0;">🎵 Spotify Dance Hit Predictor</h1>
      <div class="small-muted" style="margin-top:6px;">
        Prediksi apakah sebuah lagu berpotensi menjadi <b>Dance Hit</b> berdasarkan fitur audio.
      </div>
      <div style="margin-top:10px;">
        <span class="badge">Tema: Spotify</span>
        <span class="badge">Model: {model_name}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ===== Threshold =====
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Pengaturan Prediksi")

threshold = st.slider(
    "Threshold klasifikasi (semakin kecil → lebih mudah jadi 'Dance Hit')",
    min_value=0.01, max_value=0.99, value=0.50, step=0.01
)

st.markdown(
    '<div class="small-muted">Tip: Karena data biasanya imbalance, coba threshold 0.10–0.30 untuk melihat lebih banyak prediksi Dance Hit.</div>',
    unsafe_allow_html=True
)
st.markdown('</div>', unsafe_allow_html=True)

# ===== Inputs =====
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Input Fitur Audio")

col1, col2 = st.columns(2)
inputs = {}

half = (len(features) + 1) // 2
left_feats = features[:half]
right_feats = features[half:]

def input_widget(feat, container):
    r = ranges[feat]
    lo, hi, med = float(r["p1"]), float(r["p99"]), float(r["median"])
    step = float((hi - lo) / 100) if hi > lo else 0.01

    if feat in ["tempo", "loudness", "duration_ms", "duration_log"]:
        return container.number_input(feat, min_value=lo, max_value=hi, value=med, step=step)
    else:
        return container.slider(feat, min_value=lo, max_value=hi, value=med, step=step)

with col1:
    for f in left_feats:
        inputs[f] = input_widget(f, st)

with col2:
    for f in right_feats:
        inputs[f] = input_widget(f, st)

input_df = pd.DataFrame([inputs])

st.markdown("**Preview input:**")
st.dataframe(input_df, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ===== Helper: align input for pipeline =====
def align_input_for_model(model_obj, df: pd.DataFrame, fallback_features: list[str]) -> pd.DataFrame:
    """
    Pastikan kolom input sesuai dengan yang model/pipeline harapkan,
    dan pastikan tipe data numerik (float).
    """
    expected_cols = None
    try:
        # sklearn >= 1.0 biasanya punya feature_names_in_
        expected_cols = list(getattr(model_obj, "feature_names_in_", []))
        if not expected_cols:
            expected_cols = None
    except Exception:
        expected_cols = None

    if expected_cols:
        df2 = df.reindex(columns=expected_cols)
    else:
        df2 = df.reindex(columns=fallback_features)

    # paksa numerik
    df2 = df2.apply(pd.to_numeric, errors="coerce")

    # isi NaN dengan median kolom (atau 0 kalau median tidak ada)
    med = df2.median(numeric_only=True)
    df2 = df2.fillna(med)
    df2 = df2.fillna(0.0)

    return df2

# ===== Predict =====
if st.button("Prediksi"):
    try:
        X = align_input_for_model(model, input_df, features)

        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X)[0][1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(X)[0])
            proba = 1.0 / (1.0 + math.exp(-score))
        else:
            # fallback terakhir
            pred_raw = int(model.predict(X)[0])
            proba = 1.0 if pred_raw == 1 else 0.0

        pred = 1 if proba >= threshold else 0

        if pred == 1:
            st.markdown(
                f'<div class="success-box"><b>✅ Prediksi: Dance Hit</b><br>'
                f'Probabilitas Dance Hit: <b>{proba*100:.4f}%</b> (threshold: {threshold:.2f})</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="warn-box"><b>❌ Prediksi: Bukan Dance Hit</b><br>'
                f'Probabilitas Dance Hit: <b>{proba*100:.4f}%</b> (threshold: {threshold:.2f})</div>',
                unsafe_allow_html=True
            )

    except Exception as e:
        st.error("Terjadi error saat prediksi di environment deploy. Detail ringkas di bawah:")
        st.code(f"{type(e).__name__}: {e}")
        # debug ringan (tidak bocorin data)
        st.write("Kolom input:", list(input_df.columns))
        try:
            st.write("feature_names_in_ model:", list(getattr(model, "feature_names_in_", [])))
        except Exception:
            st.write("feature_names_in_ model: (tidak tersedia)")

st.markdown(
    f'<div class="small-muted" style="margin-top:10px;">'
    f'Model terpilih: {model_name} (dipilih berdasarkan {selected_by})'
    f'</div>',
    unsafe_allow_html=True
)
