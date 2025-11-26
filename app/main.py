# app/main.py

import sys
import os

# -------------------------------------------------------
# FIXED IMPORT SYSTEM (required for Streamlit)
# -------------------------------------------------------
# Add project root to the system path so absolute imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.predict import load_pipeline, predict_text_list

# -------------------------------------------------------
# Standard imports
# -------------------------------------------------------
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# -------------------------------------------------------
# Streamlit App Configuration
# -------------------------------------------------------
st.set_page_config(page_title="Fake News Detector", layout="wide")

st.title("Fake News Detector — Headline Classifier")
st.markdown("Model trained on Kaggle Fake & Real News dataset. Predicts whether a headline is **Fake** or **Real** with confidence score.")

# -------------------------------------------------------
# Load the ML Pipeline
# -------------------------------------------------------
@st.cache_resource
def get_pipeline():
    return load_pipeline()

pipeline = None
try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"Model not found. Train the model first using:\n\n`python -m src.train`\n\nError: {e}")

# -------------------------------------------------------
# UI — Single Headline Prediction
# -------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Single Headline Prediction")

    user_input = st.text_area("Enter a news headline:", height=120)

    if st.button("Predict headline"):
        if pipeline is None:
            st.error("Pipeline not available.")
        elif not user_input.strip():
            st.warning("Please enter a headline.")
        else:
            res = predict_text_list(pipeline, [user_input])[0]
            label = "Real" if res["label"] == 1 else "Fake"
            prob = res["prob"] if res["prob"] is not None else 0.0

            # Color-coded result
            if res["label"] == 1:
                st.success(f"Prediction: **{label}** ({prob:.2f})")
            else:
                st.error(f"Prediction: **{label}** ({prob:.2f})")

            st.write("### Prediction Details")
            st.write(pd.DataFrame([res]))

# -------------------------------------------------------
# UI — Batch CSV Upload
# -------------------------------------------------------
with col2:
    st.header("Batch CSV Upload")
    uploaded = st.file_uploader("Upload CSV (must contain `title` or `text` column)", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)

        # Identify text column
        if "title" in df.columns:
            texts = df["title"].astype(str).tolist()
        elif "text" in df.columns:
            texts = df["text"].astype(str).tolist()
        else:
            first_col = df.columns[0]
            texts = df[first_col].astype(str).tolist()

        results = predict_text_list(pipeline, texts)
        out_df = pd.DataFrame(results)

        st.write("### Sample Predictions")
        st.dataframe(out_df.head(10))

        csv_bytes = out_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Full Predictions (CSV)", data=csv_bytes, file_name="predictions.csv")

# -------------------------------------------------------
# Metrics Section
# -------------------------------------------------------
st.markdown("---")
st.header("Training Performance & Visuals")

metrics_path = Path("models/metrics.json")

if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    st.subheader("Model Metrics")
    st.json(metrics)
else:
    st.warning("`metrics.json` not found. Run training first.")

# -------------------------------------------------------
# Visualization on Sample Data
# -------------------------------------------------------
st.write("### Class Distribution (sample of Fake + Real headlines)")

sample_fake_path = Path("data/Fake.csv")
sample_true_path = Path("data/True.csv")

if sample_fake_path.exists() and sample_true_path.exists() and pipeline is not None:

    fake = pd.read_csv(sample_fake_path)[["title"]].rename(columns={"title": "text"}).dropna().head(200)
    real = pd.read_csv(sample_true_path)[["title"]].rename(columns={"title": "text"}).dropna().head(200)

    sample_df = pd.concat([fake, real])
    sample_texts = sample_df["text"].astype(str).tolist()

    sample_predictions = predict_text_list(pipeline, sample_texts)
    pred_df = pd.DataFrame(sample_predictions)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=pred_df, x="label", ax=ax)
    ax.set_xticklabels(["Fake (0)", "Real (1)"])
    ax.set_title("Predicted Class Counts on Sample")
    st.pyplot(fig)

st.markdown("---")
st.caption("Model & app created for internship project. See README for instructions.")
