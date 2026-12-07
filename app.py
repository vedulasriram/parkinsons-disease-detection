# ==========================================================
# Parkinson’s Disease Detection – Streamlit Application
# ==========================================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import tempfile

from sklearn.metrics import accuracy_score, roc_auc_score

# Audio + Recorder
import librosa
from streamlit_webrtc import webrtc_streamer, AudioProcessorBase
import av
from scipy.io.wavfile import write

# ----------------------------------------------------------
# Page Config
# ----------------------------------------------------------
st.set_page_config(
    page_title="Parkinson’s Disease Detection",
    layout="wide"
)

st.title("🧠 Parkinson’s Disease Detection System")
st.write("Machine Learning–based Early Detection ")

# ----------------------------------------------------------
# Load Models
# ----------------------------------------------------------
@st.cache_resource
def load_models():
    best = joblib.load("models/best_model.pkl")
    all_models = joblib.load("models/all_models.pkl")
    return best, all_models

best_saved, all_saved = load_models()
best_model = best_saved["model"]
scaler = best_saved["scaler"]
models = all_saved["models"]

# ----------------------------------------------------------
# Load Dataset (for feature names & dashboard)
# ----------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data\Parkinsson.csv")

df = load_data()
X = df.drop(columns=["name", "status"])
y = df["status"]

# ----------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "📊 Model Comparison Dashboard",
        "🧪 Manual Feature Prediction",
    ]
)

# ==========================================================
# 🏠 HOME
# ==========================================================
if page == "🏠 Home":
    st.header("About the Project")
    st.markdown(
        """
        This system predicts **Parkinson’s Disease** using **Machine Learning**
        models trained on biomedical voice features.

        **Key Features**
        - Exploratory Data Analysis (EDA)
        - Multiple ML Models + XGBoost
        - Model comparison dashboard
        - Manual and voice-based prediction
        - Real-time browser voice recording
        """
    )

# ==========================================================
# 📊 MODEL COMPARISON DASHBOARD
# ==========================================================
elif page == "📊 Model Comparison Dashboard":
    st.header("📊 Model Performance Comparison")

    results = []
    X_scaled = scaler.transform(X)

    for name, model in models.items():
        y_pred = model.predict(X_scaled)
        y_prob = model.predict_proba(X_scaled)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y, y_pred),
            "ROC-AUC": roc_auc_score(y, y_prob)
        })

    results_df = pd.DataFrame(results)
    st.dataframe(results_df)

    st.subheader("Accuracy Comparison")
    st.bar_chart(results_df.set_index("Model")["Accuracy"])

# ==========================================================
# 🧪 MANUAL FEATURE PREDICTION
# ==========================================================
elif page == "🧪 Manual Feature Prediction":
    st.header("🧪 Manual Feature Input")

    feature_names = X.columns.tolist()
    input_features = []

    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        with cols[i % 3]:
            value = st.number_input(feature, value=0.0)
            input_features.append(value)

    if st.button("Predict"):
        input_df = pd.DataFrame([input_features], columns=X.columns)
        input_scaled = scaler.transform(input_df)
        prediction = best_model.predict(input_scaled)[0]

        if prediction == 1:
            st.error("⚠️ Parkinson’s Disease Detected")
        else:
            st.success("✅ Healthy (No Parkinson’s Disease)")


# ----------------------------------------------------------
# Footer
# ----------------------------------------------------------
st.markdown("---")
st.caption("Parkinson’s Disease Detection using Machine Learning")
