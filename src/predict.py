"""
predict.py
----------
Dynamic prediction script for Parkinson’s Disease.
Takes input features from the user at runtime.
"""

import numpy as np
import pandas as pd
from utils import load_model

# Feature names in correct order (MUST match training)
FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
    "MDVP:PPQ", "Jitter:DDP", "MDVP:Shimmer",
    "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE"
]

def predict_parkinsons():
    # Load trained model and scaler
    saved = load_model("models/best_model.pkl")
    model = saved["model"]
    scaler = saved["scaler"]

    print("\nEnter patient voice feature values:\n")

    user_input = []
    for feature in FEATURE_NAMES:
        while True:
            try:
                value = float(input(f"{feature}: "))
                user_input.append(value)
                break
            except ValueError:
                print("❌ Please enter a valid numeric value.")

    # Convert input into DataFrame (FIXES WARNING)
    input_df = pd.DataFrame([user_input], columns=FEATURE_NAMES)

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    print("\nPrediction Result:")
    if prediction == 1:
        print("⚠️ Parkinson’s Disease Detected")
    else:
        print("✅ Healthy (No Parkinson’s Disease)")


# -------------------------------
# Run Prediction
# -------------------------------
if __name__ == "__main__":
    predict_parkinsons()
