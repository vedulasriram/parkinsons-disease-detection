"""
shap_explainer.py
-----------------
Generates SHAP explanations for the trained model
to interpret feature importance.
"""

import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_shap_explanation():
    # Load trained model
    saved = joblib.load("models/best_model.pkl")
    model = saved["model"]

    # Load dataset
    df = pd.read_csv("data\Parkinsson.csv")
    X = df.drop(columns=["name", "status"])

    # Create SHAP explainer (Tree-based models supported)
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    # Create output directory
    os.makedirs("results/plots", exist_ok=True)

    # SHAP summary plot
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("results/plots/shap_summary.png")
    plt.close()

    print("SHAP explanation generated successfully.")
    print("Saved at: results/plots/shap_summary.png")


# -------------------------------
# Run SHAP explanation
# -------------------------------
if __name__ == "__main__":
    generate_shap_explanation()
