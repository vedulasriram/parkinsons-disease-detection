"""
main.py
-------
Main execution file for Parkinson's Disease Detection Project.

Pipeline:
1. Load dataset
2. Perform Exploratory Data Analysis (EDA)
3. Preprocess data
4. Train multiple ML models
5. Evaluate models
6. Save best model and all models
"""

# --------------------------------------------------
# Imports
# --------------------------------------------------
import os
import sys
import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_data
from src.eda import perform_eda
from src.preprocessing import preprocess_data
from src.model_training import get_models
from src.evaluation import evaluate
from src.utils import create_dir

# --------------------------------------------------
# Main Function
# --------------------------------------------------
def main():
    print("\n========== Parkinson’s Disease Detection ==========\n")

    # --------------------------------------------------
    # 1. Load Dataset
    # --------------------------------------------------
    print("[STEP 1] Loading dataset...")
    df = load_data("data/Parkinsson.csv")
    print("Dataset loaded successfully.")
    print("Shape:", df.shape)

    # --------------------------------------------------
    # 2. Exploratory Data Analysis
    # --------------------------------------------------
    print("\n[STEP 2] Performing Exploratory Data Analysis (EDA)...")
    create_dir("results/plots")
    perform_eda(df)
    print("EDA completed. Plots saved in results/plots/")

    # --------------------------------------------------
    # 3. Data Preprocessing
    # --------------------------------------------------
    print("\n[STEP 3] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    print("Preprocessing completed.")
    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])

    # --------------------------------------------------
    # 4. Model Training
    # --------------------------------------------------
    print("\n[STEP 4] Training Machine Learning Models...")
    models = get_models()
    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        accuracy, report = evaluate(model, X_test, y_test)
        results[name] = accuracy
        print(f"Accuracy: {accuracy:.4f}")
        print("Classification Report:")
        print(report)
    # --------------------------------------------------
    # 5. Select Best Model
    # --------------------------------------------------
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    print("\n[STEP 5] Model Selection")
    print(f"Best Model: {best_model_name}")
    print(f"Best Accuracy: {results[best_model_name]:.4f}")
    # --------------------------------------------------
    # 6. Save Models
    # --------------------------------------------------
    print("\n[STEP 6] Saving trained models...")
    create_dir("models")

    # Save best model
    joblib.dump(
        {
            "model": best_model,
            "scaler": scaler
        },
        "models/best_model.pkl"
    )

    # Save all models
    joblib.dump(
        {
            "models": models,
            "scaler": scaler
        },
        "models/all_models.pkl"
    )

    print("Models saved successfully in 'models/' directory.")

    print("\n========== PIPELINE COMPLETED SUCCESSFULLY ==========\n")


# --------------------------------------------------
# Entry Point
# --------------------------------------------------
if __name__ == "__main__":
    main()
