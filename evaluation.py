# ==================================================
# EVALUATION SCRIPT FOR YOUR PROJECT STRUCTURE
# ==================================================

import joblib
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

print("\n========== MODEL EVALUATION ==========\n")

# --------------------------------------------------
# STEP 1: LOAD SAVED MODEL + SCALER
# --------------------------------------------------

saved_obj = joblib.load("models/best_model.pkl")

best_model = saved_obj["model"]
scaler = saved_obj["scaler"]

print("Model and scaler loaded successfully.")

# --------------------------------------------------
# STEP 2: LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/Parkinsson.csv")

# Drop name column
df = df.drop(columns=["name"])

X = df.drop("status", axis=1)
y = df["status"]

# Apply SAME preprocessing logic
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply saved scaler (DO NOT refit)
X_test = scaler.transform(X_test)

print("Dataset prepared successfully.")

# --------------------------------------------------
# STEP 3: PREDICTIONS
# --------------------------------------------------

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# STEP 4: METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# STEP 5: CONFUSION MATRIX
# --------------------------------------------------

os.makedirs("results/plots", exist_ok=True)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "Parkinson"],
    yticklabels=["Healthy", "Parkinson"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.savefig("results/plots/confusion_matrix.png")
plt.close()

print("Confusion Matrix saved.")

# --------------------------------------------------
# STEP 6: ROC CURVE
# --------------------------------------------------

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.tight_layout()
plt.savefig("results/plots/roc_curve.png")
plt.close()

print(f"ROC Curve saved.")
print(f"AUC Score: {roc_auc:.4f}")

print("\n========== EVALUATION COMPLETED ==========\n")