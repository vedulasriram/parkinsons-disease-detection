"""
utils.py
---------
This module contains reusable utility functions used across the project.
Keeping common logic here improves code readability, modularity,
and maintainability — which is expected in final year projects.
"""

import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# -------------------------------------------------
# 1. Create Directory Safely
# -------------------------------------------------
def create_dir(path):
    """
    Creates a directory if it does not already exist.
    Prevents runtime errors during file saving.
    """
    if not os.path.exists(path):
        os.makedirs(path)

# -------------------------------------------------
# 2. Save Trained Model and Scaler
# -------------------------------------------------
def save_model(model, scaler, filepath):
    """
    Saves the trained model and scaler together.
    This ensures consistent preprocessing during inference.
    """
    joblib.dump(
        {
            "model": model,
            "scaler": scaler
        },
        filepath
    )

# -------------------------------------------------
# 3. Load Trained Model
# -------------------------------------------------
def load_model(filepath):
    """
    Loads a previously saved model and scaler.
    Used during prediction or deployment.
    """
    return joblib.load(filepath)

# -------------------------------------------------
# 4. Plot Confusion Matrix
# -------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    """
    Plots and saves a confusion matrix for model evaluation.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# -------------------------------------------------
# 5. Plot ROC Curve
# -------------------------------------------------
def plot_roc_curve(y_true, y_prob, model_name, save_path):
    """
    Plots ROC curve and calculates AUC score.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    return roc_auc
