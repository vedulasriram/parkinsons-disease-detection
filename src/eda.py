import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def perform_eda(df, save_path="results/plots"):
    """
    Performs detailed exploratory data analysis on the dataset
    """

    os.makedirs(save_path, exist_ok=True)

    # -------------------------------
    # 1. Dataset Overview
    # -------------------------------
    print("\n[EDA] Dataset Shape:", df.shape)
    print("\n[EDA] Dataset Info:")
    print(df.info())
    print("\n[EDA] Missing Values:\n", df.isnull().sum())

    # -------------------------------
    # 2. Class Distribution
    # -------------------------------
    plt.figure(figsize=(6, 4))
    sns.countplot(x="status", data=df)
    plt.title("Class Distribution (0 = Healthy, 1 = Parkinson's)")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{save_path}/class_distribution.png")
    plt.close()

    # -------------------------------
    # 3. Statistical Summary
    # -------------------------------
    print("\n[EDA] Statistical Summary:")
    print(df.describe())

    # -------------------------------
    # 4. Feature Distribution (Key Voice Features)
    # -------------------------------
    selected_features = [
        "MDVP:Jitter(%)",
        "MDVP:Shimmer",
        "HNR",
        "RPDE",
        "DFA"
    ]

    for feature in selected_features:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[feature], kde=True, bins=30)
        plt.title(f"Distribution of {feature}")
        plt.tight_layout()
        plt.savefig(f"{save_path}/{feature}_distribution.png")
        plt.close()

    # -------------------------------
    # 5. Correlation Analysis
    # -------------------------------
    plt.figure(figsize=(14, 10))
    corr = df.drop(columns=["name"]).corr()
    sns.heatmap(corr, cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{save_path}/correlation_heatmap.png")
    plt.close()

    print("\n[EDA] Exploratory Data Analysis Completed.")
