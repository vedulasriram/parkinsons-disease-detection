<div align="center">

# 🧠 Parkinson's Disease Detection

### Machine learning pipeline and Streamlit app for detecting Parkinson's disease from biomedical voice measurements

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-1E8CBE?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-8A2BE2?style=for-the-badge)

</div>

---

## 📌 Overview

Parkinson's disease often affects a person's voice long before other symptoms become obvious. This project uses that link to build an end-to-end machine learning system that classifies a person as **Healthy** or **Parkinson's** from measurable voice characteristics such as jitter, shimmer, noise ratios, and nonlinear dynamics features.

The project covers the complete workflow: data loading, exploratory analysis, preprocessing, training and comparing multiple models, evaluation, model explainability with SHAP, and an interactive Streamlit web app.

---

## ✨ Key Features

- 📊 **Exploratory Data Analysis**: class distribution, correlation heatmap, and feature distributions (RPDE, DFA, HNR)
- 🤖 **Multiple ML models** trained and compared, including **XGBoost**, with the best model selected automatically by accuracy
- 🧮 **Proper preprocessing**: train/test split with a saved scaler that is reused at prediction time (no data leakage)
- 📈 **Detailed evaluation**: accuracy, classification report, confusion matrix, and ROC curve
- 🔍 **Explainable AI** using SHAP to show which voice features drive predictions
- 🎙️ **Audio feature extraction** module built with Librosa
- 🖥️ **Streamlit web app** with a model comparison dashboard and manual feature-based prediction
- 💾 **Model persistence** with Joblib for fast reuse

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📁 Dataset] --> B[🔎 EDA]
    B --> C[⚙️ Preprocessing<br/>Split + Scaling]
    C --> D[🤖 Train Multiple Models]
    D --> E[📈 Evaluate]
    E --> F[🏆 Select Best Model]
    F --> G[💾 Save with Joblib]
    G --> H[🖥️ Streamlit App]
    F --> I[🔍 SHAP Explanations]
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python |
| **Data processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Machine learning** | scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Audio processing** | Librosa |
| **Web app** | Streamlit |
| **Model persistence** | Joblib |

---

## 📂 Project Structure

```
Parkinsons_Disease_Detection/
│
├── data/
│   └── Parkinsson.csv            # Voice measurements dataset
│
├── models/
│   ├── best_model.pkl            # Best model + scaler
│   └── all_models.pkl            # All trained models + scaler
│
├── results/
│   └── plots/                    # EDA, evaluation, and SHAP plots
│
├── src/
│   ├── audio_features.py         # Librosa audio feature extraction
│   ├── data_loader.py            # Dataset loading
│   ├── eda.py                    # Exploratory data analysis
│   ├── preprocessing.py          # Split and scaling
│   ├── model_training.py         # Model definitions
│   ├── evaluation.py             # Evaluation helpers
│   ├── predict.py                # Prediction logic
│   ├── shap_explainer.py         # SHAP explainability
│   └── utils.py                  # Helper functions
│
├── app.py                        # Streamlit web application
├── main.py                       # Full training pipeline
├── evaluation.py                 # Test-set evaluation with plots
├── run_project.py                # Runs the whole project in order
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/parkinsons-disease-detection.git
cd parkinsons-disease-detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

**Option A: everything in one command** (training, app launch, SHAP plots)

```bash
python run_project.py
```

**Option B: step by step**

```bash
# Train models and generate EDA plots
python main.py

# Evaluate the best model on the test set
python evaluation.py

# Generate SHAP explanations
python src/shap_explainer.py

# Launch the web app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 🖥️ Web App

The Streamlit app has three pages:

| Page | What it does |
|---|---|
| 🏠 **Home** | Project overview and key features |
| 📊 **Model Comparison Dashboard** | Compares all trained models by accuracy and ROC-AUC, with a bar chart |
| 🧪 **Manual Feature Prediction** | Enter voice feature values and get an instant Healthy / Parkinson's prediction |

<!-- Add an app screenshot here once you have one:
<p align="center"><img src="docs/app_screenshot.png" width="800" alt="Streamlit app"></p>
-->

---

## 📊 Model Performance

Results on the held-out test set (80/20 split, `random_state=42`). Run `python evaluation.py` to reproduce them.

| Metric | Score |
|---|---|
| **Best model** | `<model name>` |
| **Accuracy** | `<xx.xx%>` |
| **ROC-AUC** | `<0.xx>` |
| **Precision / Recall / F1** | `<values from classification report>` |

### Evaluation Plots

<table>
  <tr>
    <td align="center"><b>Confusion Matrix</b><br><img src="results/plots/confusion_matrix.png" width="400"></td>
    <td align="center"><b>ROC Curve</b><br><img src="results/plots/roc_curve.png" width="400"></td>
  </tr>
</table>

---

## 🔍 Explainability with SHAP

SHAP values show how much each voice feature pushes a prediction toward Healthy or Parkinson's, which makes the model's decisions easier to trust and inspect.

<p align="center">
  <img src="results/plots/shap_summary.png" width="650" alt="SHAP summary plot">
</p>

---

## 📈 Exploratory Data Analysis

<table>
  <tr>
    <td align="center"><b>Class Distribution</b><br><img src="results/plots/class_distribution.png" width="400"></td>
    <td align="center"><b>Correlation Heatmap</b><br><img src="results/plots/correlation_heatmap.png" width="400"></td>
  </tr>
  <tr>
    <td align="center"><b>RPDE Distribution</b><br><img src="results/plots/RPDE_distribution.png" width="400"></td>
    <td align="center"><b>DFA Distribution</b><br><img src="results/plots/DFA_distribution.png" width="400"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><b>HNR Distribution</b><br><img src="results/plots/HNR_distribution.png" width="400"></td>
  </tr>
</table>

---

## 🗂️ Dataset

The dataset (`data/Parkinsson.csv`) contains biomedical voice measurements, with one row per voice recording.

- **`name`**: recording identifier (dropped before training)
- **`status`**: target label, `1` = Parkinson's, `0` = Healthy
- **Remaining columns**: voice features such as MDVP frequency, jitter and shimmer measures, HNR, RPDE, DFA, spread, and PPE

<!-- Add the source and size, for example:
Source: UCI Machine Learning Repository, Parkinsons Data Set
Size: 195 recordings, 22 features
-->

---

## 🔮 Future Improvements

- 🎙️ Predict directly from uploaded or recorded voice using the Librosa feature extractor
- 🔧 Hyperparameter tuning with cross-validation
- ⚖️ Handle class imbalance (for example with SMOTE)
- ☁️ Deploy on Streamlit Community Cloud
- 🧪 Validate on larger and more varied datasets

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It is **not a medical device** and must not be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional for medical advice.

---

## 👤 Author

**Vedula Sriram**
Java Developer | B.Tech CSE (AI & ML), 2026

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=flat&logo=github)](https://github.com/<your-username>)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/<your-profile>)
[![Email](https://img.shields.io/badge/Email-Contact-D14836?style=flat&logo=gmail&logoColor=white)](mailto:vedulasriram1234@gmail.com)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star.

</div>
