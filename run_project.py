"""
run_project.py
--------------
Master script to run the full Parkinson’s Disease Detection project.

Execution Order:
1. main.py           -> EDA + Model Training
2. app.py            -> Streamlit Web Application
3. shap_explainer.py -> Explainable AI (SHAP)
"""

import subprocess
import sys
import time
import os
import webbrowser

def run_main():
    print("\n[STEP 1] Running main.py (Training + EDA)...\n")
    subprocess.run([sys.executable, "main.py"], check=True)

def run_streamlit():
    print("\n[STEP 2] Launching Streamlit app...\n")

    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")

    subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    time.sleep(3)
    webbrowser.open("http://localhost:8501")
    print("✅ Streamlit app launched in browser.")

def run_shap():
    print("\n[STEP 3] Generating SHAP explanations...\n")
    shap_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "shap_explainer.py")
    subprocess.run([sys.executable, shap_path], check=True)
    print("✅ SHAP explanation completed.")

def main():
    try:
        run_main()

        # Small delay to ensure models are saved
        time.sleep(2)

        run_streamlit()

        # Allow Streamlit to start properly
        time.sleep(5)

        run_shap()

        print("\n🎉 FULL PROJECT EXECUTED SUCCESSFULLY 🎉")
        print("➡ Streamlit app is running")
        print("➡ SHAP plots saved in results/plots/")

    except subprocess.CalledProcessError as e:
        print("\n❌ Error occurred while running the project.")
        print(e)
    except FileNotFoundError as e:
        print("\n❌ File not found error.")
        print(e)

if __name__ == "__main__":
    main()