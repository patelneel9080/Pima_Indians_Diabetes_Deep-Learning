# Pima Indians Diabetes Prediction

A Streamlit application for an educational diabetes classification project. It uses a saved Artificial Neural Network (ANN) and the matching saved `StandardScaler` to predict a class from eight measurements. The app also includes an overview of the five machine-learning workflows documented in the project notebook.

> **Important:** This application is for educational purposes only. Its prediction is not a medical diagnosis, and the displayed sigmoid output is not a clinically calibrated risk score. Consult a qualified healthcare professional for medical interpretation.

## Contents

- [Project overview](#project-overview)
- [Run the app](#run-the-app)
- [Using the predictor](#using-the-predictor)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Model and reported evaluation](#model-and-reported-evaluation)
- [Required artifacts](#required-artifacts)
- [Re-create the scaler](#re-create-the-scaler)
- [Other notebook projects](#other-notebook-projects)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## Project overview

The app in `streamlit_app.py` has these sidebar sections:

- **All Project Overview** — summaries of the five workflows in `pima_indians.ipynb`.
- **Home / Prediction** — an interactive form using the saved Pima diabetes ANN.
- **About the Project**, **Model Information**, **How It Works**, and **Dataset Information**.

Only the Pima diabetes project provides predictions in the app. The other project entries are informational summaries; their workflows are in the notebook.

## Run the app

Run these commands from the project root. The Windows commands use the virtual environment's Python directly, so PowerShell script activation is not required.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>).

`requirements.txt` contains the Streamlit app dependencies and core data-science libraries. Re-running every notebook section may require additional, task-specific packages.

## Deploy on Streamlit Community Cloud

This repository is ready to deploy from GitHub:

1. In Streamlit Community Cloud, create a new app and select this repository.
2. Select the `main` branch.
3. Set **Main file path** to `streamlit_app.py`.
4. Deploy the app.

The app, `requirements.txt`, trained ANN, scaler, and dataset CSV are stored at the repository root.

## Using the predictor

1. Select **Home / Prediction** in the sidebar.
2. Enter all eight measurements and choose **Predict Diabetes Risk**.
3. Review the model's predicted class and sigmoid output.

The inputs must be finite values within the ranges enforced by the form. A zero entered for Glucose, BloodPressure, SkinThickness, Insulin, or BMI is replaced with that column's median from the project CSV, matching the notebook's preprocessing.

The prediction uses the threshold in the app: sigmoid output greater than or equal to `0.5` is displayed as **Diabetes Detected**; lower output is displayed as **No Diabetes Detected**. The percentage shown is the model output, not an individualized or clinically calibrated risk estimate. The app does not provide treatment recommendations.

## Dataset and preprocessing

- **Dataset:** Pima Indians Diabetes Dataset
- **Size:** 768 records
- **Input features:** 8
- **Target:** `Outcome` (`0` = no diabetes, `1` = diabetes)
- **CSV format:** headerless, with eight features followed by `Outcome`

The input feature order is part of the model contract and must not be changed:

| Order | Feature | Description |
|---:|---|---|
| 1 | `Pregnancies` | Number of pregnancies |
| 2 | `Glucose` | Plasma glucose concentration |
| 3 | `BloodPressure` | Diastolic blood pressure |
| 4 | `SkinThickness` | Triceps skinfold thickness |
| 5 | `Insulin` | 2-hour serum insulin |
| 6 | `BMI` | Body mass index |
| 7 | `DiabetesPedigreeFunction` | Diabetes pedigree function |
| 8 | `Age` | Age in years |

The training notebook replaces zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with the corresponding dataset-column median. It then creates a stratified 80/20 train/test split using `random_state=42` and fits `StandardScaler` on the training features only. At inference, the app applies the same zero replacement and loads that saved scaler. It never fits a scaler to a user's input and does not train the ANN when the app starts.

## Model and reported evaluation

The saved ANN architecture is:

```text
Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(1, Sigmoid)
```

- **Loss:** Binary Crossentropy
- **Optimizer:** Adam
- **Notebook-recorded test accuracy:** 74.68% on the 154-record stratified holdout

The accuracy is reported from the notebook output; it is not a clinical performance guarantee. Do not interpret one user's sigmoid output as a probability of diagnosis.

## Required artifacts

Keep these files in the project root:

- `ann_diabetes_model.h5` — the trained ANN used for inference.
- `scaler.pkl` — the fitted `StandardScaler` saved from the training workflow.
- `pima-indians-diabetes.csv` — used by the app to reproduce the notebook's zero-value medians.

`streamlit_app.py` checks for the model and scaler and reports which artifact is missing. It will not silently create a substitute model or scaler. If the model is missing, restore the original trained `ann_diabetes_model.h5` artifact. To regenerate the scaler, follow [Re-create the scaler](#re-create-the-scaler).

## Re-create the scaler

The updated `pima_indians.ipynb` saves the scaler as `scaler.pkl` in the project root:

1. Open `pima_indians.ipynb` with the project root as the notebook working directory.
2. Restart the notebook kernel.
3. Run the first four code cells in order: imports, data loading, zero-value replacement, and train/test split plus scaling.
4. Confirm that `scaler.pkl` was created beside the notebook.

This recreates the scaler from the notebook's preprocessing and split; it does **not** train or recreate the ANN. Keep the notebook's feature order, median replacement, and split settings unchanged so the scaler remains compatible with the saved model.

## Other notebook projects

These are notebook results, not features of the interactive predictor. The metrics use different tasks and evaluation sets and should not be compared directly.

| Project | Notebook workflow | Recorded result |
|---|---|---|
| OpenCV image processing | Five flower images; resize, grayscale, blur intermediate, Canny edges, and contour processing | Five image workflows completed; no model accuracy applies |
| CIFAR-10 CNN | Image classification using a convolutional neural network | 59.72% accuracy on the notebook's 4,000-image test subset |
| Airline passenger RNN | Monthly time-series forecasting with a 12-month input window | RMSE of 42.06 passenger counts |
| Transformer sentiment analysis | Pre-trained DistilBERT pipeline on 25 custom review sentences | 20/20 selected positive/negative examples classified correctly; five neutral examples excluded |

The Transformer result uses a small hand-picked set and is not a general accuracy estimate. The RNN's fitted `MinMaxScaler` is not included as a saved artifact.

## Repository layout

```text
.
├── streamlit_app.py
├── ann_diabetes_model.h5
├── scaler.pkl
├── pima-indians-diabetes.csv
├── pima_indians.ipynb
├── cnn_cifar10_model.h5
├── rnn_airline_model.h5
├── requirements.txt
├── images/
└── outputs/
```

## Limitations

- The model reflects its training data and evaluation setup; performance on other populations or settings is not established by this project.
- A model prediction cannot diagnose diabetes or replace professional medical assessment.
- The displayed sigmoid output is not clinically calibrated.
- Only the diabetes ANN is available for interactive prediction in the Streamlit app.
