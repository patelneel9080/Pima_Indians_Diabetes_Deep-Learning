# Machine Learning Project Portfolio

This workspace contains five learning projects from `pima_indians.ipynb`: an ANN diabetes predictor, OpenCV image processing, a CIFAR-10 CNN, airline passenger forecasting with an RNN, and pre-trained Transformer sentiment analysis.

The Streamlit app in `app.py` provides an overview of all five projects and the Pima diabetes prediction form. The other project entries are informational summaries; they are not additional prediction services.

## Run the application

### Streamlit app

Install dependencies and run from the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The sidebar's **All Project Overview** page summarizes the five notebook projects. Choose **Home / Prediction** to use the Pima ANN.

## Project summaries

| Project | Dataset / method | Notebook-recorded result |
|---|---|---|
| ANN diabetes prediction | 768 Pima records; eight inputs; Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid) | 74.68% accuracy on the stratified 154-record test split |
| OpenCV image processing | Five flower images; resize, grayscale, 5×5 blur intermediate, Canny on grayscale, contours | Five image workflows completed; no model accuracy applies |
| CIFAR-10 CNN | 20,000 training and 4,000 test images; two convolution/pooling blocks and dense classification head | 59.72% accuracy on the notebook test subset |
| Airline passenger RNN | 144 monthly observations; 12-month look-back; SimpleRNN(50) | RMSE 42.06 passenger counts |
| Transformer sentiment | 25 custom movie-review sentences; pre-trained DistilBERT pipeline | 20/20 clear positive/negative examples classified correctly; five neutral examples excluded |

These are notebook outputs for different tasks and evaluation sets; they are not directly comparable. In particular, the Transformer result is from a small hand-picked sample, not a general accuracy estimate.

## Diabetes model and preprocessing

The diabetes app reuses `ann_diabetes_model.h5` and `scaler.pkl`, in this exact input order:

1. Pregnancies
2. Glucose
3. BloodPressure
4. SkinThickness
5. Insulin
6. BMI
7. DiabetesPedigreeFunction
8. Age

The notebook replaces zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with their respective dataset-column medians before splitting. It then uses a stratified 80/20 split with `random_state=42` and fits `StandardScaler` on the training features only. The app applies the same median replacement and loads that saved scaler. It does not train a model or fit a scaler at startup or for an individual prediction.

### Generate or restore `scaler.pkl`

The scaler was not present in the original workspace. The notebook has been updated to save it after fitting:

1. Open `pima_indians.ipynb` with the project root as the notebook working directory.
2. Restart the notebook kernel.
3. Run the first four code cells in order: imports, data loading, zero replacement, and train/test split plus scaling.
4. The scaling cell writes `scaler.pkl` next to the notebook; it does not train the ANN.

Keep the notebook's preprocessing and split parameters unchanged to reproduce the scaler associated with the saved model. If `ann_diabetes_model.h5` is missing, restore the original trained model artifact; the app does not create a replacement.

The CSV is headerless. The ANN input architecture, preprocessing, split, and test accuracy are recorded in the notebook. The CNN and RNN model files are also present, but the notebook's fitted RNN MinMaxScaler is not saved.

## Files and assets

Files needed for the Streamlit app:

- `app.py`
- `README.md`
- `requirements.txt`
- `ann_diabetes_model.h5`
- `scaler.pkl`
- `pima-indians-diabetes.csv`
- `pima_indians.ipynb`

The notebook overview also documents the other project artifacts. To keep all original project assets available, include `cnn_cifar10_model.h5`, `rnn_airline_model.h5`, `images/`, and `outputs/`.

## Responsible use

The diabetes prediction is for educational demonstration only. Its class and sigmoid output are not a medical diagnosis or a clinically calibrated risk score. Consult a qualified healthcare professional for medical interpretation. No treatment recommendations are provided.
