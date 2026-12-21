from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "ann_diabetes_model.h5"
SCALER_PATH = ROOT / "scaler.pkl"
DATA_PATH = ROOT / "pima-indians-diabetes.csv"

FEATURES = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
DATA_COLUMNS = (*FEATURES, "Outcome")
ZERO_IMPUTED_FEATURES = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)

INPUTS = (
    {
        "name": "Pregnancies",
        "minimum": 0,
        "maximum": 20,
        "default": 2,
        "step": 1,
        "help": "Number of pregnancies.",
    },
    {
        "name": "Glucose",
        "minimum": 0,
        "maximum": 300,
        "default": 120,
        "step": 1,
        "help": "Plasma glucose concentration. A value of 0 is replaced by the training dataset median, matching the notebook.",
    },
    {
        "name": "BloodPressure",
        "minimum": 0,
        "maximum": 200,
        "default": 70,
        "step": 1,
        "help": "Diastolic blood pressure. A value of 0 is replaced by the training dataset median, matching the notebook.",
    },
    {
        "name": "SkinThickness",
        "minimum": 0,
        "maximum": 100,
        "default": 20,
        "step": 1,
        "help": "Triceps skinfold thickness. A value of 0 is replaced by the training dataset median, matching the notebook.",
    },
    {
        "name": "Insulin",
        "minimum": 0,
        "maximum": 900,
        "default": 80,
        "step": 1,
        "help": "2-hour serum insulin. A value of 0 is replaced by the training dataset median, matching the notebook.",
    },
    {
        "name": "BMI",
        "minimum": 0.0,
        "maximum": 80.0,
        "default": 28.5,
        "step": 0.1,
        "help": "Body mass index. A value of 0 is replaced by the training dataset median, matching the notebook.",
    },
    {
        "name": "DiabetesPedigreeFunction",
        "minimum": 0.0,
        "maximum": 3.0,
        "default": 0.5,
        "step": 0.01,
        "help": "Diabetes pedigree function value.",
    },
    {
        "name": "Age",
        "minimum": 1,
        "maximum": 120,
        "default": 33,
        "step": 1,
        "help": "Age in years.",
    },
)

PROJECTS = (
    {
        "title": "ANN — Diabetes Prediction",
        "area": "Deep learning · Classification",
        "dataset": "Pima Indians Diabetes Dataset · 768 records · 8 features",
        "approach": (
            "Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid); "
            "zero-value median replacement and a training-split StandardScaler."
        ),
        "result": "74.68% test accuracy on the notebook's 154-record holdout.",
        "context": (
            "Notebook-recorded result; not a clinical performance guarantee "
            "or a calibrated individual risk score."
        ),
    },
    {
        "title": "OpenCV — Image Processing",
        "area": "Computer vision · Image processing",
        "dataset": "5 project images: rose, sunflower, tulip, daisy, and orchid.",
        "approach": (
            "Resize to 128×128, convert to grayscale, compute a 5×5 Gaussian-blur "
            "intermediate, run Canny on grayscale, then extract contours and "
            "bound the largest contour."
        ),
        "result": "Five image workflows completed; no model accuracy was reported.",
        "context": "Saved visual outputs are in the project's outputs folder.",
    },
    {
        "title": "CNN — CIFAR-10",
        "area": "Deep learning · Image classification",
        "dataset": "20,000 training images and 4,000 test images from CIFAR-10.",
        "approach": (
            "Conv2D(32) → MaxPooling → Conv2D(64) → MaxPooling → Flatten → "
            "Dense(64, ReLU) → Dense(10, Softmax); images scaled to [0, 1]."
        ),
        "result": "59.72% test accuracy on the notebook's 4,000-image test subset.",
        "context": "This is the recorded notebook result, not a broader benchmark.",
    },
    {
        "title": "RNN — Airline Passenger Forecasting",
        "area": "Deep learning · Time-series regression",
        "dataset": "144 monthly passenger observations; 12-month input windows.",
        "approach": (
            "MinMax scaling followed by SimpleRNN(50, tanh) → Dense(1), "
            "trained with Adam and mean squared error."
        ),
        "result": "42.06 test RMSE in passenger-count units.",
        "context": "Recorded in the notebook; no fitted MinMaxScaler artifact is included.",
    },
    {
        "title": "Transformer — Sentiment Analysis",
        "area": "NLP · Pre-trained inference",
        "dataset": "25 custom movie-review sentences: 10 positive, 10 negative, 5 neutral.",
        "approach": (
            "Pre-trained distilbert-base-uncased-finetuned-sst-2-english "
            "sentiment-analysis pipeline."
        ),
        "result": "20/20 clear positive/negative examples classified correctly.",
        "context": (
            "The five neutral examples were excluded; this small hand-picked "
            "set is not a general accuracy estimate."
        ),
    },
)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    missing = [
        path.name
        for path in (MODEL_PATH, SCALER_PATH)
        if not path.is_file()
    ]
    if missing:
        instructions = []
        if SCALER_PATH.name in missing:
            instructions.append(
                "To create scaler.pkl, open pima_indians.ipynb with the "
                "project root as its working directory, restart the kernel, "
                "and run its first four code cells in order. The updated "
                "scaling cell saves the fitted training scaler."
            )
        if MODEL_PATH.name in missing:
            instructions.append(
                "Restore the original trained ann_diabetes_model.h5 artifact; "
                "the app will not train or substitute a model."
            )
        raise FileNotFoundError(
            "Missing required artifact(s): "
            + ", ".join(missing)
            + ". "
            + " ".join(instructions)
        )

    try:
        import joblib
        from tensorflow.keras.models import load_model

        model = load_model(MODEL_PATH, compile=False)
        scaler = joblib.load(SCALER_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the ANN or scaler artifact: {exc}"
        ) from exc

    input_shape = getattr(model, "input_shape", None)
    output_shape = getattr(model, "output_shape", None)
    layers = getattr(model, "layers", ())
    final_activation = (
        getattr(getattr(layers[-1], "activation", None), "__name__", None)
        if layers
        else None
    )
    if (
        not input_shape
        or input_shape[-1] != len(FEATURES)
        or not output_shape
        or output_shape[-1] != 1
        or final_activation != "sigmoid"
    ):
        raise ValueError(
            "The saved model must accept 8 features and return one sigmoid output."
        )

    scaler_feature_count = getattr(scaler, "n_features_in_", len(FEATURES))
    if scaler_feature_count != len(FEATURES):
        raise ValueError(
            f"The saved scaler expects {scaler_feature_count} features; "
            f"{len(FEATURES)} are required."
        )

    scaler_feature_names = getattr(scaler, "feature_names_in_", None)
    if scaler_feature_names is None:
        raise ValueError(
            "The saved scaler does not record its feature names. "
            "Regenerate it from the updated notebook workflow."
        )
    if tuple(scaler_feature_names) != FEATURES:
        raise ValueError(
            "The saved scaler feature order does not match the application."
        )

    return model, scaler


@st.cache_data(show_spinner=False)
def load_zero_value_medians() -> dict[str, float]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset file is missing: {DATA_PATH.name}. "
            "Restore the project CSV to apply the notebook's zero-value preprocessing."
        )

    data = pd.read_csv(DATA_PATH, header=None, names=DATA_COLUMNS)
    if data.shape != (768, len(DATA_COLUMNS)):
        raise ValueError(
            "The dataset must contain 768 records and 9 columns, as in the notebook."
        )

    medians: dict[str, float] = {}
    for feature in ZERO_IMPUTED_FEATURES:
        median = float(data[feature].median())
        if not math.isfinite(median):
            raise ValueError(f"Could not calculate a valid median for {feature}.")
        medians[feature] = median
    return medians


def prepare_input(
    values: dict[str, int | float], medians: dict[str, float]
) -> np.ndarray:
    ordered_values: list[float] = []
    for feature in FEATURES:
        value = float(values[feature])
        if not math.isfinite(value):
            raise ValueError(f"{feature} must be a finite number.")
        if feature in ZERO_IMPUTED_FEATURES and value == 0:
            value = medians[feature]
        ordered_values.append(value)
    return np.asarray([ordered_values], dtype=np.float32)


def validate_measurements(values: dict[str, int | float]) -> None:
    for spec in INPUTS:
        name = spec["name"]
        if name not in values or isinstance(values[name], bool):
            raise ValueError(f"Enter a valid value for {name}.")
        try:
            value = float(values[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Enter a valid value for {name}.") from exc
        if (
            not math.isfinite(value)
            or not spec["minimum"] <= value <= spec["maximum"]
        ):
            raise ValueError(f"Enter a valid value for {name}.")


def get_prediction(
    values: dict[str, int | float],
    model,
    scaler,
    medians: dict[str, float],
) -> tuple[int, float]:
    raw_input = prepare_input(values, medians)
    scaled_input = scaler.transform(
        pd.DataFrame(raw_input, columns=FEATURES)
    )
    if scaled_input.shape != (1, len(FEATURES)) or not np.isfinite(
        scaled_input
    ).all():
        raise ValueError("Preprocessing produced invalid model input.")

    output = np.asarray(model.predict(scaled_input, verbose=0))
    if output.size != 1:
        raise ValueError("The saved model did not return one probability.")

    probability = float(output.reshape(-1)[0])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The model returned an invalid sigmoid probability.")
    return int(probability >= 0.5), probability


def show_project_overview_page() -> None:
    st.header("All Project Overview")
    st.write(
        "Five notebook projects span structured-data classification, image "
        "processing, image classification, time-series forecasting, and sentiment analysis."
    )
    st.caption(
        "Results below are reported only where the notebook contains an "
        "evaluation. Metrics from different tasks are not directly comparable."
    )

    columns = st.columns(2, gap="large")
    for index, project in enumerate(PROJECTS):
        with columns[index % len(columns)]:
            with st.container(border=True):
                st.subheader(project["title"])
                st.caption(project["area"])
                st.write(f"**Dataset:** {project['dataset']}")
                st.write(f"**Approach:** {project['approach']}")
                st.write(f"**Recorded result:** {project['result']}")
                st.caption(project["context"])

    st.info(
        "Choose **Home / Prediction** in the sidebar to run the Pima diabetes "
        "ANN. The other project summaries are informational; their separate "
        "workflows are in the notebook."
    )


def show_prediction_page() -> None:
    st.markdown(
        "Enter the measurements below to receive a prediction from the saved "
        "artificial neural network."
    )
    st.caption(
        "If Glucose, BloodPressure, SkinThickness, Insulin, or BMI is entered as "
        "0, it is replaced with that column's dataset median, as in the notebook."
    )

    with st.form("prediction_form"):
        left, right = st.columns(2, gap="large")
        values: dict[str, int | float] = {}

        for spec, column in zip(INPUTS[:4], (left,) * 4):
            with column:
                values[spec["name"]] = st.number_input(
                    spec["name"],
                    min_value=spec["minimum"],
                    max_value=spec["maximum"],
                    value=spec["default"],
                    step=spec["step"],
                    help=spec["help"],
                )

        for spec, column in zip(INPUTS[4:], (right,) * 4):
            with column:
                values[spec["name"]] = st.number_input(
                    spec["name"],
                    min_value=spec["minimum"],
                    max_value=spec["maximum"],
                    value=spec["default"],
                    step=spec["step"],
                    help=spec["help"],
                )

        submitted = st.form_submit_button(
            "Predict Diabetes Risk", type="primary"
        )

    if not submitted:
        return

    try:
        validate_measurements(values)
    except ValueError as exc:
        st.error(str(exc))
        return

    try:
        model, scaler = load_artifacts()
        medians = load_zero_value_medians()
        predicted_class, probability = get_prediction(
            values, model, scaler, medians
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
        return

    st.divider()
    if predicted_class == 1:
        st.error("Diabetes Detected (model prediction)")
    else:
        st.success("No Diabetes Detected (model prediction)")

    st.metric("Model sigmoid output", f"{probability:.1%}")
    st.progress(probability)
    st.caption(
        "This percentage is the model's sigmoid output, not a clinically "
        "calibrated risk score."
    )
    st.warning(
        "This machine-learning prediction is not a medical diagnosis. "
        "Consult a qualified healthcare professional for medical interpretation."
    )


def show_about_page() -> None:
    st.header("About the Project")
    st.write(
        "This educational application reuses the trained Artificial Neural "
        "Network from the project notebook to classify records from the Pima "
        "Indians Diabetes Dataset."
    )
    st.write(
        "The app applies the notebook's zero-value replacement and saved "
        "training-set StandardScaler before inference. It does not train a model "
        "or fit a scaler when it starts."
    )
    st.info(
        "The output is for educational use only. It is not a diagnosis or a "
        "substitute for clinical assessment."
    )


def show_model_page() -> None:
    st.header("Model Information")
    st.markdown(
        """
        **Architecture:** Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid)  
        **Loss:** Binary Crossentropy  
        **Optimizer:** Adam  
        **Input order:** Pregnancies, Glucose, BloodPressure, SkinThickness,
        Insulin, BMI, DiabetesPedigreeFunction, Age
        """
    )
    st.write(
        "**Notebook-recorded test accuracy:** 74.68% on its stratified 20% "
        "test split (154 records). This is the value recorded in the notebook; "
        "it is not a clinical performance guarantee."
    )
    st.caption(
        "The sigmoid output shown for an individual input is not a clinically "
        "calibrated risk score."
    )


def show_how_it_works_page() -> None:
    st.header("How It Works")
    st.markdown(
        """
        1. Collect the eight measurements in the same order used for training.
        2. Replace zero values in Glucose, BloodPressure, SkinThickness, Insulin,
           and BMI with the corresponding column median from the project dataset.
        3. Transform the ordered measurements with the saved `StandardScaler`
           fitted on the notebook's training split.
        4. Pass the scaled values to the saved ANN. A sigmoid output at or above
           0.5 is displayed as **Diabetes Detected**; otherwise it is displayed
           as **No Diabetes Detected**.
        """
    )
    st.info(
        "The app loads saved artifacts for inference. It never trains the ANN "
        "or fits a scaler to an individual user's measurements."
    )


def show_dataset_page() -> None:
    st.header("Dataset Information")
    st.markdown(
        """
        - **Dataset:** Pima Indians Diabetes Dataset
        - **Records:** 768
        - **Input features:** 8
        - **Target:** `Outcome` (0 = No diabetes, 1 = Diabetes)
        """
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": FEATURES,
                "Description": (
                    "Number of pregnancies",
                    "Plasma glucose concentration",
                    "Diastolic blood pressure",
                    "Triceps skinfold thickness",
                    "2-hour serum insulin",
                    "Body mass index",
                    "Diabetes pedigree function",
                    "Age in years",
                ),
            }
        ),
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Pima Indians Diabetes Prediction",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1120px; padding-top: 2rem; }
        div[data-testid="stForm"] {
            border: 1px solid rgba(128, 142, 155, 0.35);
            border-radius: 14px;
            padding: 1.25rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 142, 155, 0.35);
            border-radius: 12px;
            padding: 1rem;
        }
        @media (max-width: 640px) {
            .block-container { padding: 1rem 1rem 2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Project Portfolio")
        st.caption("Deep learning and data projects")
        page = st.radio(
            "Project sections",
            (
                "All Project Overview",
                "Home / Prediction",
                "About the Project",
                "Model Information",
                "How It Works",
                "Dataset Information",
            ),
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Pima prediction is educational, not a medical diagnosis")

    if page == "All Project Overview":
        st.title("Machine Learning Project Portfolio")
        st.subheader("Five project workflows from the project notebook")
    else:
        st.title("Pima Indians Diabetes Prediction")
        st.subheader(
            "Deep Learning powered health risk estimation",
            help="For educational purposes only; not a medical diagnosis.",
        )

    if page == "All Project Overview":
        show_project_overview_page()
    elif page == "Home / Prediction":
        show_prediction_page()
    elif page == "About the Project":
        show_about_page()
    elif page == "Model Information":
        show_model_page()
    elif page == "How It Works":
        show_how_it_works_page()
    else:
        show_dataset_page()


if __name__ == "__main__":
    main()
