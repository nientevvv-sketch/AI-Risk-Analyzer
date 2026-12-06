from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "risk_model_92_candidate.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata_92_candidate.json"


st.set_page_config(
    page_title="AI Risk Analyzer",
    layout="wide",
)


# --------------------------------------------------
# Load model and metadata
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Candidate model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Candidate metadata not found: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not metadata.get("features"):
        raise ValueError(
            "Metadata must contain a non-empty 'features' list."
        )

    return metadata


def validate_feature_schema(model, metadata):
    model_features = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if model_features is None and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")
        model_features = getattr(
            classifier,
            "feature_names_in_",
            None,
        )

    if model_features is None:
        raise ValueError(
            "Cannot determine the model's expected feature schema."
        )

    model_features = list(model_features)

    metadata_features = [
        feature["name"]
        for feature in metadata["features"]
    ]

    if model_features != metadata_features:
        missing = [
            name
            for name in model_features
            if name not in metadata_features
        ]

        unexpected = [
            name
            for name in metadata_features
            if name not in model_features
        ]

        raise ValueError(
            "Model and metadata feature definitions do not match. "
            f"Missing from metadata: {missing}; "
            f"unexpected in metadata: {unexpected}; "
            "feature order must also match."
        )


# --------------------------------------------------
# Interface
# --------------------------------------------------

st.title("AI Risk Analyzer")

st.subheader(
    "Machine Learning for Financial Risk Assessment"
)

st.write(
    "Enter financial indicators to estimate the risk "
    "of company bankruptcy."
)

st.info(
    "This is an experimental machine learning screening tool. "
    "Its output is not a guarantee of future financial performance "
    "or a substitute for professional financial analysis."
)

try:
    model = load_model()
    metadata = load_metadata()

    validate_feature_schema(
        model,
        metadata,
    )

except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as error:
    st.error(f"Application is not ready: {error}")

    st.markdown(
        """
        **To prepare the candidate model:**

        1. Run `python -m src.train_final_model` from the project directory.
        2. Wait for training and metadata generation to finish.
        3. Restart the Streamlit application.
        """
    )

    st.stop()


# --------------------------------------------------
# Input form
# --------------------------------------------------

features = metadata["features"]

positive_class = metadata.get("positive_class")

default_threshold = float(
    metadata.get("threshold", 0.5)
)

default_threshold = min(
    max(default_threshold, 0.01),
    0.99,
)

st.header("Company Financial Indicators")

st.caption(
    "Input fields correspond to the 92 features used "
    "to train the candidate model."
)

input_values = {}

with st.form("risk_assessment_form"):
    columns = st.columns(2)

    for index, feature in enumerate(features):
        name = feature["name"]
        label = feature.get("label", name)
        feature_type = feature.get("type", "number")

        with columns[index % 2]:
            if feature_type == "categorical":
                options = feature.get("options", [])

                if not options:
                    st.warning(
                        f"No options configured for {label}."
                    )
                    continue

                default_value = feature.get(
                    "default",
                    options[0],
                )

                if default_value not in options:
                    default_value = options[0]

                input_values[name] = st.selectbox(
                    label,
                    options=options,
                    index=options.index(default_value),
                    help=feature.get("help"),
                )

            else:
                minimum = float(feature.get("min", 0.0))
                maximum = float(feature.get("max", 100.0))

                default = float(
                    feature.get(
                        "default",
                        (minimum + maximum) / 2,
                    )
                )

                step = float(feature.get("step", 0.01))

                if minimum >= maximum:
                    st.error(
                        f"Invalid range configured for {label}."
                    )
                    continue

                default = min(
                    max(default, minimum),
                    maximum,
                )

                input_values[name] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    help=feature.get("help"),
                )

    threshold = st.slider(
        "Risk decision threshold",
        min_value=0.01,
        max_value=0.99,
        value=default_threshold,
        step=0.01,
        help=(
            "A company is flagged when its predicted probability "
            "of bankruptcy reaches this threshold. "
            "The default threshold was selected using validation data."
        ),
    )

    submitted = st.form_submit_button(
        "Assess Financial Risk",
        type="primary",
        use_container_width=True,
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if submitted:
    expected_features = [
        feature["name"]
        for feature in features
    ]

    if len(input_values) != len(expected_features):
        st.error(
            "Some input fields are missing. "
            "Check the candidate metadata."
        )
        st.stop()

    input_df = pd.DataFrame(
        [input_values],
        columns=expected_features,
    )

    try:
        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.classes_)

        matching_classes = [
            index
            for index, class_value in enumerate(classes)
            if str(class_value) == str(positive_class)
        ]

        if not matching_classes:
            st.error(
                "The configured positive_class does not match "
                "the classes learned by the model."
            )
            st.stop()

        positive_index = matching_classes[0]

        probability = float(
            probabilities[positive_index]
        )

        risk_flag = probability >= threshold

        st.divider()
        st.header("Assessment Results")

        first_col, second_col = st.columns(2)

        with first_col:
            st.metric(
                "Predicted bankruptcy score",
                f"{probability:.1%}",
            )

        with second_col:
            st.metric(
                "Decision threshold",
                f"{threshold:.0%}",
            )

        if risk_flag:
            st.error(
                "The company is flagged as high risk "
                "by the selected threshold."
            )
        else:
            st.success(
                "The company is below the selected risk threshold."
            )

        st.progress(probability)

        st.caption(
            "The score represents the model's predicted probability "
            "for the positive class (bankruptcy). It should not be "
            "interpreted as a calibrated real-world probability: "
            "calibration has not yet been evaluated."
        )

        with st.expander("View submitted indicators"):
            st.dataframe(
                input_df,
                use_container_width=True,
            )

        with st.expander("Interpretation and limitations"):
            st.write(
                "The model identifies statistical patterns learned "
                "from the training dataset. It does not establish "
                "causation and may be unreliable for companies "
                "that differ from the training data."
            )

            st.write(
                "The decision threshold changes the classification "
                "decision, not the predicted probability."
            )

            st.write(
                "The default threshold was selected by maximising "
                "F2 on the validation set. A lower threshold favours "
                "recall but can increase false positives."
            )

    except (ValueError, TypeError, KeyError) as error:
        st.error(
            f"Prediction failed. Check the input values: {error}"
        )

    except Exception as error:
        st.error(
            f"An unexpected prediction error occurred: {error}"
        )