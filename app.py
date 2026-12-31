from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.features import create_features

MODEL_PATH = ROOT / "models" / "catboost_baseline.joblib"
REPORT_PATH = ROOT / "reports" / "baseline_comparison.csv"

st.set_page_config(
    page_title="WineIQ | Wine Quality Intelligence",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 14px;
        padding: 16px;
    }

    div[data-testid="stForm"] {
        border-radius: 16px;
    }

    .wine-card {
        padding: 20px;
        border-radius: 16px;
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.15);
        margin: 12px 0;
    }

    @media (max-width: 600px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Unexpected model artifact format.")

    if "model" not in artifact or "features" not in artifact:
        raise ValueError(
            "Model artifact must contain 'model' and 'features'."
        )

    return artifact


def get_category(quality):
    if quality <= 5:
        return "Low"
    elif quality == 6:
        return "Medium"
    return "High"


def prepare_features(values, feature_names):
    df = pd.DataFrame([values])

    df = create_features(df)

    df["wine_type"] = df["wine_type"].map({
        "red": 0,
        "white": 1
    })

    missing = set(feature_names) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    X = df[feature_names].copy()

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Invalid numeric feature values.")

    return X


def predict_wine(model, X):
    prediction = int(
        np.asarray(model.predict(X)).ravel()[0]
    )

    probabilities = np.asarray(
        model.predict_proba(X)
    )[0]

    classes = np.asarray(model.classes_).astype(int)

    return prediction, classes, probabilities


# Sidebar
with st.sidebar:
    st.title("🍷 WineIQ")

    st.caption("Explainable Wine Quality Intelligence")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Wine Prediction",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.info(
        "Powered by CatBoost and chemistry-aware "
        "feature engineering."
    )

    st.caption(
        "Educational ML demonstration. "
        "Predictions are not professional wine ratings."
    )


# Load model
try:
    artifact = load_model()
    model = artifact["model"]
    feature_names = artifact["features"]

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# --------------------------------------------------
# PAGE 1: PREDICTION
# --------------------------------------------------

if page == "Wine Prediction":

    st.title("🍷 Wine Quality Prediction")

    st.write(
        "Explore how physicochemical measurements "
        "influence predicted wine quality."
    )

    st.caption(
        "Enter laboratory measurements below. "
        "Values are illustrative defaults, not a real wine sample."
    )

    with st.form("wine_prediction_form"):

        st.subheader("Wine Characteristics")

        wine_type = st.selectbox(
            "Wine Type",
            ["red", "white"],
            index=0
        )

        st.subheader("Chemical Measurements")

        col1, col2 = st.columns(2)

        with col1:

            fixed_acidity = st.number_input(
                "Fixed Acidity (g/dm³)",
                min_value=0.0,
                max_value=100.0,
                value=7.4,
                step=0.1
            )

            volatile_acidity = st.number_input(
                "Volatile Acidity (g/dm³)",
                min_value=0.0,
                max_value=10.0,
                value=0.70,
                step=0.01
            )

            citric_acid = st.number_input(
                "Citric Acid (g/dm³)",
                min_value=0.0,
                max_value=10.0,
                value=0.00,
                step=0.01
            )

            residual_sugar = st.number_input(
                "Residual Sugar (g/dm³)",
                min_value=0.0,
                max_value=100.0,
                value=1.9,
                step=0.1
            )

            chlorides = st.number_input(
                "Chlorides (g/dm³)",
                min_value=0.0,
                max_value=5.0,
                value=0.076,
                step=0.001,
                format="%.3f"
            )

            free_so2 = st.number_input(
                "Free Sulfur Dioxide (mg/dm³)",
                min_value=0.0,
                max_value=500.0,
                value=11.0,
                step=1.0
            )

        with col2:

            total_so2 = st.number_input(
                "Total Sulfur Dioxide (mg/dm³)",
                min_value=0.0,
                max_value=1000.0,
                value=34.0,
                step=1.0
            )

            density = st.number_input(
                "Density (g/cm³)",
                min_value=0.8,
                max_value=1.2,
                value=0.9978,
                step=0.0001,
                format="%.4f"
            )

            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=3.51,
                step=0.01
            )

            sulphates = st.number_input(
                "Sulphates (g/dm³)",
                min_value=0.0,
                max_value=10.0,
                value=0.56,
                step=0.01
            )

            alcohol = st.number_input(
                "Alcohol (% vol)",
                min_value=0.0,
                max_value=30.0,
                value=9.4,
                step=0.1
            )

        submitted = st.form_submit_button(
            "🔮 Predict Wine Quality",
            use_container_width=True,
            type="primary"
        )

    if submitted:

        values = {
            "fixed acidity": fixed_acidity,
            "volatile acidity": volatile_acidity,
            "citric acid": citric_acid,
            "residual sugar": residual_sugar,
            "chlorides": chlorides,
            "free sulfur dioxide": free_so2,
            "total sulfur dioxide": total_so2,
            "density": density,
            "pH": ph,
            "sulphates": sulphates,
            "alcohol": alcohol,
            "wine_type": wine_type
        }

        if free_so2 > total_so2:
            st.error(
                "Free sulfur dioxide cannot exceed "
                "total sulfur dioxide."
            )

        else:
            try:
                X = prepare_features(
                    values,
                    feature_names
                )

                prediction, classes, probabilities = (
                    predict_wine(model, X)
                )

                category = get_category(prediction)
                confidence = float(probabilities.max())

                st.divider()

                st.subheader("Prediction Results")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Predicted Quality",
                    f"{prediction}/10"
                )

                c2.metric(
                    "Quality Category",
                    category
                )

                c3.metric(
                    "Model Confidence",
                    f"{confidence:.1%}"
                )

                st.markdown(
                    f"""
                    <div class="wine-card">
                        <h3>🍷 Predicted Quality: {prediction}</h3>
                        <p>
                            Classification: <b>{category}</b>
                        </p>
                        <p>
                            This prediction is based on the
                            supplied physicochemical measurements.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.subheader(
                    "Prediction Probability Distribution"
                )

                probability_df = pd.DataFrame({
                    "Quality": [
                        str(value) for value in classes
                    ],
                    "Probability": probabilities
                }).set_index("Quality")

                st.bar_chart(probability_df)

                st.caption(
                    "Confidence is the highest predicted "
                    "class probability. It is not a guarantee "
                    "that the prediction is correct."
                )

                with st.expander(
                    "View Engineered Features"
                ):
                    st.dataframe(
                        X.T.rename(
                            columns={X.index[0]: "Value"}
                        ),
                        use_container_width=True
                    )

            except Exception as error:
                st.error(
                    f"Prediction failed: {error}"
                )


# --------------------------------------------------
# PAGE 2: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Comparison of machine learning models "
        "evaluated on the duplicate-aware holdout split."
    )

    if REPORT_PATH.exists():

        comparison = pd.read_csv(REPORT_PATH)

        st.subheader("Model Comparison")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        if {"Model", "Accuracy"}.issubset(
            comparison.columns
        ):
            st.subheader("Accuracy Comparison")

            st.bar_chart(
                comparison.set_index("Model")[["Accuracy"]]
            )

        if {"Model", "QWK"}.issubset(
            comparison.columns
        ):
            st.subheader("Quadratic Weighted Kappa")

            st.bar_chart(
                comparison.set_index("Model")[["QWK"]]
            )

    else:
        st.warning(
            "Baseline comparison report not found. "
            "Run the final comparison cell in Notebook 02."
        )

    st.divider()

    st.subheader("CatBoost Baseline")

    a, b, c = st.columns(3)

    a.metric("Accuracy", "56.41%")
    b.metric("QWK", "0.5190")
    c.metric("MAE", "0.4716")

    st.info(
        "These values are from the previously evaluated "
        "seven-class CatBoost baseline."
    )

    st.subheader("Why Isn't Accuracy Higher?")

    st.write(
        """
        Wine quality prediction is challenging because:

        - The model predicts seven possible quality scores.
        - Wine quality labels are subjective.
        - Some quality classes contain very few samples.
        - Duplicate-aware splitting reduces evaluation leakage.

        The project also reports ordinal metrics such as
        quadratic weighted kappa and mean absolute error,
        rather than relying on accuracy alone.
        """
    )


# --------------------------------------------------
# PAGE 3: ABOUT
# --------------------------------------------------

else:

    st.title("🔬 About WineIQ")

    st.write(
        """
        WineIQ is an educational machine learning project
        investigating how physicochemical measurements
        relate to wine quality scores.
        """
    )

    st.subheader("Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric("Wine Samples", "6,497")
    c2.metric("Wine Types", "2")
    c3.metric("Original Chemical Features", "11")

    st.subheader("Machine Learning Models")

    st.markdown(
        """
        - Random Forest
        - XGBoost
        - LightGBM
        - CatBoost
        - Logistic Regression Stacking Ensemble
        """
    )

    st.subheader("Project Workflow")

    st.markdown(
        """
        1. Dataset validation and exploratory analysis
        2. Chemistry-aware feature engineering
        3. Duplicate-aware train/test splitting
        4. Model training and evaluation
        5. Group-aware stacking experiment
        6. SHAP explainability
        7. Error and confidence analysis
        """
    )

    st.subheader("Limitations")

    st.warning(
        "Predictions are based on a limited historical "
        "dataset. The model does not replace professional "
        "sensory evaluation, and SHAP explanations do not "
        "establish chemical causation."
    )

    st.caption(
        "WineIQ | Built with Python, CatBoost and Streamlit"
    )