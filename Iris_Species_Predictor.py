# Iris_Predictor.py
import os
import streamlit as st
import numpy as np
import joblib
import plotly.express as px
import pandas as pd
from pathlib import Path

# -------------------------
# Page config + basic styles
# -------------------------
st.set_page_config(
    page_title="Iris Species Predictor 🌸",
    page_icon="🌼",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Minimal polished CSS
st.markdown(
    """
    <style>
    /* page background and card */
    .stApp {
      background: linear-gradient(180deg, #ffffff, #f7fbff);
    }
    .card {
      background: white;
      border-radius: 12px;
      padding: 18px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    }
    .small-muted {
      color: #6c757d;
      font-size: 0.9rem;
    }
    .big-pred {
      font-size: 1.6rem;
      font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------
# Constants & helper utils
# -------------------------
OUTPUT_DIR = Path("Outputs")  # relative path in repo
PRUNED_MODEL_PATH = OUTPUT_DIR / "pruned_tree_model.pkl"
CALIBRATED_MODEL_PATH = OUTPUT_DIR / "calibrated_tree_model.pkl"
ENCODER_PATH = OUTPUT_DIR / "label_encoder.pkl"

FEATURE_NAMES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

@st.cache_resource
def load_pickle_safe(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)

def ensure_models_loaded():
    pruned = load_pickle_safe(PRUNED_MODEL_PATH)
    calibrated = load_pickle_safe(CALIBRATED_MODEL_PATH)
    encoder = load_pickle_safe(ENCODER_PATH)
    return pruned, calibrated, encoder

# -------------------------
# Header
# -------------------------
st.title("🌸 Iris Species Predictor")
st.markdown("A small demo that predicts the Iris species from 4 measurements and shows prediction probabilities.")

# Show where models are loaded from
st.info(f"Loading models from `{OUTPUT_DIR}` (relative path). If files are missing, upload them to your repo's `Outputs/` folder.")

# -------------------------
# Load models & encoder
# -------------------------
pruned_model, calibrated_model, label_encoder = ensure_models_loaded()

if pruned_model is None or calibrated_model is None or label_encoder is None:
    st.error(
        "One or more required files are missing in `Outputs/`.\n\n"
        "Make sure these files exist in your repository (relative path `Outputs/`):\n\n"
        "- `pruned_tree_model.pkl`\n- `calibrated_tree_model.pkl`\n- `label_encoder.pkl`\n\n"
        "After uploading them, re-deploy the app or refresh the page."
    )
    st.stop()

# -------------------------
# Sidebar: Inputs
# -------------------------
st.sidebar.header("Input Flower Measurements (cm)")
inp_defaults = {"SepalLengthCm": 5.8, "SepalWidthCm": 3.0, "PetalLengthCm": 4.35, "PetalWidthCm": 1.3}

# Use numeric_input for exact values (not sliders)
sepal_length = st.sidebar.number_input("Sepal length (cm)", min_value=0.0, max_value=20.0, value=float(inp_defaults["SepalLengthCm"]), step=0.1, format="%.2f")
sepal_width  = st.sidebar.number_input("Sepal width (cm)",  min_value=0.0, max_value=20.0, value=float(inp_defaults["SepalWidthCm"]),  step=0.1, format="%.2f")
petal_length = st.sidebar.number_input("Petal length (cm)", min_value=0.0, max_value=20.0, value=float(inp_defaults["PetalLengthCm"]), step=0.1, format="%.2f")
petal_width  = st.sidebar.number_input("Petal width (cm)",  min_value=0.0, max_value=20.0, value=float(inp_defaults["PetalWidthCm"]),  step=0.1, format="%.2f")

model_choice = st.sidebar.radio("Choose model for prediction", ("Pruned Decision Tree", "Calibrated Decision Tree"))

# -------------------------
# Prediction button
# -------------------------
features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
predict_btn = st.button("Predict species")

# -------------------------
# Main layout: result + probs + details
# -------------------------
if predict_btn:
    # choose model
    model = pruned_model if model_choice == "Pruned Decision Tree" else calibrated_model

    try:
        y_pred = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
    except Exception as e:
        st.exception(f"Prediction failed: {e}")
        st.stop()

    # Convert numerical label to text using encoder
    try:
        species_label = label_encoder.inverse_transform([int(y_pred)])[0]
        class_names = list(label_encoder.classes_)
    except Exception as e:
        # fall back to showing numeric labels
        species_label = str(y_pred)
        class_names = [str(i) for i in range(len(probs))]

    # Top area: prediction card
    col1, col2 = st.columns([2, 3])
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="small-muted">Selected model</div><div style="margin-top:6px" class="small-muted">{model_choice}</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:14px" class="big-pred">Prediction: {species_label}</div>', unsafe_allow_html=True)
        # show numeric probability of predicted class
        pred_index = int(y_pred)
        st.markdown(f'<div style="margin-top:8px" class="small-muted">Confidence</div>', unsafe_allow_html=True)
        st.metric(label="Predicted class probability", value=f"{probs[pred_index]:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    # Right column: vertical bar chart with text labels
    with col2:
        # Build dataframe for plotting
        prob_df = pd.DataFrame({
            "Species": class_names,
            "Probability": probs
        })
        prob_df = prob_df.sort_values("Probability", ascending=False).reset_index(drop=True)

        fig = px.bar(
            prob_df,
            x="Species",
            y="Probability",
            text=prob_df["Probability"].apply(lambda x: f"{x:.2f}"),
            labels={"Probability": "Predicted probability"},
            title="Prediction Probabilities",
            range_y=[0, 1.0],
            height=320
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title_x=0.5)
        st.plotly_chart(fig, use_container_width=True)

    # Additional: show raw probabilities table and sample features
    st.markdown("---")
    st.write("### Input summary")
    st.write(pd.DataFrame([{
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width
    }]))
    st.write("### Class probabilities (raw)")
    st.write(pd.DataFrame({"Species": class_names, "Probability": probs}))

    # Optional: allow user to download prediction as CSV
    if st.download_button("Download prediction (CSV)", data=pd.DataFrame({"Species": [species_label], "Probability": [probs[pred_index]]}).to_csv(index=False).encode('utf-8'), file_name="iris_prediction.csv", mime="text/csv"):
        st.success("Downloaded ✅")

# If not predicted yet, show an informational card
else:
    st.markdown(
        """
        <div class="card">
        <div class="small-muted">Ready to predict</div>
        <div style="margin-top:8px">Enter the 4 measurements on the left and click **Predict species**. Use the calibrated model for better probability estimates.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------------
# Footer / credits
# -------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("Model files loaded from `Outputs/` (relative).")
st.sidebar.markdown("Made with ❤️ — update `Iris_Predictor.py` in your repo to change behaviour.")
