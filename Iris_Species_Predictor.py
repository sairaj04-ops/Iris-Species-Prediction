import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="wide"
)

# ===============================
# Custom CSS for Professional Look
# ===============================
st.markdown(
    """
    <style>
    /* Change background color */
    .stApp {
        background-color: #F8F9FA;
    }
    /* Main title */
    h1 {
        color: #2C3E50;
        text-align: center;
        font-family: 'Arial Black', sans-serif;
    }
    /* Section headers */
    h3 {
        color: #34495E;
        font-family: 'Arial', sans-serif;
    }
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #ECECEC;
    }
    /* Bar chart container styling */
    .stPlotlyChart, .stPyplot {
        padding: 10px;
        background: white;
        border-radius: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ===============================
# Load Models & Encoder
# ===============================
pruned_model = joblib.load("pruned_tree_model.pkl")
calibrated_model = joblib.load("calibrated_tree_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ===============================
# App Title
# ===============================
st.title("🌸 Iris Species Predictor")
st.markdown(
    "This application predicts the **species of Iris flowers** using a trained "
    "Decision Tree model. Enter flower measurements below to get predictions."
)

# ===============================
# Sidebar Input Section
# ===============================
st.sidebar.header("📏 Input Flower Measurements")

sepal_length = st.sidebar.number_input("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width  = st.sidebar.number_input("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.number_input("Petal Length (cm)", 1.0, 7.0, 4.3)
petal_width  = st.sidebar.number_input("Petal Width (cm)", 0.1, 2.5, 1.3)

features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# ===============================
# Model Selection
# ===============================
st.sidebar.subheader("⚙️ Choose Model")
model_choice = st.sidebar.radio(
    "",
    ("Pruned Decision Tree", "Calibrated Decision Tree")
)

if model_choice == "Pruned Decision Tree":
    model = pruned_model
else:
    model = calibrated_model

# ===============================
# Prediction
# ===============================
prediction = model.predict(features)[0]
prediction_label = label_encoder.inverse_transform([prediction])[0]
probs = model.predict_proba(features)[0]

# ===============================
# Results Section
# ===============================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎯 Prediction Result")
    st.success(f"The predicted species is: **{prediction_label}**")

with col2:
    st.subheader("📊 Prediction Probabilities")

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(label_encoder.classes_, probs, color=["#FF9999", "#99FF99", "#9999FF"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")

    # Add probability values on top of bars
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{prob:.2f}", ha="center", va="bottom", fontsize=10, weight="bold")

    st.pyplot(fig)
