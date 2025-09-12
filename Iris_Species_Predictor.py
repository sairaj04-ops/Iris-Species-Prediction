import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ===============================
# Page Configuration
# ===============================
st.set_page_config(
    page_title="Iris Species Predictor 🌸",
    page_icon="🌸",
    layout="centered"
)

# ===============================
# Load Models and Encoder
# ===============================
pruned_model = joblib.load("pruned_tree_model.pkl")
calibrated_model = joblib.load("calibrated_tree_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ===============================
# App Title and Description
# ===============================
st.title("🌸 Iris Species Predictor")
st.markdown(
    """
    Welcome to the **Iris Species Prediction App**!  
    Provide flower measurements below and the model will predict the species along with probabilities.
    """
)

# ===============================
# Input Section
# ===============================
st.header("🔎 Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=1.0, max_value=7.0, value=4.3, step=0.1)

with col2:
    sepal_width = st.number_input("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.3, step=0.1)

features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# ===============================
# Model Selection
# ===============================
model_choice = st.radio(
    "⚙️ Choose Model:",
    ("Pruned Decision Tree", "Calibrated Decision Tree"),
    horizontal=True
)
model = pruned_model if model_choice == "Pruned Decision Tree" else calibrated_model

# ===============================
# Prediction
# ===============================
prediction = model.predict(features)[0]
prediction_label = label_encoder.inverse_transform([prediction])[0]
probs = model.predict_proba(features)[0]

# ===============================
# Show Results
# ===============================
st.subheader("🌼 Prediction Result")
st.success(f"The predicted species is: **{prediction_label}**")

# Probability bar chart
st.subheader("📊 Prediction Probabilities")
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(label_encoder.classes_, probs, color=["#ff9999","#66b3ff","#99ff99"], edgecolor="black")
ax.set_ylabel("Probability")
ax.set_ylim(0, 1)

# Add probability values on bars
for bar, prob in zip(bars, probs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{prob:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

st.pyplot(fig)
