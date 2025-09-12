import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ===============================
# Load models and encoder
# ===============================
pruned_model = joblib.load("pruned_tree_model.pkl")
calibrated_model = joblib.load("calibrated_tree_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ===============================
# Streamlit Page Config
# ===============================
st.set_page_config(
    page_title="🌸 Iris Species Predictor",
    page_icon="🌼",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ===============================
# Title & Description
# ===============================
st.title("🌸 Iris Species Predictor")
st.markdown(
    """
    Enter flower measurements below and predict its species
    using a **Decision Tree Classifier** trained on the classic Iris dataset.
    """
)

# ===============================
# Sidebar Input
# ===============================
st.sidebar.header("🔧 Input Flower Measurements")

sepal_length = st.sidebar.number_input("Sepal Length (cm)", 4.0, 8.0, 5.8, step=0.1)
sepal_width  = st.sidebar.number_input("Sepal Width (cm)", 2.0, 4.5, 3.0, step=0.1)
petal_length = st.sidebar.number_input("Petal Length (cm)", 1.0, 7.0, 4.3, step=0.1)
petal_width  = st.sidebar.number_input("Petal Width (cm)", 0.1, 2.5, 1.3, step=0.1)

features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# ===============================
# Model Selection
# ===============================
st.sidebar.subheader("📌 Choose Model")
model_choice = st.sidebar.radio(
    "Select a classifier:",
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
# Display Results
# ===============================
st.markdown("## 🌼 Prediction Result")
st.markdown(
    f"<div style='background-color:#DFF6DD;padding:15px;border-radius:10px;font-size:20px;'>"
    f"Predicted Species: <b>{prediction_label}</b></div>",
    unsafe_allow_html=True
)

# ===============================
# Probability Distribution (Bar Plot)
# ===============================
st.markdown("## 📊 Prediction Probabilities")

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(label_encoder.classes_, probs, color=["#FF9999", "#99FF99", "#9999FF"])

# Add probability values on top of bars
for bar, prob in zip(bars, probs):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.02,
        f"{prob:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

ax.set_ylim(0, 1.1)  # leave space for labels
ax.set_ylabel("Probability")
ax.set_xlabel("Species")
ax.set_title("Prediction Probability Distribution")

st.pyplot(fig)

# ===============================
# Footer
# ===============================
st.markdown("---")
st.markdown(
    "💡 *Built as part of an academic project using Scikit-learn, Streamlit, and the Iris dataset.*"
)
