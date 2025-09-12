import streamlit as st
import numpy as np
import joblib

# Load models and encoder
pruned_model = joblib.load("pruned_tree_model.pkl")
calibrated_model = joblib.load("calibrated_tree_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.title("🌸 Iris Species Predictor")
st.write("This app predicts the species of Iris flowers using a **Decision Tree model**.")

# Sidebar for user input
st.sidebar.header("Input Flower Measurements")
sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width  = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
petal_width  = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Choose model
model_choice = st.sidebar.radio(
    "Choose Model:",
    ("Pruned Decision Tree", "Calibrated Decision Tree")
)

if model_choice == "Pruned Decision Tree":
    model = pruned_model
else:
    model = calibrated_model

# Prediction
prediction = model.predict(features)[0]
prediction_label = label_encoder.inverse_transform([prediction])[0]
probs = model.predict_proba(features)[0]

# Show results
st.subheader("Prediction Result")
st.write(f"🌼 The predicted species is: **{prediction_label}**")

st.subheader("Prediction Probabilities")
for cls, prob in zip(label_encoder.classes_, probs):
    st.write(f"- {cls}: {prob:.2f}")
