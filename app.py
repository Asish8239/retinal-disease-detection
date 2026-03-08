import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------------- CONFIG ----------------
MODEL_PATH = "models/dr_binary_model.h5"
IMG_SIZE = 224

# Margin around uncertainty (0.5)
UNCERTAINTY_MARGIN = 0.05

# ---------------- PAGE SETUP ----------------
st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("👁️ Diabetic Retinopathy Detection")
st.write(
    "This system screens retinal fundus images and estimates the **risk of "
    "Diabetic Retinopathy (DR)** using a deep learning model."
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ---------------- PREPROCESS ----------------
def preprocess_retina(img):
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img

# ---------------- UI ----------------
uploaded_file = st.file_uploader(
    "📤 Upload Retinal Fundus Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img)
    img = preprocess_retina(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    with st.spinner("🔍 Analyzing retina..."):
        score = float(model.predict(img)[0][0])

    st.divider()
    st.subheader("🧪 Screening Result")

    # ---------------- UNCERTAINTY-AWARE DECISION ----------------
    if score <= 0.5 - UNCERTAINTY_MARGIN:
        st.success("✅ Normal Retina (Low Risk)")
        st.write("Retinal features fall clearly within healthy patterns.")

    elif score >= 0.5 + UNCERTAINTY_MARGIN:
        st.error("🔴 Diabetic Retinopathy Detected")
        st.write("Strong abnormal retinal patterns detected.")

    else:
        st.warning("🟡 Suspected Diabetic Retinopathy")
        st.write("Prediction lies in the uncertainty region. Follow-up recommended.")

    # ---------------- METRICS ----------------
    st.metric("DR Risk Score", f"{score:.3f}")
    st.progress(min(max(score, 0.0), 1.0))

    st.caption(
        "⚠️ This system is intended for screening support only and not as a medical diagnosis."
    )

else:
    st.info("Please upload a retinal image to begin screening.")

st.divider()
st.markdown(
    """
    **Project:** Diabetic Retinopathy Detection  
    **Model:** EfficientNet (Binary Classification)  
    **Decision Strategy:** Uncertainty-aware screening  
    **Dataset:** APTOS 2019 (Binary-mapped)
    """
)
