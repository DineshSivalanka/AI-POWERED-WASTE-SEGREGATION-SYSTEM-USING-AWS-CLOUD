import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import io

# Load model
try:
    model = tf.keras.models.load_model("waste_classifier_model.keras")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

st.set_page_config(page_title="AI Waste Classifier", layout="centered")
st.title("♻️ AI-Powered Waste Classification")

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def predict(image):
    pred = model.predict(preprocess_image(image))
    class_idx = np.argmax(pred)
    return CLASS_NAMES[class_idx], float(np.max(pred))

# Initialize session state variables
if 'show_upload' not in st.session_state:
    st.session_state.show_upload = False

if 'show_camera' not in st.session_state:
    st.session_state.show_camera = False

# Main action buttons
st.header("Choose Input Method")

col1, col2 = st.columns(2)

with col1:
    if st.button("📤 Upload Image"):
        st.session_state.show_upload = True
        st.session_state.show_camera = False

with col2:
    if st.button("📸 Capture with Camera"):
        st.session_state.show_camera = True
        st.session_state.show_upload = False

# Upload Section
if st.session_state.show_upload:
    st.header("Upload an Image")
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Image", use_column_width=True)
        label, confidence = predict(image)
        st.success(f"Prediction: **{label.upper()}** ({confidence * 100:.2f}% confidence)")

# Camera Section
if st.session_state.show_camera:
    st.header("Capture Image from Camera")
    camera_image = st.camera_input("Take a picture")
    if camera_image is not None:
        image_bytes = camera_image.getvalue()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        st.image(image, caption="Captured Image", use_column_width=True)
        label, confidence = predict(image)
        st.success(f"Prediction: **{label.upper()}** ({confidence * 100:.2f}% confidence)")

# Optional: Reset Button
if st.session_state.show_upload or st.session_state.show_camera:
    if st.button("🔄 Reset"):
        st.session_state.show_upload = False
        st.session_state.show_camera = False
