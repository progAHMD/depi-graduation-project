from pathlib import Path

import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

from gemini_visual_review import show_gemini_review


MODEL_PATH = Path(__file__).parent / "inspection_model.keras"
IMG_SIZE = (224, 224)
THRESHOLD = 0.5
CATEGORIES = ["Bottle", "Cable", "Leather", "Metal nut", "Screw", "Wood", "Transistor"]

st.set_page_config(
    page_title="Visual Quality Inspection",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image_bytes):
    # Same RGB decoding, resizing and preprocessing used during training.
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE)
    image = preprocess_input(image)
    return tf.expand_dims(image, axis=0)


def predict_image(model, image_bytes):
    image = prepare_image(image_bytes)
    score = float(model.predict(image, verbose=0)[0, 0])
    if not 0.0 <= score <= 1.0:
        raise ValueError("Unexpected model output. A binary sigmoid model is required.")
    label = "Defective" if score >= THRESHOLD else "Good"
    return label, score


@st.fragment
def show_visual_review(uploaded_file):
    show_gemini_review(uploaded_file)


st.title("Automated Visual Quality Inspection")
st.caption("AI-powered product inspection | DEPI — Data Science & Machine Learning")
st.divider()

with st.sidebar:
    st.header("Inspection system")
    st.write("**Model:** VGG16 — transfer learning")
    st.write("**Task:** Binary classification")
    st.write("**Input:** 224 × 224 RGB")
    st.write("**Decision threshold:** 0.5")
    st.subheader("Supported product categories")
    st.write(", ".join(CATEGORIES))
    st.caption("Research prototype. Unfamiliar products or lighting conditions may produce unreliable predictions.")

if not MODEL_PATH.is_file():
    st.error("Model file not found. Place inspection_model.keras next to app.py and reload the page.")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error("Unable to load the model. Check the saved model and TensorFlow version.")
    st.exception(error)
    st.stop()

st.subheader("Inspect a product")
st.write("Upload a clear image of a product from one of the supported categories.")
uploaded_file = st.file_uploader("Product image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Uploaded image")
        st.image(image_bytes, width=450)
        st.caption(uploaded_file.name)
        show_visual_review(uploaded_file)

    with right:
        st.subheader("Inspection result")
        try:
            with st.spinner("Analyzing product..."):
                label, score = predict_image(model, image_bytes)

            if label == "Defective":
                st.error("DEFECTIVE — Flag for review")
            else:
                st.success("GOOD — Pass prediction")

            st.metric("Defect score", f"{score:.2%}")
            st.progress(score)
            st.caption("Raw model score, not a calibrated probability or measured defect area.")
            st.write(f"Good score: {1 - score:.2%}")
            st.write(f"Defective score: {score:.2%}")
        except Exception as error:
            st.error("Prediction failed. Try another valid PNG or JPEG image.")
            st.exception(error)
else:
    st.info("Upload an image to begin inspection.")

st.divider()
st.caption("VGG16 image classification prototype — not a certified industrial quality-control system.")
