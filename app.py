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
    original_image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    resized_image = tf.image.resize(original_image, IMG_SIZE)
    image_batch = tf.expand_dims(preprocess_input(resized_image), axis=0)
    return original_image, image_batch


def predict_image(model, image_batch):
    score = float(model.predict(image_batch, verbose=0)[0, 0])
    if not 0.0 <= score <= 1.0:
        raise ValueError("Unexpected model output. A binary sigmoid model is required.")
    label = "Defective" if score >= THRESHOLD else "Good"
    return label, score


@st.cache_resource
def load_gradcam_parts():
    model = load_model()
    classifier = model.layers[-1]
    if not isinstance(classifier, tf.keras.layers.Dense) or classifier.units != 1:
        raise ValueError("Grad-CAM requires a model with a one-unit Dense output layer.")

    layer_name = "block5_conv3"
    model_input = model.inputs[0]
    try:
        conv_output = model.get_layer(layer_name).output
    except ValueError:
        backbone = next(
            (
                layer for layer in model.layers
                if isinstance(layer, tf.keras.Model)
                and any(inner.name == layer_name for inner in layer.layers)
            ),
            None,
        )
        if backbone is None:
            raise ValueError(f"Could not find the VGG16 layer {layer_name}.") from None

        # The backbone has its own graph inside the inspection model.
        backbone_index = model.layers.index(backbone)
        backbone_input = model.layers[backbone_index - 1].output if backbone_index else model_input
        conv_output = backbone.get_layer(layer_name).output
        backbone_features = tf.keras.Model(backbone.inputs[0], conv_output)
        extractor = tf.keras.Model(model_input, backbone_features(backbone_input))

        backbone_tail = tf.keras.Model(conv_output, backbone.outputs[0])
        activation_input = tf.keras.Input(shape=conv_output.shape[1:], dtype=conv_output.dtype)
        features = backbone_tail(activation_input)
        for layer in model.layers[backbone_index + 1:-1]:
            features = layer(features)
        head = tf.keras.Model(activation_input, features)
    else:
        extractor = tf.keras.Model(model_input, conv_output)
        head = tf.keras.Model(conv_output, classifier.input)

    return extractor, head, classifier


def make_gradcam_overlay(original_image, image_batch):
    extractor, head, classifier = load_gradcam_parts()
    activations = extractor(image_batch, training=False)

    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(activations)
        features = head(activations, training=False)
        logits = tf.matmul(features, tf.cast(classifier.kernel, features.dtype))
        if classifier.use_bias:
            logits = tf.nn.bias_add(logits, tf.cast(classifier.bias, features.dtype))
        defect_logit = logits[0, 0]

    gradients = tape.gradient(defect_logit, activations)
    if gradients is None:
        raise ValueError("The defect score is disconnected from the selected feature maps.")

    channel_weights = tf.reduce_mean(tf.cast(gradients, tf.float32), axis=(0, 1, 2))
    heatmap = tf.reduce_sum(tf.cast(activations[0], tf.float32) * channel_weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    tf.debugging.assert_all_finite(heatmap, "Invalid Grad-CAM values.")
    peak = tf.reduce_max(heatmap)
    if float(peak.numpy()) == 0.0:
        return None

    # Keep the upload's aspect ratio and limit the size of the display image.
    original_size = tf.cast(tf.shape(original_image)[:2], tf.float32)
    scale = tf.minimum(1.0, 900.0 / tf.reduce_max(original_size))
    preview_size = tf.maximum(1, tf.cast(tf.round(original_size * scale), tf.int32))
    preview = tf.image.resize(original_image, preview_size, antialias=True)
    opacity = 0.65 * tf.image.resize((heatmap / peak)[..., None], preview_size)
    highlight = tf.constant([255.0, 80.0, 15.0], dtype=tf.float32)
    overlay = preview * (1.0 - opacity) + highlight * opacity
    return tf.cast(tf.round(overlay), tf.uint8).numpy()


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
        original_image_display = st.empty()
        st.caption(uploaded_file.name)
        show_visual_review(uploaded_file)

    with right:
        st.subheader("Inspection result")
        try:
            with st.spinner("Analyzing product..."):
                original_image, image_batch = prepare_image(image_bytes)
                original_image_display.image(original_image.numpy(), width=450)
                label, score = predict_image(model, image_batch)
        except Exception as error:
            st.error("Prediction failed. Try another valid PNG or JPEG image.")
            st.exception(error)
        else:
            if label == "Defective":
                st.error("DEFECTIVE — Flag for review")
            else:
                st.success("GOOD — Pass prediction")

            st.metric("Defect score", f"{score:.2%}")
            st.progress(score)
            st.caption("Raw model score, not a calibrated probability or measured defect area.")
            st.write(f"Good score: {1 - score:.2%}")
            st.write(f"Defective score: {score:.2%}")

            if label == "Defective":
                st.subheader("Possible defect area")
                try:
                    with st.spinner("Generating Grad-CAM..."):
                        overlay = make_gradcam_overlay(original_image, image_batch)
                    if overlay is None:
                        st.info("Grad-CAM could not highlight a region for this image.")
                    else:
                        st.image(overlay, width=450)
                        st.caption(
                            "Grad-CAM highlights areas that contributed to the defect prediction. "
                            "The location is approximate."
                        )
                except Exception as error:
                    st.warning(f"Grad-CAM could not be generated. {error}")
else:
    st.info("Upload an image to begin inspection.")

st.divider()
st.caption("VGG16 image classification prototype — not a certified industrial quality-control system.")
