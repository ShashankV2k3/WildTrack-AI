import os
from pathlib import Path

import gdown
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_FILE_ID = os.getenv("WILDTRACK_MODEL_FILE_ID", "15kkzDveztNBZpL-w5A7kRoegmStWsV_J")
MODEL_PATH = Path(os.getenv("WILDTRACK_MODEL_PATH", "wildlife_model.h5"))
IMAGE_SIZE = (128, 128)
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "webp"]


st.set_page_config(
    page_title="WildTrack AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the wildlife classification model...")
def load_model():
    if not MODEL_PATH.exists():
        if not MODEL_FILE_ID:
            raise FileNotFoundError("Set WILDTRACK_MODEL_FILE_ID or provide wildlife_model.h5.")
        downloaded = gdown.download(
            f"https://drive.google.com/uc?id={MODEL_FILE_ID}",
            str(MODEL_PATH),
            quiet=False,
        )
        if not downloaded or not MODEL_PATH.exists():
            raise RuntimeError("The model download failed. Check the Google Drive file and permissions.")
    return tf.keras.models.load_model(MODEL_PATH)


def get_class_names(output_count: int) -> list[str]:
    configured = os.getenv("WILDTRACK_CLASS_NAMES", "").strip()
    if configured:
        names = [name.strip() for name in configured.split(",") if name.strip()]
        if len(names) != output_count:
            raise ValueError(
                f"WILDTRACK_CLASS_NAMES contains {len(names)} labels, "
                f"but the model returns {output_count} classes. "
                "Set labels in the same order used during model training."
            )
        return names
    return [f"Class {index + 1}" for index in range(output_count)]


def preprocess_image(uploaded_image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def predict(image_array: np.ndarray, model):
    probabilities = np.asarray(model.predict(image_array, verbose=0))[0]
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("The model returned an unexpected prediction shape.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("The model returned invalid prediction values.")
    class_names = get_class_names(probabilities.size)
    best_index = int(np.argmax(probabilities))
    return class_names, probabilities, best_index


st.title("🐾 WildTrack AI")
st.caption("Wildlife footprint classification using a convolutional neural network.")
st.markdown(
    "Upload a clear footprint image to receive a model prediction. "
    "Predictions are model estimates and should be reviewed by a wildlife expert."
)

with st.sidebar:
    st.header("About the project")
    st.write("WildTrack AI explores image-based identification of animal footprints.")
    st.write("**Model input:** 128 × 128 RGB image")
    st.write("**Supported uploads:** JPG, JPEG, PNG and WEBP")
    st.divider()
    st.caption("Class labels must match the exact class-index order used during training.")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the classification model: {error}")
    st.info(
        "Check the model file or Google Drive access. See the README for model setup instructions."
    )
    st.stop()

output_shape = model.output_shape
output_count = int(output_shape[-1]) if isinstance(output_shape, tuple) else 0
if output_count < 1:
    st.error("The loaded model does not expose a valid classification output.")
    st.stop()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Choose a footprint image",
        type=SUPPORTED_TYPES,
        help="Use a well-lit image where the footprint is clearly visible.",
    )
    if uploaded_file:
        try:
            source_image = Image.open(uploaded_file)
            preview = ImageOps.exif_transpose(source_image).convert("RGB")
            st.image(preview, caption="Uploaded footprint", use_container_width=True)
            if st.button("Analyze footprint", type="primary", use_container_width=True):
                with st.spinner("Analyzing the image..."):
                    image_array = preprocess_image(preview)
                    labels, probabilities, best_index = predict(image_array, model)
                    confidence = float(probabilities[best_index]) * 100
                    result = {
                        "label": labels[best_index],
                        "confidence": confidence,
                        "filename": uploaded_file.name,
                    }
                    st.session_state.latest_prediction = result
                    st.session_state.prediction_history.append(result)
        except (UnidentifiedImageError, OSError, ValueError) as error:
            st.error(f"Could not process this image: {error}")
        except Exception as error:
            st.error(f"Prediction failed: {error}")

with right:
    st.subheader("Prediction")
    result = st.session_state.get("latest_prediction")
    if result:
        st.metric("Predicted class", result["label"])
        st.metric("Model confidence", f'{result["confidence"]:.1f}%')
        st.caption(f'Image: {result["filename"]}')
        st.progress(min(max(result["confidence"] / 100, 0.0), 1.0))
    else:
        st.info("Your prediction will appear here after you analyze an image.")

st.divider()
st.subheader("Session analytics")
history = st.session_state.prediction_history
metric_a, metric_b = st.columns(2)
metric_a.metric("Images analyzed", len(history))
metric_b.metric(
    "Average confidence",
    f'{np.mean([item["confidence"] for item in history]):.1f}%'
    if history else "—",
)
if history:
    st.bar_chart(
        {item["filename"]: item["confidence"] for item in history},
        y_label="Confidence (%)",
    )
    if st.button("Clear session history"):
        st.session_state.prediction_history = []
        st.session_state.pop("latest_prediction", None)
        st.rerun()

st.caption("WildTrack AI • Educational prototype • Always verify important wildlife identifications.")
