
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Electronic Object Classifier",
    page_icon="📷",
    layout="wide",
)

st.title("📷 Electronic Object Classifier")

st.write(
    "Upload JPG or PNG images to view the original image, "
    "Canny edge map, Conv1 activation, and model confidence."
)

HF_REPO_ID = "haris27/electronic-object-classifier"

MODEL_FILES = (
    "models/seed_42/dual_stream_model.keras",
    "models/seed_100/dual_stream_model.keras",
)


# ============================================================
# 2. DOWNLOAD MODELS FROM HUGGING FACE
# ============================================================

@st.cache_resource
def download_models():

    try:
        token = st.secrets.get("HF_TOKEN", None)
    except (FileNotFoundError, AttributeError):
        token = None

    model_paths = []

    for filename in MODEL_FILES:

        path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            token=token,
            repo_type="model",
        )

        model_paths.append(path)

    return tuple(model_paths)


# ============================================================
# 3. IMAGE EDGE MAP
# ============================================================

def edge_map(rgb_uint8):

    gray = cv2.cvtColor(
        rgb_uint8,
        cv2.COLOR_RGB2GRAY,
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        1.0,
    )

    grad_x = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        1,
        0,
        ksize=3,
    )

    grad_y = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        0,
        1,
        ksize=3,
    )

    magnitude = cv2.magnitude(
        grad_x,
        grad_y,
    )

    magnitude_uint8 = np.clip(
        magnitude,
        0,
        255,
    ).astype(np.uint8)

    threshold, _ = cv2.threshold(
        magnitude_uint8,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    high_threshold = int(threshold)
    low_threshold = int(0.5 * high_threshold)

    if high_threshold < 1:
        low_threshold = 30
        high_threshold = 120

    return cv2.Canny(
        blurred,
        low_threshold,
        high_threshold,
    )


# ============================================================
# 4. CONV1 ACTIVATION VISUALIZATION
# ============================================================

def conv1_activation(
    model,
    rgb_model_input,
    original_rgb,
):

    pre_stem_normalization = model.get_layer(
        "convnext_tiny_prestem_normalization"
    )

    conv1 = model.get_layer(
        "convnext_tiny_stem"
    ).get_layer(
        "convnext_tiny_stem_conv"
    )

    activations = conv1(
        pre_stem_normalization(rgb_model_input)
    ).numpy()[0]

    heatmap = np.sqrt(
        np.mean(
            np.square(activations),
            axis=-1,
        )
    )

    low, high = np.percentile(
        heatmap,
        (5, 99),
    )

    if high <= low:
        raise ValueError(
            "Conv1 activations do not contain a visible range."
        )

    heatmap = np.clip(
        (heatmap - low) / (high - low),
        0,
        1,
    ) ** 0.65

    height, width = original_rgb.shape[:2]

    heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )

    heatmap = np.clip(
        heatmap,
        0,
        1,
    )

    colored = cv2.applyColorMap(
        np.round(heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )

    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB,
    )

    return cv2.addWeighted(
        original_rgb,
        0.4,
        colored,
        0.6,
        0,
    )


# ============================================================
# 5. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models(model_paths):

    import tensorflow as tf

    # Compatibility handling for model configuration
    original_from_config = tf.keras.layers.Dense.from_config

    tf.keras.layers.Dense.from_config = classmethod(
        lambda cls, config: original_from_config.__func__(
            cls,
            {
                key: value
                for key, value in config.items()
                if key != "quantization_config"
            },
        )
    )

    models = []

    for model_path in model_paths:

        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            safe_mode=False,
        )

        models.append(model)

    return tuple(models)


# ============================================================
# 6. IMAGE UPLOAD
# ============================================================

uploaded_images = st.file_uploader(
    "Choose one or more electronic object images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)


# ============================================================
# 7. PREDICTION
# ============================================================

if uploaded_images:

    with st.spinner(
        "Downloading trained models and preparing the classifier..."
    ):

        try:
            model_paths = download_models()
            models = load_models(model_paths)

            if len(models) != 2:
                raise ValueError(
                    "This application expects exactly two trained models."
                )

            if any(len(model.inputs) != 2 for model in models):
                raise ValueError(
                    "The loaded models must have two inputs: "
                    "RGB image and edge image."
                )

        except Exception as error:

            st.error(
                "Could not download or load the trained models."
            )

            st.exception(error)
            st.stop()

    st.success("Both trained models loaded successfully!")

    import tensorflow as tf

    for uploaded_image in uploaded_images:

        st.subheader(
            f"Image: {uploaded_image.name}"
        )

        try:

            # ------------------------------------------------
            # Read uploaded image
            # ------------------------------------------------

            image_bytes = uploaded_image.getvalue()

            original_bgr = cv2.imdecode(
                np.frombuffer(
                    image_bytes,
                    dtype=np.uint8,
                ),
                cv2.IMREAD_COLOR,
            )

            if original_bgr is None:
                raise ValueError(
                    "The uploaded file is not a valid image."
                )

            original_rgb = cv2.cvtColor(
                original_bgr,
                cv2.COLOR_BGR2RGB,
            )

            # ------------------------------------------------
            # Resize image for model
            # ------------------------------------------------

            resized_rgb = cv2.resize(
                original_rgb,
                (224, 224),
                interpolation=cv2.INTER_LINEAR,
            )

            # ------------------------------------------------
            # Generate edge maps
            # ------------------------------------------------

            display_edges = edge_map(
                original_rgb
            )

            model_edges = edge_map(
                resized_rgb
            )

            edge_input = np.repeat(
                model_edges[..., np.newaxis],
                3,
                axis=-1,
            ).astype(np.float32) / 255.0

            # ------------------------------------------------
            # Prepare RGB model input
            # ------------------------------------------------

            image_tensor = tf.convert_to_tensor(
                resized_rgb,
                dtype=tf.float32,
            )

            rgb_input = (
                tf.keras.applications.convnext.preprocess_input(
                    image_tensor
                )
            )

            rgb_batch = tf.expand_dims(
                rgb_input,
                axis=0,
            )

            edge_batch = edge_input[np.newaxis, ...]

            # ------------------------------------------------
            # Predict using both models
            # ------------------------------------------------

            predictions = []

            for model in models:

                prediction = model.predict(
                    [rgb_batch, edge_batch],
                    verbose=0,
                )

                predictions.append(
                    prediction[0]
                )

            probabilities = np.mean(
                predictions,
                axis=0,
            )

            confidence = float(
                np.max(probabilities)
            )

            predicted_class = int(
                np.argmax(probabilities)
            )

            # ------------------------------------------------
            # Generate Conv1 activation
            # ------------------------------------------------

            activation = conv1_activation(
                models[0],
                rgb_batch,
                original_rgb,
            )

            # ------------------------------------------------
            # Display image visualizations
            # ------------------------------------------------

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown(
                    "**Original Image**"
                )

                st.image(
                    original_rgb,
                    channels="RGB",
                    width="stretch",
                )

            with col2:

                st.markdown(
                    "**Canny Edge Map**"
                )

                st.image(
                    display_edges,
                    channels="GRAY",
                    width="stretch",
                )

            with col3:

                st.markdown(
                    "**Conv1 Activations**"
                )

                st.image(
                    activation,
                    channels="RGB",
                    width="stretch",
                )

            # ------------------------------------------------
            # Display prediction metrics
            # ------------------------------------------------

            st.divider()

            metric1, metric2 = st.columns(2)

            with metric1:

                st.metric(
                    "Predicted Class Index",
                    predicted_class,
                )

            with metric2:

                st.metric(
                    "Ensemble Confidence",
                    f"{confidence:.2%}",
                )

            # ------------------------------------------------
            # Display all class probabilities
            # ------------------------------------------------

            st.markdown(
                "**Class Probability Distribution**"
            )

            for class_index, probability in enumerate(
                probabilities
            ):

                st.write(
                    f"Class {class_index}: "
                    f"{float(probability):.2%}"
                )

                st.progress(
                    float(
                        np.clip(probability, 0, 1)
                    )
                )

            st.caption(
                "Prediction probabilities are averaged across "
                "the two trained models (seed 42 and seed 100). "
                "The predicted class index follows the class "
                "mapping used during model training."
            )

            st.divider()

        except Exception as error:

            st.error(
                f"Could not process {uploaded_image.name}: {error}"
            )
