"""Shared, lightweight preprocessing and prediction helpers for WildTrack AI."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SIZE = (128, 128)


def get_class_names(output_count: int) -> list[str]:
    """Load labels and ensure their order/count matches the model output."""
    labels_path = Path(os.getenv("WILDTRACK_CLASS_NAMES_FILE", "class_names.json"))
    configured = os.getenv("WILDTRACK_CLASS_NAMES", "").strip()
    if configured:
        names = [name.strip() for name in configured.split(",") if name.strip()]
    elif labels_path.is_file():
        names = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            raise ValueError(f"{labels_path} must contain a JSON list of class-name strings.")
    else:
        raise FileNotFoundError(
            f"Class labels file not found: {labels_path}. Supply the class_names.json "
            "created by the training notebook, or set WILDTRACK_CLASS_NAMES."
        )
    if len(names) != output_count:
        raise ValueError(
            f"Found {len(names)} labels, but the model returns {output_count} classes. "
            "Use the class_names.json generated alongside this exact model."
        )
    return names


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Match flow_from_directory's default nearest-neighbour resize and scaling."""
    image = image.convert("RGB").resize(IMAGE_SIZE, resample=Image.Resampling.NEAREST)
    return np.expand_dims(np.asarray(image, dtype=np.float32) / 255.0, axis=0)


def predict(image_array: np.ndarray, model, labels: list[str]):
    """Return softmax probabilities and the winning class index."""
    output = np.asarray(model.predict(image_array, verbose=0))
    if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] != len(labels):
        raise ValueError("The model returned an unexpected prediction shape.")
    probabilities = output[0]
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not np.isclose(float(np.sum(probabilities)), 1.0, atol=1e-3)
    ):
        raise ValueError("The model must return valid softmax probabilities.")
    return probabilities, int(np.argmax(probabilities))
