import json

import numpy as np
import pytest
from PIL import Image

from wildtrack_utils import get_class_names, predict, preprocess_image


def test_preprocess_returns_normalized_rgb_batch():
    image = Image.new("RGB", (20, 10), (255, 128, 0))
    result = preprocess_image(image)
    assert result.shape == (1, 128, 128, 3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0, 0, 0], [1.0, 128 / 255.0, 0.0])


def test_labels_load_from_json_and_match_model(tmp_path, monkeypatch):
    labels_file = tmp_path / "class_names.json"
    labels_file.write_text(json.dumps(["deer", "fox"]), encoding="utf-8")
    monkeypatch.setenv("WILDTRACK_CLASS_NAMES_FILE", str(labels_file))
    monkeypatch.delenv("WILDTRACK_CLASS_NAMES", raising=False)
    assert get_class_names(2) == ["deer", "fox"]
    with pytest.raises(ValueError, match="model returns 3 classes"):
        get_class_names(3)


def test_labels_can_be_configured_without_file(monkeypatch):
    monkeypatch.setenv("WILDTRACK_CLASS_NAMES", " deer, fox ,,")
    assert get_class_names(2) == ["deer", "fox"]


def test_predict_returns_winning_class():
    class FakeModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 128, 128, 3)
            return np.array([[0.2, 0.8]], dtype=np.float32)

    probabilities, best_index = predict(np.zeros((1, 128, 128, 3)), FakeModel(), ["deer", "fox"])
    assert best_index == 1
    np.testing.assert_allclose(probabilities, [0.2, 0.8])


@pytest.mark.parametrize(
    "values",
    [
        np.array([[0.2, 0.2]]),
        np.array([[0.2, np.nan]]),
        np.array([[-0.1, 1.1]]),
        np.array([[0.2, 0.3, 0.5]]),
    ],
)
def test_predict_rejects_invalid_probabilities(values):
    class FakeModel:
        def predict(self, batch, verbose=0):
            return values

    with pytest.raises(ValueError):
        predict(np.zeros((1, 128, 128, 3)), FakeModel(), ["deer", "fox"])


def test_malformed_labels_file_raises_value_error(tmp_path, monkeypatch):
    labels_file = tmp_path / "class_names.json"
    labels_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("WILDTRACK_CLASS_NAMES_FILE", str(labels_file))
    monkeypatch.delenv("WILDTRACK_CLASS_NAMES", raising=False)
    with pytest.raises(ValueError):
        get_class_names(2)
