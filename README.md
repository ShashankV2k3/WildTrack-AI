# WildTrack AI 🐾
### Wildlife Footprint Classification

WildTrack AI is an educational computer-vision project that uses a trained TensorFlow/Keras CNN to classify wildlife footprint images through a Streamlit web application.

> **Important:** This is a prototype, not a wildlife-identification authority. Model predictions and confidence scores are not proof of species identity.

## Current features

- Upload JPG, JPEG, PNG, or WEBP footprint images.
- Normalize images to RGB, resize to 128 × 128, and scale pixel values to [0, 1].
- Load the trained Keras model once per Streamlit session using resource caching.
- Display the predicted class and model confidence.
- Show session-level prediction analytics.
- Run locally or in Docker.

## Project structure

```text
capstone2/
├── app4.py
├── requirements.txt
├── Dockerfile
├── runtime.txt
├── wildlife.ipynb
└── README.md
```

The trained model is downloaded at runtime from Google Drive by default; it is not committed to this repository.

## Requirements

- Python 3.10
- pip
- Access to the trained model file (Google Drive download access if using the default model ID)

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/ShashankV2k3/capstone2.git
   cd capstone2
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux**
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies and start the app:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app4.py
   ```

4. Open the local URL printed by Streamlit (normally http://localhost:8501).

## Model and class-label configuration

By default, the app downloads `wildlife_model.h5` using the Google Drive file ID currently configured in `app4.py`. You can override it with environment variables:

**Windows PowerShell**
```powershell
$env:WILDTRACK_MODEL_FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID"
$env:WILDTRACK_CLASS_NAMES = "class_one,class_two"
streamlit run app4.py
```

**macOS/Linux**
```bash
export WILDTRACK_MODEL_FILE_ID="YOUR_GOOGLE_DRIVE_FILE_ID"
export WILDTRACK_CLASS_NAMES="class_one,class_two"
streamlit run app4.py
```

Set `WILDTRACK_CLASS_NAMES` to the exact class names in the same index order used when training the model. For a directory-based Keras generator, inspect `train_generator.class_indices` and preserve its index order. If the variable is not set, the app deliberately displays neutral labels (Class 1, Class 2, etc.) rather than guessing species names.

The notebook's recorded training output reports **2 classes**, while the earlier app code listed 3 species. Confirm the trained model's class-index mapping before assigning species names. Do not infer labels from the model output count alone.

## Docker

Build and run:

```bash
docker build -t wildtrack-ai .
docker run --rm -p 8501:8501 \
  -e WILDTRACK_CLASS_NAMES="class_one,class_two" \
  wildtrack-ai
```

Pass `WILDTRACK_MODEL_FILE_ID` as an environment variable if you use a different model file. The container needs outbound access to download the model from Google Drive unless the model is supplied locally.

## Model training notes

The notebook documents a CNN with 128 × 128 RGB input and a softmax classification output. Its recorded training run found 116 training images and 28 validation images across 2 classes. These are historical notebook outputs, not a claim about current model performance or generalization.

Before using this model for real-world decisions, validate it on a separate representative test set, inspect per-class precision/recall and a confusion matrix, and verify that training and inference preprocessing are identical.

## Roadmap

- [ ] Verify and document the authoritative class-index mapping.
- [ ] Evaluate on a held-out test dataset and report per-class metrics.
- [ ] Add automated tests for preprocessing and prediction handling.
- [ ] Consider a modern model format and reproducible model-version management.
- [ ] Add deployment monitoring and model/data documentation.

## Author

Shashank V

## License

See the repository license file, if present.
