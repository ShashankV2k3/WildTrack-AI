# WildTrack AI 🐾
### Wildlife Footprint Classification — Educational Prototype

WildTrack AI is a computer-vision project that explores wildlife footprint image classification using a TensorFlow/Keras convolutional neural network and a Streamlit interface.

> **Responsible-use note:** This is an educational prototype, not a wildlife-identification authority. A model prediction or confidence score is not proof of species identity. Always seek expert verification for real-world decisions.

## Features

- Upload JPG, JPEG, PNG, or WEBP footprint images.
- Apply EXIF orientation correction, RGB conversion, resizing to 128 × 128, and pixel normalization.
- Load the trained Keras model once per Streamlit session.
- Display the predicted output class and model confidence.
- Review session-level prediction analytics.
- Run locally or with Docker.

## Tech stack

- Python
- TensorFlow / Keras
- Streamlit
- NumPy and Pillow
- gdown for downloading the model file
- Docker

## Repository structure

```text
WildTrack-AI/
├── app4.py
├── wildlife.ipynb
├── wildlife_footprints.csv
├── requirements.txt
├── packages.txt
├── runtime.txt
├── Dockerfile
└── README.md
```

The trained model is not stored in this repository. By default, the application downloads it from Google Drive at runtime.

## Run locally

1. Clone this repository:

   ```bash
   git clone https://github.com/ShashankV2k3/WildTrack-AI.git
   cd WildTrack-AI
   ```

2. Create and activate a virtual environment.

   **Windows PowerShell**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Start Streamlit:

   ```bash
   streamlit run app4.py
   ```

5. Open the local URL shown in the terminal (usually http://localhost:8501).

## Model configuration

The application reads the model file ID from `WILDTRACK_MODEL_FILE_ID`. It also supports `WILDTRACK_MODEL_PATH` and `WILDTRACK_CLASS_NAMES`.

Set class names only after confirming the exact class-index order used during training. If class labels are not configured, the app intentionally displays neutral labels such as `Class 1` rather than guessing animal species.

**Important model note:** the notebook's recorded training output reports two classes, while older app descriptions referenced three species. Verify the trained model's output and the original training class mapping before assigning species names.

## Model limitations and next steps

The recorded notebook run is small and should not be treated as evidence of reliable real-world performance. Before making stronger claims, the model needs:

- A verified class-index mapping.
- A representative held-out test dataset.
- Per-class precision, recall, F1-score, and a confusion matrix.
- Confirmation that training and inference preprocessing match.
- Reproducible model versioning and automated tests.

## Docker

Build and run:

```bash
docker build -t wildtrack-ai .
docker run --rm -p 8501:8501 wildtrack-ai
```

Ensure the container can access the configured model file.

## Author

**Shashank V**  
[GitHub profile](https://github.com/ShashankV2k3) · [LinkedIn](https://www.linkedin.com/in/shashank-v2)

## License

No license is currently documented in this repository. Add a license file if you intend to grant others explicit reuse permissions.
