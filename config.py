"""Application paths and constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
VIDEOS_DIR = STATIC_DIR / "videos"

DATASET_CSV = DATASET_DIR / "dataset.csv"
SIGN_GLOSSES_CSV = DATASET_DIR / "sign_glosses.csv"
CORPUS_XLSX = DATASET_DIR / "ISL_CSLRT_Corpus_details.xlsx"
CORPUS_VIDEOS_CSV = DATASET_DIR / "corpus_videos.csv"
MODEL_PATH = MODELS_DIR / "model.pkl"
HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
VAE_LSTM_OUT_DIR = MODELS_DIR / "vae_lstm_experiments"
VAE_LSTM_SCRIPT = BASE_DIR / "train_vae_lstm_experiments.py"
DATA_DIR = BASE_DIR / "data"

INITIAL_LABELS = ["HELLO", "THANK YOU", "YES", "NO", "PLEASE"]

FEATURE_COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ("x", "y", "z")
]
