"""
AI-Powered Sign Language Communication and Learning System
Flask web application entry point.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from config import (
    CORPUS_VIDEOS_CSV,
    CORPUS_XLSX,
    DATASET_CSV,
    INITIAL_LABELS,
    MODEL_PATH,
    SIGN_GLOSSES_CSV,
    VAE_LSTM_OUT_DIR,
    VIDEOS_DIR,
)
from services.corpus_service import CorpusVideoService
from services.gesture_recognizer import GestureRecognizer
from services.glossary_service import ISLGlossaryService
from services.vae_lstm_runner import get_status as vae_lstm_status
from services.vae_lstm_runner import start_experiment as vae_lstm_start

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

glossary = ISLGlossaryService(SIGN_GLOSSES_CSV)
corpus = CorpusVideoService(CORPUS_XLSX, CORPUS_VIDEOS_CSV, VIDEOS_DIR)
_recognizer: GestureRecognizer | None = None


def get_recognizer() -> GestureRecognizer:
    """Lazy-load gesture recognizer (downloads hand model on first predict)."""
    global _recognizer
    if _recognizer is None:
        _recognizer = GestureRecognizer(MODEL_PATH)
    return _recognizer


@app.route("/")
def home():
    """Home page with module cards."""
    return render_template("index.html")


@app.route("/audio-to-sign")
def audio_to_sign():
    """Speech to sign language page."""
    return render_template("audio_to_sign.html")


@app.route("/sign-to-text")
def sign_to_text():
    """Live webcam sign to text page."""
    return render_template("sign_to_text.html")


@app.route("/game")
def game():
    """Sign language learning game."""
    return render_template("game.html", labels=INITIAL_LABELS)


@app.route("/train")
def train_page():
    """Model training dashboard."""
    stats = _dataset_stats()
    vae_status = vae_lstm_status(VAE_LSTM_OUT_DIR)
    return render_template(
        "train.html",
        stats=stats,
        model_exists=MODEL_PATH.exists(),
        vae_lstm=vae_status,
    )


@app.route("/api/speech-to-sign", methods=["POST"])
def api_speech_to_sign():
    """Convert recognized speech text to ISL gloss and videos."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    gloss = glossary.lookup(text)
    if not gloss:
        return jsonify(
            {
                "success": False,
                "error": "No matching ISL gloss found in glossary.",
                "input": text,
            }
        ), 404

    videos = corpus.resolve_gloss_sequence(gloss)
    return jsonify(
        {
            "success": True,
            "input": text,
            "gloss": gloss,
            "tokens": glossary.tokenize_gloss(gloss),
            "videos": videos,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict sign from base64 webcam frame."""
    data = request.get_json(silent=True) or {}
    image = data.get("image")
    if not image:
        return jsonify({"success": False, "error": "No image provided."}), 400
    result = get_recognizer().predict_from_base64(image)
    status = 200 if result.get("success") else 400
    return jsonify(result), status


@app.route("/api/game/target", methods=["GET"])
def api_game_target():
    """Return a random target sign for the learning game."""
    labels = _available_labels()
    target = random.choice(labels)
    return jsonify({"success": True, "target": target})


@app.route("/api/train/run", methods=["POST"])
def api_train_run():
    """Run train_model.py as subprocess."""
    if not DATASET_CSV.exists():
        return jsonify(
            {"success": False, "error": "dataset.csv not found. Collect samples first."}
        ), 400

    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "train_model.py")],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        get_recognizer().load_model()
        return jsonify(
            {
                "success": proc.returncode == 0,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "model_exists": MODEL_PATH.exists(),
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/dataset/stats", methods=["GET"])
def api_dataset_stats():
    """Dataset and model statistics."""
    return jsonify(_dataset_stats())


def _dataset_stats() -> dict:
    """Compute dataset sample counts per label."""
    stats = {
        "dataset_exists": DATASET_CSV.exists(),
        "total_samples": 0,
        "labels": {},
        "model_exists": MODEL_PATH.exists(),
    }
    if not DATASET_CSV.exists():
        return stats

    try:
        import pandas as pd

        df = pd.read_csv(DATASET_CSV)
        if "label" in df.columns:
            counts = df["label"].value_counts().to_dict()
            stats["labels"] = {str(k): int(v) for k, v in counts.items()}
            stats["total_samples"] = int(len(df))
    except Exception:
        pass
    return stats


def _available_labels() -> list:
    """Labels from dataset or defaults."""
    stats = _dataset_stats()
    if stats["labels"]:
        return list(stats["labels"].keys())
    return INITIAL_LABELS


if __name__ == "__main__":
    get_recognizer().load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
