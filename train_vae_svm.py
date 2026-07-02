"""
Train a class-wise VAE + SVM pipeline on combined ISL dataset.
(A-Z alphabets + 20 ISL words)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import MODEL_PATH, MODELS_DIR
from services.model_wrapper import ModelWrapper

tf.get_logger().setLevel("ERROR")

DEFAULT_DATASET = Path("dataset/combined_landmarks.csv")
LATENT_DIM = 16
HIDDEN_DIM = 128
KL_WEIGHT = 0.001
MIN_CLASS_SAMPLES = 10


def feature_columns() -> list[str]:
    return [
        f"{axis}{i}"
        for i in range(21)
        for axis in ("x", "y", "z")
    ]


def load_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cols = feature_columns()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing[:5]}")

    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in the dataset.")

    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()

    if np.isnan(X).any():
        X = np.nan_to_num(X)

    print(f"Loaded {len(X):,} samples, {len(np.unique(y))} classes from {csv_path}")
    print(f"Classes: {sorted(np.unique(y))}")
    return X, y


def build_vae(input_dim: int, latent_dim: int, hidden_dim: int):
    encoder_inputs = keras.Input(shape=(input_dim,), name="encoder_input")
    x = layers.Dense(hidden_dim, activation="relu")(encoder_inputs)
    x = layers.Dense(hidden_dim // 2, activation="relu")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    def sample(args):
        mean, log_var = args
        epsilon = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * epsilon

    z = layers.Lambda(sample, name="z")([z_mean, z_log_var])
    encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    latent_inputs = keras.Input(shape=(latent_dim,), name="latent_input")
    y_dec = layers.Dense(hidden_dim // 2, activation="relu")(latent_inputs)
    y_dec = layers.Dense(hidden_dim, activation="relu")(y_dec)
    decoder_outputs = layers.Dense(input_dim, name="decoder_output")(y_dec)
    decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")

    class VAE(keras.Model):
        def __init__(self, enc, dec, **kwargs):
            super().__init__(**kwargs)
            self.encoder = enc
            self.decoder = dec
            self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
            self.recon_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
            self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

        @property
        def metrics(self):
            return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

        def train_step(self, data):
            if isinstance(data, tuple):
                data = data[0]
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = self.encoder(data, training=True)
                reconstruction = self.decoder(z, training=True)
                recon_loss = tf.reduce_mean(
                    tf.reduce_sum(tf.square(data - reconstruction), axis=1)
                )
                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(
                        1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                        axis=1,
                    )
                )
                total_loss = recon_loss + KL_WEIGHT * kl_loss
            grads = tape.gradient(total_loss, self.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
            self.total_loss_tracker.update_state(total_loss)
            self.recon_loss_tracker.update_state(recon_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            return {
                "loss": self.total_loss_tracker.result(),
                "reconstruction_loss": self.recon_loss_tracker.result(),
                "kl_loss": self.kl_loss_tracker.result(),
            }

    vae = VAE(encoder, decoder, name="vae")
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
    return vae, encoder, decoder


def train_class_vae(X_class, *, latent_dim, hidden_dim, epochs, batch_size):
    vae, _, decoder = build_vae(X_class.shape[1], latent_dim, hidden_dim)
    dataset = tf.data.Dataset.from_tensor_slices(X_class).batch(
        min(batch_size, max(1, len(X_class)))
    )
    vae.fit(dataset, epochs=epochs, verbose=0)
    return decoder


def generate_synthetic(
    X_real, y_real, *, synth_ratio, latent_dim, hidden_dim,
    vae_epochs, batch_size, min_class_samples,
):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_real).astype(np.float32)

    synth_x = []
    synth_y = []

    classes = np.unique(y_real)
    print(f"Training {len(classes)} class-wise VAEs...")

    for idx, cls in enumerate(classes, start=1):
        mask = y_real == cls
        X_cls = X_scaled[mask]
        n_real = len(X_cls)

        if n_real < min_class_samples:
            print(f"  [{idx}/{len(classes)}] {cls}: skip (only {n_real} samples)")
            continue

        n_gen = max(1, int(math.ceil(n_real * synth_ratio)))
        decoder = train_class_vae(
            X_cls,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            epochs=vae_epochs,
            batch_size=batch_size,
        )

        z = np.random.randn(n_gen, latent_dim).astype(np.float32)
        generated = decoder.predict(z, verbose=0)
        generated = scaler.inverse_transform(generated).astype(np.float32)

        synth_x.append(generated)
        synth_y.extend([cls] * n_gen)
        print(f"  [{idx}/{len(classes)}] {cls}: {n_real} real -> {n_gen} synthetic")

    if not synth_x:
        raise RuntimeError("No synthetic data generated.")

    return np.vstack(synth_x), np.array(synth_y)


def train_svm(X, y, *, C, gamma):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    svm = SVC(
        kernel="rbf", C=C, gamma=gamma,
        probability=True, class_weight="balanced", random_state=42,
    )
    svm.fit(X_scaled, y)
    return scaler, svm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--synth-ratio", type=float, default=2.0)
    parser.add_argument("--vae-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--min-class-samples", type=int, default=MIN_CLASS_SAMPLES)
    parser.add_argument("--svm-C", type=float, default=10.0)
    parser.add_argument("--svm-gamma", default="scale")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.synth_ratio < 0.1:
        args.synth_ratio = 0.1

    gamma = args.svm_gamma
    if gamma not in ("scale", "auto"):
        gamma = float(gamma)

    X, y = load_dataset(args.dataset)

    if args.skip_eval:
        X_train, y_train = X, y
        X_test, y_test = None, None
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=42, stratify=y
        )
        print(f"Real split: train={len(X_train):,}, test={len(X_test):,}")

    if X_test is not None:
        X_syn, y_syn = generate_synthetic(
            X_train, y_train,
            synth_ratio=args.synth_ratio,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            vae_epochs=args.vae_epochs,
            batch_size=args.batch_size,
            min_class_samples=args.min_class_samples,
        )
        X_combined = np.vstack([X_train, X_syn])
        y_combined = np.concatenate([y_train, y_syn])
        print(f"Combined: {len(X_combined):,} ({len(X_train):,} real + {len(X_syn):,} synthetic)")

        scaler, svm = train_svm(X_combined, y_combined, C=args.svm_C, gamma=gamma)
        eval_wrapper = ModelWrapper(scaler, svm, svm.classes_)
        y_pred = eval_wrapper.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\nHold-out Accuracy: {acc*100:.2f}%")
        print(classification_report(y_test, y_pred, zero_division=0))

    print("\nTraining final model on all data...")
    X_syn_all, y_syn_all = generate_synthetic(
        X, y,
        synth_ratio=args.synth_ratio,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        vae_epochs=args.vae_epochs,
        batch_size=args.batch_size,
        min_class_samples=args.min_class_samples,
    )
    X_final = np.vstack([X, X_syn_all])
    y_final = np.concatenate([y, y_syn_all])
    print(f"Final dataset: {len(X_final):,} ({len(X):,} real + {len(X_syn_all):,} synthetic)")

    scaler_final, svm_final = train_svm(X_final, y_final, C=args.svm_C, gamma=gamma)
    wrapper = ModelWrapper(scaler_final, svm_final, svm_final.classes_)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(wrapper, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH.resolve()}")
    print(f"Classes ({len(wrapper.classes_)}): {', '.join(wrapper.classes_)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        sys.exit(1)