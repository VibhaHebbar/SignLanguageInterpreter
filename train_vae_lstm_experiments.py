"""
Run VAE + LSTM augmentation experiments for landmark datasets.

Pipeline:
1) Load landmark data from .npy and/or .csv files
2) Train class-wise VAEs and generate synthetic samples
3) Train LSTM classifier on:
   - Real data only
   - Real + VAE synthetic data
4) Compare metrics and compute MMD (distribution divergence proxy)
5) Benchmark inference latency (Table IV style outputs)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from config import HAND_LANDMARKER_MODEL
from services.mediapipe_hands import HandLandmarkExtractor


SEED = 42
EPS = 1e-8

logger = logging.getLogger(__name__)


def setup_logging(out_dir: Path, verbose: bool = True) -> None:
    """Configure console and file logging for experiment runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    file_handler = logging.FileHandler(out_dir / "experiment.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved statistics: %s", path)


def counter_to_sorted_dict(counter: Counter) -> dict[str, int]:
    return {k: int(counter[k]) for k in sorted(counter.keys())}


def set_seeds() -> None:
    np.random.seed(SEED)
    try:
        import torch

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except Exception:
        return


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required for this experiment. Install with: pip install torch"
        ) from exc
    return torch, nn, optim, DataLoader, TensorDataset


def discover_data_files(data_dir: Path) -> tuple[list[Path], list[Path]]:
    csv_files = sorted(data_dir.rglob("*.csv"))
    npy_files = sorted(data_dir.rglob("*.npy"))
    return csv_files, npy_files


def load_csv_landmarks(csv_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        return None
    feature_cols = [c for c in df.columns if c != "label"]
    if not feature_cols:
        return None
    features = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = features.notna().all(axis=1) & df["label"].notna()
    if valid_mask.sum() == 0:
        return None
    x = features.loc[valid_mask].to_numpy(dtype=np.float32)
    y = df.loc[valid_mask, "label"].astype(str).to_numpy()
    return x, y


def load_npy_landmarks(npy_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    arr = np.load(npy_path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        item = arr.item() if arr.shape == () else None
        if isinstance(item, dict) and "X" in item and "y" in item:
            x = np.asarray(item["X"], dtype=np.float32)
            y = np.asarray(item["y"]).astype(str)
            return x, y
        if arr.shape == (2,):
            x = np.asarray(arr[0], dtype=np.float32)
            y = np.asarray(arr[1]).astype(str)
            return x, y
    if isinstance(arr, np.ndarray) and arr.ndim in (2, 3):
        stem = npy_path.stem
        label = stem.split("_")[0].upper()
        y = np.array([label] * arr.shape[0])
        return arr.astype(np.float32), y
    return None


def load_landmark_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    csv_files, npy_files = discover_data_files(data_dir)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for csv_file in csv_files:
        loaded = load_csv_landmarks(csv_file)
        if loaded is not None:
            x, y = loaded
            xs.append(x)
            ys.append(y)

    for npy_file in npy_files:
        loaded = load_npy_landmarks(npy_file)
        if loaded is not None:
            x, y = loaded
            xs.append(x)
            ys.append(y)

    if not xs:
        raise ValueError(
            f"No usable landmark data found in {data_dir}. "
            "Expected .csv with a 'label' column and numeric features, "
            "or .npy files containing (X,y) or dict{'X','y'}."
        )

    max_dim = max(x.shape[-1] if x.ndim >= 2 else x.shape[0] for x in xs)
    seq_xs: list[np.ndarray] = []
    for x in xs:
        if x.ndim == 2:
            x = x[:, None, :]
        if x.ndim != 3:
            raise ValueError(f"Unsupported sample tensor shape: {x.shape}")
        if x.shape[-1] < max_dim:
            pad = np.zeros((x.shape[0], x.shape[1], max_dim - x.shape[-1]), dtype=np.float32)
            x = np.concatenate([x, pad], axis=-1)
        seq_xs.append(x.astype(np.float32))

    X = np.concatenate(seq_xs, axis=0)
    y = np.concatenate(ys, axis=0)
    return X, y


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _list_class_images(class_dir: Path) -> list[Path]:
    """All images under a class folder (supports nested sentence-level layout)."""
    return sorted(
        p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _apply_cap(items: list, cap: int) -> list:
    """cap <= 0 means no limit."""
    if cap <= 0:
        return items
    return items[:cap]


def _build_extraction_jobs(
    class_dirs: list[Path], max_images_per_class: int
) -> list[tuple[Path, str]]:
    jobs: list[tuple[Path, str]] = []
    for class_dir in class_dirs:
        label = class_dir.name.upper()
        for img_path in _apply_cap(_list_class_images(class_dir), max_images_per_class):
            jobs.append((img_path, label))
    return jobs


def extract_landmarks_from_frames(
    data_dir: Path,
    output_csv: Path,
    max_images_per_class: int = 0,
    max_classes: int = 0,
    stats_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit(
            "opencv-python is required for frame landmark extraction."
        ) from exc

    try:
        from tqdm import tqdm
    except ImportError as exc:
        raise SystemExit(
            "tqdm is required for extraction progress. Install with: pip install tqdm"
        ) from exc

    frame_roots = [
        data_dir / "ISL_CSLRT_Corpus" / "Frames_Word_Level",
        data_dir / "ISL_CSLRT_Corpus" / "Frames_Sentence_Level",
        data_dir / "Frames_Word_Level",
        data_dir / "Frames_Sentence_Level",
    ]
    existing_roots = [p for p in frame_roots if p.exists() and p.is_dir()]
    if not existing_roots:
        raise ValueError(
            "Could not find Frames_Word_Level / Frames_Sentence_Level under data directory."
        )

    class_dirs: list[Path] = []
    for frame_root in existing_roots:
        class_dirs.extend(sorted(p for p in frame_root.iterdir() if p.is_dir()))
    class_dirs = _apply_cap(class_dirs, max_classes)
    if not class_dirs:
        raise ValueError("No class subfolders found in corpus frame directories.")

    jobs = _build_extraction_jobs(class_dirs, max_images_per_class)
    if not jobs:
        raise ValueError("No images found for landmark extraction.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_cols = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

    rows: list[list[Any]] = []
    per_class_counts: Counter = Counter()
    images_scanned = 0
    images_read_failed = 0
    images_hand_detected = 0
    images_no_hand_detected = 0

    logger.info(
        "Starting landmark extraction: %d images across %d class folders",
        len(jobs),
        len(class_dirs),
    )
    logger.info("Corpus roots: %s", ", ".join(str(p) for p in existing_roots))

    extractor = HandLandmarkExtractor(HAND_LANDMARKER_MODEL)
    for img_path, label in tqdm(jobs, desc="Extracting landmarks", unit="img"):
        images_scanned += 1
        image = cv2.imread(str(img_path))
        if image is None:
            images_read_failed += 1
            logger.debug("Failed to read image: %s", img_path)
            continue

        vec = extractor.extract_from_bgr(image)
        if vec is None:
            images_no_hand_detected += 1
            continue

        images_hand_detected += 1
        per_class_counts[label] += 1
        rows.append(vec.tolist() + [label])

    extractor.close()

    if not rows:
        raise ValueError("No hand landmarks extracted from frame images.")

    df = pd.DataFrame(rows, columns=feature_cols + ["label"])
    df.to_csv(output_csv, index=False)

    detection_rate = (
        100.0 * images_hand_detected / images_scanned if images_scanned else 0.0
    )
    extraction_stats = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "corpus_roots": [str(p) for p in existing_roots],
        "max_classes": max_classes,
        "max_images_per_class": max_images_per_class,
        "total_images_scanned": images_scanned,
        "images_hand_detected": images_hand_detected,
        "images_no_hand_detected": images_no_hand_detected,
        "images_read_failed": images_read_failed,
        "detection_rate_percent": round(detection_rate, 4),
        "num_classes_after_extraction": len(per_class_counts),
        "total_landmark_samples_extracted": len(rows),
        "samples_per_class_after_extraction": counter_to_sorted_dict(per_class_counts),
        "extracted_landmarks_csv": str(output_csv),
    }

    logger.info(
        "Extraction complete: scanned=%d, hand_detected=%d, no_hand=%d, read_failed=%d, "
        "detection_rate=%.2f%%, samples=%d, classes=%d",
        images_scanned,
        images_hand_detected,
        images_no_hand_detected,
        images_read_failed,
        detection_rate,
        len(rows),
        len(per_class_counts),
    )

    if stats_path is not None:
        save_json(stats_path, {"extraction": extraction_stats})

    return len(df), extraction_stats


def apply_min_class_filter(
    X: np.ndarray,
    y: np.ndarray,
    min_class_samples: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Drop classes with fewer than min_class_samples; return filter statistics."""
    per_class_before = Counter(y.tolist())
    valid_classes = {c for c, n in per_class_before.items() if n >= min_class_samples}
    removed_classes = sorted(c for c in per_class_before if c not in valid_classes)

    keep_mask = np.array([label in valid_classes for label in y], dtype=bool)
    samples_removed = int((~keep_mask).sum())

    X_filtered = X[keep_mask]
    y_filtered = y[keep_mask]
    per_class_after = Counter(y_filtered.tolist())

    filtering_stats = {
        "min_class_samples": min_class_samples,
        "num_classes_before_filtering": len(per_class_before),
        "num_classes_after_filtering": len(per_class_after),
        "num_classes_removed": len(removed_classes),
        "classes_removed": removed_classes,
        "samples_removed_by_filter": samples_removed,
        "samples_per_class_before_filtering": counter_to_sorted_dict(per_class_before),
        "samples_per_class_after_filtering": counter_to_sorted_dict(per_class_after),
        "total_samples_after_filtering": int(len(y_filtered)),
    }

    logger.info(
        "min_class_samples=%d: removed %d classes (%d samples), kept %d classes (%d samples)",
        min_class_samples,
        len(removed_classes),
        samples_removed,
        len(per_class_after),
        len(y_filtered),
    )
    if removed_classes:
        logger.debug("Removed classes: %s", ", ".join(removed_classes))

    return X_filtered, y_filtered, filtering_stats


class VAE:  # torch module wrapper
    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int):
        torch, nn, *_ = _import_torch()

        class _Impl(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(input_dim, hidden_dim)
                self.fc_mu = nn.Linear(hidden_dim, latent_dim)
                self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
                self.fc2 = nn.Linear(latent_dim, hidden_dim)
                self.fc_out = nn.Linear(hidden_dim, input_dim)
                self.relu = nn.ReLU()

            def encode(self, x):
                h = self.relu(self.fc1(x))
                return self.fc_mu(h), self.fc_logvar(h)

            def reparameterize(self, mu, logvar):
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                return mu + eps * std

            def decode(self, z):
                h = self.relu(self.fc2(z))
                return self.fc_out(h)

            def forward(self, x):
                mu, logvar = self.encode(x)
                z = self.reparameterize(mu, logvar)
                recon = self.decode(z)
                return recon, mu, logvar

        self.torch = torch
        self.nn = nn
        self.model = _Impl()

    def loss(self, recon_x, x, mu, logvar):
        recon = self.nn.functional.mse_loss(recon_x, x, reduction="mean")
        kld = -0.5 * self.torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + 0.001 * kld


class LSTMClassifier:
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, n_classes: int):
        torch, nn, *_ = _import_torch()

        class _Impl(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_dim,
                    hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=0.2 if num_layers > 1 else 0.0,
                )
                self.fc = nn.Linear(hidden_dim, n_classes)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        self.model = _Impl()


def train_classwise_vae_generate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    synth_ratio: float,
    epochs: int,
    batch_size: int,
    latent_dim: int,
    hidden_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    torch, _, optim, DataLoader, TensorDataset = _import_torch()
    flat_dim = int(np.prod(X_train.shape[1:]))
    synth_x: list[np.ndarray] = []
    synth_y: list[np.ndarray] = []

    for cls in np.unique(y_train):
        cls_x = X_train[y_train == cls]
        if len(cls_x) < 5:
            continue

        model = VAE(flat_dim, latent_dim, hidden_dim)
        optimizer = optim.Adam(model.model.parameters(), lr=1e-3)
        x_flat = cls_x.reshape(len(cls_x), -1).astype(np.float32)
        ds = TensorDataset(torch.tensor(x_flat))
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

        model.model.train()
        for _ in range(epochs):
            for (xb,) in loader:
                optimizer.zero_grad()
                recon, mu, logvar = model.model(xb)
                loss = model.loss(recon, xb, mu, logvar)
                loss.backward()
                optimizer.step()

        n_gen = max(1, int(math.ceil(len(cls_x) * synth_ratio)))
        with torch.no_grad():
            z = torch.randn(n_gen, latent_dim)
            gen_flat = model.model.decode(z).cpu().numpy().astype(np.float32)
        gen_seq = gen_flat.reshape(n_gen, X_train.shape[1], X_train.shape[2])
        synth_x.append(gen_seq)
        synth_y.append(np.array([cls] * n_gen))

    if not synth_x:
        raise ValueError("Could not generate synthetic data. Need more training samples per class.")

    return np.concatenate(synth_x, axis=0), np.concatenate(synth_y, axis=0)


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    num_layers: int,
) -> dict[str, Any]:
    torch, nn, optim, DataLoader, TensorDataset = _import_torch()
    label_encoder = LabelEncoder()
    y_train_i = label_encoder.fit_transform(y_train)
    y_test_i = label_encoder.transform(y_test)

    model = LSTMClassifier(
        input_dim=X_train.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        n_classes=len(label_encoder.classes_),
    ).model

    opt = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train_i, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        y_pred_i = logits.argmax(dim=1).cpu().numpy()
    y_pred = label_encoder.inverse_transform(y_pred_i)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return {
        "model": model,
        "label_encoder": label_encoder,
        "accuracy": acc,
        "report": report,
        "y_pred": y_pred,
    }


def rbf_mmd2(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    x = x.reshape(len(x), -1)
    y = y.reshape(len(y), -1)
    if gamma is None:
        gamma = 1.0 / (x.shape[1] + EPS)

    def k(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = (
            np.sum(a**2, axis=1, keepdims=True)
            + np.sum(b**2, axis=1)[None, :]
            - 2 * (a @ b.T)
        )
        return np.exp(-gamma * sq)

    k_xx = k(x, x)
    k_yy = k(y, y)
    k_xy = k(x, y)

    m = len(x)
    n = len(y)
    mmd2 = (
        (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1) + EPS)
        + (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1) + EPS)
        - 2.0 * k_xy.mean()
    )
    return float(max(mmd2, 0.0))


@dataclass
class LatencyStats:
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float


def _percentile(v: np.ndarray, p: float) -> float:
    return float(np.percentile(v, p))


def benchmark_latency(model: Any, input_dim: tuple[int, int], runs: int = 300) -> LatencyStats:
    torch, *_ = _import_torch()
    times_ms = []
    model.eval()
    with torch.no_grad():
        for _ in range(runs):
            sample = torch.randn(1, input_dim[0], input_dim[1], dtype=torch.float32)
            t0 = time.perf_counter()
            _ = model(sample)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return LatencyStats(
        p50_ms=_percentile(arr, 50),
        p90_ms=_percentile(arr, 90),
        p95_ms=_percentile(arr, 95),
        p99_ms=_percentile(arr, 99),
        mean_ms=float(arr.mean()),
        std_ms=float(arr.std()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VAE + LSTM augmentation experiment")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset folder root")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models") / "vae_lstm_experiments",
        help="Output folder",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--vae-epochs", type=int, default=35)
    parser.add_argument("--lstm-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--synth-ratio", type=float, default=0.5)
    parser.add_argument("--min-class-samples", type=int, default=2)
    parser.add_argument(
        "--auto-extract-from-frames",
        action="store_true",
        help="If no landmark .npy/.csv found, extract landmarks from frame images.",
    )
    parser.add_argument(
        "--max-images-per-class",
        type=int,
        default=0,
        help="Max images per class (0 = no limit, use all images).",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=0,
        help="Max class folders across corpus roots (0 = no limit).",
    )
    args = parser.parse_args()

    set_seeds()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.out_dir)
    stats_path = args.out_dir / "extraction_stats.json"
    extraction_section: dict[str, Any] | None = None

    logger.info("Experiment started | data_dir=%s | out_dir=%s", args.data_dir, args.out_dir)

    try:
        X, y = load_landmark_dataset(args.data_dir)
        logger.info("Loaded landmark dataset from %s: %d samples", args.data_dir, len(y))
        per_class = counter_to_sorted_dict(Counter(y.tolist()))
        extraction_section = {
            "mode": "precomputed_landmarks",
            "source": str(args.data_dir),
            "total_landmark_samples_extracted": int(len(y)),
            "num_classes_after_extraction": len(per_class),
            "samples_per_class_after_extraction": per_class,
            "note": "Frame extraction skipped; statistics reflect loaded .npy/.csv only.",
        }
    except ValueError:
        if not args.auto_extract_from_frames:
            raise
        extracted_csv = args.out_dir / "extracted_landmarks.csv"
        count, extraction_section = extract_landmarks_from_frames(
            data_dir=args.data_dir,
            output_csv=extracted_csv,
            max_images_per_class=args.max_images_per_class,
            max_classes=args.max_classes,
            stats_path=None,
        )
        logger.info("Auto-extracted %d landmarks to %s", count, extracted_csv)
        loaded = load_csv_landmarks(extracted_csv)
        if loaded is None:
            raise ValueError(f"Failed to load extracted landmarks from {extracted_csv}")
        x, y = loaded
        X = x[:, None, :] if x.ndim == 2 else x
        y = y
        extraction_section["mode"] = "auto_extract_from_frames"

    if len(np.unique(y)) < 2:
        raise ValueError("Need at least 2 classes for classifier comparison.")
    if len(X) < 20:
        raise ValueError(f"Need more samples. Found {len(X)} total.")

    samples_before_filter = int(len(y))
    X, y, filtering_section = apply_min_class_filter(X, y, args.min_class_samples)

    if len(np.unique(y)) < 2:
        raise ValueError(
            "After filtering low-frequency classes, fewer than 2 classes remain. "
            "Increase extracted data or lower --min-class-samples."
        )

    training_dataset_section = {
        "samples_before_min_class_filter": samples_before_filter,
        "final_total_samples": int(len(y)),
        "final_num_classes": int(len(np.unique(y))),
        "test_size": args.test_size,
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=SEED,
        stratify=y,
    )

    training_dataset_section.update(
        {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "samples_per_class_in_training_split": counter_to_sorted_dict(
                Counter(y_train.tolist())
            ),
        }
    )

    extraction_stats_document = {
        "extraction": extraction_section,
        "filtering": filtering_section,
        "training_dataset": training_dataset_section,
    }
    save_json(stats_path, extraction_stats_document)

    baseline = train_lstm(
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=args.lstm_epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )

    X_synth, y_synth = train_classwise_vae_generate(
        X_train=X_train,
        y_train=y_train,
        synth_ratio=args.synth_ratio,
        epochs=args.vae_epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    )

    X_aug = np.concatenate([X_train, X_synth], axis=0)
    y_aug = np.concatenate([y_train, y_synth], axis=0)
    augmented = train_lstm(
        X_aug,
        y_aug,
        X_test,
        y_test,
        epochs=args.lstm_epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )

    mmd_real_vs_synth = rbf_mmd2(X_train, X_synth)
    latency_base = benchmark_latency(baseline["model"], (X.shape[1], X.shape[2]))
    latency_aug = benchmark_latency(augmented["model"], (X.shape[1], X.shape[2]))

    table_iv = pd.DataFrame(
        [
            {
                "Model": "LSTM (Real only)",
                "P50 (ms)": latency_base.p50_ms,
                "P90 (ms)": latency_base.p90_ms,
                "P95 (ms)": latency_base.p95_ms,
                "P99 (ms)": latency_base.p99_ms,
                "Mean (ms)": latency_base.mean_ms,
                "Std (ms)": latency_base.std_ms,
                "Accuracy": baseline["accuracy"],
            },
            {
                "Model": "LSTM (+ VAE Augmented)",
                "P50 (ms)": latency_aug.p50_ms,
                "P90 (ms)": latency_aug.p90_ms,
                "P95 (ms)": latency_aug.p95_ms,
                "P99 (ms)": latency_aug.p99_ms,
                "Mean (ms)": latency_aug.mean_ms,
                "Std (ms)": latency_aug.std_ms,
                "Accuracy": augmented["accuracy"],
            },
        ]
    )

    table_iv_path = args.out_dir / "table_iv_latency.csv"
    table_iv.to_csv(table_iv_path, index=False)

    report = {
        "data": {
            "data_dir": str(args.data_dir),
            "total_samples": int(len(X)),
            "classes": sorted(list(set(y.tolist()))),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "synthetic_samples": int(len(X_synth)),
        },
        "comparison": {
            "baseline_accuracy": baseline["accuracy"],
            "augmented_accuracy": augmented["accuracy"],
            "accuracy_gain": augmented["accuracy"] - baseline["accuracy"],
            "mmd2_real_vs_synth": mmd_real_vs_synth,
        },
        "outputs": {
            "table_iv_latency_csv": str(table_iv_path),
            "synthetic_npy": str(args.out_dir / "synthetic_samples.npy"),
            "report_json": str(args.out_dir / "experiment_report.json"),
            "extraction_stats_json": str(stats_path),
            "experiment_log": str(args.out_dir / "experiment.log"),
        },
        "dataset_statistics": extraction_stats_document,
    }

    np.save(args.out_dir / "synthetic_samples.npy", {"X": X_synth, "y": y_synth}, allow_pickle=True)
    with open(args.out_dir / "experiment_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "Training dataset: %d samples, %d classes | train=%d test=%d",
        training_dataset_section["final_total_samples"],
        training_dataset_section["final_num_classes"],
        training_dataset_section["train_samples"],
        training_dataset_section["test_samples"],
    )
    print(json.dumps(report, indent=2))
    print(f"\nSaved latency table: {table_iv_path}")
    print(f"Saved extraction statistics: {stats_path}")
    print(f"Saved experiment log: {args.out_dir / 'experiment.log'}")


if __name__ == "__main__":
    main()
