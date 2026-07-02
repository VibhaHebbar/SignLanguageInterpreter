"""Background runner for VAE + LSTM experiment from the Flask UI."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DATA_DIR, VAE_LSTM_OUT_DIR, VAE_LSTM_SCRIPT


@dataclass
class VaeLstmJobState:
    running: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    returncode: int | None = None
    error: str | None = None
    command: list[str] = field(default_factory=list)


_lock = threading.Lock()
_state = VaeLstmJobState()
_process: subprocess.Popen | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _tail_file(path: Path, max_lines: int = 80) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def is_running() -> bool:
    with _lock:
        return _state.running


def start_experiment(
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    auto_extract: bool = True,
    max_classes: int = 0,
    max_images_per_class: int = 0,
    vae_epochs: int = 35,
    lstm_epochs: int = 40,
) -> dict[str, Any]:
    """Start experiment in a background thread if not already running."""
    global _process

    with _lock:
        if _state.running:
            return {"success": False, "error": "VAE + LSTM experiment is already running."}

    data_path = data_dir or DATA_DIR
    out_path = out_dir or VAE_LSTM_OUT_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    if not VAE_LSTM_SCRIPT.exists():
        return {"success": False, "error": f"Script not found: {VAE_LSTM_SCRIPT}"}

    cmd = [
        sys.executable,
        str(VAE_LSTM_SCRIPT),
        "--data-dir",
        str(data_path),
        "--out-dir",
        str(out_path),
        "--vae-epochs",
        str(vae_epochs),
        "--lstm-epochs",
        str(lstm_epochs),
    ]
    if auto_extract:
        cmd.append("--auto-extract-from-frames")
    if max_classes > 0:
        cmd.extend(["--max-classes", str(max_classes)])
    if max_images_per_class > 0:
        cmd.extend(["--max-images-per-class", str(max_images_per_class)])

    with _lock:
        _state.running = True
        _state.started_at = _utc_now()
        _state.finished_at = None
        _state.returncode = None
        _state.error = None
        _state.command = cmd

    def _run() -> None:
        global _process
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(VAE_LSTM_SCRIPT.parent),
        )
        with _lock:
            _process = proc

        log_path = out_path / "experiment.log"
        try:
            assert proc.stdout is not None
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write(f"\n--- UI job started {_utc_now()} ---\n")
                for line in proc.stdout:
                    log_file.write(line)
            proc.wait()
            rc = proc.returncode
        except Exception as exc:
            rc = -1
            with _lock:
                _state.error = str(exc)
        finally:
            with _lock:
                _state.running = False
                _state.finished_at = _utc_now()
                _state.returncode = rc
                _process = None

    threading.Thread(target=_run, daemon=True).start()
    return {
        "success": True,
        "message": "VAE + LSTM experiment started.",
        "command": cmd,
        "out_dir": str(out_path),
    }


def get_status(out_dir: Path | None = None) -> dict[str, Any]:
    """Return job status, log tail, and saved statistics."""
    out_path = out_dir or VAE_LSTM_OUT_DIR
    log_path = out_path / "experiment.log"
    stats_path = out_path / "extraction_stats.json"
    report_path = out_path / "experiment_report.json"

    with _lock:
        running = _state.running
        started_at = _state.started_at
        finished_at = _state.finished_at
        returncode = _state.returncode
        error = _state.error
        command = list(_state.command)

    extraction_stats = _read_json(stats_path)
    experiment_report = _read_json(report_path)

    summary: dict[str, Any] = {}
    if extraction_stats:
        ext = extraction_stats.get("extraction", {})
        filt = extraction_stats.get("filtering", {})
        train = extraction_stats.get("training_dataset", {})
        summary = {
            "total_images_scanned": ext.get("total_images_scanned"),
            "images_hand_detected": ext.get("images_hand_detected"),
            "images_no_hand_detected": ext.get("images_no_hand_detected"),
            "detection_rate_percent": ext.get("detection_rate_percent"),
            "num_classes_removed": filt.get("num_classes_removed"),
            "final_total_samples": train.get("final_total_samples"),
            "train_samples": train.get("train_samples"),
            "test_samples": train.get("test_samples"),
        }
    if experiment_report:
        summary["baseline_accuracy"] = experiment_report.get("comparison", {}).get(
            "baseline_accuracy"
        )
        summary["augmented_accuracy"] = experiment_report.get("comparison", {}).get(
            "augmented_accuracy"
        )
        summary["mmd2_real_vs_synth"] = experiment_report.get("comparison", {}).get(
            "mmd2_real_vs_synth"
        )

    success = (not running) and returncode == 0
    failed = (not running) and returncode is not None and returncode != 0

    return {
        "running": running,
        "success": success,
        "failed": failed,
        "started_at": started_at,
        "finished_at": finished_at,
        "returncode": returncode,
        "error": error,
        "command": command,
        "log_tail": _tail_file(log_path),
        "extraction_stats": extraction_stats,
        "experiment_report": experiment_report,
        "summary": summary,
        "paths": {
            "out_dir": str(out_path),
            "extraction_stats_json": str(stats_path),
            "experiment_report_json": str(report_path),
            "experiment_log": str(log_path),
        },
    }
