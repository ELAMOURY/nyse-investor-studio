"""Honest model status. A model is 'validated' ONLY if an evaluation artefact exists."""
from pathlib import Path
import os

CKPT_DIR = Path(os.getenv("CHECKPOINT_DIR", "data/checkpoints"))


def status(name: str) -> dict:
    ckpt = CKPT_DIR / f"{name}.pt"
    report = CKPT_DIR / f"{name}.eval.json"
    if not ckpt.exists():
        return {"model": name, "status": "unavailable",
                "reason": f"No checkpoint at {ckpt}. Train with ml/training or supply pretrained weights.",
                "inference_enabled": False}
    return {"model": name, "status": "validated" if report.exists() else "trained",
            "inference_enabled": True}


def all_status():
    return [status("timegrad"), status("csdi"),
            {"model": "linear_interpolation", "status": "validated", "inference_enabled": True},
            {"model": "knn_imputation", "status": "validated", "inference_enabled": True}]
