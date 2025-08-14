from __future__ import annotations

from typing import Any, Dict
import os
import joblib


def ensure_parent_dir(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def save_model_artifact(artifact: Dict[str, Any], path: str) -> None:
    ensure_parent_dir(path)
    joblib.dump(artifact, path)


def load_model_artifact(path: str) -> Dict[str, Any]:
    return joblib.load(path)