from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

from ..features.pipeline import build_pipeline_for_df, ModelSchema


YES_NO_MAP = {"Yes": 1, "No": 0, "Y": 1, "N": 0, True: 1, False: 0}


def _normalize_target(y: pd.Series) -> pd.Series:
    if y.dtype == bool:
        return y.astype(int)
    if y.dtype.kind in {"i", "u", "f"}:
        return y.astype(float)
    return y.map(YES_NO_MAP).astype("float")


def _split_train_test(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    random_state: int,
    date_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if date_col and date_col in df.columns:
        df_sorted = df.sort_values(date_col)
        split_idx = int((1 - test_size) * len(df_sorted))
        train_df = df_sorted.iloc[:split_idx]
        test_df = df_sorted.iloc[split_idx:]
        return train_df, test_df
    else:
        stratify = df[target_col] if df[target_col].nunique() > 1 else None
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=stratify
        )
        return train_df, test_df


def train_model_from_df(
    df: pd.DataFrame,
    target_col: str = "RainTomorrow",
    model_type: str = "logreg",
    test_size: float = 0.2,
    random_state: int = 42,
    date_col: Optional[str] = "Date",
) -> Dict[str, Any]:
    df = df.copy()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data")

    # Normalize target and drop rows with missing target
    df[target_col] = _normalize_target(df[target_col])
    df = df[~df[target_col].isna()]

    # Ensure date column parsed
    if date_col and date_col in df.columns and not np.issubdtype(df[date_col].dtype, np.datetime64):
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Split
    train_df, test_df = _split_train_test(
        df=df, target_col=target_col, test_size=test_size, random_state=random_state, date_col=date_col
    )

    # Build pipeline from train data schema
    pipeline, schema = build_pipeline_for_df(train_df, target_col=target_col, model_type=model_type, random_state=random_state)

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    try:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    except Exception:
        # Some models may not implement predict_proba
        y_proba = None

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    if y_proba is not None and len(np.unique(y_test)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            pass
        try:
            metrics["brier_score_loss"] = float(brier_score_loss(y_test, y_proba))
        except Exception:
            pass
        try:
            metrics["log_loss"] = float(log_loss(y_test, np.vstack([1 - y_proba, y_proba]).T))
        except Exception:
            pass

    artifact: Dict[str, Any] = {
        "pipeline": pipeline,
        "schema": schema,
        "schema_dict": asdict(schema),
        "metrics": metrics,
        "target_col": target_col,
        "date_col": date_col,
        "model_type": model_type,
        "class_distribution": {
            "train": {"neg": int((y_train == 0).sum()), "pos": int((y_train == 1).sum())},
            "test": {"neg": int((y_test == 0).sum()), "pos": int((y_test == 1).sum())},
        },
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }

    return artifact