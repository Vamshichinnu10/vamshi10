from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..data_sources.local_csv import load_weather_csv
from ..models.trainer import train_model_from_df
from ..models.artifacts import save_model_artifact, load_model_artifact
from ..utils.logger import get_logger


class RainfallAgent:
    def __init__(self, random_state: int = 42):
        self.logger = get_logger(self.__class__.__name__)
        self.random_state = random_state

    # Training
    def train_from_csv(
        self,
        csv_path: str,
        model_out_path: str,
        target_col: str = "RainTomorrow",
        model_type: str = "logreg",
        test_size: float = 0.2,
        date_col: Optional[str] = "Date",
    ) -> Dict[str, Any]:
        self.logger.info(f"Loading data from {csv_path}")
        df = load_weather_csv(csv_path)
        self.logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

        artifact = train_model_from_df(
            df=df,
            target_col=target_col,
            model_type=model_type,
            test_size=test_size,
            random_state=self.random_state,
            date_col=date_col,
        )

        self.logger.info(f"Metrics: {artifact['metrics']}")
        save_model_artifact(artifact, model_out_path)
        self.logger.info(f"Saved model artifact to {model_out_path}")
        return artifact

    # Prediction helpers
    def _ensure_dataframe_columns(self, df: pd.DataFrame, expected_cols: List[str]) -> pd.DataFrame:
        missing = [c for c in expected_cols if c not in df.columns]
        for col in missing:
            df[col] = np.nan
        return df

    def predict_row_json(self, model_path: str, row_json: str) -> Dict[str, Any]:
        artifact = load_model_artifact(model_path)
        pipeline = artifact["pipeline"]
        schema_dict = artifact["schema_dict"]
        feature_cols = [
            *schema_dict["numeric_features"],
            *schema_dict["categorical_features"],
            *schema_dict["date_columns"],
        ]

        data = json.loads(row_json)
        df = pd.DataFrame([data])
        df = self._ensure_dataframe_columns(df, feature_cols)

        try:
            proba = float(pipeline.predict_proba(df)[:, 1][0])
        except Exception:
            # Fallback: decision function to pseudo-proba via logistic
            pred = pipeline.predict(df)[0]
            proba = float(pred)

        pred_label = int(proba >= 0.5)
        result = {"rain_tomorrow_proba": proba, "rain_tomorrow_pred": pred_label}
        self.logger.info(f"Prediction: {result}")
        return result

    def predict_csv(self, model_path: str, csv_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
        artifact = load_model_artifact(model_path)
        pipeline = artifact["pipeline"]
        schema_dict = artifact["schema_dict"]
        target_col = artifact["target_col"]
        feature_cols = [
            *schema_dict["numeric_features"],
            *schema_dict["categorical_features"],
            *schema_dict["date_columns"],
        ]

        df = load_weather_csv(csv_path)
        X = df.drop(columns=[c for c in [target_col] if c in df.columns])
        X = self._ensure_dataframe_columns(X, feature_cols)

        try:
            proba = pipeline.predict_proba(X)[:, 1]
        except Exception:
            proba = pipeline.predict(X)

        pred = (proba >= 0.5).astype(int)
        out_df = df.copy()
        out_df["RainTomorrow_proba"] = proba
        out_df["RainTomorrow_pred"] = pred

        if output_path:
            out_df.to_csv(output_path, index=False)
            self.logger.info(f"Wrote predictions to {output_path}")

        return out_df

    def backtest_holdout(self, csv_path: str, target_col: str = "RainTomorrow", date_col: str = "Date", model_type: str = "logreg", test_size: float = 0.2) -> Dict[str, Any]:
        df = load_weather_csv(csv_path)
        artifact = train_model_from_df(
            df=df,
            target_col=target_col,
            model_type=model_type,
            test_size=test_size,
            random_state=self.random_state,
            date_col=date_col,
        )
        return artifact["metrics"]