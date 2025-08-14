from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


@dataclass
class ModelSchema:
    numeric_features: List[str]
    categorical_features: List[str]
    date_columns: List[str]
    target_column: str


class DateEncoder(BaseEstimator, TransformerMixin):
    """Transform datetime columns into numeric calendar features.

    For each datetime column X[col], generates:
    - col_year, col_month, col_dayofyear, col_dayofweek
    - col_weekofyear, col_is_month_start, col_is_month_end
    - col_is_quarter_start, col_is_quarter_end
    - col_is_na (indicator)
    """

    def __init__(self, date_columns: List[str]):
        self.date_columns = date_columns
        self._feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        self._feature_names = []
        for col in self.date_columns:
            self._feature_names.extend(
                [
                    f"{col}_year",
                    f"{col}_month",
                    f"{col}_dayofyear",
                    f"{col}_dayofweek",
                    f"{col}_weekofyear",
                    f"{col}_is_month_start",
                    f"{col}_is_month_end",
                    f"{col}_is_quarter_start",
                    f"{col}_is_quarter_end",
                    f"{col}_is_na",
                ]
            )
        return self

    def transform(self, X: pd.DataFrame):
        if not isinstance(X, (pd.DataFrame, pd.Series)):
            X = pd.DataFrame(X, columns=self.date_columns)
        if isinstance(X, pd.Series):
            X = X.to_frame()

        outputs = []
        for col in self.date_columns:
            s = pd.to_datetime(X[col], errors="coerce") if col in X.columns else pd.Series([pd.NaT] * len(X))
            is_na = s.isna().astype(int)
            # Fill NaTs for safe dt access
            s_filled = s.fillna(pd.Timestamp("1970-01-01"))
            features = pd.DataFrame({
                f"{col}_year": s_filled.dt.year.astype(float),
                f"{col}_month": s_filled.dt.month.astype(float),
                f"{col}_dayofyear": s_filled.dt.dayofyear.astype(float),
                f"{col}_dayofweek": s_filled.dt.dayofweek.astype(float),
                f"{col}_weekofyear": s_filled.dt.isocalendar().week.astype(int).astype(float),
                f"{col}_is_month_start": s_filled.dt.is_month_start.astype(int).astype(float),
                f"{col}_is_month_end": s_filled.dt.is_month_end.astype(int).astype(float),
                f"{col}_is_quarter_start": s_filled.dt.is_quarter_start.astype(int).astype(float),
                f"{col}_is_quarter_end": s_filled.dt.is_quarter_end.astype(int).astype(float),
                f"{col}_is_na": is_na.astype(float),
            })
            outputs.append(features)
        if not outputs:
            return np.empty((len(X), 0))
        return pd.concat(outputs, axis=1).to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.array(self._feature_names)


def infer_schema(df: pd.DataFrame, target_col: str) -> ModelSchema:
    cols = [c for c in df.columns if c != target_col]
    date_columns = [c for c in cols if np.issubdtype(df[c].dtype, np.datetime64)]
    numeric_features = [
        c for c in cols
        if c not in date_columns and (np.issubdtype(df[c].dtype, np.number))
    ]
    categorical_features = [
        c for c in cols
        if c not in date_columns and c not in numeric_features
    ]
    return ModelSchema(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        date_columns=date_columns,
        target_column=target_col,
    )


def build_pipeline_for_df(
    df: pd.DataFrame,
    target_col: str = "RainTomorrow",
    model_type: str = "logreg",
    random_state: int = 42,
) -> Tuple[Pipeline, ModelSchema]:
    schema = infer_schema(df, target_col)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    date_transformer = DateEncoder(schema.date_columns)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, schema.numeric_features),
            ("cat", categorical_transformer, schema.categorical_features),
            ("date", date_transformer, schema.date_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None, solver="lbfgs")
    elif model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=random_state,
            class_weight="balanced_subsample",
        )
    elif model_type == "gb":
        model = GradientBoostingClassifier(random_state=random_state)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    return pipeline, schema