from __future__ import annotations

from typing import Optional

import pandas as pd


YES_NO_MAP = {"Yes": 1, "No": 0, "Y": 1, "N": 0, True: 1, False: 0}


def _normalize_yes_no(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    if series.dtype.kind in {"i", "u", "f"}:
        return series
    return series.map(YES_NO_MAP).astype("float").astype("Int64").astype("float")


def load_weather_csv(csv_path: str) -> pd.DataFrame:
    """Load a weather CSV and normalize target/predictor types.

    - Parses `Date` to datetime if present
    - Normalizes `RainToday` and `RainTomorrow` to numeric 0/1 where present
    """
    df = pd.read_csv(csv_path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in ["RainToday", "RainTomorrow"]:
        if col in df.columns:
            df[col] = _normalize_yes_no(df[col])

    return df