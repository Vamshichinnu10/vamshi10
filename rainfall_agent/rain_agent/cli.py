from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import print

from .agents.rainfall_agent import RainfallAgent

app = typer.Typer(add_completion=False, help="Rainfall prediction agent CLI")


@app.command()
def train(
    data: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to input CSV"),
    model_out: Path = typer.Option("models/rain_model.joblib", help="Where to save the trained model artifact"),
    target_col: str = typer.Option("RainTomorrow", help="Target column name"),
    date_col: Optional[str] = typer.Option("Date", help="Date column used for time-based split"),
    model_type: str = typer.Option("logreg", help="Model type: logreg|rf|gb"),
    test_size: float = typer.Option(0.2, help="Test set fraction for evaluation"),
):
    agent = RainfallAgent()
    artifact = agent.train_from_csv(
        csv_path=str(data),
        model_out_path=str(model_out),
        target_col=target_col,
        model_type=model_type,
        test_size=test_size,
        date_col=date_col,
    )
    print({"saved": str(model_out), "metrics": artifact["metrics"]})


@app.command()
def predict(
    model: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to model artifact"),
    row_json: Optional[str] = typer.Option(None, help="Single JSON row for prediction"),
    csv: Optional[Path] = typer.Option(None, exists=True, file_okay=True, dir_okay=False, readable=True, help="CSV for batch prediction"),
    out: Optional[Path] = typer.Option(None, help="Optional output CSV path for batch prediction"),
):
    agent = RainfallAgent()
    if row_json:
        result = agent.predict_row_json(model_path=str(model), row_json=row_json)
        print(result)
        return
    if csv:
        out_df = agent.predict_csv(model_path=str(model), csv_path=str(csv), output_path=str(out) if out else None)
        print({"rows": len(out_df), "columns": list(out_df.columns)[-3:]})
        return
    raise typer.BadParameter("Provide either --row-json or --csv")


@app.command()
def backtest(
    data: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to input CSV"),
    target_col: str = typer.Option("RainTomorrow", help="Target column name"),
    date_col: str = typer.Option("Date", help="Date column name for time-based split"),
    model_type: str = typer.Option("logreg", help="Model type: logreg|rf|gb"),
    test_size: float = typer.Option(0.2, help="Holdout fraction"),
):
    agent = RainfallAgent()
    metrics = agent.backtest_holdout(
        csv_path=str(data),
        target_col=target_col,
        date_col=date_col,
        model_type=model_type,
        test_size=test_size,
    )
    print(metrics)


if __name__ == "__main__":
    app()