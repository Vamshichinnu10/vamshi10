# Rainfall Prediction Agent

An AI agent that trains a model to predict whether it will rain tomorrow using tabular weather data, and provides a CLI for training, predicting, and backtesting.

## Quickstart

1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

2. Train with the included sample data

```bash
python -m rain_agent.cli train --data data/sample_weather.csv --model-out models/rain_model.joblib
```

3. Predict for a single JSON row

```bash
python -m rain_agent.cli predict --model models/rain_model.joblib --row-json '{"Date":"2024-03-01","Location":"Sydney","MinTemp":18.2,"MaxTemp":27.6,"Rainfall":0.0,"Evaporation":6.0,"Sunshine":8.0,"WindGustDir":"NE","WindGustSpeed":41,"WindDir9am":"N","WindDir3pm":"NE","WindSpeed9am":9,"WindSpeed3pm":17,"Humidity9am":62,"Humidity3pm":55,"Pressure9am":1014.2,"Pressure3pm":1011.8,"Cloud9am":3,"Cloud3pm":4,"Temp9am":22.4,"Temp3pm":26.1,"RainToday":"No"}'
```

4. Batch predict from CSV

```bash
python -m rain_agent.cli predict --model models/rain_model.joblib --csv data/sample_weather.csv
```

## Data expectations

- Target column: `RainTomorrow` with values `Yes`/`No`, 1/0, or boolean
- Common predictors: `Date`, `Location`, temperature, wind, humidity, pressure, clouds, and `RainToday`
- The agent handles missing values and categorical encodings automatically

## Notes

- The trained artifact contains the full preprocessing + model pipeline and the feature schema, making prediction robust to column order.
- This project is intended as a baseline; you can swap the model, add new features, or plug in real-time data sources easily.