"""Train and compare models for each forecast period.
Run after data_processing.py:  python train_model.py
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
# first date of the test set for each period
TEST_START = {"weekly": "2026-01-01", "monthly": "2026-01-01",
              "half_yearly": "2025-07-01", "yearly": "2025-01-01"}

def make_models():
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=60, max_depth=12, min_samples_leaf=10, max_features=0.7,
            max_samples=0.6, n_jobs=-1, random_state=42),
        "xgboost": XGBRegressor(
            n_estimators=300, learning_rate=0.03, max_depth=5, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=10, n_jobs=-1, random_state=42),
    }

def evaluate(actual, pred):
    wape = 100 * np.abs(actual - pred).sum() / actual.sum()
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "R2": r2_score(actual, pred), "WAPE_%": wape, "accuracy_%": 100 - wape}

def main():
    MODELS_DIR.mkdir(exist_ok=True)
    rows = []
    for freq, split in TEST_START.items():
        df = pd.read_csv(DATA_DIR / f"{freq}_data.csv", parse_dates=["period"])
        features = [c for c in df.columns if c not in ("period", "units")]
        # Predict the change from the recent level, so growth carries forward
        scale = df.recent_rate * df.days
        target = df.units / scale
        train, test = df.period < split, df.period >= split
        actual = df.units[test]
        (MODELS_DIR / f"{freq}_features.json").write_text(json.dumps(features))

        scores = {"baseline_recent_average": evaluate(actual, scale[test])}
        for name, model in make_models().items():
            model.fit(df.loc[train, features], target[train], sample_weight=scale[train])
            pred = np.clip(model.predict(df.loc[test, features]), 0, None) * scale[test]
            scores[name] = evaluate(actual, pred)
            joblib.dump(model, MODELS_DIR / f"{freq}_{name}.pkl", compress=3)
        best = min((n for n in scores if not n.startswith("baseline")),
                   key=lambda n: scores[n]["RMSE"])
        (MODELS_DIR / f"{freq}_best_model.txt").write_text(best)
        rows += [{"period": freq, "model": n, **s} for n, s in scores.items()]

    table = pd.DataFrame(rows).round(3)
    table.to_csv(DATA_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

if __name__ == "__main__":
    main()
