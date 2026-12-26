"""Build weekly, monthly, half-yearly and yearly datasets per store and product.
Run after database.py:  python data_processing.py
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "retail_sales.db"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
KEYS = ["store_id", "product_id"]
CATEGORICAL = KEYS + ["category", "subcategory", "brand"]

# lags: past periods used as inputs; scale: periods averaged as the recent sales level
SETTINGS = {
    "weekly":      {"lags": [1, 2, 4, 52], "scale": 4},
    "monthly":     {"lags": [1, 2, 3, 12], "scale": 3},
    "half_yearly": {"lags": [1, 2],        "scale": 1},
    "yearly":      {"lags": [1],           "scale": 1},
}

def load_data():
    with closing(sqlite3.connect(DB_PATH)) as con:
        df = pd.read_sql_query("SELECT * FROM v_sales", con, parse_dates=["date"])
    df = df.drop_duplicates(["date"] + KEYS).dropna(subset=["price", "quantity_sold"])
    return df[(df.price > 0) & (df.quantity_sold >= 0)]

def period_bounds(dates, freq):
    if freq == "half_yearly":
        month = np.where(dates.dt.month <= 6, 1, 7)
        start = pd.to_datetime(pd.DataFrame({"year": dates.dt.year, "month": month, "day": 1}))
        start.index = dates.index
        return start, start + pd.DateOffset(months=6, days=-1)
    p = dates.dt.to_period({"weekly": "W-SUN", "monthly": "M", "yearly": "Y"}[freq])
    return p.dt.start_time, p.dt.end_time.dt.normalize()

def aggregate(df, freq):
    start, end = period_bounds(df.date, freq)
    d = df.assign(period=start, period_end=end,
                  diwali=(df.festival == "Diwali").astype(int))
    # drop incomplete periods (e.g. 2026 as a year, since data ends in November)
    d = d[(d.period >= df.date.min()) & (d.period_end <= df.date.max())]
    out = d.groupby(KEYS + ["period"], as_index=False).agg(
        units=("quantity_sold", "sum"), days=("date", "count"),
        price=("price", "mean"), discount=("discount_pct", "mean"),
        festive_days=("is_festive", "sum"), diwali_days=("diwali", "sum"),
        category=("category", "first"), subcategory=("subcategory", "first"),
        brand=("brand", "first"))
    return out

def add_features(out, cfg):
    out = out.copy()
    out["year"] = out.period.dt.year
    out["month"] = out.period.dt.month
    out["week_of_year"] = out.period.dt.isocalendar().week.astype(int)

    rate = out.units / out.days                      # units per day
    groups = [out[k] for k in KEYS]
    past = rate.groupby(groups).shift(1)
    out["recent_rate"] = (past.groupby(groups).rolling(cfg["scale"]).mean()
                          .droplevel([0, 1])).clip(lower=0.05)
    for lag in cfg["lags"]:
        out[f"lag_{lag}_ratio"] = rate.groupby(groups).shift(lag) / out.recent_rate
    for col in ["price", "discount", "festive_days", "diwali_days"]:
        out[f"{col}_change"] = out[col] - out.groupby(KEYS)[col].shift(1)
    return out

def build(df, freq, cfg):
    return add_features(aggregate(df, freq), cfg).dropna().reset_index(drop=True)

def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_data()
    mappings = {c: {v: i for i, v in enumerate(sorted(df[c].unique()))} for c in CATEGORICAL}
    (MODELS_DIR / "category_mappings.json").write_text(json.dumps(mappings, indent=2))
    for freq, cfg in SETTINGS.items():
        out = build(df, freq, cfg)
        for c in CATEGORICAL:
            out[f"{c}_code"] = out[c].map(mappings[c])
        out.drop(columns=CATEGORICAL).to_csv(DATA_DIR / f"{freq}_data.csv", index=False)
        print(f"{freq}: {len(out):,} rows")

if __name__ == "__main__":
    main()