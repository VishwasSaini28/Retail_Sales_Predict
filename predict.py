"""Forecast future units and revenue per store and product.
Run after train_model.py:  python predict.py
"""
import json
import sqlite3
from contextlib import closing
import joblib
import numpy as np
import pandas as pd
import generate_retail_data as gen
from data_processing import (CATEGORICAL, DATA_DIR, DB_PATH, KEYS, MODELS_DIR,
                             SETTINGS, add_features, aggregate, load_data)

HORIZON = {"weekly": 12, "monthly": 12, "half_yearly": 3, "yearly": 2}
FUTURE_END = "2027-12-31"
DIWALI_2027 = "2027-10-29"   # check against an official holiday calendar

def future_days(hist):
    """Planned calendar, discounts and prices for the dates after the data ends."""
    last = hist.date.max()
    gen.START, gen.END = last + pd.Timedelta(days=1), FUTURE_END
    gen.DIWALI = gen.DIWALI + [DIWALI_2027]
    cal = gen.make_calendar()
    cal["is_festive"] = (cal.festival != "None").astype(int)
    # latest non-festive price of each item, then 4% yearly price rise
    recent = hist[(hist.date > last - pd.Timedelta(days=90)) & (hist.festival == "None")]
    items = recent.groupby(KEYS + CATEGORICAL[2:], as_index=False).price.mean()
    fut = items.merge(cal[["date", "festival", "discount", "is_festive"]], how="cross")
    years = (fut.date - last).dt.days / 365.25
    fut["price"] = fut.price * 1.04 ** years * (1 - fut.discount.astype(float))
    fut["discount_pct"] = fut.discount.astype(float) * 100
    fut["quantity_sold"] = 0          # placeholder, replaced by predictions
    return fut.drop(columns="discount")

def forecast(all_days, last, freq):
    cfg = SETTINGS[freq]
    agg = aggregate(all_days, freq)
    ends = all_days.date.max()
    if freq == "weekly":
        period_end = agg.period + pd.Timedelta(days=6)
    else:
        months = {"monthly": 1, "half_yearly": 6, "yearly": 12}[freq]
        period_end = agg.period + pd.DateOffset(months=months, days=-1)
    is_future = (period_end > last) & (period_end <= ends)
    periods = sorted(agg.period[is_future].unique())[:HORIZON[freq]]
    agg["units"] = agg.units.astype(float)
    agg.loc[is_future, "units"] = np.nan

    name = (MODELS_DIR / f"{freq}_best_model.txt").read_text()
    model = joblib.load(MODELS_DIR / f"{freq}_{name}.pkl")
    features = json.loads((MODELS_DIR / f"{freq}_features.json").read_text())
    maps = json.loads((MODELS_DIR / "category_mappings.json").read_text())

    for p in periods:                 # each forecast feeds the next one
        feat = add_features(agg[agg.period <= p], cfg)
        now = feat[feat.period == p].copy()
        for c in CATEGORICAL:
            now[f"{c}_code"] = now[c].map(maps[c])
        pred = np.clip(model.predict(now[features]), 0, None) * now.recent_rate * now.days
        agg.loc[now.index, "units"] = pred

    out = agg[agg.period.isin(periods)][["period"] + KEYS + ["category", "units", "price"]].copy()
    out["predicted_units"] = out.units.round().astype(int)
    out["predicted_revenue"] = (out.predicted_units * out.price).round(2)
    out.insert(0, "frequency", freq)
    return out.drop(columns=["units", "price"])

def main():
    hist = load_data()
    cols = ["date", *CATEGORICAL, "price", "discount_pct", "quantity_sold", "festival", "is_festive"]
    all_days = pd.concat([hist[cols], future_days(hist)[cols]], ignore_index=True)
    results = []
    for freq in SETTINGS:
        out = forecast(all_days, hist.date.max(), freq)
        out.to_csv(DATA_DIR / f"forecast_{freq}.csv", index=False)
        results.append(out)
        print(f"{freq}: {out.period.nunique()} periods, {out.predicted_units.sum():,} units")
    table = pd.concat(results)
    table["period"] = table.period.dt.strftime("%Y-%m-%d")
    with closing(sqlite3.connect(DB_PATH)) as con, con:
        table.to_sql("forecasts", con, if_exists="replace", index=False)

if __name__ == "__main__":
    main()