"""Dashboard:  streamlit run app.py"""
import json
import sqlite3
from contextlib import closing
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit import config
import altair as alt
from sklearn.inspection import permutation_importance
import database
from database import query
from data_processing import DATA_DIR, MODELS_DIR
from train_model import TEST_START

# online, only the small database made by prepare_deploy.py is available
if not database.DB_PATH.exists():
    database.DB_PATH = database.ROOT / "app_data.db"
DB_PATH = database.DB_PATH

# force the light theme even if .streamlit/config.toml is missing
LIGHT = {"theme.base": "light", "theme.primaryColor": "#0F9D8A",
         "theme.backgroundColor": "#FFFFFF", "theme.secondaryBackgroundColor": "#EEF2F7",
         "theme.textColor": "#0B1F3A"}
if any(config.get_option(k) != v for k, v in LIGHT.items()):
    for key, value in LIGHT.items():
        config.set_option(key, value)
    st.rerun()

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📊", layout="wide")
NAVY, TEAL, AMBER = "#0B1F3A", "#0F9D8A", "#F59E0B"
st.markdown(f"""<style>
header[data-testid="stHeader"] {{display:none}}
.stApp {{background:#F4F6FA}}
.block-container {{padding-top:1.5rem; max-width:100%}}
.banner {{background:linear-gradient(90deg,{NAVY},{TEAL}); color:white; padding:18px 26px;
          border-radius:14px; margin-bottom:14px}}
.banner h1 {{color:white; font-size:1.8rem; margin:0; padding:0}}
.st-key-panel {{background:{NAVY}; padding:18px; border-radius:14px}}
.st-key-panel p, .st-key-panel h3 {{color:white}}
div[data-testid="stMetric"] {{background:white; padding:14px 18px; border-radius:12px;
          border-top:4px solid {TEAL}; box-shadow:0 2px 8px rgba(11,31,58,.08)}}
h2, h3, h3 span {{color:#12506B !important; font-weight:800 !important}}
.st-key-panel h3, .st-key-panel h3 span {{color:white !important}}
[data-testid="stWidgetLabel"] p {{font-size:1.15rem !important; font-weight:800 !important; color:#12506B}}
.st-key-panel [data-testid="stWidgetLabel"] p {{color:white}}
[data-testid="stMetricLabel"] p {{font-weight:700 !important; color:#12506B}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{color:{NAVY} !important}}
[data-testid="stAlertContainer"] {{background:#E6F4F1 !important; border-left:5px solid {TEAL}}}
[data-testid="stAlertContainer"] * {{color:{NAVY} !important}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def sql(text, params=()):
    return query(text, params)

@st.cache_data
def backtest(freq, test_only=True):
    df = pd.read_csv(DATA_DIR / f"{freq}_data.csv", parse_dates=["period"])
    if test_only:
        df = df[df.period >= TEST_START[freq]].copy()
    name = (MODELS_DIR / f"{freq}_best_model.txt").read_text()
    features = json.loads((MODELS_DIR / f"{freq}_features.json").read_text())
    maps = json.loads((MODELS_DIR / "category_mappings.json").read_text())
    model = joblib.load(MODELS_DIR / f"{freq}_{name}.pkl")
    df["predicted"] = np.clip(model.predict(df[features]), 0, None) * df.recent_rate * df.days
    for c in ["store_id", "product_id"]:
        df[c] = df[f"{c}_code"].map({v: k for k, v in maps[c].items()})
    return df[["period", "store_id", "product_id", "units", "predicted"]]

@st.cache_data
def importance(freq, year):
    df = pd.read_csv(DATA_DIR / f"{freq}_data.csv", parse_dates=["period"])
    df = df[df.period.dt.year == year]
    df = df.sample(min(len(df), 3000), random_state=42)
    name = (MODELS_DIR / f"{freq}_best_model.txt").read_text()
    features = json.loads((MODELS_DIR / f"{freq}_features.json").read_text())
    model = joblib.load(MODELS_DIR / f"{freq}_{name}.pkl")
    scale = df.recent_rate * df.days
    result = permutation_importance(model, df[features], df.units / scale, sample_weight=scale,
                                    scoring="neg_mean_absolute_error", n_repeats=3,
                                    random_state=42)
    top = pd.Series(result.importances_mean, index=features).nlargest(10)
    top.index = top.index.str.replace("_", " ")
    return top.rename("importance")

def compare_chart(comp):
    d = comp.reset_index().rename(columns={"units": "Actual", "predicted": "Predicted"})
    d["Predicted"] = d.Predicted.round()
    d["Difference"] = d.Predicted - d.Actual
    # hovering anywhere picks the nearest period and shows both values
    near = alt.selection_point(fields=["period"], nearest=True, on="pointerover",
                               empty=False, clear="pointerout")
    x = alt.X("period:T", title="Period")
    names = ["Actual", "Predicted"]
    lines = alt.Chart(d.melt("period", names, "Series", "Units")).mark_line(strokeWidth=3).encode(
        x=x, y="Units:Q",
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[NAVY, AMBER])),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=names,
                                                              range=[[1, 0], [6, 4]])))
    points = lines.mark_point(size=90, filled=True).encode(
        opacity=alt.value(1) if len(d) == 1 else alt.condition(near, alt.value(1), alt.value(0)))
    rule = alt.Chart(d).mark_rule(strokeWidth=2, color="gray").encode(
        x=x, opacity=alt.condition(near, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("period:T", title="Period", format="%d %b %Y"),
                 alt.Tooltip("Actual:Q", format=",.0f"),
                 alt.Tooltip("Predicted:Q", format=",.0f"),
                 alt.Tooltip("Difference:Q", format="+,.0f")]).add_params(near)
    return (lines + points + rule).properties(height=380)

products = sql("SELECT product_id, product_name, category FROM products")
stores = sql("SELECT * FROM stores")
main, side = st.columns([4, 1], gap="medium")
with side, st.container(key="panel"):
    st.subheader("Menu")
    page = st.radio("Page", ["📊 Overview", "📈 Forecast", "🛍️ Products",
                    "📉 Actual vs Predicted", "📦 Inventory", "🎛️ What-If", "💡 Explain",
                    "🗄️ Database"],
                    label_visibility="collapsed")
    st.divider()
    freq = st.selectbox("Forecast period", list(TEST_START), index=1,
                        format_func=lambda x: x.replace("_", "-").title())
    store = st.selectbox("Store", ["All"] + stores.store_location.tolist())

ids = stores.store_id if store == "All" else stores.store_id[stores.store_location == store]
ids = tuple(ids)
marks = ",".join("?" * len(ids))

fc = pd.read_csv(DATA_DIR / f"forecast_{freq}.csv", parse_dates=["period"])
fc = fc[fc.store_id.isin(ids)]
bt = backtest(freq)
bt = bt[bt.store_id.isin(ids)]

main.markdown('<div class="banner"><h1>Retail Sales Demand Forecasting</h1>'
              'Electronics sales, demand forecasts and stock insights</div>',
              unsafe_allow_html=True)
with main:
    if page == "📊 Overview":
        monthly = sql(f"""SELECT substr(date,1,7) AS month, SUM(quantity_sold) AS units,
            SUM(revenue) AS revenue FROM sales WHERE store_id IN ({marks})
            GROUP BY month ORDER BY month""", ids)
        a, b = st.columns(2)
        a.metric("Units sold", f"{monthly.units.sum():,.0f}")
        b.metric("Revenue (₹ crore)", f"{monthly.revenue.sum() / 1e7:,.0f}")
        st.subheader("Monthly units")
        st.line_chart(monthly, x="month", y="units", color=TEAL)
        st.subheader("Revenue by category")
        st.bar_chart(sql(f"""SELECT category, SUM(revenue) AS revenue FROM v_sales
            WHERE store_id IN ({marks}) GROUP BY category""", ids), x="category", y="revenue", color="category")

    elif page == "📈 Forecast":
        total = fc.groupby("period")[["predicted_units", "predicted_revenue"]].sum()
        st.subheader("Predicted demand")
        st.bar_chart(total.predicted_units, color=TEAL)
        # range from how far past forecasts of this total were from actual sales
        past = bt.groupby("period")[["units", "predicted"]].sum()
        miss = ((past.units - past.predicted).abs() / past.predicted).quantile(0.9)
        total.insert(1, "low_units", (total.predicted_units * max(1 - miss, 0)).round())
        total.insert(2, "high_units", (total.predicted_units * (1 + miss)).round())
        st.subheader(f"Forecast range (±{miss:.1%})")
        st.line_chart(total[["low_units", "predicted_units", "high_units"]],
                      color=[AMBER, TEAL, NAVY])
        st.caption(f"Based on {len(past)} past period(s). Fewer than 8 makes this a rough guide. "
                   "Periods further ahead are likely to be less certain than shown.")
        st.dataframe(total)
        st.download_button("Download forecast CSV", fc.to_csv(index=False), f"forecast_{freq}.csv")

    elif page == "🛍️ Products":
        names = dict(zip(products.product_id, products.product_name))
        pid = st.selectbox("Product", list(names), format_func=names.get)
        hist = sql(f"""SELECT substr(date,1,7) AS month, SUM(quantity_sold) AS units,
            SUM(revenue) AS revenue FROM sales WHERE product_id = ? AND store_id IN ({marks})
            GROUP BY month ORDER BY month""", (pid,) + ids)
        st.subheader("Past monthly sales")
        st.line_chart(hist, x="month", y="units", color=TEAL)
        st.subheader("Forecast")
        st.dataframe(fc[fc.product_id == pid].groupby("period")[
            ["predicted_units", "predicted_revenue"]].sum())

    elif page == "📉 Actual vs Predicted":
        st.subheader("Actual vs predicted units")
        bt = backtest(freq, test_only=False)      # all years, not only the test period
        bt = bt[bt.store_id.isin(ids)]
        dates = sorted(bt.period.unique())
        day = lambda d: f"{pd.Timestamp(d):%d %b %Y}"
        a, b = st.columns(2)
        first = a.selectbox("From period", dates, format_func=day)
        later = [d for d in dates if d >= first]
        final = b.selectbox("To period", later, index=len(later) - 1, format_func=day)
        bt = bt[bt.period.between(first, final)]
        comp = bt.groupby("period")[["units", "predicted"]].sum()
        if first < pd.Timestamp(TEST_START[freq]):
            st.warning(f"Periods before {day(TEST_START[freq])} were used to train the model, "
                       "so they look more accurate than real forecasts would.")
        st.altair_chart(compare_chart(comp), width="stretch")
        detail = (bt.units - bt.predicted).abs().sum() / bt.units.sum()
        total_error = (comp.units - comp.predicted).abs().sum() / comp.units.sum()
        a, b = st.columns(2)
        a.metric("Error per product and store", f"{detail:.1%}")
        b.metric("Error on the total shown", f"{total_error:.1%}")

    elif page == "📦 Inventory":
        level = st.slider("Safety level (z)", 0.0, 3.0, 1.65, 0.05,
                          help="1.65 aims to cover demand about 95% of the time")
        err = bt.assign(e=bt.units - bt.predicted).groupby(["store_id", "product_id"]).e.std()
        nxt = fc[fc.period == fc.period.min()].set_index(["store_id", "product_id"])
        inv = nxt[["category", "predicted_units"]].join(err.rename("error"))
        inv["safety_stock"] = np.ceil(level * inv.error.fillna(0))
        inv["suggested_stock"] = inv.predicted_units + inv.safety_stock
        inv = inv.drop(columns="error").reset_index().merge(products[["product_id", "product_name"]])
        st.caption(f"Stock needed for the period starting {fc.period.min():%d %b %Y}")
        st.dataframe(inv.sort_values("suggested_stock", ascending=False), hide_index=True)

    elif page == "🎛️ What-If":
        names = dict(zip(products.product_id, products.product_name))
        pid = st.selectbox("Product", list(names), format_func=names.get)
        period = st.selectbox("Period starting", sorted(fc.period.unique()),
                              format_func=lambda d: f"{pd.Timestamp(d):%d %b %Y}")
        rows = fc[(fc.product_id == pid) & (fc.period == period)]
        units, revenue = rows.predicted_units.sum(), rows.predicted_revenue.sum()
        if units == 0:
            st.info("No sales are forecast here. Pick a longer period or another product.")
        else:
            change = st.slider("Price change (%) - negative means a discount", -30, 20, 0)
            elasticity = st.slider("Price sensitivity", 0.0, 3.0, 1.5, 0.1,
                                   help="Higher means demand reacts more to price")
            factor = 1 + change / 100
            new_units = units * factor ** -elasticity
            new_revenue = revenue / units * factor * new_units
            a, b, c = st.columns(3)
            a.metric("Planned price (₹)", f"{revenue / units * factor:,.0f}", f"{change}%")
            b.metric("Units", f"{new_units:,.0f}", f"{new_units - units:+,.0f}")
            c.metric("Revenue (₹)", f"{new_revenue:,.0f}", f"{new_revenue - revenue:+,.0f}")
            curve = pd.DataFrame({"price_change_%": range(-30, 21, 5)})
            curve["revenue"] = revenue * (1 + curve["price_change_%"] / 100) ** (1 - elasticity)
            st.line_chart(curve, x="price_change_%", y="revenue", color=TEAL)
            st.caption("The price effect uses the sensitivity you choose. It is an assumption, "
                       "not something learned by the forecasting model.")

    elif page == "💡 Explain":
        st.subheader("What the forecasting model relies on")
        dates = pd.read_csv(DATA_DIR / f"{freq}_data.csv", usecols=["period"],
                            parse_dates=["period"]).period
        year = st.selectbox("Year", sorted(dates.dt.year.unique(), reverse=True))
        chosen = dates[dates.dt.year == year]
        kind = ("test data the model has not seen" if chosen.min() >= pd.Timestamp(TEST_START[freq])
                else "includes data the model was trained on")
        st.info(f"Time period: {freq.replace('_', '-')} data with periods starting "
                f"{chosen.min():%d %b %Y} to {chosen.max():%d %b %Y} ({kind}).")
        st.bar_chart(importance(freq, int(year)), horizontal=True, color=TEAL)
        st.caption("How much accuracy drops when each factor is shuffled, across all stores. "
                   "Longer bar means more important. It does not prove cause and effect.")

    elif page == "🗄️ Database":
        text = st.text_area("SQL query (read-only)", "SELECT * FROM forecasts LIMIT 20")
        if st.button("Run query"):
            try:
                with closing(sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)) as con:
                    st.dataframe(pd.read_sql_query(text, con))
            except Exception as e:
                st.error(f"Query failed: {e}")
