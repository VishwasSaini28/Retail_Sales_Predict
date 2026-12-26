"""Synthetic electronics retail sales (daily, per product per store) -> SQLite.
Run:  pip install numpy pandas   then   python generate_retail_data.py
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
START, END = "2021-01-01", "2026-11-30"   # complete months only
N_PRODUCTS = 150
MONTHLY_UNITS = 50_000                    # average units per month, all stores
DB = "retail_sales.db"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"                  # all CSV files
MODELS_DIR = ROOT / "models"              # all model files
rng = np.random.default_rng(SEED)

# category: (min price, max price in INR, relative popularity, subtypes)
CATEGORIES = {
    "Mobiles":     (8000, 90000, 1.2, ["Smartphone", "Feature Phone", "5G Smartphone"]),
    "Laptops":     (28000, 150000, 0.5, ["Laptop", "Gaming Laptop", "Ultrabook"]),
    "TVs":         (12000, 120000, 0.5, ["LED TV", "Smart TV", "OLED TV"]),
    "Audio":       (500, 20000, 2.0, ["Earbuds", "Headphones", "Speaker", "Soundbar"]),
    "Accessories": (150, 3000, 3.0, ["Charger", "Cable", "Power Bank", "Mouse"]),
    "Wearables":   (1500, 35000, 1.2, ["Smartwatch", "Fitness Band"]),
    "Appliances":  (3000, 60000, 0.7, ["AC", "Refrigerator", "Washing Machine", "Microwave"]),
    "Cameras":     (5000, 100000, 0.3, ["DSLR", "Action Camera", "Security Camera"]),
}
BRANDS = ["Astra", "Nexon", "Zenvo", "Orbit", "Volt", "Kairo"]   # fictional
STORES = [("S01", "Delhi", 1.25), ("S02", "Mumbai", 1.20), ("S03", "Bengaluru", 1.10),
          ("S04", "Kolkata", 0.80), ("S05", "Jaipur", 0.65)]
DIWALI = ["2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08"]

# approximate Indian street prices in 2026 (INR), by product type
PRICES = {
    "Feature Phone": (1000, 4000), "Smartphone": (9000, 35000), "5G Smartphone": (15000, 80000),
    "Laptop": (35000, 80000), "Gaming Laptop": (70000, 180000), "Ultrabook": (65000, 140000),
    "LED TV": (9000, 25000), "Smart TV": (14000, 65000), "OLED TV": (90000, 220000),
    "Earbuds": (800, 8000), "Headphones": (700, 15000), "Speaker": (800, 12000), "Soundbar": (3000, 30000),
    "Charger": (300, 2000), "Cable": (150, 800), "Power Bank": (800, 3000), "Mouse": (300, 2500),
    "Smartwatch": (1500, 30000), "Fitness Band": (1200, 6000),
    "AC": (28000, 55000), "Refrigerator": (15000, 60000), "Washing Machine": (9000, 40000),
    "Microwave": (6000, 20000),
    "DSLR": (40000, 110000), "Action Camera": (10000, 45000), "Security Camera": (1200, 6000),
}

def make_products():
    names = list(CATEGORIES)
    cats = names + list(rng.choice(names, N_PRODUCTS - len(names)))
    rows = []
    for i, c in enumerate(cats, 1):
        lo, hi, pop, subs = CATEGORIES[c]
        sub, brand = str(rng.choice(subs)), str(rng.choice(BRANDS))
        lo, hi = PRICES[sub]
        today = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        price = round(today / 1.04 ** 5, -1)       # 2021 price; rises 4% a year
        rows.append((f"P{i:03d}", f"{brand} {sub} {i:03d}", str(c), sub, brand,
                     price, pop * rng.lognormal(0, 0.5) * (price / 1000) ** -0.8))
    return pd.DataFrame(rows, columns=["product_id", "product_name", "category",
                        "subcategory", "brand", "base_price", "popularity"])

def make_calendar():
    cal = pd.DataFrame({"date": pd.date_range(START, END)})
    d = cal.date
    cal["festival"] = "None"
    cal["discount"] = 0.0
    cal["lift"] = 1.0
    def event(mask, name, discount, lift):
        cal.loc[mask, ["festival", "discount", "lift"]] = [name, discount, lift]
    event((d.dt.month == 1) & d.dt.day.between(20, 26), "Republic Day Sale", 0.10, 1.35)
    event((d.dt.month == 8) & d.dt.day.between(8, 15), "Independence Day Sale", 0.10, 1.35)
    for x in map(pd.Timestamp, DIWALI):
        event(d.between(x - pd.Timedelta(days=30), x - pd.Timedelta(days=11)), "Navratri-Dussehra", 0.12, 1.50)
        event(d.between(x - pd.Timedelta(days=10), x + pd.Timedelta(days=2)), "Diwali", 0.18, 2.00)
    event((d.dt.month == 12) & (d.dt.day >= 22), "Year End Sale", 0.12, 1.30)
    return cal

def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    products, cal = make_products(), make_calendar()
    nd, ns, np_ = len(cal), len(STORES), len(products)
    d = cal.date
    t = np.arange(nd) / 365.25
    month = d.dt.month.values

    # day-level demand: yearly growth, weekends, festivals
    day = (1.08 ** t) * np.where(d.dt.dayofweek >= 5, 1.25, 1.0) * cal.lift.values

    # category seasonality
    season = np.ones((nd, np_))
    ac = (products.subcategory == "AC").values
    season[:, ac] = np.where(np.isin(month, [4, 5, 6]), 2.5,
                             np.where(np.isin(month, [11, 12, 1]), 0.3, 1.0))[:, None]
    season[:, (products.category == "Laptops").values] *= np.where(np.isin(month, [6, 7]), 1.4, 1.0)[:, None]

    # price = base * 4% yearly inflation * (1 - discount) * small noise
    disc = np.clip(cal.discount.values[:, None, None] + rng.normal(0, 0.015, (nd, ns, np_)), 0, 0.30)
    disc[cal.discount.values == 0] = 0
    list_price = products.base_price.values[None, None, :] * (1.04 ** np.floor(t))[:, None, None]
    price = np.round(list_price * (1 - disc) * rng.normal(1, 0.01, (nd, ns, np_)), 2)

    # expected demand, with a price-elasticity effect from discounts
    store = np.array([s[2] for s in STORES])
    lam = (day[:, None, None] * store[None, :, None]
           * (products.popularity.values * season)[:, None, :]
           * (1 - disc) ** -1.5)
    months = d.dt.to_period("M").nunique()
    lam *= MONTHLY_UNITS * months / lam.sum()
    qty = rng.poisson(lam * rng.gamma(20, 1 / 20, lam.shape))   # noisy counts

    di, si, pi = [a.ravel() for a in np.indices((nd, ns, np_))]
    sales = pd.DataFrame({
        "date": d.dt.strftime("%Y-%m-%d").values[di],
        "store_id": np.array([s[0] for s in STORES])[si],
        "product_id": products.product_id.values[pi],
        "price": price.ravel(),
        "discount_pct": np.round(disc.ravel() * 100, 1),
        "quantity_sold": qty.ravel(),
    })
    sales["revenue"] = (sales.price * sales.quantity_sold).round(2)

    cal_out = pd.DataFrame({
        "date": d.dt.strftime("%Y-%m-%d"), "festival": cal.festival,
        "is_festive": (cal.festival != "None").astype(int),
        "is_weekend": (d.dt.dayofweek >= 5).astype(int)})

    with sqlite3.connect(ROOT / DB) as con:
        con.executescript("DROP VIEW IF EXISTS v_sales;")
        products.drop(columns="popularity").to_sql("products", con, if_exists="replace", index=False)
        pd.DataFrame([s[:2] for s in STORES], columns=["store_id", "store_location"]).to_sql(
            "stores", con, if_exists="replace", index=False)
        cal_out.to_sql("calendar", con, if_exists="replace", index=False)
        sales.to_sql("sales", con, if_exists="replace", index=False, chunksize=100_000)
        con.executescript("""
            CREATE INDEX idx_sales_date ON sales(date);
            CREATE INDEX idx_sales_prod ON sales(product_id, store_id, date);
            CREATE VIEW v_sales AS
            SELECT s.*, p.product_name, p.category, p.subcategory, p.brand,
                   st.store_location, c.festival, c.is_festive, c.is_weekend
            FROM sales s JOIN products p USING(product_id)
            JOIN stores st USING(store_id) JOIN calendar c USING(date);
        """)
        monthly = pd.read_sql("SELECT substr(date,1,7) m, SUM(quantity_sold) u FROM sales GROUP BY m", con)
        for name in ["products", "stores", "calendar", "sales", "v_sales"]:
            out = "retail_sales" if name == "v_sales" else name
            pd.read_sql(f"SELECT * FROM {name}", con).to_csv(DATA_DIR / f"{out}.csv", index=False)
    print(f"CSV files saved in {DATA_DIR}")
    print(f"Rows: {len(sales):,} | months: {months} | avg units/month: {monthly.u.mean():,.0f}")
    print(f"Lowest month: {monthly.u.min():,} | highest month: {monthly.u.max():,}")

if __name__ == "__main__":
    main()
