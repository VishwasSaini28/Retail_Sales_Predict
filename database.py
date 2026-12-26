"""Load data/*.csv into retail_sales.db and query it with SQL.
Run generate_retail_data.py first, then:  python database.py
"""
import sqlite3
from contextlib import closing
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "retail_sales.db"

SCHEMA = """
DROP VIEW IF EXISTS v_sales;
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS stores;
DROP TABLE IF EXISTS calendar;

CREATE TABLE products (
    product_id TEXT PRIMARY KEY, product_name TEXT NOT NULL, category TEXT NOT NULL,
    subcategory TEXT, brand TEXT, base_price REAL CHECK (base_price > 0));
CREATE TABLE stores (store_id TEXT PRIMARY KEY, store_location TEXT NOT NULL);
CREATE TABLE calendar (
    date TEXT PRIMARY KEY, festival TEXT, is_festive INTEGER, is_weekend INTEGER);
CREATE TABLE sales (
    date TEXT NOT NULL REFERENCES calendar(date),
    store_id TEXT NOT NULL REFERENCES stores(store_id),
    product_id TEXT NOT NULL REFERENCES products(product_id),
    price REAL NOT NULL, discount_pct REAL,
    quantity_sold INTEGER NOT NULL CHECK (quantity_sold >= 0),
    revenue REAL,
    PRIMARY KEY (date, store_id, product_id));
"""

EXTRAS = """
CREATE INDEX idx_sales_product ON sales(product_id, store_id, date);
CREATE VIEW v_sales AS
SELECT s.*, p.product_name, p.category, p.subcategory, p.brand,
       st.store_location, c.festival, c.is_festive, c.is_weekend
FROM sales s JOIN products p USING (product_id)
JOIN stores st USING (store_id) JOIN calendar c USING (date);
"""

QUERIES = {
    "monthly_sales": """
        SELECT substr(date,1,7) AS month, SUM(quantity_sold) AS units,
               ROUND(SUM(revenue),2) AS revenue
        FROM sales GROUP BY month ORDER BY month""",
    "category_sales": """
        SELECT category, SUM(quantity_sold) AS units, ROUND(SUM(revenue),2) AS revenue
        FROM v_sales GROUP BY category ORDER BY revenue DESC""",
    "top_products": """
        SELECT product_id, product_name, SUM(quantity_sold) AS units
        FROM v_sales GROUP BY product_id, product_name ORDER BY units DESC LIMIT 10""",
    "store_sales": """
        SELECT store_location, SUM(quantity_sold) AS units, ROUND(SUM(revenue),2) AS revenue
        FROM v_sales GROUP BY store_location ORDER BY revenue DESC""",
    "festival_impact": """
        SELECT festival, ROUND(AVG(discount_pct),1) AS avg_discount,
               ROUND(SUM(quantity_sold)*1.0/COUNT(DISTINCT date)) AS units_per_day
        FROM v_sales GROUP BY festival ORDER BY units_per_day DESC""",
}

def build_database():
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.executescript(SCHEMA)
        with con:
            for table in ["products", "stores", "calendar", "sales"]:
                for chunk in pd.read_csv(DATA_DIR / f"{table}.csv", chunksize=100_000,
                                         keep_default_na=False):
                    chunk.to_sql(table, con, if_exists="append", index=False)
        con.executescript(EXTRAS)

def query(sql, params=None):
    """Run any SQL query and return a DataFrame. Use ? placeholders for values."""
    with closing(sqlite3.connect(DB_PATH)) as con:
        return pd.read_sql_query(sql, con, params=params)

def product_history(product_id, store_id):
    return query("""SELECT date, price, quantity_sold, festival FROM v_sales
                    WHERE product_id = ? AND store_id = ? ORDER BY date""",
                 (product_id, store_id))

if __name__ == "__main__":
    build_database()
    for name, sql in QUERIES.items():
        result = query(sql)
        result.to_csv(DATA_DIR / f"report_{name}.csv", index=False)
        print(f"\n--- {name} ---\n{result.head(6).to_string(index=False)}")
    print(f"\nHistory for P001 at S01:\n{product_history('P001', 'S01').tail()}")