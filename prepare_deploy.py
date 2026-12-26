"""Make a small database and stage the files the online app needs.
Run in your project folder after predict.py:  python prepare_deploy.py
"""
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL, SMALL = ROOT / "retail_sales.db", ROOT / "app_data.db"
PERIODS = ["weekly", "monthly", "half_yearly", "yearly"]

SMALL.unlink(missing_ok=True)
with closing(sqlite3.connect(SMALL)) as con:
    con.execute("ATTACH DATABASE ? AS full", (str(FULL),))
    con.executescript("""
        CREATE TABLE products AS SELECT * FROM full.products;
        CREATE TABLE stores AS SELECT * FROM full.stores;
        CREATE TABLE forecasts AS SELECT * FROM full.forecasts;
        -- monthly totals are all the dashboard charts need
        CREATE TABLE sales AS
            SELECT substr(date,1,7) || '-01' AS date, store_id, product_id,
                   SUM(quantity_sold) AS quantity_sold, ROUND(SUM(revenue),2) AS revenue
            FROM full.sales GROUP BY 1, 2, 3;
        CREATE VIEW v_sales AS
            SELECT s.*, p.product_name, p.category FROM sales s JOIN products p USING (product_id);
    """)

files = [SMALL, ROOT / "models" / "category_mappings.json"]
for f in PERIODS:
    best = (ROOT / "models" / f"{f}_best_model.txt").read_text().strip()
    files += [ROOT / "data" / f"{f}_data.csv", ROOT / "data" / f"forecast_{f}.csv",
              ROOT / "models" / f"{f}_best_model.txt", ROOT / "models" / f"{f}_features.json",
              ROOT / "models" / f"{f}_{best}.pkl"]
for path in files:
    print(f"{path.stat().st_size / 1e6:7.1f} MB  {path.relative_to(ROOT)}")
subprocess.run(["git", "add", "-f", *map(str, files)], cwd=ROOT, check=True)
print("Files staged. Now commit and push.")