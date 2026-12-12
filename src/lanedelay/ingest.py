"""Download the Olist public e-commerce dataset and load it into DuckDB.

Source: Olist's own GitHub repository `olist/work-at-olist-data`
(datasets/*.csv). The files are pinned by SHA-256 so a silent upstream change
is caught instead of quietly changing every number in the README.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import duckdb

BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
FILES = {
    "orders": ("olist_orders_dataset.csv", "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf"),
    "order_items": ("olist_order_items_dataset.csv", "4f6abdbbc94036d0df4a76fa0520c072e31a40119d70f7f370fba1e2285d2bcb"),
    "sellers": ("olist_sellers_dataset.csv", "31eb9bd50d684526a78f2389413ce61841e97692de7b828fe7d956b534586312"),
    "customers": ("olist_customers_dataset.csv", "c26c17f59f3027a6a0dbeb8f1fa373c38f3323ecc84f225a8f4820e5bb288df8"),
    "products": ("olist_products_dataset.csv", "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc"),
    "payments": ("olist_order_payments_dataset.csv", "61674868ed7b872aac3dcd95bf774448a88f6426b183f21be55f75af021ffdec"),
    "reviews": ("olist_order_reviews_dataset.csv", "012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7"),
    "geolocation": ("olist_geolocation_dataset.csv", "b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6"),
}
SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path, verify: bool = True) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, (fname, digest) in FILES.items():
        dest = raw_dir / fname
        if not dest.exists():
            print(f"downloading {fname}")
            urllib.request.urlretrieve(BASE_URL + fname, dest)
        if verify and sha256(dest) != digest:
            raise ValueError(f"{fname}: checksum mismatch, upstream file changed")


def load_raw(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    """Create raw_* tables straight from the CSVs (explicit zip types keep leading zeros)."""
    for name, (fname, _) in FILES.items():
        path = (raw_dir / fname).as_posix()
        types = ""
        if name in ("sellers", "customers", "geolocation"):
            col = {"sellers": "seller_zip_code_prefix", "customers": "customer_zip_code_prefix",
                   "geolocation": "geolocation_zip_code_prefix"}[name]
            types = f", types={{'{col}': 'VARCHAR'}}"
        con.execute(f"CREATE OR REPLACE TABLE raw_{name} AS "
                    f"SELECT * FROM read_csv('{path}', header=true, auto_detect=true{types})")


def run_sql(con: duckdb.DuckDBPyConnection, sql_dir: Path = SQL_DIR) -> list[str]:
    ran = []
    for f in sorted(sql_dir.glob("*.sql")):
        con.execute(f.read_text())
        ran.append(f.name)
    return ran


def build(raw_dir: Path, db_path: Path) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    load_raw(con, raw_dir)
    run_sql(con)
    return con
