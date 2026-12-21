import json
import sqlite3
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "speaktoshop.db"
PRODUCTS_JSON = DATA_DIR / "products.json"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us convert rows to dicts easily
    return conn


def init_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT,
                price REAL NOT NULL,
                color TEXT,
                sizes TEXT,         -- JSON list string e.g. '["S","M","L"]'
                in_stock INTEGER DEFAULT 1,
                description TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                items TEXT NOT NULL, -- JSON list string of cart items
                total REAL NOT NULL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        # Seed products once from products.json if the table is empty
        count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        if count == 0 and PRODUCTS_JSON.exists():
            with open(PRODUCTS_JSON, "r", encoding="utf-8") as f:
                products = json.load(f)
            for p in products:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO products
                    (id, name, category, price, color, sizes, in_stock, description)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["id"],
                        p["name"],
                        p.get("category"),
                        p["price"],
                        p.get("color"),
                        json.dumps(p.get("sizes") or []),
                        1 if p.get("in_stock", True) else 0,
                        p.get("description", ""),
                    ),
                )
        conn.commit()