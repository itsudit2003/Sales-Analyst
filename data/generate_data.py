"""Build a dummy retail sales database (SQLite, stdlib only).  Usage: python generate_data.py"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB = Path(__file__).with_name("sales.db")
N_CUSTOMERS, N_ORDERS = 3000, 55_000
START, END = date(2024, 1, 1), date(2026, 11, 30)

SCHEMA = """
CREATE TABLE regions(region_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE customers(customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, segment TEXT NOT NULL,
  region_id INTEGER NOT NULL REFERENCES regions, signup_date TEXT NOT NULL);
CREATE TABLE products(product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
  unit_price REAL NOT NULL, unit_cost REAL NOT NULL);
CREATE TABLE orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers,
  order_date TEXT NOT NULL);
CREATE TABLE order_items(item_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders,
  product_id INTEGER NOT NULL REFERENCES products, quantity INTEGER NOT NULL,
  unit_price REAL NOT NULL, unit_cost REAL NOT NULL, discount REAL NOT NULL);
CREATE TABLE returns(return_id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL UNIQUE REFERENCES order_items,
  return_date TEXT NOT NULL, reason TEXT NOT NULL);
CREATE INDEX ix_orders_date ON orders(order_date);
CREATE INDEX ix_orders_customer ON orders(customer_id);
CREATE INDEX ix_items_order ON order_items(order_id);
CREATE INDEX ix_items_product ON order_items(product_id);
"""

CATALOG = {  # category: (price range, product types)
    "Electronics": ((800, 40000), ["Headphones", "Speaker", "Monitor", "Tablet", "Router"]),
    "Furniture": ((1500, 25000), ["Chair", "Desk", "Bookshelf", "Sofa", "Cabinet"]),
    "Office Supplies": ((50, 1500), ["Notebook", "Pen Set", "Stapler", "File Box", "Planner"]),
    "Appliances": ((1200, 30000), ["Mixer", "Kettle", "Air Purifier", "Microwave", "Heater"]),
}


def random_day(start: date, end: date) -> date:
    return start + timedelta(days=random.randint(0, (end - start).days))


def main() -> None:
    random.seed(42)  # same data on every run, so expected answers stay valid
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)

    regions = ["North", "South", "East", "West", "Central"]
    con.executemany("INSERT INTO regions VALUES (?,?)", enumerate(regions, 1))

    customers = [(i, f"Customer {i:04d}",
                  random.choices(["Consumer", "Corporate", "Small Business"], [6, 2, 2])[0],
                  random.randint(1, len(regions)), random_day(date(2022, 1, 1), START).isoformat())
                 for i in range(1, N_CUSTOMERS + 1)]
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    products = []
    for category, ((low, high), types) in CATALOG.items():
        for kind in types:
            for model in ["Basic", "Plus", "Pro"]:
                price = round(random.uniform(low, high), 2)
                cost = round(price * random.uniform(0.55, 0.85), 2)
                products.append((len(products) + 1, f"{kind} {model}", category, price, cost))
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)

    # Oct-Dec weighted higher to give a festive-season peak
    days = [START + timedelta(days=d) for d in range((END - START).days + 1)]
    weights = [1.6 if d.month >= 10 else 1.0 for d in days]
    dates = sorted(random.choices(days, weights, k=N_ORDERS))

    orders, items, returns = [], [], []
    for order_id, day in enumerate(dates, 1):
        orders.append((order_id, random.randint(1, N_CUSTOMERS), day.isoformat()))
        for pid, _, _, price, cost in random.sample(products, random.choices([1, 2, 3, 4], [35, 35, 20, 10])[0]):
            item_id = len(items) + 1
            discount = random.choices([0, 0.05, 0.10, 0.15, 0.20], [50, 20, 15, 10, 5])[0]
            items.append((item_id, order_id, pid, random.randint(1, 5), price, cost, discount))
            returned_on = day + timedelta(days=random.randint(1, 30))
            if random.random() < 0.05 and returned_on <= END:
                reason = random.choice(["Damaged", "Wrong item", "Not as described", "Changed mind"])
                returns.append((len(returns) + 1, item_id, returned_on.isoformat(), reason))

    con.executemany("INSERT INTO orders VALUES (?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?,?)", items)
    con.executemany("INSERT INTO returns VALUES (?,?,?,?)", returns)
    con.commit()
    for table in ["regions", "customers", "products", "orders", "order_items", "returns"]:
        print(f"{table:12} {con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:>8,}")
    con.close()


if __name__ == "__main__":
    main()