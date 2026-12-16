"""Generic repository: one class per table, shared logic."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Generic, TypeVar

from src.config import settings
from src.db import DataAccessError, connect
from src.logger import get_logger

log = get_logger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class Customer:
    customer_id: int
    name: str
    segment: str
    region_id: int
    signup_date: str


@dataclass(frozen=True)
class Product:
    product_id: int
    name: str
    category: str
    unit_price: float
    unit_cost: float


@dataclass(frozen=True)
class Region:
    region_id: int
    name: str


@dataclass(frozen=True)
class Order:
    order_id: int
    customer_id: int
    order_date: str


@dataclass(frozen=True)
class OrderItem:
    item_id: int
    order_id: int
    product_id: int
    quantity: int
    unit_price: float
    unit_cost: float
    discount: float


@dataclass(frozen=True)
class Return:
    return_id: int
    item_id: int
    return_date: str
    reason: str


class Repository(Generic[T]):
    def __init__(self, model: type[T], table: str, key: str, db_path: Path = settings.db_path):
        # table and key come from our code only, never from user input
        self.model, self.table, self.key, self.db_path = model, table, key, db_path
        self.columns = ", ".join(f.name for f in fields(model))

    def _query(self, sql: str, params: tuple) -> list[T]:
        try:
            with connect(self.db_path) as con:
                return [self.model(**dict(row)) for row in con.execute(sql, params)]
        except DataAccessError:
            log.exception("Query failed on %s", self.table)
            raise

    def get(self, item_id: int) -> T | None:
        rows = self._query(f"SELECT {self.columns} FROM {self.table} WHERE {self.key} = ?", (item_id,))
        return rows[0] if rows else None

    def list(self, limit: int = 100, offset: int = 0) -> list[T]:
        limit = max(1, min(limit, 1000))  # hard row cap
        sql = f"SELECT {self.columns} FROM {self.table} ORDER BY {self.key} LIMIT ? OFFSET ?"
        return self._query(sql, (limit, max(0, offset)))

    def find_by(self, column: str, value, limit: int = 100) -> list[T]:
        """All rows where column = value. The column name is checked against the model, the value is a ? parameter."""
        if column not in {f.name for f in fields(self.model)}:
            raise ValueError(f"Unknown column: {column}")
        sql = f"SELECT {self.columns} FROM {self.table} WHERE {column} = ? ORDER BY {self.key} LIMIT ?"
        return self._query(sql, (value, max(1, min(limit, 1000))))

    def count(self) -> int:
        try:
            with connect(self.db_path) as con:
                return con.execute(f"SELECT COUNT(*) FROM {self.table}").fetchone()[0]
        except DataAccessError:
            log.exception("Count failed on %s", self.table)
            raise


customers = Repository(Customer, "customers", "customer_id")
products = Repository(Product, "products", "product_id")
regions = Repository(Region, "regions", "region_id")
orders = Repository(Order, "orders", "order_id")
order_items = Repository(OrderItem, "order_items", "item_id")
returns = Repository(Return, "returns", "return_id")