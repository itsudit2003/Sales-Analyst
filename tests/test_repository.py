import sqlite3

import pytest

from src.db import DataAccessError, connect
from src.repository import Product, Repository


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE products(product_id INTEGER PRIMARY KEY, name TEXT,"
                " category TEXT, unit_price REAL, unit_cost REAL)")
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)",
                    [(i, f"P{i}", "Cat", 100.0, 60.0) for i in range(1, 6)])
    con.commit()
    con.close()
    return path


@pytest.fixture
def repo(db):
    return Repository(Product, "products", "product_id", db)


def test_get_returns_product(repo):
    assert repo.get(1) == Product(1, "P1", "Cat", 100.0, 60.0)


def test_get_missing_returns_none(repo):
    assert repo.get(999) is None


def test_list_limit_and_offset(repo):
    assert [p.product_id for p in repo.list(limit=2, offset=2)] == [3, 4]


def test_negative_limit_is_clamped(repo):
    assert len(repo.list(limit=-1)) == 1


def test_injection_text_is_only_a_value(repo):
    assert repo.get("1 OR 1=1") is None


def test_writes_are_blocked(db):
    with pytest.raises(DataAccessError):
        with connect(db) as con:
            con.execute("DELETE FROM products")


def test_missing_database_raises(tmp_path):
    with pytest.raises(DataAccessError):
        Repository(Product, "products", "product_id", tmp_path / "nope.db").get(1)