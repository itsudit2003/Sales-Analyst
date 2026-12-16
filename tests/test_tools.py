import json

import httpx
import pytest

from src import tools
from src.tools import UnsafeQueryError, calculator_tool, run_query, sql_query_tool, validate_sql


@pytest.fixture(autouse=True)
def audit_file(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "audit.jsonl"
    monkeypatch.setattr(tools, "AUDIT_PATH", path)
    return path


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders", "DELETE FROM orders", "SELECT 1; DROP TABLE orders",
    "UPDATE products SET unit_price = 0", "PRAGMA table_info(orders)", "",
    "SELECT * FROM orders -- hidden", "SELECT /* x */ 1",
    "ATTACH DATABASE 'x.db' AS x", "INSERT INTO regions VALUES (9, 'X')",
])
def test_dangerous_sql_is_blocked(sql):
    with pytest.raises(UnsafeQueryError):
        validate_sql(sql)


def test_keyword_inside_text_is_fine():
    assert validate_sql("SELECT * FROM products WHERE name = 'drop zone';")


def test_row_limit_is_enforced():
    r = run_query("SELECT * FROM order_items")
    assert len(r.rows) == tools.MAX_ROWS and r.truncated


def test_cte_query_works():
    r = run_query("WITH t AS (SELECT region_id FROM regions) SELECT COUNT(*) FROM t")
    assert r.rows == [(5,)]


def test_authorizer_is_the_last_defence():
    # bypasses validate_sql on purpose: SQLite itself must still refuse the write
    with pytest.raises(Exception):
        with tools.connect() as con:
            con.set_authorizer(tools._only_reads)
            con.execute("CREATE TABLE x(a)")


def test_every_call_is_logged(audit_file):
    sql_query_tool("SELECT COUNT(*) FROM orders")
    sql_query_tool("DROP TABLE orders")
    lines = [json.loads(l) for l in audit_file.read_text().splitlines()]
    assert [l["outcome"][:2] for l in lines] == ["ok", "er"]


def test_sql_tool_shows_sql_used():
    assert "SQL used: SELECT COUNT(*) FROM orders" in sql_query_tool("SELECT COUNT(*) FROM orders;")


def test_calculator():
    assert calculator_tool("2 + 3 * 4") == "14"
    assert calculator_tool("__import__('os').system('dir')").startswith("ERROR")
    assert calculator_tool("1/0").startswith("ERROR")


def test_api_tool_failure_is_text():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    assert tools.sales_summary_tool(2025, client).startswith("ERROR")