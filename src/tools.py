"""Tools the agent may call. Every call is checked, limited and logged."""
import ast
import json
import operator
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from src.config import ROOT, settings
from src.db import DataAccessError, connect
from src.logger import get_logger

log = get_logger(__name__)
MAX_ROWS = 100
TIMEOUT_S = 10
AUDIT_PATH = ROOT / "logs" / "tool_calls.jsonl"
BLOCKED = {"insert", "update", "delete", "drop", "alter", "create", "attach", "detach",
           "pragma", "replace", "vacuum", "reindex", "truncate", "load_extension"}
# Layer 4: SQLite itself refuses anything except reading
ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   sqlite3.SQLITE_RECURSIVE}


class UnsafeQueryError(ValueError):
    """The SQL was rejected before it ran."""


@dataclass(frozen=True)
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool


def audit(tool: str, tool_input: str, outcome: str) -> None:
    """One JSON line per tool call: when, which tool, what input, what happened."""
    AUDIT_PATH.parent.mkdir(exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "tool": tool, "input": tool_input, "outcome": outcome}
    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def validate_sql(sql: str) -> str:
    """Layer 1: text checks. Returns the cleaned SQL or raises UnsafeQueryError."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeQueryError("Empty query")
    if "--" in sql or "/*" in sql:
        raise UnsafeQueryError("Comments are not allowed")
    no_text = re.sub(r"'[^']*'", "''", sql)  # words inside quotes are just data
    if ";" in no_text:
        raise UnsafeQueryError("Only one statement is allowed")
    if not re.match(r"(select|with)\b", no_text, re.IGNORECASE):
        raise UnsafeQueryError("Only SELECT queries are allowed")
    bad = set(re.findall(r"[a-z_]+", no_text.lower())) & BLOCKED
    if bad:
        raise UnsafeQueryError(f"Blocked keyword: {sorted(bad)[0]}")
    return sql


def _only_reads(action, *_):
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def run_query(sql: str) -> QueryResult:
    safe = validate_sql(sql)
    with connect() as con:  # Layer 2: read-only connection
        con.set_authorizer(_only_reads)  # Layer 4
        deadline = time.monotonic() + TIMEOUT_S  # Layer 5: time limit
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 100_000)
        # Layer 3: row limit, applied by us so the model cannot skip it
        cur = con.execute(f"SELECT * FROM ({safe}) LIMIT {MAX_ROWS + 1}")
        rows = [tuple(r) for r in cur.fetchall()]
        columns = [d[0] for d in cur.description]
    return QueryResult(safe, columns, rows[:MAX_ROWS], len(rows) > MAX_ROWS)


def sql_query_tool(sql: str) -> str:
    """Tool for the agent: always returns text, so the agent can read errors and retry."""
    try:
        r = run_query(sql)
    except (UnsafeQueryError, DataAccessError) as exc:
        audit("sql_query", sql, f"error: {exc}")
        return f"ERROR: {exc}"
    audit("sql_query", sql, f"ok: {len(r.rows)} rows")
    lines = [f"SQL used: {r.sql}", " | ".join(r.columns)]
    lines += [" | ".join(str(v) for v in row) for row in r.rows]
    if r.truncated:
        lines.append(f"(truncated to {MAX_ROWS} rows)")
    return "\n".join(lines)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError("only numbers and + - * / % are allowed")


def calculator_tool(expression: str) -> str:
    """Safe maths: walks the expression tree instead of using eval()."""
    try:
        result = _eval(ast.parse(expression.strip(), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        audit("calculator", expression, f"error: {exc}")
        return f"ERROR: {exc}"
    audit("calculator", expression, f"ok: {result}")
    return str(result)


def sales_summary_tool(year: int | None = None, client: httpx.Client | None = None) -> str:
    """Calls our own /sales/summary endpoint (needs the API running)."""
    params = {"year": year} if year else {}
    headers = {"X-API-Key": settings.api_key}
    try:
        http = client or httpx.Client(timeout=15)
        r = http.get(f"{settings.api_base_url}/sales/summary", params=params, headers=headers)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        audit("sales_summary", str(year), f"error: {type(exc).__name__}")
        return f"ERROR: API call failed ({type(exc).__name__})"
    audit("sales_summary", str(year), "ok")
    return r.text