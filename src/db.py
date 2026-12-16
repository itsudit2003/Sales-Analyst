"""Read-only database access."""
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.config import settings


class DataAccessError(Exception):
    """Raised for any database failure."""


@contextmanager
def connect(db_path: Path = settings.db_path) -> Iterator[sqlite3.Connection]:
    con = None
    try:
        # mode=ro: writes fail, and a missing file is not silently created
        con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        yield con
    except sqlite3.Error as exc:
        raise DataAccessError(str(exc)) from exc
    finally:
        if con:
            con.close()
