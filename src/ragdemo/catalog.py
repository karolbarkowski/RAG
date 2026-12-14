"""The structured view of the sample data, read straight from the raw files.

Text search treats every file as prose. The knowledge graph and the SQL
database need the actual records, with their fields and the links between
them, so they read the JSON and CSV files directly instead of going through
loaders and chunkers.

This module (with graph.py and sql.py) is the part of the project that knows
the Fernhill schema. Pointing the demo at different data means rewriting
these, which is true of any knowledge graph or text-to-SQL layer.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Catalog:
    products: list[dict]
    suppliers: list[dict]
    customers: list[dict]
    inventory: list[dict]
    orders: list[dict]
    reviews: list[dict]


def _json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: _typed(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _typed(value: str) -> int | float | str:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


@lru_cache(maxsize=8)
def _load(data_dir: str) -> Catalog:
    root = Path(data_dir)
    return Catalog(
        products=_json(root / "json" / "products.json"),
        suppliers=_json(root / "json" / "suppliers.json"),
        customers=_csv(root / "csv" / "customers.csv"),
        inventory=_csv(root / "csv" / "inventory.csv"),
        orders=_csv(root / "csv" / "orders.csv"),
        reviews=_csv(root / "csv" / "reviews.csv"),
    )


def load_catalog(data_dir: str | Path) -> Catalog:
    return _load(str(Path(data_dir).resolve()))
