"""SQL retrieval: exact answers to questions about numbers.

Text search can find a row of a CSV file, but it cannot count, add up or
sort rows. Those questions go to a SQLite database holding the same records
as tables: products, suppliers, customers, inventory, orders, reviews.

Turning free text into SQL normally takes an LLM. This project stays without
one, so the retriever knows a fixed set of question templates instead. A
template applies when the prompt contains one of its trigger phrases and
names the entity it needs (a product for "stock", nothing for "best
sellers"); it then runs a parameterised query and renders the rows as text.
Questions outside the templates get no SQL answer. Adding a template is one
function and one entry in TEMPLATES.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ragdemo.catalog import Catalog, load_catalog
from ragdemo.core.types import Hit
from ragdemo.entities import Entity, contains_phrase, stems
from ragdemo.retrievers.base import StructuredRetriever

_FILE = "catalog.sqlite"
# An order counts as a sale unless it was cancelled or sent back.
_SOLD = "status IN ('delivered', 'shipped')"


def build_database(catalog: Catalog, path: Path) -> None:
    tables = {
        "products": [
            {k: p[k] for k in ("id", "name", "category", "collection", "price_eur")}
            for p in catalog.products
        ],
        "suppliers": [
            {k: s[k] for k in ("id", "name", "country", "city", "partner_since")}
            for s in catalog.suppliers
        ],
        "customers": catalog.customers,
        "inventory": catalog.inventory,
        "orders": catalog.orders,
        "reviews": catalog.reviews,
    }
    conn = sqlite3.connect(path)
    with conn:
        for name, rows in tables.items():
            if not rows:
                continue
            columns = list(rows[0])
            types = {
                c: "INTEGER" if all(isinstance(r[c], int) for r in rows)
                else "REAL" if all(isinstance(r[c], (int, float)) for r in rows)
                else "TEXT"
                for c in columns
            }
            conn.execute(
                f"CREATE TABLE {name} ({', '.join(f'{c} {types[c]}' for c in columns)})"
            )
            conn.executemany(
                f"INSERT INTO {name} VALUES ({', '.join('?' for _ in columns)})",
                [[r[c] for c in columns] for r in rows],
            )
    conn.close()


@dataclass
class Ask:
    """What a template gets to work with."""

    conn: sqlite3.Connection
    entities: dict[str, Entity]  # first linked entity of each type
    sql: list[str]  # every statement run, for the trace

    def rows(self, sql: str, *params) -> list[sqlite3.Row]:
        self.sql.append(" ".join(sql.split()))
        return self.conn.execute(sql, params).fetchall()

    def get(self, kind: str) -> Entity | None:
        return self.entities.get(kind)

    def where(self, column_by_type: dict[str, str]) -> tuple[str, list, str]:
        """Optional filters: (SQL fragment, parameters, words for the title)."""
        clauses, params, words = [], [], []
        for kind, column in column_by_type.items():
            entity = self.get(kind)
            if entity:
                clauses.append(f" AND {column} = ?")
                params.append(entity.id)
                words.append(entity.name)
        return "".join(clauses), params, (" (" + ", ".join(words) + ")" if words else "")


def _table(title: str, rows: list[sqlite3.Row], line: Callable[[sqlite3.Row], str]) -> str | None:
    if not rows:
        return None
    return title + "\n" + "\n".join(f"- {line(r)}" for r in rows)


# -- templates ------------------------------------------------------------


def order_status(a: Ask) -> str | None:
    rows = a.rows(
        """SELECT o.*, p.name AS product FROM orders o
           JOIN products p ON p.id = o.product_id WHERE o.order_id = ?""",
        a.get("order").id,
    )
    return _table(
        f"Order {a.get('order').id}:", rows,
        lambda r: f"{r['quantity']} x {r['product']} ({r['sku']}), EUR {r['total_eur']}, "
                  f"ordered {r['order_date']} by customer {r['customer_id']}, "
                  f"shipped to {r['country']}, status: {r['status']}",
    )


def customer_orders(a: Ask) -> str | None:
    customer = a.get("customer")
    rows = a.rows(
        """SELECT o.*, p.name AS product FROM orders o
           JOIN products p ON p.id = o.product_id
           WHERE o.customer_id = ? ORDER BY o.order_date DESC LIMIT 10""",
        customer.id,
    )
    return _table(
        f"Most recent orders of customer {customer.name} ({customer.id}):", rows,
        lambda r: f"{r['order_date']} {r['order_id']}: {r['quantity']} x {r['product']} "
                  f"({r['sku']}), EUR {r['total_eur']}, {r['status']}",
    )


def product_stock(a: Ask) -> str | None:
    product = a.get("product")
    rows = a.rows(
        """SELECT color, size, stock, warehouse, stock <= reorder_level AS low
           FROM inventory WHERE product_id = ? ORDER BY rowid""",
        product.id,
    )
    total = sum(r["stock"] for r in rows)
    return _table(
        f"Stock of {product.name} ({product.id}): {total} units in total.", rows,
        lambda r: f"{r['color']}, size {r['size']}: {r['stock']} in {r['warehouse']}"
                  + (" (at or below reorder level)" if r["low"] else ""),
    )


def low_stock(a: Ask) -> str | None:
    where, params, words = a.where({"product": "i.product_id", "category": "p.category"})
    count = a.rows(
        f"""SELECT COUNT(*) AS n FROM inventory i JOIN products p ON p.id = i.product_id
            WHERE i.stock <= i.reorder_level{where}""",
        *params,
    )[0]["n"]
    rows = a.rows(
        f"""SELECT i.sku, p.name, i.stock, i.reorder_level, i.warehouse
            FROM inventory i JOIN products p ON p.id = i.product_id
            WHERE i.stock <= i.reorder_level{where}
            ORDER BY i.stock, i.sku LIMIT 12""",
        *params,
    )
    return _table(
        f"Variants at or below their reorder level{words}: {count}. Lowest first:", rows,
        lambda r: f"{r['sku']} ({r['name']}): {r['stock']} in stock, "
                  f"reorder level {r['reorder_level']}, {r['warehouse']}",
    )


def product_sales(a: Ask) -> str | None:
    product = a.get("product")
    where, params, words = a.where({"country": "country"})
    rows = a.rows(
        f"""SELECT status, COUNT(*) AS orders, SUM(quantity) AS units, SUM(total_eur) AS revenue
            FROM orders WHERE product_id = ?{where} GROUP BY status ORDER BY orders DESC""",
        product.id, *params,
    )
    return _table(
        f"Orders for {product.name} ({product.id}){words}, by status:", rows,
        lambda r: f"{r['status']}: {r['orders']} orders, {r['units']} units, EUR {r['revenue']}",
    )


def best_sellers(a: Ask) -> str | None:
    where, params, words = a.where({"category": "p.category", "country": "o.country"})
    rows = a.rows(
        f"""SELECT p.id, p.name, SUM(o.quantity) AS units, SUM(o.total_eur) AS revenue
            FROM orders o JOIN products p ON p.id = o.product_id
            WHERE o.{_SOLD}{where}
            GROUP BY p.id ORDER BY units DESC, revenue DESC LIMIT 5""",
        *params,
    )
    return _table(
        f"Best-selling products by units sold{words}, excluding cancelled and returned orders:",
        rows,
        lambda r: f"{r['name']} ({r['id']}): {r['units']} units, EUR {r['revenue']}",
    )


def sales_summary(a: Ask) -> str | None:
    if a.get("product"):
        return None  # product_sales answers that
    where, params, words = a.where({"country": "country"})
    total = a.rows(
        f"""SELECT COUNT(*) AS orders, SUM(quantity) AS units, SUM(total_eur) AS revenue,
                   MIN(order_date) AS first, MAX(order_date) AS last
            FROM orders WHERE {_SOLD}{where}""",
        *params,
    )[0]
    if not total["orders"]:
        return None
    rows = a.rows(
        f"""SELECT country, COUNT(*) AS orders, SUM(total_eur) AS revenue
            FROM orders WHERE {_SOLD}{where} GROUP BY country ORDER BY revenue DESC""",
        *params,
    )
    return _table(
        f"Sales{words} from {total['first']} to {total['last']}, excluding cancelled and "
        f"returned orders: {total['orders']} orders, {total['units']} units, "
        f"EUR {total['revenue']}. By country:",
        rows,
        lambda r: f"{r['country']}: {r['orders']} orders, EUR {r['revenue']}",
    )


def product_rating(a: Ask) -> str | None:
    product = a.get("product")
    row = a.rows(
        """SELECT COUNT(*) AS n, ROUND(AVG(rating), 2) AS average,
                  MIN(rating) AS lowest, MAX(rating) AS highest
           FROM reviews WHERE product_id = ?""",
        product.id,
    )[0]
    if not row["n"]:
        return f"{product.name} ({product.id}) has no customer reviews."
    return (
        f"Customer ratings of {product.name} ({product.id}): average {row['average']} out of 5 "
        f"from {row['n']} reviews (lowest {row['lowest']}, highest {row['highest']})."
    )


def _rated(a: Ask, order: str, title: str) -> str | None:
    where, params, words = a.where({"category": "p.category"})
    rows = a.rows(
        f"""SELECT p.id, p.name, ROUND(AVG(r.rating), 2) AS average, COUNT(*) AS n
            FROM reviews r JOIN products p ON p.id = r.product_id
            WHERE 1 = 1{where}
            GROUP BY p.id HAVING n >= 2 ORDER BY average {order}, n DESC LIMIT 5""",
        *params,
    )
    return _table(
        f"{title} products by average rating{words}, among those with at least 2 reviews:",
        rows,
        lambda r: f"{r['name']} ({r['id']}): {r['average']} out of 5 from {r['n']} reviews",
    )


def top_rated(a: Ask) -> str | None:
    return _rated(a, "DESC", "Highest-rated")


def worst_rated(a: Ask) -> str | None:
    return _rated(a, "ASC", "Lowest-rated")


def product_price(a: Ask) -> str | None:
    rows = a.rows("SELECT name, id, price_eur FROM products WHERE id = ?", a.get("product").id)
    return f"Price of {rows[0]['name']} ({rows[0]['id']}): EUR {rows[0]['price_eur']}." if rows else None


def _priced(a: Ask, order: str, title: str) -> str | None:
    where, params, words = a.where({"category": "category", "collection": "collection"})
    rows = a.rows(
        f"""SELECT id, name, category, price_eur FROM products
            WHERE 1 = 1{where} ORDER BY price_eur {order}, id LIMIT 5""",
        *params,
    )
    return _table(
        f"{title} products{words}:", rows,
        lambda r: f"{r['name']} ({r['id']}), {r['category']}: EUR {r['price_eur']}",
    )


def cheapest(a: Ask) -> str | None:
    return _priced(a, "ASC", "Cheapest")


def most_expensive(a: Ask) -> str | None:
    return _priced(a, "DESC", "Most expensive")


@dataclass(frozen=True)
class Template:
    name: str
    run: Callable[[Ask], str | None]
    needs: str | None  # entity type that must be named in the prompt
    triggers: str  # comma-separated phrases; empty = the entity alone is enough
    reads: tuple[str, ...] = ()  # tables it reads that may be restricted

    def phrases(self) -> list[tuple[str, ...]]:
        return [tuple(stems(p)) for p in self.triggers.split(",") if p.strip()]


TEMPLATES = [
    Template("order_status", order_status, "order", "", ("orders",)),
    Template("customer_orders", customer_orders, "customer", "", ("orders", "customers")),
    Template("product_stock", product_stock, "product",
             "stock, available, availability, inventory, sold out, left, how many do you have"),
    Template("low_stock", low_stock, None,
             "low stock, low on stock, running low, run low, reorder, restock, out of stock"),
    Template("product_sales", product_sales, "product",
             "sold, sell, sells, selling, sales, revenue, orders, ordered", ("orders",)),
    Template("best_sellers", best_sellers, None,
             "best seller, bestseller, best selling, bestselling, top selling, top seller, "
             "most popular, most sold, sell best, sells best, most ordered", ("orders",)),
    Template("sales_summary", sales_summary, None,
             "revenue, total sales, sales figures, turnover, how many orders, sales in",
             ("orders",)),
    Template("product_rating", product_rating, "product",
             "rating, ratings, rated, review, reviews, stars, feedback, customers think"),
    Template("top_rated", top_rated, None,
             "best rated, top rated, highest rated, best reviewed, best reviews, best ratings"),
    Template("worst_rated", worst_rated, None,
             "worst rated, lowest rated, worst reviewed, worst reviews, worst ratings"),
    Template("product_price", product_price, "product",
             "price, cost, costs, how much, expensive, cheap"),
    Template("cheapest", cheapest, None, "cheapest, least expensive, most affordable, lowest price"),
    Template("most_expensive", most_expensive, None,
             "most expensive, priciest, highest price, costliest"),
]


class SqlRetriever(StructuredRetriever):
    name = "sql"

    def __init__(self, path: Path, settings) -> None:
        super().__init__(settings)
        # Read-only: nothing a prompt contains can change the data.
        self._conn = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._templates = [(t, t.phrases()) for t in TEMPLATES]

    @classmethod
    def create(cls, chunks, directory: Path, settings) -> "SqlRetriever":
        build_database(load_catalog(settings.data_dir), directory / _FILE)
        return cls(directory / _FILE, settings)

    @classmethod
    def load(cls, directory: Path, chunks, settings) -> "SqlRetriever":
        return cls(directory / _FILE, settings)

    def close(self) -> None:
        self._conn.close()

    def _matching(self, query: str, entities: list[Entity], exclude=()) -> list[Template]:
        words = stems(query)
        types = {e.type for e in entities}
        # "csv/orders.csv" -> table "orders". A template that reads an excluded
        # table is not available, so its SQL is never run.
        closed = {Path(file).stem for file in exclude}
        return [
            template
            for template, phrases in self._templates
            if not closed & set(template.reads)
            and (template.needs is None or template.needs in types)
            and (not phrases or any(contains_phrase(words, p) for p in phrases))
        ]

    def match(self, query: str, entities: list[Entity], exclude=()) -> str | None:
        names = [t.name for t in self._matching(query, entities, exclude)]
        return ("template " + ", ".join(names)) if names else None

    def facts(self, query: str, entities: list[Entity], exclude=()) -> list[Hit]:
        first: dict[str, Entity] = {}
        for entity in entities:
            first.setdefault(entity.type, entity)
        hits = []
        for template in self._matching(query, entities, exclude):
            ask = Ask(self._conn, first, [])
            text = template.run(ask)
            if text:
                target = first[template.needs].id if template.needs else "all"
                hits.append(self.fact(f"{template.name}/{target}", text, sql=ask.sql))
        return hits
