"""Product search: a second, smaller pipeline over the product catalog only.

The prompt is split into hard requirements (price, category, colour, ...),
which become a SQL query, and whatever is left, which is embedded and used
to rank the products that pass the query by meaning. This is usually called
self-querying retrieval. Here the split is made by rules (intent.py), not by
an LLM, in keeping with the rest of the project.
"""

from ragdemo.products.intent import Constraint, Intent, IntentParser, Sort
from ragdemo.products.search import ProductResult, ProductSearch

__all__ = ["Constraint", "Intent", "IntentParser", "ProductResult", "ProductSearch", "Sort"]
