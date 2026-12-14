"""Entity linking: find the catalog things a prompt talks about.

No model is involved. The linker holds a dictionary of every known id and
name and looks for them in the prompt:

* ids ("TS-1042", "SUP-03", "ORD-10001", a full SKU) are matched exactly;
* products and suppliers are matched by name, tolerating partial names
  ("the Stormline shell" -> Stormline Rain Shell). Two words of the name are
  enough; one word is enough only if it is the model name and nothing else in
  the catalog uses it ("Tundra");
* materials, categories, collections, countries and certifications are
  matched as whole phrases.

Words are stemmed first, so "jackets" matches the category "Jackets".
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import snowballstemmer

from ragdemo.catalog import Catalog, load_catalog

_WORD = re.compile(r"[^\W_]+")
_CODE = re.compile(r"\b([A-Za-z]{1,3}-\d{1,6})(?:-[A-Za-z0-9]+)*\b")
_STEMMER = snowballstemmer.stemmer("english")
_IGNORED_NAME_WORDS = {"co", "the", "and"}

# Entity types that name one specific thing, as opposed to a group of things.
SPECIFIC = {"product", "supplier", "customer", "order"}


@dataclass(frozen=True)
class Entity:
    type: str  # product, supplier, material, category, collection, country, ...
    id: str  # catalog id, or the name itself for types without ids
    name: str

    @property
    def key(self) -> str:
        return f"{self.type}:{self.id}"


def stems(text: str) -> list[str]:
    """Lowercased, stemmed words. Unlike the BM25 tokenizer, stopwords are kept."""
    return [w if any(c.isdigit() for c in w) else _STEMMER.stemWord(w)
            for w in _WORD.findall(text.lower())]


def contains_phrase(words: list[str], phrase: tuple[str, ...]) -> bool:
    n = len(phrase)
    return any(tuple(words[i : i + n]) == phrase for i in range(len(words) - n + 1))


class EntityLinker:
    def __init__(self, catalog: Catalog) -> None:
        self._by_code: dict[str, Entity] = {}
        self._named: list[tuple[Entity, frozenset[str]]] = []
        self._phrases: list[tuple[tuple[str, ...], Entity]] = []

        for p in catalog.products:
            self._add_named(Entity("product", p["id"], p["name"]))
        for s in catalog.suppliers:
            self._add_named(Entity("supplier", s["id"], s["name"]))
        for c in catalog.customers:
            entity = Entity("customer", c["customer_id"], c["name"])
            self._by_code[entity.id.upper()] = entity
            self._phrases.append((tuple(stems(entity.name)), entity))
        for o in catalog.orders:
            self._by_code[o["order_id"].upper()] = Entity("order", o["order_id"], o["order_id"])

        materials = {m["name"] for p in catalog.products for m in p["materials"]}
        materials |= {m for s in catalog.suppliers for m in s["specialties"]}
        groups = {
            "material": materials,
            "category": {p["category"] for p in catalog.products},
            "collection": {p["collection"] for p in catalog.products},
            "certification": {c for s in catalog.suppliers for c in s["certifications"]},
            "country": {s["country"] for s in catalog.suppliers}
            | {c["country"] for c in catalog.customers}
            | {o["country"] for o in catalog.orders},
        }
        for kind, names in groups.items():
            for name in sorted(names):
                self._phrases.append((tuple(stems(name)), Entity(kind, name, name)))

        # "merino" for "merino wool", "cotton" for "organic cotton": a single word
        # stands for a material when no other material shares it.
        counts = Counter(w for name in materials for w in set(stems(name)))
        for name in sorted(materials):
            for word in stems(name):
                if len(stems(name)) > 1 and counts[word] == 1:
                    self._phrases.append(((word,), Entity("material", name, name)))

        # A model name is the first word of a product or supplier name, when no
        # other name and no phrase above uses that word.
        used = Counter(w for _, words in self._named for w in words)
        used.update(w for phrase, _ in self._phrases for w in set(phrase))
        self._model_names = {
            stems(entity.name)[0]: entity
            for entity, _ in self._named
            if used[stems(entity.name)[0]] == 1
        }

    def _add_named(self, entity: Entity) -> None:
        self._by_code[entity.id.upper()] = entity
        words = frozenset(stems(entity.name)) - _IGNORED_NAME_WORDS
        self._named.append((entity, words))

    def link(self, text: str) -> list[Entity]:
        found: dict[str, Entity] = {}

        for match in _CODE.finditer(text):
            # A SKU such as TS-1042-WHI-XS starts with its product id.
            entity = self._by_code.get(match.group(0).upper()) or self._by_code.get(
                match.group(1).upper()
            )
            if entity:
                found[entity.key] = entity

        words = stems(text)
        present = set(words)

        matched = [(e, name & present) for e, name in self._named]
        for entity, hit in matched:
            if len(hit) >= 2:
                # Skip when another name of the same type explains at least the
                # same words: "Fjord merino socks" is the socks, not the base layer.
                rivals = (
                    other_hit for other, other_hit in matched
                    if other is not entity and other.type == entity.type
                )
                if not any(hit <= rival for rival in rivals):
                    found[entity.key] = entity
        for word in present:
            entity = self._model_names.get(word)
            if entity:
                found.setdefault(entity.key, entity)

        # Words that belong to a name found above are not also read as a group:
        # "Minho Linen Shirt" is a product, not a question about linen or shirts.
        taken = {w for e, name in self._named if e.key in found for w in name}
        for phrase, entity in self._phrases:
            if contains_phrase(words, phrase) and not set(phrase) <= taken:
                found.setdefault(entity.key, entity)

        return list(found.values())


@lru_cache(maxsize=8)
def _linker(data_dir: str) -> EntityLinker:
    return EntityLinker(load_catalog(data_dir))


def linker_for(data_dir: str | Path) -> EntityLinker:
    """One shared linker per data directory."""
    return _linker(str(Path(data_dir).resolve()))
