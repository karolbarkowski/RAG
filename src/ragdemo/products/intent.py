"""Reading a shopping prompt: hard requirements on one side, meaning on the other.

"a warm navy jacket under €150 for a rainy hike" holds two kinds of request.
"navy", "jacket" and "under €150" are requirements a product either meets or
does not: they belong in a SQL WHERE clause. "for a rainy hike" is not a
field of any record; it is a matter of meaning, and goes to vector search.

Production systems usually ask an LLM to make this split ("self-querying").
This module does it with rules, so every decision can be shown and traced:

* the vocabulary comes from the catalog itself (its categories, colours,
  materials, collections, fits and seasons), plus hand-written synonyms for
  the words shoppers use instead ("blue" for navy, sky, indigo, ...);
* prices and sizes are read with regular expressions;
* vague words ("cheap", "warm") are turned into a threshold, and marked as
  vague, because that threshold is a guess;
* "not", "no" and "without" just before a value turn it into an exclusion.

Rules are tried in a fixed order and a word used by one rule is not available
to the next, so "light blue" is a colour and never "light" plus "blue".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable

from ragdemo.catalog import Catalog
from ragdemo.retrievers.tokenizer import STOPWORDS

# -- what the parser produces -------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    """One requirement read from the prompt."""

    field: str  # category, collection, colour, material, price, warmth, ...
    op: str  # in, not in, <, <=, >, >=, between, =
    value: tuple  # the values compared with: ("Jackets",), (150,), (40, 60), (True,)
    start: int  # where in the prompt the words are
    end: int
    words: str  # the words themselves
    rule: str  # how the words were read, for the explanation
    keep: bool = False  # the words also stay in the text for vector search
    vague: bool = False  # the threshold is a guess made for a vague word

    @property
    def label(self) -> str:
        return describe(self)


@dataclass(frozen=True)
class Sort:
    """A superlative such as "cheapest": it decides the order, not the set."""

    field: str  # price_eur or warmth
    descending: bool
    start: int
    end: int
    words: str
    rule: str


@dataclass
class Intent:
    prompt: str
    constraints: list[Constraint]
    sort: Sort | None
    semantic: str  # the text left for vector search ("" = nothing left)
    words: list[tuple[str, bool]] = field(default_factory=list)  # (word, kept) of the remainder


# -- labels -------------------------------------------------------------------

FIELD_NAMES = {
    "product": "product", "price": "price", "category": "category", "collection": "collection", "colour": "colour",
    "material": "material", "fit": "fit", "season": "season", "warmth": "warmth",
    "waterproof": "waterproof", "size": "size", "stock": "stock",
}
_OPS = {"<": "<", "<=": "≤", ">": ">", ">=": "≥"}


def describe(c: Constraint) -> str:
    """A short human label: "price < €150", "colour: navy, sky", "not waterproof"."""
    v = c.value
    if c.field == "price":
        if c.op == "between":
            return f"price €{v[0]:g}–€{v[1]:g}"
        return f"price {_OPS[c.op]} €{v[0]:g}"
    if c.field == "warmth":
        return f"warmth {_OPS[c.op]} {v[0]} (scale 0–5)"
    if c.field == "waterproof":
        return "waterproof" if v[0] else "not waterproof"
    if c.field == "stock":
        return "in stock"
    names = ", ".join(str(x) for x in v)
    return f"{FIELD_NAMES[c.field]}: {'not ' if c.op == 'not in' else ''}{names}"


# -- vocabulary that is not in the data ---------------------------------------

# Words shoppers use, mapped to the category in the data. keep=True: the word
# says more than the category ("jeans" is narrower than Trousers), so it also
# stays in the text that vector search ranks by.
CATEGORY_WORDS: list[tuple[str, str, bool]] = [
    ("t-shirts", "T-Shirts", False), ("t-shirt", "T-Shirts", False), ("tshirts?", "T-Shirts", False),
    ("tees?", "T-Shirts", False),
    ("shirts?", "Shirts", False),
    ("knitwear", "Knitwear", False), ("knits?", "Knitwear", False), ("jumpers?", "Knitwear", False),
    ("sweaters?", "Knitwear", False), ("pullovers?", "Knitwear", False),
    ("cardigans?", "Knitwear", True), ("base[ -]layers?", "Knitwear", True),
    ("jackets?", "Jackets", False), ("coats?", "Jackets", False), ("outerwear", "Jackets", False),
    ("parkas?", "Jackets", True), ("raincoats?", "Jackets", True), ("rain shells?", "Jackets", True),
    ("softshells?", "Jackets", True), ("shells?", "Jackets", True),
    ("trousers", "Trousers", False), ("pants", "Trousers", False),
    ("jeans", "Trousers", True), ("leggings", "Trousers", True), ("chinos", "Trousers", True),
    ("dresses", "Dresses", False), ("dress", "Dresses", False),
    ("accessories", "Accessories", False), ("accessory", "Accessories", False),
    ("socks?", "Accessories", True), ("hats?", "Accessories", True), ("beanies?", "Accessories", True),
    ("bags?", "Accessories", True), ("totes?", "Accessories", True),
]

# Everyday colour words, mapped to the catalog's colour names.
COLOUR_FAMILIES: dict[str, list[str]] = {
    "blue": ["navy", "ecru navy", "sky", "light blue", "storm blue", "midnight", "indigo"],
    "green": ["moss", "forest", "bottle green", "olive", "khaki"],
    "red": ["ecru red", "rust", "terracotta", "burgundy"],
    "orange": ["signal orange", "rust", "terracotta"],
    "grey": ["charcoal", "slate", "graphite", "grey marl"],
    "gray": ["charcoal", "slate", "graphite", "grey marl"],
    "black": ["black", "washed black"],
    "white": ["white", "natural"],
    "beige": ["sand", "oat", "oatmeal", "natural", "khaki"],
    "brown": ["oat", "oatmeal", "sand", "khaki", "rust"],
    "dark": ["navy", "black", "charcoal", "midnight", "graphite", "washed black", "indigo"],
    "striped": ["ecru navy", "ecru red"],
}
# Catalog colours that are also ordinary words ("a walk in the forest"). They
# count as colours only after "in" or before "colour".
AMBIGUOUS_COLOURS = {"forest", "sand", "sky", "natural", "moss", "rust", "slate", "oat",
                     "olive", "midnight", "storm"}

MATERIAL_WORDS: list[tuple[str, list[str], str]] = [
    ("organic cotton", ["organic cotton"], ""),
    ("cotton", ["organic cotton"], ""),
    ("merino(?: wool)?", ["merino wool"], ""),
    ("lambs ?wool", ["lambswool"], ""),
    ("cashmere", ["cashmere"], ""),
    ("wool(?:len|en)?", ["merino wool", "lambswool", "cashmere"], "every kind of wool in the catalog"),
    ("linen|flax", ["linen"], ""),
    ("denim", ["denim"], ""),
    ("(?:recycled )?nylon", ["recycled nylon"], ""),
    ("(?:recycled )?polyester", ["recycled polyester"], ""),
    ("recycled(?: materials?| fabrics?)?", ["recycled nylon", "recycled polyester"], "every recycled material"),
    ("elastane|spandex", ["elastane"], ""),
    ("synthetics?(?: materials?| fabrics?| fibres?| fibers?)?",
     ["recycled nylon", "recycled polyester", "elastane"], "every synthetic material"),
    ("natural (?:materials?|fabrics?|fibres?|fibers?)",
     ["organic cotton", "linen", "merino wool", "lambswool", "cashmere", "denim"], "every natural fibre"),
]

FIT_WORDS: list[tuple[str, str]] = [
    (r"(?:slim|skinny|fitted|close[\s-]fitting)(?:[\s-]fit(?:ting)?)?", "slim"),
    (r"regular[\s-]fit", "regular"),
    (r"(?:relaxed|loose|baggy|oversized|roomy)(?:[\s-]fit(?:ting)?)?", "relaxed"),
    (r"straight(?:[\s-](?:fit|leg|legged))?", "straight"),
    (r"tapered(?:[\s-]fit)?", "tapered"),
]

SEASON_WORDS: list[tuple[str, list[str]]] = [
    (r"all[\s-]year(?:[\s-]round)?|year[\s-]round|all[\s-]seasons?", ["all-year"]),
    (r"summer|summery|hot weather|warm weather|heatwave", ["spring-summer", "all-year"]),
    (r"winter|wintry|wintery|cold weather|cold", ["autumn-winter", "all-year"]),
    (r"autumn|fall", ["autumn-winter", "spring-autumn", "all-year"]),
    (r"spring", ["spring-summer", "spring-autumn", "all-year"]),
]

SIZE_WORDS = {"xs": "XS", "s": "S", "m": "M", "l": "L", "xl": "XL", "one": "ONE",
              "extra small": "XS", "extra-small": "XS", "small": "S", "medium": "M",
              "large": "L", "extra large": "XL", "extra-large": "XL"}

# Thresholds for vague words. They are guesses: the catalog runs from €19 to
# €259 and warmth from 0 to 5.
CHEAP_MAX = 50
EXPENSIVE_MIN = 150

# Words with no meaning for a product search, removed from the text that is
# embedded. Negations are kept: "not itchy" must not turn into "itchy".
SHOPPING_FILLER = {
    "show", "find", "need", "want", "wanted", "looking", "look", "search", "searching", "buy",
    "get", "recommend", "suggest", "please", "something", "anything", "item", "items",
    "product", "products", "thing", "things", "piece", "pieces", "option", "options", "like",
    "would", "could", "can", "give", "list", "sell", "have", "got", "one", "ones", "price",
    "priced", "cost", "costs", "euro", "euros", "eur", "colour", "color", "coloured", "colored",
    "size", "fit", "made", "available", "also", "maybe", "good", "nice", "i'm", "im", "you",
    "do", "any", "some", "which", "what", "is", "are", "there", "has", "collection",
}
_KEEP_WORDS = {"not", "no", "nor", "without"}
FILLER = (STOPWORDS - _KEEP_WORDS) | SHOPPING_FILLER

_AMOUNT = r"(?:€\s?)?(\d+(?:\.\d+)?)(?:\s?(?:€|euros?\b|eur\b))?"
_NEGATION = re.compile(
    r"\b(?:not|no|non|without|except|excluding|avoid|anything but|nothing in)\b[\s-]*"
    r"(?:in\s+|made\s+of\s+|of\s+|any\s+|a\s+)?$",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def _words(pattern: str) -> re.Pattern:
    return re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)


def _phrase(text: str) -> str:
    """A literal phrase as a pattern: spaces match spaces or hyphens."""
    return r"[\s-]+".join(re.escape(w) for w in text.split())


# -- the parser ---------------------------------------------------------------

# A rule: a pattern and what to make of one match. The handler returns None
# to refuse the match (the words then stay free for later rules).
Handler = Callable[[re.Match, str], "Constraint | Sort | None"]


class IntentParser:
    def __init__(self, catalog: Catalog) -> None:
        products = catalog.products
        self.categories = sorted({p["category"] for p in products})
        self.collections = sorted({p["collection"] for p in products})
        self.colours = sorted({v["color"] for p in products for v in p["variants"]})
        self.materials = sorted({m["name"] for p in products for m in p["materials"]})
        self.product_ids = {p["id"] for p in products}
        self.rules: list[tuple[str, re.Pattern, Handler]] = self._rules()

    def _rules(self) -> list[tuple[str, re.Pattern, Handler]]:
        rules: list[tuple[str, re.Pattern, Handler]] = []
        add = lambda name, pattern, handler: rules.append((name, pattern, handler))  # noqa: E731

        # Superlatives first: "cheapest" must not be read as "cheap".
        for pattern, fld, desc, rule in [
            (r"cheapest|least expensive|lowest[\s-]priced?|lowest price|most affordable",
             "price_eur", False, "lowest price first"),
            (r"most expensive|priciest|highest[\s-]priced?|highest price|dearest",
             "price_eur", True, "highest price first"),
            (r"warmest", "warmth", True, "warmest first"),
            (r"lightest|coolest", "warmth", False, "lightest first"),
        ]:
            add("sort", _words(pattern), self._sort(fld, desc, rule))

        # Prices with numbers.
        a = _AMOUNT
        add("price", re.compile(rf"\b(?:between|from)\s+{a}\s*(?:and|to|-|–)\s*{a}", re.I),
            self._price_between("a range"))
        add("price", re.compile(rf"(?:€\s?(\d+)\s*(?:-|–|to)\s*€?\s?(\d+)|\b(\d+)\s*(?:-|–|to)\s*(\d+)\s?(?:€|euros?\b|eur\b))", re.I),
            self._price_between("a range"))
        add("price", re.compile(rf"\b(under|below|less than|cheaper than)\s+{a}", re.I), self._price("<"))
        add("price", re.compile(rf"\b(up to|at most|max(?:imum)?|no more than|not more than|within|budget(?: of| is)?)\s+{a}", re.I),
            self._price("<="))
        add("price", re.compile(rf"\b(over|above|more than|pricier than)\s+{a}", re.I), self._price(">"))
        add("price", re.compile(rf"\b(at least|min(?:imum)?|starting at|from)\s+{a}", re.I), self._price(">=", currency=True))
        add("price", re.compile(rf"\b(around|about|roughly|approximately|circa)\s+{a}", re.I), self._price_around())
        add("price", re.compile(r"(?:€\s?(\d+(?:\.\d+)?)|\b(\d+(?:\.\d+)?)\s?(?:€|euros?\b|eur\b))", re.I), self._price_bare())

        # Values that exist in the data.
        add("product", re.compile(r"\b[A-Za-z]{2}-\d{4}\b"), self._product())
        for name in self.collections:
            add("collection", _words(_phrase(name)), self._value("collection", [name], "a collection in the catalog"))
        multi = [c for c in self.colours if " " in c]
        single = [c for c in self.colours if " " not in c]
        for colour in sorted(multi, key=len, reverse=True):
            add("colour", _words(_phrase(colour)), self._value("colour", [colour], "a colour in the catalog"))
        for word, members in COLOUR_FAMILIES.items():
            members = [m for m in members if m in self.colours]
            if members:
                add("colour", _words(word), self._value(
                    "colour", members, f'"{word}" covers {len(members)} catalog colour{"s" if len(members) > 1 else ""}'))
        for colour in single:
            add("colour", _words(_phrase(colour)), self._colour(colour))
        for pattern, values, note in MATERIAL_WORDS:
            values = [v for v in values if v in self.materials]
            if values:
                add("material", _words(pattern), self._value(
                    "material", values, note or ("a material in the catalog" if len(values) == 1 else "")))
        for pattern, category, keep in CATEGORY_WORDS:
            if category in self.categories:
                rule = ("a category in the catalog" if not keep else
                        f'a kind of {category.lower()}; the word also stays in the text for vector search')
                add("category", _words(pattern), self._value("category", [category], rule, keep=keep))
        for pattern, fit in FIT_WORDS:
            add("fit", _words(pattern), self._value("fit", [fit], "a fit in the catalog"))
        for pattern, seasons in SEASON_WORDS:
            add("season", _words(pattern), self._value(
                "season", seasons, "products sold for that season, and all-year ones"))
        add("waterproof", _words(r"water[\s-]?proof|rain[\s-]?proof"), self._flag("waterproof"))

        # Vague words: a threshold has to be guessed.
        add("warmth", _words(r"(?:very|really|extra|super)\s+warm|toasty"), self._vague("warmth", ">=", 4))
        add("warmth", _words(r"warm(?:er)?|insulated"), self._vague("warmth", ">=", 3))
        add("warmth", _words(r"light[\s-]?weight|thin|breathable"), self._vague("warmth", "<=", 2))
        add("price", _words(r"cheap|cheaper|inexpensive|affordable|budget|low[\s-]cost|bargain"),
            self._vague("price", "<=", CHEAP_MAX))
        add("price", _words(r"expensive|premium|luxury|luxurious|high[\s-]end|fancy"),
            self._vague("price", ">=", EXPENSIVE_MIN))

        # Sizes and stock, answered by the inventory.
        add("size", re.compile(r"\bsize\s+(xs|s|m|l|xl|one|\d{2})\b", re.I), self._size())
        add("size", re.compile(r"\b(?:waist|w)\s?(\d{2})\b", re.I), self._size())
        add("size", re.compile(r"\bin\s+(?:a\s+|size\s+)?(extra[\s-]small|small|medium|large|extra[\s-]large)\b", re.I), self._size())
        add("size", re.compile(r"\b(XS|XL)\b|\bin\s+(S|M|L)\b"), self._size())
        add("stock", _words(r"in[\s-]stock|available(?:\s+now)?|ready to ship"), self._stock())
        return rules

    # -- handlers ------------------------------------------------------------

    @staticmethod
    def _make(fld: str, op: str, value, m: re.Match, rule: str, start: int | None = None,
              **kw) -> Constraint:
        start = m.start() if start is None else start
        return Constraint(fld, op, tuple(value), start, m.end(), m.string[start:m.end()], rule, **kw)

    def _product(self) -> Handler:
        def handle(m: re.Match, prompt: str):
            code = m.group().upper()
            if code not in self.product_ids:
                return None
            return self._make("product", "in", [code], m, "a product code in the catalog")
        return handle

    def _sort(self, fld: str, descending: bool, rule: str) -> Handler:
        return lambda m, prompt: Sort(fld, descending, m.start(), m.end(), m.group(), rule)

    def _price(self, op: str, currency: bool = False) -> Handler:
        def handle(m: re.Match, prompt: str):
            if currency and not re.search(r"€|eur", m.group(), re.I):
                return None  # "from 2020", "from Norway"
            return self._make("price", op, [float(m.group(2))], m, f'"{m.group(1).lower()}" + an amount')
        return handle

    def _price_between(self, rule: str) -> Handler:
        def handle(m: re.Match, prompt: str):
            lo, hi = sorted(float(g) for g in m.groups() if g is not None)
            return self._make("price", "between", [lo, hi], m, rule)
        return handle

    def _price_around(self) -> Handler:
        def handle(m: re.Match, prompt: str):
            x = float(m.group(2))
            return self._make("price", "between", [round(x * 0.8), round(x * 1.2)], m,
                              f'"{m.group(1).lower()}" is read as ±20%', vague=True)
        return handle

    def _price_bare(self) -> Handler:
        def handle(m: re.Match, prompt: str):
            x = float(next(g for g in m.groups() if g is not None))
            return self._make("price", "<=", [x], m, "an amount with no comparison word is read as a budget")
        return handle

    def _value(self, fld: str, values: list[str], rule: str, keep: bool = False) -> Handler:
        def handle(m: re.Match, prompt: str):
            neg = _NEGATION.search(prompt, 0, m.start())
            if neg and fld != "season":
                return self._make(fld, "not in", values, m, rule + ("; " if rule else "") + f'"{neg.group().strip()}" excludes it',
                                  start=neg.start(), keep=False)
            return self._make(fld, "in", values, m, rule, keep=keep)
        return handle

    def _colour(self, colour: str) -> Handler:
        base = self._value("colour", [colour], "a colour in the catalog")

        def handle(m: re.Match, prompt: str):
            if colour in AMBIGUOUS_COLOURS:
                before = prompt[: m.start()].lower()
                after = prompt[m.end():].lower()
                if not (re.search(r"\b(?:in|colou?r)\s+$", before) or re.match(r"\s*colou?r", after)):
                    return None
            return base(m, prompt)
        return handle

    def _flag(self, fld: str) -> Handler:
        def handle(m: re.Match, prompt: str):
            neg = _NEGATION.search(prompt, 0, m.start())
            if neg:
                return self._make(fld, "=", [False], m, f'"{neg.group().strip()}" negates it', start=neg.start())
            return self._make(fld, "=", [True], m, "a yes/no field in the catalog")
        return handle

    def _vague(self, fld: str, op: str, threshold: float) -> Handler:
        def handle(m: re.Match, prompt: str):
            scale = "€" if fld == "price" else ""
            return self._make(fld, op, [threshold], m,
                              f'vague word: "{m.group().lower()}" is read as {fld} {_OPS[op]} {scale}{threshold:g}', vague=True)
        return handle

    def _size(self) -> Handler:
        def handle(m: re.Match, prompt: str):
            raw = next(g for g in m.groups() if g is not None)
            size = raw if raw.isdigit() else SIZE_WORDS[re.sub(r"\s+", " ", raw.lower())]
            return self._make("size", "in", [size], m, "a size in the inventory")
        return handle

    def _stock(self) -> Handler:
        return lambda m, prompt: self._make("stock", ">", [0], m, "at least one matching SKU with stock above 0")

    # -- parsing -------------------------------------------------------------

    def parse(self, prompt: str) -> Intent:
        taken = [False] * len(prompt)
        constraints: list[Constraint] = []
        sort: Sort | None = None
        for _, pattern, handler in self.rules:
            for m in pattern.finditer(prompt):
                if any(taken[m.start():m.end()]):
                    continue
                found = handler(m, prompt)
                if found is None or any(taken[found.start:found.end]):
                    continue
                if isinstance(found, Sort):
                    if sort is not None:
                        continue
                    sort = found
                else:
                    constraints.append(found)
                for i in range(found.start, found.end):
                    taken[i] = True
        constraints.sort(key=lambda c: c.start)

        words = _leftover(prompt, taken, constraints)
        meaningful = [w for w, kept in words if kept and _norm(w) not in FILLER]
        semantic = " ".join(w for w, kept in words if kept) if meaningful else ""
        return Intent(prompt, constraints, sort, semantic, words)


def _norm(word: str) -> str:
    return word.lower().replace("’", "'")


def _leftover(prompt: str, taken: list[bool], constraints: list[Constraint]) -> list[tuple[str, bool]]:
    """The words no rule used, as (word, kept). This is the text for vector search.

    Embedding models prefer natural phrasing ("for a rainy hike" scores higher
    than "rainy hike"), so function words stay. Only words left dangling by a
    removed requirement go: "a" in "a [navy jacket]", "in" in "hike in
    [winter]", "collection" in "[Winter Hearth] collection".
    """
    kept_spans = [(c.start, c.end) for c in constraints if c.keep]
    items: list[str | None] = []  # None marks a gap left by a requirement
    for m in _WORD.finditer(prompt):
        removed = taken[m.start()] and not any(a <= m.start() < b for a, b in kept_spans)
        if not removed:
            items.append(m.group())
        elif items[-1:] != [None]:
            items.append(None)
    dropped = [False] * len(items)

    def neighbour(i: int, step: int):
        j = i + step
        while 0 <= j < len(items) and items[j] is not None and dropped[j]:
            j += step
        return items[j] if 0 <= j < len(items) else "<end>"

    changed = True
    while changed:
        changed = False
        for i, w in enumerate(items):
            if w is None or dropped[i]:
                continue
            word, before, after = _norm(w), neighbour(i, -1), neighbour(i, 1)
            dangling = (word in STOPWORDS - _KEEP_WORDS and after is None) or (
                word in SHOPPING_FILLER and (after is None or before is None))
            if dangling:
                dropped[i] = changed = True
    return [(w, not d) for w, d in zip(items, dropped) if w is not None]


def without(intent: Intent, fields: set[str]) -> list[Constraint]:
    return [c for c in intent.constraints if c.field not in fields]


def as_text_only(intent: Intent) -> Intent:
    """The same prompt with no requirements: everything goes to vector search."""
    words = [(w, True) for w in _WORD.findall(intent.prompt)]
    return replace(intent, constraints=[], sort=None, semantic=intent.prompt, words=words)
