"""Knowledge graph retrieval.

The graph holds the catalog as things and the relations between them:

    product  --made_of-->        material
    product  --supplied_by-->    supplier      (the supplier of one of its materials)
    product  --in_category-->    category
    product  --in_collection-->  collection
    product  --pairs_with-->     product
    supplier --located_in-->     country
    supplier --specialises_in--> material
    supplier --certified-->      certification

Retrieval starts from the entities named in the prompt and walks outwards.
That answers questions text search is bad at, because the answer is spread
over several records: "which products use fabric from Norway?" needs
country -> supplier -> product.

The graph lives in memory (NetworkX) and is stored as one JSON file. A graph
database such as Neo4j does the same job at a scale this corpus does not need.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from ragdemo.catalog import Catalog, load_catalog
from ragdemo.core.types import Hit
from ragdemo.entities import SPECIFIC, Entity, stems
from ragdemo.retrievers.base import StructuredRetriever

_FILE = "graph.json"

# A group entity (a country, a material, a category) is mentioned in many
# prompts that are not about the catalog's relations: "do you ship to Norway?".
# The graph answers for one only when the prompt also asks about relations.
_RELATION_CUES = frozenset(stems(
    "which what who list show product products item items supplier suppliers supply "
    "supplies supplied source sourced sourcing made make makes come comes origin use "
    "uses used contain contains certified certification material materials fabric fabrics"
))

_RELATION_TEXT = {
    "made_of": "is made of",
    "supplied_by": "gets material from",
    "in_category": "is in category",
    "in_collection": "is in collection",
    "pairs_with": "pairs with",
    "located_in": "is located in",
    "specialises_in": "specialises in",
    "certified": "holds certification",
}


def build_graph(catalog: Catalog) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for s in catalog.suppliers:
        sid = f"supplier:{s['id']}"
        g.add_node(sid, type="supplier", name=s["name"], id=s["id"],
                   city=s["city"], partner_since=s["partner_since"])
        g.add_node(f"country:{s['country']}", type="country", name=s["country"])
        g.add_edge(sid, f"country:{s['country']}", relation="located_in")
        for material in s["specialties"]:
            g.add_node(f"material:{material}", type="material", name=material)
            g.add_edge(sid, f"material:{material}", relation="specialises_in")
        for cert in s["certifications"]:
            g.add_node(f"certification:{cert}", type="certification", name=cert)
            g.add_edge(sid, f"certification:{cert}", relation="certified")

    for p in catalog.products:
        pid = f"product:{p['id']}"
        g.add_node(pid, type="product", name=p["name"], id=p["id"], price_eur=p["price_eur"])
        g.add_node(f"category:{p['category']}", type="category", name=p["category"])
        g.add_edge(pid, f"category:{p['category']}", relation="in_category")
        g.add_node(f"collection:{p['collection']}", type="collection", name=p["collection"])
        g.add_edge(pid, f"collection:{p['collection']}", relation="in_collection")
        for m in p["materials"]:
            g.add_node(f"material:{m['name']}", type="material", name=m["name"])
            g.add_edge(pid, f"material:{m['name']}", relation="made_of", percent=m["percent"])
            if m.get("supplier_id"):
                g.add_edge(pid, f"supplier:{m['supplier_id']}", relation="supplied_by",
                           material=m["name"])
    for p in catalog.products:  # second pass: every product node exists by now
        for other in p.get("pairs_with", []):
            if f"product:{other}" in g:
                g.add_edge(f"product:{p['id']}", f"product:{other}", relation="pairs_with")
    return g


class GraphRetriever(StructuredRetriever):
    name = "graph"

    def __init__(self, graph: nx.MultiDiGraph, settings) -> None:
        super().__init__(settings)
        self.graph = graph

    @classmethod
    def create(cls, chunks, directory: Path, settings) -> "GraphRetriever":
        graph = build_graph(load_catalog(settings.data_dir))
        data = nx.node_link_data(graph, edges="edges")
        (directory / _FILE).write_text(json.dumps(data, indent=1, ensure_ascii=False), "utf-8")
        return cls(graph, settings)

    @classmethod
    def load(cls, directory: Path, chunks, settings) -> "GraphRetriever":
        data = json.loads((directory / _FILE).read_text("utf-8"))
        return cls(nx.node_link_graph(data, edges="edges"), settings)

    # -- deciding ---------------------------------------------------------

    def _usable(self, query: str, entities: list[Entity]) -> list[Entity]:
        known = [e for e in entities if e.key in self.graph]
        if any(e.type in SPECIFIC for e in known) or _RELATION_CUES & set(stems(query)):
            return known
        return []

    def match(self, query: str, entities: list[Entity], exclude=()) -> str | None:
        usable = self._usable(query, entities)
        if not usable:
            return None
        return "names " + ", ".join(f"{e.type} {e.name}" for e in usable)

    # -- answering --------------------------------------------------------

    def facts(self, query: str, entities: list[Entity], exclude=()) -> list[Hit]:
        usable = self._usable(query, entities)
        hits = [
            self.fact(f"{e.type}/{e.id}", self._describe(e.key), entity=e.key) for e in usable
        ]
        for i, a in enumerate(usable):
            for b in usable[i + 1 :]:
                path = self._path(a.key, b.key)
                if path:
                    hits.append(self.fact(f"path/{a.id}/{b.id}", path, entity=a.key))
        return hits

    def neighbourhood(self, node: str, limit: int = 28) -> dict:
        """The part of the graph ``_describe`` reads for ``node``, for drawing.

        One hop in every direction, plus the products behind each supplier
        when the node is a country or a certification (the two-hop questions).
        """
        nodes: dict[str, int] = {node: 0}  # key -> distance from the centre
        edges: list[dict] = []

        def walk(start: str, depth: int, relations: set[str] | None = None) -> list[str]:
            reached = []
            triples = list(self.graph.out_edges(start, data=True)) + list(
                self.graph.in_edges(start, data=True)
            )
            for u, v, d in triples:
                other = v if u == start else u
                if relations and d["relation"] not in relations:
                    continue
                if other not in nodes:
                    if len(nodes) >= limit:
                        continue
                    nodes[other] = depth
                    reached.append(other)
                edge = {"from": u, "to": v, "relation": d["relation"]}
                if edge not in edges:
                    edges.append(edge)
            return reached

        first = walk(node, 1)
        if self.graph.nodes[node]["type"] in ("country", "certification"):
            for supplier in first:
                walk(supplier, 2, {"supplied_by"})
        return {
            "centre": node,
            "nodes": [
                {"key": key, "type": self.graph.nodes[key]["type"],
                 "label": self.graph.nodes[key]["name"], "depth": depth}
                for key, depth in nodes.items()
            ],
            "edges": edges,
        }

    def _label(self, node: str) -> str:
        data = self.graph.nodes[node]
        return f"{data['name']} ({data['id']})" if "id" in data else data["name"]

    def _out(self, node: str, relation: str) -> list[tuple[str, dict]]:
        return [(v, d) for _, v, d in self.graph.out_edges(node, data=True)
                if d["relation"] == relation]

    def _in(self, node: str, relation: str) -> list[tuple[str, dict]]:
        return [(u, d) for u, _, d in self.graph.in_edges(node, data=True)
                if d["relation"] == relation]

    def _names(self, nodes) -> str:
        unique = sorted(set(nodes), key=self._label)
        return ", ".join(self._label(n) for n in unique) or "none"

    def _supplier_line(self, supplier: str) -> str:
        country = self._names(v for v, _ in self._out(supplier, "located_in"))
        certs = self._names(v for v, _ in self._out(supplier, "certified"))
        return f"{self._label(supplier)}, {country}; certifications: {certs}"

    def _describe(self, node: str) -> str:
        kind = self.graph.nodes[node]["type"]
        data = self.graph.nodes[node]
        lines = [f"Knowledge graph facts about {kind} {self._label(node)}:"]

        if kind == "product":
            lines.append(f"- Price: EUR {data['price_eur']}")
            lines.append(f"- Category: {self._names(v for v, _ in self._out(node, 'in_category'))}")
            lines.append(
                f"- Collection: {self._names(v for v, _ in self._out(node, 'in_collection'))}"
            )
            supplier_of = {d["material"]: v for v, d in self._out(node, "supplied_by")}
            for material, d in self._out(node, "made_of"):
                name = self.graph.nodes[material]["name"]
                line = f"- Made of {d['percent']}% {name}"
                if name in supplier_of:
                    line += f", supplied by {self._supplier_line(supplier_of[name])}"
                lines.append(line)
            pairs = [v for v, _ in self._out(node, "pairs_with")]
            lines.append(f"- Pairs with: {self._names(pairs)}")
            paired_by = [u for u, _ in self._in(node, "pairs_with") if u not in pairs]
            if paired_by:
                lines.append(f"- Recommended alongside: {self._names(paired_by)}")

        elif kind == "supplier":
            lines.append(
                f"- Located in {data['city']}, "
                f"{self._names(v for v, _ in self._out(node, 'located_in'))}; "
                f"partner since {data['partner_since']}"
            )
            lines.append(
                f"- Specialises in: {self._names(v for v, _ in self._out(node, 'specialises_in'))}"
            )
            lines.append(
                f"- Certifications: {self._names(v for v, _ in self._out(node, 'certified'))}"
            )
            for product, d in sorted(self._in(node, "supplied_by"), key=lambda x: x[0]):
                lines.append(f"- Supplies {d['material']} for {self._label(product)}")

        elif kind == "material":
            for product, d in sorted(self._in(node, "made_of"), key=lambda x: x[0]):
                lines.append(f"- {self._label(product)} is {d['percent']}% {data['name']}")
            for supplier, _ in self._in(node, "specialises_in"):
                lines.append(f"- Supplier specialising in it: {self._supplier_line(supplier)}")

        elif kind in ("country", "certification"):
            relation = "located_in" if kind == "country" else "certified"
            verb = "Supplier located there" if kind == "country" else "Supplier holding it"
            for supplier, _ in self._in(node, relation):
                products = self._names(u for u, _ in self._in(supplier, "supplied_by"))
                lines.append(f"- {verb}: {self._label(supplier)}")
                lines.append(f"  Products using its materials: {products}")

        else:  # category, collection
            relation = "in_category" if kind == "category" else "in_collection"
            for product, _ in sorted(self._in(node, relation), key=lambda x: x[0]):
                lines.append(
                    f"- {self._label(product)}, EUR {self.graph.nodes[product]['price_eur']}"
                )

        if len(lines) == 1:
            lines.append("- No relations recorded.")
        return "\n".join(lines)

    def _path(self, a: str, b: str) -> str | None:
        """How two entities are connected, if they are (and not already neighbours)."""
        undirected = self.graph.to_undirected(as_view=True)
        try:
            nodes = nx.shortest_path(undirected, a, b)
        except nx.NetworkXNoPath:
            return None
        if len(nodes) < 3:
            return None  # direct neighbours: already stated in both descriptions
        steps = []
        for u, v in zip(nodes, nodes[1:]):
            if self.graph.has_edge(u, v):
                relation = next(iter(self.graph[u][v].values()))["relation"]
                steps.append(f"{self._label(u)} {_RELATION_TEXT[relation]} {self._label(v)}")
            else:
                relation = next(iter(self.graph[v][u].values()))["relation"]
                steps.append(f"{self._label(v)} {_RELATION_TEXT[relation]} {self._label(u)}")
        return (
            f"Knowledge graph connection between {self._label(a)} and {self._label(b)}:\n"
            + "\n".join(f"- {s}" for s in steps)
        )
