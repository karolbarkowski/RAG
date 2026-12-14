"""Everything the product search did for one prompt, as plain data for the explorer."""

from __future__ import annotations

from ragdemo.explain import Projection
from ragdemo.products.intent import Constraint
from ragdemo.products.search import ProductSearch, product_card, product_text


def _constraint(c: Constraint) -> dict:
    return {
        "field": c.field, "op": c.op, "value": list(c.value), "start": c.start, "end": c.end,
        "words": c.words, "rule": c.rule, "label": c.label, "keep": c.keep, "vague": c.vague,
        "negated": c.op == "not in" or c.value == (False,),
    }


class ProductExplainer:
    def __init__(self, search: ProductSearch) -> None:
        self.search = search
        self._projection: Projection | None = None

    @property
    def projection(self) -> Projection:
        if self._projection is None:
            s = self.search
            self._projection = Projection([p["id"] for p in s.products], s.vectors)
        return self._projection

    def trace(self, query: str, **options) -> dict:
        s = self.search
        r = s.run(query, **options)
        by_id = s.by_id
        matched = set(r.matched)
        final = {p.product["id"]: p.rank for p in r.picks}
        intent = r.intent

        vector = {"ran": r.vector_ran, "min_similarity": s.min_similarity,
                  "cut_applies": r.vector_ran and not r.applied}
        if r.vector_ran:
            proj = self.projection
            q = proj.project(r.query_vector)[0]
            scores = sorted(r.similarity.items(), key=lambda kv: -kv[1])
            vector.update({
                "text": intent.semantic,
                "prefix": s.settings.query_prefix,
                "vector": [round(float(x), 4) for x in r.query_vector],
                "scores": [{"id": pid, "name": by_id[pid]["name"], "category": by_id[pid]["category"],
                            "price": by_id[pid]["price_eur"], "similarity": sim, "passed": pid in matched}
                           for pid, sim in scores],
                "document": product_text(by_id[scores[0][0]]),
                "map": {
                    "explained": proj.explained,
                    "query": [float(q[0]), float(q[1])],
                    "points": [{"id": pid, "name": by_id[pid]["name"], "x": float(x), "y": float(y),
                                "passed": pid in matched}
                               for pid, (x, y) in zip(proj.ids, proj.points)],
                },
            })

        return {
            "query": query,
            "options": r.options,
            "catalog_size": len(s.products),
            "settings": {"embedding_model": s.settings.embedding_model, "top_k": r.options["k"],
                         "min_similarity": s.min_similarity, "dimensions": int(s.vectors.shape[1])},
            "constraints": [_constraint(c) for c in intent.constraints],
            "sort": None if intent.sort is None else {
                "field": intent.sort.field, "descending": intent.sort.descending, "start": intent.sort.start,
                "end": intent.sort.end, "words": intent.sort.words, "rule": intent.sort.rule},
            "words": [{"word": w, "kept": kept} for w, kept in intent.words],
            "semantic": intent.semantic,
            "sql": {
                "ran": bool(r.attempts),
                "attempts": [{"sql": a.query.display, "count": a.count, "note": a.note,
                              "accepted": a.accepted} for a in r.attempts],
                "applied": [c.label for c in r.applied],
                "dropped": [_constraint(c) for c in r.dropped],
                "rows": [{"id": pid, "name": by_id[pid]["name"], "category": by_id[pid]["category"],
                          "price": by_id[pid]["price_eur"]} for pid in r.matched],
            },
            "vector": vector,
            "combine": {
                "how": r.how,
                "ranked": [{"id": pid, "name": by_id[pid]["name"], "price": by_id[pid]["price_eur"],
                            "similarity": r.similarity.get(pid), "final_rank": final.get(pid),
                            "below_cut": pid in r.below_cut} for pid in r.ranked],
                "picks": [{"rank": p.rank, "id": p.product["id"], "name": p.product["name"],
                           "category": p.product["category"], "price": p.product["price_eur"],
                           "similarity": p.similarity, "origin": p.origin, "variants": p.variants,
                           "card": product_card(p.product, p.variants)} for p in r.picks],
            },
            "parts": [{"kind": kind, "text": text, "origin": origin} for kind, text, origin in r.parts],
            "changed": r.changed,
            "timings": {name: seconds * 1000 for name, seconds in r.timings.items()},
        }
