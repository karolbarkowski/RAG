"""Keep near-duplicates out of the context.

The best five chunks for a prompt are often five versions of the same thing:
stock rows of one product that differ only in size, or a text chunk that
repeats what a SQL fact already states. Each copy uses up one of the few
places in the context and adds nothing.

The test is word overlap: the share of a candidate's distinct search tokens
that an already accepted item also contains.

    overlap = |tokens(candidate) AND tokens(accepted)| / |tokens(candidate)|

Candidates are visited best first; one that overlaps an accepted item by
``threshold`` or more is dropped. The place it frees goes to the next
candidate, so the context covers more ground with the same number of chunks.

(The textbook method is Maximal Marginal Relevance, which trades relevance
against similarity with one formula. This is its simplest form: a hard
similarity limit, with the order left as the reranker decided it.)
"""

from __future__ import annotations

from ragdemo.retrievers.tokenizer import tokenize


def overlap(candidate: set[str], accepted: set[str]) -> float:
    return len(candidate & accepted) / len(candidate) if candidate else 0.0


def drop_near_duplicates(hits: list, threshold: float, already: list = (), limit: int | None = None):
    """Split ``hits`` (best first) into kept and dropped.

    ``already`` are items that are in the context anyway (the facts); hits are
    compared against them too. Stops once ``limit`` hits are kept. Returns
    ``(kept, dropped)`` where dropped holds ``(hit, id of the item it repeats,
    overlap)``.
    """
    accepted = [(item.chunk.id, set(tokenize(item.chunk.text))) for item in already]
    kept, dropped = [], []
    for hit in hits:
        if limit is not None and len(kept) >= limit:
            break
        tokens = set(tokenize(hit.chunk.text))
        score, twin = max(
            ((overlap(tokens, other), other_id) for other_id, other in accepted),
            default=(0.0, ""),
        )
        if score >= threshold:
            dropped.append((hit, twin, score))
        else:
            kept.append(hit)
            accepted.append((hit.chunk.id, tokens))
    return kept, dropped
