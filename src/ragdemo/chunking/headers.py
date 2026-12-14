"""Chunk headers: one line that says where a chunk comes from.

A chunk is retrieved on its own, without the file around it. The second half
of the returns policy no longer says it is about returns; a review row holds
a product id and never the product's name. Search cannot match what is not in
the chunk, and whoever reads the final prompt cannot tell what the chunk is
about either.

So every chunk that has lost such context gets it back as a first line:

    text   [Returns and Exchanges Policy > Refunds]     title and section in force
    pdf    [supplier handbook, page 2]                  file and page
    csv    [product: Hawick Lambswool Cardigan]         names behind the row's ids

The header is part of the chunk text, so BM25, the embedding, the reranker
and the final prompt all see it. It is also stored in ``metadata["header"]``.

Names are looked up only in the JSON reference data (products, suppliers).
Customer names are deliberately not copied into other rows: that would spread
personal data into chunks that did not contain it.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from ragdemo.core.types import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)")


def add_headers(chunks: list[Chunk], docs: list[Document]) -> list[Chunk]:
    by_id = {doc.id: doc for doc in docs}
    labels = {
        str(doc.metadata["id"]): str(doc.metadata["name"])
        for doc in docs
        if doc.format == "json" and "id" in doc.metadata and "name" in doc.metadata
    }
    out = []
    for chunk in chunks:
        doc = by_id[chunk.doc_id]
        header = _HEADERS.get(doc.format, lambda *_: "")(chunk, doc, labels)
        if header:
            chunk = replace(
                chunk,
                text=f"[{header}]\n{chunk.text}",
                metadata={**chunk.metadata, "header": f"[{header}]"},
            )
        out.append(chunk)
    return out


# -- text: document title and the section the chunk starts in -----------------


def _headings(text: str) -> list[tuple[int, int, str]]:
    """(index of the heading's first word, level, title) for every markdown heading."""
    found = []
    index = 0
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            found.append((index, len(match[1]), match[2]))
        index += len(line.split())
    return found


def _text_header(chunk: Chunk, doc: Document, labels: dict) -> str:
    headings = _headings(doc.text)
    if not headings:
        return ""
    # Chunkers rejoin pieces with single spaces, so compare with whitespace collapsed.
    position = " ".join(doc.text.split()).find(" ".join(chunk.text.split()))
    if position < 0:
        return headings[0][2]
    start = len(" ".join(doc.text.split())[:position].split())

    path: list[tuple[int, int, str]] = []
    for heading in headings:
        if heading[0] > start:
            break
        while path and path[-1][1] >= heading[1]:
            path.pop()
        path.append(heading)
    # A heading the chunk itself begins with is already in its text.
    return " > ".join(title for index, _, title in path if index < start)


# -- pdf: file and page ---------------------------------------------------------


def _pdf_header(chunk: Chunk, doc: Document, labels: dict) -> str:
    name = Path(doc.source).stem.replace("_", " ")
    return f"{name}, page {doc.metadata['page']}"


# -- csv: the names behind the ids a row refers to ----------------------------


def _csv_header(chunk: Chunk, doc: Document, labels: dict) -> str:
    columns = [k for k in doc.metadata if k.endswith("_id")]
    own_id = next(iter(doc.metadata), None)  # a row's first column identifies the row itself
    return ", ".join(
        f"{column[:-3]}: {labels[str(doc.metadata[column])]}"
        for column in columns
        if column != own_id and str(doc.metadata[column]) in labels
    )


_HEADERS = {"text": _text_header, "pdf": _pdf_header, "csv": _csv_header}
