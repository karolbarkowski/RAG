"""Built-in loaders: plain text / markdown, JSON, CSV and PDF."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ragdemo.core.types import Document
from ragdemo.loaders.base import Loader, register


@register
class TextLoader(Loader):
    """One Document per file. Splitting it up is the chunker's job."""

    format = "text"
    extensions = (".txt", ".md")

    def load(self, path: Path, doc_id: str) -> list[Document]:
        text = path.read_text(encoding="utf-8")
        first_line = next((l for l in text.splitlines() if l.strip()), "")
        title = first_line.lstrip("# ").strip() or path.stem
        return [Document(doc_id, text, str(path), self.format, {"title": title})]


@register
class JsonLoader(Loader):
    """One Document per object in a top-level array (or one for a single object).

    Each object is rendered as ``key: value`` lines so that keyword and vector
    search both see field names next to their values. Top-level scalar fields
    are copied into metadata, where the graph and SQL layers can use them.
    """

    format = "json"
    extensions = (".json",)

    def load(self, path: Path, doc_id: str) -> list[Document]:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        docs = []
        for i, record in enumerate(records):
            if not isinstance(record, dict):
                record = {"value": record}
            key = record.get("id", i)
            text = "\n".join(f"{k}: {_render(v)}" for k, v in record.items())
            metadata = {k: v for k, v in record.items() if _is_scalar(v)}
            docs.append(Document(f"{doc_id}:{key}", text, str(path), self.format, metadata))
        return docs


@register
class CsvLoader(Loader):
    """One Document per row, rendered as ``column: value`` lines."""

    format = "csv"
    extensions = (".csv",)

    def load(self, path: Path, doc_id: str) -> list[Document]:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return [
            Document(
                f"{doc_id}:row{n}",
                "\n".join(f"{k}: {v}" for k, v in row.items()),
                str(path),
                self.format,
                {**row, "table": path.stem, "row": n},
            )
            for n, row in enumerate(rows, start=1)
        ]


@register
class PdfLoader(Loader):
    """One Document per page, so every chunk can cite its page number."""

    format = "pdf"
    extensions = (".pdf",)

    def load(self, path: Path, doc_id: str) -> list[Document]:
        reader = PdfReader(str(path))
        docs = []
        for n, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        f"{doc_id}:p{n}", text, str(path), self.format,
                        {"page": n, "pages": len(reader.pages)},
                    )
                )
        return docs


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _render(value: Any) -> str:
    """Flatten nested JSON into one readable line."""
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_render(v)}" for k, v in value.items())
    if isinstance(value, list):
        separator = "; " if any(isinstance(v, (dict, list)) for v in value) else ", "
        return separator.join(_render(v) for v in value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "" if value is None else str(value)
