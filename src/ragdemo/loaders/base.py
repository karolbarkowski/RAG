"""Loader interface and registry. A loader turns one file into Documents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from ragdemo.core.types import Document

_BY_EXTENSION: dict[str, "Loader"] = {}


def register(cls: type["Loader"]) -> type["Loader"]:
    """Class decorator: routes files with the loader's extensions to it."""
    loader = cls()
    for ext in cls.extensions:
        if ext in _BY_EXTENSION:
            raise ValueError(f"A loader for '{ext}' is already registered")
        _BY_EXTENSION[ext] = loader
    return cls


class Loader(ABC):
    format: ClassVar[str]
    extensions: ClassVar[tuple[str, ...]]

    @abstractmethod
    def load(self, path: Path, doc_id: str) -> list[Document]:
        """Read ``path``. ``doc_id`` is the id (or id prefix) for its documents."""


def supported_extensions() -> list[str]:
    return sorted(_BY_EXTENSION)


def load_file(path: Path, root: Path | None = None) -> list[Document]:
    loader = _BY_EXTENSION.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"No loader for '{path.suffix}'. Supported: {supported_extensions()}")
    doc_id = (path.relative_to(root) if root else path).as_posix()
    return loader.load(path, doc_id)


def load_directory(root: str | Path) -> list[Document]:
    """Load every supported file under ``root``; other files are ignored."""
    root = Path(root)
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in _BY_EXTENSION:
            docs.extend(load_file(path, root))
    return docs
