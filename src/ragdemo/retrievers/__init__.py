from ragdemo.retrievers.base import Retriever, StructuredRetriever
from ragdemo.retrievers.bm25 import BM25Retriever
from ragdemo.retrievers.graph import GraphRetriever
from ragdemo.retrievers.sql import SqlRetriever
from ragdemo.retrievers.vector import VectorRetriever

# Every retriever listed here is built by `ragdemo index` and queried by the pipeline.
RETRIEVERS: list[type[Retriever]] = [BM25Retriever, VectorRetriever, GraphRetriever, SqlRetriever]

__all__ = [
    "RETRIEVERS", "BM25Retriever", "GraphRetriever", "Retriever", "SqlRetriever",
    "StructuredRetriever", "VectorRetriever",
]
