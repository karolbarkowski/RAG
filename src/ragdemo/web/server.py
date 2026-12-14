"""A small local web server for the pipeline explorer.

Standard library only. It listens on 127.0.0.1, serves one HTML page and
answers a handful of JSON requests by calling ``ragdemo.explain``.

    GET  /                      the explorer page
    GET  /api/files             corpus files and chunking strategies
    GET  /api/file?path=        one file: raw text and the Documents loaded from it
    GET  /api/chunk?doc=&strategy=&size=&overlap=    chunk one Document
    GET  /api/map               2-D map of all chunk embeddings
    POST /api/trace             {"prompt": ..., "gate": bool, "rerank": bool, "guard": bool,
                                 "diversity": bool, "audience": "staff"|"public", "only": [...]}

    GET  /products              the product search explorer
    POST /api/products          {"prompt": ..., "filters": bool, "vector": bool, "relax": bool}
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ragdemo import explain
from ragdemo.pipeline import Pipeline

_PAGE = Path(__file__).with_name("index.html")
_PRODUCTS_PAGE = Path(__file__).with_name("products.html")


def make_handler(pipeline: Pipeline) -> type[BaseHTTPRequestHandler]:
    explainer = explain.Explainer(pipeline)
    settings = pipeline.settings
    lock = threading.Lock()  # the models and the SQLite connection are shared
    products: list = []  # the product search, created on first use

    def product_trace(prompt: str, request: dict) -> dict:
        if not products:
            from ragdemo.products.search import ProductSearch
            from ragdemo.products.trace import ProductExplainer

            search = ProductSearch(settings)
            search.warm_up()
            products.append(ProductExplainer(search))
        return products[0].trace(
            prompt,
            filters=bool(request.get("filters", True)),
            vector=bool(request.get("vector", True)),
            relax=bool(request.get("relax", True)),
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the console quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _answer(self, produce) -> None:
            try:
                with lock:
                    data = produce()
            except KeyError as error:
                self._json({"error": f"not found: {error.args[0]}"}, 404)
            except (ValueError, TypeError) as error:
                self._json({"error": str(error)}, 400)
            else:
                self._json(data)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                self._send(200, _PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/products":
                self._send(200, _PRODUCTS_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/files":
                self._answer(lambda: explain.list_files(settings))
            elif url.path == "/api/file":
                self._answer(lambda: explain.describe_file(settings, query.get("path", "")))
            elif url.path == "/api/chunk":
                self._answer(lambda: explain.chunk_document(
                    settings,
                    query.get("doc", ""),
                    query.get("strategy", "recursive"),
                    int(query.get("size", 200)),
                    int(query.get("overlap", 0)),
                ))
            elif url.path == "/api/map":
                self._answer(explainer.embedding_map)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path not in ("/api/trace", "/api/products"):
                self._json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                prompt = str(request["prompt"]).strip()
            except (ValueError, KeyError):
                self._json({"error": "send JSON with a 'prompt'"}, 400)
                return
            if not prompt:
                self._json({"error": "the prompt is empty"}, 400)
                return
            if path == "/api/products":
                self._answer(lambda: product_trace(prompt, request))
                return
            self._answer(lambda: explainer.trace(
                prompt,
                only=request.get("only") or None,
                gate=bool(request.get("gate", True)),
                rerank=bool(request.get("rerank", True)),
                guard=bool(request.get("guard", True)),
                diversity=bool(request.get("diversity", True)),
                audience=request.get("audience") or None,
            ))

    return Handler


def serve(pipeline: Pipeline, port: int = 8000) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(pipeline))
    print(f"pipeline explorer: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    print(f"product search:    http://127.0.0.1:{port}/products", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
