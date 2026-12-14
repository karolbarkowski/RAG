"""Command line entry point.

    ragdemo ask "how long do I have to return an item?"
    ragdemo ask "TS-1042" -k 3 --chunker text=fixed,size=80
    ragdemo ask "something warm for a rainy hike" --only vector
    ragdemo ask "which products use fabric from Norway?"      knowledge graph
    ragdemo ask "how many TS-1042 are in stock?"              SQL
    ragdemo ask "what's the status of ORD-10064?" --audience public    restricted files closed
    ragdemo ask                                 interactive: one start-up, many prompts
    ragdemo eval                                score the pipeline on eval/questions.yaml
    ragdemo eval --chunker text=fixed,size=80   ... with another chunking strategy
    ragdemo serve                               visual explorer at http://127.0.0.1:8000
    ragdemo products "a warm navy jacket under €150 for a rainy hike"    product search
    ragdemo index                               (re)build the indexes
    ragdemo chunks --show 3 --format pdf        inspect how the corpus is chunked

Every command accepts --config and --chunker FORMAT=STRATEGY[,param=int...].
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

from ragdemo.chunking import available_strategies
from ragdemo.chunking.base import word_count
from ragdemo.indexing import build_indexes
from ragdemo.loaders import load_directory
from ragdemo.pipeline import Pipeline
from ragdemo.settings import Settings


def parse_override(value: str) -> tuple[str, dict]:
    """'text=fixed,size=80,overlap=10' -> ('text', {'strategy': 'fixed', 'size': 80, ...})"""
    try:
        fmt, rest = value.split("=", 1)
        strategy, *params = rest.split(",")
        spec: dict = {"strategy": strategy}
        for param in params:
            key, raw = param.split("=", 1)
            spec[key] = int(raw)
        return fmt, spec
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"'{value}' is not FORMAT=STRATEGY[,param=int...], e.g. text=fixed,size=80"
        ) from None


def load_settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_yaml(args.config)
    for fmt, spec in args.chunker:
        settings = settings.with_chunker(fmt, spec)
    return settings


def cmd_chunks(args: argparse.Namespace) -> None:
    settings = load_settings(args)
    config = settings.chunking
    docs = load_directory(settings.data_dir)
    if not docs:
        sys.exit(f"No supported files found under '{settings.data_dir}'")
    chunks = settings.chunk(docs)

    doc_counts: dict[str, int] = defaultdict(int)
    for doc in docs:
        doc_counts[doc.format] += 1
    sizes: dict[str, list[int]] = defaultdict(list)
    for chunk in chunks:
        sizes[chunk.metadata["format"]].append(word_count(chunk.text))

    print(f"chunking config {config.fingerprint()}\n")
    print(f"{'format':<7}{'strategy':<42}{'docs':>6}{'chunks':>8}{'avg words':>11}{'max words':>11}")
    for fmt in sorted(doc_counts):
        spec = dict(config.spec_for(fmt))
        label = spec.pop("strategy") + "".join(f" {k}={v}" for k, v in spec.items())
        s = sizes[fmt]
        print(f"{fmt:<7}{label:<42}{doc_counts[fmt]:>6}{len(s):>8}"
              f"{sum(s) / len(s):>11.0f}{max(s):>11}")

    if args.show:
        shown = [c for c in chunks if args.format in (None, c.metadata["format"])]
        for chunk in shown[: args.show]:
            print(f"\n--- {chunk.id}  ({word_count(chunk.text)} words)")
            print(chunk.text)


def cmd_index(args: argparse.Namespace) -> None:
    settings = load_settings(args)
    chunks, retrievers = build_indexes(settings)
    names = ", ".join(r.name for r in retrievers)
    print(f"indexed {len(chunks)} chunks ({names}) -> {settings.index_dir}")


def cmd_eval(args: argparse.Namespace) -> None:
    from ragdemo.evaluation import evaluate, load_questions, report

    settings = load_settings(args)
    pipeline = Pipeline.open(settings)
    results = evaluate(pipeline, load_questions(args.questions))
    print(f"index {settings.index_id}, chunking config {settings.chunking.fingerprint()}")
    print(report(results, failures=not args.no_failures))


def cmd_serve(args: argparse.Namespace) -> None:
    from ragdemo.web.server import serve

    pipeline = Pipeline.open(load_settings(args))
    pipeline.warm_up()
    serve(pipeline, args.port)


def cmd_ask(args: argparse.Namespace) -> None:
    settings = load_settings(args)
    pipeline = Pipeline.open(settings, rebuild=args.rebuild)
    if not args.quiet:
        pipeline.warm_up()  # so the trace times the stages, not the model start-up

    if args.prompt is not None:
        answer(pipeline, args.prompt, args)
        return

    # Interactive mode: libraries and the embedding model are loaded once, so
    # every prompt after the first is answered immediately.
    print("Type a prompt and press Enter. An empty line quits.")
    while True:
        try:
            prompt = input("\nprompt> ").strip()
        except EOFError:
            break
        if not prompt:
            break
        answer(pipeline, prompt, args)


def cmd_products(args: argparse.Namespace) -> None:
    from ragdemo.products.search import ProductSearch

    search = ProductSearch(load_settings(args))
    search.warm_up()
    prompts = [args.prompt] if args.prompt is not None else None
    if prompts is None:
        print("Type a prompt and press Enter. An empty line quits.")
    while True:
        if prompts is not None:
            if not prompts:
                break
            prompt = prompts.pop()
        else:
            try:
                prompt = input("\nprompt> ").strip()
            except EOFError:
                break
            if not prompt:
                break
        result = search.run(prompt, filters=not args.no_filters, vector=not args.no_vector,
                            relax=not args.no_relax, k=args.k)
        if not args.quiet:
            print_product_trace(result)
            print("\n=== augmented prompt ===")
        print(result.prompt)


def print_product_trace(result) -> None:
    intent = result.intent
    print("=== product search trace ===")
    for c in intent.constraints:
        note = ", vague" if c.vague else ""
        print(f'intent: "{c.words}" -> {c.label}  ({c.rule}{note})')
    if intent.sort:
        print(f'intent: "{intent.sort.words}" -> order: {intent.sort.rule}')
    print(f'intent: text for vector search: "{intent.semantic}"' if intent.semantic
          else "intent: no text left for vector search")
    for n, attempt in enumerate(result.attempts):
        head = "sql" if n == 0 else f"sql retry {n}, {attempt.note}"
        used = "  <- used" if attempt.accepted and len(result.attempts) > 1 else ""
        print(f"{head}: {attempt.count} product(s){used}")
        for line in attempt.query.display.splitlines():
            print(f"    {line}")
    if result.vector_ran:
        best = sorted(result.similarity.items(), key=lambda kv: -kv[1])[:3]
        print("vector: best matches " + ", ".join(f"{pid} {sim:.3f}" for pid, sim in best))
    print(f"combine: {result.how}")
    for pick in result.picks:
        sim = f"{pick.similarity:.3f}" if pick.similarity is not None else "    -"
        print(f"  {pick.rank}. {sim}  {pick.product['id']}  {pick.product['name']}  €{pick.product['price_eur']:g}")
    total = sum(result.timings.values())
    print(f"time: {total * 1000:.0f} ms")


def answer(pipeline: Pipeline, prompt: str, args: argparse.Namespace) -> None:
    settings = pipeline.settings
    try:
        result = pipeline.run(
            prompt, args.k, args.only, gate=not args.no_gate, rerank=not args.no_rerank,
            guard=not args.no_guard, diversity=not args.no_diversity, audience=args.audience,
        )
    except ValueError as error:
        sys.exit(str(error))

    if not args.quiet:
        print_trace(result, settings)
        print("\n=== augmented prompt ===")
    print(result.prompt)


def print_trace(result, settings: Settings) -> None:
    print(f"=== retrieval trace (index {settings.index_id}) ===")
    if result.excluded:
        print(f"access: closed to this audience: {', '.join(result.excluded)}")

    gate = result.gate
    if gate is None:
        print("gate: off")
    else:
        verdict = "retrieve" if gate.retrieve else "skip retrieval"
        print(
            f"gate: {verdict}  (retrieve {gate.retrieve_score:.2f} vs skip {gate.skip_score:.2f}; "
            f'closest example: "{gate.closest_example}")'
        )
        if result.gate_overridden:
            print("      overridden: the prompt names something in the catalog")
        elif not gate.retrieve:
            print("the prompt is passed through unchanged")
            return

    route = result.route
    found = ", ".join(f"{e.type} {e.name}" for e in route.entities) or "none"
    print(f"router: entities found: {found}")
    for name, reason in route.structured.items():
        count = sum(1 for fact in result.facts if fact.retriever == name)
        print(f"router: {name} runs ({reason}) -> {count} fact(s)")
    for name in route.skipped:
        print(f"router: {name} not needed")

    names = list(result.per_retriever)
    for name, hits in result.per_retriever.items():
        best = f", best score {hits[0].score:.2f}" if hits else ""
        print(f"{name}: {len(hits)} candidates{best}")
    if result.reranked:
        print(
            f"reranker: scored {result.reranked} fused candidates, "
            f"kept those at or above {settings.rerank_min_score}"
        )
    elif names:
        print("reranker: off")

    for item in result.removed:
        if item.reason == "injection":
            print(f'guard: removed {item.hit.chunk.id} (contains "{item.detail}")')
        else:
            print(
                f"duplicates: removed {item.hit.chunk.id} "
                f"({item.overlap:.0%} of its words are already in {item.detail})"
            )
    total = sum(result.timings.values())
    slowest = max(result.timings, key=result.timings.get)
    print(
        f"time: {total * 1000:.0f} ms, of which {slowest} "
        f"{result.timings[slowest] * 1000:.0f} ms"
    )

    used = {hit.chunk.id for hit in result.context}
    if result.facts:
        print("\nfacts from structured retrievers (placed first in the context):")
        for fact in result.facts:
            note = "" if fact.chunk.id in used else "  (dropped: over context budget)"
            print(f"    {fact.chunk.id}{note}")
            if args_sql := fact.chunk.metadata.get("sql"):
                for statement in args_sql:
                    print(f"        SQL: {statement}")

    if not result.hits:
        if not result.facts:
            print("\nnothing relevant found; the prompt is passed through unchanged")
        elif names:
            print("\nno text chunk was relevant enough")
        return

    print("\n    rerank   fused" + "".join(f"{n:>8}" for n in names) + "  chunk")
    for rank, hit in enumerate(result.hits, start=1):
        score = f"{hit.rerank_score:7.2f}" if hit.rerank_score is not None else "      -"
        ranks = "".join(
            f"{'#' + str(hit.ranks[n]) if n in hit.ranks else '-':>8}" for n in names
        )
        note = "" if hit.chunk.id in used else "  (dropped: over context budget)"
        print(f"{rank:>2}. {score}{'#' + str(hit.fused_rank):>8}{ranks}  {hit.chunk.id}{note}")


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config/default.yaml")
    common.add_argument(
        "--chunker", type=parse_override, action="append", default=[],
        metavar="FORMAT=STRATEGY[,param=int...]",
        help=f"override one format's strategy; strategies: {', '.join(available_strategies())}",
    )

    parser = argparse.ArgumentParser(prog="ragdemo")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", parents=[common], help="augment a prompt with retrieved context")
    ask.add_argument("prompt", nargs="?", help="omit to enter prompts interactively")
    ask.add_argument("-k", type=int, help="number of chunks to retrieve")
    ask.add_argument(
        "--only", action="append", metavar="RETRIEVER",
        help="use only this retriever (bm25, vector, graph, sql); repeat to combine. Default: all",
    )
    ask.add_argument("--no-gate", action="store_true", help="always retrieve")
    ask.add_argument("--no-rerank", action="store_true", help="keep the fused order")
    ask.add_argument("--no-guard", action="store_true", help="do not filter injected instructions")
    ask.add_argument("--no-diversity", action="store_true", help="keep near-duplicate chunks")
    ask.add_argument(
        "--audience", help="who is asking: staff sees every file, anyone else not the restricted ones"
    )
    ask.add_argument("--rebuild", action="store_true", help="rebuild the indexes first")
    ask.add_argument("--quiet", action="store_true", help="print only the augmented prompt")
    ask.set_defaults(func=cmd_ask)

    index = sub.add_parser("index", parents=[common], help="(re)build the indexes")
    index.set_defaults(func=cmd_index)

    chunks = sub.add_parser("chunks", parents=[common], help="show how the corpus is chunked")
    chunks.add_argument("--show", type=int, default=0, metavar="N", help="print the first N chunks")
    chunks.add_argument("--format", help="with --show, only chunks from this format")
    chunks.set_defaults(func=cmd_chunks)

    evaluate = sub.add_parser("eval", parents=[common], help="score the pipeline on known questions")
    evaluate.add_argument("--questions", default="eval/questions.yaml")
    evaluate.add_argument("--no-failures", action="store_true", help="omit the list of failures")
    evaluate.set_defaults(func=cmd_eval)

    products = sub.add_parser(
        "products", parents=[common], help="search the product catalog: SQL filters + vector ranking"
    )
    products.add_argument("prompt", nargs="?", help="omit to enter prompts interactively")
    products.add_argument("-k", type=int, help="number of products kept (default 5)")
    products.add_argument("--no-filters", action="store_true", help="vector search on the whole prompt")
    products.add_argument("--no-vector", action="store_true", help="SQL filters only")
    products.add_argument("--no-relax", action="store_true", help="never drop a requirement")
    products.add_argument("--quiet", action="store_true", help="print only the augmented prompt")
    products.set_defaults(func=cmd_products)

    web = sub.add_parser("serve", parents=[common], help="open the visual pipeline explorer")
    web.add_argument("--port", type=int, default=8000)
    web.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
