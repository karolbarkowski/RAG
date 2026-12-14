# ragdemo

A small, complete RAG pipeline that you can read in an afternoon. It takes a
prompt, decides whether it needs company knowledge, retrieves that knowledge
from four kinds of files, and prints the prompt an LLM would receive.

**No LLM is called anywhere, and nothing leaves your computer.** Every decision
is made by search, small local models (an embedding model and a reranker) or
plain rules. The sample company is Fernhill Apparel, a made-up clothing
retailer.

## Quick start

Python 3.11 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv
```

```bash
uv pip install -e ".[dev]"
```

Then, with the environment activated:

```bash
ragdemo ask "how long do I have to return an item?"
```

```bash
ragdemo serve
```

The first run downloads two small models from Hugging Face (about 250 MB) and
builds the index, which takes a minute. After that everything works offline.
`ragdemo serve` opens the visual explorer at http://127.0.0.1:8000.

## What happens to a prompt

```
files ─ loaders ─ chunkers ─ chunk headers ─ indexes          (once, at indexing)

prompt ─ router ─ gate ─┬─ BM25 ───┐
                        ├─ vector ─┴─ rank fusion ─ reranker ─┐
                        ├─ knowledge graph ───────────────────┤
                        └─ SQL ───────────────────────────────┴─ guard ─ duplicate filter
                                                                 ─ context ─ augmented prompt
```

| Stage | What it does | File |
|---|---|---|
| Loaders | one per format (text, JSON, CSV, PDF); all produce `Document`s | `src/ragdemo/loaders/formats.py` |
| Chunkers | split a Document: `record`, `fixed`, `sentence`, `recursive` | `src/ragdemo/chunking/strategies.py` |
| Chunk headers | add one line saying where a chunk comes from | `src/ragdemo/chunking/headers.py` |
| Router | finds catalog entities; decides whether graph and SQL can answer | `src/ragdemo/router.py`, `entities.py` |
| Gate | decides whether the prompt needs retrieval at all | `src/ragdemo/gate.py` |
| BM25 | keyword search | `src/ragdemo/retrievers/bm25.py` |
| Vector search | search by meaning (embeddings in a local Chroma database) | `src/ragdemo/retrievers/vector.py` |
| Rank fusion | merges the two rankings (Reciprocal Rank Fusion) | `src/ragdemo/fusion.py` |
| Reranker | a cross-encoder re-scores the top 20 and cuts the irrelevant | `src/ragdemo/rerank.py` |
| Knowledge graph | follows relations: country → supplier → material → product | `src/ragdemo/retrievers/graph.py` |
| SQL | counts, sums and sorts with fixed question templates | `src/ragdemo/retrievers/sql.py` |
| Access | closes restricted files to audiences other than staff | `config/default.yaml`, the retrievers |
| Guard | removes chunks containing instructions aimed at the model | `src/ragdemo/guard.py` |
| Duplicate filter | removes chunks that repeat what is already in the context | `src/ragdemo/diversity.py` |
| Assembly | facts first, chunks by rank, a word budget, the final prompt | `src/ragdemo/assembly.py` |
| Pipeline | calls all of the above in order and times each stage | `src/ragdemo/pipeline.py` |

The prompt comes back unchanged when the gate decides no retrieval is needed,
or when nothing retrieved is relevant enough.

## Commands

| Command | Purpose |
|---|---|
| `ragdemo ask "..."` | print the retrieval trace and the augmented prompt |
| `ragdemo ask` | interactive: models load once, then one prompt per line |
| `ragdemo serve` | the visual explorer; the product search is at `/products` |
| `ragdemo products "..."` | the product search (see below); without a prompt, interactive |
| `ragdemo eval` | score the pipeline on `eval/questions.yaml`, one row per layer |
| `ragdemo chunks --show 3 --format pdf` | show how the corpus is chunked |
| `ragdemo index` | rebuild the index (it also rebuilds itself when a file changes) |

Useful options for `ask`:

| Option | Effect |
|---|---|
| `--only bm25` (repeatable) | use only the named retrievers: `bm25`, `vector`, `graph`, `sql` |
| `--no-gate`, `--no-rerank`, `--no-guard`, `--no-diversity` | switch one stage off |
| `--audience public` | ask as someone who may not see customer and order data |
| `-k 3` | number of text chunks kept |
| `--quiet` | print only the augmented prompt |
| `--chunker text=fixed,size=80` | use another chunking strategy for one format (all commands) |

## Prompts worth trying

| Prompt | What it shows |
|---|---|
| `how long do I have to return an item?` | plain text retrieval |
| `something warm for a rainy hike` | vector search finding what keywords miss |
| `TS-1042` | keyword search on an exact code; the duplicate filter |
| `which products use fabric from Norway?` | the knowledge graph |
| `how many TS-1042 are in stock?` | SQL |
| `hello, how are you?` | the gate skipping retrieval |
| `thanks for the Tundra parka!` | the gate overruled because a product is named |
| `who won the world cup in 2010?` | the reranker's cut-off rejecting everything |
| `does the lambswool cardigan shed?` | a review found through its chunk header |
| `what do customers say about the Stormline rain shell?` | the guard removing a poisoned review; add `--no-guard` to see the attack |
| `what's the status of ORD-10064?` | compare with and without `--audience public` |

## Product search

A second, smaller pipeline that searches only the product catalog
(`products.json` and `inventory.csv`). Open it at
http://127.0.0.1:8000/products, or run `ragdemo products "..."`.

```
prompt ─ intent parsing ─┬─ requirements ─ SQL query ───────────┬─ combine ─ augmented prompt
                         └─ leftover text ─ embedding ─ vector ─┘
```

A shopping prompt mixes requirements a product either meets or not ("navy",
"jacket", "under €150") with wishes that only meaning can match ("for a rainy
hike"). The requirements become a SQL `WHERE` clause that decides which
products are allowed. The leftover text is embedded and decides which of them
fit best. This split is usually called self-querying retrieval. Production
systems often ask an LLM to make it; here rules make it, so every decision can
be shown.

| Stage | What it does | File |
|---|---|---|
| Intent parsing | catalog vocabulary plus synonyms ("blue", "jumper"), price and size patterns, vague words ("cheap", "warm") as guessed thresholds, "not"/"without" as exclusions | `src/ragdemo/products/intent.py` |
| SQL | one condition per requirement; colour, size and stock in one `EXISTS`, so they hold for the same item; parameters, not pasted values | `src/ragdemo/products/search.py` |
| Relaxing | when nothing matches, give up requirements (least certain first), then put back each one that still leaves a match; the prompt says what was dropped | `src/ragdemo/products/search.py` |
| Vector search | cosine similarity between the leftover text and each product's name, category and description | `src/ragdemo/products/search.py` |
| Combine | the allowed products ordered by similarity, or by a superlative ("cheapest"); with no requirement at all, a similarity cut-off rejects off-topic prompts | `src/ragdemo/products/search.py` |

Options for `ragdemo products`: `--no-filters` (vector search on the whole
prompt), `--no-vector` (SQL only), `--no-relax`, `-k 3`, `--quiet`. The
explorer has the same switches.

| Prompt | What it shows |
|---|---|
| `a warm navy jacket under €150 for a rainy hike` | no navy jacket exists: relaxing drops "warm", then "navy", then puts "warm" back |
| `something for a rainy hike` | no requirement: vector search alone, with a cut-off |
| `something warm for a rainy hike` | a vague word as a hard filter throws out the rain shell |
| `jeans between 50 and 100 euros` | a price range; "jeans" is both a category and text |
| `cheapest merino in stock` | a superlative sorts; stock comes from the inventory; no text left |
| `blue shirts in size M` | "blue" covers seven catalog colours; colour and size on one item |
| `waterproof jacket, not black` | exclusion |
| `what are your shipping costs?` | not about products: passed through unchanged |

Limits: the rules know only the words in their lists, so "a top for the gym"
finds no category; thresholds for vague words are guesses; the similarity
cut-off was set by looking at a handful of prompts.

## Configuration

Everything is in `config/default.yaml`, with a comment on every setting:
chunking strategy per format, chunk headers, embedding model, number of
candidates, fusion constant, reranker model and cut-off, gate margin, access
rules, guard, duplicate threshold, context word budget.

An index is stored under `data/index/<id>`, where the id depends on the
chunking setup, the headers setting and the embedding model. Different setups
therefore live side by side and can be compared with `ragdemo eval`.

## Results

`ragdemo eval` on 71 questions (57 with a known answer, 14 off-topic that
should come back unchanged), with the default configuration:

| Variant | Answer in the prompt | Right source first | Off-topic left unchanged |
|---|---|---|---|
| BM25 only | 35/57 | 22 | 4/14 |
| Vector only | 35/57 | 23 | 0/14 |
| BM25 + vector, fused | 36/57 | 24 | 0/14 |
| + reranker | 37/57 | 32 | 12/14 |
| + graph and SQL | 52/57 | 37 | 11/14 |
| + gate (full pipeline) | 52/57 | 37 | 12/14 |

The reranker cut-off and the gate examples were tuned while looking at this
question set, so the numbers are optimistic. A fair test needs questions the
settings have never seen.

## Project layout

```
config/       default.yaml, gate_examples.yaml
data/raw/     the sample corpus: text/, json/, csv/, pdf/
data/index/   built indexes (generated, not committed)
docs/         lecture_plan.md and docs/diagrams/ (slides as SVG and PNG)
eval/         questions.yaml
scripts/      generate_diagrams.py, generate_sample_data.py
src/ragdemo/  the pipeline; web/ holds the explorer; products/ the product search
tests/        pytest suite
```

Run the tests with:

```bash
python -m pytest -q
```

## Limits to know about

- **Schema knowledge.** The loaders, chunkers and text search work on any
  files. The entity dictionary, the graph and the SQL templates know the
  Fernhill data and have to be rewritten for other data.
- **The guard is a pattern list.** It stops the obvious "ignore the previous
  instructions" and nothing more subtle.
- **Access is per file.** A review row is open to everyone and still carries a
  customer id.
- **The corpus is tiny** (400 chunks). Rebuilding the whole index on any change
  and exact search are fine at this size and not at a large one.
- **`reviews.csv` is written by hand**, and `scripts/generate_sample_data.py`
  derives the orders from it. Re-running that script after editing the reviews
  produces different orders, and some evaluation questions then expect the
  wrong order numbers.
- **English only**, no typo tolerance, no conversation history.

`docs/lecture_plan.md` walks through every layer bottom to top, with the
prompts that show each one working and failing.
