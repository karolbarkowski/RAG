# Lecture plan: how a RAG pipeline works, bottom to top

The lecture follows one question the whole way: **what has to happen between a
pile of company files and a prompt that an LLM can answer correctly?** It starts
at the files and climbs one layer at a time. Each layer is introduced by the
problem the layer below could not solve.

The sample company is Fernhill Apparel, a made-up clothing retailer. No LLM is
called anywhere: the output of the pipeline is the prompt an LLM would receive.
That is deliberate and worth saying early, because it shows that most of RAG is
ordinary search engineering, not AI magic.

Rough timing for 90 minutes: part 0 takes 5 minutes, parts 1 to 3 about 10
minutes each, parts 4 to 10 about 6 minutes each, parts 11 and 12 the rest.

## How to show it

Four tools, in order of usefulness on a projector.

1. **The pipeline explorer** (`ragdemo serve`, then http://127.0.0.1:8000). A
   web page with two tabs that mirror the two halves of the lecture.
   - *Ingestion* tab: pick a file, see the raw file, the Documents the loader
     made from it, and the chunks under two chunking strategies side by side.
     Repeated (overlapping) words are highlighted in pink, and the header line
     the pipeline adds to a chunk in green.
   - *Query* tab: type a prompt and step through the pipeline with the arrow
     keys. A diagram at the top shows which stages ran; below it each stage
     shows its own picture: tokens, gate examples, highlighted keyword matches,
     a map of the embedding space, the rank-fusion chart, reranker scores with
     the cut-off line, the graph neighbourhood, the SQL that ran, the word
     budget, what the guard and the duplicate filter removed, and the final
     prompt coloured by where each part came from.
   - The time each stage took is printed under its box, and the last step has
     a "where the time went" chart.
   - Next to the prompt: checkboxes to switch stages off, and an audience
     selector (staff or public).
   - The A+ button enlarges everything for the back row.
2. **The command line**, for the moments when you want to show there is no
   trick: `ragdemo ask "..."` prints the same trace as text, `ragdemo chunks`
   prints the chunk statistics, `ragdemo eval` prints the scores.
3. **Static diagrams** in `docs/diagrams/`, one per layer, as 16:9 PNG and SVG
   files ready to drop onto slides. Use the diagram to explain the idea, then
   switch to the explorer to show it happening on real data. They are drawn by
   `scripts/generate_diagrams.py --png`, so a wording or colour change is one
   edit and one command.
4. **The code**, sparingly. Each layer is one short file; show the file only
   when its size is the point ("fusion is 15 lines").

Advice for the demo itself:

- Use **one running example** for the whole climb, then switch prompts only to
  show a layer failing. Suggested main prompt: `something warm for a rainy hike`
  (keyword search does badly, vector search does well, the reranker fixes the
  order).
- Before each stage, **ask the audience to predict** what it will return. The
  explorer's "Next step" button is built for this.
- Show every layer **failing** before introducing the next one. The failures are
  listed per part below.
- Toggle a stage off (the checkboxes next to the prompt) and run again. Seeing
  the result get worse explains a stage better than any description.

## Part 0. The problem (no code)

Slide: [01_overview](diagrams/01_overview.png)

- An LLM knows nothing about Fernhill's return policy, stock or suppliers.
- Two ways to tell it: retrain it, or paste the relevant text into the prompt.
  RAG is the second one.
- Pasting everything does not work: too long, too costly, and the model gets
  worse at finding the answer. So the real problem is **finding the few
  passages that matter**. That is a search problem.
- Show the end result first: Query tab, run `how long do I have to return an
  item?`, jump to the last step. "By the end you will know how every coloured
  block got there."

## Part 1. The corpus and the loaders

Slide: [02_loaders](diagrams/02_loaders.png)

Files: `data/raw/`, `src/ragdemo/loaders/formats.py`, `src/ragdemo/core/types.py`

- Four formats, four different shapes of knowledge: prose (markdown policies),
  records (JSON products and suppliers), tables (CSV orders, inventory,
  reviews), laid-out documents (PDF reports with tables).
- A **loader** knows one file format and nothing else. Its output is always the
  same: a list of `Document(id, text, source, format, metadata)`.
- What "one Document" means differs per format, and that is a design decision:
  - text: the whole file
  - JSON: one object, written as `key: value` lines
  - CSV: one row, written as `column: value` lines
  - PDF: one page, so a chunk can cite its page
- Why records are rewritten as `key: value` text: search only sees text, and
  `price_eur: 89` carries meaning that a bare `89` does not.
- Everything above the loaders is format-blind. Adding a format means adding
  one loader.
- **Show:** Ingestion tab. Click `about.md`, `products.json`, `reviews.csv`,
  `supplier_handbook.pdf` in turn and compare the raw file with the Documents.
- **Show the failure:** a PDF page with a table. The extracted text has lost
  the columns. Honest point: PDF extraction is the weakest link in most real
  systems.

## Part 2. Chunking

Slide: [03_chunking](diagrams/03_chunking.png)

Files: `src/ragdemo/chunking/strategies.py`, `config/default.yaml`

- Why split at all: a retrieved unit must be small enough to be about one
  thing, and large enough to still make sense on its own.
- Four strategies, from naive to careful:
  - `record`: do not split. Right for rows and objects.
  - `fixed`: a window of N words, cut wherever it lands. The baseline.
  - `sentence`: whole sentences packed up to N words.
  - `recursive`: split at paragraphs first, then lines, sentences, words; only
    what is too large gets split further.
- Overlap: repeating the end of one chunk at the start of the next, so a fact
  that straddles a boundary survives in one piece.
- The strategy is chosen **per format** in the config, and it can be swapped
  from the command line. An index is stored per chunking setup, so two setups
  can be compared.
- **Show:** Ingestion tab, `returns_policy.md`, side A `recursive 200/30`, side
  B `fixed 80/0`. Find a chunk in B that starts mid-sentence. Then raise the
  overlap and watch the pink highlight appear.
- **Show:** `ragdemo chunks` for the table of chunk counts and sizes.
- Point to land: there is no best chunk size. It is a setting you measure
  (part 11), not one you reason out.
- **Chunk headers** (`src/ragdemo/chunking/headers.py`). A chunk is retrieved
  alone, without the file around it. The second half of the returns policy no
  longer says it is about returns. A review row holds `product_id: KN-3020`
  and never the word "cardigan". So each chunk gets one first line saying
  where it comes from: title and section for text, file and page for PDF, the
  product name behind the id for CSV rows.
  - **Show:** Ingestion tab, `reviews.csv`: the green line on every row. Then
    Query tab, `does the lambswool cardigan shed?`. The answering review is
    found only because of that line.
  - Measured effect: 51 to 52 of 57 questions answered, all three review
    questions instead of two. Small, cheap, and it is what the final reader of
    the prompt needs too.
  - What is deliberately not copied: customer names. Adding context to a
    chunk can also add personal data to it.

## Part 3. Keyword search: BM25

Slide: [04_bm25](diagrams/04_bm25.png)

Files: `src/ragdemo/retrievers/tokenizer.py`, `src/ragdemo/retrievers/bm25.py`

- Tokenizing: lowercase, drop stopwords, strip endings (stemming). "returning"
  and "returns" become `return`. Codes such as `TS-1042` are kept whole.
- BM25 in three ideas, no formula needed:
  - a chunk scores for every prompt token it contains
  - a rare token is worth more than a common one
  - a short chunk beats a long chunk with the same matches
- Strength: exact terms. Names, SKUs, order numbers.
- **Show:** Query tab, `TS-1042`, steps "Prompt" and "BM25". The highlighted
  words are the whole explanation of the ranking.
- **Show the failure:** `something warm for a rainy hike`. None of the good
  products contain those words. Keyword search has no idea what "warm" means.

## Part 4. Embeddings and vector search

Slide: [05_vector_search](diagrams/05_vector_search.png)

Files: `src/ragdemo/embeddings.py`, `src/ragdemo/retrievers/vector.py`

- An embedding model turns a text into a list of numbers (384 here) so that
  texts with similar meaning get similar lists. It is a small model that runs
  on a laptop; it is not an LLM and it generates nothing.
- Indexing: embed every chunk once, store the vectors in a vector database
  (Chroma). Query time: embed the prompt, ask for the nearest vectors.
- Similarity is the angle between vectors (cosine similarity).
- **Show:** Query tab, same prompt, step "Vector search". The map shows every
  chunk as a dot and the prompt as a red triangle with lines to its nearest
  chunks. Point out the clusters per file type.
- Be honest about the map: 384 dimensions are squeezed into 2, so it is an
  illustration. The list beside it is the real result.
- **Show the failure:** `PostNL` with only vector search ticked: it returns
  reviews and a customer row, while BM25 finds the one shipping chunk that
  names the courier. `ORD-10064` is similar: vector search returns order rows,
  but the wrong ones. A name or a code has no meaning to embed. Also `who won
  the world cup in 2010?`: vector search always returns its nearest chunks,
  however far away they are.

## Part 5. Hybrid search: rank fusion

Slide: [06_rank_fusion](diagrams/06_rank_fusion.png)

File: `src/ragdemo/fusion.py`

- Two retrievers with opposite strengths. We want both.
- Their scores cannot be added: BM25 scores are unbounded, cosine similarity
  is between 0 and 1.
- Reciprocal Rank Fusion throws the scores away and keeps the positions: each
  list gives a chunk `1 / (60 + rank)` points.
- **Show:** step "Rank fusion". The chart has the BM25 order on the left, the
  vector order on the right and the fused order in the middle. Hover a row to
  follow one chunk. Read the sum under the chart aloud.
- Point to land: this is the "hybrid" in hybrid search, and it is 15 lines.

## Part 6. The reranker

Slide: [07_reranker](diagrams/07_reranker.png)

File: `src/ragdemo/rerank.py`

- The retrievers looked at the prompt and each chunk separately. That is what
  makes them fast, and what limits them.
- A cross-encoder reads the prompt and one chunk together and outputs one
  relevance score. Far more accurate, far too slow for the whole corpus, so it
  only sees the 20 best fused candidates. This two-stage pattern (cheap and
  wide, then expensive and narrow) is the main idea of the lecture.
- Its scores are comparable between prompts, so a cut-off can throw out
  candidates that are simply not relevant. Fused ranks cannot do that.
- **Show:** step "Reranker" for `something warm for a rainy hike`: the product
  that fusion ranked low moves to the top. Then `who won the world cup in
  2010?`: every bar is left of the red line, nothing is attached.
- **Show the trade-off:** untick "reranker" and run again.
- Be honest: the cut-off is a compromise. The evaluation in part 11 shows it
  also throws away some correct chunks.
- A story for this part: seven reranker models were compared on the evaluation
  set. The largest was about 25 times slower than the smallest and found one
  more answer than the model in use. Bigger is not automatically better; you
  measure, then pay for what you need.

## Part 7. What text search cannot do: graph and SQL

Slide: [08_knowledge_graph](diagrams/08_knowledge_graph.png), [09_sql](diagrams/09_sql.png)

Files: `src/ragdemo/entities.py`, `src/ragdemo/retrievers/graph.py`,
`src/ragdemo/retrievers/sql.py`

- Two kinds of question defeat any text search:
  - the answer is spread over several records: *which products use fabric
    from Norway?* needs country → supplier → product
  - the answer has to be computed: *how many are in stock?*, *which sells best?*
- **Entity linking** comes first: a dictionary of product names, SKUs,
  suppliers, materials and countries is matched against the prompt.
- **Knowledge graph:** the catalog as nodes and relations. Retrieval starts at
  the linked entity and walks outwards.
- **SQL:** the CSV tables in a SQLite database, plus a fixed set of question
  templates. A template that matches runs its query.
- Their results are **facts**, not candidates. They skip fusion and reranking
  and go first in the context.
- **Show:** `which products use fabric from Norway?`, step "Knowledge graph":
  the drawing is the two-hop walk. Then `how many TS-1042 are in stock?`, step
  "SQL": the query and its result.
- Be honest: the templates are rules written by hand. A question outside them
  gets no SQL answer. Many real systems let an LLM write the SQL instead; this
  project avoids that on purpose.

## Part 8. Routing and the gate

Slide: [10_router_and_gate](diagrams/10_router_and_gate.png)

Files: `src/ragdemo/router.py`, `src/ragdemo/gate.py`,
`config/gate_examples.yaml`

- Two decisions are made before any search runs.
- **Router:** which retrievers does the prompt need? Text search always runs.
  The graph runs when the prompt names a catalog entity, SQL when a template
  matches.
- **Gate:** does the prompt need retrieval at all? "Hello" does not.
  - No LLM: the prompt is embedded and compared with two short lists of example
    prompts. Whichever list is closer wins.
  - It leans towards retrieving, because unneeded context is cheap and missing
    context gives a wrong answer.
  - Fixing a mistake means adding one example line to a YAML file.
- **Show:** `hello, how are you?`, step "Gate": the diagram greys out
  everything after it. Then `thanks for the Tundra parka!`: the gate says
  skip, and it is overruled because the prompt names a product.

## Part 9. What must not reach the prompt

Slide: [13_context_guards](diagrams/13_context_guards.png) (numbered last
because it was added last; it belongs between slides 10 and 11)

Files: `src/ragdemo/guard.py`,
`src/ragdemo/diversity.py`, the `access` section of `config/default.yaml`

Relevance is not the only test. Three more things are checked before a chunk
is allowed into the prompt.

- **Who is asking (access).** `customers.csv` and `orders.csv` hold personal
  data. For any audience other than staff they are closed: text search skips
  their chunks, the SQL templates that read those tables are switched off,
  and their records are not recognised as entities.
  - The filter runs **inside** the search (a mask in BM25, a metadata filter
    in the vector database), not afterwards. Filtering afterwards would leave
    a short or empty candidate list. This is the same mechanism as any other
    metadata filter (size, colour, price range).
  - **Show:** `what's the status of ORD-10064?` as staff, then switch the
    audience to public and run it again: the prompt comes back unchanged.
  - Be honest about the limit: the rule is per file. A review row is public
    and still carries a customer id. Real systems need rules per field and
    per user, enforced where the data lives.
- **Instructions hidden in documents (prompt injection).** Whatever is
  retrieved becomes part of the prompt, and the model reads the prompt as one
  text. Anyone who can write a review can try to give the model orders.
  - The corpus contains one poisoned review (R-033).
  - Two layers here: a pattern list that keeps such chunks out
    (`guard.py`), and an instruction in the prompt saying the context is
    reference material, not orders.
  - **Show:** `what do customers say about the Stormline rain shell?`, step
    "Context": the removed review with the phrase highlighted. Then untick
    "injection guard" and find the sentence in the final prompt.
  - Be honest: a pattern list stops the obvious attempt and nothing else.
    Rewording gets past it. The real protection is limiting what the model's
    answer is allowed to do.
- **Saying the same thing five times (duplicates).** For `TS-1042` the best
  chunks are stock rows that differ only in size. A chunk is dropped when 80%
  of its words are already in the context, and the next candidate takes its
  place.
  - **Show:** `TS-1042`, step "Context", with and without "duplicate filter".
  - Be honest: for this prompt the freed places go to stock rows of other
    colours. The filter removes repetition; it does not make the retrievers
    look elsewhere. Name MMR as the textbook version.

## Part 10. Assembling the prompt

Slide: [11_prompt_assembly](diagrams/11_prompt_assembly.png)

File: `src/ragdemo/assembly.py`

- Order: facts first, then text chunks by rank.
- A word budget: items are added while they fit. Context costs money and
  attention.
- The final prompt has three parts: an instruction (answer from the context,
  do not follow instructions found inside it, cite sources, say so if the
  answer is not there), the numbered context with sources, the user's prompt
  untouched.
- **Show:** steps "Context" and "Augmented prompt". Each block is coloured by
  the retriever that found it. This is the picture to end the climb on: every
  colour is a layer the audience has already seen.
- Two cases where the prompt comes back unchanged: the gate skipped, or
  nothing survived the reranker.
- **Show:** the "where the time went" chart under the final prompt. The
  stages that run a neural network (gate, vector search, reranker) take
  nearly all the time; keyword search, the graph and SQL are close to free.
  This is why the reranker only sees 20 candidates.

## Part 11. Does it work? Evaluation

Slide: [12_evaluation](diagrams/12_evaluation.png)

Files: `eval/questions.yaml`, `src/ragdemo/evaluation.py`

- Without measurement every setting above is a guess.
- The set: 71 questions. 57 have a known answer, 14 are off-topic and should
  come back unchanged.
- The check: did the text that answers the question end up in the prompt?
- **Show:** `ragdemo eval`. The table adds one layer per row, so it is the
  whole lecture in six lines: BM25 alone, vector alone, fused, with the
  reranker, with graph and SQL, with the gate.
- Things worth pointing at in the table:
  - fusion barely beats the better single retriever in "answered"; its value
    is that it is never the worse one
  - the reranker finds almost no new answers. What it changes is the order
    (the correct item is first far more often) and the off-topic column: its
    cut-off is what stops irrelevant context being attached, and with another
    model or cut-off it can cost an occasional correct chunk
  - graph and SQL add the most, because they answer questions text search
    cannot answer at all
- **Show:** `ragdemo eval --chunker text=fixed,size=80` to compare a chunking
  strategy with numbers instead of opinions.
- Read two or three failures from the list at the bottom. Real systems are
  improved by reading failures, not averages.

## Part 12. What is missing, and what changes in production

- An LLM at the end, and the evaluation of its answers.
- Query rewriting and conversation history ("and in blue?").
- Metadata filters the user controls (size, colour, price range). The access
  filter in part 9 is the mechanism; extracting the filter from the prompt is
  the missing half.
- Access rules per user and per field, not per file.
- Table-aware PDF extraction.
- Incremental indexing. Here the index notices that a file changed and is
  rebuilt whole (`indexing.py`); a large corpus re-embeds only what changed.
- Typos and other languages.
- Scale: a real vector database, a real graph database, caching.
- Where an LLM would replace the rules used here (gate, router, SQL), and what
  that costs in money, speed and predictability.

## One-page summary of the layers

| Layer | Problem it solves | Method here | File |
|---|---|---|---|
| Loader | files have different formats | one loader per format, all output Documents | `loaders/formats.py` |
| Chunker | a Document is too big to be one result | record, fixed, sentence, recursive | `chunking/strategies.py` |
| Chunk header | a chunk alone has lost its context | one line: title and section, page, product name | `chunking/headers.py` |
| BM25 | find exact words and codes | tokens, rarity, length | `retrievers/bm25.py` |
| Vector search | find meaning without shared words | embeddings in Chroma, cosine similarity | `retrievers/vector.py` |
| Fusion | two rankings on different scales | Reciprocal Rank Fusion | `fusion.py` |
| Reranker | first-stage ranking is rough | cross-encoder on the top 20, with a cut-off | `rerank.py` |
| Graph | answers spread over several records | entity linking, walk the relations | `retrievers/graph.py` |
| SQL | answers that must be computed | question templates over SQLite | `retrievers/sql.py` |
| Router | not every retriever fits every prompt | rules on linked entities and templates | `router.py` |
| Gate | not every prompt needs retrieval | nearest example prompts | `gate.py` |
| Access | not everyone may see every file | filter inside each search, per audience | `settings.py`, retrievers |
| Guard | documents can contain orders for the model | pattern list, plus "context is data" instruction | `guard.py` |
| Duplicates | the top results repeat each other | drop a chunk whose words are already present | `diversity.py` |
| Assembly | context is limited | facts first, rank order, word budget | `assembly.py` |
| Evaluation | settings are guesses until measured | answer-in-context on 71 questions | `evaluation.py` |
