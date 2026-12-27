# Arabic Search Lab

How much can spelling normalization change Arabic search results? Compare two BM25 indexes, try hybrid retrieval through FastAPI, or connect a local Ollama model for retrieval-augmented generation (RAG).

## Quick start: offline BM25

```sh
python search.py "اعدادات"
python search.py --evaluate queries.json
python -m unittest
```

Python 3.10+ with no external dependencies. Use a UTF-8 terminal.

The baseline applies Unicode NFKC and case folding. The second index also removes tatweel and common vowel marks, folds alef variants and alif maqsura, and converts Arabic-Indic digits. For example, `اعدادات` now matches `إعدادات`. Folding can merge distinct words such as `على` and `علي`.

## Hybrid search and cited answers

Use Python 3.12. The first launch downloads a pinned, quantized multilingual E5-small model. The API indexes the eight fictional campus notices in `docs.json` in an in-memory Qdrant collection. Replace those notices and restart to try your own corpus.

```sh
python -m pip install -r requirements-api.txt
python check_api.py
python report.py
uvicorn service:app
```

Open `http://127.0.0.1:8000/docs` and try `POST /ask` with `{"query":"متى تفتح المكتبة؟"}`. Open `comparison.html` for saved results from nine example queries.

```sh
docker build -t arabic-search .
docker run --rm -p 127.0.0.1:8000:8000 arabic-search
```

The service reranks up to 20 results per retriever using reciprocal rank fusion (k=60). Dense candidates require cosine similarity of at least 0.8. This heuristic can still return unrelated passages. E5 inputs truncate at 512 tokens.

By default the answer quotes the top passage and returns its ID and text. For generation, start Ollama with an installed Arabic-capable model and set `OLLAMA_MODEL` to its name before starting the API. `OLLAMA_URL` defaults to `http://localhost:11434`; for Docker Desktop use `http://host.docker.internal:11434`. The model receives the question and up to three passages. Unknown citation IDs trigger HTTP 502. Valid IDs do not guarantee factual support. Keep this unauthenticated demo local.

## Real questions: TyDi QA

[Benchmark run](https://github.com/Mena-213/arabic-search-lab/actions/runs/52132089793) on 921 questions and 842 unique passages:

| BM25 index | Hit@1 | MRR@5 |
| --- | ---: | ---: |
| Baseline | 74.05% | 0.7913 |
| Arabic normalization | 76.44% | 0.8150 |
| Normalized BM25 + E5 | 85.45% | 0.9004 |

The [hybrid run](https://github.com/Mena-213/arabic-search-lab/actions/runs/52137217755) placed the annotated passage first for 787 of 921 questions, compared with 704 for normalized BM25. This closed collection contains only validation passages.

Normalization put the annotated passage first for 22 additional questions overall. To reproduce on GitHub, choose **Actions → Tests → Run workflow**.

```sh
python -m pip install pyarrow==27.0.0
python tydi.py
```

For the three-way comparison install the API dependencies and run `python tydi.py --hybrid`. A manual GitHub Actions run saves `metrics.json` and `comparison.html` as artifacts. Pushes run the CLI tests and a Docker API check. Generation quality is unmeasured.

Use Python 3.12. The script downloads the [TyDi QA Gold Passage validation split](https://huggingface.co/datasets/google-research-datasets/tydiqa) and checks its SHA-256 digest. It selects Arabic questions, indexes distinct Wikipedia passages, and treats the annotated context for each question as its target. Exact duplicate passages share a document ID. The index contains no question text or answer labels.

This is a derived retrieval task on a small pool of known passages. Other passages may also answer a question. The metrics measure recovery of the annotated passage, separate from the official question-answering scores. Source: Clark et al., [TyDi QA](https://aclanthology.org/2020.tacl-1.30/).

## Synthetic spelling examples

The eight fictional campus notices and nine hand-written queries deliberately test spelling variants. Each query has one relevant document. Hit@1 measures first-place matches. MRR@5 averages reciprocal ranks, assigning zero to misses.

| Index | Hit@1 | MRR@5 |
| --- | ---: | ---: |
| Baseline | 3/9 | 0.333 |
| Normalized | 8/9 | 0.889 |

Both indexes miss `مصاريف` because the notice uses `الرسوم`. BM25 here requires shared tokens. These examples illustrate behavior; performance on real search traffic remains unmeasured.

## Try another corpus

Run `python search.py --docs notices.json --evaluate cases.json`. Supply UTF-8 JSON arrays following [docs.json](docs.json) and [queries.json](queries.json). Use unique string IDs. Each index stores posting lists in memory, scores each distinct query term once, and resolves ties by document ID.
