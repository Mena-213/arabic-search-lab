# Arabic Search Lab

How much can spelling normalization change Arabic search results? This offline Python tool runs the same query against two BM25 indexes and prints the top five matches from each.

```sh
python search.py "اعدادات"
python search.py --evaluate queries.json
python -m unittest
```

Python 3.10+ with no external dependencies. Use a UTF-8 terminal.

The baseline applies Unicode NFKC and case folding. The second index also removes tatweel and common vowel marks, folds alef variants and alif maqsura, and converts Arabic-Indic digits. For example, `اعدادات` now matches `إعدادات`. Folding can merge distinct words such as `على` and `علي`.

## Real questions: TyDi QA

[Benchmark run](https://github.com/Mena-213/arabic-search-lab/actions/runs/52132089793) on 921 questions and 842 unique passages:

| BM25 index | Hit@1 | MRR@5 |
| --- | ---: | ---: |
| Baseline | 74.05% | 0.7913 |
| Arabic normalization | 76.44% | 0.8150 |

Normalization put the annotated passage first for 22 additional questions overall. To reproduce on GitHub, choose **Actions → Tests → Run workflow**.

```sh
python -m pip install pyarrow==27.0.0
python tydi.py
```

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
