"""Evaluate known-passage retrieval using Arabic TyDi QA GoldP validation."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

from search import Index, evaluate

URL = "https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f9119363459acbaf46bf89426ff26c259/secondary_task/validation-00000-of-00001.parquet"


def dataset():
    path = Path("validation.parquet")
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(URL, tmp)
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d":
        raise ValueError("Unexpected validation.parquet. Check the file before running again.")
    docs = {}
    cases = []
    for row in pq.read_table(path).to_pylist():
        if row["id"].startswith("arabic-"):
            key = docs.setdefault(row["context"], row["id"])
            cases.append({"query": row["question"], "relevant": key})
    corpus = [{"id": key, "text": text} for text, key in docs.items()]
    return corpus, cases


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    corpus, cases = dataset()
    metrics = {
        "passages": len(corpus),
        "baseline": evaluate(Index(corpus, False), cases),
        "normalized": evaluate(Index(corpus), cases),
    }
    if args.hybrid:
        from service import Hybrid
        metrics["hybrid"] = evaluate(Hybrid(corpus), cases)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
