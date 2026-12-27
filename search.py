"""Small, inspectable BM25 index for Arabic documents."""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def tokens(text, normalize=True):
    text = unicodedata.normalize("NFKC", text).casefold()
    if normalize:
        text = re.sub(r"[\u0640\u064b-\u0652\u0670]", "", text)
        text = text.translate(str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩", "ااااي0123456789"))
    return re.findall(r"[\w\u064b-\u0652\u0670]+", text)


class Index:
    def __init__(self, documents, normalize=True):
        self.normalize = normalize
        self.docs = {}
        self.lengths = {}
        self.postings = defaultdict(list)
        for doc in documents:
            key, text = doc["id"], doc["text"]
            if not isinstance(key, str) or not key or key in self.docs:
                raise ValueError(f"Invalid or repeated document ID: {key!r}")
            words = tokens(text, normalize)
            if not words:
                raise ValueError(f"Empty document: {key}")
            self.docs[key] = text
            self.lengths[key] = len(words)
            for word, count in Counter(words).items():
                self.postings[word].append((key, count))
        if not self.docs:
            raise ValueError("Empty corpus")
        self.average = sum(self.lengths.values()) / len(self.docs)

    def rank(self, query):
        scores = Counter()
        k1, b = 1.2, 0.75
        for word in dict.fromkeys(tokens(query, self.normalize)):
            hits = self.postings.get(word, ())
            idf = math.log((len(self.docs) + 1) / (len(hits) + 0.5))
            for key, count in hits:
                penalty = k1 * (1 - b + b * self.lengths[key] / self.average)
                scores[key] += idf * count * (k1 + 1) / (count + penalty)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def evaluate(index, cases):
    if not cases:
        raise ValueError("Empty evaluation set")
    ranks = []
    for case in cases:
        target = case["relevant"]
        if target not in index.docs:
            raise ValueError(f"Unknown target: {target}")
        results = index.rank(case["query"])[:5]
        ranks.append(next((i for i, (key, _) in enumerate(results, 1) if key == target), 0))
    return {
        "queries": len(ranks),
        "hit@1": ranks.count(1) / len(ranks),
        "mrr@5": sum(1 / r for r in ranks if r) / len(ranks),
    }


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path(__file__).with_name("docs.json"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("query", nargs="?")
    mode.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    docs = load(args.docs)
    for normalize in (False, True):
        index = Index(docs, normalize)
        print("Normalized" if normalize else "Baseline")
        if args.evaluate:
            print(json.dumps(evaluate(index, load(args.evaluate))))
        else:
            for key, score in index.rank(args.query)[:5]:
                print(f"{score:.3f}  {key}  {index.docs[key]}")
