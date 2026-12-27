"""Export a self-contained, interactive comparison for static hosting."""
from html import escape
from pathlib import Path

from search import Index, load
from service import Hybrid, ROOT


def report():
    docs = load(ROOT / "docs.json")
    cases = load(ROOT / "queries.json")
    indexes = [Index(docs, False), Index(docs), Hybrid(docs)]
    labels = ["BM25", "Normalized BM25", "Hybrid"]
    hits = [0, 0, 0]
    rows = []
    for case in cases:
        q = case["query"]
        rows.append(f'<details><summary><bdi lang="ar">{escape(q)}</bdi></summary>')
        for i, index in enumerate(indexes):
            ranked = index.rank(q)
            key = ranked[0][0] if ranked else None
            hits[i] += key == case["relevant"]
            text = index.docs.get(key, "—")
            rows.append(f'<p>{labels[i]} · {escape(key or "No match")}</p>'
                        f'<div lang="ar" dir="rtl">{escape(text)}</div>')
        rows.append('</details>')
    scores = " · ".join(f"{name}: {hit}/{len(cases)}" for name, hit in zip(labels, hits))
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arabic Search Lab | Mena Hany</title>
<style>body{margin:5vh auto;padding:0 5%;max-width:42rem;color:#153046;font:17px/1.6 system-ui}
a,details p{color:#006762}summary{cursor:pointer;font-size:1.35rem}
details{border-top:1px solid #ccd9dd;padding:1rem 0}div{font-size:1.25rem}
details p{margin-bottom:0;font-size:.9rem}</style>
<a href="https://mena-213.github.io/">Mena Hany</a> /
<a href="https://github.com/Mena-213/arabic-search-lab">Code and evaluation</a>
<h1>Arabic Search Lab</h1><p>Choose a query to compare the first passage returned by three
retrievers. These saved results use eight fictional campus notices. The nine examples
illustrate spelling and vocabulary differences. They do not measure general accuracy.</p>
<h2>Correct first results</h2><p>""" + scores + "</p>" + "".join(rows) + "</html>"


if __name__ == "__main__":
    Path("comparison.html").write_text(report(), encoding="utf-8")
