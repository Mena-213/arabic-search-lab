"""Arabic retrieval and optional local answer generation."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from search import Index, load, tokens

ROOT = Path(__file__).parent


class Hybrid(Index):
    def __init__(self, documents):
        super().__init__(documents)
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from qdrant_client import QdrantClient, models

        def model_file(name):
            return hf_hub_download("Xenova/multilingual-e5-small", name,
                                   revision="761b726dd34fb83930e26aab4e9ac3899aa1fa78")

        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.encoder = ort.InferenceSession(model_file("onnx/model_quantized.onnx"),
                                           providers=["CPUExecutionProvider"])
        self.keys = list(self.docs)
        self.db = QdrantClient(":memory:")
        self.db.create_collection("passages", vectors_config=models.VectorParams(
            size=384, distance=models.Distance.COSINE))
        vectors = (self.embed("passage: " + t) for t in self.docs.values())
        self.db.upload_points("passages", (
            models.PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectors)))

    def embed(self, text):
        import numpy as np
        encoded = self.tokenizer.encode(text)
        fields = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask,
                  "token_type_ids": encoded.type_ids}
        inputs = {x.name: np.array([fields[x.name]], dtype=np.int64) for x in self.encoder.get_inputs()}
        return self.encoder.run(None, inputs)[0][0].mean(axis=0)

    def rank(self, query):
        vector = self.embed("query: " + query)
        matches = self.db.query_points("passages", query=vector.tolist(), limit=20).points
        dense = [self.keys[m.id] for m in matches if m.score >= 0.8]
        sparse = [key for key, _ in super().rank(query)[:20]]
        return rerank(sparse, dense)


def rerank(sparse, dense):
    scores = {}
    for ranking in (sparse, dense):
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def generate(query, sources):
    prompt = ("أجب بالعربية اعتماداً فقط على المصادر المرفقة. إذا لم تجد الإجابة أرجع "
              "قائمة فارغة. أعد JSON مع answer و ids لمعرفات المصادر المستخدمة.\n")
    body = {"model": os.environ["OLLAMA_MODEL"], "stream": False, "format": "json",
            "prompt": prompt + json.dumps({"question": query, "sources": sources}, ensure_ascii=False)}
    url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate"
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        result = json.loads(json.load(response)["response"])
    ids = result["ids"]
    if not isinstance(ids, list) or not set(ids).issubset(sources):
        raise ValueError("Invalid citations")
    if not ids:
        return None, {}
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise ValueError("Missing answer")
    return result["answer"], {key: sources[key] for key in ids}


@asynccontextmanager
async def lifespan(app):
    app.state.index = Hybrid(load(ROOT / "docs.json"))
    yield
    app.state.index.db.close()


app = FastAPI(title="Arabic Search Lab", lifespan=lifespan)


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=300)


@app.post("/ask")
def ask(question: Question):
    query = question.query.strip()
    if not tokens(query):
        raise HTTPException(422, "Enter a question")
    index = app.state.index
    hits = index.rank(query)
    sources = {key: index.docs[key] for key, _ in hits[:3]}
    mode = "extractive"
    if sources and os.getenv("OLLAMA_MODEL"):
        try:
            answer, sources = generate(query, sources)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(502, "Generation failed or invalid citations") from exc
        mode = "generated"
    else:
        sources = dict(list(sources.items())[:1])
        answer = next(iter(sources.values()), None)
    return {"mode": mode, "answer": answer, "sources": sources}
