"""Run with python check_api.py after installing the API dependencies."""
import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient

from service import app, rerank
from search import evaluate, load
from service import ROOT


class ApiTests(unittest.TestCase):
    def test_fusion(self):
        self.assertEqual(rerank(["a", "b"], ["c", "b"])[0][0], "b")
        self.assertEqual(rerank([], []), [])

    @patch.dict(os.environ, OLLAMA_MODEL="")
    def test_api(self):
        with TestClient(app) as client:
            metrics = evaluate(app.state.index, load(ROOT / "queries.json"))
            print(metrics)
            self.assertGreaterEqual(metrics["hit@1"], 7 / 9)
            self.assertEqual(client.post("/ask", json={"query": " "}).status_code, 422)
            question = {"query": "متى تفتح المكتبة؟"}
            result = client.post("/ask", json=question).json()
            self.assertEqual(result["answer"], result["sources"]["library"])
            with patch.dict(os.environ, OLLAMA_MODEL="test"), patch("service.urlopen") as mock:
                for citation, expected in [("library", 200), ("unknown", 502)]:
                    data = {"answer": "٨ صباحًا", "ids": [citation]}
                    mock.return_value = BytesIO(json.dumps({"response": json.dumps(data)}).encode())
                    response = client.post("/ask", json=question)
                    self.assertEqual(response.status_code, expected)


if __name__ == "__main__":
    unittest.main()
