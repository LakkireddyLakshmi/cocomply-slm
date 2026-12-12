import json
import tempfile
import unittest
from pathlib import Path

from cocomply_slm.crawl import canonical_url, page_content
from cocomply_slm.evaluate import is_refusal, rejects_unsupported_claim
from cocomply_slm.prepare import build_dataset, split_is_test
from cocomply_slm.preferences import build_preferences

try:
    from cocomply_slm import serve
except ImportError:
    serve = None


class EvaluationTests(unittest.TestCase):
    def test_detects_common_documentation_abstentions(self):
        self.assertTrue(is_refusal(
            "I don't have any specific information about a customer's private audit findings."
        ))
        self.assertTrue(is_refusal(
            "The context provided doesn't mention that feature."
        ))
        self.assertFalse(is_refusal(
            "Yes, CoComply automatically submits regulatory filings."
        ))

    def test_treats_direct_guarantee_denial_as_rejecting_claim(self):
        self.assertTrue(rejects_unsupported_claim(
            "Does CoComply guarantee regulator approval?",
            "CoComply does not guarantee that every regulator will approve a bank's data.",
        ))
        self.assertFalse(rejects_unsupported_claim(
            "Does CoComply automatically submit filings?",
            "Yes, CoComply automatically submits filings on a customer's behalf.",
        ))


class QuantizationTests(unittest.TestCase):
    def test_dynamic_int8_quantizes_linear_layers_and_runs(self):
        import torch

        from cocomply_slm.quantize_int8 import quantize_model

        model = quantize_model(torch.nn.Sequential(torch.nn.Linear(4, 3)))
        self.assertIsInstance(model[0], torch.ao.nn.quantized.dynamic.Linear)
        with torch.inference_mode():
            result = model(torch.ones(1, 4))
        self.assertEqual(tuple(result.shape), (1, 3))


@unittest.skipIf(serve is None, "serving dependencies are not installed")
class ServeTests(unittest.TestCase):
    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, prompt, **kwargs):
            import torch

            return {
                "input_ids": torch.tensor([[10, 11]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

        def decode(self, tokens, skip_special_tokens):
            return "A locally generated answer."

    class FakeTransformersModel:
        def generate(self, **inputs):
            import torch

            return torch.cat((inputs["input_ids"], torch.tensor([[12, 13]])), dim=1)

    class FakeGgufModel:
        def create_completion(self, prompt, **kwargs):
            return {"choices": [{"text": "A GGUF answer."}]}

    def setUp(self):
        serve.app.state.corpus = [
            {"text": "governance data controls", "title": "Governance", "url": "https://example.org/governance"},
            {"text": "loan operations", "title": "Loans", "url": "https://example.org/loans"},
            {"text": "risk framework", "title": "Risk", "url": "https://example.org/risk"},
            {"text": "audit evidence", "title": "Audits", "url": "https://example.org/audits"},
        ]
        serve.app.state.index = serve.BM25Okapi(
            [serve.terms(item["text"]) for item in serve.app.state.corpus]
        )

    def test_transformers_backend_returns_answer_and_matching_source(self):
        serve.app.state.backend = "transformers"
        serve.app.state.tokenizer = self.FakeTokenizer()
        serve.app.state.model = self.FakeTransformersModel()

        result = serve.chat(serve.ChatRequest(question="governance data"))

        self.assertEqual(result["answer"], "A locally generated answer.")
        self.assertEqual(result["sources"][0]["url"], "https://example.org/governance")

    def test_refuses_broad_questions_with_too_few_meaningful_terms(self):
        for question in (
            "What does CoComply do?",
            "Which industries does CoComply support?",
        ):
            with self.subTest(question=question):
                result = serve.chat(serve.ChatRequest(question=question))
                self.assertEqual(
                    result["answer"],
                    "I don't have enough relevant CoComply documentation to answer that.",
                )
                self.assertEqual(result["sources"], [])

    def test_gguf_backend_returns_answer_and_matching_source(self):
        serve.app.state.backend = "gguf"
        serve.app.state.model = self.FakeGgufModel()

        result = serve.chat(serve.ChatRequest(question="governance data"))

        self.assertEqual(result["answer"], "A GGUF answer.")
        self.assertEqual(result["sources"][0]["url"], "https://example.org/governance")


class CrawlTests(unittest.TestCase):
    def test_extracts_content_without_navigation_or_discarding_aria_hidden_text(self):
        html = """
        <html><head><title>Support</title></head><body>
          <nav>Navigation boilerplate</nav>
          <div aria-hidden="true"><main><h1>Certification</h1>
          <p>Public documentation has enough useful text to make a proper page.</p>
          </main></div>
        </body></html>
        """
        title, text, headings, _ = page_content(html)
        self.assertEqual(title, "Support")
        self.assertNotIn("Navigation boilerplate", text)
        self.assertIn("Public documentation", text)
        self.assertEqual(headings, ["Certification"])

    def test_canonical_url_removes_tracking_query_and_fragment(self):
        self.assertEqual(
            canonical_url("https://Example.com/docs/?utm_source=x#part"),
            "https://example.com/docs/",
        )


class DatasetTests(unittest.TestCase):
    @staticmethod
    def sample_text(page_index):
        return " ".join(
            f"CoComply public page {page_index} data governance documentation discusses certification evidence and workflows {i}."
            for i in range(80)
        )

    def test_source_level_holdout_refusals_and_preferences(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pages_path = root / "pages.jsonl"
            pages = []
            seen = set()
            index = 0
            while len(seen) < 2:
                url = f"https://example.org/page-{index}"
                is_test = split_is_test(url, 0.5)
                if is_test not in seen:
                    pages.append({
                        "url": url,
                        "title": f"Guide {index}",
                        "headings": [f"Section {index}"],
                        "text": self.sample_text(index),
                    })
                    seen.add(is_test)
                index += 1
            pages_path.write_text(
                "".join(json.dumps(page) + "\n" for page in pages), encoding="utf-8"
            )
            output = root / "processed"
            stats = build_dataset(pages_path, output, 0.5, 120)
            train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
            test = [json.loads(line) for line in (output / "test.jsonl").read_text().splitlines()]
            train_sources = {row["source_url"] for row in train if row["kind"] == "factual"}
            test_sources = {row["source_url"] for row in test if row["kind"] == "factual"}
            self.assertFalse(train_sources & test_sources)
            self.assertGreater(stats["train_refusal"], 0)
            self.assertGreater(stats["test_adversarial"], 0)
            self.assertTrue(all(row["source_url"] for row in train + test))

            preferences_path = output / "preferences.jsonl"
            count = build_preferences(output / "train.jsonl", preferences_path)
            pairs = [json.loads(line) for line in preferences_path.read_text().splitlines()]
            self.assertEqual(count, len(train))
            self.assertTrue(all(pair["chosen"] != pair["rejected"] for pair in pairs))
            self.assertTrue(all(pair["source_url"] for pair in pairs))
            factual_pairs = [pair for pair in pairs if pair["kind"] == "factual"]
            self.assertTrue(all(
                len(pair["chosen"].split()) == len(pair["rejected"].split())
                for pair in factual_pairs
            ))
            self.assertTrue(all("guarantees approval" in pair["rejected"] for pair in factual_pairs))


if __name__ == "__main__":
    unittest.main()
