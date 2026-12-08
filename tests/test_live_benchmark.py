import io
import json
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from unittest.mock import patch

import httpx

from benchmark import evaluate_live as benchmark
from router import config


class LiveBenchmarkTests(unittest.TestCase):
    @patch.object(benchmark.httpx, "get")
    @patch.object(benchmark.httpx, "post")
    def test_cli_compares_three_strategies_on_the_same_questions(self, post, get):
        data = "\n".join(
            json.dumps({"question": question, "answer": "Explanation.\n#### 2"})
            for question in ("What is one plus one?", "A proof question.")
        )
        get.return_value = httpx.Response(
            200, text=data, request=httpx.Request("GET", benchmark.DATASET_URL)
        )

        def complete(url, *, json, **kwargs):
            model = json["model"]
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "model": f"{model}-revision",
                    "choices": [{"message": {"content": "2" if model == "gpt-4.1" else "3"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 1, "total_tokens": 51},
                },
            )

        post.side_effect = complete
        stdout = io.StringIO()
        with (
            patch.multiple(config, OPENAI_API_KEY="test-key", TYPESAFE_API_KEY="",
                           OPENAI_BUDGET_MODEL="gpt-4.1-mini", OPENAI_PREMIUM_MODEL="gpt-4.1"),
            patch("sys.argv", ["evaluate_live", "--limit", "2"]),
            redirect_stdout(stdout),
        ):
            benchmark.main()

        report = json.loads(stdout.getvalue())
        results = report["results"]
        self.assertEqual(post.call_count, 6)
        self.assertEqual(len({call.kwargs["json"]["messages"][0]["content"] for call in post.call_args_list}), 2)
        self.assertEqual(results["router"]["routes"], {"gpt-4.1-mini": 1, "gpt-4.1": 1})
        self.assertEqual(results["router"]["accuracy_pct"], 50)
        self.assertEqual(results["always_budget"]["accuracy_pct"], 0)
        self.assertEqual(results["always_premium"]["accuracy_pct"], 100)
        self.assertEqual(report["router_vs_baseline"]["always_premium"]["accuracy_delta_pp"], -50)
        self.assertAlmostEqual(results["router"]["cost_usd"], 0.0001296)

    def test_numeric_scoring_and_cached_token_cost(self):
        self.assertEqual(benchmark.parse_answer(" -1,250.50\n"), Decimal("-1250.5"))
        self.assertIsNone(benchmark.parse_answer("2 or 3"))
        usage = benchmark.Usage(
            prompt_tokens=1_000,
            completion_tokens=100,
            total_tokens=1_100,
            prompt_tokens_details={"cached_tokens": 200},
        )
        self.assertAlmostEqual(benchmark.inference_cost("gpt-4.1-mini", usage), 0.0005)
