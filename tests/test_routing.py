import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from main import app
from router import config, router_graph


class RoutingTests(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(
            config,
            TYPESAFE_API_KEY="",
            OPENAI_API_KEY="test-key",
            OPENAI_BUDGET_MODEL="test-budget",
            OPENAI_PREMIUM_MODEL="test-premium",
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def route(self, prompt):
        return self.client.post("/api/route", json={"prompt": prompt})

    @patch("router.provider.httpx.post")
    def test_routes_both_tiers_and_returns_provider_usage(self, post):
        for prompt, task_type, model in (
            ("What is the capital of France?", "factual", "test-budget"),
            ("Write a Python function.", "code", "test-premium"),
        ):
            with self.subTest(task_type=task_type):
                post.return_value = httpx.Response(
                    200,
                    request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
                    json={
                        "model": f"{model}-revision",
                        "choices": [{"message": {"content": "Provider answer"}}],
                        "usage": {"prompt_tokens": 17, "completion_tokens": 6, "total_tokens": 23},
                    },
                )
                response = self.route(prompt)
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(post.call_args.kwargs["json"]["model"], model)
                self.assertEqual(result["task_type"], task_type)
                self.assertEqual(result["routed_model"], f"{model}-revision")
                self.assertEqual(result["inference_mode"], "live")
                self.assertEqual(result["response_text"], "Provider answer")
                self.assertEqual(result["tokens_used"], 23)
                self.assertIsNone(result["estimated_cost"])
                self.assertIsNone(result["cost_saved"])

    @patch("router.provider.httpx.post")
    def test_no_key_and_benchmark_requests_simulate_inference(self, post):
        with patch.object(config, "OPENAI_API_KEY", ""):
            response = self.route("What is the capital of France?")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["inference_mode"], "simulated")
        self.assertGreater(response.json()["estimated_cost"], 0)

        result = router_graph.invoke({"prompt": "What is the capital of France?"})
        self.assertGreater(result["estimated_cost"], 0)
        post.assert_not_called()

    @patch("router.provider.httpx.post")
    def test_guardrail_block_skips_the_provider(self, post):
        with patch.object(config, "INJECTION_PATTERNS", [r"blocked request"]):
            response = self.route("blocked request")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["inference_mode"], "blocked")
        post.assert_not_called()

    @patch("router.provider.httpx.post")
    def test_maps_upstream_errors_without_exposing_details(self, post):
        for upstream_status, body in ((429, {"secret": "internal"}), (200, {})):
            with self.subTest(upstream_status=upstream_status):
                post.return_value = httpx.Response(
                    upstream_status,
                    request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
                    json=body,
                )
                response = self.route("What is the capital of France?")
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json(), {"detail": "Inference provider failed."})

    @patch("router.provider.httpx.post", side_effect=httpx.ReadTimeout("timed out"))
    def test_maps_upstream_timeout(self, post):
        response = self.route("What is the capital of France?")
        self.assertEqual(response.status_code, 504)
