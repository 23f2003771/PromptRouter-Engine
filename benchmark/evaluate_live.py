"""Compare live model answers on a fixed sample from the GSM8K test split."""

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

import httpx

from router import config, router_graph
from router.provider import ProviderError, Usage, complete

DATASET_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl"
)
SEED = 42
PRICE_URL = "https://platform.openai.com/docs/pricing"
# Standard API prices per million uncached input, cached input, and output tokens.
PRICES = {"gpt-4.1-mini": (0.40, 0.10, 1.60), "gpt-4.1": (2.00, 0.50, 8.00)}
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", re.ASCII)


@dataclass(frozen=True)
class Question:
    row: int
    text: str
    answer: Decimal


@dataclass(frozen=True)
class Result:
    model: str
    correct: bool
    cost_usd: float
    latency_ms: float


def parse_answer(text: str) -> Decimal | None:
    text = text.strip()
    if NUMBER.fullmatch(text):
        return Decimal(text.replace(",", ""))
    return None


def sample_questions(data: str, limit: int) -> list[Question]:
    rows = data.splitlines()
    if not 1 <= limit <= len(rows):
        raise ValueError(f"Limit must be between 1 and {len(rows)}.")
    questions = []
    for index in random.Random(SEED).sample(range(len(rows)), limit):
        record = json.loads(rows[index])
        answer = parse_answer(record["answer"].rsplit("####", 1)[-1])
        if answer is None:
            raise ValueError(f"Invalid reference answer on dataset row {index + 1}.")
        questions.append(Question(index + 1, record["question"], answer))
    return questions


def inference_cost(model: str, usage: Usage) -> float:
    input_rate, cached_rate, output_rate = PRICES[model]
    details = usage.prompt_tokens_details
    cached = min(details.cached_tokens, usage.prompt_tokens) if details else 0
    uncached = usage.prompt_tokens - cached
    return (
        uncached * input_rate + cached * cached_rate + usage.completion_tokens * output_rate
    ) / 1_000_000


def evaluate_answer(question: Question, fixed_model: str | None) -> Result:
    prompt = f"{question.text}\n\nReturn only the final numeric answer."
    start = time.perf_counter()
    if fixed_model is None:
        routed = router_graph.invoke({"prompt": prompt, "live_inference": True})
        latency_ms = (time.perf_counter() - start) * 1_000
        if routed["is_blocked"]:
            return Result("blocked", False, 0.0, latency_ms)
        model = routed["selected_model"]
        answer = routed["response_text"]
        usage = routed["usage"]
    else:
        completion = complete(prompt, fixed_model)
        latency_ms = (time.perf_counter() - start) * 1_000
        model = fixed_model
        answer = completion.choices[0].message.content
        usage = completion.usage
    return Result(
        model, parse_answer(answer) == question.answer, inference_cost(model, usage), latency_ms
    )


def summarize(results: list[Result]) -> dict:
    latencies = sorted(result.latency_ms for result in results)
    correct = sum(result.correct for result in results)
    return {
        "questions": len(results),
        "correct": correct,
        "accuracy_pct": round(100 * correct / len(results), 2),
        "cost_usd": round(sum(result.cost_usd for result in results), 8),
        "p95_latency_ms": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 2),
        "routes": dict(Counter(result.model for result in results)),
    }


def run(questions: list[Question]) -> dict:
    strategies = [
        ("router", None),
        ("always_budget", config.OPENAI_BUDGET_MODEL),
        ("always_premium", config.OPENAI_PREMIUM_MODEL),
    ]
    results = {name: [] for name, _ in strategies}
    for index, question in enumerate(questions):
        offset = index % len(strategies)
        for name, model in strategies[offset:] + strategies[:offset]:
            try:
                results[name].append(evaluate_answer(question, model))
            except ProviderError as exc:
                raise RuntimeError(f"Inference failed on dataset row {question.row} for {name}.") from exc
    return {name: summarize(samples) for name, samples in results.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100, help="Number of questions (three calls each).")
    args = parser.parse_args()

    if not config.OPENAI_API_KEY:
        parser.error("Set PROMPTROUTER_OPENAI_API_KEY in your private .env.")
    if config.TYPESAFE_API_KEY:
        parser.error("Run with TYPESAFE_API_KEY='' to benchmark the local router without classifier API charges.")
    if (config.OPENAI_BUDGET_MODEL, config.OPENAI_PREMIUM_MODEL) != ("gpt-4.1-mini", "gpt-4.1"):
        parser.error("Use gpt-4.1-mini as the budget model and gpt-4.1 as the premium model.")

    try:
        response = httpx.get(DATASET_URL, timeout=30.0)
        response.raise_for_status()
        questions = sample_questions(response.text, args.limit)
        results = run(questions)
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark failed. {exc}\n")

    router = results["router"]
    comparisons = {}
    for name in ("always_budget", "always_premium"):
        baseline = results[name]
        baseline_cost = baseline["cost_usd"]
        correct_delta = router["correct"] - baseline["correct"]
        comparisons[name] = {
            "accuracy_delta_pp": round(100 * correct_delta / len(questions), 2),
            "cost_reduction_pct": (
                round(100 * (1 - router["cost_usd"] / baseline_cost), 2) if baseline_cost else None
            ),
        }

    print(json.dumps({
        "dataset": DATASET_URL,
        "seed": SEED,
        "sample_rows": [question.row for question in questions],
        "routing_policy": "local_heuristics",
        "pricing": {"source": PRICE_URL, "usd_per_million_tokens": PRICES},
        "results": results,
        "router_vs_baseline": comparisons,
    }, indent=2))


if __name__ == "__main__":
    main()
