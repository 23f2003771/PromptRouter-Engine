from typing import TypedDict

from router.provider import Usage


class RouterState(TypedDict, total=False):
    """
    State flowing through my LangGraph pipeline.
    TypedDict keeps it lightweight and fast inside the graph nodes.
    """
    prompt: str
    live_inference: bool    # opt in per request so existing benchmarks stay simulated
    safety_score: float     # prompt injection score on 1-5 scale (<= 2 is safe, > 2 is blocked)
    is_blocked: bool        # whether prompt injection was detected
    task_type: str          # classified category: "code", "creative", "factual", etc.
    selected_model: str     # which model got picked by the router
    served_model: str       # provider-reported model ID
    response_text: str      # LLM response
    tokens_used: int
    usage: Usage
    estimated_cost: float
    cost_saved: float       # savings compared to default expensive model
    latency_ms: float       # execution time in ms
