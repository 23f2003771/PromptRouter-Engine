import time
from fastapi import FastAPI, HTTPException
from models import TaskRequest, RoutingResponse
from router import config, router_graph
from router.provider import ProviderError, ProviderTimeout

app = FastAPI(
    title="PromptRouter Engine",
    description="An intelligent orchestration engine for routing LLM tasks to optimize cost and latency.",
    version="0.1.0"
)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "engine": "PromptRouter"}

@app.post("/api/route", response_model=RoutingResponse)
def route_task(request: TaskRequest):
    """Check prompt safety, classify the task, and route it to a model."""
    start_time = time.perf_counter()
    live_inference = bool(config.OPENAI_API_KEY)
    try:
        result = router_graph.invoke({"prompt": request.prompt, "live_inference": live_inference})
    except ProviderTimeout as exc:
        raise HTTPException(status_code=504, detail="Inference provider timed out.") from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail="Inference provider failed.") from exc
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    inference_mode = "live" if live_inference else "simulated"
    if result.get("is_blocked"):
        inference_mode = "blocked"

    return RoutingResponse(
        original_prompt=request.prompt,
        routed_model=result.get("served_model", result.get("selected_model", "blocked")),
        response_text=result.get("response_text", ""),
        task_type=result.get("task_type"),
        inference_mode=inference_mode,
        tokens_used=result.get("tokens_used", 0),
        estimated_cost=result.get("estimated_cost"),
        cost_saved=result.get("cost_saved"),
        latency_ms=duration_ms,
        safety_score=result.get("safety_score", 1.0),
    )
