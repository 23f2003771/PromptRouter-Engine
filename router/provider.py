import httpx
from pydantic import BaseModel, Field

from router import config


class ProviderError(Exception):
    """The inference provider failed or returned an unusable response."""


class ProviderTimeout(ProviderError):
    """The inference provider did not respond in time."""


class _Message(BaseModel):
    content: str = Field(min_length=1)


class _Choice(BaseModel):
    message: _Message


class _PromptTokensDetails(BaseModel):
    cached_tokens: int = Field(default=0, ge=0)


class Usage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    prompt_tokens_details: _PromptTokensDetails | None = None


class Completion(BaseModel):
    model: str
    choices: list[_Choice] = Field(min_length=1)
    usage: Usage


def complete(prompt: str, model: str) -> Completion:
    try:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}]},
            timeout=30.0,
        )
        response.raise_for_status()
        return Completion.model_validate_json(response.content)
    except httpx.TimeoutException as exc:
        raise ProviderTimeout from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ProviderError from exc
