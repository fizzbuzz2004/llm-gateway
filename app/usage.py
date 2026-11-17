"""Model catalogue, token estimation and USD cost calculation.

Per-million-token prices are configuration data, not hard-coded business logic in
the proxy. Unknown models fall back to an explicit ``DEFAULT_RATE`` so budgets can
never silently become unlimited.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel


class ModelRate(BaseModel):
    """USD price per one million tokens."""

    input: float
    output: float
    provider: str
    # Optional cached-input price for providers that bill cache hits separately.
    cached_input: float | None = None


#: Price table (USD / 1M tokens). Update alongside provider price changes.
MODEL_RATES: dict[str, ModelRate] = {
    # OpenAI
    "gpt-4o": ModelRate(input=2.50, output=10.00, provider="openai", cached_input=1.25),
    "gpt-4o-mini": ModelRate(input=0.15, output=0.60, provider="openai", cached_input=0.075),
    "gpt-4.1": ModelRate(input=2.00, output=8.00, provider="openai", cached_input=0.50),
    "gpt-4.1-mini": ModelRate(input=0.40, output=1.60, provider="openai", cached_input=0.10),
    "o3-mini": ModelRate(input=1.10, output=4.40, provider="openai", cached_input=0.55),
    # Anthropic
    "claude-3-5-sonnet": ModelRate(
        input=3.00, output=15.00, provider="anthropic", cached_input=0.30
    ),
    "claude-3-5-haiku": ModelRate(input=0.80, output=4.00, provider="anthropic", cached_input=0.08),
    "claude-sonnet-4": ModelRate(input=3.00, output=15.00, provider="anthropic", cached_input=0.30),
    "claude-opus-4": ModelRate(input=15.00, output=75.00, provider="anthropic", cached_input=1.50),
    # Google Gemini
    "gemini-2.0-flash": ModelRate(input=0.10, output=0.40, provider="gemini", cached_input=0.025),
    "gemini-1.5-pro": ModelRate(input=1.25, output=5.00, provider="gemini", cached_input=0.3125),
    "gemini-1.5-flash": ModelRate(
        input=0.075, output=0.30, provider="gemini", cached_input=0.01875
    ),
}

DEFAULT_RATE = ModelRate(input=5.00, output=15.00, provider="unknown")


def resolve_rate(model: str) -> ModelRate:
    """Look up a rate, tolerating dated model suffixes (``gpt-4o-2024-08-06``)."""
    if model in MODEL_RATES:
        return MODEL_RATES[model]
    # Longest matching prefix wins, so gpt-4.1-mini beats gpt-4.1.
    for name in sorted(MODEL_RATES, key=len, reverse=True):
        if model.startswith(name):
            return MODEL_RATES[name]
    return DEFAULT_RATE


def infer_provider(model: str) -> str:
    lowered = model.lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4", "text-embedding")):
        return "openai"
    if lowered.startswith("claude"):
        return "anthropic"
    if lowered.startswith("gemini"):
        return "gemini"
    return resolve_rate(model).provider


def estimate_tokens(text: str) -> int:
    """Cheap, provider-agnostic token estimate (~4 chars/token).

    Used only for pre-flight budget reservation; authoritative counts always come
    from the upstream ``usage`` object when present.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def compute_cost_usd(model: str, usage: Usage) -> float:
    rate = resolve_rate(model)
    billable_prompt = max(0, usage.prompt_tokens - usage.cached_tokens)
    cached_rate = rate.cached_input if rate.cached_input is not None else rate.input
    cost = (
        billable_prompt * rate.input
        + usage.cached_tokens * cached_rate
        + usage.completion_tokens * rate.output
    ) / 1_000_000
    return round(cost, 8)
