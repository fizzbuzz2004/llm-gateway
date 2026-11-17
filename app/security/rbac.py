"""Fine-grained model access control (RBAC).

Two complementary mechanisms, both evaluated *before* any upstream call:

1. **Glob allow-list** — ``allowed_models`` (existing behaviour, kept for
   backwards compatibility).
2. **Tier-based policy** — each model belongs to a tier (``cheap``, ``standard``,
   ``premium``, ``reasoning``). Tenants declare ``max_model_tier`` and optional
   per-tier allowances, plus explicit ``denied_models`` for hard blocks.

Denies always win over allows. The resolved decision carries a human-readable
reason so the 403 body can explain exactly which rule fired — enterprise
support teams need that, but the message never reveals other tenants' policies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from app.usage import infer_provider, resolve_rate


class ModelTier(IntEnum):
    """Ordered cost/capability tiers. Higher value = more expensive."""

    CHEAP = 1
    STANDARD = 2
    PREMIUM = 3
    REASONING = 4

    @classmethod
    def parse(cls, value: str | int | None) -> ModelTier | None:
        if value is None:
            return None
        if isinstance(value, int):
            return cls(value)
        return cls[str(value).strip().upper()]


#: Explicit tier map. Longest prefix wins, mirroring price resolution.
MODEL_TIERS: dict[str, ModelTier] = {
    # OpenAI
    "gpt-4o-mini": ModelTier.CHEAP,
    "gpt-4.1-mini": ModelTier.CHEAP,
    "gpt-4o": ModelTier.PREMIUM,
    "gpt-4.1": ModelTier.PREMIUM,
    "gpt-4.5": ModelTier.PREMIUM,
    "o1": ModelTier.REASONING,
    "o3": ModelTier.REASONING,
    "o4": ModelTier.REASONING,
    # Anthropic
    "claude-3-5-haiku": ModelTier.CHEAP,
    "claude-3-haiku": ModelTier.CHEAP,
    "claude-3-5-sonnet": ModelTier.PREMIUM,
    "claude-sonnet-4": ModelTier.PREMIUM,
    "claude-opus-4": ModelTier.REASONING,
    "claude-3-opus": ModelTier.REASONING,
    # Google
    "gemini-1.5-flash": ModelTier.CHEAP,
    "gemini-2.0-flash": ModelTier.CHEAP,
    "gemini-1.5-pro": ModelTier.PREMIUM,
    "gemini-2.5-pro": ModelTier.PREMIUM,
}

#: Fallback when a model is absent from the table: derive from price.
_CHEAP_OUTPUT_PRICE = 1.0  # USD per 1M output tokens
_PREMIUM_OUTPUT_PRICE = 10.0


def resolve_tier(model: str) -> ModelTier:
    """Resolve a model's tier, tolerating dated suffixes and unknown models."""
    bare = model.split("/", 1)[-1]
    if bare in MODEL_TIERS:
        return MODEL_TIERS[bare]
    for name in sorted(MODEL_TIERS, key=len, reverse=True):
        if bare.startswith(name):
            return MODEL_TIERS[name]
    # Unknown model: infer from the price table so new models are not silently
    # treated as cheap.
    rate = resolve_rate(bare)
    if rate.output >= _PREMIUM_OUTPUT_PRICE:
        return ModelTier.PREMIUM
    if rate.output <= _CHEAP_OUTPUT_PRICE:
        return ModelTier.CHEAP
    return ModelTier.STANDARD


@dataclass(frozen=True, slots=True)
class AccessDecision:
    """Result of an authorisation check."""

    allowed: bool
    reason: str = ""
    tier: ModelTier | None = None
    rule: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "tier": self.tier.name.lower() if self.tier else None,
            "rule": self.rule,
        }


class ModelAccessController:
    """Evaluates RBAC rules for a tenant/model pair."""

    @staticmethod
    def evaluate(tenant, model: str) -> AccessDecision:  # noqa: ANN001 - avoids cycle
        from app.tenants import TenantConfig  # local import breaks the cycle

        assert isinstance(tenant, TenantConfig)
        tier = resolve_tier(model)

        # 1. Hard deny list (explicit or glob) beats everything.
        if tenant.is_denied(model):
            return AccessDecision(
                False,
                f"Model '{model}' is explicitly denied for this tenant.",
                tier,
                rule="deny_list",
            )

        # 2. Glob allow-list. An empty/default ["*"] means "no restriction here";
        #    tier policy still applies below.
        if not tenant.model_allowed(model):
            return AccessDecision(
                False,
                f"Tenant '{tenant.id}' is not allowed to use model '{model}'.",
                tier,
                rule="allow_list",
            )

        # 3. Tier ceiling.
        max_tier = ModelTier.parse(tenant.max_model_tier)
        if max_tier is not None and tier > max_tier:
            return AccessDecision(
                False,
                f"Model '{model}' requires tier '{tier.name.lower()}', above the "
                f"tenant limit '{max_tier.name.lower()}'.",
                tier,
                rule="tier_ceiling",
            )

        # 4. Per-tier enablement (opt-in restriction, e.g. allow standard but not premium).
        if tenant.allowed_tiers and tier.name.lower() not in tenant.allowed_tiers:
            return AccessDecision(
                False,
                f"Tier '{tier.name.lower()}' is not enabled for this tenant.",
                tier,
                rule="tier_allow_list",
            )

        # 5. Optional per-provider restriction.
        provider = infer_provider(model)
        if tenant.allowed_providers and provider not in tenant.allowed_providers:
            return AccessDecision(
                False,
                f"Provider '{provider}' is not available to this tenant.",
                tier,
                rule="provider_allow_list",
            )

        return AccessDecision(True, tier=tier, rule="allowed")

    @staticmethod
    def describe(model: str) -> dict[str, object]:
        """Metadata used by ``/v1/models`` so clients can self-select."""
        rate = resolve_rate(model)
        return {
            "tier": resolve_tier(model).name.lower(),
            "provider": infer_provider(model),
            "pricing_per_1m": {"input": rate.input, "output": rate.output},
        }
