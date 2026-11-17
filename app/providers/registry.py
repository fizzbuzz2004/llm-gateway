"""Provider registry and fallback chain construction."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.config import Settings
from app.providers.anthropic import AnthropicAdapter
from app.providers.base import ProviderAdapter
from app.providers.gemini import GeminiAdapter
from app.providers.openai import OpenAIAdapter
from app.tenants import TenantConfig
from app.usage import infer_provider


@dataclass(slots=True)
class ProviderRoute:
    """A concrete (provider, model, credential) candidate for one request."""

    provider: str
    model: str
    credential: str


class ProviderRegistry:
    """Builds adapters from settings and resolves routing per tenant."""

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._settings = settings
        self._adapters: dict[str, ProviderAdapter] = {
            "openai": OpenAIAdapter(client, settings.openai_base_url),
            "anthropic": AnthropicAdapter(
                client, settings.anthropic_base_url, version=settings.anthropic_version
            ),
            "gemini": GeminiAdapter(client, settings.gemini_base_url),
        }

    def adapter(self, provider: str) -> ProviderAdapter:
        return self._adapters[provider]

    def providers(self) -> list[str]:
        return sorted(self._adapters)

    def resolve(self, tenant: TenantConfig, model: str) -> list[ProviderRoute]:
        """Return an ordered fallback chain for ``model``.

        Resolution rules:

        1. ``provider/model`` explicitly pins the provider (no fallback).
        2. Otherwise the model's inferred provider is tried first.
        3. Remaining providers from the tenant's preference list follow, carrying
           the *same* model id so a compatible deployment can serve it.
        """
        if "/" in model:
            prefix, _, rest = model.partition("/")
            if prefix in self._adapters:
                credential = tenant.credential_for(prefix)
                return [ProviderRoute(prefix, rest, credential)] if credential else []

        primary = infer_provider(model)
        order = [primary] + [
            provider for provider in tenant.provider_preference if provider != primary
        ]
        routes: list[ProviderRoute] = []
        seen: set[str] = set()
        for provider in order:
            if provider in seen or provider not in self._adapters:
                continue
            seen.add(provider)
            credential = tenant.credential_for(provider)
            if credential:
                routes.append(ProviderRoute(provider, model, credential))
        return routes
