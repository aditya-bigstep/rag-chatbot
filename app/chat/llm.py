"""Chat model factory.

Pick the provider and model in `.env` (LLM_PROVIDER / LLM_MODEL). If the main
provider errors out, LLM_FALLBACK_PROVIDER takes over for that call.
"""

from __future__ import annotations

import logging
import os

from langchain_core.language_models import BaseChatModel

from app.config import get_settings

logger = logging.getLogger(__name__)

# Model used for each provider when `.env` does not name one.
# The keys double as the list of supported providers.
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "google": "gemini-3.5-flash-lite",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}

# Environment variable that holds each provider's API key.
KEY_NAMES = {
    "groq": "GROQ_API_KEY",
    "google": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def _normalize(provider: str) -> str:
    """Clean up a provider name from settings so "  Groq " matches "groq"."""
    return provider.strip().lower()


def build_model(provider: str, model: str = "") -> BaseChatModel:
    """Create the LangChain chat model for one provider.

    Uses the provider's default model when `model` is empty, and raises
    ValueError for a provider we do not support. The provider packages are
    imported inside each branch so only the one in use has to be installed.
    """
    provider = _normalize(provider)
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown LLM provider {provider!r}; use one of {sorted(DEFAULT_MODELS)}")
    name = model or DEFAULT_MODELS[provider]

    if provider == "groq":
        from langchain_groq import ChatGroq

        # Reasoning tokens count against the free-tier limit, so keep them low.
        effort = "low" if "gpt-oss" in name else None
        return ChatGroq(model=name, temperature=0, max_retries=5, reasoning_effort=effort)

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # No temperature: the current Gemini models use fixed sampling and warn when one is passed.
        return ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=40)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model_name=name, temperature=0, max_retries=2, timeout=60, stop=None)

    # Only "openai" is left at this point.
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=name, temperature=0, max_retries=2)


def has_key(provider: str) -> bool:
    """True when the provider's API key is set (and not blank) in the environment."""
    key_name = KEY_NAMES.get(_normalize(provider), "")
    return bool(os.getenv(key_name, "").strip())


def get_llm(fast: bool = False) -> BaseChatModel:
    """The configured chat model, wrapped with the fallback provider when one is set.

    `fast=True` asks for the cheaper model (LLM_FAST_MODEL) used for small jobs.
    """
    settings = get_settings()

    # Primary model: the fast model if asked for and configured, else the main one.
    provider = _normalize(settings.llm_provider)
    model = (settings.llm_fast_model if fast else "") or settings.llm_model
    primary = build_model(provider, model)

    # Fallback model: skipped when none is configured, when it is the same
    # model as the primary, or when its API key is missing.
    fallback_provider = _normalize(settings.llm_fallback_provider)
    fallback_model = settings.llm_fallback_model or DEFAULT_MODELS.get(fallback_provider, "")
    primary_model = model or DEFAULT_MODELS[provider]
    same_as_primary = fallback_provider == provider and fallback_model == primary_model
    if not fallback_provider or same_as_primary or not has_key(fallback_provider):
        return primary

    # A broken fallback (bad provider name, missing package) must not take the primary down with it.
    try:
        fallback = build_model(fallback_provider, fallback_model)
    except Exception:
        logger.warning("Fallback provider %s could not be built", fallback_provider, exc_info=True)
        return primary

    return primary.with_fallbacks([fallback])  # type: ignore[return-value]
