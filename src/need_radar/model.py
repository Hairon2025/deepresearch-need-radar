from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from need_radar.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Initialize a LangChain chat model without binding business code to a provider."""
    if not settings.model_name:
        raise ValueError("MODEL_NAME is required before running model extraction")

    kwargs: dict[str, str] = {}
    if settings.model_api_key:
        kwargs["api_key"] = settings.model_api_key
    if settings.model_base_url:
        kwargs["base_url"] = settings.model_base_url

    if settings.model_provider:
        kwargs["model_provider"] = settings.model_provider
    return init_chat_model(settings.model_name, **kwargs)
