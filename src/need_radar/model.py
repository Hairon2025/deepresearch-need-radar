from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from need_radar.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    if not settings.model_name:
        raise ValueError("MODEL_NAME is required")

    kwargs: dict[str, Any] = {
        "model_provider": settings.model_provider,
        "max_retries": 0,
        "timeout": 60,
    }
    if settings.model_api_key:
        kwargs["api_key"] = settings.model_api_key
    if settings.model_base_url:
        kwargs["base_url"] = settings.model_base_url
    return init_chat_model(settings.model_name, **kwargs)
