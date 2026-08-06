from __future__ import annotations

from langchain_core.embeddings import Embeddings

from need_radar.config import Settings


def build_embedding_model(settings: Settings) -> Embeddings:
    """Build a LangChain Embeddings implementation from project settings."""
    if settings.embedding_provider != "huggingface":
        raise ValueError(
            f"Unsupported embedding provider: {settings.embedding_provider!r}; "
            "stage 2 currently supports 'huggingface'"
        )
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise ImportError(
            "Hugging Face embeddings are not installed. Run: pip install -e '.[dev,embeddings]'"
        ) from exc

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )
