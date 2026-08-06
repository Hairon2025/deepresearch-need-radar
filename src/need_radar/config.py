from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    raw_data_path: Path = PROJECT_ROOT / "data" / "raw" / "feedback.csv"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    reports_dir: Path = PROJECT_ROOT / "outputs" / "reports"
    runs_dir: Path = PROJECT_ROOT / "outputs" / "runs"
    model_provider: str = os.getenv("MODEL_PROVIDER", "anthropic")
    model_name: str = os.getenv("MODEL_NAME", "MiniMax-M3")
    model_api_key: str = os.getenv(
        "MODEL_API_KEY",
        "sk-cp-CHZ5UrEiy68xwTbIaF-XLBhe85bRgQHYE_cBL-umGuvWydHccUydbAKOzNHUAYajshpR6eHtoMro2DzGg7Bmz36e-6a-3VdWxTjcDluv22g-9m30GnHFBiM",
    )
    model_base_url: str = os.getenv("MODEL_BASE_URL", "https://api.minimaxi.com/anthropic")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    cluster_distance_threshold: float = float(os.getenv("CLUSTER_DISTANCE_THRESHOLD", "0.34"))
    prompt_version: str = "extractor_v1"


settings = Settings()
