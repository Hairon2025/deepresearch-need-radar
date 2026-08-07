from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    target_models_path: Path = PROJECT_ROOT / "config" / "target_models.toml"
    raw_data_path: Path = PROJECT_ROOT / "data" / "raw" / "feedback.csv"
    gold_evidence_path: Path = PROJECT_ROOT / "data" / "annotated" / "gold_evidence.jsonl"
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


settings = Settings()
