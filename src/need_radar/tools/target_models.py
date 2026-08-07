from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import ValidationError

from need_radar.schemas.research import TargetModel, TargetModelsConfig


def load_target_models(path: Path) -> list[TargetModel]:
    """Load the manually maintained target-model list used by every research run."""
    if not path.exists():
        raise FileNotFoundError(
            f"Target model configuration not found: {path}. "
            "Create config/target_models.toml before running research."
        )

    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid target model TOML: {exc}") from exc

    try:
        return TargetModelsConfig.model_validate(payload).models
    except ValidationError as exc:
        raise ValueError(f"Invalid target model configuration: {exc}") from exc
