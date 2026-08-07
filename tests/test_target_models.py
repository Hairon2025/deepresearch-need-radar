from pathlib import Path

import pytest

from need_radar.tools.target_models import load_target_models


def test_load_target_models_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "target_models.toml"
    path.write_text(
        '[[models]]\nname = "MiniMax-M3"\naliases = ["MiniMax M3"]\n',
        encoding="utf-8",
    )

    models = load_target_models(path)

    assert models[0].name == "MiniMax-M3"
    assert models[0].aliases == ["MiniMax M3"]


def test_missing_target_models_file_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="target_models.toml"):
        load_target_models(tmp_path / "target_models.toml")


def test_empty_target_models_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "target_models.toml"
    path.write_text("models = []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid target model configuration"):
        load_target_models(path)


def test_conflicting_aliases_fail(tmp_path: Path) -> None:
    path = tmp_path / "target_models.toml"
    path.write_text(
        (
            '[[models]]\nname = "Model-A"\naliases = ["Shared Name"]\n\n'
            '[[models]]\nname = "Model-B"\naliases = ["shared name"]\n'
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conflicts"):
        load_target_models(path)
