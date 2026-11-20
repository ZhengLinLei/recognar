from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from recognar.cli import main
from recognar.core.config import ClassPolicy, RecognarConfig, load_config
from recognar.core.types import Domain, Mobility, Modality


def _config_files(repo_root: Path) -> list[Path]:
    return sorted((repo_root / "configs").rglob("*.yaml"))


def test_shipped_configs_are_valid(repo_root: Path) -> None:
    files = _config_files(repo_root)
    assert len(files) >= 5
    for path in files:
        load_config(path)


def test_defaults() -> None:
    cfg = RecognarConfig()
    assert cfg.policy_for("person") is None
    assert not cfg.needs_pose


def test_policy_lookup_and_needs_pose() -> None:
    cfg = RecognarConfig(
        classes={"traffic light": ClassPolicy(mobility=Mobility.STATIC)},
        default_policy=ClassPolicy(mobility=Mobility.DYNAMIC),
    )
    assert cfg.policy_for("traffic light").mobility is Mobility.STATIC  # type: ignore[union-attr]
    assert cfg.policy_for("anything").mobility is Mobility.DYNAMIC  # type: ignore[union-attr]
    assert cfg.needs_pose


def test_default_modalities_per_domain() -> None:
    person = ClassPolicy(mobility=Mobility.DYNAMIC, domain=Domain.PERSON)
    assert person.effective_modalities() == (Modality.FACE, Modality.BODY)
    custom = ClassPolicy(mobility=Mobility.DYNAMIC, modalities=(Modality.GENERIC,))
    assert custom.effective_modalities() == (Modality.GENERIC,)


def test_semi_static_gets_default_lifecycle() -> None:
    fire = ClassPolicy(mobility=Mobility.SEMI_STATIC)
    assert fire.effective_lifecycle() is not None
    assert ClassPolicy(mobility=Mobility.STATIC).effective_lifecycle() is None


@pytest.mark.parametrize(
    "raw",
    [
        {"classes": {"x": {"mobility": "static", "lifecycle": {}}}},
        {"classes": {"x": {"mobility": "static", "modalities": ["face"]}}},
        {"classes": {"x": {"mobility": "flying"}}},
        {"resolver": {"accept_threshold": 0.3, "reject_threshold": 0.5}},
        {
            "classes": {
                "x": {
                    "mobility": "semi_static",
                    "lifecycle": {"not_seen_after_s": 10, "gone_after_s": 5},
                }
            }
        },
        {"unknown_section": {}},
    ],
)
def test_invalid_configs_rejected(raw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RecognarConfig.model_validate(raw)


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_cli_config_check(repo_root: Path, tmp_path: Path) -> None:
    assert main(["config-check", str(repo_root / "configs/default.yaml")]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("resolver: {accept_threshold: 2}\n")
    assert main(["config-check", str(bad)]) == 1
