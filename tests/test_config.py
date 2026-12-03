"""Unit tests validating configuration integrity and experiment schema."""

import os
from pathlib import Path


def test_project_yaml_exists_and_readable():
    """Verify that configs/project.yaml is readable and contains critical keys."""
    config_file = Path("configs/project.yaml")
    assert config_file.is_file(), "configs/project.yaml does not exist"
    
    content = config_file.read_text(encoding="utf-8")
    assert "project:" in content
    assert "environment:" in content
    assert "seed: 42" in content
    assert "modalities:" in content
    assert "url:" in content
    assert "html:" in content
    assert "visual:" in content
    assert "fusion:" in content
    assert "risk_thresholds:" in content
    assert "robustness_testing:" in content


def test_logging_yaml_exists_and_readable():
    """Verify that configs/logging.yaml exists and contains logging definitions."""
    logging_file = Path("configs/logging.yaml")
    assert logging_file.is_file(), "configs/logging.yaml does not exist"
    
    content = logging_file.read_text(encoding="utf-8")
    assert "version: 1" in content
    assert "handlers:" in content
    assert "formatters:" in content


def test_yaml_schema_valid_when_pyyaml_available():
    """If PyYAML is installed in the test environment, validate parsing of project config."""
    try:
        import yaml
    except ImportError:
        # Gracefully skip if pyyaml is not yet installed in the current environment
        return

    with open("configs/project.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert isinstance(config, dict)
    assert config["environment"]["seed"] == 42
    assert "url" in config["modalities"]
    assert "html" in config["modalities"]
    assert "visual" in config["modalities"]
    assert "fusion" in config["modalities"]
