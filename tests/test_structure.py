"""Unit tests validating repository directory tree and module structures."""

import os
from pathlib import Path


def test_mandatory_directories_exist():
    """Verify that all architectural directories required by the research design exist."""
    required_directories = [
        "data/raw",
        "data/processed",
        "data/splits",
        "notebooks",
        "configs",
        "scripts",
        "src/data",
        "src/url",
        "src/html",
        "src/vision",
        "src/fusion",
        "src/explainability",
        "src/evaluation",
        "models/url",
        "models/html",
        "models/visual",
        "models/fusion",
        "experiments",
        "reports/figures",
        "tests",
        "docs",
    ]

    for d in required_directories:
        assert Path(d).is_dir(), f"Mandatory research directory missing: {d}"


def test_core_configuration_files_exist():
    """Verify presence of core configuration and documentation files."""
    required_files = [
        "pyproject.toml",
        "requirements.txt",
        ".gitignore",
        "pytest.ini",
        "configs/project.yaml",
        "configs/logging.yaml",
        "docs/architecture.md",
        "docs/roadmap.md",
        "scripts/verify_environment.py",
    ]

    for f in required_files:
        assert Path(f).is_file(), f"Required repository file missing: {f}"


def test_source_packages_have_inits():
    """Verify all Python subpackages have __init__.py files for modular importing."""
    subpackages = [
        "src",
        "src/utils",
        "src/data",
        "src/url",
        "src/html",
        "src/vision",
        "src/fusion",
        "src/explainability",
        "src/evaluation",
    ]

    for p in subpackages:
        init_file = Path(p) / "__init__.py"
        assert init_file.is_file(), f"Subpackage missing __init__.py: {p}"
