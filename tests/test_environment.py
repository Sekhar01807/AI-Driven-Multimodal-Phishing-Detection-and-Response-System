"""Unit tests verifying environment query helper functions in scripts/verify_environment.py."""

import sys
from pathlib import Path

# Add project root to sys.path to enable direct importing of scripts and src
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.verify_environment import (
    get_memory_info,
    get_gpu_info,
    check_dependencies,
    check_repository_structure,
)


def test_get_memory_info():
    """Verify get_memory_info returns numeric GB values or None without unhandled exceptions."""
    total, avail = get_memory_info()
    if total is not None:
        assert isinstance(total, float)
        assert total > 0.0
    if avail is not None:
        assert isinstance(avail, float)
        assert avail >= 0.0


def test_get_gpu_info():
    """Verify get_gpu_info returns a dictionary with 'status' and 'details' keys."""
    gpu = get_gpu_info()
    assert isinstance(gpu, dict)
    assert "status" in gpu
    assert "details" in gpu
    assert len(gpu["status"]) > 0


def test_check_dependencies():
    """Verify check_dependencies inspects all configured ML packages."""
    deps = check_dependencies()
    assert isinstance(deps, dict)
    assert "numpy" in deps
    assert "scikit-learn" in deps
    assert "torch" in deps
    assert "beautifulsoup4" in deps


def test_check_repository_structure():
    """Verify check_repository_structure correctly confirms all directory trees exist."""
    status = check_repository_structure()
    assert isinstance(status, dict)
    assert len(status) >= 20
    # Every required directory in this freshly initialized repository must be present
    assert all(status.values()), f"Missing directories: {[d for d, p in status.items() if not p]}"
