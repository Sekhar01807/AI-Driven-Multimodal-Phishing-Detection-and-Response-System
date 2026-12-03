#!/usr/bin/env python3
"""Environment Verification Script.

Inspects the host environment, hardware resources, GPU availability, and installed
machine-learning dependencies for the AI-Driven Multimodal Phishing Detection project.

This script relies exclusively on Python standard library modules by default, gracefully
detecting optional packages (such as psutil and torch) when present.
"""

import os
import sys
import platform
import shutil
import importlib.util
from pathlib import Path
from typing import Dict, Tuple, Optional


def get_memory_info() -> Tuple[Optional[float], Optional[float]]:
    """Retrieve total and available RAM in Gigabytes (GB).
    
    Uses psutil if available; falls back to ctypes Win32 API on Windows.
    """
    # 1. Try psutil
    try:
        import psutil
        mem = psutil.virtual_memory()
        return round(mem.total / (1024 ** 3), 2), round(mem.available / (1024 ** 3), 2)
    except ImportError:
        pass

    # 2. Windows ctypes fallback
    if platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
                avail_gb = round(stat.ullAvailPhys / (1024 ** 3), 2)
                return total_gb, avail_gb
        except Exception:
            pass

    return None, None


def get_gpu_info() -> Dict[str, str]:
    """Inspect GPU hardware availability via PyTorch or system utilities."""
    gpu_info = {
        "status": "Not detected",
        "details": "No GPU acceleration available or PyTorch not installed.",
    }

    # Check via torch if installed
    try:
        import torch
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            devices = [torch.cuda.get_device_name(i) for i in range(count)]
            cuda_ver = torch.version.cuda
            gpu_info["status"] = f"CUDA Available ({count} device(s))"
            gpu_info["details"] = f"Devices: {', '.join(devices)} | CUDA Version: {cuda_ver}"
            return gpu_info
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_info["status"] = "Apple Silicon MPS Available"
            gpu_info["details"] = "Metal Performance Shaders accelerated"
            return gpu_info
        else:
            gpu_info["status"] = "CPU Only"
            gpu_info["details"] = "PyTorch is installed with CPU-only runtime."
            return gpu_info
    except ImportError:
        pass

    # Fallback: check if nvidia-smi exists in PATH
    smi = shutil.which("nvidia-smi")
    if smi:
        gpu_info["status"] = "Hardware Found (NVIDIA)"
        gpu_info["details"] = f"nvidia-smi located at {smi}, but PyTorch is not yet installed."
        return gpu_info

    return gpu_info


def check_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check availability and version of key machine-learning dependencies."""
    packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("beautifulsoup4", "bs4"),
        ("lxml", "lxml"),
        ("pillow", "PIL"),
        ("opencv-python", "cv2"),
        ("shap", "shap"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("pyyaml", "yaml"),
        ("pytest", "pytest"),
    ]

    results = {}
    for display_name, import_name in packages:
        spec = importlib.util.find_spec(import_name)
        if spec is None:
            results[display_name] = (False, "NOT INSTALLED")
        else:
            try:
                mod = importlib.import_module(import_name)
                ver = getattr(mod, "__version__", "Installed (version unknown)")
                results[display_name] = (True, ver)
            except Exception as e:
                results[display_name] = (True, f"Installed (import error: {e})")
    return results


def check_repository_structure() -> Dict[str, bool]:
    """Verify presence of all mandatory research directory trees."""
    required_dirs = [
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

    status = {}
    for d in required_dirs:
        status[d] = Path(d).is_dir()
    return status


def main() -> int:
    """Execute complete environment and repository audit."""
    print("=" * 80)
    print("AI-Driven Multimodal Phishing Detection and Response System")
    print("Environment & Infrastructure Verification")
    print("=" * 80)

    # 1. Host Information
    print("\n[1] HOST ENVIRONMENT & HARDWARE:")
    print(f"  • Operating System   : {platform.system()} {platform.release()} (Version: {platform.version()})")
    print(f"  • Architecture       : {platform.machine()} ({platform.architecture()[0]})")
    print(f"  • Processor          : {platform.processor() or 'Undetected'}")
    print(f"  • CPU Logical Cores  : {os.cpu_count() or 'Unknown'}")

    total_ram, avail_ram = get_memory_info()
    if total_ram is not None and avail_ram is not None:
        print(f"  • System RAM         : {total_ram} GB total | {avail_ram} GB available")
    else:
        print("  • System RAM         : Unable to query directly via standard API")

    # 2. Python Runtime
    print("\n[2] PYTHON RUNTIME:")
    print(f"  • Python Version     : {platform.python_version()} ({platform.python_implementation()})")
    print(f"  • Executable Path    : {sys.executable}")
    py_version_ok = sys.version_info >= (3, 9)
    print(f"  • Version Requirement: >= 3.9 [{'PASS' if py_version_ok else 'FAIL'}]")

    # 3. GPU Acceleration
    print("\n[3] HARDWARE ACCELERATION / GPU:")
    gpu = get_gpu_info()
    print(f"  • Status             : {gpu['status']}")
    print(f"  • Details            : {gpu['details']}")

    # 4. Machine Learning Dependencies
    print("\n[4] RESEARCH DEPENDENCIES AUDIT:")
    deps = check_dependencies()
    missing_deps = []
    print(f"  {'Package':<20} | {'Status':<12} | {'Version / Details'}")
    print("  " + "-" * 65)
    for pkg, (installed, info) in deps.items():
        status_str = "INSTALLED" if installed else "MISSING"
        print(f"  {pkg:<20} | {status_str:<12} | {info}")
        if not installed:
            missing_deps.append(pkg)

    # 5. Directory Structure Audit
    print("\n[5] REPOSITORY DIRECTORY AUDIT:")
    dir_status = check_repository_structure()
    all_dirs_present = all(dir_status.values())
    missing_dirs = [d for d, present in dir_status.items() if not present]
    if all_dirs_present:
        print(f"  • Structure Status   : ALL {len(dir_status)} MANDATORY DIRECTORIES VERIFIED")
    else:
        print(f"  • Structure Status   : {len(missing_dirs)} DIRECTORIES MISSING ({', '.join(missing_dirs)})")

    # Summary
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY:")
    if missing_deps:
        print(f"  [!] Missing dependencies ({len(missing_deps)}): {', '.join(missing_deps)}")
        print("      To install within your research virtual environment, run:")
        print("      pip install -r requirements.txt")
    else:
        print("  [✓] All core research dependencies are installed.")

    if not all_dirs_present:
        print(f"  [!] Missing required directories: {missing_dirs}")
        return 1

    print("  [✓] Repository structure integrity check PASSED.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
