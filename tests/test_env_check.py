"""
Environment verification test.

Run with:  python -m pytest tests/test_env_check.py -v

Confirms all critical dependencies are installed and importable.
"""

import importlib
import sys

import pytest


@pytest.mark.parametrize("module_name,expected_min_version", [
    # Web framework
    ("fastapi",          None),
    ("uvicorn",          None),

    # Computer vision
    ("cv2",              "4.9"),
    ("skimage",          None),

    # Deep learning
    ("torch",            "2.2"),
    ("torchvision",      "0.17"),
    ("ultralytics",      None),

    # Database
    ("psycopg2",         None),
    ("pgvector",         None),

    # Data & validation
    ("pydantic",         "2.7"),
    ("pydantic_settings", None),

    # Utilities
    ("numpy",            "1.26"),
    ("PIL",              None),
    ("sqlalchemy",       "2.0"),
    ("httpx",            None),
    ("dotenv",           None),
])
def test_dependency_importable(module_name: str, expected_min_version: str | None) -> None:
    """Each dependency should be importable."""
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        pytest.fail(f"Cannot import '{module_name}': {exc}")
    assert mod is not None

    if expected_min_version:
        version = getattr(mod, "__version__", None)
        if version:
            from packaging.version import Version
            assert Version(version) >= Version(expected_min_version), (
                f"{module_name} version {version} < {expected_min_version}"
            )


def test_python_version() -> None:
    """Require Python ≥ 3.10."""
    assert sys.version_info >= (3, 10), f"Python {sys.version_info} < 3.10"


def test_torch_cuda_or_cpu() -> None:
    """PyTorch should report at least a CPU device."""
    import torch
    assert torch.device("cpu") is not None
    # Log CUDA availability (not a hard requirement)
    print(f"\n  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device:    {torch.cuda.get_device_name(0)}")
