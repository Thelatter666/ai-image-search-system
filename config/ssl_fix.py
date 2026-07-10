"""
macOS SSL certificate workaround.

On some macOS installations Python may lack root certificates, causing
SSL verification failures when downloading model weights (YOLO, ResNet).

Import this module once before any HTTPS requests (e.g., in the app entry point
or batch script) to set the ``SSL_CERT_FILE`` environment variable.
"""

from __future__ import annotations

import os


def fix_ssl_certificates() -> None:
    """Set ``SSL_CERT_FILE`` from certifi or pip's vendored certifi, if available."""
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    try:
        import pip._vendor.certifi as _pip_certifi  # type: ignore[import-not-found]
        os.environ.setdefault("SSL_CERT_FILE", _pip_certifi.where())
    except ImportError:
        pass
