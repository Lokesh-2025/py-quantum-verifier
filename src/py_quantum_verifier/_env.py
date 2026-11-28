"""Environment access with .env support.

Credentials (``IBM_QUANTUM_TOKEN``, ``IONQ_API_KEY`` ...) are read from the process environment, and from a
``.env`` file if one is found in the current directory or any parent. Variables that are already set in the
environment are never overwritten by the file. Set ``PQV_NO_DOTENV=1`` to skip loading a ``.env`` entirely.
"""
from __future__ import annotations

import os

_loaded_paths: set[str] = set()


def load_env(path: str | None = None) -> str | None:
    """Load a ``.env`` file (never overriding existing variables). Returns the file used, or None.

    With no ``path``, searches upward from the current directory. Safe to call repeatedly.
    """
    if os.environ.get("PQV_NO_DOTENV") == "1" and path is None:
        return None
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:  # python-dotenv is a core dependency; tolerate a broken install
        return None
    found = path or find_dotenv(usecwd=True)
    if not found or not os.path.isfile(found):
        return None
    found = os.path.abspath(found)
    if found not in _loaded_paths:
        load_dotenv(found, override=False)
        _loaded_paths.add(found)
    return found


def env(name: str, default: str | None = None) -> str | None:
    """``os.getenv`` that first makes sure a ``.env`` file has been loaded."""
    load_env()
    return os.environ.get(name, default)
