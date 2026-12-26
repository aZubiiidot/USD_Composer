"""
USD Composer - Houdini Solaris (LOP) style node-based USD authoring tool.
"""

import logging
import os
import sys
import tempfile

_LOGGER = logging.getLogger(__name__)

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def _dir_is_writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, f".uc_write_probe_{os.getpid()}.tmp")
        with open(probe, "wb") as f:
            f.write(b"1")
            f.flush()
        os.remove(probe)
        # If an existing OptiX cache DB is present, verify we can open it for writing too
        for db_name in ("optix7cache.db",):
            db_path = os.path.join(path, db_name)
            if os.path.exists(db_path):
                with open(db_path, "r+b"):
                    pass
        return True
    except Exception:
        return False


def _ensure_writable_optix_cache_path() -> str:
    candidate = os.environ.get("OPTIX_CACHE_PATH", "").strip()
    if not candidate:
        candidate = os.path.join(
            os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
            "USDComposer",
            "optix_cache",
        )
    if _dir_is_writable(candidate):
        os.environ["OPTIX_CACHE_PATH"] = candidate
        return candidate
    fallback = os.path.join(tempfile.gettempdir(), "USDComposer", "optix_cache")
    try:
        os.makedirs(fallback, exist_ok=True)
    except Exception as _exc:
        _LOGGER.debug("OptiX fallback dir creation skipped: %s", _exc)
    os.environ["OPTIX_CACHE_PATH"] = fallback
    return fallback


_ensure_writable_optix_cache_path()

# Register USD Composer's own codeless schema plugins cleanly with standalone OpenUSD
try:
    from usd_composer.schemas import ensure_plugins_registered
    ensure_plugins_registered()
except Exception as _exc:
    _LOGGER.warning("Automatic schema plugin registration failed during startup: %s", _exc)

__version__ = "1.0.0"
