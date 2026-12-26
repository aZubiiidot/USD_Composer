"""
Central logging, crash-dump (`faulthandler` + `sys.excepthook`), and log folder utilities for USD Composer.
"""

from __future__ import annotations

import atexit
import faulthandler
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import tempfile
import threading
import traceback
from typing import Optional

_PACKAGE_LOGGER_NAME = "usd_composer"
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024
_DEFAULT_BACKUP_COUNT = 5

_STATE_LOCK = threading.Lock()
_LOG_DIR: Optional[str] = None
_LOG_FILE_PATH: Optional[str] = None
_CRASH_FILE_PATH: Optional[str] = None
_LOG_HANDLER: Optional[RotatingFileHandler] = None
_CRASH_FH = None
_PREV_EXCEPTHOOK = None
_PREV_THREAD_EXCEPTHOOK = None
_EXCEPTHOOK_INSTALLED = False


def _is_dir_writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, f".uc_log_probe_{os.getpid()}.tmp")
        with open(probe, "wb") as f:
            f.write(b"1")
        os.remove(probe)
        return True
    except OSError:
        return False


def resolve_log_dir(explicit_dir: Optional[str] = None) -> str:
    """Resolves a writable log directory via explicit arg, USD_COMPOSER_LOG_DIR, LOCALAPPDATA, or tempfile fallback."""
    candidates = []
    if explicit_dir and str(explicit_dir).strip():
        candidates.append(str(explicit_dir).strip())
    env_dir = os.environ.get("USD_COMPOSER_LOG_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)
    base_local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    candidates.append(os.path.join(base_local, "USDComposer", "logs"))
    candidates.append(os.path.join(tempfile.gettempdir(), "USDComposer", "logs"))

    for cand in candidates:
        norm = os.path.normpath(os.path.abspath(cand))
        if _is_dir_writable(norm):
            return norm

    fallback = os.path.join(tempfile.gettempdir(), "USDComposer", "logs")
    os.makedirs(fallback, exist_ok=True)
    return fallback


def _parse_log_level(level: Optional[str] = None) -> int:
    raw = level if level is not None else os.environ.get("USD_COMPOSER_LOG_LEVEL", "INFO")
    if isinstance(raw, int):
        return raw
    name = str(raw or "INFO").strip().upper()
    mapping = {
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARN": logging.WARNING,
        "WARNING": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
    }
    return mapping.get(name, logging.INFO)


def _should_show_crash_dialog() -> bool:
    """Returns True only when a non-offscreen Qt GUI is actively running outside test harnesses."""
    if "unittest" in sys.modules or "pytest" in sys.modules:
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return False
    if os.environ.get("USD_COMPOSER_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            return False
        if str(app.platformName() or "").strip().lower() == "offscreen":
            return False
        return any(w.isVisible() for w in app.topLevelWidgets())
    except Exception:
        return False


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logger.critical("Unhandled exception:\n%s", formatted.rstrip())
    for h in list(logger.handlers):
        try:
            h.flush()
        except Exception:
            pass

    if _should_show_crash_dialog():
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if threading.current_thread() is threading.main_thread() and QApplication.instance() is not None:
                log_loc = _LOG_FILE_PATH or resolve_log_dir()
                summary = f"{exc_type.__name__}: {exc_value}"
                QMessageBox.critical(
                    None,
                    "USD Composer - Unhandled Error",
                    f"{summary}\n\nFull details were written to:\n{log_loc}",
                )
        except Exception:
            pass

    if _PREV_EXCEPTHOOK is not None and _PREV_EXCEPTHOOK is not _excepthook:
        _PREV_EXCEPTHOOK(exc_type, exc_value, exc_tb)


def _threading_excepthook(args) -> None:
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    formatted = "".join(
        traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
    )
    t_name = getattr(args.thread, "name", "<unknown>")
    logger.critical("Unhandled thread exception (%s):\n%s", t_name, formatted.rstrip())
    for h in list(logger.handlers):
        try:
            h.flush()
        except Exception:
            pass


def shutdown_logging() -> None:
    """Flushes and closes open log and faulthandler handles cleanly (important for Windows file locks)."""
    global _LOG_HANDLER, _CRASH_FH
    with _STATE_LOCK:
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        if _LOG_HANDLER is not None:
            try:
                _LOG_HANDLER.flush()
            except Exception:
                pass
            try:
                logger.removeHandler(_LOG_HANDLER)
            except Exception:
                pass
            try:
                _LOG_HANDLER.close()
            except Exception:
                pass
            _LOG_HANDLER = None

        try:
            if faulthandler.is_enabled():
                faulthandler.disable()
        except Exception:
            pass

        if _CRASH_FH is not None:
            try:
                _CRASH_FH.flush()
            except Exception:
                pass
            try:
                _CRASH_FH.close()
            except Exception:
                pass
            _CRASH_FH = None


def setup_logging(
    log_dir: Optional[str] = None,
    level: Optional[str] = None,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    backup_count: int = _DEFAULT_BACKUP_COUNT,
    install_excepthook: bool = True,
    enable_faulthandler: bool = True,
) -> str:
    """Initializes rotating file logging, crash faulthandler, and sys.excepthook."""
    global _LOG_DIR, _LOG_FILE_PATH, _CRASH_FILE_PATH, _LOG_HANDLER, _CRASH_FH
    global _PREV_EXCEPTHOOK, _PREV_THREAD_EXCEPTHOOK, _EXCEPTHOOK_INSTALLED

    resolved_dir = resolve_log_dir(log_dir)
    log_path = os.path.join(resolved_dir, "usd_composer.log")
    crash_path = os.path.join(resolved_dir, "crash.log")
    log_level = _parse_log_level(level)

    shutdown_logging()

    with _STATE_LOCK:
        _LOG_DIR = resolved_dir
        _LOG_FILE_PATH = log_path
        _CRASH_FILE_PATH = crash_path

        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.setLevel(log_level)

        handler = RotatingFileHandler(
            log_path,
            maxBytes=max(64, int(max_bytes)),
            backupCount=max(1, int(backup_count)),
            encoding="utf-8",
        )
        handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s (%(threadName)s): %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        _LOG_HANDLER = handler

        if enable_faulthandler:
            try:
                fh = open(crash_path, "a", encoding="utf-8", buffering=1)
                _CRASH_FH = fh
                faulthandler.enable(file=fh, all_threads=True)
            except Exception as exc:
                logger.warning("Failed to enable faulthandler into %s: %s", crash_path, exc)

        if install_excepthook:
            if not _EXCEPTHOOK_INSTALLED:
                _PREV_EXCEPTHOOK = sys.excepthook
                _PREV_THREAD_EXCEPTHOOK = getattr(threading, "excepthook", None)
                _EXCEPTHOOK_INSTALLED = True
            sys.excepthook = _excepthook
            if hasattr(threading, "excepthook"):
                threading.excepthook = _threading_excepthook

        logger.info("Logging initialized: dir=%s level=%s", resolved_dir, logging.getLevelName(log_level))
    return resolved_dir


def uninstall_excepthook() -> None:
    """Restores previous sys.excepthook and threading.excepthook if installed by setup_logging()."""
    global _EXCEPTHOOK_INSTALLED
    if _EXCEPTHOOK_INSTALLED:
        if _PREV_EXCEPTHOOK is not None:
            sys.excepthook = _PREV_EXCEPTHOOK
        if _PREV_THREAD_EXCEPTHOOK is not None and hasattr(threading, "excepthook"):
            threading.excepthook = _PREV_THREAD_EXCEPTHOOK
        _EXCEPTHOOK_INSTALLED = False


def get_log_dir() -> str:
    """Returns the active or default writable log directory."""
    if _LOG_DIR and os.path.isdir(_LOG_DIR):
        return _LOG_DIR
    return resolve_log_dir()


def get_log_file_path() -> str:
    return _LOG_FILE_PATH or os.path.join(get_log_dir(), "usd_composer.log")


def get_crash_log_file_path() -> str:
    return _CRASH_FILE_PATH or os.path.join(get_log_dir(), "crash.log")


def open_log_folder() -> bool:
    """Opens the active log directory in the OS file explorer."""
    target = get_log_dir()
    os.makedirs(target, exist_ok=True)
    if sys.platform.startswith("win") and hasattr(os, "startfile"):
        try:
            os.startfile(target)  # type: ignore[attr-defined]
            return True
        except OSError:
            pass
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(target)))
    except Exception:
        return False


atexit.register(shutdown_logging)
