"""Asynchronous background CPU worker for DomeLight HDRI decode, L2 SH, peaks, and 2D CDF."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import shiboken6
from PySide6.QtCore import QObject, Qt, Signal

_LOGGER = logging.getLogger(__name__)

_IBL_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="uc_dome_ibl")


def _shutdown_ibl_executor() -> None:
    try:
        _IBL_EXECUTOR.shutdown(wait=True, cancel_futures=True)
    except Exception as _exc:
        _LOGGER.debug("IBL executor cancel shutdown fallback: %s", _exc)
        try:
            _IBL_EXECUTOR.shutdown(wait=True)
        except Exception as _exc2:
            _LOGGER.debug("IBL executor shutdown failed: %s", _exc2)


atexit.register(_shutdown_ibl_executor)


class AsyncDomeIblCoordinator(QObject):
    """Runs DomeLight HDRI OIIO decode / CDF / L2 SH / peaks off the GUI thread and uploads under main GL context."""

    _payload_ready = Signal(int, object)

    def __init__(self, viewport: Any):
        super().__init__(viewport)
        self._vp_ref = weakref.ref(viewport)
        self._lock = threading.Lock()
        self._job_gen: int = 0
        self._cancelled: bool = False
        self._in_flight_key: Optional[Tuple[Any, ...]] = None
        self._in_flight_future: Optional[Future] = None
        self._payload_ready.connect(self._on_payload_ready, Qt.ConnectionType.QueuedConnection)

    def has_pending(self) -> bool:
        with self._lock:
            fut = self._in_flight_future
            return bool(fut is not None and not fut.done())

    def cancel_all(self) -> None:
        with self._lock:
            self._job_gen += 1
            self._in_flight_key = None
            fut = self._in_flight_future
            self._in_flight_future = None
        if fut is not None:
            try:
                fut.cancel()
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            self._cancelled = True
        self.cancel_all()

    def schedule(
        self,
        file_path: str,
        colorspace: str,
        subtract_sun: bool,
        dome_format: int,
        ctx_token: Optional[int],
        vram_epoch: int,
    ) -> bool:
        """Schedules background CPU preparation if not already queued/completed. Returns True if queued."""
        if not file_path or not ctx_token:
            return False
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cs_key = (colorspace or "Linear Rec.709").lower()
        fmt = int(dome_format)
        full_key = (int(ctx_token), norm_path, cs_key, bool(subtract_sun), fmt, int(vram_epoch))

        with self._lock:
            if self._cancelled:
                return False
            if self._in_flight_key == full_key and self._in_flight_future is not None and not self._in_flight_future.done():
                return True
            self._job_gen += 1
            gen = self._job_gen
            self._in_flight_key = full_key
            old_fut = self._in_flight_future
            self._in_flight_future = None

        if old_fut is not None:
            try:
                old_fut.cancel()
            except Exception:
                pass

        def _worker() -> None:
            with self._lock:
                if self._cancelled or gen != self._job_gen:
                    return
            from usd_composer.renderer.textures import TextureManager

            payload = TextureManager._prepare_dome_ibl_cpu(
                norm_path,
                colorspace=colorspace,
                subtract_sun=bool(subtract_sun),
                dome_format=fmt,
            )
            if payload is None:
                with self._lock:
                    if gen == self._job_gen:
                        self._in_flight_key = None
                return
            payload["ctx_token"] = int(ctx_token)
            payload["vram_epoch"] = int(vram_epoch)
            payload["full_key"] = full_key
            with self._lock:
                if self._cancelled or gen != self._job_gen:
                    return
            try:
                if shiboken6.isValid(self):
                    self._payload_ready.emit(gen, payload)
            except RuntimeError:
                pass

        fut = _IBL_EXECUTOR.submit(_worker)
        with self._lock:
            if self._cancelled or gen != self._job_gen:
                fut.cancel()
                return False
            self._in_flight_future = fut
        return True

    def wait_for_pending(self, timeout_ms: int = 5000) -> bool:
        """Waits for the active background worker (if any) and flushes Qt queued delivery."""
        with self._lock:
            fut = self._in_flight_future
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=max(0.05, float(timeout_ms) / 1000.0))
            except Exception as _exc:
                _LOGGER.debug("wait_for_pending future error: %s", _exc)
                return False
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        return True

    def _on_payload_ready(self, gen: int, payload: Any) -> None:
        with self._lock:
            if self._cancelled or gen != self._job_gen or not isinstance(payload, dict):
                return
            self._in_flight_key = None
            self._in_flight_future = None

        vp = self._vp_ref()
        if vp is None or not shiboken6.isValid(vp) or getattr(vp, "_gl_cleaned", False):
            return
        if int(getattr(vp, "_gl_ctx_token", 0) or 0) != int(payload.get("ctx_token", -1)):
            return

        r = getattr(vp, "renderer", None)
        if r is None:
            return
        if int(getattr(r, "_lookdev_vram_epoch", 0)) != int(payload.get("vram_epoch", -2)):
            return
        cur_tex = getattr(r, "dome_texture_path", None)
        if not cur_tex or os.path.normpath(os.path.abspath(cur_tex)) != payload.get("norm_path"):
            return
        if int(getattr(r, "dome_texture_format", 0) or 0) != int(payload.get("dome_format", -1)):
            return

        from PySide6.QtGui import QOpenGLContext
        ctx = vp.context()
        if ctx is None or not shiboken6.isValid(ctx) or not ctx.isValid():
            return

        already_current = (QOpenGLContext.currentContext() is ctx)
        made_current = False
        if not already_current:
            try:
                vp.makeCurrent()
                made_current = True
            except Exception:
                return
        try:
            from usd_composer.renderer.textures import TextureManager

            TextureManager._upload_dome_ibl_payload(
                payload,
                upload_lookdev_cube=(getattr(vp, "render_engine", "OpenGL") != "RTX"),
            )
            r._defer_uncached_dome_ibl = False
            if hasattr(r, "invalidate_shadow_cache"):
                r.invalidate_shadow_cache()
            if hasattr(r, "reset_taa_history"):
                r.reset_taa_history()
            if getattr(vp, "render_engine", "OpenGL") == "RTX" and getattr(vp, "pathtracer", None) is not None:
                vp.pathtracer.reset_accumulation()
        except Exception as _exc:
            _LOGGER.warning("Async Dome IBL GPU upload failed: %s", _exc)
            r._defer_uncached_dome_ibl = False
        finally:
            if made_current:
                try:
                    vp.doneCurrent()
                except Exception as _exc:
                    _LOGGER.debug("Async Dome IBL doneCurrent failed: %s", _exc)

        try:
            if getattr(vp, "render_engine", "OpenGL") == "OpenGL" and hasattr(vp, "_start_gl_convergence_burst"):
                vp._start_gl_convergence_burst(7)
            else:
                vp.update()
        except Exception:
            pass
