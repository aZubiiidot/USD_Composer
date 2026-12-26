"""Python bridge over native C++/CUDA/OptiX 9.1 + OpenGL zero-copy interop."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None


def is_optix_interop_available() -> bool:
    return bool(_NATIVE is not None and hasattr(_NATIVE, "has_optix_support") and _NATIVE.has_optix_support())


def get_optix_module_path(name: str = "optix_smoke", prefer_ptx: bool = False) -> str:
    base_dir = os.path.dirname(__file__)
    ext = ".ptx" if prefer_ptx else ".optixir"
    cand = os.path.join(base_dir, f"{name}{ext}")
    if os.path.isfile(cand):
        return cand
    alt = os.path.join(base_dir, f"{name}{'.optixir' if prefer_ptx else '.ptx'}")
    return alt if os.path.isfile(alt) else cand


class OptixGLBridge:
    """Manages an active OptiX 9.1 + CUDA + OpenGL interop session bound to the current GL context."""

    def __init__(self):
        self._session: Optional[Any] = None
        self._device_info: Optional[Dict[str, Any]] = None

    @property
    def is_initialized(self) -> bool:
        return bool(self._session is not None and self._session.is_initialized())

    @property
    def device_info(self) -> Optional[Dict[str, Any]]:
        return self._device_info

    def ensure_initialized(self, debug_validation: bool = False) -> Dict[str, Any]:
        if not is_optix_interop_available():
            raise RuntimeError("usd_composer_native built without OptiX/CUDA interop support")
        if self._session is None:
            self._session = _NATIVE.OptixInteropSession()
        if not self._session.is_initialized():
            self._device_info = dict(self._session.init_with_current_gl(bool(debug_validation)))
        return self._device_info

    def ensure_linear_aovs(self, width: int, height: int) -> Tuple[int, int, int]:
        if not self.is_initialized:
            raise RuntimeError("OptixGLBridge not initialized")
        return self._session.ensure_linear_aovs(int(width), int(height))

    def map_vbo(self, gl_buf_id: int) -> Tuple[int, int]:
        if not self.is_initialized:
            raise RuntimeError("OptixGLBridge not initialized")
        return self._session.map_gl_buffer(int(gl_buf_id))

    def unmap_vbo(self, gl_buf_id: int):
        if self._session is not None:
            self._session.unmap_gl_buffer(int(gl_buf_id))

    def unregister_vbo(self, gl_buf_id: int):
        if self._session is not None:
            self._session.unregister_gl_buffer(int(gl_buf_id))

    def release_transient_buffers(self):
        if self._session is not None and hasattr(self._session, "release_transient_buffers"):
            try:
                self._session.release_transient_buffers()
            except Exception:
                pass

    def run_smoke_render(
        self,
        color_tex_id: int,
        albedo_tex_id: int,
        gbuf_tex_id: int,
        width: int,
        height: int,
        eye_pos: Sequence[float],
        inv_view: np.ndarray,
        inv_proj: np.ndarray,
        module_path: Optional[str] = None,
    ):
        if not self.is_initialized:
            raise RuntimeError("OptixGLBridge not initialized")
        if module_path is None:
            drv_ver = int((self._device_info or {}).get("cuda_driver_version", 0))
            mpath = get_optix_module_path("optix_smoke", prefer_ptx=(drv_ver < 13050))
        else:
            mpath = module_path
        eye_c = np.ascontiguousarray(eye_pos[:3], dtype=np.float32)
        iv_c = np.ascontiguousarray(inv_view, dtype=np.float32).reshape(4, 4)
        ip_c = np.ascontiguousarray(inv_proj, dtype=np.float32).reshape(4, 4)
        self._session.launch_interop_smoke(
            mpath,
            int(color_tex_id),
            int(albedo_tex_id),
            int(gbuf_tex_id),
            int(width),
            int(height),
            eye_c,
            iv_c,
            ip_c,
        )

    def cleanup(self):
        if self._session is not None:
            try:
                self._session.cleanup()
            except Exception:
                pass
            self._session = None
        self._device_info = None
