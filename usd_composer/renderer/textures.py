"""OpenGL 2D texture and HDR environment loading/caching."""

from __future__ import annotations
import atexit
import ctypes
import hashlib
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, Tuple, List, Set, Any
import numpy as np
from OpenGL import GL

_LOGGER = logging.getLogger(__name__)

_TEX_DECODE_POOL = ThreadPoolExecutor(max_workers=min(8, max(2, (os.cpu_count() or 4))))


def _shutdown_tex_pool():
    try:
        _TEX_DECODE_POOL.shutdown(wait=True, cancel_futures=True)
    except Exception as _exc:
        _LOGGER.debug("Texture decode pool cancel shutdown fallback: %s", _exc)
        try:
            _TEX_DECODE_POOL.shutdown(wait=True)
        except Exception as _exc2:
            _LOGGER.debug("Texture decode pool shutdown failed: %s", _exc2)


atexit.register(_shutdown_tex_pool)


_CTX_EPOCH_COUNTER: int = 0
_HGLRC_ACTIVE_TOKEN: Dict[int, int] = {}


def _current_gl_ctx_id() -> int:
    global _CTX_EPOCH_COUNTER
    try:
        hglrc = int(ctypes.windll.opengl32.wglGetCurrentContext() or 0)
    except Exception:
        return 0
    if hglrc == 0:
        return 0
    tok = _HGLRC_ACTIVE_TOKEN.get(hglrc)
    if tok is None:
        _CTX_EPOCH_COUNTER += 1
        tok = _CTX_EPOCH_COUNTER
        _HGLRC_ACTIVE_TOKEN[hglrc] = tok
    return tok


class TextureManager:
    """Caches and uploads 2D and HDR/EXR image textures into OpenGL with mipmapping."""
    _cache: Dict[Tuple[int, str], int] = {}
    _cache_meta: Dict[Tuple[int, str], Dict[str, Any]] = {}
    _array_cache: "OrderedDict[Tuple, int]" = OrderedDict()
    _array_vram_bytes: Dict[Tuple, int] = {}
    _dome_peak_cache: Dict[Any, Tuple[List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]], float]] = {}
    _dome_cdf_data_cache: Dict[Any, np.ndarray] = {}
    _dome_cdf_gl_cache: Dict[Tuple[int, Any], int] = {}
    _dome_ibl_cache: Dict[Tuple[int, str, str, bool, int], Dict[str, object]] = {}
    _hdr_cpu_cache: "OrderedDict[Tuple[str, int, int], np.ndarray]" = OrderedDict()
    _hdr_cpu_lock: threading.Lock = threading.Lock()
    _HDR_CPU_CACHE_MAX: int = 4
    _ies_profile_cache: Dict[str, Optional[np.ndarray]] = {}
    _ies_lut_gl_cache: Dict[Tuple[int, Tuple[str, ...]], int] = {}
    _brdf_lut_cache: Dict[int, int] = {}
    _ibl_comp_progs: Dict[Tuple[int, str], int] = {}
    _ocio_lut_gl_cache: Dict[Tuple[int, str, str, str, int], int] = {}
    _dds_lock_guard: threading.Lock = threading.Lock()
    _dds_path_locks: Dict[str, threading.Lock] = {}
    _dds_prewarm_lock: threading.Lock = threading.Lock()
    _dds_prewarm_seen: Set[str] = set()
    _dds_prewarm_futures: Set[Any] = set()

    CDF_W: int = 512
    CDF_H: int = 256

    @classmethod
    def register_current_context(cls) -> int:
        """Assigns a fresh monotonic context-epoch token for the current HGLRC."""
        global _CTX_EPOCH_COUNTER
        try:
            hglrc = int(ctypes.windll.opengl32.wglGetCurrentContext() or 0)
        except Exception:
            return 0
        if hglrc == 0:
            return 0
        _CTX_EPOCH_COUNTER += 1
        tok = _CTX_EPOCH_COUNTER
        _HGLRC_ACTIVE_TOKEN[hglrc] = tok
        return tok

    @classmethod
    def clear_context(cls, ctx_token: Optional[int] = None):
        """Deletes GL resources belonging only to the specified (or current) context epoch."""
        try:
            hglrc = int(ctypes.windll.opengl32.wglGetCurrentContext() or 0)
        except Exception:
            hglrc = 0
        if ctx_token is None:
            if hglrc == 0:
                return
            ctx_token = _HGLRC_ACTIVE_TOKEN.pop(hglrc, None)
        else:
            for k_h, v_t in list(_HGLRC_ACTIVE_TOKEN.items()):
                if v_t == ctx_token:
                    _HGLRC_ACTIVE_TOKEN.pop(k_h, None)
        if not ctx_token:
            return

        def _del_tex(tid: int):
            if tid:
                try:
                    GL.glDeleteTextures([int(tid)])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteTextures context cleanup failed: %s", _exc)

        for d in (cls._cache, cls._array_cache, cls._dome_cdf_gl_cache, cls._ocio_lut_gl_cache, cls._ies_lut_gl_cache):
            for k in [key for key in d.keys() if isinstance(key, tuple) and len(key) > 0 and key[0] == ctx_token]:
                _del_tex(d.pop(k, 0))
                if d is cls._cache:
                    cls._cache_meta.pop(k, None)
                elif d is cls._array_cache:
                    cls._array_vram_bytes.pop(k, None)

        for k in [key for key in cls._dome_ibl_cache.keys() if isinstance(key, tuple) and len(key) > 0 and key[0] == ctx_token]:
            bundle = cls._dome_ibl_cache.pop(k, {})
            for bkey in ("env_cubemap", "prefilter_cubemap"):
                _del_tex(int(bundle.get(bkey, 0) or 0))

        if ctx_token in cls._brdf_lut_cache:
            _del_tex(cls._brdf_lut_cache.pop(ctx_token, 0))

        for k in [key for key in cls._ibl_comp_progs.keys() if isinstance(key, tuple) and len(key) > 0 and key[0] == ctx_token]:
            prog = cls._ibl_comp_progs.pop(k, 0)
            if prog:
                try:
                    GL.glDeleteProgram(int(prog))
                except Exception as _exc:
                    _LOGGER.debug("glDeleteProgram IBL context cleanup failed: %s", _exc)

        cls._bc_caps_cache.pop(ctx_token, None)
        try:
            from usd_composer.renderer.ltc_lut import LTCTextureManager
            LTCTextureManager.clear_context(ctx_token)
        except Exception as _exc:
            _LOGGER.debug("LTCTextureManager.clear_context failed: %s", _exc)
        try:
            from usd_composer.ui.viewport.hud_theme import _GridTextTextureCache
            if _GridTextTextureCache._instance is not None:
                _GridTextTextureCache._instance.clear_context(ctx_token)
        except Exception as _exc:
            _LOGGER.debug("_GridTextTextureCache.clear_context failed: %s", _exc)

    @classmethod
    def invalidate_resolution_caches(cls) -> None:
        """Invalidates CPU probe/dimension caches after resolution cap changes (safe outside GL)."""
        cls._probe_cache.clear()
        cls._source_dim_cache.clear()
        with cls._dds_prewarm_lock:
            cls._dds_prewarm_seen.clear()

    @classmethod
    def _probe_source_dimensions(cls, src_path: str) -> Optional[Tuple[int, int]]:
        """Reads source image (width, height) from header only, cached in memory by file stat key."""
        if not src_path:
            return None
        norm_p = os.path.normpath(os.path.abspath(src_path))
        try:
            st = os.stat(norm_p)
            mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
            stat_key = (norm_p, mtime_ns, int(st.st_size))
        except Exception:
            return None
        cached = cls._source_dim_cache.get(stat_key)
        if cached is not None:
            return cached
        dims: Optional[Tuple[int, int]] = None
        try:
            import OpenImageIO as oiio
            inp = oiio.ImageInput.open(norm_p)
            if inp:
                spec = inp.spec()
                w, h = int(spec.width), int(spec.height)
                inp.close()
                if w > 0 and h > 0:
                    dims = (w, h)
        except Exception:
            dims = None
        if dims is None:
            try:
                from PIL import Image
                with Image.open(norm_p) as im:
                    w, h = im.size
                    if w > 0 and h > 0:
                        dims = (int(w), int(h))
            except Exception as _exc:
                _LOGGER.debug("PIL source dimension probe failed for %s: %s", norm_p, _exc)
        if dims is not None:
            if len(cls._source_dim_cache) > 4096:
                cls._source_dim_cache.clear()
            cls._source_dim_cache[stat_key] = dims
        return dims

    @classmethod
    def _dds_target_dim_for_source(cls, src_w: int, src_h: int, max_dim: int) -> Tuple[int, int]:
        """Computes 4px-aligned target DDS dimensions matching _decode_image_for_dds."""
        w0 = max(1, int(src_w))
        h0 = max(1, int(src_h))
        if max_dim > 0 and max(w0, h0) > max_dim:
            if w0 >= h0:
                tw = max(4, (max_dim // 4) * 4)
                th = max(4, (max(4, int(round(h0 * (tw / float(w0))))) // 4) * 4)
            else:
                th = max(4, (max_dim // 4) * 4)
                tw = max(4, (max(4, int(round(w0 * (th / float(h0))))) // 4) * 4)
            return (tw, th)
        return (max(4, (w0 // 4) * 4), max(4, (h0 // 4) * 4))

    @classmethod
    def is_dds_fresh_for_cap(
        cls,
        dds_path: str,
        src_path: str,
        allowed_dxgi: Tuple[int, ...] = (80, 83, 98, 99),
        src_mtime: Optional[float] = None,
    ) -> Optional[bool]:
        """Returns True if dds_path matches mtime, DXGI, and DDS_SIDECAR_MAX_DIM; False if different DXGI; else None."""
        if not dds_path or not os.path.isfile(dds_path):
            return None
        try:
            from usd_composer.renderer import usd_composer_native as _native
            if not hasattr(_native, "dds_probe_header"):
                return None
            if src_mtime is None:
                src_mtime = float(os.stat(src_path).st_mtime)
            if float(os.stat(dds_path).st_mtime) < float(src_mtime) - 1e-3:
                return None
            hdr = _native.dds_probe_header(dds_path)
            if not hdr.get("valid"):
                return None
            if int(hdr.get("dxgi_format", 0)) not in allowed_dxgi:
                return False
            dds_w = int(hdr.get("width", 0) or 0)
            dds_h = int(hdr.get("height", 0) or 0)
            if dds_w <= 0 or dds_h <= 0:
                return None
            cap_dim = int(getattr(cls, "DDS_SIDECAR_MAX_DIM", 2048) or 0)
            if cap_dim < 0:
                cap_dim = 0
            # Fast perf guard: skip opening source image when sidecar already hits the requested cap.
            if cap_dim > 0 and max(dds_w, dds_h) >= (cap_dim - 4):
                return True
            src_dims = cls._probe_source_dimensions(src_path)
            if src_dims is not None:
                target_w, target_h = cls._dds_target_dim_for_source(src_dims[0], src_dims[1], cap_dim)
                if dds_w < (target_w - 4) or dds_h < (target_h - 4):
                    return None
            return True
        except Exception as _exc:
            _LOGGER.debug("DDS cap freshness probe failed for %s: %s", dds_path, _exc)
            return None

    @classmethod
    def clear_context_arrays(cls, ctx_token: Optional[int] = None) -> int:
        """Deletes scene 2D/Array textures for the specified (or current) GL context while keeping Dome/LUT/HUD caches."""
        if ctx_token is None:
            try:
                hglrc = int(ctypes.windll.opengl32.wglGetCurrentContext() or 0)
            except Exception:
                hglrc = 0
            ctx_token = _HGLRC_ACTIVE_TOKEN.get(hglrc) if hglrc else None
        if not ctx_token:
            return 0
        deleted = 0
        for d in (cls._array_cache, cls._cache):
            for k in [key for key in d.keys() if isinstance(key, tuple) and len(key) > 0 and key[0] == ctx_token]:
                tid = int(d.pop(k, 0) or 0)
                if d is cls._array_cache:
                    cls._array_vram_bytes.pop(k, None)
                if tid:
                    try:
                        GL.glDeleteTextures([tid])
                        deleted += 1
                    except Exception as _exc:
                        _LOGGER.debug("clear_context_arrays glDeleteTextures failed: %s", _exc)
        return deleted

    @classmethod
    def clear(cls):
        """Clears GL resources for the current GL context safely without destroying other active contexts' textures."""
        try:
            hglrc = int(ctypes.windll.opengl32.wglGetCurrentContext() or 0)
        except Exception:
            hglrc = 0
        cur_tok = _HGLRC_ACTIVE_TOKEN.get(hglrc) if hglrc else None
        if cur_tok is not None and any(v != cur_tok for v in _HGLRC_ACTIVE_TOKEN.values()):
            cls.clear_context(cur_tok)
            cls._dome_peak_cache.clear()
            cls._dome_cdf_data_cache.clear()
            cls._probe_cache.clear()
            return

        for tex_id in cls._cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear tex delete failed: %s", _exc)
        for tex_id in cls._dome_cdf_gl_cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear dome cdf delete failed: %s", _exc)
        for bundle in cls._dome_ibl_cache.values():
            for k in ("env_cubemap", "prefilter_cubemap"):
                tid = int(bundle.get(k, 0) or 0)
                if tid:
                    try:
                        GL.glDeleteTextures([tid])
                    except Exception as _exc:
                        _LOGGER.debug("TextureManager.clear dome ibl delete failed: %s", _exc)
        for tex_id in cls._brdf_lut_cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear brdf lut delete failed: %s", _exc)
        for prog in cls._ibl_comp_progs.values():
            try:
                GL.glDeleteProgram(int(prog))
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear ibl prog delete failed: %s", _exc)
        for tex_id in cls._ocio_lut_gl_cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear ocio lut delete failed: %s", _exc)
        for tex_id in cls._ies_lut_gl_cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear ies lut delete failed: %s", _exc)
        for tex_id in cls._array_cache.values():
            try:
                GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("TextureManager.clear array cache delete failed: %s", _exc)
        cls._cache.clear()
        cls._cache_meta.clear()
        cls._array_cache.clear()
        cls._array_vram_bytes.clear()
        cls._dome_peak_cache.clear()
        cls._dome_cdf_data_cache.clear()
        cls._dome_cdf_gl_cache.clear()
        with cls._dds_prewarm_lock:
            cls._dds_prewarm_seen.clear()
        cls._dome_ibl_cache.clear()
        cls._ies_lut_gl_cache.clear()
        cls._brdf_lut_cache.clear()
        cls._ibl_comp_progs.clear()
        cls._ocio_lut_gl_cache.clear()
        cls._bc_caps_cache.clear()
        cls._probe_cache.clear()
        cls._source_dim_cache.clear()
        with cls._hdr_cpu_lock:
            cls._hdr_cpu_cache.clear()
        _HGLRC_ACTIVE_TOKEN.clear()

    @classmethod
    def get_ocio_lut_texture(cls, color_manager, size: int = 33) -> Optional[int]:
        """Uploads/caches a 3D GL_TEXTURE_3D LUT generated via PyOpenColorIO."""
        if color_manager is None or not getattr(color_manager, "ocio_enabled", True):
            return None
        ctx_id = _current_gl_ctx_id()
        key = (
            ctx_id,
            str(getattr(color_manager, "active_display", "sRGB - Display")),
            str(getattr(color_manager, "active_view", "ACES 2.0 - SDR 100 nits (Rec.709)")),
            str(getattr(color_manager, "render_working_space", "Linear Rec.709 (sRGB)")),
            int(size),
        )
        if key in cls._ocio_lut_gl_cache:
            tid = cls._ocio_lut_gl_cache[key]
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for OCIO LUT: %s", _exc)
            cls._ocio_lut_gl_cache.pop(key, None)
        lut = color_manager.get_display_lut_3d(size=size)
        if lut is None:
            return None
        try:
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_3D, tid)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage3D(
                GL.GL_TEXTURE_3D, 0, GL.GL_RGB32F,
                size, size, size, 0,
                GL.GL_RGB, GL.GL_FLOAT, np.ascontiguousarray(lut, dtype=np.float32),
            )
            GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
            cls._ocio_lut_gl_cache[key] = tid
            return tid
        except Exception as e:
            print(f"[TextureManager OCIO LUT Error]: {e}")
            return None

    @classmethod
    def _load_hdr_float_raw(cls, file_path: Optional[str]) -> Optional[np.ndarray]:
        """Thread-safe CPU load + bounded cache of flipped float32 HDR/EXR image (3 or 4 channels)."""
        if not file_path or not os.path.exists(file_path):
            return None
        norm_path = os.path.normpath(os.path.abspath(file_path))
        try:
            st = os.stat(norm_path)
            cache_k = (norm_path, int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
        except Exception:
            cache_k = (norm_path, 0, 0)

        with cls._hdr_cpu_lock:
            cached = cls._hdr_cpu_cache.get(cache_k)
            if cached is not None:
                cls._hdr_cpu_cache.move_to_end(cache_k)
                return cached

        arr = None
        try:
            import OpenImageIO as oiio
            inp = oiio.ImageInput.open(norm_path)
            if inp:
                spec = inp.spec()
                w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                raw = inp.read_image("float")
                inp.close()
                if raw is not None and w > 0 and h > 0:
                    raw = np.flipud(np.asarray(raw, dtype=np.float32))
                    if nch == 1:
                        arr = np.ascontiguousarray(np.repeat(raw.reshape(h, w, 1), 3, axis=2), dtype=np.float32)
                    elif nch >= 4:
                        arr = np.ascontiguousarray(raw[:, :, :4], dtype=np.float32)
                    else:
                        arr = np.ascontiguousarray(raw[:, :, :3], dtype=np.float32)
        except Exception:
            arr = None

        if arr is None:
            try:
                from PIL import Image
                img = Image.open(norm_path).convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
                arr = np.ascontiguousarray(np.asarray(img, dtype=np.float32) / 255.0, dtype=np.float32)
            except Exception as _exc:
                _LOGGER.debug("_load_hdr_float_raw failed for '%s': %s", file_path, _exc)
                return None

        if arr is not None:
            with cls._hdr_cpu_lock:
                cls._hdr_cpu_cache[cache_k] = arr
                cls._hdr_cpu_cache.move_to_end(cache_k)
                while len(cls._hdr_cpu_cache) > cls._HDR_CPU_CACHE_MAX:
                    cls._hdr_cpu_cache.popitem(last=False)
        return arr

    @classmethod
    def _downsample_hdr_grid(cls, pixels: np.ndarray, out_h: int = 64, out_w: int = 128) -> np.ndarray:
        """Vectorized energy-conserving box downsample of float RGB(A) image into (out_h, out_w, 3)."""
        h, w = pixels.shape[:2]
        rgb = np.asarray(pixels[:, :, :3], dtype=np.float32)
        if h == out_h and w == out_w:
            return np.ascontiguousarray(rgb, dtype=np.float32)
        if h >= out_h and w >= out_w and (h % out_h) == 0 and (w % out_w) == 0:
            by, bx = h // out_h, w // out_w
            return rgb.reshape(out_h, by, out_w, bx, 3).mean(axis=(1, 3)).astype(np.float32)
        if h >= out_h and w >= out_w:
            ys = (np.arange(out_h + 1, dtype=np.int64) * h) // out_h
            xs = (np.arange(out_w + 1, dtype=np.int64) * w) // out_w
            col_sums = np.add.reduceat(rgb, xs[:-1], axis=1)
            box_sums = np.add.reduceat(col_sums, ys[:-1], axis=0)
            cy = (ys[1:] - ys[:-1])[:, None, None].astype(np.float32)
            cx = (xs[1:] - xs[:-1])[None, :, None].astype(np.float32)
            return np.ascontiguousarray(box_sums / (cy * cx), dtype=np.float32)
        yi = np.clip((np.arange(out_h, dtype=np.int64) * h) // out_h, 0, max(0, h - 1))
        xi = np.clip((np.arange(out_w, dtype=np.int64) * w) // out_w, 0, max(0, w - 1))
        return np.ascontiguousarray(rgb[yi[:, None], xi[None, :]], dtype=np.float32)

    @classmethod
    def _build_dome_cdf(cls, norm_path: str, sub: np.ndarray) -> np.ndarray:
        """Builds a (CDF_H, CDF_W, 4) float32 2D Importance Sampling table:
        R = cond_cdf(x|y), G = marg_cdf(y), B = spherical pdf (1/sr), A = lum_weighted.
        """
        sh, sw = sub.shape[:2]
        v_coords = (np.arange(sh, dtype=np.float64) + 0.5) / float(sh)
        lat = (v_coords - 0.5) * np.pi  # [-pi/2 .. +pi/2], matches asin(rot_d.y)/PI + 0.5
        cos_lat = np.maximum(np.cos(lat), 1e-3)[:, None]

        lum = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 1e-4).astype(np.float64)
        w_map = lum * cos_lat
        row_sums = w_map.sum(axis=1)
        total_w = max(float(row_sums.sum()), 1e-8)

        cond_cdf = np.cumsum(w_map, axis=1) / np.maximum(row_sums[:, None], 1e-8)
        cond_cdf[:, -1] = 1.0

        marg_1d = np.cumsum(row_sums) / total_w
        marg_1d[-1] = 1.0
        marg_cdf = np.broadcast_to(marg_1d[:, None], (sh, sw))

        # Continuous spherical PDF in 1/sr: (w_map / total_w) / ((pi/H) * (2*pi/W) * cos_lat)
        pdf_sr = (lum / total_w) * (float(sh * sw) / (2.0 * np.pi * np.pi))

        cdf_tex = np.empty((sh, sw, 4), dtype=np.float32)
        cdf_tex[:, :, 0] = cond_cdf.astype(np.float32)
        cdf_tex[:, :, 1] = marg_cdf.astype(np.float32)
        cdf_tex[:, :, 2] = pdf_sr.astype(np.float32)
        cdf_tex[:, :, 3] = w_map.astype(np.float32)
        cls._dome_cdf_data_cache[norm_path] = np.ascontiguousarray(cdf_tex, dtype=np.float32)
        return cdf_tex

    @staticmethod
    def _reproject_dome_to_latlong_np(pixels: np.ndarray, dome_format: int, out_h: int, out_w: int) -> np.ndarray:
        """Resamples mirroredBall (1) or angular (2) dome pixels onto a (out_h, out_w, 3) latlong grid."""
        fmt = int(dome_format)
        if fmt == 0 or pixels is None or pixels.size == 0:
            return pixels
        src_h, src_w = pixels.shape[:2]
        rgb = np.asarray(pixels[:, :, :3], dtype=np.float32)
        v_coords = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
        u_coords = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
        lat = (v_coords - 0.5) * np.pi
        phi = (u_coords - 0.5) * 2.0 * np.pi
        ct = np.cos(lat)[:, None]
        dx = -ct * np.sin(phi)[None, :]
        dy = np.broadcast_to(np.sin(lat)[:, None], (out_h, out_w))
        dz = ct * np.cos(phi)[None, :]
        if fmt == 1:
            denom = np.sqrt(np.maximum(2.0 * (1.0 + dz), 1e-6))
            su = np.clip(0.5 + 0.5 * (-dx / denom), 0.0005, 0.9995)
            sv = np.clip(0.5 + 0.5 * (dy / denom), 0.0005, 0.9995)
        else:
            theta = np.arccos(np.clip(dz, -1.0, 1.0))
            rad = (theta / np.pi) * 0.5
            px = -dx
            py = dy
            plen = np.sqrt(px * px + py * py)
            inv_p = np.where(plen > 1e-6, 1.0 / np.maximum(plen, 1e-6), 0.0)
            su = np.clip(0.5 + (px * inv_p) * rad, 0.0005, 0.9995)
            sv = np.clip(0.5 + (py * inv_p) * rad, 0.0005, 0.9995)
        ix = np.clip(np.round(su * (src_w - 1)).astype(np.int32), 0, src_w - 1)
        iy = np.clip(np.round(sv * (src_h - 1)).astype(np.int32), 0, src_h - 1)
        return np.ascontiguousarray(rgb[iy, ix], dtype=np.float32)

    @classmethod
    def _parse_ies_profile_1d(cls, file_path: Optional[str], bins: int = 64) -> Optional[np.ndarray]:
        """Parses an LM-63 .ies file into a normalized 1D float32 vertical intensity LUT [0..180 deg]."""
        if not file_path or not os.path.isfile(file_path):
            return None
        norm_path = os.path.normpath(os.path.abspath(file_path))
        if norm_path in cls._ies_profile_cache:
            return cls._ies_profile_cache[norm_path]
        try:
            with open(norm_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.read().splitlines()
            tilt_idx = -1
            for idx, ln in enumerate(lines):
                if ln.strip().upper().startswith("TILT="):
                    tilt_idx = idx
                    break
            if tilt_idx < 0:
                cls._ies_profile_cache[norm_path] = None
                return None
            tokens: List[float] = []
            for ln in lines[tilt_idx + 1 :]:
                for tok in ln.replace(",", " ").split():
                    try:
                        tokens.append(float(tok))
                    except ValueError:
                        pass
            if len(tokens) < 13:
                cls._ies_profile_cache[norm_path] = None
                return None
            n_lamps = max(1, int(round(tokens[0])))
            mult = float(tokens[2])
            n_v = int(round(tokens[3]))
            n_h = int(round(tokens[4]))
            offset = 13
            if n_v < 2 or n_h < 1 or len(tokens) < offset + n_v + n_h + n_v * n_h:
                cls._ies_profile_cache[norm_path] = None
                return None
            v_angles = np.asarray(tokens[offset : offset + n_v], dtype=np.float32)
            offset += n_v + n_h
            candela = np.asarray(tokens[offset : offset + n_v * n_h], dtype=np.float32).reshape(n_h, n_v)
            v_curve = np.maximum(candela.mean(axis=0) * mult * float(n_lamps), 0.0)
            peak = float(v_curve.max())
            if peak > 1e-6:
                v_curve = v_curve / peak
            grid_deg = np.linspace(0.0, 180.0, bins, dtype=np.float32)
            lut = np.interp(grid_deg, v_angles, v_curve, left=float(v_curve[0]), right=0.0).astype(np.float32)
            cls._ies_profile_cache[norm_path] = lut
            return lut
        except Exception:
            cls._ies_profile_cache[norm_path] = None
            return None

    @classmethod
    def get_ies_lut_texture(cls, ies_paths: List[str], bins: int = 64) -> Tuple[int, Dict[str, int]]:
        """Uploads/caches a stacked (bins x N) GL_R32F 2D IES vertical profile texture; returns (tid, path->row)."""
        valid: List[Tuple[str, np.ndarray]] = []
        row_map: Dict[str, int] = {}
        for p in ies_paths:
            if not p or p in row_map:
                continue
            lut = cls._parse_ies_profile_1d(p, bins=bins)
            if lut is not None:
                row_map[p] = len(valid)
                valid.append((p, lut))
        if not valid:
            return 0, {}
        ctx_id = _current_gl_ctx_id()
        key = (ctx_id, tuple(p for p, _ in valid))
        cached_tid = cls._ies_lut_gl_cache.get(key, 0)
        if cached_tid:
            try:
                if GL.glIsTexture(cached_tid):
                    return cached_tid, row_map
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for IES LUT: %s", _exc)
            cls._ies_lut_gl_cache.pop(key, None)
        arr = np.ascontiguousarray(np.stack([l for _, l in valid], axis=0), dtype=np.float32)
        try:
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R32F, bins, len(valid), 0, GL.GL_RED, GL.GL_FLOAT, arr)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            cls._ies_lut_gl_cache[key] = tid
            return tid, row_map
        except Exception:
            return 0, {}

    @classmethod
    def _analyze_dome_peaks(cls, norm_path: str, pixels: np.ndarray, dome_format: int = 0):
        """Extracts up to 2 dominant directional lobes + builds exact 2D HDRI Importance CDF."""
        try:
            fmt = int(dome_format)
            cache_k = norm_path if fmt == 0 else (norm_path, fmt)
            sh, sw = cls.CDF_H, cls.CDF_W
            if fmt != 0:
                sub = cls._reproject_dome_to_latlong_np(pixels, fmt, sh, sw)
            else:
                sub = cls._downsample_hdr_grid(pixels, sh, sw)
            cdf_tex = cls._build_dome_cdf(norm_path, sub)
            if fmt != 0:
                cls._dome_cdf_data_cache[cache_k] = cdf_tex

            v_coords = (np.arange(sh, dtype=np.float32) + 0.5) / sh
            u_coords = (np.arange(sw, dtype=np.float32) + 0.5) / sw
            theta = (v_coords - 0.5) * np.pi
            phi = (u_coords - 0.5) * 2.0 * np.pi
            cos_t = np.maximum(np.cos(theta), 0.02)

            # Match Houdini Karma DomeLight latlong convention:
            # u = (atan(-x, z) + PI) / (2*PI) -> phi = (u - 0.5) * 2*PI in [-PI, PI]
            ct2d = cos_t[:, None]
            st2d = np.sin(theta)[:, None]
            dx = -ct2d * np.sin(phi)[None, :]
            dy = np.broadcast_to(st2d, (sh, sw))
            dz = ct2d * np.cos(phi)[None, :]

            lum = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 0.0)
            w_lum = lum * ct2d
            total_w_lum = float(w_lum.sum())
            if total_w_lum <= 1e-6:
                cls._dome_peak_cache[cache_k] = ([], 1.0)
                return

            mean_irrad = total_w_lum / float(ct2d.sum() * sw)
            peaks: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]] = []
            work_w = w_lum.copy()
            captured_frac = 0.0

            for peak_idx in range(2):
                iy, ix = np.unravel_index(np.argmax(work_w), work_w.shape)
                if work_w[iy, ix] <= 1e-6:
                    break
                px_dir = (float(dx[iy, ix]), float(dy[iy, ix]), float(dz[iy, ix]))
                dot_map = dx * px_dir[0] + dy * px_dir[1] + dz * px_dir[2]
                cone_mask = dot_map > 0.965  # ~15 deg half-angle cone
                cone_w = float(work_w[cone_mask].sum())
                frac = cone_w / total_w_lum
                if peak_idx == 1 and frac < 0.10:
                    break

                cone_rgb = (sub[cone_mask] * work_w[cone_mask, None]).sum(axis=0) / max(cone_w, 1e-6)
                c_lum = max(0.2126 * float(cone_rgb[0]) + 0.7152 * float(cone_rgb[1]) + 0.0722 * float(cone_rgb[2]), 1e-5)
                norm_col = (
                    min(float(cone_rgb[0]) / c_lum, 3.0),
                    min(float(cone_rgb[1]) / c_lum, 3.0),
                    min(float(cone_rgb[2]) / c_lum, 3.0),
                )
                # Weighted directional intensity preserving real sun/sky contrast ratio
                domega_cell = (np.pi / float(sh)) * (2.0 * np.pi / float(sw))
                sun_irrad_est = cone_w * domega_cell
                intens_mult = max(sun_irrad_est, mean_irrad * min(max(frac * 4.5, 0.95), 2.8))
                peaks.append((px_dir, norm_col, intens_mult))
                captured_frac += frac
                # Suppress 45-degree neighborhood before searching secondary lobe
                work_w[dot_map > 0.707] = 0.0

            residual_ibl = min(max(1.0 - captured_frac * 1.15, 0.22), 0.65)
            cls._dome_peak_cache[cache_k] = (peaks, residual_ibl)
        except Exception:
            fmt = int(dome_format)
            cache_k = norm_path if fmt == 0 else (norm_path, fmt)
            cls._dome_peak_cache[cache_k] = ([], 1.0)

    @classmethod
    def get_dome_cdf_texture(cls, file_path: str, dome_format: int = 0) -> Optional[int]:
        """Returns a GL_RGBA32F (CDF_W x CDF_H) 2D Importance Sampling CDF+PDF texture for the dome HDRI."""
        if not file_path or not os.path.exists(file_path):
            return None
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        ctx_id = _current_gl_ctx_id()
        cdf_key = (ctx_id, cache_k)
        if cdf_key in cls._dome_cdf_gl_cache:
            tid = cls._dome_cdf_gl_cache[cdf_key]
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for Dome CDF: %s", _exc)
            cls._dome_cdf_gl_cache.pop(cdf_key, None)
        if cache_k not in cls._dome_cdf_data_cache:
            if fmt == 0:
                raw_pixels = cls._load_hdr_float_raw(norm_path)
                if raw_pixels is not None:
                    cls._analyze_dome_peaks(norm_path, raw_pixels, dome_format=0)
                else:
                    cls.get_texture(file_path)
            else:
                raw_pixels = cls._load_hdr_float_raw(norm_path)
                if raw_pixels is not None:
                    cls._analyze_dome_peaks(norm_path, raw_pixels, dome_format=fmt)
        return cls._upload_dome_cdf_gl(norm_path, fmt, ctx_id)

    @classmethod
    def _upload_dome_cdf_gl(cls, norm_path: str, dome_format: int = 0, ctx_id: Optional[int] = None) -> Optional[int]:
        fmt = int(dome_format)
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        if ctx_id is None:
            ctx_id = _current_gl_ctx_id()
        cdf_key = (ctx_id, cache_k)
        if cdf_key in cls._dome_cdf_gl_cache:
            tid = cls._dome_cdf_gl_cache[cdf_key]
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for Dome CDF: %s", _exc)
            cls._dome_cdf_gl_cache.pop(cdf_key, None)
        cdf_data = cls._dome_cdf_data_cache.get(cache_k)
        if cdf_data is None:
            return None
        try:
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F,
                int(cdf_data.shape[1]), int(cdf_data.shape[0]), 0,
                GL.GL_RGBA, GL.GL_FLOAT, cdf_data,
            )
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            cls._dome_cdf_gl_cache[cdf_key] = tid
            return tid
        except Exception as e:
            print(f"[TextureManager Dome CDF GL Error] '{norm_path}': {e}")
            return None

    @classmethod
    def peek_dome_cdf_texture(cls, file_path: Optional[str], dome_format: int = 0) -> Optional[int]:
        """Returns cached GL CDF texture if already uploaded on current context without disk I/O."""
        if not file_path:
            return None
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        ctx_id = _current_gl_ctx_id()
        cdf_key = (ctx_id, cache_k)
        tid = cls._dome_cdf_gl_cache.get(cdf_key)
        if tid:
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for peek_dome_cdf_texture: %s", _exc)
            cls._dome_cdf_gl_cache.pop(cdf_key, None)
        return None

    @classmethod
    def peek_dome_peaks(cls, file_path: Optional[str], dome_format: int = 0) -> Tuple[List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]], float]:
        if not file_path:
            return ([], 1.0)
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        return cls._dome_peak_cache.get(cache_k, ([], 1.0))

    @classmethod
    def peek_texture(cls, file_path: Optional[str]) -> Optional[int]:
        """Returns cached GL 2D texture if already uploaded on current context without disk I/O."""
        if not file_path:
            return None
        norm_path = os.path.normpath(os.path.abspath(file_path))
        ctx_id = _current_gl_ctx_id()
        ctx_key = (ctx_id, norm_path)
        tid = cls._cache.get(ctx_key)
        if tid:
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for peek_texture: %s", _exc)
            cls._cache.pop(ctx_key, None)
            cls._cache_meta.pop(ctx_key, None)
        return None

    @classmethod
    def get_dome_peaks(cls, file_path: str, dome_format: int = 0) -> Tuple[List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]], float]:
        if not file_path or not os.path.exists(file_path):
            return ([], 1.0)
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        if cache_k in cls._dome_peak_cache:
            return cls._dome_peak_cache[cache_k]
        raw_pixels = cls._load_hdr_float_raw(norm_path)
        if raw_pixels is not None:
            cls._analyze_dome_peaks(norm_path, raw_pixels, dome_format=fmt)
        return cls._dome_peak_cache.get(cache_k, ([], 1.0))

    @classmethod
    def get_texture(cls, file_path: str) -> Optional[int]:
        if not file_path or not os.path.exists(file_path):
            return None
        norm_path = os.path.normpath(os.path.abspath(file_path))
        ctx_id = _current_gl_ctx_id()
        ctx_key = (ctx_id, norm_path)
        cur_cap = int(getattr(cls, "VIEWPORT_MAX_DIM", 2048) or 2048)
        cur_dds_cap = int(getattr(cls, "DDS_SIDECAR_MAX_DIM", 2048) or 0)
        if ctx_key in cls._cache:
            tid = cls._cache[ctx_key]
            meta = cls._cache_meta.get(ctx_key) or {}
            cap_match = (
                meta.get("viewport_cap", cur_cap) == cur_cap
                and meta.get("dds_cap", cur_dds_cap) == cur_dds_cap
            )
            try:
                if cap_match and GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for get_texture: %s", _exc)
            cls._cache.pop(ctx_key, None)
            cls._cache_meta.pop(ctx_key, None)
            if not cap_match and tid:
                try:
                    GL.glDeleteTextures([int(tid)])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteTextures cap-stale failed: %s", _exc)

        ext = os.path.splitext(norm_path)[1].lower()
        is_hdr_ext = ext in (".exr", ".hdr", ".hdri", ".tx")

        # 0. Fast-path for Draft/2D textures: sidecar BC4/BC5/BC7 .dds -> glCompressedTexImage2D (capped <= 1024)
        if not is_hdr_ext:
            try:
                from usd_composer.renderer import usd_composer_native as _native
                dds_p = None
                if ext == ".dds":
                    dds_p = norm_path
                elif hasattr(_native, "dds_probe_header"):
                    sidecar_cand = cls.get_sidecar_dds_path(norm_path)
                    if cls.is_dds_fresh_for_cap(sidecar_cand, norm_path, allowed_dxgi=(80, 83, 98, 99)) is True:
                        dds_p = sidecar_cand
                if not dds_p:
                    _w_p, _h_p, nch_p, is_f_p = cls.probe_image_info(norm_path)
                    if not is_f_p:
                        dds_role = "scalar" if nch_p == 1 else "color"
                        dds_p = cls.resolve_or_bake_sidecar_dds(norm_path, role=dds_role, is_srgb=False)

                if dds_p and hasattr(_native, "dds_read_mip_payloads"):
                    draft_cap = min(int(getattr(cls, "VIEWPORT_MAX_DIM", 2048) or 2048), 1024)
                    res = _native.dds_read_mip_payloads(dds_p, int(draft_cap))
                    mips = (res.get("mips") or []) if (res and res.get("valid")) else []
                    dxgi_fmt = int(res.get("dxgi_format", 0)) if res else 0
                    has_rgtc, has_bptc = cls._query_bc_support(ctx_id)
                    bc_fmt = 0
                    if dxgi_fmt == 80 and has_rgtc:
                        bc_fmt = 0x8DBB  # GL_COMPRESSED_RED_RGTC1 (BC4)
                    elif dxgi_fmt == 83 and has_rgtc:
                        bc_fmt = 0x8DBD  # GL_COMPRESSED_RG_RGTC2 (BC5)
                    elif dxgi_fmt in (98, 99) and has_bptc:
                        bc_fmt = 0x8E8C  # GL_COMPRESSED_RGBA_BPTC_UNORM (BC7)
                    if bc_fmt and mips:
                        while int(GL.glGetError()) != GL.GL_NO_ERROR:
                            pass
                        tex_id = int(GL.glGenTextures(1))
                        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                        GL.glTexParameteri(
                            GL.GL_TEXTURE_2D,
                            GL.GL_TEXTURE_MIN_FILTER,
                            GL.GL_LINEAR_MIPMAP_LINEAR if len(mips) > 1 else GL.GL_LINEAR,
                        )
                        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAX_LEVEL, max(0, len(mips) - 1))
                        if bc_fmt == 0x8DBB:
                            GL.glTexParameteriv(
                                GL.GL_TEXTURE_2D,
                                GL.GL_TEXTURE_SWIZZLE_RGBA,
                                [GL.GL_RED, GL.GL_RED, GL.GL_RED, GL.GL_ONE],
                            )
                        for mip_idx, (mw, mh, payload) in enumerate(mips):
                            buf = np.frombuffer(payload, dtype=np.uint8)
                            GL.glCompressedTexImage2D(
                                GL.GL_TEXTURE_2D,
                                int(mip_idx),
                                int(bc_fmt),
                                int(mw),
                                int(mh),
                                0,
                                buf,
                            )
                        gl_err = int(GL.glGetError())
                        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                        if gl_err == GL.GL_NO_ERROR:
                            cls._cache[ctx_key] = tex_id
                            cls._cache_meta[ctx_key] = {
                                "is_bc5": bool(bc_fmt == 0x8DBD),
                                "is_bc4": bool(bc_fmt == 0x8DBB),
                                "dxgi_format": int(dxgi_fmt),
                                "viewport_cap": cur_cap,
                                "dds_cap": cur_dds_cap,
                            }
                            return tex_id
                        GL.glDeleteTextures([tex_id])
            except Exception as _exc:
                _LOGGER.debug("DDS 2D fast-path fallback to OIIO/PIL for %s: %s", norm_path, _exc)

        pixels = None
        w, h = 0, 0
        is_float = False

        # 1a. Fast shared HDR CPU cache check (eliminates double OIIO decode for EXR/HDR dome maps)
        if is_hdr_ext:
            raw_hdr = cls._load_hdr_float_raw(norm_path)
            if raw_hdr is not None:
                h, w, ch = raw_hdr.shape[:3]
                is_float = True
                if ch >= 4:
                    pixels = np.ascontiguousarray(raw_hdr[:, :, :4], dtype=np.float32)
                else:
                    pixels = np.dstack([raw_hdr[:, :, :3], np.ones((h, w, 1), dtype=np.float32)])
                if norm_path not in cls._dome_peak_cache or norm_path not in cls._dome_cdf_data_cache:
                    cls._analyze_dome_peaks(norm_path, pixels, dome_format=0)

        # 1b. General OpenImageIO path for non-HDR or fallback
        if pixels is None:
            try:
                import OpenImageIO as oiio
                inp = oiio.ImageInput.open(norm_path)
                if inp:
                    spec = inp.spec()
                    w, h = int(spec.width), int(spec.height)
                    nch = int(spec.nchannels)
                    fmt_str = str(spec.format).lower()
                    is_float = is_hdr_ext or ("float" in fmt_str) or ("half" in fmt_str) or ("double" in fmt_str)
                    read_fmt = "float" if is_float else "uint8"
                    raw_pixels = inp.read_image(read_fmt)
                    inp.close()
                    if raw_pixels is not None and w > 0 and h > 0:
                        dt = np.float32 if is_float else np.uint8
                        alpha_val = np.float32(1.0) if is_float else np.uint8(255)
                        raw_pixels = np.ascontiguousarray(np.flipud(np.asarray(raw_pixels, dtype=dt)), dtype=dt)
                        if nch == 1:
                            pixels = np.repeat(raw_pixels.reshape(h, w, 1), 4, axis=2)
                            pixels[:, :, 3] = alpha_val
                        elif nch == 3:
                            pixels = np.dstack([raw_pixels, np.full((h, w, 1), alpha_val, dtype=dt)])
                        elif nch >= 4:
                            pixels = np.ascontiguousarray(raw_pixels[:, :, :4], dtype=dt)
                        if is_float and (norm_path not in cls._dome_peak_cache or norm_path not in cls._dome_cdf_data_cache):
                            cls._analyze_dome_peaks(norm_path, pixels)
            except Exception:
                pixels = None

        # 2. Fallback to Pillow
        if pixels is None:
            try:
                from PIL import Image
                img = Image.open(norm_path).convert("RGBA")
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                w, h = img.size
                pixels = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
                is_float = False
            except Exception as e:
                print(f"[TextureManager] Failed loading texture '{file_path}': {e}")
                return None

        if (not is_float) and pixels is not None:
            max_cap = int(getattr(cls, "VIEWPORT_MAX_DIM", 2048) or 2048)
            if max(w, h) > max_cap > 0:
                if w >= h:
                    tw = max_cap
                    th = max(1, int(round(h * (tw / float(w)))))
                else:
                    th = max_cap
                    tw = max(1, int(round(w * (th / float(h)))))
                pixels = cls._resize_rgba_lanczos(pixels, tw, th)
                h, w = pixels.shape[:2]

        try:
            tex_id = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)

            if is_float:
                GL.glTexImage2D(
                    GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0,
                    GL.GL_RGBA, GL.GL_FLOAT, pixels
                )
            else:
                GL.glTexImage2D(
                    GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0,
                    GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels
                )

            try:
                GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            except Exception:
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)

            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            cls._cache[ctx_key] = tex_id
            cls._cache_meta[ctx_key] = {
                "is_bc5": False,
                "is_bc4": False,
                "dxgi_format": 0,
                "viewport_cap": cur_cap,
                "dds_cap": cur_dds_cap,
            }
            return tex_id
        except Exception as e:
            print(f"[TextureManager GL Upload Error] '{file_path}': {e}")
            return None

    @classmethod
    def get_texture_meta(cls, file_path: str) -> Dict[str, Any]:
        """Returns cached GL upload metadata (is_bc5, is_bc4, dxgi_format) or probes .dds sidecar."""
        if not file_path:
            return {"is_bc5": False, "is_bc4": False, "dxgi_format": 0}
        norm_path = os.path.normpath(os.path.abspath(file_path))
        ctx_id = _current_gl_ctx_id()
        meta = cls._cache_meta.get((ctx_id, norm_path))
        if meta is not None:
            return dict(meta)
        try:
            from usd_composer.renderer import usd_composer_native as _native
            ext = os.path.splitext(norm_path)[1].lower()
            cand = norm_path if ext == ".dds" else cls.get_sidecar_dds_path(norm_path)
            if cand and os.path.isfile(cand) and hasattr(_native, "dds_probe_header"):
                hdr = _native.dds_probe_header(cand)
                if hdr and hdr.get("valid"):
                    dfmt = int(hdr.get("dxgi_format", 0))
                    return {"is_bc5": bool(dfmt == 83), "is_bc4": bool(dfmt == 80), "dxgi_format": dfmt}
        except Exception as _exc:
            _LOGGER.debug("Texture meta DDS probe skipped for %s: %s", norm_path, _exc)
        return {"is_bc5": False, "is_bc4": False, "dxgi_format": 0}

    @classmethod
    def is_texture_bc5(cls, file_path: str) -> bool:
        """Returns True if `file_path` resolves to a GL_COMPRESSED_RG_RGTC2 (BC5_UNORM) texture."""
        return bool(cls.get_texture_meta(file_path).get("is_bc5", False))

    @classmethod
    def _resize_rgba_lanczos(cls, arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """High-quality Lanczos resize for uint8 RGBA or float32 RGBA arrays."""
        h, w = arr.shape[:2]
        if h == target_h and w == target_w:
            return arr
        try:
            from PIL import Image
            resampling_enum = getattr(Image, "Resampling", Image)
            if max(w, h) >= max(target_w, target_h) * 4:
                resampling = getattr(resampling_enum, "HAMMING", getattr(resampling_enum, "BILINEAR", Image.BICUBIC))
            else:
                resampling = getattr(resampling_enum, "LANCZOS", Image.BICUBIC)
            if arr.dtype == np.uint8:
                return np.asarray(
                    Image.fromarray(arr, mode="RGBA").resize((target_w, target_h), resampling),
                    dtype=np.uint8,
                )
            # Resize each float channel cleanly via PIL 'F' mode to preserve HDR values & filter quality
            chans = [
                np.asarray(Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize((target_w, target_h), resampling), dtype=np.float32)
                for c in range(4)
            ]
            return np.stack(chans, axis=2)
        except Exception:
            y_f = np.linspace(0.0, float(max(h - 1, 0)), target_h, dtype=np.float32)
            x_f = np.linspace(0.0, float(max(w - 1, 0)), target_w, dtype=np.float32)
            y0 = np.floor(y_f).astype(np.int32)
            x0 = np.floor(x_f).astype(np.int32)
            y1 = np.minimum(y0 + 1, h - 1)
            x1 = np.minimum(x0 + 1, w - 1)
            wy = (y_f - y0)[:, None, None]
            wx = (x_f - x0)[None, :, None]
            a_f = arr.astype(np.float32)
            out = (
                (a_f[y0[:, None], x0[None, :]] * (1.0 - wx) + a_f[y0[:, None], x1[None, :]] * wx) * (1.0 - wy)
                + (a_f[y1[:, None], x0[None, :]] * (1.0 - wx) + a_f[y1[:, None], x1[None, :]] * wx) * wy
            )
            return np.clip(out, 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else out.astype(np.float32)

    VIEWPORT_MAX_DIM: int = 2048
    VRAM_TEXTURE_BUDGET_MB: int = 2048
    DDS_SIDECAR_MAX_DIM: int = 2048  # 0 = Native
    AUTO_GENERATE_DDS_SIDECARS: bool = True
    ENABLE_BLOCK_COMPRESSION: bool = True
    _probe_cache: Dict[str, Tuple[int, int, int, bool]] = {}
    _source_dim_cache: Dict[Tuple[str, int, int], Tuple[int, int]] = {}
    _bc_caps_cache: Dict[int, Tuple[bool, bool]] = {}
    _fallback_tex_cache_dir: Optional[str] = None
    last_array_upload_stats: Dict[str, Any] = {}

    @classmethod
    def get_gl_max_array_texture_layers(cls) -> int:
        try:
            v = int(GL.glGetIntegerv(GL.GL_MAX_ARRAY_TEXTURE_LAYERS) or 512)
            return max(16, v)
        except Exception:
            return 512

    @classmethod
    def get_array_cache_vram_bytes(cls, ctx_id: Optional[int] = None) -> int:
        if ctx_id is None:
            return int(sum(cls._array_vram_bytes.values()))
        return int(sum(vb for k, vb in cls._array_vram_bytes.items() if isinstance(k, tuple) and k and k[0] == ctx_id))

    @classmethod
    def _evict_array_cache_if_needed(
        cls,
        ctx_id: int,
        incoming_bytes: int,
        protect_tids: Optional[Set[int]] = None,
    ) -> int:
        budget_bytes = max(256, int(getattr(cls, "VRAM_TEXTURE_BUDGET_MB", 2048) or 2048)) * 1024 * 1024
        prot = protect_tids or set()
        evicted = 0
        # Keep context array cache bounded by VRAM budget and max 128 array entries per context
        while True:
            ctx_keys = [k for k in cls._array_cache.keys() if isinstance(k, tuple) and k and k[0] == ctx_id]
            cur_bytes = sum(cls._array_vram_bytes.get(k, 0) for k in ctx_keys)
            if cur_bytes + int(incoming_bytes) <= budget_bytes and len(ctx_keys) < 128:
                break
            victim_k = None
            for k in ctx_keys:
                tid = int(cls._array_cache.get(k, 0) or 0)
                if tid not in prot:
                    victim_k = k
                    break
            if victim_k is None:
                break
            tid = int(cls._array_cache.pop(victim_k, 0) or 0)
            cls._array_vram_bytes.pop(victim_k, None)
            if tid:
                try:
                    GL.glDeleteTextures([tid])
                except Exception as _exc:
                    _LOGGER.debug("Array cache eviction glDeleteTextures failed: %s", _exc)
            evicted += 1
        return evicted

    @classmethod
    def _get_fallback_tex_cache_dir(cls, create: bool = True) -> str:
        """Read-only source directory fallback in %LOCALAPPDATA%/USDComposer/tex_cache."""
        if cls._fallback_tex_cache_dir is None:
            base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".usd_composer")
            cls._fallback_tex_cache_dir = os.path.normpath(os.path.join(base, "USDComposer", "tex_cache"))
        if create and cls._fallback_tex_cache_dir:
            try:
                os.makedirs(cls._fallback_tex_cache_dir, exist_ok=True)
            except OSError as _exc:
                _LOGGER.debug("Fallback tex_cache mkdir failed: %s", _exc)
        return cls._fallback_tex_cache_dir

    @classmethod
    def _get_tex_cache_dir(cls) -> str:
        return cls._get_fallback_tex_cache_dir(create=True)

    @classmethod
    def get_sidecar_dds_path(cls, src_path: str) -> str:
        norm_p = os.path.normpath(os.path.abspath(src_path))
        if os.path.splitext(norm_p)[1].lower() == ".dds":
            return norm_p
        return os.path.splitext(norm_p)[0] + ".dds"

    @classmethod
    def _get_role_sidecar_dds_path(cls, src_path: str, fmt_mode: str) -> str:
        norm_p = os.path.normpath(os.path.abspath(src_path))
        return os.path.splitext(norm_p)[0] + f".{fmt_mode}.dds"

    @classmethod
    def _get_dds_lock(cls, key: str) -> threading.Lock:
        with cls._dds_lock_guard:
            lk = cls._dds_path_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                cls._dds_path_locks[key] = lk
            return lk

    @classmethod
    def _get_fallback_dds_path(cls, norm_src: str, role: str, create_dir: bool = False) -> str:
        h = hashlib.sha1(f"{norm_src}|{role}".encode("utf-8")).hexdigest()[:24]
        return os.path.join(cls._get_fallback_tex_cache_dir(create=create_dir), f"{h}.dds")

    @classmethod
    def _decode_image_for_dds(cls, norm_src: str, max_dim: int, want_gray: bool) -> Optional[np.ndarray]:
        """Decodes LDR image vertically-flipped (flip-Y) up to max_dim, using OIIO seek_subimage for .tx/.exr."""
        if not norm_src or not os.path.isfile(norm_src):
            return None
        ext = os.path.splitext(norm_src)[1].lower()
        arr: Optional[np.ndarray] = None
        try:
            import OpenImageIO as oiio
            inp = oiio.ImageInput.open(norm_src)
            if inp:
                m_idx = 0
                spec = inp.spec()
                if max_dim > 0 and ext in (".tx", ".exr", ".tif", ".tiff"):
                    while True:
                        if inp.seek_subimage(0, m_idx + 1):
                            ns = inp.spec()
                            if int(ns.width) >= max_dim and int(ns.height) >= max_dim:
                                m_idx += 1
                                spec = ns
                                continue
                        inp.seek_subimage(0, m_idx)
                        break
                w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                fmt_str = str(spec.format).lower()
                is_float_img = ext in (".exr", ".hdr", ".hdri") or ("float" in fmt_str) or ("half" in fmt_str) or ("double" in fmt_str)
                if not is_float_img and w > 0 and h > 0:
                    raw = inp.read_image("uint8")
                    inp.close()
                    if raw is not None:
                        raw = np.flipud(np.asarray(raw, dtype=np.uint8))
                        if want_gray and nch in (1, 2):
                            arr = np.ascontiguousarray(raw[:, :, 0] if raw.ndim == 3 else raw.reshape(h, w), dtype=np.uint8)
                        else:
                            if nch == 1:
                                arr = np.repeat(raw.reshape(h, w, 1), 4, axis=2)
                                arr[:, :, 3] = 255
                            elif nch == 2:
                                l_ch = raw[:, :, 0]
                                a_ch = raw[:, :, 1]
                                arr = np.stack([l_ch, l_ch, l_ch, a_ch], axis=-1)
                            elif nch == 3:
                                arr = np.dstack([raw, np.full((h, w, 1), 255, dtype=np.uint8)])
                            else:
                                arr = raw[:, :, :4]
                            arr = np.ascontiguousarray(arr, dtype=np.uint8)
                else:
                    inp.close()
        except Exception:
            arr = None

        if arr is None:
            try:
                from PIL import Image
                with Image.open(norm_src) as im_raw:
                    if want_gray and im_raw.mode in ("L", "LA"):
                        im_l = im_raw.convert("L").transpose(Image.FLIP_TOP_BOTTOM)
                        arr = np.ascontiguousarray(np.asarray(im_l, dtype=np.uint8), dtype=np.uint8)
                    else:
                        img = im_raw.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
                        arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8), dtype=np.uint8)
            except Exception:
                return None

        if arr is not None and max_dim > 0:
            h0, w0 = arr.shape[:2]
            if max(w0, h0) > max_dim:
                if w0 >= h0:
                    tw = max(4, (max_dim // 4) * 4)
                    th = max(4, (max(4, int(round(h0 * (tw / float(w0))))) // 4) * 4)
                else:
                    th = max(4, (max_dim // 4) * 4)
                    tw = max(4, (max(4, int(round(w0 * (th / float(h0))))) // 4) * 4)
                if arr.ndim == 2:
                    arr = cls._resize_gray_lanczos(arr, tw, th)
                else:
                    arr = cls._resize_rgba_lanczos(arr, tw, th)
        return np.ascontiguousarray(arr, dtype=np.uint8) if arr is not None else None

    @classmethod
    def resolve_or_bake_sidecar_dds(
        cls,
        src_path: str,
        role: str = "color",
        is_srgb: bool = False,
    ) -> Optional[str]:
        """Resolves a fresh sidecar .dds (Arnold Auto-TX style) or bakes it atomically."""
        if not src_path or not os.path.isfile(src_path):
            return None
        norm_src = os.path.normpath(os.path.abspath(src_path))
        if os.path.splitext(norm_src)[1].lower() == ".dds":
            return norm_src

        try:
            from usd_composer.renderer import usd_composer_native as _native
        except Exception:
            return None
        if not hasattr(_native, "dds_probe_header") or not hasattr(_native, "dds_encode_to_file"):
            return None

        if role == "normal":
            allowed_dxgi = (83,)
            fmt_mode = "bc5"
            want_gray = False
            bake_srgb = False
        elif role == "scalar":
            allowed_dxgi = (80,)
            fmt_mode = "bc4"
            want_gray = True
            bake_srgb = False
        else:
            allowed_dxgi = (98, 99)
            fmt_mode = "bc7"
            want_gray = False
            bake_srgb = bool(is_srgb)

        try:
            src_mtime = float(os.stat(norm_src).st_mtime)
        except Exception:
            src_mtime = 0.0

        sidecar_path = cls.get_sidecar_dds_path(norm_src)
        role_sidecar_path = cls._get_role_sidecar_dds_path(norm_src, fmt_mode)
        fallback_path = cls._get_fallback_dds_path(norm_src, role)

        def _is_matching_fresh_dds(cand_path: str) -> Optional[bool]:
            """Returns True if cand is fresh with matching DXGI and cap, False if DIFFERENT valid DXGI, else None."""
            return cls.is_dds_fresh_for_cap(
                cand_path,
                norm_src,
                allowed_dxgi=allowed_dxgi,
                src_mtime=src_mtime,
            )

        with cls._get_dds_lock(norm_src):
            for cand in (sidecar_path, role_sidecar_path, fallback_path):
                if _is_matching_fresh_dds(cand) is True:
                    return cand

            if not bool(getattr(cls, "AUTO_GENERATE_DDS_SIDECARS", True)):
                return None

            from usd_composer.core.busy_progress import busy_scope
            with busy_scope(f"Baking DDS: {os.path.basename(norm_src)}"):
                max_dim = int(getattr(cls, "DDS_SIDECAR_MAX_DIM", 2048) or 0)
                pixels = cls._decode_image_for_dds(norm_src, max_dim=max_dim, want_gray=want_gray)
                if pixels is None:
                    _LOGGER.warning("DDS sidecar decode failed (pixels is None) for %s (role=%s)", norm_src, role)
                    return None

                sidecar_occupied_other = _is_matching_fresh_dds(sidecar_path) is False
                write_targets = (
                    (role_sidecar_path, fallback_path)
                    if sidecar_occupied_other
                    else (sidecar_path, fallback_path)
                )
                for target_dds in write_targets:
                    try:
                        if target_dds == fallback_path:
                            os.makedirs(os.path.dirname(target_dds), exist_ok=True)
                        ok = bool(_native.dds_encode_to_file(target_dds, pixels, fmt_mode, bake_srgb, True))
                        if ok and os.path.isfile(target_dds):
                            cls._probe_cache.pop(norm_src, None)
                            if target_dds == fallback_path:
                                _LOGGER.warning(
                                    "DDS sidecar redirected to fallback cache %s (source directory %s not writable)",
                                    target_dds,
                                    os.path.dirname(norm_src),
                                )
                            return target_dds
                        _LOGGER.debug("dds_encode_to_file returned False for %s -> %s", norm_src, target_dds)
                    except (PermissionError, OSError) as exc:
                        _LOGGER.debug("DDS write retry for %s: %s", target_dds, exc)
                        continue
                    except Exception as exc:
                        _LOGGER.warning("DDS encode failed for %s: %s", target_dds, exc)
                        continue
            _LOGGER.warning("DDS sidecar encode failed for all targets of %s (role=%s)", norm_src, role)
            return None

    @classmethod
    def prewarm_sidecar_dds_async(
        cls,
        entries: Any,
        exclude_dir: Optional[str] = None,
    ) -> int:
        """Asynchronously bakes missing sidecar .dds files for non-GL/custom-MDL source textures."""
        if not entries or not bool(getattr(cls, "AUTO_GENERATE_DDS_SIDECARS", True)):
            return 0
        try:
            from usd_composer.renderer import usd_composer_native as _native
            if not hasattr(_native, "dds_probe_header") or not hasattr(_native, "dds_encode_to_file"):
                return 0
        except Exception:
            return 0

        excl_norm = os.path.normcase(os.path.normpath(os.path.abspath(exclude_dir))) if exclude_dir else ""
        todo: List[Tuple[str, str, bool]] = []
        with cls._dds_prewarm_lock:
            for item in entries:
                if isinstance(item, tuple):
                    raw_p = str(item[0] or "")
                    role = str(item[1] or "auto")
                    is_srgb = bool(item[2]) if len(item) > 2 else False
                else:
                    raw_p = str(item or "")
                    role = "auto"
                    is_srgb = False
                if not raw_p or not os.path.isfile(raw_p):
                    continue
                norm_p = os.path.normpath(os.path.abspath(raw_p))
                ext = os.path.splitext(norm_p)[1].lower()
                if ext in (".dds", ".exr", ".hdr", ".hdri", ".rat", ".tx", ".ptex", ".ies"):
                    continue
                if excl_norm:
                    nc_p = os.path.normcase(norm_p)
                    if nc_p == excl_norm or nc_p.startswith(excl_norm + os.sep):
                        continue
                if norm_p in cls._dds_prewarm_seen:
                    continue
                cls._dds_prewarm_seen.add(norm_p)
                todo.append((norm_p, role, is_srgb))

        if not todo:
            return 0

        def _prewarm_one(spec: Tuple[str, str, bool]) -> None:
            p_cur, r_cur, s_cur = spec
            try:
                eff_r = r_cur
                if eff_r == "auto":
                    _, _, nch, is_f = cls.probe_image_info(p_cur)
                    if is_f:
                        return
                    eff_r = "scalar" if nch == 1 else "color"
                cls.resolve_or_bake_sidecar_dds(p_cur, role=eff_r, is_srgb=s_cur)
            except Exception as _exc:
                _LOGGER.debug("Background DDS prewarm skipped for %s: %s", p_cur, _exc)

        fut = _TEX_DECODE_POOL.submit(lambda batch=todo: [_prewarm_one(it) for it in batch])
        with cls._dds_prewarm_lock:
            cls._dds_prewarm_futures.add(fut)

        def _cleanup_fut(done_f: Any) -> None:
            with cls._dds_prewarm_lock:
                cls._dds_prewarm_futures.discard(done_f)

        fut.add_done_callback(_cleanup_fut)
        return len(todo)

    @classmethod
    def wait_pending_dds_sidecars(cls, timeout: Optional[float] = 15.0) -> None:
        """Waits for queued background sidecar DDS prewarm tasks (primarily for tests/export)."""
        with cls._dds_prewarm_lock:
            futs = list(cls._dds_prewarm_futures)
        if not futs:
            return
        from concurrent.futures import wait as _cf_wait
        _cf_wait(futs, timeout=timeout)

    @classmethod
    def _query_bc_support(cls, ctx_id: int) -> Tuple[bool, bool]:
        """Returns (supports_rgtc_bc4, supports_bptc_bc7) for the current GL context."""
        cached = cls._bc_caps_cache.get(ctx_id)
        if cached is not None:
            return cached
        has_rgtc = False
        has_bptc = False
        try:
            major = int(GL.glGetIntegerv(GL.GL_MAJOR_VERSION) or 4)
            minor = int(GL.glGetIntegerv(GL.GL_MINOR_VERSION) or 0)
            if major > 3 or (major == 3 and minor >= 0):
                has_rgtc = True
            if major > 4 or (major == 4 and minor >= 2):
                has_bptc = True
            n_ext = int(GL.glGetIntegerv(GL.GL_NUM_EXTENSIONS) or 0)
            for i in range(n_ext):
                ext = GL.glGetStringi(GL.GL_EXTENSIONS, i)
                if isinstance(ext, bytes):
                    ext = ext.decode("ascii", "ignore")
                if ext == "GL_ARB_texture_compression_rgtc" or ext == "GL_EXT_texture_compression_rgtc":
                    has_rgtc = True
                elif ext == "GL_ARB_texture_compression_bptc":
                    has_bptc = True
        except Exception as _exc:
            _LOGGER.debug("GL extension BC query failed: %s", _exc)
        cls._bc_caps_cache[ctx_id] = (has_rgtc, has_bptc)
        return (has_rgtc, has_bptc)

    @classmethod
    def _decode_layer_worker(cls, path: str, want_r8: bool) -> Tuple[np.ndarray, bool, int]:
        """Thread-safe OIIO/PIL decoder returning (arr, is_float, max_native_dim)."""
        arr = None
        is_float_img = False
        max_dim_seen = 64
        if path and os.path.exists(path):
            ext = os.path.splitext(path)[1].lower()
            is_hdr_ext = ext in (".exr", ".hdr", ".hdri", ".tx")
            try:
                import OpenImageIO as oiio
                inp = oiio.ImageInput.open(path)
                if inp:
                    spec = inp.spec()
                    w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                    fmt_str = str(spec.format).lower()
                    is_float_img = is_hdr_ext or ("float" in fmt_str) or ("half" in fmt_str) or ("double" in fmt_str)
                    read_fmt = "float" if is_float_img else "uint8"
                    raw = inp.read_image(read_fmt)
                    inp.close()
                    if raw is not None and w > 0 and h > 0:
                        dt = np.float32 if is_float_img else np.uint8
                        raw = np.flipud(np.asarray(raw, dtype=dt))
                        if want_r8 and not is_float_img and nch in (1, 2):
                            arr = raw[:, :, 0] if raw.ndim == 3 else raw.reshape(h, w)
                        else:
                            alpha_val = np.float32(1.0) if is_float_img else np.uint8(255)
                            if nch == 1:
                                arr = np.repeat(raw.reshape(h, w, 1), 4, axis=2)
                                arr[:, :, 3] = alpha_val
                            elif nch == 2:
                                l_ch = raw[:, :, 0]
                                a_ch = raw[:, :, 1]
                                arr = np.stack([l_ch, l_ch, l_ch, a_ch], axis=-1)
                            elif nch == 3:
                                arr = np.dstack([raw, np.full((h, w, 1), alpha_val, dtype=dt)])
                            else:
                                arr = raw[:, :, :4]
                        max_dim_seen = max(w, h)
            except Exception:
                arr = None
            if arr is None:
                try:
                    from PIL import Image
                    with Image.open(path) as im_raw:
                        if want_r8 and im_raw.mode == "L":
                            im_l = im_raw.transpose(Image.FLIP_TOP_BOTTOM)
                            w, h = im_l.size
                            max_dim_seen = max(w, h)
                            arr = np.asarray(im_l, dtype=np.uint8)
                        else:
                            img = im_raw.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
                            w, h = img.size
                            max_dim_seen = max(w, h)
                            arr = np.asarray(img, dtype=np.uint8)
                except Exception:
                    arr = None
        if arr is None:
            arr = np.full((64, 64, 4), 255, dtype=np.uint8)
            is_float_img = False
        return (np.ascontiguousarray(arr), bool(is_float_img), int(max_dim_seen))

    @classmethod
    def _resize_with_disk_cache(
        cls, path: str, arr: np.ndarray, target_dim: int, use_r8: bool, is_float_array: bool
    ) -> np.ndarray:
        """Resizes decoded texture using Lanczos/Hamming in memory (sidecar .dds handles disk caching)."""
        if use_r8:
            src_2d = arr if arr.ndim == 2 else arr[:, :, 0]
            return cls._resize_gray_lanczos(src_2d, target_dim, target_dim)
        if arr.ndim == 2:
            rgba = np.repeat(arr[:, :, None], 4, axis=2)
            rgba[:, :, 3] = 255
            arr_cur = rgba.astype(np.float32) / 255.0 if is_float_array else rgba
        elif is_float_array and arr.dtype == np.uint8:
            arr_cur = arr.astype(np.float32) / 255.0
        else:
            arr_cur = arr
        return cls._resize_rgba_lanczos(arr_cur, target_dim, target_dim)

    @classmethod
    def probe_image_info(cls, file_path: str) -> Tuple[int, int, int, bool]:
        """Probes (width, height, nchannels, is_float) from 148B .dds header or OIIO/PIL without full decode."""
        if not file_path:
            return (64, 64, 4, False)
        norm_p = os.path.normpath(os.path.abspath(file_path))
        cached = cls._probe_cache.get(norm_p)
        if cached is not None:
            return cached
        res = (64, 64, 4, False)
        if os.path.exists(norm_p):
            ext = os.path.splitext(norm_p)[1].lower()
            # Fast 148B DDS header probe for .dds or cap-fresh sidecar .dds
            try:
                from usd_composer.renderer import usd_composer_native as _native
                if hasattr(_native, "dds_probe_header"):
                    dds_cand = norm_p if ext == ".dds" else cls.get_sidecar_dds_path(norm_p)
                    if os.path.isfile(dds_cand):
                        is_fresh_dds = (
                            True
                            if ext == ".dds"
                            else (cls.is_dds_fresh_for_cap(dds_cand, norm_p, allowed_dxgi=(80, 83, 98, 99)) is True)
                        )
                        if is_fresh_dds:
                            hdr = _native.dds_probe_header(dds_cand)
                            if hdr.get("valid"):
                                fmt = int(hdr.get("dxgi_format", 0))
                                nch_dds = 1 if fmt == 80 else (2 if fmt == 83 else 4)
                                res = (int(hdr["width"]), int(hdr["height"]), nch_dds, False)
                                cls._probe_cache[norm_p] = res
                                return res
            except Exception as _exc:
                _LOGGER.debug("DDS header probe fallback for %s: %s", norm_p, _exc)

            is_hdr_ext = ext in (".exr", ".hdr", ".hdri", ".tx")
            try:
                import OpenImageIO as oiio
                inp = oiio.ImageInput.open(norm_p)
                if inp:
                    spec = inp.spec()
                    w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                    fmt_str = str(spec.format).lower()
                    is_f = (ext in (".exr", ".hdr", ".hdri")) or ("float" in fmt_str) or ("half" in fmt_str) or ("double" in fmt_str)
                    inp.close()
                    if w > 0 and h > 0:
                        res = (w, h, max(1, nch), bool(is_f))
            except Exception:
                try:
                    from PIL import Image
                    with Image.open(norm_p) as im:
                        w, h = im.size
                        mode = str(im.mode)
                        nch = 1 if mode in ("L", "1", "I", "F") else (3 if mode == "RGB" else 4)
                        is_f = (ext in (".exr", ".hdr", ".hdri")) or (mode == "F")
                        res = (int(w), int(h), nch, bool(is_f))
                except Exception as _exc:
                    _LOGGER.debug("PIL probe_image_info fallback failed for %s: %s", norm_p, _exc)
        cls._probe_cache[norm_p] = res
        return res

    @classmethod
    def _resize_gray_lanczos(cls, arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """High-quality Lanczos/Hamming resize for 2D uint8 grayscale arrays."""
        h, w = arr.shape[:2]
        if h == target_h and w == target_w:
            return arr
        try:
            from PIL import Image
            resampling_enum = getattr(Image, "Resampling", Image)
            if max(w, h) >= max(target_w, target_h) * 4:
                resampling = getattr(resampling_enum, "HAMMING", getattr(resampling_enum, "BILINEAR", Image.BICUBIC))
            else:
                resampling = getattr(resampling_enum, "LANCZOS", Image.BICUBIC)
            return np.asarray(
                Image.fromarray(arr, mode="L").resize((target_w, target_h), resampling),
                dtype=np.uint8,
            )
        except Exception:
            y_idx = np.linspace(0, max(h - 1, 0), target_h).astype(np.int32)
            x_idx = np.linspace(0, max(w - 1, 0), target_w).astype(np.int32)
            return np.ascontiguousarray(arr[y_idx[:, None], x_idx[None, :]], dtype=np.uint8)

    @classmethod
    def get_texture_array(
        cls,
        file_paths: List[str],
        max_dim: Optional[int] = None,
        clamp_edge: bool = False,
        allow_r8: bool = True,
        allow_compressed: bool = True,
        force_compressed: bool = False,
        protect_tids: Optional[Set[int]] = None,
        role: str = "color",
        is_srgb: bool = False,
    ) -> Optional[int]:
        """Packs exact len(file_paths) textures into GL_TEXTURE_2D_ARRAY via sidecar BC4/BC5/BC7 .dds or fallback."""
        if not file_paths:
            return None
        clean_paths = tuple(os.path.normpath(os.path.abspath(p)) for p in file_paths)
        try:
            gpu_max_tex = int(GL.glGetIntegerv(GL.GL_MAX_TEXTURE_SIZE) or 4096)
        except Exception:
            gpu_max_tex = 4096
        if max_dim is None:
            eff_max_dim = max(64, min(int(cls.VIEWPORT_MAX_DIM), gpu_max_tex))
        else:
            eff_max_dim = max(64, min(int(max_dim), gpu_max_tex))

        ctx_id = _current_gl_ctx_id()
        want_bc = bool(force_compressed or (allow_compressed and cls.ENABLE_BLOCK_COMPRESSION))
        eff_role = role if role in ("color", "normal", "scalar") else "color"
        key = (ctx_id, clean_paths, int(eff_max_dim), bool(clamp_edge), bool(allow_r8), want_bc, eff_role, bool(is_srgb))
        if key in cls._array_cache:
            tid = cls._array_cache[key]
            try:
                if GL.glIsTexture(tid):
                    cls._array_cache.move_to_end(key, last=True)
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for texture array: %s", _exc)
            cls._array_cache.pop(key, None)
            cls._array_vram_bytes.pop(key, None)

        probed = [cls.probe_image_info(p) for p in clean_paths]
        use_r8 = bool(
            eff_role == "scalar"
            or (
                allow_r8
                and eff_role == "color"
                and probed
                and all((not is_f and nch == 1) for (_, _, nch, is_f) in probed)
            )
        )
        if eff_role == "normal":
            use_r8 = False
        any_float = any(is_f for (_, _, _, is_f) in probed)
        if any_float:
            use_r8 = False
        max_seen = 64
        clamped_wh: List[Tuple[int, int]] = []
        for w_p, h_p, _, _ in probed:
            wi = max(4, int(w_p))
            hi = max(4, int(h_p))
            max_seen = max(max_seen, min(eff_max_dim, max(wi, hi)))
            if max(wi, hi) > eff_max_dim:
                if wi >= hi:
                    cw = eff_max_dim
                    ch = max(4, int(round(hi * (eff_max_dim / float(wi)))))
                else:
                    ch = eff_max_dim
                    cw = max(4, int(round(wi * (eff_max_dim / float(hi)))))
            else:
                cw, ch = wi, hi
            if want_bc and not any_float:
                cw = max(4, (cw // 4) * 4)
                ch = max(4, (ch // 4) * 4)
            clamped_wh.append((cw, ch))
        if any_float and len(clean_paths) > 8 and max_dim is None:
            eff_max_dim = min(eff_max_dim, 2048)
        target_dim = max(64, min(int(eff_max_dim), int(max_seen)))
        if want_bc and (not any_float) and target_dim >= 64:
            target_dim = max(64, (target_dim // 4) * 4)

        target_w, target_h = target_dim, target_dim
        if clamped_wh:
            cw0, ch0 = clamped_wh[0]
            if cw0 >= 64 and ch0 >= 64 and (cw0 != ch0) and all(c == (cw0, ch0) for c in clamped_wh):
                target_w, target_h = cw0, ch0
            elif cw0 >= 64 and ch0 >= 64 and (cw0 != ch0):
                same_ratio = all(
                    abs(c[0] * ch0 - c[1] * cw0) <= max(cw0, ch0) * 2 for c in clamped_wh
                )
                if same_ratio:
                    max_cw = max(c[0] for c in clamped_wh)
                    max_ch = max(c[1] for c in clamped_wh)
                    if want_bc and not any_float:
                        max_cw = max(64, (max_cw // 4) * 4)
                        max_ch = max(64, (max_ch // 4) * 4)
                    target_w, target_h = max_cw, max_ch

        has_rgtc, has_bptc = cls._query_bc_support(ctx_id)
        bc_min_dim = 64 if (force_compressed or eff_role in ("normal", "scalar")) else 64
        can_bc_role = (
            (eff_role == "normal" and has_rgtc)
            or ((eff_role == "scalar" or use_r8) and has_rgtc)
            or (eff_role == "color" and not use_r8 and has_bptc)
        )
        use_bc_upload = bool(
            want_bc and (not any_float) and can_bc_role
            and target_w >= bc_min_dim and target_h >= bc_min_dim
            and (target_w % 4 == 0) and (target_h % 4 == 0)
        )

        def _drain_gl_errors() -> int:
            last_err = GL.GL_NO_ERROR
            try:
                for _ in range(16):
                    e = int(GL.glGetError())
                    if e == GL.GL_NO_ERROR:
                        break
                    last_err = e
            except Exception:
                return 0
            return int(last_err)

        def _est_fmt_bytes(fmt: int) -> int:
            if fmt == 0x8DBB:  # BC4 ~0.5 bytes/px
                bpp = 0.5
            elif fmt in (0x8DBD, 0x8E8C, GL.GL_R8):  # BC5 / BC7 / R8 ~1 byte/px
                bpp = 1.0
            elif fmt == GL.GL_RGBA16F:
                bpp = 8.0
            else:
                bpp = 4.0
            return int(float(target_w * target_h * len(clean_paths)) * bpp * 1.34)

        # Fast-path: Native BC4/BC5/BC7 sidecar .dds -> glTexStorage3D + glCompressedTexSubImage3D (0 CPU recompression, 0 glGenerateMipmap)
        if use_bc_upload:
            if eff_role == "normal":
                bc_fmt = 0x8DBD  # GL_COMPRESSED_RG_RGTC2 (BC5)
                dds_role = "normal"
            elif eff_role == "scalar" or use_r8:
                bc_fmt = 0x8DBB  # GL_COMPRESSED_RED_RGTC1 (BC4)
                dds_role = "scalar"
            else:
                bc_fmt = 0x8E8C  # GL_COMPRESSED_RGBA_BPTC_UNORM (BC7)
                dds_role = "color"

            read_cap = int(max(target_w, target_h))

            def _load_or_encode_dds_mips_one(p_cur: str) -> Tuple[Optional[List[Tuple[int, int, bytes]]], bool]:
                try:
                    from usd_composer.renderer import usd_composer_native as _native
                    dds_p = cls.resolve_or_bake_sidecar_dds(p_cur, role=dds_role, is_srgb=is_srgb)
                    if dds_p:
                        res = _native.dds_read_mip_payloads(dds_p, read_cap)
                        if res and res.get("valid"):
                            mips = res.get("mips") or []
                            if mips and int(mips[0][0]) == int(target_w) and int(mips[0][1]) == int(target_h):
                                return (mips, False)

                    if not hasattr(_native, "dds_encode_rgba_mips_to_bytes"):
                        return (None, False)

                    arr_cur, is_f, _ = cls._decode_layer_worker(p_cur, use_r8)
                    if is_f:
                        return (None, False)
                    if use_r8:
                        if arr_cur.ndim == 3:
                            arr_cur = arr_cur[:, :, 0]
                        out_arr = cls._resize_gray_lanczos(arr_cur, int(target_w), int(target_h))
                        out_arr = np.ascontiguousarray(out_arr, dtype=np.uint8)
                    else:
                        if arr_cur.ndim == 2:
                            arr_cur = np.repeat(arr_cur[:, :, None], 4, axis=2)
                            arr_cur[:, :, 3] = 255
                        out_arr = cls._resize_rgba_lanczos(arr_cur, int(target_w), int(target_h))
                        out_arr = np.ascontiguousarray(out_arr, dtype=np.uint8)
                    del arr_cur

                    fmt_mode = "bc5" if eff_role == "normal" else ("bc4" if (eff_role == "scalar" or use_r8) else "bc7")
                    enc_mips = _native.dds_encode_rgba_mips_to_bytes(
                        out_arr,
                        format_mode=fmt_mode,
                        is_srgb=bool(is_srgb and dds_role == "color"),
                    )
                    del out_arr
                    if enc_mips and int(enc_mips[0][0]) == int(target_w) and int(enc_mips[0][1]) == int(target_h):
                        return (enc_mips, True)
                    return (None, False)
                except Exception:
                    return (None, False)

            if len(clean_paths) > 1:
                loaded_pairs = list(_TEX_DECODE_POOL.map(_load_or_encode_dds_mips_one, clean_paths))
            else:
                loaded_pairs = [_load_or_encode_dds_mips_one(clean_paths[0])]

            all_mips = [m for (m, _) in loaded_pairs]
            hybrid_encoded_layers = sum(1 for (m, is_hyb) in loaded_pairs if (m is not None and is_hyb))

            if all(m is not None for m in all_mips):
                mip_levels = min(len(m) for m in all_mips if m is not None)
                if mip_levels >= 1:
                    est_b = _est_fmt_bytes(bc_fmt)
                    cls._evict_array_cache_if_needed(ctx_id, est_b, protect_tids=protect_tids)
                    try:
                        _drain_gl_errors()
                        tid = int(GL.glGenTextures(1))
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid)
                        wrap_mode = GL.GL_CLAMP_TO_EDGE if clamp_edge else GL.GL_REPEAT
                        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, wrap_mode)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, wrap_mode)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR if mip_levels > 1 else GL.GL_LINEAR)
                        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAX_LEVEL, max(0, mip_levels - 1))
                        if bc_fmt == 0x8DBB:
                            GL.glTexParameteriv(
                                GL.GL_TEXTURE_2D_ARRAY,
                                GL.GL_TEXTURE_SWIZZLE_RGBA,
                                [GL.GL_RED, GL.GL_RED, GL.GL_RED, GL.GL_ONE],
                            )
                        GL.glTexStorage3D(
                            GL.GL_TEXTURE_2D_ARRAY,
                            int(mip_levels),
                            int(bc_fmt),
                            int(target_w),
                            int(target_h),
                            int(len(clean_paths)),
                        )
                        for mip_idx in range(mip_levels):
                            mw, mh, _ = all_mips[0][mip_idx]
                            for layer_idx, layer_mips in enumerate(all_mips):
                                _, _, payload = layer_mips[mip_idx]
                                GL.glCompressedTexSubImage3D(
                                    GL.GL_TEXTURE_2D_ARRAY,
                                    int(mip_idx),
                                    0,
                                    0,
                                    int(layer_idx),
                                    int(mw),
                                    int(mh),
                                    1,
                                    int(bc_fmt),
                                    np.frombuffer(payload, dtype=np.uint8),
                                )
                        gl_err = _drain_gl_errors()
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
                        if gl_err == GL.GL_NO_ERROR:
                            cls._array_cache[key] = tid
                            cls._array_vram_bytes[key] = est_b
                            cls.last_array_upload_stats = {
                                "layers": int(len(clean_paths)),
                                "dim": int(max(target_w, target_h)),
                                "width": int(target_w),
                                "height": int(target_h),
                                "mip_levels": int(mip_levels),
                                "internal_format": int(bc_fmt),
                                "is_compressed": True,
                                "is_bc4": bool(bc_fmt == 0x8DBB),
                                "is_bc5": bool(bc_fmt == 0x8DBD),
                                "is_bc7": bool(bc_fmt == 0x8E8C),
                                "dds_fast_path": True,
                                "dds_hybrid_encoded_layers": int(hybrid_encoded_layers),
                                "vram_bytes": int(est_b),
                            }
                            return tid
                        GL.glDeleteTextures([tid])
                    except Exception as exc_dds:
                        print(f"[TextureManager] DDS fast-path upload error: {exc_dds}")
                        _drain_gl_errors()

        stack_dtype = np.float32 if any_float else np.uint8

        def _decode_and_resize_one(p_cur: str) -> np.ndarray:
            arr_cur, _, _ = cls._decode_layer_worker(p_cur, use_r8)
            if use_r8:
                src_2d = arr_cur if arr_cur.ndim == 2 else arr_cur[:, :, 0]
                out_arr = cls._resize_gray_lanczos(src_2d, int(target_w), int(target_h))
                del arr_cur
                return np.ascontiguousarray(out_arr, dtype=np.uint8)
            if arr_cur.ndim == 2:
                rgba = np.repeat(arr_cur[:, :, None], 4, axis=2)
                rgba[:, :, 3] = 255
                arr_rgba = rgba.astype(np.float32) / 255.0 if any_float else rgba
            elif any_float and arr_cur.dtype == np.uint8:
                arr_rgba = arr_cur.astype(np.float32) / 255.0
            else:
                arr_rgba = arr_cur
            out_arr = cls._resize_rgba_lanczos(arr_rgba, int(target_w), int(target_h))
            del arr_cur
            return np.ascontiguousarray(out_arr, dtype=stack_dtype)

        if len(clean_paths) > 1:
            resized = list(_TEX_DECODE_POOL.map(_decode_and_resize_one, clean_paths))
        else:
            resized = [_decode_and_resize_one(clean_paths[0])]

        if use_r8:
            stacked = np.ascontiguousarray(np.stack(resized, axis=0), dtype=np.uint8)
        else:
            stacked = np.ascontiguousarray(np.stack(resized, axis=0), dtype=stack_dtype)

        if use_r8:
            internal_fmt = 0x8DBB if (use_bc_upload and has_rgtc) else GL.GL_R8  # GL_COMPRESSED_RED_RGTC1 (BC4)
            fb_fmt = GL.GL_R8
        elif any_float:
            internal_fmt = GL.GL_RGBA16F
            fb_fmt = GL.GL_RGBA16F
        elif eff_role == "normal":
            internal_fmt = 0x8DBD if (use_bc_upload and has_rgtc) else GL.GL_RGBA8  # GL_COMPRESSED_RG_RGTC2 (BC5)
            fb_fmt = GL.GL_RGBA8
        else:
            internal_fmt = 0x8E8C if (use_bc_upload and has_bptc) else GL.GL_RGBA8  # GL_COMPRESSED_RGBA_BPTC_UNORM (BC7)
            fb_fmt = GL.GL_RGBA8

        cls._evict_array_cache_if_needed(ctx_id, _est_fmt_bytes(internal_fmt), protect_tids=protect_tids)

        try:
            _drain_gl_errors()
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid)
            wrap_mode = GL.GL_CLAMP_TO_EDGE if clamp_edge else GL.GL_REPEAT
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, wrap_mode)
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, wrap_mode)
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            if use_r8:
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                GL.glTexParameteriv(
                    GL.GL_TEXTURE_2D_ARRAY,
                    GL.GL_TEXTURE_SWIZZLE_RGBA,
                    [GL.GL_RED, GL.GL_RED, GL.GL_RED, GL.GL_ONE],
                )
                src_fmt, src_type = GL.GL_RED, GL.GL_UNSIGNED_BYTE
            else:
                src_fmt = GL.GL_RGBA
                src_type = GL.GL_FLOAT if any_float else GL.GL_UNSIGNED_BYTE

            chosen_fmt = internal_fmt
            # Async PBO staging transfer
            uploaded = False
            pbo_id = 0
            try:
                pbo_id = int(GL.glGenBuffers(1))
                if pbo_id > 0:
                    GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pbo_id)
                    GL.glBufferData(GL.GL_PIXEL_UNPACK_BUFFER, int(stacked.nbytes), stacked, GL.GL_STREAM_DRAW)
                    GL.glTexImage3D(
                        GL.GL_TEXTURE_2D_ARRAY, 0, internal_fmt,
                        target_w, target_h, len(resized), 0,
                        src_fmt, src_type, ctypes.c_void_p(0),
                    )
                    GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
                    GL.glDeleteBuffers(1, [pbo_id])
                    pbo_id = 0
                    gl_err = _drain_gl_errors()
                    if gl_err == GL.GL_NO_ERROR:
                        uploaded = True
                    else:
                        print(f"[TextureManager] glTexImage3D(PBO, fmt=0x{internal_fmt:X}) glGetError=0x{gl_err:X}, retrying fallback")
            except Exception as _exc:
                try:
                    GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
                    if pbo_id > 0:
                        GL.glDeleteBuffers(1, [pbo_id])
                except Exception as _clean_exc:
                    _LOGGER.debug("PBO cleanup failed after error (%s): %s", _exc, _clean_exc)
                _drain_gl_errors()
                uploaded = False

            if not uploaded:
                try:
                    GL.glTexImage3D(
                        GL.GL_TEXTURE_2D_ARRAY, 0, internal_fmt,
                        target_w, target_h, len(resized), 0,
                        src_fmt, src_type, stacked,
                    )
                    gl_err = _drain_gl_errors()
                    if gl_err != GL.GL_NO_ERROR:
                        raise RuntimeError(f"glTexImage3D glGetError=0x{gl_err:X}")
                except Exception as exc_up:
                    # Fallback uncompressed internal format if driver rejected BC4/BC7
                    chosen_fmt = fb_fmt
                    GL.glTexImage3D(
                        GL.GL_TEXTURE_2D_ARRAY, 0, fb_fmt,
                        target_w, target_h, len(resized), 0,
                        src_fmt, src_type, stacked,
                    )
                    gl_err_fb = _drain_gl_errors()
                    if gl_err_fb != GL.GL_NO_ERROR:
                        print(f"[TextureManager] Fallback glTexImage3D error 0x{gl_err_fb:X} ({exc_up})")

            if use_r8:
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
            try:
                GL.glGenerateMipmap(GL.GL_TEXTURE_2D_ARRAY)
                if _drain_gl_errors() == GL.GL_NO_ERROR:
                    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
                else:
                    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            except Exception:
                _drain_gl_errors()
                GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)

            est_b = _est_fmt_bytes(chosen_fmt)
            cls._array_cache[key] = tid
            cls._array_vram_bytes[key] = est_b
            cls.last_array_upload_stats = {
                "layers": int(len(resized)),
                "dim": int(max(target_w, target_h)),
                "width": int(target_w),
                "height": int(target_h),
                "internal_format": int(chosen_fmt),
                "is_compressed": bool(chosen_fmt in (0x8DBB, 0x8DBD, 0x8E8C)),
                "is_bc4": bool(chosen_fmt == 0x8DBB),
                "is_bc5": bool(chosen_fmt == 0x8DBD),
                "is_bc7": bool(chosen_fmt == 0x8E8C),
                "dds_fast_path": False,
                "vram_bytes": int(est_b),
            }
            return tid
        except Exception as e:
            print(f"[TextureManager Texture2DArray Error]: {e}")
            return None

    _IBL_EQUIRECT_TO_CUBE_CS = """
    #version 430 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
    layout(rgba16f, binding = 0) writeonly uniform imageCube u_out_cube;
    uniform sampler2D u_equirect;
    uniform int u_cube_size;
    uniform int u_dome_format; // 0=latlong, 1=mirroredBall, 2=angular
    const float PI = 3.14159265359;

    vec3 cube_dir(int face, vec2 uv) {
        vec2 st = uv * 2.0 - 1.0;
        if (face == 0) return normalize(vec3( 1.0, -st.y, -st.x));
        if (face == 1) return normalize(vec3(-1.0, -st.y,  st.x));
        if (face == 2) return normalize(vec3( st.x,  1.0,  st.y));
        if (face == 3) return normalize(vec3( st.x, -1.0, -st.y));
        if (face == 4) return normalize(vec3( st.x, -st.y,  1.0));
        return normalize(vec3(-st.x, -st.y, -1.0));
    }

    vec2 dome_dir_to_uv(vec3 d, int fmt) {
        if (fmt == 1) {
            float denom = sqrt(max(2.0 * (1.0 + d.z), 1e-6));
            vec2 m = vec2(-d.x, d.y) / denom;
            return clamp(vec2(0.5) + m * 0.5, vec2(0.0005), vec2(0.9995));
        }
        if (fmt == 2) {
            float theta = acos(clamp(d.z, -1.0, 1.0));
            float r = (theta / PI) * 0.5;
            vec2 p = vec2(-d.x, d.y);
            float plen = length(p);
            vec2 d2 = (plen > 1e-6) ? (p / plen) : vec2(0.0);
            return clamp(vec2(0.5) + d2 * r, vec2(0.0005), vec2(0.9995));
        }
        float phi = (abs(d.x) < 1e-6 && abs(d.z) < 1e-6) ? 0.0 : atan(-d.x, d.z);
        float theta = asin(clamp(d.y, -1.0, 1.0));
        return vec2(phi / (2.0 * PI) + 0.5, theta / PI + 0.5);
    }

    void main() {
        ivec3 gid = ivec3(gl_GlobalInvocationID);
        if (gid.x >= u_cube_size || gid.y >= u_cube_size || gid.z >= 6) return;
        vec2 uv = (vec2(gid.xy) + 0.5) / float(u_cube_size);
        vec3 d = cube_dir(gid.z, uv);
        vec2 eq_uv = dome_dir_to_uv(d, u_dome_format);
        vec3 c = clamp(texture(u_equirect, eq_uv).rgb, vec3(0.0), vec3(65000.0));
        if (!(c.r >= 0.0 && c.g >= 0.0 && c.b >= 0.0)) c = vec3(0.0);
        imageStore(u_out_cube, gid, vec4(c, 1.0));
    }
    """

    _IBL_PREFILTER_CS = """
    #version 430 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
    layout(rgba16f, binding = 0) writeonly uniform imageCube u_out_cube;
    uniform samplerCube u_env_cube;
    uniform int u_mip_size;
    uniform int u_src_res;
    uniform float u_roughness;
    const float PI = 3.14159265359;

    vec3 cube_dir(int face, vec2 uv) {
        vec2 st = uv * 2.0 - 1.0;
        if (face == 0) return normalize(vec3( 1.0, -st.y, -st.x));
        if (face == 1) return normalize(vec3(-1.0, -st.y,  st.x));
        if (face == 2) return normalize(vec3( st.x,  1.0,  st.y));
        if (face == 3) return normalize(vec3( st.x, -1.0, -st.y));
        if (face == 4) return normalize(vec3( st.x, -st.y,  1.0));
        return normalize(vec3(-st.x, -st.y, -1.0));
    }

    float radical_inverse_vdc(uint bits) {
        bits = (bits << 16u) | (bits >> 16u);
        bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
        bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
        bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
        bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
        return float(bits) * 2.3283064365386963e-10;
    }

    vec3 importance_sample_ggx(vec2 xi, vec3 N, float roughness) {
        float a = roughness * roughness;
        float phi = 2.0 * PI * xi.x;
        float cos_t = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
        float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        vec3 H_tan = vec3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
        vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 tangent = normalize(cross(up, N));
        vec3 bitangent = cross(N, tangent);
        return normalize(tangent * H_tan.x + bitangent * H_tan.y + N * H_tan.z);
    }

    float ndf_ggx(float ndoth, float roughness) {
        float a = roughness * roughness;
        float a2 = a * a;
        float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
        return a2 / max(PI * d * d, 1e-7);
    }

    void main() {
        ivec3 gid = ivec3(gl_GlobalInvocationID);
        if (gid.x >= u_mip_size || gid.y >= u_mip_size || gid.z >= 6) return;
        vec2 uv = (vec2(gid.xy) + 0.5) / float(u_mip_size);
        vec3 N = cube_dir(gid.z, uv);
        vec3 R = N;
        vec3 V = R;

        if (u_roughness <= 0.001) {
            vec3 c0 = clamp(textureLod(u_env_cube, R, 0.0).rgb, vec3(0.0), vec3(65000.0));
            imageStore(u_out_cube, gid, vec4(c0, 1.0));
            return;
        }

        const uint SAMPLE_COUNT = 64u;
        vec3 prefiltered = vec3(0.0);
        float total_weight = 0.0;
        float sa_texel = 4.0 * PI / (6.0 * float(u_src_res * u_src_res));

        for (uint i = 0u; i < SAMPLE_COUNT; i++) {
            vec2 xi = vec2(float(i) / float(SAMPLE_COUNT), radical_inverse_vdc(i));
            vec3 H = importance_sample_ggx(xi, N, u_roughness);
            vec3 L = normalize(2.0 * dot(V, H) * H - V);
            float ndotl = max(dot(N, L), 0.0);
            if (ndotl > 0.0) {
                float ndoth = max(dot(N, H), 0.0);
                float hdotv = max(dot(H, V), 0.0);
                float D = ndf_ggx(ndoth, u_roughness);
                float pdf = max(D * ndoth / max(4.0 * hdotv, 1e-4), 1e-5);
                float sa_sample = 1.0 / (float(SAMPLE_COUNT) * pdf);
                float mip_lvl = clamp(0.5 * log2(sa_sample / max(sa_texel, 1e-7)), 0.0, 8.0);
                vec3 samp = clamp(textureLod(u_env_cube, L, mip_lvl).rgb, vec3(0.0), vec3(65000.0));
                if (!(samp.r >= 0.0 && samp.g >= 0.0 && samp.b >= 0.0)) samp = vec3(0.0);
                prefiltered += samp * ndotl;
                total_weight += ndotl;
            }
        }
        vec3 out_c = clamp(prefiltered / max(total_weight, 1e-4), vec3(0.0), vec3(65000.0));
        imageStore(u_out_cube, gid, vec4(out_c, 1.0));
    }
    """

    _IBL_BRDF_LUT_CS = """
    #version 430 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
    layout(rg16f, binding = 0) writeonly uniform image2D u_out_lut;
    uniform int u_lut_size;
    const float PI = 3.14159265359;

    float radical_inverse_vdc(uint bits) {
        bits = (bits << 16u) | (bits >> 16u);
        bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
        bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
        bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
        bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
        return float(bits) * 2.3283064365386963e-10;
    }

    vec3 importance_sample_ggx(vec2 xi, vec3 N, float roughness) {
        float a = roughness * roughness;
        float phi = 2.0 * PI * xi.x;
        float cos_t = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
        float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        vec3 H_tan = vec3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
        vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 tangent = normalize(cross(up, N));
        vec3 bitangent = cross(N, tangent);
        return normalize(tangent * H_tan.x + bitangent * H_tan.y + N * H_tan.z);
    }

    float geom_schlick_ibl(float ndotv, float roughness) {
        float a = roughness;
        float k = (a * a) * 0.5;
        return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
    }

    float geom_smith_ibl(vec3 N, vec3 V, vec3 L, float roughness) {
        float ndotv = max(dot(N, V), 0.0);
        float ndotl = max(dot(N, L), 0.0);
        return geom_schlick_ibl(ndotv, roughness) * geom_schlick_ibl(ndotl, roughness);
    }

    void main() {
        ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
        if (gid.x >= u_lut_size || gid.y >= u_lut_size) return;
        float ndotv = max((float(gid.x) + 0.5) / float(u_lut_size), 1e-3);
        float rough = max((float(gid.y) + 0.5) / float(u_lut_size), 0.02);

        vec3 V = vec3(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);
        vec3 N = vec3(0.0, 0.0, 1.0);
        float A = 0.0;
        float B = 0.0;
        const uint SAMPLE_COUNT = 128u;
        for (uint i = 0u; i < SAMPLE_COUNT; i++) {
            vec2 xi = vec2(float(i) / float(SAMPLE_COUNT), radical_inverse_vdc(i));
            vec3 H = importance_sample_ggx(xi, N, rough);
            vec3 L = normalize(2.0 * dot(V, H) * H - V);
            float ndotl = max(L.z, 0.0);
            float ndoth = max(H.z, 0.0);
            float vdoth = max(dot(V, H), 0.0);
            if (ndotl > 0.0) {
                float G = geom_smith_ibl(N, V, L, rough);
                float G_vis = (G * vdoth) / max(ndoth * ndotv, 1e-5);
                float Fc = pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
                A += (1.0 - Fc) * G_vis;
                B += Fc * G_vis;
            }
        }
        imageStore(u_out_lut, gid, vec4(A / float(SAMPLE_COUNT), B / float(SAMPLE_COUNT), 0.0, 0.0));
    }
    """

    @classmethod
    def _get_ibl_compute_prog(cls, name: str, src: str) -> Optional[int]:
        ctx_id = _current_gl_ctx_id()
        key = (ctx_id, name)
        prog = cls._ibl_comp_progs.get(key)
        if prog:
            try:
                if GL.glIsProgram(prog):
                    return prog
            except Exception as _exc:
                _LOGGER.debug("glIsProgram check failed for IBL compute '%s': %s", name, _exc)
        if not hasattr(GL, "glDispatchCompute"):
            return None
        try:
            sh = int(GL.glCreateShader(GL.GL_COMPUTE_SHADER))
            GL.glShaderSource(sh, src)
            GL.glCompileShader(sh)
            if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(sh)
                GL.glDeleteShader(sh)
                print(f"[TextureManager IBL Compute Error '{name}']: {log}")
                return None
            prog = int(GL.glCreateProgram())
            GL.glAttachShader(prog, sh)
            GL.glLinkProgram(prog)
            GL.glDeleteShader(sh)
            if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
                log = GL.glGetProgramInfoLog(prog)
                GL.glDeleteProgram(prog)
                print(f"[TextureManager IBL Link Error '{name}']: {log}")
                return None
            cls._ibl_comp_progs[key] = prog
            return prog
        except Exception as e:
            print(f"[TextureManager IBL Compute Setup Error]: {e}")
            return None

    @classmethod
    def get_brdf_lut(cls, size: int = 128) -> int:
        """Generates or returns cached 128x128 RG16F GGX Split-Sum BRDF Integration LUT."""
        ctx_id = _current_gl_ctx_id()
        tid = cls._brdf_lut_cache.get(ctx_id, 0)
        if tid:
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for BRDF LUT: %s", _exc)
        prog = cls._get_ibl_compute_prog("brdf_lut", cls._IBL_BRDF_LUT_CS)
        if not prog:
            return 0
        try:
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
            GL.glTexStorage2D(GL.GL_TEXTURE_2D, 1, GL.GL_RG16F, size, size)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            GL.glUseProgram(prog)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_lut_size"), size)
            GL.glBindImageTexture(0, tid, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RG16F)
            wg = (size + 15) >> 4
            GL.glDispatchCompute(wg, wg, 1)
            GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
            GL.glBindImageTexture(0, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RG16F)
            GL.glUseProgram(0)
            cls._brdf_lut_cache[ctx_id] = tid
            return tid
        except Exception as e:
            print(f"[TextureManager BRDF LUT Error]: {e}")
            return 0

    @classmethod
    def _convert_dome_pixels_to_linear_rec709(cls, rgb: np.ndarray, colorspace: str) -> np.ndarray:
        """Converts equirectangular float RGB pixels from source colorspace into Linear Rec.709 before convolution."""
        out = np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=65000.0, neginf=0.0)
        cs = (colorspace or "linear rec.709").lower()
        if "srgb encoded" in cs:
            out = np.power(np.maximum(out, 0.0), 2.2).astype(np.float32)
        elif "acescg" in cs:
            m = np.array([
                [1.70505, -0.62420, -0.08085],
                [-0.13026, 1.14080, -0.01054],
                [-0.02401, -0.12897, 1.15298],
            ], dtype=np.float32)
            out = np.maximum(out @ m.T, 0.0)
        elif "aces2065" in cs:
            m = np.array([
                [2.52169, -1.16723, -0.35446],
                [-0.27854, 1.30470, -0.02616],
                [-0.01594, -0.11974, 1.13568],
            ], dtype=np.float32)
            out = np.maximum(out @ m.T, 0.0)
        return np.clip(out, 0.0, 65000.0).astype(np.float32)

    @classmethod
    def _compute_l2_sh_irradiance(cls, sub_rgb: np.ndarray) -> np.ndarray:
        """Computes windowed L2 Spherical Harmonics irradiance coefficients (9, 3) in Linear Rec.709."""
        sh, sw = sub_rgb.shape[:2]
        v_coords = (np.arange(sh, dtype=np.float64) + 0.5) / float(sh)
        u_coords = (np.arange(sw, dtype=np.float64) + 0.5) / float(sw)
        theta = (v_coords - 0.5) * np.pi
        phi = (u_coords - 0.5) * 2.0 * np.pi
        ct = np.maximum(np.cos(theta), 1e-4)[:, None]
        st = np.sin(theta)[:, None]

        # Exact Houdini Karma latlong direction mapping
        dx = -ct * np.sin(phi)[None, :]
        dy = np.broadcast_to(st, (sh, sw))
        dz = ct * np.cos(phi)[None, :]
        domega = (np.pi / float(sh)) * (2.0 * np.pi / float(sw)) * ct

        weighted = np.asarray(sub_rgb, dtype=np.float64) * domega[:, :, None]

        # Real orthonormal SH basis functions
        c0 = 0.28209479177
        c1 = 0.48860251190
        c2 = 1.09254843059
        c3 = 0.31539156525
        c4 = 0.54627421530
        basis = [
            np.full((sh, sw), c0, dtype=np.float64),
            c1 * dy,
            c1 * dz,
            c1 * dx,
            c2 * dx * dy,
            c2 * dy * dz,
            c3 * (3.0 * dz * dz - 1.0),
            c2 * dx * dz,
            c4 * (dx * dx - dy * dy),
        ]
        # Cosine convolution factors + mild band-2 Hanning window to suppress HDRI ringing
        lam = [
            np.pi,
            2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0,
            0.85 * np.pi / 4.0, 0.85 * np.pi / 4.0, 0.85 * np.pi / 4.0, 0.85 * np.pi / 4.0, 0.85 * np.pi / 4.0,
        ]
        coeffs = np.zeros((9, 3), dtype=np.float32)
        for k in range(9):
            ck = (weighted * basis[k][:, :, None]).sum(axis=(0, 1))
            coeffs[k] = (ck * lam[k]).astype(np.float32)
        return coeffs

    @classmethod
    def peek_dome_ibl_bundle(
        cls,
        file_path: Optional[str],
        colorspace: str = "Linear Rec.709",
        subtract_sun: bool = True,
        dome_format: int = 0,
    ) -> Optional[Dict[str, object]]:
        """Returns cached DomeLight IBL bundle for current GL context without disk/CPU work."""
        if not file_path:
            return None
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cs_key = (colorspace or "Linear Rec.709").lower()
        ctx_id = _current_gl_ctx_id()
        key = (ctx_id, norm_path, cs_key, bool(subtract_sun), fmt)
        cached = cls._dome_ibl_cache.get(key)
        if cached is not None:
            try:
                if GL.glIsTexture(int(cached.get("prefilter_cubemap", 0))):
                    cached["brdf_lut"] = cls.get_brdf_lut(128)
                    return cached
            except Exception as _exc:
                _LOGGER.debug("glIsTexture check failed for peek_dome_ibl_bundle: %s", _exc)
            cls._dome_ibl_cache.pop(key, None)
        return None

    @classmethod
    def is_dome_cached(
        cls,
        ctx_id: Optional[int],
        file_path: Optional[str],
        colorspace: str = "Linear Rec.709",
        subtract_sun: bool = True,
        dome_format: int = 0,
        need_cube: bool = True,
    ) -> bool:
        if not ctx_id or not file_path:
            return False
        norm_path = os.path.normpath(os.path.abspath(file_path))
        fmt = int(dome_format)
        cs_key = (colorspace or "Linear Rec.709").lower()
        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        tex_ok = (ctx_id, norm_path) in cls._cache
        cdf_ok = (ctx_id, cache_k) in cls._dome_cdf_gl_cache
        if not (tex_ok and cdf_ok):
            return False
        if need_cube:
            return (ctx_id, norm_path, cs_key, bool(subtract_sun), fmt) in cls._dome_ibl_cache
        return True

    @classmethod
    def _prepare_dome_ibl_cpu(
        cls,
        file_path: Optional[str],
        colorspace: str = "Linear Rec.709",
        subtract_sun: bool = True,
        dome_format: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Pure-CPU OIIO decode, 2D CDF, peaks, virtual sun removal, and L2 SH calculation (safe on worker threads)."""
        if not file_path or not os.path.exists(file_path):
            return None
        fmt = int(dome_format)
        norm_path = os.path.normpath(os.path.abspath(file_path))
        cs_key = (colorspace or "Linear Rec.709").lower()
        raw_hdr = cls._load_hdr_float_raw(norm_path)
        if raw_hdr is None:
            return None
        rgb = np.ascontiguousarray(raw_hdr[:, :, :3], dtype=np.float32)

        cache_k = norm_path if fmt == 0 else (norm_path, fmt)
        if cache_k not in cls._dome_cdf_data_cache or cache_k not in cls._dome_peak_cache:
            cls._analyze_dome_peaks(norm_path, rgb, dome_format=fmt)

        lin_rgb = cls._convert_dome_pixels_to_linear_rec709(rgb, colorspace)
        h, w = lin_rgb.shape[:2]
        sub_h, sub_w = 128, 256
        sub = cls._reproject_dome_to_latlong_np(lin_rgb, fmt, sub_h, sub_w) if fmt != 0 else cls._downsample_hdr_grid(lin_rgb, sub_h, sub_w)

        virtual_sun = None
        if subtract_sun:
            v_c = (np.arange(sub_h, dtype=np.float64) + 0.5) / float(sub_h)
            u_c = (np.arange(sub_w, dtype=np.float64) + 0.5) / float(sub_w)
            th_c = (v_c - 0.5) * np.pi
            ph_c = (u_c - 0.5) * 2.0 * np.pi
            ct_c = np.maximum(np.cos(th_c), 1e-4)[:, None]
            st_c = np.sin(th_c)[:, None]
            dx_c = -ct_c * np.sin(ph_c)[None, :]
            dy_c = np.broadcast_to(st_c, (sub_h, sub_w))
            dz_c = ct_c * np.cos(ph_c)[None, :]
            domega_sub = np.broadcast_to(
                (np.pi / float(sub_h)) * (2.0 * np.pi / float(sub_w)) * ct_c,
                (sub_h, sub_w),
            )
            lum_sub = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 0.0)
            w_irrad = lum_sub * domega_sub
            total_irrad = float(w_irrad.sum())
            if total_irrad > 1e-6:
                iy, ix = np.unravel_index(np.argmax(lum_sub), lum_sub.shape)
                px_dir = (float(dx_c[iy, ix]), float(dy_c[iy, ix]), float(dz_c[iy, ix]))
                dot_sub = dx_c * px_dir[0] + dy_c * px_dir[1] + dz_c * px_dir[2]
                cone_sub = dot_sub > 0.965
                cone_frac = float(w_irrad[cone_sub].sum()) / total_w_safe if (total_w_safe := total_irrad) > 0 else 0.0
                if cone_frac >= 0.12:
                    ring_mask = (dot_sub > 0.85) & (dot_sub <= 0.965)
                    floor_rgb = (
                        np.median(sub[ring_mask], axis=0).astype(np.float32)
                        if np.any(ring_mask)
                        else np.zeros((3,), dtype=np.float32)
                    )
                    excess_sub = np.maximum(sub - floor_rgb[None, None, :], 0.0)
                    sun_irrad_rgb = (excess_sub[cone_sub] * domega_sub[cone_sub][:, None]).sum(axis=0)
                    sun_intens = float(max(0.2126 * sun_irrad_rgb[0] + 0.7152 * sun_irrad_rgb[1] + 0.0722 * sun_irrad_rgb[2], 0.0)) / float(np.pi)
                    if sun_intens > 1e-4:
                        e_lum = max(0.2126 * float(sun_irrad_rgb[0]) + 0.7152 * float(sun_irrad_rgb[1]) + 0.0722 * float(sun_irrad_rgb[2]), 1e-5)
                        sun_col = (
                            min(float(sun_irrad_rgb[0]) / e_lum, 4.0),
                            min(float(sun_irrad_rgb[1]) / e_lum, 4.0),
                            min(float(sun_irrad_rgb[2]) / e_lum, 4.0),
                        )
                        virtual_sun = (px_dir, sun_col, sun_intens)
                        # Row-band sliced sun excess removal (~10x faster and 10x less RAM than full-frame trig)
                        lat_center = float(np.arcsin(max(-1.0, min(1.0, px_dir[1]))))
                        y0 = max(0, int(np.floor(((lat_center - 0.34) / np.pi + 0.5) * h)))
                        y1 = min(h, int(np.ceil(((lat_center + 0.34) / np.pi + 0.5) * h)) + 1)
                        lin_rgb = lin_rgb.copy()
                        if y1 > y0:
                            v_band = (np.arange(y0, y1, dtype=np.float32) + 0.5) / float(h)
                            u_band = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
                            th_band = (v_band - 0.5) * np.pi
                            ph_band = (u_band - 0.5) * 2.0 * np.pi
                            ct_band = np.maximum(np.cos(th_band), 1e-4)[:, None]
                            dot_band = (
                                (-ct_band * np.sin(ph_band)[None, :]) * px_dir[0]
                                + np.sin(th_band)[:, None] * px_dir[1]
                                + (ct_band * np.cos(ph_band)[None, :]) * px_dir[2]
                            )
                            blend_band = np.clip((dot_band - 0.955) / 0.02, 0.0, 1.0)[:, :, None]
                            band_slice = lin_rgb[y0:y1]
                            lin_rgb[y0:y1] = band_slice * (1.0 - blend_band) + np.minimum(band_slice, floor_rgb[None, None, :]) * blend_band
                        b_sub = np.clip((dot_sub - 0.955) / 0.02, 0.0, 1.0)[:, :, None]
                        sub = sub * (1.0 - b_sub) + np.minimum(sub, floor_rgb[None, None, :]) * b_sub

        sh_coeffs = cls._compute_l2_sh_irradiance(sub)
        return {
            "norm_path": norm_path,
            "cs_key": cs_key,
            "subtract_sun": bool(subtract_sun),
            "dome_format": fmt,
            "raw_hdr": raw_hdr,
            "lin_rgb": lin_rgb,
            "sh_coeffs": sh_coeffs,
            "virtual_sun": virtual_sun,
            "width": w,
            "height": h,
        }

    @classmethod
    def _upload_dome_ibl_payload(
        cls,
        payload: Dict[str, Any],
        upload_lookdev_cube: bool = True,
    ) -> Optional[Dict[str, object]]:
        """Uploads decoded CPU HDR/CDF/IBL data under an active GL context."""
        ctx_id = _current_gl_ctx_id()
        if not ctx_id:
            return None
        norm_path = str(payload["norm_path"])
        cs_key = str(payload["cs_key"])
        subtract_sun = bool(payload["subtract_sun"])
        fmt = int(payload["dome_format"])
        raw_hdr = payload["raw_hdr"]
        lin_rgb = payload["lin_rgb"]
        sh_coeffs = payload["sh_coeffs"]
        virtual_sun = payload["virtual_sun"]
        w, h = int(payload["width"]), int(payload["height"])

        # Upload 2D HDR texture (shared by LookDev Sky & OptiX dome_tex_id) if not already uploaded
        ctx_key = (ctx_id, norm_path)
        need_2d = True
        if ctx_key in cls._cache:
            try:
                if GL.glIsTexture(cls._cache[ctx_key]):
                    need_2d = False
            except Exception:
                pass
        if need_2d:
            try:
                rh, rw, rch = raw_hdr.shape[:3]
                rgba_2d = raw_hdr[:, :, :4] if rch >= 4 else np.dstack([raw_hdr[:, :, :3], np.ones((rh, rw, 1), dtype=np.float32)])
                tex_id = int(GL.glGenTextures(1))
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, rw, rh, 0, GL.GL_RGBA, GL.GL_FLOAT, np.ascontiguousarray(rgba_2d, dtype=np.float32))
                try:
                    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
                except Exception:
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                cls._cache[ctx_key] = tex_id
                cls._cache_meta[ctx_key] = {"is_bc5": False, "is_bc4": False, "dxgi_format": 0}
            except Exception as _exc:
                _LOGGER.debug("2D HDR GL upload skipped: %s", _exc)

        # Upload 2D Importance CDF GL texture
        cls._upload_dome_cdf_gl(norm_path, fmt, ctx_id)

        if not upload_lookdev_cube:
            return None

        key = (ctx_id, norm_path, cs_key, subtract_sun, fmt)
        brdf_lut = cls.get_brdf_lut(128)
        GL.glEnable(GL.GL_TEXTURE_CUBE_MAP_SEAMLESS)
        p_eq = cls._get_ibl_compute_prog("eq_to_cube", cls._IBL_EQUIRECT_TO_CUBE_CS)
        p_pre = cls._get_ibl_compute_prog("prefilter", cls._IBL_PREFILTER_CS)
        if not p_eq or not p_pre:
            return None

        eq_tex = 0
        env_cube = 0
        pre_cube = 0
        try:
            rgba = np.dstack([lin_rgb, np.ones((h, w, 1), dtype=np.float32)])
            eq_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, eq_tex)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, np.ascontiguousarray(rgba, dtype=np.float32))
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            env_size = 256
            env_cube = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, env_cube)
            GL.glTexStorage2D(GL.GL_TEXTURE_CUBE_MAP, 9, GL.GL_RGBA16F, env_size, env_size)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)

            GL.glUseProgram(p_eq)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, eq_tex)
            GL.glUniform1i(GL.glGetUniformLocation(p_eq, "u_equirect"), 0)
            GL.glUniform1i(GL.glGetUniformLocation(p_eq, "u_cube_size"), env_size)
            loc_dfmt = GL.glGetUniformLocation(p_eq, "u_dome_format")
            if loc_dfmt != -1:
                GL.glUniform1i(loc_dfmt, int(fmt))
            GL.glBindImageTexture(0, env_cube, 0, GL.GL_TRUE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
            GL.glDispatchCompute((env_size + 15) >> 4, (env_size + 15) >> 4, 6)
            GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
            GL.glBindImageTexture(0, 0, 0, GL.GL_TRUE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, env_cube)
            GL.glGenerateMipmap(GL.GL_TEXTURE_CUBE_MAP)

            pre_size = 128
            pre_mips = 5
            pre_cube = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, pre_cube)
            GL.glTexStorage2D(GL.GL_TEXTURE_CUBE_MAP, pre_mips, GL.GL_RGBA16F, pre_size, pre_size)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)

            GL.glUseProgram(p_pre)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, env_cube)
            GL.glUniform1i(GL.glGetUniformLocation(p_pre, "u_env_cube"), 0)
            GL.glUniform1i(GL.glGetUniformLocation(p_pre, "u_src_res"), env_size)
            loc_ms = GL.glGetUniformLocation(p_pre, "u_mip_size")
            loc_r = GL.glGetUniformLocation(p_pre, "u_roughness")
            for mip in range(pre_mips):
                ms = max(1, pre_size >> mip)
                rough = float(mip) / float(pre_mips - 1)
                GL.glUniform1i(loc_ms, ms)
                GL.glUniform1f(loc_r, rough)
                GL.glBindImageTexture(0, pre_cube, mip, GL.GL_TRUE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                wg = (ms + 15) >> 4
                GL.glDispatchCompute(wg, wg, 6)
            GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
            GL.glBindImageTexture(0, 0, 0, GL.GL_TRUE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
            GL.glUseProgram(0)
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glDeleteTextures([eq_tex])

            bundle = {
                "env_cubemap": env_cube,
                "prefilter_cubemap": pre_cube,
                "prefilter_max_mip": float(pre_mips - 1),
                "sh_coeffs": sh_coeffs,
                "brdf_lut": brdf_lut,
                "virtual_sun": virtual_sun,
            }
            cls._dome_ibl_cache[key] = bundle
            return bundle
        except Exception as e:
            _LOGGER.warning("IBL bake error for '%s': %s", norm_path, e)
            for tid in (eq_tex, env_cube, pre_cube):
                if tid:
                    try:
                        GL.glDeleteTextures([tid])
                    except Exception as _exc:
                        _LOGGER.debug("IBL failure cleanup glDeleteTextures failed: %s", _exc)
            return None

    @classmethod
    def get_dome_ibl_bundle(
        cls,
        file_path: Optional[str],
        colorspace: str = "Linear Rec.709",
        subtract_sun: bool = True,
        dome_format: int = 0,
    ) -> Optional[Dict[str, object]]:
        """Builds/caches DomeLight IBL bundle: SEAMLESS GGX prefiltered cubemap, L2 SH coeffs, BRDF LUT, & optional virtual sun."""
        cls.get_brdf_lut(128)
        cached = cls.peek_dome_ibl_bundle(
            file_path,
            colorspace=colorspace,
            subtract_sun=subtract_sun,
            dome_format=dome_format,
        )
        if cached is not None:
            return cached
        payload = cls._prepare_dome_ibl_cpu(
            file_path,
            colorspace=colorspace,
            subtract_sun=subtract_sun,
            dome_format=dome_format,
        )
        if payload is None:
            return None
        return cls._upload_dome_ibl_payload(payload, upload_lookdev_cube=True)
