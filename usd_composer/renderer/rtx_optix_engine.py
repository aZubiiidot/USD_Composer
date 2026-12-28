"""Native NVIDIA OptiX 9.1 Hardware RT-Core Path Tracing Engine with Zero-Copy CUDA-GL Interop."""

from __future__ import annotations

import atexit
import logging
import os
import time
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

_LOGGER = logging.getLogger(__name__)

from usd_composer.renderer.material_compiler import CompiledMaterialIR, TextureSlotTable
from usd_composer.renderer.math_culling import is_ortho_projection
from usd_composer.renderer.optix_interop import (
    OptixGLBridge,
    get_optix_module_path,
    is_optix_interop_available,
)
from usd_composer.renderer.textures import TextureManager, _TEX_DECODE_POOL

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None


def get_cuda_mem_info() -> Tuple[int, int]:
    """Returns (free_bytes, total_bytes) from CUDA cudaMemGetInfo, or (0, 0) if unavailable."""
    if _NATIVE is not None and hasattr(_NATIVE, "get_cuda_mem_info"):
        try:
            free_b, total_b = _NATIVE.get_cuda_mem_info()
            return int(free_b or 0), int(total_b or 0)
        except Exception as _exc:
            _LOGGER.debug("get_cuda_mem_info failed: %s", _exc)
    return (0, 0)


def _count_unique_scene_textures(batches: Sequence[Any], purposes: Optional[set] = None) -> int:
    uniq = set()
    for b in batches:
        if purposes is not None:
            p = getattr(b, "purpose", "default")
            if p == "proxy" or p not in purposes:
                continue
        umap = getattr(b, "udim_tiles", None) or {}
        p3d = getattr(getattr(b, "material_ir", None), "proc3d_spec", None) or {}
        for attr in ("diffuse_tex_path", "normal_tex_path", "roughness_tex_path", "opacity_tex_path", "metallic_tex_path", "emission_tex_path"):
            raw = getattr(b, attr, None)
            if not raw:
                continue
            np_p = os.path.normpath(os.path.abspath(str(raw)))
            tmap = umap.get(np_p) or umap.get(str(raw))
            if tmap:
                for tp in tmap.values():
                    if tp:
                        uniq.add(os.path.normpath(os.path.abspath(str(tp))))
            else:
                uniq.add(np_p)
        for tk in ("filex", "filey", "filez"):
            tr = p3d.get(tk)
            if tr:
                uniq.add(os.path.normpath(os.path.abspath(str(tr))))
    return len(uniq)


def estimate_rtx_vram_requirement(
    gl_renderer: Any,
    batches: Optional[Sequence[Any]] = None,
    purposes: Optional[set] = None,
    force_guard: bool = False,
    optix_engine: Optional[Any] = None,
    viewport_size: Optional[Tuple[int, int]] = None,
    enable_restir: Optional[bool] = None,
    denoiser_mode: str = "auto",
) -> Dict[str, Any]:
    """Estimates full-res OptiX GAS + BCn mipmapped CUDA texture + screen AOV/OIDN VRAM need vs effective free VRAM."""
    free_b, total_b = get_cuda_mem_info()
    if batches is None:
        batches = getattr(gl_renderer, "batches", ()) or ()
    if purposes is None:
        purposes = (set(getattr(gl_renderer, "active_purposes", {"default", "render"})) - {"proxy"}) | {"default", "render"}

    reclaimable_rtx_bytes = 0
    if optix_engine is not None and hasattr(optix_engine, "get_vram_usage"):
        try:
            reclaimable_rtx_bytes = int((optix_engine.get_vram_usage() or {}).get("total_bytes", 0) or 0)
        except Exception:
            reclaimable_rtx_bytes = 0

    res_mode = str(
        getattr(gl_renderer, "vram_residency_mode", None)
        or getattr(TextureManager, "VRAM_RESIDENCY_MODE", "exclusive")
        or "exclusive"
    ).strip().lower()
    reclaimable_gl_bytes = 0
    if res_mode == "exclusive":
        try:
            reclaimable_gl_bytes = int(TextureManager.get_array_cache_vram_bytes() or 0)
        except Exception:
            reclaimable_gl_bytes = 0

    effective_free_b = (int(free_b) + reclaimable_rtx_bytes + reclaimable_gl_bytes) if free_b > 0 else 0

    dstats = getattr(gl_renderer, "last_dedup_stats", None) or {}
    unique_orig_tris = int(dstats.get("unique_orig_tris", 0) or 0)
    if unique_orig_tris <= 0:
        seen_gk = set()
        for b in batches:
            if getattr(b, "purpose", "default") not in purposes:
                continue
            verts = getattr(b, "vertices", None)
            if verts is None or len(verts) < 3:
                continue
            gk = getattr(b, "geom_key", None) or id(verts)
            if gk not in seen_gk:
                seen_gk.add(gk)
                unique_orig_tris += len(verts) // 3

    if viewport_size is not None and len(viewport_size) >= 2:
        vp_w = max(8, int(viewport_size[0]))
        vp_h = max(8, int(viewport_size[1]))
    else:
        last_vp = getattr(gl_renderer, "_last_vp_size", None)
        if last_vp is not None and len(last_vp) >= 2:
            vp_w = max(8, int(last_vp[0]))
            vp_h = max(8, int(last_vp[1]))
        else:
            vp_w, vp_h = 1920, 1080

    if enable_restir is None:
        restir_on = bool(getattr(gl_renderer, "_last_enable_restir", True))
    else:
        restir_on = bool(enable_restir)
    if denoiser_mode == "auto":
        d_mode = str(getattr(gl_renderer, "_last_denoiser_mode", "auto") or "auto").strip().lower()
    else:
        d_mode = str(denoiser_mode or "auto").strip().lower()
    px_count = int(vp_w) * int(vp_h)
    # Exact Phase-2 per-pixel VRAM budget:
    # Linear AOVs (color16 + gbuf16 + alb16 + mot8 + prev_nd8 = 64 B)
    # + SVGF (hist8*2 + ping8*2 + mom8*2 + out8 = 56 B)
    # + GL PT FBOs (accum16 + gbuf16 + alb16 + denoise8 = 56 B)
    # + ReSTIR (di48*3 + gi48*3 + surf64 + demod8 + spec8 = 368 B if enabled)
    per_px_bytes = 64 + 56 + 56 + (368 if restir_on else 0)
    aov_bytes = px_count * per_px_bytes

    pref_cap = int(getattr(TextureManager, "VIEWPORT_MAX_DIM", 2048) or 2048)
    pref_cap = max(256, min(4096, pref_cap))

    unique_tex_count = _count_unique_scene_textures(batches, purposes)
    tri_bytes = int(unique_orig_tris) * 280
    count_cap = 512 if unique_tex_count > 600 else (1024 if unique_tex_count > 200 else 4096)
    tex_cap_est = min(pref_cap, count_cap)
    # BC4=0.5 B/px, BC5/BC7=1.0 B/px; with full mip chain (~1.34x) conservative ~1.34 B/px
    tex_bytes = int(float(unique_tex_count) * float(tex_cap_est) * float(tex_cap_est) * 1.34)
    est_bytes = tri_bytes + tex_bytes + aov_bytes

    recommended_rtx_scale_cap = 1.0
    # Only enforce downscale when VRAM headroom is genuinely tight (keep normal 1080p/1440p native crisp)
    tight_headroom = (effective_free_b > 0 and (effective_free_b - est_bytes) < 1_600 * 1024 * 1024)
    tight_live_free = (free_b > 0 and reclaimable_rtx_bytes == 0 and free_b < 2_200 * 1024 * 1024)
    gpu_is_8gb_class = (total_b <= 0 or total_b <= 9_500 * 1024 * 1024)
    extreme_4k_restir = (
        restir_on
        and px_count > 5_000_000
        and gpu_is_8gb_class
        and (effective_free_b > 0 and (effective_free_b - est_bytes) < 2_200 * 1024 * 1024)
    )
    if restir_on and (extreme_4k_restir or ((tight_headroom or tight_live_free) and px_count >= 900_000)):
        target_cap = 0.75 if (px_count > 3_500_000 or (effective_free_b > 0 and (effective_free_b - est_bytes) < 1_200 * 1024 * 1024)) else 0.80
        recommended_rtx_scale_cap = float(target_cap)
        est_bytes = tri_bytes + tex_bytes + int(float(aov_bytes) * (recommended_rtx_scale_cap * recommended_rtx_scale_cap))
    if effective_free_b > 0:
        headroom = int(effective_free_b) - int(est_bytes)
        if est_bytes > int(float(effective_free_b) * 0.85) or headroom < 700 * 1024 * 1024:
            for cand_scale in (0.75, 0.5):
                if cand_scale > recommended_rtx_scale_cap:
                    continue
                scaled_aov = int(float(aov_bytes) * (cand_scale * cand_scale))
                scaled_est = tri_bytes + tex_bytes + scaled_aov
                if scaled_est <= int(float(effective_free_b) * 0.78) and (effective_free_b - scaled_est) >= 700 * 1024 * 1024:
                    recommended_rtx_scale_cap = float(cand_scale)
                    est_bytes = scaled_est
                    break
            else:
                recommended_rtx_scale_cap = min(recommended_rtx_scale_cap, 0.5)
                est_bytes = tri_bytes + tex_bytes + int(float(aov_bytes) * (recommended_rtx_scale_cap * recommended_rtx_scale_cap))

    eff_px = int(round(float(px_count) * (recommended_rtx_scale_cap * recommended_rtx_scale_cap)))
    oidn_est_bytes = (eff_px * 340 + 700 * 1024 * 1024) if d_mode in ("auto", "oidn") else 0
    oidn_cuda_safe = bool(
        effective_free_b == 0
        or (effective_free_b - est_bytes) >= (oidn_est_bytes + 450 * 1024 * 1024)
    )

    over_tri_limit = unique_orig_tris > 25_000_000
    over_vram_limit = bool(effective_free_b > 0 and est_bytes > int(float(effective_free_b) * 0.75))
    guard = bool(force_guard or over_tri_limit or over_vram_limit or (recommended_rtx_scale_cap < 1.0))

    reasons = []
    if force_guard:
        reasons.append("forced")
    if over_tri_limit:
        reasons.append(f"{unique_orig_tris / 1_000_000.0:.1f}M unique tris > 25M limit")
    if over_vram_limit or recommended_rtx_scale_cap < 1.0:
        reasons.append(
            f"est {est_bytes / (1024.0 ** 3):.2f} GB ({vp_w}x{vp_h}, scale={recommended_rtx_scale_cap:.2f}x) vs {effective_free_b / (1024.0 ** 3):.2f} GB effective free VRAM"
        )

    if guard:
        tex_cap = min(pref_cap, 512 if unique_tex_count > 200 else 1024)
    else:
        tex_cap = min(pref_cap, count_cap)

    if effective_free_b > 0 and unique_tex_count > 0:
        lod_tris_est = int(dstats.get("lod_total_tris", 0) or unique_orig_tris) if guard else unique_orig_tris
        eff_aov_scaled = int(float(aov_bytes) * (recommended_rtx_scale_cap * recommended_rtx_scale_cap))
        avail_tex = max(0, int(effective_free_b) - int(lod_tris_est) * 200 - eff_aov_scaled)
        while tex_cap > 256 and int(float(unique_tex_count) * float(tex_cap) * float(tex_cap) * 1.34) > int(avail_tex * 0.75):
            tex_cap //= 2
        if int(unique_tex_count) > 2500 and effective_free_b < 5_500_000_000:
            tex_cap = min(tex_cap, 256)
    if effective_free_b > 0 and effective_free_b < 512 * 1024 * 1024:
        tex_cap = min(tex_cap, 256)
    if tex_cap != tex_cap_est:
        tex_bytes = int(float(unique_tex_count) * float(tex_cap) * float(tex_cap) * 1.34)
        eff_aov_scaled = int(float(aov_bytes) * (recommended_rtx_scale_cap * recommended_rtx_scale_cap))
        est_bytes = tri_bytes + tex_bytes + eff_aov_scaled

    return {
        "guard": guard,
        "free_bytes": int(free_b),
        "effective_free_bytes": int(effective_free_b),
        "total_bytes": int(total_b),
        "est_bytes": int(est_bytes),
        "aov_bytes": int(aov_bytes),
        "oidn_est_bytes": int(oidn_est_bytes),
        "recommended_rtx_scale_cap": float(recommended_rtx_scale_cap),
        "oidn_cuda_safe": bool(oidn_cuda_safe),
        "unique_orig_tris": int(unique_orig_tris),
        "unique_tex_count": int(unique_tex_count),
        "tex_res_cap": int(tex_cap),
        "reason": "; ".join(reasons),
    }


_ACTIVE_OPTIX_ENGINES: "weakref.WeakSet[OptixPathTracerEngine]" = weakref.WeakSet()


def _cleanup_all_optix_engines():
    for eng in list(_ACTIVE_OPTIX_ENGINES):
        try:
            eng.cleanup()
        except Exception as _exc:
            _LOGGER.debug("OptiX atexit cleanup error: %s", _exc)


atexit.register(_cleanup_all_optix_engines)


class OptixPathTracerEngine:
    """Hardware-accelerated OptiX GAS/IAS path tracer driving GPUPathTracer AOV/display textures."""

    def __init__(self):
        self._bridge = OptixGLBridge()
        _ACTIVE_OPTIX_ENGINES.add(self)
        self._scene_mgr: Optional[Any] = None
        self._initialized: bool = False
        self._failed: bool = False
        self._last_error: str = ""

        self._proto_records: Dict[Any, Dict[str, Any]] = {}
        self._next_proto_id: int = 1
        self._last_inst_sig: Optional[tuple] = None

        self._diff_paths: List[str] = []
        self._norm_paths: List[str] = []
        self._rough_paths: List[str] = []
        self._opacity_paths: List[str] = []
        self._tile_norm_offset: int = 0
        self._tile_rough_offset: int = 0
        self._tile_opacity_offset: int = 0
        self._native_tile_table_sig: Optional[tuple] = None
        self._has_native_tiles: bool = False
        self._mdl_handles_sig: Optional[tuple] = None
        self._mdl_handle_to_slot: Dict[str, int] = {}
        self._mdl_pending_textures: List[dict] = []
        self._mdl_live_param_cache: Dict[str, Dict[str, Any]] = {}
        self._mdl_arg_param_sets: Dict[str, set] = {}
        self._native_path_to_tile_idx: Dict[str, int] = {}
        self._native_tile_keys: List[str] = []
        self._native_lut_arr: Optional[np.ndarray] = None

        self.num_tris: int = 0
        self.num_protos: int = 0
        self.gpu_refit_count: int = 0
        self.bvh_rebuilds: int = 0
        self.last_arg_block_update_ms: float = 0.0
        self.ser_flags: int = 0
        self.vram_guard_active: bool = False
        self.vram_guard_reason: str = ""
        self.vram_guard_free_bytes: int = 0
        self.vram_guard_total_bytes: int = 0
        self.vram_guard_est_bytes: int = 0
        self.recommended_rtx_scale_cap: float = 1.0
        self.oidn_cuda_safe: bool = True
        self.tex_res_cap: int = 4096
        self.last_mdl_ptx_cache_hit: bool = False
        self._prev_view_proj: Optional[np.ndarray] = None
        self._prev_inv_view: Optional[np.ndarray] = None
        self._prev_inv_proj: Optional[np.ndarray] = None
        self._prev_eye_pos: Optional[Tuple[float, float, float]] = None
        self._prev_wh: Tuple[int, int] = (0, 0)
        self._svgf_wh: Tuple[int, int] = (0, 0)
        self._restir_frame_index: int = 0

    @property
    def is_available(self) -> bool:
        return bool(not self._failed and is_optix_interop_available())

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def mdl_pipeline_build_count(self) -> int:
        if self._scene_mgr is None:
            return 0
        return int(getattr(self._scene_mgr, "mdl_pipeline_build_count", 0))

    def ensure_initialized(self) -> bool:
        if self._initialized and self._scene_mgr is not None and self._bridge.is_initialized:
            return True
        if self._failed or not is_optix_interop_available() or _NATIVE is None:
            return False
        try:
            info = self._bridge.ensure_initialized(debug_validation=False)
            drv_ver = int((info or {}).get("cuda_driver_version", 0))
            pt_mod_path = get_optix_module_path("optix_rt", prefer_ptx=(drv_ver < 13050))
            vbo_mod_path = os.path.join(os.path.dirname(__file__), "vbo_sync.fatbin")
            if not os.path.isfile(vbo_mod_path):
                vbo_mod_path = os.path.join(os.path.dirname(__file__), "vbo_sync.ptx")
            if not os.path.isfile(pt_mod_path):
                raise FileNotFoundError(f"OptiX PT module not found: {pt_mod_path}")
            self._scene_mgr = _NATIVE.OptixSceneManager()
            self._scene_mgr.init(self._bridge._session, pt_mod_path, vbo_mod_path)
            self.ser_flags = int(self._scene_mgr.ser_flags())
            self._initialized = True
            return True
        except Exception as e:
            self._last_error = str(e)
            self._failed = True
            self.cleanup()
            return False

    def cleanup(self):
        if self._scene_mgr is not None:
            try:
                self._scene_mgr.cleanup()
            except Exception as _exc:
                _LOGGER.debug("OptixSceneManager cleanup error: %s", _exc)
            self._scene_mgr = None
        self._bridge.cleanup()
        self._proto_records.clear()
        self._last_inst_sig = None
        self._native_tile_table_sig = None
        self._has_native_tiles = False
        self._mdl_handles_sig = None
        self._mdl_handle_to_slot = {}
        self._mdl_pending_textures = []
        self._mdl_live_param_cache = {}
        self._mdl_arg_param_sets = {}
        self._native_path_to_tile_idx = {}
        self._native_tile_keys = []
        self._native_lut_arr = None
        self._prev_view_proj = None
        self._prev_eye_pos = None
        self._prev_wh = (0, 0)
        self._svgf_wh = (0, 0)
        self._restir_frame_index = 0
        self._initialized = False
        self._mdl_needs_tex_finalize = False

    def get_vram_usage(self) -> Dict[str, int]:
        if self._scene_mgr is not None and hasattr(self._scene_mgr, "get_vram_usage"):
            try:
                return dict(self._scene_mgr.get_vram_usage())
            except Exception as _exc:
                _LOGGER.debug("OptixSceneManager.get_vram_usage failed: %s", _exc)
        return {
            "protos_bytes": 0,
            "tiles_bytes": 0,
            "mdl_bytes": 0,
            "ias_bytes": 0,
            "oidn_bytes": 0,
            "aov_bytes": 0,
            "total_bytes": 0,
        }

    def release_scene_vram(self):
        if self._scene_mgr is not None and hasattr(self._scene_mgr, "release_scene_vram"):
            try:
                self._scene_mgr.release_scene_vram()
            except Exception as _exc:
                _LOGGER.debug("OptixSceneManager.release_scene_vram error: %s", _exc)
        if self._bridge is not None and hasattr(self._bridge, "release_transient_buffers"):
            self._bridge.release_transient_buffers()
        self._proto_records.clear()
        self._last_inst_sig = None
        self._native_tile_table_sig = None
        self._has_native_tiles = False
        self._mdl_handles_sig = None
        self._mdl_handle_to_slot = {}
        self._mdl_pending_textures = []
        self._mdl_live_param_cache = {}
        self._mdl_arg_param_sets = {}
        self._native_path_to_tile_idx = {}
        self._native_tile_keys = []
        self._native_lut_arr = None
        self._prev_view_proj = None
        self._prev_eye_pos = None
        self._prev_wh = (0, 0)
        self._svgf_wh = (0, 0)
        self._restir_frame_index = 0
        self._mdl_needs_tex_finalize = False
        self.num_tris = 0
        self.num_protos = 0

    def _pack_batch_attributes(
        self,
        batch: Any,
        d_slot: int,
        n_slot: int,
        r_slot: int,
        op_slot: int,
        flat_builder_cls: Any,
        m_slot: int = -1,
        em_slot: int = -1,
        tri_slots: Tuple[int, int, int] = (-1, -1, -1),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        v_np = np.ascontiguousarray(batch.vertices, dtype=np.float32)
        n_v = len(v_np)
        n_tris = n_v // 3

        n_src = getattr(batch, "smooth_normals", None)
        if n_src is None or len(n_src) != n_v:
            n_src = getattr(batch, "flat_normals", None)
        if n_src is not None and len(n_src) == n_v:
            n_np = np.ascontiguousarray(n_src, dtype=np.float32)
        else:
            n_np = flat_builder_cls._compute_flat_normals(v_np)

        uv_src = getattr(batch, "uvs", None)
        if uv_src is not None and len(uv_src) == n_v:
            uv_np = np.ascontiguousarray(uv_src, dtype=np.float32)
        else:
            uv_np = np.zeros((n_v, 2), dtype=np.float32)

        t_src = getattr(batch, "tangents", None)
        if t_src is not None and len(t_src) == n_v:
            t_np = np.ascontiguousarray(t_src, dtype=np.float32)
        else:
            t_np = flat_builder_cls._compute_tri_tangents(v_np, uv_np)

        h_src = getattr(batch, "tangent_signs", None)
        if h_src is not None and len(h_src) == n_v:
            h_np = np.asarray(h_src, dtype=np.float32).reshape(-1)
        else:
            h_np = np.ones((n_v,), dtype=np.float32)

        v4 = np.empty((n_v, 4), dtype=np.float32)
        v4[:, :3] = v_np
        v4[:, 3] = uv_np[:, 0]

        n4 = np.empty((n_v, 4), dtype=np.float32)
        n4[:, :3] = n_np
        n4[:, 3] = uv_np[:, 1]

        t4 = np.empty((n_v, 4), dtype=np.float32)
        t4[:, :3] = t_np
        t4[:, 3] = h_np

        mats14 = np.ascontiguousarray(
            CompiledMaterialIR.from_batch(batch).to_mat20(
                d_slot, n_slot, r_slot, op_slot, m_slot, em_slot, tri_slots=tri_slots
            ),
            dtype=np.float32,
        )
        uv1_src = getattr(batch, "uvs1", None)
        if uv1_src is not None and len(uv1_src) == n_v:
            uv1_np = np.ascontiguousarray(uv1_src, dtype=np.float32).reshape(n_v, 2)
        else:
            uv1_np = None
        return v4, n4, t4, mats14, n_tris, uv1_np

    @staticmethod
    def _decode_native_tile_uint8(
        file_path: str,
        is_scalar: bool,
        max_dim: int = 4096,
    ) -> Optional[np.ndarray]:
        """Decodes an image into vertically-flipped (H, W) uint8 R8 or (H, W, 4) uint8 RGBA8 up to max_dim."""
        if not file_path or not os.path.exists(file_path):
            return None
        norm_p = os.path.normpath(os.path.abspath(file_path))
        arr = None
        if arr is None:
            try:
                import OpenImageIO as oiio
                inp = oiio.ImageInput.open(norm_p)
                if inp:
                    spec = inp.spec()
                    w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                    raw = inp.read_image("uint8")
                    inp.close()
                    if raw is not None and w > 0 and h > 0:
                        raw = np.flipud(np.asarray(raw, dtype=np.uint8))
                        if is_scalar:
                            arr = raw[:, :, 0] if raw.ndim == 3 else raw
                        else:
                            if raw.ndim == 2 or nch == 1:
                                g = raw[:, :, 0] if raw.ndim == 3 else raw
                                arr = np.dstack([g, g, g, np.full((h, w), 255, dtype=np.uint8)])
                            elif nch == 3:
                                arr = np.dstack([raw[:, :, :3], np.full((h, w, 1), 255, dtype=np.uint8)])
                            else:
                                arr = raw[:, :, :4]
            except Exception:
                arr = None

        if arr is None:
            try:
                from PIL import Image
                mode = "L" if is_scalar else "RGBA"
                img = Image.open(norm_p).convert(mode).transpose(Image.FLIP_TOP_BOTTOM)
                arr = np.asarray(img, dtype=np.uint8)
            except Exception:
                return None

        h, w = arr.shape[:2]
        if max(w, h) > max_dim:
            scale = float(max_dim) / float(max(w, h))
            tw = max(1, int(round(w * scale)))
            th = max(1, int(round(h * scale)))
            if is_scalar:
                arr = TextureManager._resize_gray_lanczos(arr, tw, th)
            else:
                arr = TextureManager._resize_rgba_lanczos(arr, tw, th)
        return np.ascontiguousarray(arr, dtype=np.uint8)

    @staticmethod
    def _prepare_native_tile_payload(
        file_path: str,
        is_scalar: bool,
        role: str,
        max_dim: int,
        use_dds: bool,
    ) -> Optional[Tuple[str, Any]]:
        """Resolves a sidecar .dds path or decodes uint8 fallback pixels."""
        if not file_path or not os.path.exists(file_path):
            return None
        ext = os.path.splitext(file_path)[1].lower()
        if use_dds and ext not in (".exr", ".hdr", ".pic"):
            dds_p = TextureManager.resolve_or_bake_sidecar_dds(file_path, role=role, is_srgb=False)
            if dds_p:
                return ("dds", dds_p)
        pix = OptixPathTracerEngine._decode_native_tile_uint8(file_path, is_scalar=is_scalar, max_dim=max_dim)
        if pix is not None:
            return ("raw", pix)
        return None

    def _upload_tile_payload_with_fallback(
        self,
        key: str,
        file_path: str,
        is_scalar: bool,
        clamp_edge: bool,
        max_dim: int,
        payload: Optional[Tuple[str, Any]],
    ) -> None:
        if payload is None:
            return
        kind, data = payload
        if kind == "dds" and hasattr(self._scene_mgr, "upload_native_tile_dds"):
            try:
                self._scene_mgr.upload_native_tile_dds(key, str(data), int(max_dim), bool(clamp_edge), False)
                return
            except Exception as _exc:
                _LOGGER.warning("upload_native_tile_dds fallback to uint8 for %s: %s", file_path, _exc)
            pix = self._decode_native_tile_uint8(file_path, is_scalar=is_scalar, max_dim=max_dim)
            if pix is not None:
                self._scene_mgr.upload_native_tile(key, pix, bool(clamp_edge))
            return
        if kind == "raw" and data is not None:
            self._scene_mgr.upload_native_tile(key, data, bool(clamp_edge))

    def _sync_native_textures(
        self,
        slots: TextureSlotTable,
        orm_paths: set,
        udim_tile_paths: set,
        max_dim: int = 4096,
    ) -> None:
        all_specs: List[Tuple[str, bool, bool, str]] = []
        for p in slots.diff_paths:
            np_p = os.path.normpath(os.path.abspath(p)) if p else ""
            all_specs.append((p, False, np_p in udim_tile_paths, "color"))
        norm_off = len(all_specs)
        for p in slots.norm_paths:
            np_p = os.path.normpath(os.path.abspath(p)) if p else ""
            all_specs.append((p, False, np_p in udim_tile_paths, "normal"))
        rough_off = len(all_specs)
        for p in slots.rough_paths:
            np_p = os.path.normpath(os.path.abspath(p)) if p else ""
            is_sc = (np_p not in orm_paths)
            all_specs.append((p, is_sc, np_p in udim_tile_paths, "scalar" if is_sc else "color"))
        op_off = len(all_specs)
        for p in slots.opacity_paths:
            all_specs.append((p, True, True, "scalar"))

        self._tile_norm_offset = norm_off
        self._tile_rough_offset = rough_off
        self._tile_opacity_offset = op_off

        eff_dim = max(128, min(4096, int(max_dim)))
        lut_tuple = tuple(int(x) for x in slots.udim_lut)
        keys: List[str] = []
        for p, is_sc, clamp_e, role in all_specs:
            np_p = os.path.normpath(os.path.abspath(p)) if p else ""
            keys.append(f"{np_p}|{role}|{'r8' if is_sc else 'rgba8'}|{'c' if clamp_e else 'w'}|d{eff_dim}")

        sig = (tuple(keys), lut_tuple)
        if sig == self._native_tile_table_sig:
            return

        use_dds = hasattr(self._scene_mgr, "upload_native_tile_dds")
        missing = [
            (p, is_sc, clamp_e, role, key)
            for (p, is_sc, clamp_e, role), key in zip(all_specs, keys)
            if p and not self._scene_mgr.has_native_tile(key)
        ]
        if len(missing) > 1:
            batch_sz = 128
            for start_i in range(0, len(missing), batch_sz):
                chunk = missing[start_i : start_i + batch_sz]
                decoded_tiles = list(
                    _TEX_DECODE_POOL.map(
                        lambda item: self._prepare_native_tile_payload(
                            item[0], is_scalar=item[1], role=item[3], max_dim=eff_dim, use_dds=use_dds
                        ),
                        chunk,
                    )
                )
                for (p, is_sc, clamp_e, _, key), payload in zip(chunk, decoded_tiles):
                    self._upload_tile_payload_with_fallback(key, p, is_sc, clamp_e, eff_dim, payload)
                fb_now, _ = get_cuda_mem_info()
                if fb_now > 0 and fb_now < 256 * 1024 * 1024 and eff_dim > 128:
                    eff_dim = 128
        elif len(missing) == 1:
            p, is_sc, clamp_e, role, key = missing[0]
            payload = self._prepare_native_tile_payload(p, is_scalar=is_sc, role=role, max_dim=eff_dim, use_dds=use_dds)
            self._upload_tile_payload_with_fallback(key, p, is_sc, clamp_e, eff_dim, payload)

        self._native_path_to_tile_idx = {}
        for idx, ((p, is_sc, _, _), _) in enumerate(zip(all_specs, keys)):
            if p and not is_sc:
                self._native_path_to_tile_idx[os.path.normpath(os.path.abspath(p))] = idx
        self._native_tile_keys = list(keys)
        self._native_lut_arr = np.ascontiguousarray(lut_tuple, dtype=np.int32)
        self._scene_mgr.set_native_texture_table(self._native_tile_keys, self._native_lut_arr)
        self._native_tile_table_sig = sig
        self._has_native_tiles = len(keys) > 0

    def _prepare_mdl_handles(self, batches: Sequence[Any], purposes: set) -> bool:
        """Compiles custom MDL handles into OptiX Direct Callables before prototype upload."""
        handles: List[str] = []
        seen = set()
        for batch in batches:
            if getattr(batch, "purpose", "render") not in purposes:
                continue
            mir = getattr(batch, "material_ir", None)
            h = str(getattr(mir, "mdl_compiled_handle", "") or getattr(batch, "mdl_compiled_handle", "") or "")
            if h and h not in seen:
                seen.add(h)
                handles.append(h)
        hsig = tuple(handles)
        if hsig == self._mdl_handles_sig:
            return False
        if not handles:
            if hasattr(self._scene_mgr, "clear_mdl_materials"):
                self._scene_mgr.clear_mdl_materials()
            self._mdl_handle_to_slot = {}
            self._mdl_pending_textures = []
            self._mdl_handles_sig = ()
            self._mdl_needs_tex_finalize = False
            return True
        if not hasattr(self._scene_mgr, "prepare_mdl_materials"):
            self._mdl_handle_to_slot = {}
            self._mdl_pending_textures = []
            self._mdl_handles_sig = ()
            self._mdl_needs_tex_finalize = False
            return False
        info = self._scene_mgr.prepare_mdl_materials(handles)
        self.last_mdl_ptx_cache_hit = bool(info.get("ptx_cache_hit", False))
        self._mdl_handle_to_slot = {
            h: int(s) for h, s in zip(handles, info.get("slot_per_handle", []))
        }
        self._mdl_pending_textures = list(info.get("textures", []))
        self._mdl_handles_sig = hsig
        self._mdl_needs_tex_finalize = True
        self._mdl_live_param_cache = {}
        self._mdl_arg_param_sets = {}
        if hasattr(_NATIVE, "mdl_get_arg_block_param_names"):
            for h in handles:
                try:
                    self._mdl_arg_param_sets[h] = set(_NATIVE.mdl_get_arg_block_param_names(h) or ())
                except Exception:
                    self._mdl_arg_param_sets[h] = set()
        for batch in batches:
            if getattr(batch, "purpose", "render") not in purposes:
                continue
            mir = getattr(batch, "material_ir", None)
            h = str(getattr(mir, "mdl_compiled_handle", "") or getattr(batch, "mdl_compiled_handle", "") or "")
            if h and h not in self._mdl_live_param_cache:
                lp = getattr(mir, "mdl_compiled_initial_params", None)
                if not isinstance(lp, dict) or not lp:
                    lp = getattr(mir, "mdl_live_params", None)
                if isinstance(lp, dict):
                    pset = self._mdl_arg_param_sets.get(h)
                    self._mdl_live_param_cache[h] = (
                        {k: v for k, v in lp.items() if k in pset} if pset else dict(lp)
                    )
        return True

    def update_mdl_material_params(self, compiled_handle: str, updates: Dict[str, Any]) -> bool:
        """Updates class-compiled MDL ITarget_argument_block parameters in-place without PTX relink."""
        if (
            not self._initialized
            or self._scene_mgr is None
            or _NATIVE is None
            or not compiled_handle
            or not updates
            or not hasattr(_NATIVE, "mdl_update_material_arguments")
            or not hasattr(self._scene_mgr, "update_mdl_arg_block")
        ):
            return False
        slot = self._mdl_handle_to_slot.get(compiled_handle, -1)
        if slot < 0:
            return False
        t0 = time.perf_counter()
        raw_bytes = _NATIVE.mdl_update_material_arguments(compiled_handle, updates)
        if raw_bytes is None:
            return False
        self._scene_mgr.update_mdl_arg_block(int(slot), raw_bytes)
        self.last_arg_block_update_ms = (time.perf_counter() - t0) * 1000.0
        cached = self._mdl_live_param_cache.setdefault(compiled_handle, {})
        cached.update(updates)
        self._svgf_wh = (0, 0)
        return True

    def _sync_mdl_live_arg_blocks(self, batches: Sequence[Any], purposes: set) -> bool:
        """Applies parameter-only changes for active class-compiled MDL handles without relink."""
        if (
            self._scene_mgr is None
            or _NATIVE is None
            or not hasattr(_NATIVE, "mdl_update_material_arguments")
            or not hasattr(self._scene_mgr, "update_mdl_arg_block")
        ):
            return False
        any_updated = False
        seen = set()
        for batch in batches:
            if getattr(batch, "purpose", "render") not in purposes:
                continue
            mir = getattr(batch, "material_ir", None)
            h = str(getattr(mir, "mdl_compiled_handle", "") or getattr(batch, "mdl_compiled_handle", "") or "")
            if not h or h in seen or h not in self._mdl_handle_to_slot:
                continue
            seen.add(h)
            cur_params = getattr(mir, "mdl_live_params", None)
            if not isinstance(cur_params, dict):
                continue
            pset = self._mdl_arg_param_sets.get(h)
            eff_params = {k: v for k, v in cur_params.items() if k in pset} if pset else cur_params
            prev_params = self._mdl_live_param_cache.get(h, {})
            if eff_params == prev_params:
                continue
            changed = {k: v for k, v in eff_params.items() if prev_params.get(k) != v}
            if changed and self.update_mdl_material_params(h, changed):
                self._mdl_live_param_cache[h] = dict(eff_params)
                any_updated = True
        return any_updated

    def _finalize_mdl_textures(self, max_dim: int = 4096) -> None:
        if not self._mdl_needs_tex_finalize or not hasattr(self._scene_mgr, "finalize_mdl_tex_handler"):
            return
        eff_dim = max(128, min(4096, int(max_dim)))
        use_dds_tile = hasattr(self._scene_mgr, "upload_native_tile_dds")
        use_dds_mdl = hasattr(self._scene_mgr, "set_mdl_texture_dds")
        extra_tiles = False
        keys = list(self._native_tile_keys)

        def _probe_or_prepare_mdl_single(spec: Tuple[str, bool, bool]) -> Optional[Tuple[str, Any]]:
            img_p, is_srgb, allow_dds = spec
            if not img_p:
                return None
            ext = os.path.splitext(img_p)[1].lower()
            if allow_dds and ext not in (".exr", ".hdr", ".pic") and os.path.exists(img_p):
                dds_p = None
                if ext != ".dds" and _NATIVE is not None and hasattr(_NATIVE, "dds_probe_header"):
                    cand = TextureManager.get_sidecar_dds_path(img_p)
                    allowed_dxgi = (98, 99) if is_srgb else (80, 83, 98, 99)
                    if TextureManager.is_dds_fresh_for_cap(cand, img_p, allowed_dxgi=allowed_dxgi) is True:
                        dds_p = cand
                if dds_p is None:
                    dds_p = TextureManager.resolve_or_bake_sidecar_dds(img_p, role="color", is_srgb=is_srgb)
                if dds_p:
                    return ("dds", dds_p)
            rgba = self._decode_native_tile_uint8(img_p, is_scalar=False, max_dim=eff_dim)
            if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4:
                return ("raw", rgba)
            return None

        # Pre-collect unique missing uvtile & single MDL textures and prepare DDS/pixels in parallel
        uvtile_missing_keys: Dict[str, Tuple[str, str]] = {}
        single_items: List[Tuple[int, str, bool]] = []
        single_specs_map: Dict[Tuple[str, bool], Tuple[str, bool, bool]] = {}

        for td in self._mdl_pending_textures:
            t_idx = int(td["index"])
            if int(td.get("shape", 0)) == 4:
                continue
            if td.get("is_uvtile"):
                u_list = td.get("uvtile_u", [])
                v_list = td.get("uvtile_v", [])
                f_list = td.get("uvtile_files", [])
                for u, v, fp in zip(u_list, v_list, f_list):
                    if not fp or not (0 <= u < 10 and 0 <= v < 10):
                        continue
                    np_p = os.path.normpath(os.path.abspath(fp))
                    if np_p in self._native_path_to_tile_idx:
                        continue
                    tkey = f"{np_p}::rgba8::clamp::d{eff_dim}"
                    if tkey not in uvtile_missing_keys and not self._scene_mgr.has_native_tile(tkey):
                        uvtile_missing_keys[tkey] = (np_p, tkey)
            else:
                img_p = str(td.get("image_file") or "")
                if img_p:
                    is_srgb = float(td.get("gamma", 1.0)) > 1.5
                    single_items.append((t_idx, img_p, is_srgb))
                    skey = (img_p, is_srgb)
                    if skey not in single_specs_map:
                        single_specs_map[skey] = (img_p, is_srgb, use_dds_mdl)

        uv_payloads: Dict[str, Optional[Tuple[str, Any]]] = {}
        if uvtile_missing_keys:
            uv_list = list(uvtile_missing_keys.values())
            if len(uv_list) > 1:
                uv_res = list(
                    _TEX_DECODE_POOL.map(
                        lambda item: self._prepare_native_tile_payload(
                            item[0], is_scalar=False, role="color", max_dim=eff_dim, use_dds=use_dds_tile
                        ),
                        uv_list,
                    )
                )
            else:
                uv_res = [
                    self._prepare_native_tile_payload(
                        uv_list[0][0], is_scalar=False, role="color", max_dim=eff_dim, use_dds=use_dds_tile
                    )
                ]
            for (_, tkey), payload in zip(uv_list, uv_res):
                uv_payloads[tkey] = payload

        single_payloads: Dict[Tuple[str, bool], Optional[Tuple[str, Any]]] = {}
        if single_specs_map:
            s_keys = list(single_specs_map.keys())
            s_vals = [single_specs_map[k] for k in s_keys]
            if len(s_vals) > 1:
                s_res = list(_TEX_DECODE_POOL.map(_probe_or_prepare_mdl_single, s_vals))
            else:
                s_res = [_probe_or_prepare_mdl_single(s_vals[0])]
            for k, payload in zip(s_keys, s_res):
                single_payloads[k] = payload

        for td in self._mdl_pending_textures:
            t_idx = int(td["index"])
            if int(td.get("shape", 0)) == 4:
                # Texture_shape_bsdf_data (3D LUT) is already uploaded directly in C++.
                continue
            if td.get("is_uvtile"):
                lut_100 = [-1] * 100
                u_list = td.get("uvtile_u", [])
                v_list = td.get("uvtile_v", [])
                f_list = td.get("uvtile_files", [])
                for u, v, fp in zip(u_list, v_list, f_list):
                    if not fp or not (0 <= u < 10 and 0 <= v < 10):
                        continue
                    np_p = os.path.normpath(os.path.abspath(fp))
                    slot_i = self._native_path_to_tile_idx.get(np_p)
                    if slot_i is None:
                        tkey = f"{np_p}::rgba8::clamp::d{eff_dim}"
                        if not self._scene_mgr.has_native_tile(tkey):
                            payload = uv_payloads.get(tkey)
                            if payload is None:
                                continue
                            self._upload_tile_payload_with_fallback(tkey, np_p, False, True, eff_dim, payload)
                        slot_i = len(keys)
                        keys.append(tkey)
                        self._native_path_to_tile_idx[np_p] = slot_i
                        extra_tiles = True
                    lut_100[int(v) * 10 + int(u)] = int(slot_i)
                self._scene_mgr.set_mdl_texture_udim(t_idx, lut_100)
            else:
                img_p = str(td.get("image_file") or "")
                if img_p:
                    is_srgb = float(td.get("gamma", 1.0)) > 1.5
                    payload = single_payloads.get((img_p, is_srgb))
                    uploaded_dds = False
                    if payload is not None and payload[0] == "dds" and use_dds_mdl:
                        try:
                            self._scene_mgr.set_mdl_texture_dds(t_idx, str(payload[1]), eff_dim, is_srgb)
                            uploaded_dds = True
                        except Exception:
                            uploaded_dds = False
                    if not uploaded_dds:
                        rgba = payload[1] if (payload is not None and payload[0] == "raw") else None
                        if rgba is None:
                            rgba = self._decode_native_tile_uint8(img_p, is_scalar=False, max_dim=eff_dim)
                        if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4:
                            self._scene_mgr.set_mdl_texture_single(t_idx, rgba, is_srgb)
        if extra_tiles:
            lut_arr = self._native_lut_arr if self._native_lut_arr is not None else np.zeros((0,), dtype=np.int32)
            self._scene_mgr.set_native_texture_table(keys, lut_arr)
            self._native_tile_keys = keys
            self._has_native_tiles = len(keys) > 0
        self._scene_mgr.finalize_mdl_tex_handler()
        self._mdl_pending_textures = []
        self._mdl_needs_tex_finalize = False

    def sync_scene(
        self,
        gl_renderer: Any,
        batches: Sequence[Any],
        purposes: set,
        flat_builder_cls: Any,
    ) -> Tuple[bool, bool]:
        """Syncs prototypes (GAS + COMPACT/UPDATE refit) and instances (IAS).

        Returns (ok, any_geometry_or_xform_changed).
        """
        if not self.ensure_initialized():
            return False, False

        vinfo = estimate_rtx_vram_requirement(
            gl_renderer,
            batches=batches,
            purposes=purposes,
            force_guard=bool(getattr(gl_renderer, "rtx_force_vram_guard", False)),
            optix_engine=self,
        )
        self.vram_guard_active = bool(vinfo["guard"])
        self.vram_guard_reason = str(vinfo["reason"] or "")
        self.vram_guard_free_bytes = int(vinfo["free_bytes"])
        self.vram_guard_total_bytes = int(vinfo["total_bytes"])
        self.vram_guard_est_bytes = int(vinfo["est_bytes"])
        self.recommended_rtx_scale_cap = float(vinfo.get("recommended_rtx_scale_cap", 1.0))
        self.oidn_cuda_safe = bool(vinfo.get("oidn_cuda_safe", True))
        self.tex_res_cap = int(vinfo["tex_res_cap"])
        if gl_renderer is not None:
            try:
                gl_renderer.rtx_vram_guard_active = self.vram_guard_active
                gl_renderer.rtx_vram_guard_reason = self.vram_guard_reason
            except Exception as _exc:
                _LOGGER.debug("Failed syncing rtx_vram_guard state onto gl_renderer: %s", _exc)

        slots = TextureSlotTable(2048, 2048, 2048, 1024)
        self._diff_paths = slots.diff_paths
        self._norm_paths = slots.norm_paths
        self._rough_paths = slots.rough_paths
        self._opacity_paths = slots.opacity_paths

        udim_map: Dict[str, Dict[int, str]] = {}
        resolver = getattr(gl_renderer, "_tex_resolver", None)
        if resolver is not None:
            for k, v in (getattr(resolver, "_tex_udim_tiles", None) or {}).items():
                if v:
                    udim_map[os.path.normpath(os.path.abspath(k))] = v
        orm_paths: set = set()
        udim_tile_paths: set = set()
        for batch in batches:
            b_udim = getattr(batch, "udim_tiles", None)
            if isinstance(b_udim, dict):
                for k, v in b_udim.items():
                    if k and v:
                        nk = os.path.normpath(os.path.abspath(k))
                        udim_map[nk] = v
                        for tp in v.values():
                            if tp:
                                udim_tile_paths.add(os.path.normpath(os.path.abspath(tp)))
            if getattr(batch, "enable_orm_texture", False):
                op = getattr(batch, "orm_tex_path", None)
                if op:
                    orm_paths.add(os.path.normpath(os.path.abspath(op)))
        for tile_dict in udim_map.values():
            for tp in tile_dict.values():
                if tp:
                    udim_tile_paths.add(os.path.normpath(os.path.abspath(tp)))

        deforming_paths = set(getattr(gl_renderer, "_deforming_mesh_paths", ()) or ())
        mdl_recompiled = self._prepare_mdl_handles(batches, purposes)
        mdl_arg_updated = self._sync_mdl_live_arg_blocks(batches, purposes)
        used_keys = set()
        any_gas_changed = False
        any_mat_changed = False
        total_unique_tris = 0

        inst_pids: List[np.ndarray] = []
        inst_mats: List[np.ndarray] = []
        inst_sig_parts: List[Any] = []
        seen_mats_by_base: Dict[tuple, List[Any]] = {}

        for batch in batches:
            purpose = getattr(batch, "purpose", "default")
            if purpose == "proxy" or purpose not in purposes:
                continue
            verts = getattr(batch, "vertices", None)
            if verts is None or len(verts) < 3:
                continue

            d_slot, n_slot, r_slot, op_slot, m_slot, em_slot = slots.assign_for_batch_ext(batch, udim_map)
            tri_slots = slots.assign_triplanar_slots(batch, udim_map)
            mat_ir = CompiledMaterialIR.from_batch(batch)
            mdl_mat_slot = self._mdl_handle_to_slot.get(getattr(mat_ir, "mdl_compiled_handle", ""), -1)
            if mdl_mat_slot >= 0:
                mat_sig = ("mdl_slot", mdl_mat_slot, bool(mat_ir.double_sided), bool(mat_ir.alpha_cutout))
            else:
                p3d_s = getattr(mat_ir, "proc3d_spec", None)
                p3d_sig = (
                    tuple(sorted((k, v) for k, v in p3d_s.items())) if isinstance(p3d_s, dict) else None
                )
                mat_sig = mat_ir.signature(d_slot, n_slot, r_slot, op_slot, m_slot, em_slot) + (mdl_mat_slot, tri_slots, p3d_sig)
            p_path = str(getattr(batch, "prim_path", ""))
            cur_deform_gen = int(getattr(batch, "_gpu_deform_gen", 0))
            is_deforming = bool(p_path in deforming_paths or cur_deform_gen > 0)

            if is_deforming:
                key = ("def", p_path, id(batch), len(verts), id(getattr(batch, "uvs1", None)))
            else:
                gk = getattr(batch, "geom_key", None)
                sn = getattr(batch, "smooth_normals", None)
                uv1 = getattr(batch, "uvs1", None)
                sn_sig = (len(sn), round(float(sn[0].sum()), 5), round(float(sn[-1].sum()), 5)) if (sn is not None and len(sn) > 0) else (0,)
                uv1_sig = (len(uv1), round(float(uv1[0].sum()), 5), round(float(uv1[-1].sum()), 5)) if (uv1 is not None and len(uv1) > 0) else (0,)
                if gk:
                    base_key = ("gk", gk, sn_sig, uv1_sig)
                else:
                    proto_id_key = getattr(batch, "proto_key", None)
                    v_sig = (len(verts), round(float(verts[0].sum()), 5), round(float(verts[-1].sum()), 5)) if len(verts) > 0 else (0,)
                    base_key = ("st", proto_id_key or v_sig, v_sig, sn_sig, uv1_sig)
                mats_seen = seen_mats_by_base.setdefault(base_key, [])
                if mat_sig in mats_seen:
                    mat_var_idx = mats_seen.index(mat_sig)
                else:
                    mat_var_idx = len(mats_seen)
                    mats_seen.append(mat_sig)
                key = base_key + (mat_var_idx,)

            rec = self._proto_records.get(key)
            if rec is None:
                v4, n4, t4, mats9, n_tris, uv1_np = self._pack_batch_attributes(
                    batch, d_slot, n_slot, r_slot, op_slot, flat_builder_cls, m_slot, em_slot, tri_slots=tri_slots
                )
                pid = self._next_proto_id
                self._next_proto_id += 1
                self._scene_mgr.upload_prototype(pid, v4, n4, t4, mats9, n_tris, is_deforming, mdl_mat_slot, uv1_np)
                rec = {
                    "proto_id": pid,
                    "num_tris": n_tris,
                    "is_deforming": is_deforming,
                    "mdl_mat_slot": mdl_mat_slot,
                    "mat_sig": mat_sig,
                    "last_deform_gen": cur_deform_gen,
                    "last_verts_ref": verts,
                    "v_tag": (len(verts), float(verts[0].sum()), float(verts[-1].sum())),
                    "prim_paths": {p_path},
                }
                self._proto_records[key] = rec
                self.bvh_rebuilds += 1
                any_gas_changed = True
            else:
                rec.setdefault("prim_paths", set()).add(p_path)
                pid = rec["proto_id"]
                geom_rebuilt_this_proto = False
                if cur_deform_gen != rec["last_deform_gen"]:
                    gbuf = getattr(batch, "gpu_buffers", None)
                    n_tris = rec["num_tris"]
                    if (
                        is_deforming
                        and gbuf is not None
                        and getattr(gbuf, "vbo_pos", 0)
                        and getattr(gbuf, "vbo_smooth_norm", 0)
                        and int(getattr(gbuf, "vertex_count", 0)) == n_tris * 3
                    ):
                        # Zero-copy GL VBO -> CUDA -> hardware OPTIX_BUILD_OPERATION_UPDATE
                        self._scene_mgr.update_deforming_prototype_from_vbos(
                            pid, int(gbuf.vbo_pos), int(gbuf.vbo_smooth_norm)
                        )
                        rec["last_deform_gen"] = cur_deform_gen
                        rec["last_verts_ref"] = verts
                        self.gpu_refit_count += 1
                        any_gas_changed = True
                    else:
                        v4, n4, t4, mats9, n_tris, uv1_np = self._pack_batch_attributes(
                            batch, d_slot, n_slot, r_slot, op_slot, flat_builder_cls, m_slot, em_slot, tri_slots=tri_slots
                        )
                        self._scene_mgr.upload_prototype(pid, v4, n4, t4, mats9, n_tris, is_deforming, mdl_mat_slot, uv1_np)
                        rec["last_deform_gen"] = cur_deform_gen
                        rec["last_verts_ref"] = verts
                        rec["num_tris"] = n_tris
                        rec["mat_sig"] = mat_sig
                        rec["mdl_mat_slot"] = mdl_mat_slot
                        self.bvh_rebuilds += 1
                        any_gas_changed = True
                        geom_rebuilt_this_proto = True
                elif verts is not rec["last_verts_ref"] or (len(verts), float(verts[0].sum()), float(verts[-1].sum())) != rec["v_tag"]:
                    v4, n4, t4, mats9, n_tris, uv1_np = self._pack_batch_attributes(
                        batch, d_slot, n_slot, r_slot, op_slot, flat_builder_cls, m_slot, em_slot, tri_slots=tri_slots
                    )
                    self._scene_mgr.upload_prototype(pid, v4, n4, t4, mats9, n_tris, is_deforming, mdl_mat_slot, uv1_np)
                    rec["last_verts_ref"] = verts
                    rec["v_tag"] = (len(verts), float(verts[0].sum()), float(verts[-1].sum()))
                    rec["num_tris"] = n_tris
                    rec["mat_sig"] = mat_sig
                    rec["mdl_mat_slot"] = mdl_mat_slot
                    self.bvh_rebuilds += 1
                    any_gas_changed = True
                    geom_rebuilt_this_proto = True

                if not geom_rebuilt_this_proto and mat_sig != rec.get("mat_sig"):
                    if hasattr(self._scene_mgr, "update_prototype_materials"):
                        mats20 = np.ascontiguousarray(
                            mat_ir.to_mat20(d_slot, n_slot, r_slot, op_slot, m_slot, em_slot, tri_slots=tri_slots),
                            dtype=np.float32,
                        )
                        self._scene_mgr.update_prototype_materials(pid, mats20, int(rec["num_tris"]), int(mdl_mat_slot))
                        rec["mat_sig"] = mat_sig
                        rec["mdl_mat_slot"] = mdl_mat_slot
                        any_mat_changed = True
                    else:
                        v4, n4, t4, mats9, n_tris, uv1_np = self._pack_batch_attributes(
                            batch, d_slot, n_slot, r_slot, op_slot, flat_builder_cls, m_slot, em_slot, tri_slots=tri_slots
                        )
                        self._scene_mgr.upload_prototype(pid, v4, n4, t4, mats9, n_tris, is_deforming, mdl_mat_slot, uv1_np)
                        rec["mat_sig"] = mat_sig
                        rec["mdl_mat_slot"] = mdl_mat_slot
                        self.bvh_rebuilds += 1
                        any_gas_changed = True

            if key not in used_keys:
                used_keys.add(key)
                total_unique_tris += rec["num_tris"]

            imats = getattr(batch, "instance_matrices", None)
            if imats is not None and len(imats) > 0:
                mats_f32 = np.ascontiguousarray(imats, dtype=np.float32).reshape(-1, 4, 4)
                imat_tag = (len(mats_f32), round(float(mats_f32.sum()), 4), round(float(np.abs(mats_f32).sum()), 4))
            else:
                tm = getattr(batch, "transform_matrix", None)
                if tm is None:
                    tm = getattr(batch, "world_matrix", None)
                mats_f32 = (
                    np.ascontiguousarray(tm, dtype=np.float32).reshape(1, 4, 4)
                    if tm is not None
                    else np.eye(4, dtype=np.float32).reshape(1, 4, 4)
                )
                imat_tag = mats_f32.tobytes()

            n_i = len(mats_f32)
            inst_pids.append(np.full((n_i,), pid, dtype=np.uint64))
            inst_mats.append(mats_f32)
            inst_sig_parts.append((pid, imat_tag))

        # Prune stale prototypes no longer referenced
        stale_keys = [k for k in self._proto_records if k not in used_keys]
        for k in stale_keys:
            rec = self._proto_records.pop(k)
            self._scene_mgr.remove_prototype(rec["proto_id"])
            any_gas_changed = True

        self.num_tris = total_unique_tris
        self.num_protos = len(used_keys)
        self._sync_native_textures(slots, orm_paths, udim_tile_paths, max_dim=self.tex_res_cap)
        if mdl_recompiled or self._mdl_pending_textures:
            self._finalize_mdl_textures(max_dim=self.tex_res_cap)
        if hasattr(self._scene_mgr, "prune_native_textures"):
            self._scene_mgr.prune_native_textures(self._native_tile_keys)

        inst_sig = tuple(inst_sig_parts)
        need_ias = any_gas_changed or (inst_sig != self._last_inst_sig) or (self._scene_mgr.instance_count() == 0 and len(inst_pids) > 0)
        if need_ias:
            if inst_pids:
                pids_arr = np.ascontiguousarray(np.concatenate(inst_pids), dtype=np.uint64)
                mats_arr = np.ascontiguousarray(np.concatenate(inst_mats, axis=0), dtype=np.float32)
            else:
                pids_arr = np.zeros((0,), dtype=np.uint64)
                mats_arr = np.zeros((0, 4, 4), dtype=np.float32)
            self._scene_mgr.update_instances(pids_arr, mats_arr)
            self._last_inst_sig = inst_sig
            return True, True

        return True, bool(mdl_arg_updated or any_mat_changed)

    def render_frame(
        self,
        gl_renderer: Any,
        pt: Any,
        inv_view: np.ndarray,
        inv_proj: np.ndarray,
        eye_pos: Sequence[float],
        rt_w: int,
        rt_h: int,
        spf: int,
        interactive_now: bool,
        write_idx: int,
        eff_lights: Sequence[Any],
        dome_active: bool,
        has_dome_map: int,
        has_dome_cdf: int,
        dome_cs: int,
        dome_tex_id: Optional[int],
        dome_cdf_id: Optional[int],
        reset_temporal: bool = False,
    ) -> int:
        pt_lights = [l for l in eff_lights if not (has_dome_cdf and getattr(l, "is_dome_virtual", False))]
        n_lights = len(pt_lights)
        has_any_scene_light = bool(n_lights > 0 or dome_active)
        is_empty_scene_lights = (
            str(getattr(gl_renderer, "lighting_mode", "Default Lights")) == "Scene Lights"
            and not has_any_scene_light
        )
        lmode_i = 1 if (has_any_scene_light or is_empty_scene_lights) else 0
        bg_rgb = (0.05, 0.05, 0.06) if is_empty_scene_lights else (0.0, 0.0, 0.0)

        d_col = getattr(gl_renderer, "dome_color", (1.0, 1.0, 1.0))
        drot = np.ascontiguousarray(getattr(gl_renderer, "dome_rotation_mat", np.eye(3)), dtype=np.float32).reshape(3, 3)

        lt_map = {"distant": 0, "point": 1, "sphere": 1, "rect": 2, "disk": 3, "cylinder": 4, "spot": 5}
        rect_tex_paths: List[str] = []
        rect_tex_map: Dict[str, int] = {}
        ies_paths: List[str] = []
        for li in range(n_lights):
            lt = pt_lights[li]
            lt_raw = getattr(lt, "light_type", 0)
            lt_int = int(lt_raw) if isinstance(lt_raw, (int, np.integer)) else lt_map.get(str(lt_raw).lower(), 0)
            if lt_int == 2:
                tp = getattr(lt, "texture_file", None)
                if tp and tp not in rect_tex_map:
                    rect_tex_map[tp] = len(rect_tex_paths)
                    rect_tex_paths.append(tp)
            ip = getattr(lt, "ies_file", None)
            if ip:
                ies_paths.append(ip)
        rect_arr_id = int(TextureManager.get_texture_array(rect_tex_paths) or 0) if rect_tex_paths else 0
        if not rect_arr_id:
            rect_tex_map = {}
        ies_lut_id, ies_row_map = TextureManager.get_ies_lut_texture(ies_paths) if ies_paths else (0, {})

        lights_list = []
        for li in range(n_lights):
            lt = pt_lights[li]
            lt_raw = getattr(lt, "light_type", 0)
            lt_int = int(lt_raw) if isinstance(lt_raw, (int, np.integer)) else lt_map.get(str(lt_raw).lower(), 0)
            pos = getattr(lt, "position", (0.0, 0.0, 0.0))
            ldir = getattr(lt, "direction", (0.0, -1.0, 0.0))
            lright = getattr(lt, "right", (1.0, 0.0, 0.0))
            lup = getattr(lt, "up", (0.0, 1.0, 0.0))
            lsize = getattr(lt, "size", (1.0, 1.0))
            lcol = getattr(lt, "color", (1.0, 1.0, 1.0))
            lrad = getattr(lt, "radius", None)
            if lrad is None or (float(lrad) == 0.0 and lt_int in (0, 1, 3, 4) and not getattr(lt, "treat_as_point", False) and not getattr(lt, "treat_as_line", False)):
                lrad = float(lsize[0]) if lt_int in (0, 1, 3, 4) else (max(float(lsize[0]), float(lsize[1])) * 0.5)
            sc3 = getattr(lt, "shadow_color", (0.0, 0.0, 0.0))
            ft3 = getattr(lt, "cone_focus_tint", (0.0, 0.0, 0.0))
            tp = getattr(lt, "texture_file", None)
            ip = getattr(lt, "ies_file", None)
            lights_list.append({
                "type": lt_int,
                "is_dome_virtual": 1 if getattr(lt, "is_dome_virtual", False) else 0,
                "intensity": float(getattr(lt, "intensity", 1.0)),
                "radius": float(lrad),
                "pos": (float(pos[0]), float(pos[1]), float(pos[2])),
                "dir": (float(ldir[0]), float(ldir[1]), float(ldir[2])),
                "right": (float(lright[0]), float(lright[1]), float(lright[2])),
                "up": (float(lup[0]), float(lup[1]), float(lup[2])),
                "color": (float(lcol[0]), float(lcol[1]), float(lcol[2])),
                "size_x": float(lsize[0]),
                "size_y": float(lsize[1]),
                "cone_angle": float(getattr(lt, "cone_angle", 180.0)),
                "cone_softness": float(getattr(lt, "cone_softness", 0.0)),
                "cone_focus": float(getattr(lt, "cone_focus", 0.0)),
                "focus_tint": (float(ft3[0]), float(ft3[1]), float(ft3[2])),
                "cast_shadows": 1 if getattr(lt, "cast_shadows", True) else 0,
                "shadow_color": (float(sc3[0]), float(sc3[1]), float(sc3[2])),
                "diffuse": float(getattr(lt, "diffuse", 1.0)),
                "specular": float(getattr(lt, "specular", 1.0)),
                "rect_tex_slot": float(rect_tex_map[tp]) if (tp and tp in rect_tex_map) else -1.0,
                "ies_slot": float(ies_row_map[ip]) if (ip and ip in ies_row_map) else -1.0,
            })

        state_dict = {
            "width": int(rt_w),
            "height": int(rt_h),
            "sample_count": int(pt.sample_count),
            "spf": int(spf),
            "max_bounces": max(1, int(pt.max_bounces)),
            "adaptive_sampling": 1 if (pt.adaptive_sampling and not interactive_now) else 0,
            "adaptive_min_samples": (
                max(48, int(pt.adaptive_min_samples))
                if (
                    bool(getattr(pt, "rtx_enable_restir", True))
                    and str(getattr(pt, "rtx_denoiser_mode", "auto") or "auto").strip().lower() == "auto"
                )
                else max(4, int(pt.adaptive_min_samples))
            ),
            "adaptive_threshold": max(0.001, float(pt.adaptive_threshold)),
            "firefly_clamp": float(pt.firefly_clamp),
            "frame_seed": float((time.perf_counter() * 100.0) % 1000.0),
            "interactive_mode": 1 if interactive_now else 0,
            "lighting_mode": lmode_i,
            "has_dome_light": 1 if dome_active else 0,
            "has_dome_map": int(has_dome_map),
            "has_dome_cdf": int(has_dome_cdf),
            "dome_colorspace": int(dome_cs),
            "dome_format": int(getattr(gl_renderer, "dome_texture_format", 0) or 0),
            "ies_count": int(len(ies_row_map)),
            "show_dome_bg": 1 if getattr(gl_renderer, "show_dome_background", False) else 0,
            "show_textures": 1 if getattr(gl_renderer, "show_textures", True) else 0,
            "show_meshes": 1 if getattr(gl_renderer, "show_meshes", True) else 0,
            "enable_shadows": 1,
            "enable_diffuse": 1,
            "enable_specular": 1,
            "dome_color": (float(d_col[0]), float(d_col[1]), float(d_col[2])),
            "dome_intensity": float(getattr(gl_renderer, "dome_intensity", 1.0)),
            "bg_color": bg_rgb,
        }

        if self._has_native_tiles:
            diff_arr_id = 0
            norm_arr_id = 0
            rough_arr_id = 0
            op_arr_id = 0
        else:
            diff_arr_id = int(TextureManager.get_texture_array(self._diff_paths) or 0) if self._diff_paths else 0
            norm_arr_id = int(TextureManager.get_texture_array(self._norm_paths) or 0) if self._norm_paths else 0
            rough_arr_id = int(TextureManager.get_texture_array(self._rough_paths) or 0) if self._rough_paths else 0
            op_arr_id = int(TextureManager.get_texture_array(self._opacity_paths, clamp_edge=True) or 0) if self._opacity_paths else 0

        eye_c = np.ascontiguousarray(eye_pos[:3], dtype=np.float32)
        iv_c = np.ascontiguousarray(inv_view, dtype=np.float32).reshape(4, 4)
        ip_c = np.ascontiguousarray(inv_proj, dtype=np.float32).reshape(4, 4)
        cur_proj = np.linalg.inv(ip_c)
        cur_vp = np.ascontiguousarray(np.linalg.inv(iv_c) @ cur_proj, dtype=np.float32)
        state_dict["is_ortho"] = 1 if is_ortho_projection(cur_proj) else 0
        cur_wh = (int(rt_w), int(rt_h))
        has_prev = bool(
            not reset_temporal
            and self._prev_view_proj is not None
            and self._prev_eye_pos is not None
            and self._prev_wh == cur_wh
        )
        state_dict["prev_view_proj"] = self._prev_view_proj if has_prev else cur_vp
        state_dict["prev_inv_view"] = self._prev_inv_view if (has_prev and self._prev_inv_view is not None) else iv_c
        state_dict["prev_inv_proj"] = self._prev_inv_proj if (has_prev and self._prev_inv_proj is not None) else ip_c
        state_dict["prev_eye_pos"] = self._prev_eye_pos if has_prev else (float(eye_c[0]), float(eye_c[1]), float(eye_c[2]))
        state_dict["has_prev_frame"] = 1 if has_prev else 0
        state_dict["enable_restir"] = 1 if getattr(pt, "rtx_enable_restir", True) else 0
        state_dict["restir_frame_index"] = int(self._restir_frame_index)
        state_dict["meters_per_unit"] = max(1e-4, min(100.0, float(getattr(gl_renderer, "stage_meters_per_unit", 1.0))))
        state_dict["tile_norm_offset"] = int(self._tile_norm_offset)
        state_dict["tile_rough_offset"] = int(self._tile_rough_offset)
        state_dict["tile_opacity_offset"] = int(self._tile_opacity_offset)

        active_px = int(self._scene_mgr.render_frame(
            state_dict,
            eye_c,
            iv_c,
            ip_c,
            drot,
            lights_list,
            int(pt._tex_accum[write_idx]),
            int(pt._tex_albedo[write_idx]),
            int(pt._tex_gbuf[0]),
            diff_arr_id,
            norm_arr_id,
            rough_arr_id,
            op_arr_id,
            int(dome_tex_id or 0),
            int(dome_cdf_id or 0),
            int(rect_arr_id or 0),
            int(ies_lut_id or 0),
        ))
        self._prev_view_proj = cur_vp.copy()
        self._prev_inv_view = iv_c.copy()
        self._prev_inv_proj = ip_c.copy()
        self._prev_eye_pos = (float(eye_c[0]), float(eye_c[1]), float(eye_c[2]))
        self._prev_wh = cur_wh
        self._restir_frame_index += 1
        return active_px

    def read_motion_buffer(self, w: int, h: int) -> Optional[np.ndarray]:
        if not self._initialized or self._scene_mgr is None:
            return None
        return self._scene_mgr.read_motion_buffer(int(w), int(h))

    def read_restir_buffers(self, w: int, h: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._initialized or self._scene_mgr is None:
            return None
        return self._scene_mgr.read_restir_buffers(int(w), int(h))

    def run_svgf_to_gl_zero_copy(
        self,
        svgf_gl_tex_id: int,
        w: int,
        h: int,
        use_restir_demod: bool = True,
        reset_history: bool = False,
        sample_count: int = 0,
        interactive_mode: bool = False,
    ) -> bool:
        """Runs CUDA Temporal + Adaptive À-Trous SVGF + Remodulation in VRAM and copies to GL texture."""
        if not self._initialized or self._scene_mgr is None or not svgf_gl_tex_id or w <= 0 or h <= 0:
            return False
        cur_wh = (int(w), int(h))
        has_prev = bool(self._svgf_wh == cur_wh and not reset_history)
        try:
            self._scene_mgr.run_cuda_svgf(
                int(svgf_gl_tex_id),
                int(w),
                int(h),
                has_prev,
                bool(reset_history),
                bool(use_restir_demod),
                int(max(0, int(sample_count))),
                bool(interactive_mode),
            )
            self._svgf_wh = cur_wh
            return True
        except Exception:
            return False

    def read_svgf_buffer(self, w: int, h: int) -> Optional[np.ndarray]:
        if not self._initialized or self._scene_mgr is None:
            return None
        return self._scene_mgr.read_svgf_buffer(int(w), int(h))

    def free_restir_buffers(self) -> None:
        if self._scene_mgr is not None and hasattr(self._scene_mgr, "free_restir_buffers"):
            try:
                self._scene_mgr.free_restir_buffers()
            except Exception as _exc:
                _LOGGER.debug("free_restir_buffers failed: %s", _exc)

    def release_oidn_buffers(self) -> None:
        if self._scene_mgr is not None and hasattr(self._scene_mgr, "release_oidn_buffers"):
            try:
                self._scene_mgr.release_oidn_buffers()
            except Exception as _exc:
                _LOGGER.debug("release_oidn_buffers failed: %s", _exc)

    def denoise_to_gl_zero_copy(self, oidn_denoiser: Any, oidn_tex_id: int, w: int, h: int) -> bool:
        """Runs CUDA OIDN 2.5 directly on VRAM AOVs and copies output into OpenGL texture (0% CPU)."""
        if not self._initialized or self._scene_mgr is None or not oidn_tex_id or w <= 0 or h <= 0:
            return False
        if oidn_denoiser is None or not oidn_denoiser.is_cuda_shared_supported():
            return False
        try:
            p_col, p_alb, p_nrm, p_out = self._scene_mgr.prepare_oidn_aovs(int(w), int(h))
            if not oidn_denoiser.denoise_cuda_shared_sync(p_col, p_alb, p_nrm, p_out, int(w), int(h)):
                return False
            self._scene_mgr.finish_oidn_to_gl(int(oidn_tex_id), int(w), int(h))
            return True
        except Exception:
            return False
