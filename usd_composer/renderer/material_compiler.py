"""Unified MaterialX / OpenPBR / UsdPreviewSurface Shader IR Compiler for OpenGL & RTX/CUDA BSDFs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade

_LOGGER = logging.getLogger(__name__)


@dataclass
class CompiledMaterialIR:
    """Canonical MaterialX / OpenPBR Intermediate Representation shared across OpenGL preview and RTX/OptiX BSDF."""

    shader_model: str = "openpbr"  # "openpbr" | "standard_surface" | "usd_preview_surface" | "display_color"

    # Base Layer
    base_color: Tuple[float, float, float] = (0.20, 0.21, 0.22)
    base_weight: float = 1.0
    base_gamma: float = 1.0
    base_remap: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    diffuse_tex_path: Optional[str] = None

    # Specular / Roughness / Metallic
    roughness: float = 0.5
    metallic: float = 0.0
    ior: float = 1.5
    specular_weight: float = 1.0
    specular_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    rough_remap: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    rough_gamma: float = 1.0
    rough_gamma_encode: bool = False
    rough_is_srgb: bool = False
    roughness_tex_path: Optional[str] = None
    metallic_tex_path: Optional[str] = None

    # Coat Layer (OpenPBR coat_*, StandardSurface coat*, UsdPreviewSurface clearcoat*)
    coat_weight: float = 0.0
    coat_roughness: float = 0.1
    coat_ior: float = 1.5
    coat_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Emission Layer
    emission_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    emission_weight: float = 0.0
    emission_tex_path: Optional[str] = None

    # Transmission & Volume
    transmission: float = 0.0
    transmission_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    transmission_depth: float = 0.0
    thin_walled: bool = False

    # Subsurface Scattering
    subsurface: float = 0.0
    subsurface_color: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    subsurface_radius: Tuple[float, float, float] = (1.0, 0.35, 0.2)
    subsurface_anisotropy: float = 0.0

    # Geometry & Cutout
    opacity: float = 1.0
    alpha_cutout: bool = False
    opacity_tex_path: Optional[str] = None
    normal_scale: float = 1.0
    normal_tex_path: Optional[str] = None
    displacement_tex_path: Optional[str] = None
    double_sided: bool = False

    # MDL Extended Semantics (MDL-3)
    flip_tangent_u: bool = False
    flip_tangent_v: bool = False
    uv_translate: Tuple[float, float] = (0.0, 0.0)
    uv_rotate: float = 0.0
    uv_scale: Tuple[float, float] = (1.0, 1.0)
    diffuse_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    albedo_desaturation: float = 0.0
    albedo_add: float = 0.0
    albedo_brightness: float = 1.0
    roughness_influence: float = 1.0
    metallic_influence: float = 1.0
    enable_orm_texture: bool = False
    orm_tex_path: Optional[str] = None
    detail_normal_tex_path: Optional[str] = None
    detail_bump_factor: float = 0.3
    ao_to_diffuse: float = 0.0
    ao_tex_path: Optional[str] = None
    mdl_source_path: Optional[str] = None
    mdl_subidentifier: str = ""
    mdl_shader_path: Optional[str] = None
    mdl_compiled_handle: Optional[str] = None
    mdl_distilled_target: Optional[str] = None
    mdl_resource_files: Tuple[str, ...] = ()
    mdl_live_params: Dict[str, Any] = field(default_factory=dict)
    mdl_compiled_initial_params: Dict[str, Any] = field(default_factory=dict)
    mtlx_topology_hash: str = ""
    mtlx_module_name: str = ""
    mtlx_xml: str = ""
    mtlx_material_name: str = ""
    mtlx_nodegraph_name: str = ""
    mtlx_shader_node_name: str = ""
    mtlx_param_map: Dict[str, Any] = field(default_factory=dict)
    mtlx_texture_paths: Dict[str, Any] = field(default_factory=dict)
    udim_tiles: Dict[str, Dict[int, str]] = field(default_factory=dict)
    tex_authored_cs: Dict[str, str] = field(default_factory=dict)
    tex_channel_swizzle: Dict[str, int] = field(default_factory=dict)
    proc3d_spec: Optional[Dict[str, Any]] = None
    usd_material_path: str = ""
    compile_error: Optional[str] = None
    gl_fallback_reason: Optional[str] = None
    error_shader_name: Optional[str] = None

    def to_mat9(self, diff_slot: int = -1, norm_slot: int = -1, rough_slot: int = -1, op_slot: int = -1) -> np.ndarray:
        """Packs canonical material IR into the 9-vec4 GPU buffer layout used by Fragment/Compute/OptiX BSDFs."""
        bc = self.base_color or (0.8, 0.8, 0.8)
        eff_bc = (
            float(bc[0]) * float(self.base_weight),
            float(bc[1]) * float(self.base_weight),
            float(bc[2]) * float(self.base_weight),
        )
        rough_g_enc = 1 if self.rough_gamma_encode else 0
        rough_srgb = 2 if self.rough_is_srgb else 0
        rough_gamma_code = max(1, min(65000, int(round(max(float(self.rough_gamma), 0.01) * 100.0))))
        rough_flags = float(rough_g_enc + rough_srgb + (rough_gamma_code * 16))

        thin_w = 1 if self.thin_walled else 0
        dbl_s = 2 if self.double_sided else 0
        cut_f = 4 if self.alpha_cutout else 0
        flip_v_f = 8 if self.flip_tangent_v else 0
        flip_u_f = 16 if self.flip_tangent_u else 0
        orm_f = 32 if self.enable_orm_texture else 0
        mat_flags = float(thin_w + dbl_s + cut_f + flip_v_f + flip_u_f + orm_f)

        t_col = self.transmission_color or (1.0, 1.0, 1.0)
        s_mfp = self.subsurface_radius or (1.0, 0.35, 0.2)
        s_col = self.subsurface_color or bc

        return np.array([
            [eff_bc[0], eff_bc[1], eff_bc[2], float(self.roughness)],
            [float(self.metallic), float(diff_slot), float(norm_slot), float(rough_slot)],
            [float(self.normal_scale), float(self.base_gamma), rough_flags, float(self.opacity)],
            [float(x) for x in self.base_remap[:4]],
            [float(x) for x in self.rough_remap[:4]],
            [float(self.ior), float(self.transmission), float(self.transmission_depth), mat_flags],
            [float(t_col[0]), float(t_col[1]), float(t_col[2]), float(self.subsurface)],
            [float(s_mfp[0]), float(s_mfp[1]), float(s_mfp[2]), float(self.subsurface_anisotropy)],
            [float(s_col[0]), float(s_col[1]), float(s_col[2]), float(op_slot)],
        ], dtype=np.float32)

    def to_mat12(
        self,
        diff_slot: int = -1,
        norm_slot: int = -1,
        rough_slot: int = -1,
        op_slot: int = -1,
        metal_slot: int = -1,
        emission_slot: int = -1,
    ) -> np.ndarray:
        """Packs canonical material IR into 12-vec4 GPU buffer layout (mats9 + Coat/Specular/Emission/MetalSlot)."""
        m9 = self.to_mat9(diff_slot, norm_slot, rough_slot, op_slot)
        m_slot_code = max(0, min(255, int(metal_slot) + 1))
        m9[5, 3] = float(int(round(float(m9[5, 3]))) | (m_slot_code << 8))

        cc = self.coat_color or (1.0, 1.0, 1.0)
        sc = self.specular_color or (1.0, 1.0, 1.0)
        r8 = max(0, min(255, int(round(float(sc[0]) * 255.0))))
        g8 = max(0, min(255, int(round(float(sc[1]) * 255.0))))
        b8 = max(0, min(255, int(round(float(sc[2]) * 255.0))))
        spec_col_packed = float((r8 << 16) | (g8 << 8) | b8)

        ec = self.emission_color or (0.0, 0.0, 0.0)
        ew = max(0.0, float(self.emission_weight))
        extra = np.array([
            [float(cc[0]), float(cc[1]), float(cc[2]), float(self.coat_weight)],
            [float(self.coat_roughness), float(self.coat_ior), float(self.specular_weight), spec_col_packed],
            [float(ec[0]) * ew, float(ec[1]) * ew, float(ec[2]) * ew, float(emission_slot)],
        ], dtype=np.float32)
        return np.vstack([m9, extra])

    def to_mat14(
        self,
        diff_slot: int = -1,
        norm_slot: int = -1,
        rough_slot: int = -1,
        op_slot: int = -1,
        metal_slot: int = -1,
        emission_slot: int = -1,
    ) -> np.ndarray:
        """Packs 14-vec4 OptiX buffer: to_mat12 + row12(metal_slot_f32, uv_tr.xy, uv_rot) + row13(uv_sc.xy, orm_mask, enable_orm)."""
        import os
        m12 = self.to_mat12(diff_slot, norm_slot, rough_slot, op_slot, metal_slot, emission_slot)
        uv_tr = self.uv_translate or (0.0, 0.0)
        uv_sc = self.uv_scale or (1.0, 1.0)
        uv_rot = float(self.uv_rotate or 0.0)
        orm_n = os.path.normpath(self.orm_tex_path) if self.orm_tex_path else ""
        r_is_orm = bool(
            self.enable_orm_texture and orm_n and self.roughness_tex_path
            and os.path.normpath(self.roughness_tex_path) == orm_n
        )
        m_is_orm = bool(
            self.enable_orm_texture and orm_n and self.metallic_tex_path
            and os.path.normpath(self.metallic_tex_path) == orm_n
        )
        orm_mask = (1 if r_is_orm else 0) | (2 if m_is_orm else 0)
        sw = self.tex_channel_swizzle or {}
        for ch_idx, ch_key in enumerate(("roughness", "metallic", "opacity", "diffuse")):
            ch_sw = int(sw.get(ch_key, -1))
            if 0 <= ch_sw <= 3:
                orm_mask |= ((ch_sw + 1) << (2 + ch_idx * 3))
        extra14 = np.array([
            [float(metal_slot), float(uv_tr[0]), float(uv_tr[1]), uv_rot],
            [float(uv_sc[0]), float(uv_sc[1]), float(orm_mask), 1.0 if self.enable_orm_texture else 0.0],
        ], dtype=np.float32)
        return np.vstack([m12, extra14])

    def to_mat20(
        self,
        diff_slot: int = -1,
        norm_slot: int = -1,
        rough_slot: int = -1,
        op_slot: int = -1,
        metal_slot: int = -1,
        emission_slot: int = -1,
        tri_slots: Tuple[int, int, int] = (-1, -1, -1),
    ) -> np.ndarray:
        """Packs 20-vec4 OptiX buffer: to_mat14 + rows 14..19 for native 3D GPU Noise & Triplanar."""
        m14 = self.to_mat14(diff_slot, norm_slot, rough_slot, op_slot, metal_slot, emission_slot)
        p = self.proc3d_spec or {}
        mode = float(int(p.get("mode", 0) or 0))
        mask = float(int(p.get("channel_mask", 0) or 0))
        p3d_swiz = max(0, min(4, int(p.get("channel_swizzle", -1)) + 1))
        flags = float(
            (1 if bool(p.get("clampoutput", True)) else 0)
            | (2 if bool(p.get("worley_solid", False)) else 0)
            | (4 if bool(p.get("is_unified", False)) else 0)
            | (p3d_swiz << 3)
        )
        octs = float(int(p.get("octaves", 3) or 3))
        fq = p.get("freq", (1.0, 1.0, 1.0))
        off = p.get("offset", (0.0, 0.0, 0.0))
        amp = p.get("amplitude", (1.0, 1.0, 1.0))
        extra6 = np.array([
            [mode, mask, flags, octs],
            [float(fq[0]), float(fq[1]), float(fq[2]), float(p.get("jitter", 1.0))],
            [float(off[0]), float(off[1]), float(off[2]), float(p.get("lacunarity", 2.0))],
            [float(amp[0]), float(amp[1]), float(amp[2]), float(p.get("diminish", 0.5))],
            [float(p.get("pivot", 0.0)), float(p.get("outmin", 0.0)), float(p.get("outmax", 1.0)), float(p.get("blend", 1.0))],
            [float(tri_slots[0]), float(tri_slots[1]), float(tri_slots[2]), float(int(p.get("upaxis", 1)))],
        ], dtype=np.float32)
        return np.vstack([m14, extra6])

    def signature(
        self,
        d_slot: int = -1,
        n_slot: int = -1,
        r_slot: int = -1,
        op_slot: int = -1,
        metal_slot: int = -1,
        emission_slot: int = -1,
    ) -> tuple:
        bc = tuple(round(float(x), 4) for x in (self.base_color or (0.8, 0.8, 0.8)))
        return (
            bc,
            round(float(self.base_weight), 4),
            round(float(self.roughness), 4),
            round(float(self.metallic), 4),
            round(float(self.normal_scale), 4),
            round(float(self.base_gamma), 4),
            bool(self.rough_gamma_encode),
            bool(self.rough_is_srgb),
            round(float(self.rough_gamma), 4),
            tuple(round(float(x), 4) for x in self.base_remap),
            tuple(round(float(x), 4) for x in self.rough_remap),
            round(float(self.opacity), 4),
            round(float(self.ior), 4),
            round(float(self.transmission), 4),
            round(float(self.transmission_depth), 4),
            bool(self.thin_walled),
            bool(self.double_sided),
            bool(self.alpha_cutout),
            tuple(round(float(x), 4) for x in self.transmission_color),
            round(float(self.subsurface), 4),
            tuple(round(float(x), 4) for x in self.subsurface_radius),
            round(float(self.subsurface_anisotropy), 4),
            tuple(round(float(x), 4) for x in self.subsurface_color),
            round(float(self.coat_weight), 4),
            round(float(self.coat_roughness), 4),
            round(float(self.coat_ior), 4),
            tuple(round(float(x), 4) for x in (self.coat_color or (1.0, 1.0, 1.0))),
            round(float(self.specular_weight), 4),
            tuple(round(float(x), 4) for x in (self.specular_color or (1.0, 1.0, 1.0))),
            tuple(round(float(x), 4) for x in self.emission_color),
            round(float(self.emission_weight), 4),
            int(d_slot),
            int(n_slot),
            int(r_slot),
            int(op_slot),
            int(metal_slot),
            int(emission_slot),
            bool(self.flip_tangent_v),
            bool(self.flip_tangent_u),
            bool(self.enable_orm_texture),
            tuple(round(float(x), 4) for x in self.uv_translate),
            round(float(self.uv_rotate), 4),
            tuple(round(float(x), 4) for x in self.uv_scale),
            tuple(sorted((str(k), int(v)) for k, v in (self.tex_channel_swizzle or {}).items())),
        )

    @classmethod
    def from_batch(cls, batch: Any) -> "CompiledMaterialIR":
        cached = getattr(batch, "material_ir", None)
        if isinstance(cached, cls):
            return replace(
                cached,
                double_sided=bool(getattr(batch, "double_sided", cached.double_sided)),
                rough_gamma=float(getattr(batch, "rough_gamma", cached.rough_gamma)),
                rough_gamma_encode=bool(getattr(batch, "rough_gamma_encode", cached.rough_gamma_encode)),
                rough_is_srgb=bool(getattr(batch, "rough_is_srgb", cached.rough_is_srgb)),
                base_gamma=float(getattr(batch, "base_gamma", cached.base_gamma)),
                roughness=float(getattr(batch, "roughness", cached.roughness)),
                metallic=float(getattr(batch, "metallic", cached.metallic)),
                opacity=float(getattr(batch, "opacity", cached.opacity)),
                ior=float(getattr(batch, "ior", cached.ior)),
                transmission=float(getattr(batch, "transmission", cached.transmission)),
                subsurface=float(getattr(batch, "subsurface", cached.subsurface)),
                coat_weight=float(getattr(batch, "coat_weight", cached.coat_weight)),
                coat_roughness=float(getattr(batch, "coat_roughness", cached.coat_roughness)),
                coat_ior=float(getattr(batch, "coat_ior", cached.coat_ior)),
                coat_color=tuple(getattr(batch, "coat_color", cached.coat_color)),
                specular_weight=float(getattr(batch, "specular_weight", cached.specular_weight)),
                specular_color=tuple(getattr(batch, "specular_color", cached.specular_color)),
                emission_color=tuple(getattr(batch, "emission_color", cached.emission_color)),
                emission_weight=float(getattr(batch, "emission_weight", cached.emission_weight)),
                emission_tex_path=getattr(batch, "emission_tex_path", cached.emission_tex_path),
                mdl_live_params=dict(cached.mdl_live_params),
                mdl_compiled_initial_params=dict(cached.mdl_compiled_initial_params),
                mtlx_param_map=dict(cached.mtlx_param_map),
                mtlx_texture_paths=dict(cached.mtlx_texture_paths),
                udim_tiles={k: dict(v) for k, v in cached.udim_tiles.items()},
                tex_authored_cs=dict(cached.tex_authored_cs),
                tex_channel_swizzle=dict(cached.tex_channel_swizzle),
                proc3d_spec=dict(cached.proc3d_spec) if cached.proc3d_spec is not None else None,
            )
        bc = tuple(float(x) for x in (getattr(batch, "base_color", (0.8, 0.8, 0.8)) or (0.8, 0.8, 0.8))[:3])
        return cls(
            base_color=bc,
            roughness=float(getattr(batch, "roughness", 0.5)),
            metallic=float(getattr(batch, "metallic", 0.0)),
            normal_scale=float(getattr(batch, "normal_scale", 1.0)),
            base_gamma=float(getattr(batch, "base_gamma", 1.0)),
            base_remap=tuple(getattr(batch, "base_remap", (0.0, 1.0, 0.0, 1.0))),
            rough_remap=tuple(getattr(batch, "rough_remap", (0.0, 1.0, 0.0, 1.0))),
            rough_gamma=float(getattr(batch, "rough_gamma", 1.0)),
            rough_gamma_encode=bool(getattr(batch, "rough_gamma_encode", False)),
            rough_is_srgb=bool(getattr(batch, "rough_is_srgb", False)),
            opacity=float(getattr(batch, "opacity", 1.0)),
            ior=float(getattr(batch, "ior", 1.5)),
            transmission=float(getattr(batch, "transmission", 0.0)),
            transmission_depth=float(getattr(batch, "transmission_depth", 0.0)),
            thin_walled=bool(getattr(batch, "thin_walled", False)),
            double_sided=bool(getattr(batch, "double_sided", False)),
            alpha_cutout=bool(getattr(batch, "alpha_cutout", False)),
            opacity_tex_path=getattr(batch, "opacity_tex_path", None),
            transmission_color=tuple(getattr(batch, "transmission_color", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)),
            subsurface=float(getattr(batch, "subsurface", 0.0)),
            subsurface_radius=tuple(getattr(batch, "subsurface_radius", (1.0, 0.35, 0.2)) or (1.0, 0.35, 0.2)),
            subsurface_anisotropy=float(getattr(batch, "subsurface_anisotropy", 0.0)),
            subsurface_color=tuple(getattr(batch, "subsurface_color", bc) or bc),
            coat_weight=float(getattr(batch, "coat_weight", 0.0)),
            coat_roughness=float(getattr(batch, "coat_roughness", 0.1)),
            coat_ior=float(getattr(batch, "coat_ior", 1.5)),
            emission_color=tuple(getattr(batch, "emission_color", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)),
            emission_weight=float(getattr(batch, "emission_weight", 0.0)),
            diffuse_tex_path=getattr(batch, "diffuse_tex_path", None) or getattr(batch, "texture_path", None),
            normal_tex_path=getattr(batch, "normal_tex_path", None) or getattr(batch, "normal_map_path", None),
            roughness_tex_path=getattr(batch, "roughness_tex_path", None) or getattr(batch, "roughness_map_path", None),
            metallic_tex_path=getattr(batch, "metallic_tex_path", None),
            proc3d_spec=getattr(getattr(batch, "material_ir", None), "proc3d_spec", None),
        )


class TextureSlotTable:
    """Deterministic multi-tile UDIM + single-texture array slot allocator for PathTracer BVH."""

    def __init__(
        self,
        limit_diff: int = 256,
        limit_norm: int = 256,
        limit_rough: int = 256,
        limit_opacity: int = 128,
        seed_paths: Optional[Tuple[List[str], List[str], List[str], List[str]]] = None,
    ):
        self.limit_diff = int(limit_diff)
        self.limit_norm = int(limit_norm)
        self.limit_rough = int(limit_rough)
        self.limit_opacity = int(limit_opacity)
        self.diff_paths: List[str] = list(seed_paths[0]) if seed_paths else []
        self.norm_paths: List[str] = list(seed_paths[1]) if seed_paths else []
        self.rough_paths: List[str] = list(seed_paths[2]) if seed_paths else []
        self.opacity_paths: List[str] = list(seed_paths[3]) if seed_paths else []
        self._diff_map: Dict[str, int] = {p: i for i, p in enumerate(self.diff_paths)}
        self._norm_map: Dict[str, int] = {p: i for i, p in enumerate(self.norm_paths)}
        self._rough_map: Dict[str, int] = {p: i for i, p in enumerate(self.rough_paths)}
        self._op_map: Dict[str, int] = {p: i for i, p in enumerate(self.opacity_paths)}
        # Shared UDIM LUT buffer encoded via negative slots <= -1000: -(1000 + offset)
        self.udim_lut: List[int] = [1, 1, -1, -1]
        self._udim_slot_cache: Dict[Tuple[str, str], int] = {}

    @staticmethod
    def _alloc(path: Optional[str], lst: List[str], mp: Dict[str, int], limit: int) -> int:
        if not path:
            return -1
        hit = mp.get(path)
        if hit is not None:
            return hit
        if len(lst) >= limit:
            return -1
        idx = len(lst)
        lst.append(path)
        mp[path] = idx
        return idx

    def _alloc_channel(
        self,
        chan_key: str,
        path: Optional[str],
        udim_map: Optional[Dict[str, Dict[int, str]]],
        lst: List[str],
        mp: Dict[str, int],
        limit: int,
    ) -> int:
        if not path:
            return -1
        import os
        norm_p = os.path.normpath(os.path.abspath(path))
        tiles = None
        if udim_map:
            tiles = udim_map.get(norm_p) or udim_map.get(path)
        if not tiles or (len(tiles) == 1 and 1001 in tiles):
            return self._alloc(path, lst, mp, limit)

        cache_k = (chan_key, norm_p)
        cached = self._udim_slot_cache.get(cache_k)
        if cached is not None:
            return cached

        max_tid = max(tiles.keys())
        v_rows = max(1, ((max_tid - 1001) // 10) + 1)
        u_stride = 10
        off = len(self.udim_lut)
        self.udim_lut.extend([u_stride, v_rows])
        entries = [-1] * (u_stride * v_rows)
        for tid, tpath in sorted(tiles.items()):
            idx = tid - 1001
            if 0 <= idx < u_stride * v_rows:
                entries[idx] = self._alloc(tpath, lst, mp, limit)
        self.udim_lut.extend(entries)
        encoded = -(1000 + off)
        self._udim_slot_cache[cache_k] = encoded
        return encoded

    def assign_for_batch(
        self,
        batch: Any,
        udim_map: Optional[Dict[str, Dict[int, str]]] = None,
    ) -> Tuple[int, int, int, int]:
        d_path = getattr(batch, "diffuse_tex_path", None) or getattr(batch, "texture_path", None)
        n_path = getattr(batch, "normal_tex_path", None) or getattr(batch, "normal_map_path", None)
        r_path = getattr(batch, "roughness_tex_path", None) or getattr(batch, "roughness_map_path", None)
        op_path = getattr(batch, "opacity_tex_path", None)
        b_umap = getattr(batch, "udim_tiles", None)
        if udim_map and b_umap:
            umap = {**udim_map, **b_umap}
        else:
            umap = b_umap or udim_map
        return (
            self._alloc_channel("diff", d_path, umap, self.diff_paths, self._diff_map, self.limit_diff),
            self._alloc_channel("norm", n_path, umap, self.norm_paths, self._norm_map, self.limit_norm),
            self._alloc_channel("rough", r_path, umap, self.rough_paths, self._rough_map, self.limit_rough),
            self._alloc_channel("op", op_path, umap, self.opacity_paths, self._op_map, self.limit_opacity),
        )

    def assign_for_batch_ext(
        self,
        batch: Any,
        udim_map: Optional[Dict[str, Dict[int, str]]] = None,
    ) -> Tuple[int, int, int, int, int, int]:
        """Assigns (diff, norm, rough, opacity, metallic, emission) slots sharing diff/rough arrays."""
        d_slot, n_slot, r_slot, op_slot = self.assign_for_batch(batch, udim_map)
        b_umap = getattr(batch, "udim_tiles", None)
        if udim_map and b_umap:
            umap = {**udim_map, **b_umap}
        else:
            umap = b_umap or udim_map
        m_path = getattr(batch, "metallic_tex_path", None)
        em_path = getattr(batch, "emission_tex_path", None)
        m_slot = self._alloc_channel("rough", m_path, umap, self.rough_paths, self._rough_map, self.limit_rough)
        em_slot = self._alloc_channel("diff", em_path, umap, self.diff_paths, self._diff_map, self.limit_diff)
        return d_slot, n_slot, r_slot, op_slot, m_slot, em_slot

    def assign_triplanar_slots(
        self,
        batch: Any,
        udim_map: Optional[Dict[str, Dict[int, str]]] = None,
    ) -> Tuple[int, int, int]:
        """Allocates (filex, filey, filez) diffuse texture slots for native 3D GPU Triplanar."""
        p3d = getattr(getattr(batch, "material_ir", None), "proc3d_spec", None)
        if not p3d or int(p3d.get("mode", 0) or 0) != 6:
            return (-1, -1, -1)
        fx = self._alloc_channel("diff", p3d.get("filex"), udim_map, self.diff_paths, self._diff_map, self.limit_diff)
        fy = self._alloc_channel("diff", p3d.get("filey"), udim_map, self.diff_paths, self._diff_map, self.limit_diff)
        fz = self._alloc_channel("diff", p3d.get("filez"), udim_map, self.diff_paths, self._diff_map, self.limit_diff)
        return (fx, fy, fz)


_MTLX_CODEGEN_CACHE: Dict[str, Dict[str, Any]] = {}
_MTLX_COMPILED_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_MTLX_LIVE_TYPES = frozenset({"float", "boolean", "integer", "color3", "color4", "vector2", "vector3", "vector4"})


def _parse_mtlx_typed_value(val_str: str, mx_type: str) -> Any:
    s = str(val_str or "").strip()
    if mx_type == "boolean":
        return s.lower() in ("true", "1", "yes")
    if mx_type == "integer":
        try:
            return int(float(s))
        except (TypeError, ValueError):
            return 0
    if mx_type == "float":
        try:
            return float(s.split(",")[0].strip())
        except (TypeError, ValueError):
            return 0.0
    if mx_type in ("vector2", "color3", "vector3", "color4", "vector4"):
        dim = 2 if mx_type == "vector2" else (3 if mx_type in ("color3", "vector3") else 4)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        vals: List[float] = []
        for i in range(dim):
            try:
                vals.append(float(parts[i]) if i < len(parts) else (1.0 if i == 3 else 0.0))
            except (TypeError, ValueError):
                vals.append(1.0 if i == 3 else 0.0)
        return tuple(vals)
    return s


def clear_mtlx_shadergen_caches() -> None:
    _MTLX_CODEGEN_CACHE.clear()
    _MTLX_COMPILED_CACHE.clear()


class MaterialCompiler:
    """Compiles a USD prim's bound MaterialX / OpenPBR / UsdPreviewSurface network into CompiledMaterialIR in 1 pass."""

    _DIAG_LOCK = threading.Lock()
    _MATERIAL_DIAGNOSTICS: Dict[str, Dict[str, Optional[str]]] = {}

    @classmethod
    def clear_material_diagnostics(cls, mat_path: Optional[str] = None) -> None:
        with cls._DIAG_LOCK:
            if mat_path:
                cls._MATERIAL_DIAGNOSTICS.pop(str(mat_path), None)
            else:
                cls._MATERIAL_DIAGNOSTICS.clear()

    @classmethod
    def record_diagnostic(
        cls,
        mat_path: Optional[str],
        error: Optional[str] = None,
        gl_fallback_reason: Optional[str] = None,
        error_shader_name: Optional[str] = None,
        clear_error: bool = False,
        clear_fallback: bool = False,
    ) -> None:
        if not mat_path:
            return
        key = str(mat_path)
        with cls._DIAG_LOCK:
            entry = cls._MATERIAL_DIAGNOSTICS.get(key)
            if entry is None:
                entry = {"error": None, "gl_fallback_reason": None, "error_shader_name": None}
                cls._MATERIAL_DIAGNOSTICS[key] = entry
            if clear_error:
                entry["error"] = None
                entry["error_shader_name"] = None
            elif error:
                entry["error"] = str(error)
                if error_shader_name:
                    entry["error_shader_name"] = str(error_shader_name)
            if clear_fallback:
                entry["gl_fallback_reason"] = None
            elif gl_fallback_reason:
                entry["gl_fallback_reason"] = str(gl_fallback_reason)
            if not entry["error"] and not entry["gl_fallback_reason"]:
                cls._MATERIAL_DIAGNOSTICS.pop(key, None)

    @classmethod
    def get_material_diagnostic(cls, mat_path: Optional[str]) -> Dict[str, Optional[str]]:
        if not mat_path:
            return {}
        with cls._DIAG_LOCK:
            entry = cls._MATERIAL_DIAGNOSTICS.get(str(mat_path))
            return dict(entry) if entry else {}

    @staticmethod
    def _read_scalar(sh_in: Optional[UsdShade.Input], tc: Usd.TimeCode, default: Optional[float] = None) -> Optional[float]:
        if not sh_in:
            return default
        if sh_in.HasConnectedSource():
            try:
                from usd_composer.renderer.procedural_mtlx import _is_spatial_subgraph, eval_input_float
                if not _is_spatial_subgraph(sh_in):
                    val = eval_input_float(sh_in, tc, None, None, default if default is not None else 0.0)
                    return float(val)
            except Exception as _exc:
                _LOGGER.debug("MaterialCompiler._read_scalar eval failed: %s", _exc)
        v = sh_in.Get(tc)
        if v is None:
            return default
        try:
            if hasattr(v, "__len__") and len(v) >= 3:
                return float(max(0.0, min(1.0, (float(v[0]) + float(v[1]) + float(v[2])) / 3.0)))
            return float(v)
        except Exception:
            return default

    @staticmethod
    def _read_vec3(sh_in: Optional[UsdShade.Input], tc: Usd.TimeCode) -> Optional[Tuple[float, float, float]]:
        if not sh_in:
            return None
        if sh_in.HasConnectedSource():
            try:
                from usd_composer.renderer.procedural_mtlx import _is_spatial_subgraph, eval_input_vec3
                if not _is_spatial_subgraph(sh_in):
                    return eval_input_vec3(sh_in, tc, None, None, (0.0, 0.0, 0.0))
            except Exception as _exc:
                _LOGGER.debug("MaterialCompiler._read_vec3 eval failed: %s", _exc)
        v = sh_in.Get(tc)
        if v is None:
            return None
        try:
            if hasattr(v, "__len__") and len(v) >= 3:
                return (float(v[0]), float(v[1]), float(v[2]))
            f = float(v)
            return (f, f, f)
        except Exception:
            return None

    @staticmethod
    def _read_float_param(sh_obj: UsdShade.Shader, name: str, tc: Usd.TimeCode, default: float) -> float:
        inp = sh_obj.GetInput(name)
        if inp:
            v = inp.Get(tc)
            if v is not None:
                try:
                    if hasattr(v, "__len__") and len(v) > 0:
                        return float(v[0])
                    return float(v)
                except Exception as _exc:
                    _LOGGER.debug("MaterialCompiler._read_float_param conversion failed for %s: %s", name, _exc)
        return default

    @staticmethod
    def _walk_chain(sh_in: Optional[UsdShade.Input], visited: Optional[set] = None) -> List[Tuple[UsdShade.Shader, str]]:
        if not sh_in:
            return []
        if visited is None:
            visited = set()
        cs = sh_in.GetConnectedSources()
        if not cs or not cs[0]:
            return []
        out: List[Tuple[UsdShade.Shader, str]] = []
        for c in cs[0]:
            sp = c.source.GetPrim()
            sp_path = sp.GetPath().pathString
            src_name = str(getattr(c, "sourceName", "") or "")
            visit_key = f"{sp_path}:{src_name}"
            if visit_key in visited:
                continue
            visited.add(visit_key)
            if sp.IsA(UsdShade.NodeGraph):
                ng = UsdShade.NodeGraph(sp)
                out_port = ng.GetOutput(src_name) if src_name else None
                if not out_port:
                    outs = ng.GetOutputs()
                    out_port = outs[0] if outs else None
                if out_port:
                    out.extend(MaterialCompiler._walk_chain(out_port, visited))
                continue
            sh_n = UsdShade.Shader(sp)
            id_a = sh_n.GetIdAttr()
            iid = str(id_a.Get() or "").lower() if id_a else ""
            out.append((sh_n, iid))
            for nm in ("in", "in1", "value1", "input", "tex"):
                sub = sh_n.GetInput(nm)
                if sub:
                    out.extend(MaterialCompiler._walk_chain(sub, visited))
        return out

    @classmethod
    def _try_compile_mtlx_mdl(
        cls,
        mat: UsdShade.Material,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        resolver: Any,
        ir: CompiledMaterialIR,
    ) -> bool:
        """Primary MaterialX -> MaterialXGenMdl -> MdlSdkContext compilation path for OptiX RTX."""
        try:
            from usd_composer.renderer import usd_composer_native as _NATIVE
        except ImportError:
            return False
        has_mdl_sdk = bool(
            hasattr(_NATIVE, "mtlx_generate_mdl")
            and hasattr(_NATIVE, "mdl_compile_mdl_source")
            and getattr(_NATIVE, "has_mdl_sdk", lambda: False)()
        )
        has_glsl_gen = hasattr(_NATIVE, "mtlx_generate_gbuffer_glsl")
        if not (has_mdl_sdk or has_glsl_gen):
            return False

        mat_path_str = mat.GetPath().pathString if mat else "<null>"
        if hasattr(_NATIVE, "has_mdl_sdk"):
            pass
        try:
            from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
            ser = usdshade_to_mtlx_xml(mat, tc=tc, resolver=resolver)
        except Exception as exc:
            err_txt = f"usdshade_to_mtlx_xml failed: {exc}"
            _LOGGER.warning("usdshade_to_mtlx_xml failed on %s: %s", mat_path_str, exc)
            ir.compile_error = err_txt
            cls.record_diagnostic(mat_path_str, error=err_txt)
            return False
        if ser is None:
            return False

        codegen_key = (ser.topology_hash, ser.shader_node_name, ser.material_name)
        cache_mat_key = (mat.GetPath().pathString if mat else ser.material_name, ser.topology_hash)
        # Validate MaterialX XML on cold compile / topology change; skip redundant ~90ms stdlib
        # re-parse during 60Hz live uniform scrubbing once already validated and compiled.
        if hasattr(_NATIVE, "mtlx_validate") and not (
            codegen_key in _MTLX_CODEGEN_CACHE and cache_mat_key in _MTLX_COMPILED_CACHE
        ):
            try:
                ok_v, err_v = _NATIVE.mtlx_validate(ser.xml)
                if not ok_v:
                    err_txt = f"MaterialX validation failed: {err_v}"
                    _LOGGER.warning("mtlx_validate failed on %s: %s", mat_path_str, err_v)
                    ir.compile_error = err_txt
                    cls.record_diagnostic(mat_path_str, error=err_txt, error_shader_name=ser.shader_node_name or None)
            except Exception as exc:
                _LOGGER.debug("mtlx_validate call skipped on %s: %s", mat_path_str, exc)

        ir.mtlx_topology_hash = ser.topology_hash
        ir.mtlx_xml = ser.xml
        ir.mtlx_material_name = ser.material_name
        ir.mtlx_nodegraph_name = ser.nodegraph_name
        ir.mtlx_shader_node_name = ser.shader_node_name
        ir.mtlx_param_map = dict(ser.param_map or {})
        ir.mtlx_texture_paths = dict(ser.texture_paths or {})

        if not has_mdl_sdk:
            return False

        cg = _MTLX_CODEGEN_CACHE.get(codegen_key)
        if cg is None:
            try:
                cg = _NATIVE.mtlx_generate_mdl(ser.xml, ser.material_name)
            except Exception as exc:
                err_txt = f"mtlx_generate_mdl exception: {exc}"
                _LOGGER.warning("mtlx_generate_mdl exception on %s: %s", mat.GetPath(), exc)
                ir.compile_error = err_txt
                cls.record_diagnostic(mat_path_str, error=err_txt, error_shader_name=ser.shader_node_name or None)
                return False
            if not cg or not cg.get("ok"):
                err_txt = f"mtlx_generate_mdl failed: {(cg or {}).get('error', 'unknown error')}"
                _LOGGER.warning(
                    "mtlx_generate_mdl failed on %s: %s",
                    mat.GetPath(),
                    (cg or {}).get("error", "unknown error"),
                )
                ir.compile_error = err_txt
                cls.record_diagnostic(mat_path_str, error=err_txt, error_shader_name=ser.shader_node_name or None)
                return False
            _MTLX_CODEGEN_CACHE[codegen_key] = cg

        params_list = cg.get("params") or ()
        by_path: Dict[str, Dict[str, Any]] = {}
        by_name: Dict[str, Dict[str, Any]] = {}
        for p in params_list:
            pp = str(p.get("path") or "")
            pn = str(p.get("name") or "")
            if pp:
                by_path[pp] = p
            if pn:
                by_name[pn] = p

        live_params: Dict[str, Any] = {}
        for ser_key, pinfo in (ser.param_map or {}).items():
            mx_t = str(pinfo.get("type") or "")
            if mx_t not in _MTLX_LIVE_TYPES:
                continue
            p_nm = str(pinfo.get("param") or "")
            n_nm = str(pinfo.get("node_name") or "")
            matched = (
                by_path.get(f"{ser.nodegraph_name}/{ser_key}")
                or by_path.get(ser_key)
                or by_path.get(f"{ser.shader_node_name}/{p_nm}")
                or by_name.get(f"{n_nm}_{p_nm}")
            )
            if matched is None:
                continue
            mdl_pname = str(matched.get("name") or "")
            if mdl_pname:
                live_params[mdl_pname] = _parse_mtlx_typed_value(pinfo.get("value", ""), mx_t)

        mat_path_str = mat.GetPath().pathString if mat else ser.material_name
        cache_mat_key = (mat_path_str, ser.topology_hash)
        centry = _MTLX_COMPILED_CACHE.get(cache_mat_key)
        if centry is not None and _NATIVE.mdl_has_compiled_handle(centry["handle"]):
            kept = centry["param_names"]
            ir.mdl_compiled_handle = centry["handle"]
            ir.mtlx_module_name = centry["module_name"]
            ir.mdl_compiled_initial_params = dict(centry["initial_params"])
            ir.mdl_live_params = {k: v for k, v in live_params.items() if k in kept}
            return True

        try:
            from usd_composer.core.busy_progress import busy_scope
            from usd_composer.renderer.mdl_parser import MdlSdkDistiller
            if not MdlSdkDistiller.ensure_initialized():
                return False
            from pxr import UsdGeom as _UsdGeom
            mpu = float(_UsdGeom.GetStageMetersPerUnit(stage) or 1.0) if stage is not None else 1.0
            safe_mat = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(cg.get("material_name") or ser.material_name or "mat"))
            with busy_scope(f"Compiling MDL: {ser.material_name or safe_mat}"):
                res = _NATIVE.mdl_compile_mdl_source(
                    f"uc_mtlx_{ser.topology_hash}_{safe_mat}",
                    cg["mdl_code"],
                    cg["material_name"],
                    mpu,
                    live_params,
                )
        except Exception as exc:
            err_txt = f"mdl_compile_mdl_source exception: {exc}"
            _LOGGER.warning("mdl_compile_mdl_source exception on %s: %s", mat_path_str, exc)
            ir.compile_error = err_txt
            cls.record_diagnostic(mat_path_str, error=err_txt)
            return False

        if not res or not res.get("ok"):
            err_txt = f"MDL compile failed: {(res or {}).get('error', 'unknown error')}"
            _LOGGER.warning(
                "mdl_compile_mdl_source failed on %s: %s",
                mat_path_str,
                (res or {}).get("error", "unknown error"),
            )
            ir.compile_error = err_txt
            cls.record_diagnostic(mat_path_str, error=err_txt)
            return False

        handle = str(res.get("compiled_handle") or "")
        if not handle:
            return False
        kept = frozenset(res.get("param_names") or ())
        filtered_live = {k: v for k, v in live_params.items() if k in kept}
        mod_db = str(res.get("module_db_name") or "")
        _MTLX_COMPILED_CACHE[cache_mat_key] = {
            "handle": handle,
            "module_name": mod_db,
            "param_names": kept,
            "initial_params": dict(filtered_live),
        }
        ir.mdl_compiled_handle = handle
        ir.mtlx_module_name = mod_db
        ir.mdl_compiled_initial_params = dict(filtered_live)
        ir.mdl_live_params = filtered_live
        return True

    @classmethod
    def _mdl_shader_content_key(
        cls,
        shader: UsdShade.Shader,
        tc: Usd.TimeCode,
        base_color: Tuple[float, float, float],
        tc_key: Any,
    ) -> Optional[Tuple[Any, ...]]:
        """Builds a fast secondary cache key from MDL source asset + subidentifier + authored inputs."""
        try:
            prim = shader.GetPrim()
            src_attr = prim.GetAttribute("info:mdl:sourceAsset") or prim.GetAttribute("info:sourceAsset")
            src_asset = shader.GetSourceAsset("mdl")
            sub_id = str(shader.GetSourceAssetSubIdentifier("mdl") or "")
            raw_asset = ""
            resolved_mdl = ""
            if src_asset:
                raw_asset = str(src_asset.path or "")
                resolved_mdl = str(src_asset.resolvedPath or "")
            elif src_attr and src_attr.HasValue():
                av = src_attr.Get(tc)
                if isinstance(av, Sdf.AssetPath):
                    raw_asset = str(av.path or "")
                    resolved_mdl = str(av.resolvedPath or "")
                elif av:
                    raw_asset = str(av)
            mdl_layer_dir = ""
            if not resolved_mdl and raw_asset and src_attr:
                for spec in src_attr.GetPropertyStack(tc):
                    if spec and spec.layer and spec.layer.realPath:
                        mdl_layer_dir = os.path.dirname(spec.layer.realPath)
                        break
            mdl_st = (0, 0)
            if resolved_mdl and os.path.isfile(resolved_mdl):
                try:
                    st = os.stat(resolved_mdl)
                    mdl_st = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    pass

            in_items: List[Tuple[str, Any]] = []
            for inp in shader.GetInputs():
                if inp.HasConnectedSource():
                    return None
                attr = inp.GetAttr()
                if not attr or not attr.HasAuthoredValue():
                    continue
                val = inp.Get(tc)
                if val is None:
                    continue
                bname = inp.GetBaseName()
                cs = str(attr.GetColorSpace() or "") if attr.HasColorSpace() else ""
                if isinstance(val, Sdf.AssetPath):
                    rp = str(val.resolvedPath or "")
                    rawp = str(val.path or "")
                    ldir = ""
                    if not rp and rawp:
                        for spec in attr.GetPropertyStack(tc):
                            if spec and spec.layer and spec.layer.realPath:
                                ldir = os.path.dirname(spec.layer.realPath)
                                break
                    in_items.append((bname, ("asset", rp or rawp, ldir, cs)))
                elif hasattr(val, "__len__") and not isinstance(val, str):
                    in_items.append((bname, ("vec", tuple(float(x) for x in val))))
                elif isinstance(val, bool):
                    in_items.append((bname, ("bool", bool(val))))
                elif isinstance(val, int):
                    in_items.append((bname, ("int", int(val))))
                elif isinstance(val, float):
                    in_items.append((bname, ("float", float(val))))
                else:
                    in_items.append((bname, ("other", str(val))))
            in_items.sort(key=lambda kv: kv[0])
            return (
                "mdl_content",
                resolved_mdl or raw_asset,
                mdl_layer_dir,
                mdl_st,
                sub_id,
                tuple(in_items),
                base_color,
                tc_key,
            )
        except Exception:
            return None

    @classmethod
    def compile_prim(
        cls,
        resolver: Any,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage] = None,
    ) -> CompiledMaterialIR:
        """Single-pass compilation of UsdShade MaterialX/OpenPBR/UsdPreviewSurface into CompiledMaterialIR."""
        ir = CompiledMaterialIR()

        # DisplayColor seed
        try:
            dc_attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
            if dc_attr and dc_attr.HasValue():
                cols = dc_attr.Get(tc)
                if cols and len(cols) > 0:
                    ir.base_color = (float(cols[0][0]), float(cols[0][1]), float(cols[0][2]))
                    ir.shader_model = "display_color"
        except Exception as _exc:
            _LOGGER.debug("DisplayColor read failed on %s: %s", prim.GetPath() if prim else "<null>", _exc)

        ir.subsurface_color = ir.base_color

        try:
            mat = resolver._get_bound_material(prim)
            if not mat:
                return ir

            mat_path_str = mat.GetPath().pathString
            ir.usd_material_path = mat_path_str
            ir_cache = getattr(resolver, "_material_resolve_cache", None)
            tc_key = float(tc.GetValue()) if not tc.IsDefault() else "default"
            cache_key = ("ir", mat_path_str, ir.base_color, tc_key)
            if ir_cache is not None:
                cached = ir_cache.get(cache_key)
                if isinstance(cached, CompiledMaterialIR):
                    if cached.udim_tiles:
                        udim_reg = getattr(resolver, "_tex_udim_tiles", None)
                        if isinstance(udim_reg, dict):
                            for k, v in cached.udim_tiles.items():
                                udim_reg[k] = dict(v)
                    if cached.tex_authored_cs:
                        cs_reg = getattr(resolver, "_tex_authored_cs", None)
                        if isinstance(cs_reg, dict):
                            cs_reg.update(cached.tex_authored_cs)
                    return cached

            def _snapshot_tex_metadata(target_ir: CompiledMaterialIR) -> None:
                udim_reg = getattr(resolver, "_tex_udim_tiles", None) or {}
                cs_reg = getattr(resolver, "_tex_authored_cs", None) or {}
                paths = (
                    target_ir.diffuse_tex_path,
                    target_ir.normal_tex_path,
                    target_ir.roughness_tex_path,
                    target_ir.metallic_tex_path,
                    target_ir.opacity_tex_path,
                    target_ir.emission_tex_path,
                    target_ir.orm_tex_path,
                    target_ir.detail_normal_tex_path,
                    target_ir.ao_tex_path,
                    getattr(target_ir, "displacement_tex_path", None),
                )
                for p in paths:
                    if not p:
                        continue
                    np_p = os.path.normpath(os.path.abspath(p))
                    tmap = udim_reg.get(p) or udim_reg.get(np_p)
                    if tmap:
                        target_ir.udim_tiles[p] = dict(tmap)
                        target_ir.udim_tiles[np_p] = dict(tmap)
                    cs = cs_reg.get(p) or cs_reg.get(np_p)
                    if cs:
                        target_ir.tex_authored_cs[p] = cs
                        target_ir.tex_authored_cs[np_p] = cs

            mtlx_out = mat.GetSurfaceOutput("mtlx") or mat.GetOutput("mtlx:surface")
            mdl_out = mat.GetSurfaceOutput("mdl") or mat.GetOutput("mdl:surface")
            usd_out = mat.GetSurfaceOutput() or mat.GetOutput("surface")

            # Prefer MaterialX if explicitly authored, else full MDL surface (preserves render fidelity + glass/normal semantics), else UsdPreviewSurface
            if mtlx_out and mtlx_out.GetConnectedSources() and mtlx_out.GetConnectedSources()[0]:
                surf_out = mtlx_out
            elif mdl_out and mdl_out.GetConnectedSources() and mdl_out.GetConnectedSources()[0]:
                mdl_sh = UsdShade.Shader(mdl_out.GetConnectedSources()[0][0].source.GetPrim())
                content_key = cls._mdl_shader_content_key(mdl_sh, tc, ir.base_color, tc_key)
                if ir_cache is not None and content_key is not None:
                    cached_c = ir_cache.get(content_key)
                    if isinstance(cached_c, CompiledMaterialIR):
                        # Validate live native handle hasn't been invalidated (e.g. mdl_clear_compiled_materials)
                        h_chk = str(cached_c.mdl_compiled_handle or "")
                        h_ok = True
                        if h_chk:
                            try:
                                from usd_composer.renderer import usd_composer_native as _NATIVE_CHK
                                h_ok = bool(_NATIVE_CHK.mdl_has_compiled_handle(h_chk))
                            except Exception:
                                h_ok = True
                        if h_ok:
                            cloned = replace(
                                cached_c,
                                usd_material_path=mat_path_str,
                                mdl_shader_path=mdl_sh.GetPath().pathString if mdl_sh else None,
                                mdl_live_params=dict(cached_c.mdl_live_params),
                                mdl_compiled_initial_params=dict(cached_c.mdl_compiled_initial_params),
                                mtlx_param_map=dict(cached_c.mtlx_param_map),
                                mtlx_texture_paths=dict(cached_c.mtlx_texture_paths),
                                udim_tiles={k: dict(v) for k, v in cached_c.udim_tiles.items()},
                                tex_authored_cs=dict(cached_c.tex_authored_cs),
                                tex_channel_swizzle=dict(cached_c.tex_channel_swizzle),
                            )
                            if cloned.udim_tiles:
                                udim_reg = getattr(resolver, "_tex_udim_tiles", None)
                                if isinstance(udim_reg, dict):
                                    for k, v in cloned.udim_tiles.items():
                                        udim_reg[k] = dict(v)
                            if cloned.tex_authored_cs:
                                cs_reg = getattr(resolver, "_tex_authored_cs", None)
                                if isinstance(cs_reg, dict):
                                    cs_reg.update(cloned.tex_authored_cs)
                            ir_cache[cache_key] = cloned
                            return cloned
                from usd_composer.renderer.mdl_parser import MdlMaterialParser
                ir = MdlMaterialParser.compile_to_ir(resolver, mdl_sh, tc, stage, ir)
                _snapshot_tex_metadata(ir)
                if ir_cache is not None:
                    ir_cache[cache_key] = ir
                    if content_key is not None:
                        ir_cache[content_key] = ir
                return ir
            else:
                surf_out = usd_out
            if not surf_out:
                return ir
            conns = surf_out.GetConnectedSources()
            if not conns or not conns[0]:
                return ir

            shader = UsdShade.Shader(conns[0][0].source.GetPrim())
            sh_id_attr = shader.GetIdAttr()
            sh_id = str(sh_id_attr.Get() or "").lower() if sh_id_attr else ""

            # Primary ShaderGen-First path for MaterialX / OpenPBR / StandardSurface -> MDL PTX
            is_mtlx_mat = bool(
                (mtlx_out and mtlx_out.GetConnectedSources() and mtlx_out.GetConnectedSources()[0])
                or sh_id.startswith("nd_")
                or "open_pbr" in sh_id
                or "standard_surface" in sh_id
            )
            if is_mtlx_mat:
                cls.clear_material_diagnostics(mat_path_str)
                cls._try_compile_mtlx_mdl(mat, tc, stage, resolver, ir)
            if "open_pbr" in sh_id:
                ir.shader_model = "openpbr"
                ir.base_color = (0.8, 0.8, 0.8)
                ir.base_weight = 1.0
                ir.roughness = 0.3
                ir.coat_roughness = 0.0
                ir.coat_ior = 1.6
                ir.emission_color = (1.0, 1.0, 1.0)
                ir.emission_weight = 0.0
                ir.subsurface_color = (0.8, 0.8, 0.8)
                ir.subsurface_radius = (1.0, 0.5, 0.25)
            elif "standard_surface" in sh_id:
                ir.shader_model = "standard_surface"
                ir.base_color = (0.8, 0.8, 0.8)
                ir.base_weight = 1.0
                ir.roughness = 0.2
                ir.coat_roughness = 0.1
                ir.coat_ior = 1.5
                ir.emission_color = (1.0, 1.0, 1.0)
                ir.emission_weight = 0.0
                ir.subsurface_color = (1.0, 1.0, 1.0)
                ir.subsurface_radius = (1.0, 1.0, 1.0)
            elif "usdpreviewsurface" in sh_id:
                ir.shader_model = "usd_preview_surface"
                ir.base_color = (0.18, 0.18, 0.18)
                ir.base_weight = 1.0
                ir.roughness = 0.5
                ir.coat_roughness = 0.01
                ir.coat_ior = 1.5
                ir.emission_color = (0.0, 0.0, 0.0)
                ir.emission_weight = 0.0
                ir.subsurface_color = (0.18, 0.18, 0.18)
                ir.subsurface_radius = (1.0, 0.35, 0.2)
            else:
                ir.shader_model = sh_id or "openpbr"

            from usd_composer.renderer.procedural_mtlx import (
                _is_pure_image_swizzle_chain,
                evaluate_procedural_to_texture,
                extract_proc3d_spec,
            )

            def _is_udim_path(tex_p: Optional[str]) -> bool:
                if not tex_p:
                    return False
                if "<UDIM>" in tex_p or "<udim>" in tex_p:
                    return True
                udim_reg_loc = getattr(resolver, "_tex_udim_tiles", None) or {}
                np_p = os.path.normpath(os.path.abspath(tex_p))
                tmap = udim_reg_loc.get(tex_p) or udim_reg_loc.get(np_p)
                return bool(tmap and (len(tmap) > 1 or (1001 not in tmap)))

            def _is_native_highres_ext(tex_p: Optional[str]) -> bool:
                if not tex_p:
                    return False
                low = tex_p.lower()
                return low.endswith((".exr", ".hdr", ".tx", ".dds", ".tif", ".tiff"))

            def _attach_proc3d(inp_ch, ch_bit: int, ch_name: str = "") -> bool:
                spec = extract_proc3d_spec(inp_ch, tc, stage, resolver, channel_bit=ch_bit)
                if not spec:
                    return False
                sw = int(spec.get("channel_swizzle", -1))
                if ch_name == "diffuse" and sw >= 0:
                    ir.tex_channel_swizzle["diffuse"] = sw
                if ir.proc3d_spec is None:
                    ir.proc3d_spec = spec
                else:
                    # Merge channel_mask if same mode/params, else keep first procedural spec
                    _cmp_skip = {"channel_mask", "channel_swizzle", "blend"}
                    same_proc = (
                        {k: v for k, v in spec.items() if k not in _cmp_skip}
                        == {k: v for k, v in ir.proc3d_spec.items() if k not in _cmp_skip}
                    )
                    if not same_proc:
                        return False
                    ir.proc3d_spec["channel_mask"] = int(ir.proc3d_spec.get("channel_mask", 0)) | int(ch_bit)
                    if ch_bit == 8 and "blend" in spec:
                        ir.proc3d_spec["blend"] = spec["blend"]
                return True

            def _resolve_channel_tex(inp_ch, ch_bit: int, ch_name: str = "") -> Tuple[Optional[str], bool]:
                """Resolves a channel texture, preferring native GPU UDIM/HDR textures and native 3D GPU proc3d."""
                if not inp_ch:
                    return None, False
                if hasattr(resolver, "_find_texture_file_with_channel"):
                    raw_tex, swiz_ch = resolver._find_texture_file_with_channel(inp_ch, tc, stage)
                else:
                    raw_tex, swiz_ch = resolver._find_texture_file(inp_ch, tc, stage), -1
                if ch_name and swiz_ch >= 0:
                    ir.tex_channel_swizzle[ch_name] = int(swiz_ch)
                # Never bake over a UDIM or HDR/EXR/TX/DDS texture; GPU handles them natively at full res
                if raw_tex and (_is_udim_path(raw_tex) or _is_native_highres_ext(raw_tex)):
                    return raw_tex, False
                if inp_ch.HasConnectedSource():
                    # If GPU handles this channel natively in 3D world space (Noise3D/Triplanar), skip 512px CPU bake
                    if _attach_proc3d(inp_ch, ch_bit, ch_name=ch_name):
                        return None, False
                    # Pure Image -> Separate3/Separate4/Extract/Convert chain: keep full-res GPU texture + swizzle
                    if raw_tex and _is_pure_image_swizzle_chain(inp_ch):
                        return raw_tex, False
                    baked = evaluate_procedural_to_texture(inp_ch, tc, stage, resolver)
                    if baked:
                        if ch_name:
                            ir.tex_channel_swizzle.pop(ch_name, None)
                        return baked, True
                return raw_tex, False

            # 1. Base Layer + modifiers
            bw_val = cls._read_scalar(shader.GetInput("base_weight") or shader.GetInput("base"), tc, None)
            if bw_val is not None:
                ir.base_weight = max(0.0, float(bw_val))

            diff_in = (
                shader.GetInput("base_color")
                or shader.GetInput("diffuseColor")
                or shader.GetInput("baseColor")
            )
            diff_tex, diff_baked = _resolve_channel_tex(diff_in, 1, "diffuse")
            if diff_tex:
                ir.diffuse_tex_path = diff_tex
                ir.base_color = (1.0, 1.0, 1.0)
            elif ir.proc3d_spec is not None and (int(ir.proc3d_spec.get("channel_mask", 0)) & 1):
                ir.base_color = (1.0, 1.0, 1.0)
            elif diff_in:
                c_vec = cls._read_vec3(diff_in, tc)
                if c_vec is not None:
                    ir.base_color = c_vec

            if not diff_baked:
                for sh_n, iid in cls._walk_chain(diff_in):
                    if "remap" in iid:
                        ir.base_remap = (
                            cls._read_float_param(sh_n, "inlow", tc, 0.0),
                            cls._read_float_param(sh_n, "inhigh", tc, 1.0),
                            cls._read_float_param(sh_n, "outlow", tc, 0.0),
                            cls._read_float_param(sh_n, "outhigh", tc, 1.0),
                        )
                    elif "power" in iid:
                        ir.base_gamma = cls._read_float_param(sh_n, "in2", tc, 1.0)
                    elif "usdtransform2d" in iid or "place2d" in iid:
                        sc_in = sh_n.GetInput("scale")
                        tr_in = sh_n.GetInput("translation") or sh_n.GetInput("offset")
                        rot_in = sh_n.GetInput("rotation") or sh_n.GetInput("rotate")
                        if sc_in is not None:
                            sv = sc_in.Get(tc)
                            if sv is not None and len(sv) >= 2:
                                ir.uv_scale = (float(sv[0]), float(sv[1]))
                        if tr_in is not None:
                            tv = tr_in.Get(tc)
                            if tv is not None and len(tv) >= 2:
                                ir.uv_translate = (float(tv[0]), float(tv[1]))
                        if rot_in is not None:
                            rv = rot_in.Get(tc)
                            if rv is not None:
                                ir.uv_rotate = float(rv)

            # 2. Roughness + modifiers
            r_in = shader.GetInput("specular_roughness") or shader.GetInput("roughness")
            rough_tex, rough_baked = _resolve_channel_tex(r_in, 2, "roughness")
            if rough_tex:
                ir.roughness_tex_path = rough_tex
                ir.roughness = 1.0
            elif ir.proc3d_spec is not None and (int(ir.proc3d_spec.get("channel_mask", 0)) & 2):
                ir.roughness = 1.0
            elif r_in:
                rv = cls._read_scalar(r_in, tc, None)
                if rv is not None:
                    ir.roughness = float(rv)

            if not rough_baked:
                r_remap_node = None
                for sh_n, iid in cls._walk_chain(r_in):
                    if "remap" in iid and r_remap_node is None:
                        r_remap_node = sh_n
                        ir.rough_remap = (
                            cls._read_float_param(sh_n, "inlow", tc, 0.0),
                            cls._read_float_param(sh_n, "inhigh", tc, 1.0),
                            cls._read_float_param(sh_n, "outlow", tc, 0.0),
                            cls._read_float_param(sh_n, "outhigh", tc, 1.0),
                        )
                    elif "ifgreater" in iid and "encoding" in sh_n.GetPrim().GetName().lower():
                        ir.rough_gamma_encode = True
                pre_remap_root = r_remap_node.GetInput("in") if r_remap_node is not None else r_in
                for sh_n, iid in cls._walk_chain(pre_remap_root):
                    if "power" in iid and "encoding" not in sh_n.GetPrim().GetName().lower():
                        ir.rough_gamma = cls._read_float_param(sh_n, "in2", tc, 1.0)
                        break

            # 3. Metallic
            m_in = shader.GetInput("base_metalness") or shader.GetInput("metalness") or shader.GetInput("metallic")
            metal_tex, _ = _resolve_channel_tex(m_in, 4, "metallic")
            if metal_tex:
                ir.metallic_tex_path = metal_tex
            elif ir.proc3d_spec is not None and (int(ir.proc3d_spec.get("channel_mask", 0)) & 4):
                ir.metallic = 1.0
            else:
                mv = cls._read_scalar(m_in, tc, None)
                if mv is not None:
                    ir.metallic = float(mv)

            # 4. Normal Map
            n_in = shader.GetInput("geometry_normal") or shader.GetInput("normal")
            ir.normal_tex_path, _ = _resolve_channel_tex(n_in, 8)
            for sh_n, iid in cls._walk_chain(n_in):
                if "normalmap" in iid:
                    ir.normal_scale = cls._read_float_param(sh_n, "scale", tc, 1.0)
                    break

            # 5. Specular / IOR / Thin-Walled
            sw_val = cls._read_scalar(shader.GetInput("specular_weight") or shader.GetInput("specular"), tc, None)
            if sw_val is not None:
                ir.specular_weight = max(0.0, float(sw_val))
            sc_vec = cls._read_vec3(shader.GetInput("specular_color") or shader.GetInput("specularColor"), tc)
            if sc_vec is not None:
                ir.specular_color = sc_vec

            ior_in = (
                shader.GetInput("specular_ior")
                or shader.GetInput("specular_IOR")
                or shader.GetInput("ior")
            )
            ior_val = cls._read_scalar(ior_in, tc, None)
            has_authored_ior = bool(ior_in and ior_in.GetAttr() and ior_in.GetAttr().HasAuthoredValue())
            if ior_val is not None and ior_val > 0.99:
                ir.ior = max(1.0, min(3.5, ior_val))

            tw_in = shader.GetInput("geometry_thin_walled") or shader.GetInput("thin_walled")
            if tw_in:
                tw_v = tw_in.Get(tc)
                if tw_v is not None:
                    ir.thin_walled = bool(tw_v)

            # 6. Opacity & Cutout + 7. Transmission (evaluate transmission before cutout decision)
            op_in = shader.GetInput("geometry_opacity") or shader.GetInput("opacity")
            op_tex, _ = _resolve_channel_tex(op_in, 16, "opacity")
            if op_tex:
                ir.opacity_tex_path = op_tex
            op_val = cls._read_scalar(op_in, tc, None)
            if op_val is not None and (not op_tex or op_val < 0.999):
                ir.opacity = max(0.0, min(1.0, op_val))
            op_thresh = cls._read_scalar(shader.GetInput("opacityThreshold"), tc, 0.0) or 0.0

            tr_in = shader.GetInput("transmission_weight") or shader.GetInput("transmission")
            tr_val = cls._read_scalar(tr_in, tc, None)
            if tr_val is not None:
                ir.transmission = max(0.0, min(1.0, tr_val))
            elif (
                "usdpreviewsurface" in sh_id
                and ir.opacity < 0.99
                and op_thresh <= 1e-4
                and has_authored_ior
                and ir.ior > 1.02
            ):
                ir.transmission = max(0.0, min(1.0, 1.0 - ir.opacity))
                ir.opacity = 1.0

            # Alpha cutout is forced only when opacityThreshold > 1e-4 & non-transmissive,
            # or on MaterialX schemas (which lack opacityThreshold) for foliage cutout textures (trans <= 0.15).
            if op_thresh > 1e-4 and ir.transmission <= 0.01:
                ir.alpha_cutout = True
            elif ("open_pbr" in sh_id or "standard_surface" in sh_id) and op_tex and ir.transmission <= 0.15:
                ir.alpha_cutout = True
            else:
                ir.alpha_cutout = False

            tc_vec = cls._read_vec3(shader.GetInput("transmission_color"), tc)
            if tc_vec is not None:
                ir.transmission_color = (
                    max(0.001, min(1.0, tc_vec[0])),
                    max(0.001, min(1.0, tc_vec[1])),
                    max(0.001, min(1.0, tc_vec[2])),
                )
            td_val = cls._read_scalar(shader.GetInput("transmission_depth"), tc, None)
            if td_val is not None:
                ir.transmission_depth = max(0.0, float(td_val))

            # 8. Coat Layer (OpenPBR coat_*, StandardSurface coat*, UsdPreviewSurface clearcoat*)
            cw_val = cls._read_scalar(
                shader.GetInput("coat_weight") or shader.GetInput("coat") or shader.GetInput("clearcoat"), tc, None
            )
            if cw_val is not None:
                ir.coat_weight = max(0.0, min(1.0, cw_val))
            cr_val = cls._read_scalar(
                shader.GetInput("coat_roughness") or shader.GetInput("clearcoatRoughness"), tc, None
            )
            if cr_val is not None:
                ir.coat_roughness = max(0.0, min(1.0, cr_val))
            cior_val = cls._read_scalar(shader.GetInput("coat_ior") or shader.GetInput("coat_IOR"), tc, None)
            if cior_val is not None and cior_val > 0.99:
                ir.coat_ior = max(1.0, min(3.0, cior_val))
            cc_vec = cls._read_vec3(shader.GetInput("coat_color"), tc)
            if cc_vec is not None:
                ir.coat_color = cc_vec

            # 9. Emission
            ew_val = cls._read_scalar(
                shader.GetInput("emission_luminance") or shader.GetInput("emission") or shader.GetInput("emission_weight"),
                tc,
                None,
            )
            em_in = shader.GetInput("emission_color") or shader.GetInput("emissiveColor")
            em_tex, _ = _resolve_channel_tex(em_in, 32)
            if em_tex:
                ir.emission_tex_path = em_tex
            ec_vec = cls._read_vec3(em_in, tc)
            is_preview = "usdpreviewsurface" in sh_id
            if ec_vec is not None:
                ir.emission_color = ec_vec
                if ew_val is None and is_preview and (ec_vec[0] > 0.0 or ec_vec[1] > 0.0 or ec_vec[2] > 0.0):
                    ew_val = 1.0
            elif em_tex or (ir.proc3d_spec is not None and (int(ir.proc3d_spec.get("channel_mask", 0)) & 32)):
                ir.emission_color = (1.0, 1.0, 1.0)
                if ew_val is None and is_preview:
                    ew_val = 1.0
            if ew_val is not None:
                ir.emission_weight = max(0.0, float(ew_val))

            # 10. Subsurface Scattering
            sss_val = cls._read_scalar(shader.GetInput("subsurface_weight") or shader.GetInput("subsurface"), tc, None)
            if sss_val is not None:
                ir.subsurface = max(0.0, min(1.0, sss_val))
            sc_vec = cls._read_vec3(shader.GetInput("subsurface_color"), tc)
            if sc_vec is not None:
                ir.subsurface_color = (
                    max(0.0, min(1.0, sc_vec[0])),
                    max(0.0, min(1.0, sc_vec[1])),
                    max(0.0, min(1.0, sc_vec[2])),
                )
            rad_vec = cls._read_vec3(shader.GetInput("subsurface_radius"), tc)
            scale_vec = cls._read_vec3(shader.GetInput("subsurface_radius_scale") or shader.GetInput("subsurface_scale"), tc)
            if rad_vec is not None or scale_vec is not None:
                def_r = (1.0, 1.0, 1.0) if ir.shader_model in ("openpbr", "standard_surface") else (1.0, 0.35, 0.2)
                def_s = (1.0, 0.5, 0.25) if ir.shader_model == "openpbr" else (1.0, 1.0, 1.0)
                rv = rad_vec if rad_vec is not None else def_r
                sv = scale_vec if scale_vec is not None else def_s
                ir.subsurface_radius = (
                    max(0.001, rv[0] * sv[0]),
                    max(0.001, rv[1] * sv[1]),
                    max(0.001, rv[2] * sv[2]),
                )
            aniso_val = cls._read_scalar(
                shader.GetInput("subsurface_scatter_anisotropy") or shader.GetInput("subsurface_anisotropy"), tc, None
            )
            if aniso_val is not None:
                ir.subsurface_anisotropy = max(-0.9, min(0.9, aniso_val))

            _snapshot_tex_metadata(ir)
            if ir_cache is not None:
                ir_cache[cache_key] = ir
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            _LOGGER.warning("MaterialCompiler.compile_prim failed on %s: %s", prim.GetPath() if prim else "<null>", exc)
        return ir
