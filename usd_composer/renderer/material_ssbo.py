"""GPU SSBO management for data-driven MaterialIR and 128-light Scene Light buffers."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from OpenGL import GL

from usd_composer.renderer.geometry import RenderLightInfo, RenderPrimBatch
from usd_composer.renderer.textures import TextureManager, _TEX_DECODE_POOL


def _norm_tex(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return os.path.normpath(os.path.abspath(path))


class MaterialSSBOManager:
    """Packs CompiledMaterialIR / RenderPrimBatch materials into std430 SSBO + UDIM LUT + Resolution-Bucketed Arrays."""

    # 24 x 16 bytes = 384 bytes per material (96 x 4-byte scalars/ints)
    FLOATS_PER_MAT = 96
    BYTES_PER_MAT = 384

    def __init__(self):
        self._ssbo: int = 0
        self._udim_ssbo: int = 0
        self._capacity_bytes: int = 0
        self._udim_capacity_bytes: int = 0
        self.num_materials: int = 0
        self.batch_mat_ids: List[int] = []
        self.batch_bucket_ids: List[int] = []
        self.bucket_tex_arrays: List[int] = []
        self.bucket_norm_arrays: List[int] = []
        self.bucket_scalar_arrays: List[int] = []
        self.last_stats: Dict[str, Any] = {}

    @property
    def udim_ssbo(self) -> int:
        return int(self._udim_ssbo)

    def clear(self):
        if self._ssbo:
            try:
                GL.glDeleteBuffers(1, [self._ssbo])
            except Exception:
                pass
            self._ssbo = 0
        if self._udim_ssbo:
            try:
                GL.glDeleteBuffers(1, [self._udim_ssbo])
            except Exception:
                pass
            self._udim_ssbo = 0
        self._capacity_bytes = 0
        self._udim_capacity_bytes = 0
        self.num_materials = 0
        self.batch_mat_ids.clear()
        self.batch_bucket_ids.clear()
        self.bucket_tex_arrays.clear()
        self.bucket_norm_arrays.clear()
        self.bucket_scalar_arrays.clear()

    def build_and_upload(self, batches: List[RenderPrimBatch], show_textures: bool = True) -> int:
        """Builds Resolution/UDIM Texture Buckets + UDIM LUT SSBO + MaterialSSBO for all batches."""
        gl_max_layers = TextureManager.get_gl_max_array_texture_layers()
        bucket_limit = max(16, min(512, gl_max_layers))
        vp_cap = max(64, int(getattr(TextureManager, "VIEWPORT_MAX_DIM", 2048)))
        vram_budget_mb = max(256, int(getattr(TextureManager, "VRAM_TEXTURE_BUDGET_MB", 2048) or 2048))

        # Collect unique scene textures first so dynamic VRAM budget + BC4/BC7 scales BEFORE bucketing
        unique_tex_paths = set()
        if show_textures:
            for b in batches:
                umap_b = getattr(b, "udim_tiles", None) or {}
                p3d_b = getattr(getattr(b, "material_ir", None), "proc3d_spec", None) or {}
                for raw_p in (
                    b.diffuse_tex_path,
                    b.normal_tex_path,
                    b.roughness_tex_path,
                    b.metallic_tex_path,
                    getattr(b, "opacity_tex_path", None),
                    getattr(b, "emission_tex_path", None),
                    p3d_b.get("filex"),
                    p3d_b.get("filey"),
                    p3d_b.get("filez"),
                ):
                    np_p = _norm_tex(raw_p)
                    if not np_p:
                        continue
                    tmap_b = umap_b.get(np_p)
                    if tmap_b and (len(tmap_b) > 1 or (1001 not in tmap_b)):
                        for tp in tmap_b.values():
                            nt = _norm_tex(tp)
                            if nt:
                                unique_tex_paths.add(nt)
                    else:
                        unique_tex_paths.add(np_p)

        unique_tex_count = len(unique_tex_paths)
        if unique_tex_count > 0:
            probe_cache = getattr(TextureManager, "_probe_cache", {})
            unprobed = [p for p in unique_tex_paths if p not in probe_cache]
            if len(unprobed) > 1:
                list(_TEX_DECODE_POOL.map(TextureManager.probe_image_info, unprobed))
            elif len(unprobed) == 1:
                TextureManager.probe_image_info(unprobed[0])

        dyn_cap = vp_cap
        if unique_tex_count > 600:
            dyn_cap = min(vp_cap, 512)
        elif unique_tex_count > 200:
            dyn_cap = min(vp_cap, 1024)

        force_bc = bool(unique_tex_count > 200)
        if unique_tex_count > 0:
            budget_bytes = vram_budget_mb * 1024 * 1024
            # With BC4/BC5/BC7 + mipmaps, average is ~0.85-1.15 bytes/px * 1.333 mip overhead
            while dyn_cap > 512:
                est_bytes = int(unique_tex_count * dyn_cap * dyn_cap * 1.15 * 1.34)
                if est_bytes <= budget_bytes:
                    break
                dyn_cap = max(512, dyn_cap // 2)

        color_buckets: List[List[str]] = []
        color_lookup: List[Dict[str, int]] = []
        norm_buckets: List[List[str]] = []
        norm_lookup: List[Dict[str, int]] = []
        scalar_buckets: List[List[str]] = []
        scalar_lookup: List[Dict[str, int]] = []
        bucket_meta: List[Tuple[int, bool, bool]] = []  # (res_bucket_dim, clamp_edge_for_udim, any_float_color)
        buckets_by_key: Dict[Tuple[int, bool, bool], List[int]] = {}

        udim_lut: List[int] = [1, 1, -1, -1]
        udim_cache: Dict[Tuple[int, int, str], int] = {}  # (bucket_idx, pool_kind, norm_primary_path) -> udim_lut_offset

        mat_cache: Dict[Tuple, int] = {}
        mat_rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (48 f32, 16 i32, 8 f32)

        batch_mat_ids: List[int] = [0] * len(batches)
        batch_bucket_ids: List[int] = [0] * len(batches)

        for b_idx, b in enumerate(batches):
            paths_raw = (
                b.diffuse_tex_path if show_textures else None,
                b.normal_tex_path if show_textures else None,
                b.roughness_tex_path if show_textures else None,
                b.metallic_tex_path if show_textures else None,
                getattr(b, "opacity_tex_path", None) if show_textures else None,
                getattr(b, "emission_tex_path", None) if show_textures else None,
            )
            paths_norm = tuple(_norm_tex(p) for p in paths_raw)
            orm_path = _norm_tex(getattr(b, "orm_tex_path", None))
            use_orm = bool(getattr(b, "enable_orm_texture", False) and orm_path)
            umap = getattr(b, "udim_tiles", None) or {}

            channel_tiles: List[Optional[Dict[int, str]]] = []
            channel_pool: List[int] = [0] * 6  # 0=color(BC7/RGBA16F), 1=norm(BC5), 2=scalar(BC4)
            needed_color: List[str] = []
            needed_norm: List[str] = []
            needed_scalar: List[str] = []
            has_multi_udim = False
            any_float_color = False
            max_tile_dim = 64

            for ch_i, p_norm in enumerate(paths_norm):
                if not p_norm:
                    channel_tiles.append(None)
                    continue
                tmap = umap.get(p_norm)
                is_udim_ch = bool(tmap and (len(tmap) > 1 or (1001 not in tmap)))
                if is_udim_ch:
                    has_multi_udim = True
                    channel_tiles.append(tmap)
                    tile_paths = [nt for tp in tmap.values() if (nt := _norm_tex(tp))]
                else:
                    channel_tiles.append(None)
                    tile_paths = [p_norm]

                ch_any_float = False
                ch_all_1ch = True
                for tp in tile_paths:
                    w, h, nch, is_f = TextureManager.probe_image_info(tp)
                    if is_f:
                        ch_any_float = True
                    if nch != 1 or is_f:
                        ch_all_1ch = False
                    max_tile_dim = max(max_tile_dim, min(dyn_cap, max(w, h)))

                if ch_i == 1 and not ch_any_float:
                    pool_kind = 1  # BC5 normal
                    needed_norm.extend(tile_paths)
                elif ch_i in (2, 3, 4) and not ch_any_float and ch_all_1ch and not (
                    use_orm and ((ch_i == 2 and p_norm == orm_path) or (ch_i == 3 and p_norm == orm_path))
                ):
                    pool_kind = 2  # BC4 scalar
                    needed_scalar.extend(tile_paths)
                else:
                    pool_kind = 0  # BC7 / RGBA16F
                    if ch_any_float:
                        any_float_color = True
                    needed_color.extend(tile_paths)
                channel_pool[ch_i] = pool_kind

            p3d_spec = getattr(getattr(b, "material_ir", None), "proc3d_spec", None) or {}
            tri_paths_norm = (
                _norm_tex(p3d_spec.get("filex")) if show_textures else None,
                _norm_tex(p3d_spec.get("filey")) if show_textures else None,
                _norm_tex(p3d_spec.get("filez")) if show_textures else None,
            )
            for tp in tri_paths_norm:
                if tp:
                    w, h, _, is_f = TextureManager.probe_image_info(tp)
                    if is_f:
                        any_float_color = True
                    max_tile_dim = max(max_tile_dim, min(dyn_cap, max(w, h)))
                    needed_color.append(tp)

            # Classify into compact power-of-2 bucket <= dyn_cap, separating UDIM and float formats
            if dyn_cap <= 512:
                res_bucket = dyn_cap
            elif max_tile_dim <= 512:
                res_bucket = 512
            elif max_tile_dim <= 1024:
                res_bucket = min(1024, dyn_cap)
            elif max_tile_dim <= 2048:
                res_bucket = min(2048, dyn_cap)
            else:
                res_bucket = min(4096, dyn_cap)

            b_key = (int(res_bucket), bool(has_multi_udim), bool(any_float_color))
            uniq_c = list(dict.fromkeys(needed_color))
            uniq_n = list(dict.fromkeys(needed_norm))
            uniq_s = list(dict.fromkeys(needed_scalar))

            cur_bi = -1
            miss_c, miss_n, miss_s = uniq_c, uniq_n, uniq_s
            for cand_bi in buckets_by_key.get(b_key, ()):
                mc = [p for p in uniq_c if p not in color_lookup[cand_bi]]
                mn = [p for p in uniq_n if p not in norm_lookup[cand_bi]]
                ms = [p for p in uniq_s if p not in scalar_lookup[cand_bi]]
                fits_c = (len(color_buckets[cand_bi]) + len(mc) <= bucket_limit) or len(color_buckets[cand_bi]) == 0
                fits_n = (len(norm_buckets[cand_bi]) + len(mn) <= bucket_limit) or len(norm_buckets[cand_bi]) == 0
                fits_s = (len(scalar_buckets[cand_bi]) + len(ms) <= bucket_limit) or len(scalar_buckets[cand_bi]) == 0
                if fits_c and fits_n and fits_s:
                    cur_bi = cand_bi
                    miss_c, miss_n, miss_s = mc, mn, ms
                    break
            if cur_bi < 0:
                cur_bi = len(color_buckets)
                color_buckets.append([])
                color_lookup.append({})
                norm_buckets.append([])
                norm_lookup.append({})
                scalar_buckets.append([])
                scalar_lookup.append({})
                bucket_meta.append(b_key)
                buckets_by_key.setdefault(b_key, []).append(cur_bi)

            for p in miss_c:
                color_lookup[cur_bi][p] = len(color_buckets[cur_bi])
                color_buckets[cur_bi].append(p)
            for p in miss_n:
                norm_lookup[cur_bi][p] = len(norm_buckets[cur_bi])
                norm_buckets[cur_bi].append(p)
            for p in miss_s:
                scalar_lookup[cur_bi][p] = len(scalar_buckets[cur_bi])
                scalar_buckets[cur_bi].append(p)

            pool_lookups = (color_lookup[cur_bi], norm_lookup[cur_bi], scalar_lookup[cur_bi])

            def _bind_chan(p_norm: Optional[str], tmap: Optional[Dict[int, str]], p_kind: int) -> Tuple[int, int]:
                if not p_norm:
                    return -1, -1
                lk = pool_lookups[p_kind]
                if tmap is None:
                    return lk.get(p_norm, -1), -1
                uk = (cur_bi, p_kind, p_norm)
                u_off = udim_cache.get(uk)
                if u_off is None:
                    max_tid = max(tmap.keys())
                    v_rows = max(1, ((max_tid - 1001) // 10) + 1)
                    u_stride = 10
                    u_off = len(udim_lut)
                    udim_lut.extend([u_stride, v_rows])
                    entries = [-1] * (u_stride * v_rows)
                    for tid, tp in sorted(tmap.items()):
                        idx_t = tid - 1001
                        nt = _norm_tex(tp)
                        if nt and 0 <= idx_t < len(entries):
                            entries[idx_t] = lk.get(nt, -1)
                    udim_lut.extend(entries)
                    udim_cache[uk] = u_off
                fallback = lk.get(p_norm, -1)
                return fallback, u_off

            diff_layer, diff_uoff = _bind_chan(paths_norm[0], channel_tiles[0], channel_pool[0])
            norm_layer, norm_uoff = _bind_chan(paths_norm[1], channel_tiles[1], channel_pool[1])
            rough_layer, rough_uoff = _bind_chan(paths_norm[2], channel_tiles[2], channel_pool[2])
            metal_layer, metal_uoff = _bind_chan(paths_norm[3], channel_tiles[3], channel_pool[3])
            op_layer, op_uoff = _bind_chan(paths_norm[4], channel_tiles[4], channel_pool[4])
            emissive_layer, emissive_uoff = _bind_chan(paths_norm[5], channel_tiles[5], channel_pool[5])

            orm_mask = 0
            if use_orm:
                if paths_norm[2] == orm_path:
                    orm_mask |= 1
                if paths_norm[3] == orm_path:
                    orm_mask |= 2

            ir = getattr(b, "material_ir", None)
            sw_map = (getattr(ir, "tex_channel_swizzle", None) or {}) if ir is not None else {}
            for ch_idx, ch_key in enumerate(("roughness", "metallic", "opacity", "diffuse")):
                ch_sw = int(sw_map.get(ch_key, -1))
                if 0 <= ch_sw <= 3:
                    orm_mask |= ((ch_sw + 1) << (2 + ch_idx * 3))

            uv_t = tuple(getattr(b, "uv_translate", (0.0, 0.0)))
            uv_s = tuple(getattr(b, "uv_scale", (1.0, 1.0)))
            uv_r = float(getattr(b, "uv_rotate", 0.0))

            base_weight = float(getattr(ir, "base_weight", 1.0)) if ir is not None else 1.0
            bc = getattr(b, "base_color", (0.2, 0.21, 0.22))
            eff_bc = (float(bc[0]) * base_weight, float(bc[1]) * base_weight, float(bc[2]) * base_weight)

            coat_col = tuple(getattr(b, "coat_color", (1.0, 1.0, 1.0)))
            spec_col = tuple(getattr(b, "specular_color", (1.0, 1.0, 1.0)))
            sss_col = tuple(getattr(b, "subsurface_color", bc))
            sss_rad = tuple(getattr(b, "subsurface_radius", (1.0, 0.35, 0.2)))
            trans_col = tuple(getattr(b, "transmission_color", (1.0, 1.0, 1.0)))
            em_col = tuple(getattr(b, "emission_color", (0.0, 0.0, 0.0)))
            b_remap = tuple(getattr(b, "base_remap", (0.0, 1.0, 0.0, 1.0)))
            r_remap = tuple(getattr(b, "rough_remap", (0.0, 1.0, 0.0, 1.0)))

            flags_int = (
                (1 if bool(getattr(b, "alpha_cutout", False)) else 0)
                | (2 if bool(getattr(b, "double_sided", False)) else 0)
                | (4 if bool(getattr(b, "thin_walled", False)) else 0)
                | (8 if bool(getattr(b, "diffuse_is_srgb", True)) else 0)
                | (16 if bool(getattr(b, "rough_gamma_encode", False)) else 0)
                | (32 if bool(getattr(b, "rough_is_srgb", False)) else 0)
                | (64 if bool(getattr(b, "flip_tangent_v", False)) else 0)
                | (128 if bool(getattr(b, "flip_tangent_u", False)) else 0)
                | (256 if use_orm else 0)
                | (512 if channel_pool[2] == 2 else 0)
                | (1024 if channel_pool[3] == 2 else 0)
                | (2048 if channel_pool[4] == 2 else 0)
                | (4096 if channel_pool[1] == 1 else 0)
            )
            diff_cs_int = int(getattr(b, "diffuse_colorspace", 0))

            tri_lx = color_lookup[cur_bi].get(tri_paths_norm[0], -1) if tri_paths_norm[0] else -1
            tri_ly = color_lookup[cur_bi].get(tri_paths_norm[1], -1) if tri_paths_norm[1] else -1
            tri_lz = color_lookup[cur_bi].get(tri_paths_norm[2], -1) if tri_paths_norm[2] else -1

            p3d_mode = int(p3d_spec.get("mode", 0) or 0)
            p3d_mask = int(p3d_spec.get("channel_mask", 0) or 0)
            p3d_swiz = max(0, min(4, int(p3d_spec.get("channel_swizzle", -1)) + 1))
            p3d_flags = (
                (1 if bool(p3d_spec.get("clampoutput", True)) else 0)
                | (2 if bool(p3d_spec.get("worley_solid", False)) else 0)
                | (4 if bool(p3d_spec.get("is_unified", False)) else 0)
                | (p3d_swiz << 3)
            )
            p3d_oct = int(p3d_spec.get("octaves", 3) or 3)
            p3d_freq = tuple(p3d_spec.get("freq", (1.0, 1.0, 1.0)))
            p3d_jitter = float(p3d_spec.get("jitter", 1.0))
            p3d_off = tuple(p3d_spec.get("offset", (0.0, 0.0, 0.0)))
            p3d_lac = float(p3d_spec.get("lacunarity", 2.0))
            p3d_amp = tuple(p3d_spec.get("amplitude", (1.0, 1.0, 1.0)))
            p3d_dim = float(p3d_spec.get("diminish", 0.5))
            p3d_piv = float(p3d_spec.get("pivot", 0.0))
            p3d_omin = float(p3d_spec.get("outmin", 0.0))
            p3d_omax = float(p3d_spec.get("outmax", 1.0))
            p3d_blend = float(p3d_spec.get("blend", 1.0))
            p3d_upaxis = int(p3d_spec.get("upaxis", 1))
            p3d_key = (
                p3d_mode, p3d_mask, p3d_flags, p3d_oct,
                p3d_freq, round(p3d_jitter, 4), p3d_off, round(p3d_lac, 4),
                p3d_amp, round(p3d_dim, 4), round(p3d_piv, 4),
                round(p3d_omin, 4), round(p3d_omax, 4), round(p3d_blend, 4),
                tri_lx, tri_ly, tri_lz, p3d_upaxis,
            )

            mat_key = (
                cur_bi,
                eff_bc,
                round(float(b.roughness), 5),
                round(float(b.metallic), 5),
                round(float(getattr(b, "ior", 1.5)), 4),
                round(float(getattr(b, "specular_weight", 1.0)), 4),
                round(float(getattr(b, "opacity", 1.0)), 4),
                spec_col,
                round(float(getattr(b, "normal_scale", 1.0)), 4),
                coat_col,
                round(float(getattr(b, "coat_weight", 0.0)), 4),
                round(float(getattr(b, "coat_roughness", 0.1)), 4),
                round(float(getattr(b, "coat_ior", 1.5)), 4),
                round(float(getattr(b, "subsurface", 0.0)), 4),
                round(float(getattr(b, "subsurface_anisotropy", 0.0)), 4),
                sss_col,
                round(float(getattr(b, "transmission", 0.0)), 4),
                trans_col,
                round(float(getattr(b, "emission_weight", 0.0)), 4),
                em_col,
                round(float(getattr(b, "base_gamma", 1.0)), 4),
                b_remap,
                r_remap,
                round(float(getattr(b, "rough_gamma", 1.0)), 4),
                round(float(getattr(b, "transmission_depth", 0.0)), 4),
                sss_rad,
                diff_layer,
                norm_layer,
                rough_layer,
                metal_layer,
                op_layer,
                emissive_layer,
                diff_uoff,
                norm_uoff,
                rough_uoff,
                metal_uoff,
                op_uoff,
                emissive_uoff,
                orm_mask,
                uv_t,
                uv_s,
                round(uv_r, 4),
                flags_int,
                diff_cs_int,
                p3d_key,
            )

            mid = mat_cache.get(mat_key)
            if mid is None:
                mid = len(mat_rows)
                mat_cache[mat_key] = mid
                f48 = np.array([
                    eff_bc[0], eff_bc[1], eff_bc[2], float(b.roughness),
                    float(b.metallic), float(getattr(b, "ior", 1.5)), float(getattr(b, "specular_weight", 1.0)), float(getattr(b, "opacity", 1.0)),
                    float(spec_col[0]), float(spec_col[1]), float(spec_col[2]), float(getattr(b, "normal_scale", 1.0)),
                    float(coat_col[0]), float(coat_col[1]), float(coat_col[2]), float(getattr(b, "coat_weight", 0.0)),
                    float(getattr(b, "coat_roughness", 0.1)), float(getattr(b, "coat_ior", 1.5)), float(getattr(b, "subsurface", 0.0)), float(getattr(b, "subsurface_anisotropy", 0.0)),
                    float(sss_col[0]), float(sss_col[1]), float(sss_col[2]), float(getattr(b, "transmission", 0.0)),
                    float(trans_col[0]), float(trans_col[1]), float(trans_col[2]), float(getattr(b, "emission_weight", 0.0)),
                    float(em_col[0]), float(em_col[1]), float(em_col[2]), float(getattr(b, "base_gamma", 1.0)),
                    float(b_remap[0]), float(b_remap[1]), float(b_remap[2]), float(b_remap[3]),
                    float(r_remap[0]), float(r_remap[1]), float(r_remap[2]), float(r_remap[3]),
                    float(getattr(b, "rough_gamma", 1.0)), float(getattr(b, "transmission_depth", 0.0)), float(sss_rad[0]), float(sss_rad[1]),
                    float(sss_rad[2]), 0.0, 0.0, 0.0,
                ], dtype=np.float32)
                i16 = np.array([
                    diff_layer, norm_layer, rough_layer, metal_layer,
                    op_layer, emissive_layer, flags_int, diff_cs_int,
                    diff_uoff, norm_uoff, rough_uoff, metal_uoff,
                    op_uoff, emissive_uoff, orm_mask, 0,
                ], dtype=np.int32)
                uv8 = np.array([
                    float(uv_t[0]), float(uv_t[1]), float(uv_s[0]), float(uv_s[1]),
                    float(uv_r), 0.0, 0.0, 0.0,
                ], dtype=np.float32)
                p3d_i4 = np.array([p3d_mode, p3d_mask, p3d_flags, p3d_oct], dtype=np.int32)
                p3d_f16 = np.array([
                    float(p3d_freq[0]), float(p3d_freq[1]), float(p3d_freq[2]), float(p3d_jitter),
                    float(p3d_off[0]), float(p3d_off[1]), float(p3d_off[2]), float(p3d_lac),
                    float(p3d_amp[0]), float(p3d_amp[1]), float(p3d_amp[2]), float(p3d_dim),
                    float(p3d_piv), float(p3d_omin), float(p3d_omax), float(p3d_blend),
                ], dtype=np.float32)
                p3d_tri4 = np.array([tri_lx, tri_ly, tri_lz, p3d_upaxis], dtype=np.int32)
                mat_rows.append((f48, i16, uv8, p3d_i4, p3d_f16, p3d_tri4))

            batch_mat_ids[b_idx] = mid
            batch_bucket_ids[b_idx] = cur_bi

        if not mat_rows:
            mat_rows.append((
                np.zeros(48, dtype=np.float32),
                np.array([-1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0], dtype=np.int32),
                np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.zeros(4, dtype=np.int32),
                np.zeros(16, dtype=np.float32),
                np.array([-1, -1, -1, 1], dtype=np.int32),
            ))

        n_mats = len(mat_rows)
        raw_u32 = np.empty((n_mats, self.FLOATS_PER_MAT), dtype=np.uint32)
        for idx, (f48, i16, uv8, p3d_i4, p3d_f16, p3d_tri4) in enumerate(mat_rows):
            raw_u32[idx, :48] = f48.view(np.uint32)
            raw_u32[idx, 48:64] = i16.view(np.uint32)
            raw_u32[idx, 64:72] = uv8.view(np.uint32)
            raw_u32[idx, 72:76] = p3d_i4.view(np.uint32)
            raw_u32[idx, 76:92] = p3d_f16.view(np.uint32)
            raw_u32[idx, 92:96] = p3d_tri4.view(np.uint32)
        raw_contig = np.ascontiguousarray(raw_u32)

        if not self._ssbo:
            self._ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._ssbo)
        if raw_contig.nbytes > self._capacity_bytes:
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, raw_contig.nbytes, raw_contig, GL.GL_DYNAMIC_DRAW)
            self._capacity_bytes = raw_contig.nbytes
        else:
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, raw_contig.nbytes, raw_contig)

        udim_arr = np.ascontiguousarray(udim_lut, dtype=np.int32)
        if not self._udim_ssbo:
            self._udim_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._udim_ssbo)
        if udim_arr.nbytes > self._udim_capacity_bytes:
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, udim_arr.nbytes, udim_arr, GL.GL_DYNAMIC_DRAW)
            self._udim_capacity_bytes = udim_arr.nbytes
        else:
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, udim_arr.nbytes, udim_arr)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

        tex_arrays: List[int] = []
        norm_arrays: List[int] = []
        scalar_arrays: List[int] = []
        protect_tids: set = set()
        total_bucket_vram_bytes = 0
        for bi in range(len(color_buckets)):
            res_b, clamp_b, _ = bucket_meta[bi]
            for arr_list, paths_b, role_b, allow_r8_b in (
                (tex_arrays, color_buckets[bi], "color", False),
                (norm_arrays, norm_buckets[bi], "normal", False),
                (scalar_arrays, scalar_buckets[bi], "scalar", True),
            ):
                if paths_b:
                    tid = int(
                        TextureManager.get_texture_array(
                            paths_b,
                            max_dim=res_b,
                            clamp_edge=clamp_b,
                            allow_r8=allow_r8_b,
                            force_compressed=force_bc,
                            protect_tids=protect_tids,
                            role=role_b,
                        ) or 0
                    )
                    if tid > 0:
                        protect_tids.add(tid)
                    st_b = getattr(TextureManager, "last_array_upload_stats", None) or {}
                    total_bucket_vram_bytes += int(st_b.get("vram_bytes", 0) or 0)
                else:
                    tid = 0
                arr_list.append(tid)

        self.num_materials = n_mats
        self.batch_mat_ids = batch_mat_ids
        self.batch_bucket_ids = batch_bucket_ids
        self.bucket_tex_arrays = tex_arrays
        self.bucket_norm_arrays = norm_arrays
        self.bucket_scalar_arrays = scalar_arrays
        self.last_stats = {
            "unique_texture_count": int(unique_tex_count),
            "effective_res_cap": int(dyn_cap),
            "gl_max_array_texture_layers": int(gl_max_layers),
            "bucket_limit": int(bucket_limit),
            "num_buckets": int(len(color_buckets)),
            "bucket_layer_counts": [
                len(color_buckets[i]) + len(norm_buckets[i]) + len(scalar_buckets[i])
                for i in range(len(color_buckets))
            ],
            "bc7_layer_counts": [len(p) for p in color_buckets],
            "bc5_layer_counts": [len(p) for p in norm_buckets],
            "bc4_layer_counts": [len(p) for p in scalar_buckets],
            "force_bc": bool(force_bc),
            "estimated_vram_bytes": int(total_bucket_vram_bytes),
        }
        return self._ssbo


class LightSSBOManager:
    """Packs up to 512 RenderLightInfo objects into a std430 LightSSBO."""

    MAX_LIGHTS = 512
    # 9 x vec4 = 36 floats = 144 bytes per light
    FLOATS_PER_LIGHT = 36

    def __init__(self):
        self._ssbo: int = 0
        self._capacity_bytes: int = 0
        self.num_lights: int = 0
        self._last_upload_sig: Any = None

    def clear(self):
        if self._ssbo:
            try:
                GL.glDeleteBuffers(1, [self._ssbo])
            except Exception:
                pass
            self._ssbo = 0
        self._capacity_bytes = 0
        self.num_lights = 0
        self._last_upload_sig = None

    def upload(
        self,
        lights: List[RenderLightInfo],
        shadow_has: List[int],
        rect_tex_map: Optional[Dict[str, int]] = None,
        ies_row_map: Optional[Dict[str, int]] = None,
        shadow_slot_by_light_idx: Optional[Dict[int, int]] = None,
    ) -> int:
        n = min(len(lights), self.MAX_LIGHTS)
        sig_items = []
        for i in range(n):
            sl = lights[i]
            if shadow_slot_by_light_idx is not None:
                s_idx = shadow_slot_by_light_idx.get(i, -1)
                sh_slot = float(s_idx) if (0 <= s_idx < len(shadow_has) and shadow_has[s_idx] == 1) else -1.0
            else:
                sh_slot = float(i) if (i < 4 and i < len(shadow_has) and shadow_has[i] == 1) else -1.0
            is_virt = 1.0 if bool(getattr(sl, "is_dome_virtual", False)) else 0.0
            sh_col = getattr(sl, "shadow_color", (0.0, 0.0, 0.0))
            ft_col = getattr(sl, "cone_focus_tint", (0.0, 0.0, 0.0))
            tex_p = getattr(sl, "texture_file", None)
            rt_layer = float(rect_tex_map[tex_p]) if (rect_tex_map and tex_p and tex_p in rect_tex_map) else -1.0
            ies_p = getattr(sl, "ies_file", None)
            ies_slot = float(ies_row_map[ies_p]) if (ies_row_map and ies_p and ies_p in ies_row_map) else -1.0
            treat_f = 1.0 if (getattr(sl, "treat_as_point", False) or getattr(sl, "treat_as_line", False)) else 0.0
            sig_items.append((
                sl.position, sl.light_type, sl.direction, sl.intensity,
                sl.right, sl.size[0], sl.up, sl.size[1],
                sl.color, getattr(sl, "cone_angle", 180.0), getattr(sl, "cone_softness", 0.0),
                sh_slot, is_virt, getattr(sl, "cone_focus", 0.0),
                (sh_col[0], sh_col[1], sh_col[2]), getattr(sl, "diffuse", 1.0),
                getattr(sl, "specular", 1.0), rt_layer, ies_slot, treat_f,
                (ft_col[0], ft_col[1], ft_col[2]), getattr(sl, "radius", 0.0),
            ))
        sig = tuple(sig_items)
        if self._ssbo and self._last_upload_sig == sig:
            self.num_lights = n
            return self._ssbo

        buf = np.zeros((max(n, 1), self.FLOATS_PER_LIGHT), dtype=np.float32)
        for i in range(n):
            item = sig_items[i]
            buf[i, 0:3] = item[0]
            buf[i, 3] = float(item[1])
            buf[i, 4:7] = item[2]
            buf[i, 7] = float(item[3])
            buf[i, 8:11] = item[4]
            buf[i, 11] = float(item[5])
            buf[i, 12:15] = item[6]
            buf[i, 15] = float(item[7])
            buf[i, 16:19] = item[8]
            buf[i, 19] = float(item[9])
            buf[i, 20] = float(item[10])
            buf[i, 21] = float(item[11])
            buf[i, 22] = float(item[12])
            buf[i, 23] = float(item[13])
            buf[i, 24:27] = (float(item[14][0]), float(item[14][1]), float(item[14][2]))
            buf[i, 27] = float(item[15])
            buf[i, 28] = float(item[16])
            buf[i, 29] = float(item[17])
            buf[i, 30] = float(item[18])
            buf[i, 31] = float(item[19])
            buf[i, 32:35] = (float(item[20][0]), float(item[20][1]), float(item[20][2]))
            buf[i, 35] = float(item[21])

        arr = np.ascontiguousarray(buf, dtype=np.float32)
        if not self._ssbo:
            self._ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._ssbo)
        if arr.nbytes > self._capacity_bytes:
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, arr, GL.GL_DYNAMIC_DRAW)
            self._capacity_bytes = arr.nbytes
        else:
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, arr)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        self.num_lights = n
        self._last_upload_sig = sig
        return self._ssbo
