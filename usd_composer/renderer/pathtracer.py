"""GPU BVH Builder and Progressive Monte Carlo Path Tracer / RTX Pipeline."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from OpenGL import GL

_LOGGER = logging.getLogger(__name__)

from usd_composer.core.color_manager import ColorManager
from usd_composer.renderer.textures import TextureManager, _current_gl_ctx_id
from usd_composer.renderer.shaders.pathtracer_shader import (
    PathTracerShader,
    AtrousDenoiseShader,
    PathTracerDisplayShader,
)
from usd_composer.renderer.shaders.pathtracer_compute import PathTracerComputeShader
from usd_composer.renderer.oidn_denoiser import OIDNDenoiser
from usd_composer.renderer.material_compiler import CompiledMaterialIR, TextureSlotTable
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine, get_cuda_mem_info
from usd_composer.renderer.tlas_builder import PrototypeBLASCache, TwoLevelBVHBuilder

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None


class FlatBVHBuilder:
    """Flattens scene geometry batches and builds a CPU SAH/median BVH for GPU traversal."""

    @staticmethod
    def _compute_flat_normals(verts: np.ndarray) -> np.ndarray:
        """Computes per-triangle normalized geometric face normals repeated per vertex."""
        v_np = np.asarray(verts, dtype=np.float32)
        n_verts = len(v_np)
        if n_verts == 0:
            return np.zeros((0, 3), dtype=np.float32)
        n_tris = n_verts // 3
        if n_tris == 0:
            out = np.zeros((n_verts, 3), dtype=np.float32)
            out[:, 1] = 1.0
            return out
        tri = v_np[: n_tris * 3].reshape(n_tris, 3, 3)
        e1 = tri[:, 1, :] - tri[:, 0, :]
        e2 = tri[:, 2, :] - tri[:, 0, :]
        fn = np.cross(e1, e2)
        lengths = np.linalg.norm(fn, axis=1, keepdims=True)
        valid = lengths > 1e-8
        safe_len = np.where(valid, lengths, 1.0)
        fn = fn / safe_len
        fallback = np.zeros_like(fn)
        fallback[:, 1] = 1.0
        fn = np.where(valid, fn, fallback)
        n_out = np.repeat(fn, 3, axis=0).astype(np.float32)
        if n_tris * 3 < n_verts:
            pad = np.zeros((n_verts - n_tris * 3, 3), dtype=np.float32)
            pad[:, 1] = 1.0
            n_out = np.vstack([n_out, pad])
        return n_out

    @staticmethod
    def _compute_tri_tangents(verts: np.ndarray, uvs: np.ndarray) -> np.ndarray:
        """Computes per-triangle normalized tangents matching GprimBatchExtractor / PBRShader."""
        n_verts = len(verts)
        if n_verts == 0 or (n_verts % 3) != 0:
            return np.zeros((n_verts, 3), dtype=np.float32)
        if _NATIVE is not None and len(uvs) >= n_verts:
            return _NATIVE.compute_tri_tangents(
                np.ascontiguousarray(verts, dtype=np.float32),
                np.ascontiguousarray(uvs, dtype=np.float32),
            )
        v0 = verts[0::3]
        v1 = verts[1::3]
        v2 = verts[2::3]
        uv0 = uvs[0::3]
        uv1 = uvs[1::3]
        uv2 = uvs[2::3]
        e1 = v1 - v0
        e2 = v2 - v0
        duv1 = uv1 - uv0
        duv2 = uv2 - uv0
        det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
        det = np.where(np.abs(det) < 1e-8, 1.0, det)
        inv_det = 1.0 / det[:, np.newaxis]
        tan = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det
        t_len = np.linalg.norm(tan, axis=1, keepdims=True)
        t_len = np.where(t_len < 1e-8, 1.0, t_len)
        tan = tan / t_len
        return np.repeat(tan, 3, axis=0).astype(np.float32)

    @staticmethod
    def _surface_area(bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
        ext = np.maximum(bmax - bmin, np.float32(0.0))
        return 2.0 * (ext[..., 0] * ext[..., 1] + ext[..., 1] * ext[..., 2] + ext[..., 2] * ext[..., 0])

    @classmethod
    def _eval_sah_axis(
        cls,
        int_tris: np.ndarray,
        tri_node: np.ndarray,
        int_counts: np.ndarray,
        axis_per_node: np.ndarray,
        cmin_i: np.ndarray,
        cext_i: np.ndarray,
        tri_mins: np.ndarray,
        tri_maxs: np.ndarray,
        tri_cents: np.ndarray,
        bins: int = 8,
    ):
        """Evaluate 8-bin SAH cost across vectorized internal nodes for given axes."""
        I = len(int_counts)
        node_idx_ar = np.arange(I, dtype=np.int32)
        vals = tri_cents[int_tris, axis_per_node[tri_node]]
        origin = cmin_i[node_idx_ar, axis_per_node]
        scale = np.float32(bins) / np.maximum(cext_i[node_idx_ar, axis_per_node], np.float32(1e-8))
        bin_idx = np.clip(((vals - origin[tri_node]) * scale[tri_node]).astype(np.int32), 0, bins - 1)
        flat_bin = tri_node * bins + bin_idx

        perm = np.argsort(flat_bin, kind="quicksort")
        t_sorted = int_tris[perm]

        bin_cnt = np.bincount(flat_bin, minlength=I * bins).reshape(I, bins)
        flat_cnt = bin_cnt.ravel()
        nz = np.flatnonzero(flat_cnt)
        seg_ends = np.cumsum(flat_cnt)[nz]
        seg_starts = seg_ends - flat_cnt[nz]

        bin_min = np.full((I * bins, 3), np.float32(1e30), dtype=np.float32)
        bin_max = np.full((I * bins, 3), np.float32(-1e30), dtype=np.float32)
        bin_min[nz] = np.minimum.reduceat(tri_mins[t_sorted], seg_starts, axis=0)
        bin_max[nz] = np.maximum.reduceat(tri_maxs[t_sorted], seg_starts, axis=0)
        bin_min = bin_min.reshape(I, bins, 3)
        bin_max = bin_max.reshape(I, bins, 3)

        l_min = np.empty((I, bins - 1, 3), dtype=np.float32)
        l_max = np.empty((I, bins - 1, 3), dtype=np.float32)
        l_cnt = np.cumsum(bin_cnt, axis=1)[:, :-1]
        cur_min = bin_min[:, 0, :].copy()
        cur_max = bin_max[:, 0, :].copy()
        l_min[:, 0, :] = cur_min
        l_max[:, 0, :] = cur_max
        for b in range(1, bins - 1):
            cur_min = np.minimum(cur_min, bin_min[:, b, :])
            cur_max = np.maximum(cur_max, bin_max[:, b, :])
            l_min[:, b, :] = cur_min
            l_max[:, b, :] = cur_max

        r_min = np.empty((I, bins - 1, 3), dtype=np.float32)
        r_max = np.empty((I, bins - 1, 3), dtype=np.float32)
        r_cnt = int_counts[:, None] - l_cnt
        cur_min = bin_min[:, bins - 1, :].copy()
        cur_max = bin_max[:, bins - 1, :].copy()
        r_min[:, bins - 2, :] = cur_min
        r_max[:, bins - 2, :] = cur_max
        for b in range(bins - 2, 0, -1):
            cur_min = np.minimum(cur_min, bin_min[:, b, :])
            cur_max = np.maximum(cur_max, bin_max[:, b, :])
            r_min[:, b - 1, :] = cur_min
            r_max[:, b - 1, :] = cur_max

        l_sa = np.where(l_cnt > 0, cls._surface_area(l_min, l_max), 0.0)
        r_sa = np.where(r_cnt > 0, cls._surface_area(r_min, r_max), 0.0)
        sah_cost = l_cnt * l_sa + r_cnt * r_sa
        sah_cost[(l_cnt == 0) | (r_cnt == 0)] = 1e38

        best_plane = np.argmin(sah_cost, axis=1)
        best_cost = sah_cost[node_idx_ar, best_plane]
        best_lcnt = l_cnt[node_idx_ar, best_plane]
        return best_cost, best_plane, best_lcnt, t_sorted

    @classmethod
    def _build_sah_bvh(
        cls,
        tri_mins: np.ndarray,
        tri_maxs: np.ndarray,
        tri_cents: np.ndarray,
        max_leaf: int = 4,
    ):
        """Build a high-speed single-sort 51-bit Morton LBVH with bottom-up AABB refit (~14x faster than multi-sort SAH)."""
        bvh_arr, order, num_nodes, _, _ = cls._build_sah_bvh_with_meta(
            tri_mins, tri_maxs, tri_cents, max_leaf=max_leaf
        )
        return bvh_arr, order, num_nodes

    @classmethod
    def _build_sah_bvh_with_meta(
        cls,
        tri_mins: np.ndarray,
        tri_maxs: np.ndarray,
        tri_cents: np.ndarray,
        max_leaf: int = 4,
    ):
        """Build LBVH and also return (leaf_node_ids, reversed_level_node_ids) for GPU bottom-up refit."""
        num_tris = len(tri_mins)
        if num_tris == 0:
            empty_i = np.zeros((0,), dtype=np.int32)
            return np.zeros((0, 4), dtype=np.float32), empty_i, 0, empty_i, []
        if _NATIVE is not None:
            return _NATIVE.build_lbvh_with_meta(
                np.ascontiguousarray(tri_mins, dtype=np.float32),
                np.ascontiguousarray(tri_maxs, dtype=np.float32),
                np.ascontiguousarray(tri_cents, dtype=np.float32),
                int(max_leaf),
            )

        max_leaf = int(max_leaf)
        max_depth = 28
        max_nodes = max(1, 2 * num_tris)
        out_min = np.empty((max_nodes, 3), dtype=np.float32)
        out_max = np.empty((max_nodes, 3), dtype=np.float32)
        out_p0 = np.empty((max_nodes,), dtype=np.float32)
        out_p1 = np.empty((max_nodes,), dtype=np.float32)

        if num_tris <= max_leaf:
            out_min[0] = tri_mins.min(axis=0)
            out_max[0] = tri_maxs.max(axis=0)
            out_p0[0] = 0.0
            out_p1[0] = float(num_tris)
            bvh_arr = np.empty((2, 4), dtype=np.float32)
            bvh_arr[0, :3] = out_min[0]; bvh_arr[0, 3] = out_p0[0]
            bvh_arr[1, :3] = out_max[0]; bvh_arr[1, 3] = out_p1[0]
            return bvh_arr, np.arange(num_tris, dtype=np.int32), 1, np.array([0], dtype=np.int32), []

        cmin = tri_cents.min(axis=0)
        cext = np.maximum(tri_cents.max(axis=0) - cmin, np.float32(1e-6))
        norm_c = np.clip((tri_cents - cmin) / cext, 0.0, 0.99999)
        q = (norm_c * np.float32(131071.0)).astype(np.uint64)

        lut = getattr(cls, "_morton_lut9", None)
        if lut is None:
            lut = np.zeros(512, dtype=np.uint64)
            ar512 = np.arange(512, dtype=np.uint64)
            for b in range(9):
                lut |= (((ar512 >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b))
            cls._morton_lut9 = lut

        def _spread17(x):
            return lut[x & np.uint64(511)] | (lut[(x >> np.uint64(9)) & np.uint64(511)] << np.uint64(27))

        codes = _spread17(q[:, 0]) | (_spread17(q[:, 1]) << np.uint64(1)) | (_spread17(q[:, 2]) << np.uint64(2))
        order = np.argsort(codes, kind="quicksort").astype(np.int32)
        sc = codes[order]

        node_ids = np.array([0], dtype=np.int32)
        starts = np.array([0], dtype=np.int32)
        ends = np.array([num_tris], dtype=np.int32)
        next_free_id = 1
        levels = []
        leaf_nids_all, leaf_starts_all = [], []
        depth = 0
        one64 = np.uint64(1)

        while len(node_ids) > 0:
            cnts = ends - starts
            is_leaf = np.ones((len(node_ids),), dtype=bool) if depth >= max_depth else (cnts <= max_leaf)
            if np.any(is_leaf):
                ln = node_ids[is_leaf]
                ls = starts[is_leaf]
                lc = cnts[is_leaf]
                out_p0[ln] = ls.astype(np.float32)
                out_p1[ln] = lc.astype(np.float32)
                leaf_nids_all.append(ln)
                leaf_starts_all.append(ls)
            if np.all(is_leaf):
                break

            im = ~is_leaf
            inids = node_ids[im]
            ist = starts[im]
            ien = ends[im]
            cf = sc[ist]
            cl = sc[ien - 1]
            same = (cf == cl)
            diff = np.where(same, one64, cf ^ cl)
            _, exp = np.frexp(diff.astype(np.float64))
            bit_pos = np.maximum(exp - 1, 0).astype(np.uint64)
            mask_b = one64 << bit_pos
            target = (cf & (~((mask_b << one64) - one64))) | mask_b

            lo = ist.copy()
            hi = ien.copy()
            while True:
                if int((hi - lo).max()) <= 1:
                    break
                mid = (lo + hi) >> 1
                go_r = sc[mid] < target
                lo = np.where(go_r, mid + 1, lo)
                hi = np.where(go_r, hi, mid)
            splits = lo
            bad = same | (splits <= ist) | (splits >= ien)
            if np.any(bad):
                splits = np.where(bad, (ist + ien) >> 1, splits)

            I = len(inids)
            l_ids = np.arange(next_free_id, next_free_id + 2 * I, 2, dtype=np.int32)
            r_ids = l_ids + 1
            next_free_id += 2 * I
            out_p0[inids] = l_ids.astype(np.float32)
            out_p1[inids] = (-r_ids).astype(np.float32)
            levels.append((inids, l_ids, r_ids))

            node_ids = np.empty((2 * I,), dtype=np.int32)
            node_ids[0::2] = l_ids
            node_ids[1::2] = r_ids
            starts = np.empty((2 * I,), dtype=np.int32)
            starts[0::2] = ist
            starts[1::2] = splits
            ends = np.empty((2 * I,), dtype=np.int32)
            ends[0::2] = splits
            ends[1::2] = ien
            depth += 1

        ord_mins = tri_mins[order]
        ord_maxs = tri_maxs[order]
        all_ln = np.concatenate(leaf_nids_all) if len(leaf_nids_all) > 1 else leaf_nids_all[0]
        all_ls = np.concatenate(leaf_starts_all) if len(leaf_starts_all) > 1 else leaf_starts_all[0]
        ls_perm = np.argsort(all_ls, kind="quicksort")
        sorted_ln = all_ln[ls_perm]
        sorted_ls = all_ls[ls_perm]
        out_min[sorted_ln] = np.minimum.reduceat(ord_mins, sorted_ls, axis=0)
        out_max[sorted_ln] = np.maximum.reduceat(ord_maxs, sorted_ls, axis=0)
        for pn, ln, rn in reversed(levels):
            out_min[pn] = np.minimum(out_min[ln], out_min[rn])
            out_max[pn] = np.maximum(out_max[ln], out_max[rn])

        num_nodes = next_free_id
        bvh_arr = np.empty((num_nodes * 2, 4), dtype=np.float32)
        bvh_arr[0::2, :3] = out_min[:num_nodes]
        bvh_arr[0::2, 3] = out_p0[:num_nodes]
        bvh_arr[1::2, :3] = out_max[:num_nodes]
        bvh_arr[1::2, 3] = out_p1[:num_nodes]
        rev_levels = [np.ascontiguousarray(pn, dtype=np.int32) for pn, _, _ in reversed(levels)]
        return bvh_arr, order, num_nodes, np.ascontiguousarray(sorted_ln, dtype=np.int32), rev_levels

    @classmethod
    def build(
        cls,
        batches: Sequence[Any],
        active_purposes: Optional[set] = None,
        include_uvs: bool = False,
        exclude_proxy: bool = False,
        tex_limit_diff: int = 64,
        tex_limit_norm: int = 32,
        tex_limit_rough: int = 32,
        tex_limit_opacity: int = 32,
        opacity_paths_out: Optional[List[str]] = None,
        seed_tex_paths: Optional[Tuple[List[str], List[str], List[str], List[str]]] = None,
    ):
        """Flattens batches into triangle buffers and constructs a linear BVH.

        When ``include_uvs=False`` (default), preserves the 6-tuple return:
            (bvh_arr, tris_v, tris_n, tris_m, num_nodes, num_tris)
        When ``include_uvs=True``, returns 10-tuple with tangents, UVs packed in
        verts.w / norms.w, 9-texel MaterialX/OpenPBR material properties, and texture slots:
            (bvh_arr, tris_v4, tris_n4, tris_t4, tris_mats9,
             num_nodes, num_tris, diff_paths, norm_paths, rough_paths)
        """
        slots = TextureSlotTable(
            tex_limit_diff, tex_limit_norm, tex_limit_rough, tex_limit_opacity, seed_paths=seed_tex_paths
        )
        diff_paths = slots.diff_paths
        norm_paths = slots.norm_paths
        rough_paths = slots.rough_paths
        opacity_paths = slots.opacity_paths

        all_v: List[np.ndarray] = []
        all_n: List[np.ndarray] = []
        all_t: List[np.ndarray] = []
        all_h: List[np.ndarray] = []
        all_uv: List[np.ndarray] = []
        all_m0: List[np.ndarray] = []
        all_m1: List[np.ndarray] = []
        all_m2: List[np.ndarray] = []
        all_m3: List[np.ndarray] = []
        all_m4: List[np.ndarray] = []
        all_m5: List[np.ndarray] = []
        all_m6: List[np.ndarray] = []
        all_m7: List[np.ndarray] = []
        all_m8: List[np.ndarray] = []

        purposes = set(active_purposes) if active_purposes else {"default", "render"}
        if exclude_proxy:
            purposes.discard("proxy")

        for batch in batches or ():
            b_purp = getattr(batch, "purpose", "default")
            if exclude_proxy and b_purp == "proxy":
                continue
            if b_purp not in purposes:
                continue
            verts = getattr(batch, "vertices", None)
            if verts is None:
                verts = getattr(batch, "verts", None)
            if verts is None or len(verts) < 3 or (len(verts) % 3) != 0:
                continue

            v_np = np.asarray(verts, dtype=np.float32)
            n_src = getattr(batch, "smooth_normals", None)
            if n_src is None:
                n_src = getattr(batch, "smooth_norms", None)
            if n_src is None or len(n_src) != len(v_np):
                n_src = getattr(batch, "flat_normals", None)
            if n_src is None:
                n_src = getattr(batch, "flat_norms", None)
            if n_src is None or len(n_src) != len(v_np):
                e1 = v_np[1::3] - v_np[0::3]
                e2 = v_np[2::3] - v_np[0::3]
                fn = np.cross(e1, e2)
                fl = np.linalg.norm(fn, axis=1, keepdims=True)
                fl = np.where(fl < 1e-8, 1.0, fl)
                n_np = np.repeat(fn / fl, 3, axis=0).astype(np.float32)
            else:
                n_np = np.asarray(n_src, dtype=np.float32)

            uv_src = getattr(batch, "uvs", None)
            if uv_src is not None and len(uv_src) == len(v_np):
                uv_np = np.asarray(uv_src, dtype=np.float32)
            else:
                uv_np = np.zeros((len(v_np), 2), dtype=np.float32)

            t_src = getattr(batch, "tangents", None)
            if t_src is not None and len(t_src) == len(v_np):
                t_np = np.asarray(t_src, dtype=np.float32)
            else:
                t_np = cls._compute_tri_tangents(v_np, uv_np)

            h_src = getattr(batch, "tangent_signs", None)
            if h_src is not None and len(h_src) == len(v_np):
                h_np = np.asarray(h_src, dtype=np.float32).reshape(-1, 1)
            else:
                h_np = np.ones((len(v_np), 1), dtype=np.float32)

            d_slot, n_slot, r_slot, op_slot = slots.assign_for_batch(batch)

            inst_mats = getattr(batch, "instance_matrices", None)
            if inst_mats is not None and len(inst_mats) > 0:
                mats = [np.asarray(m, dtype=np.float32).reshape(4, 4) for m in inst_mats]
            else:
                tm = getattr(batch, "transform_matrix", None)
                if tm is None:
                    tm = getattr(batch, "world_matrix", None)
                if tm is not None:
                    mats = [np.asarray(tm, dtype=np.float32).reshape(4, 4)]
                else:
                    mats = [np.eye(4, dtype=np.float32)]

            num_batch_tris = len(v_np) // 3
            mat9_row = CompiledMaterialIR.from_batch(batch).to_mat9(d_slot, n_slot, r_slot, op_slot)
            eye3 = np.eye(3, dtype=np.float32)
            zero3 = np.zeros(3, dtype=np.float32)

            for mat in mats:
                # USD / Gf.Matrix4d row-vector convention: world = local @ mat
                m33 = mat[:3, :3]
                trans_v = mat[3, :3]
                is_ident_rot = bool(np.allclose(m33, eye3, atol=1e-6))
                if is_ident_rot:
                    wv = v_np if np.allclose(trans_v, zero3, atol=1e-6) else (v_np + trans_v)
                    wn = n_np
                    wt = t_np
                else:
                    wv = v_np @ m33 + trans_v
                    g_mat = m33 @ m33.T
                    s2 = float(g_mat[0, 0])
                    if s2 > 1e-12 and float(np.max(np.abs(g_mat - s2 * eye3))) <= max(1e-4, 1e-4 * s2):
                        # Rigid rotation + uniform scale preserves unit normals/tangents with zero sqrt!
                        u_m33 = m33 * np.float32(s2 ** -0.5)
                        wn = n_np @ u_m33
                        wt = t_np @ u_m33
                    else:
                        try:
                            nmat = np.linalg.inv(m33).T.astype(np.float32)
                        except np.linalg.LinAlgError:
                            nmat = m33
                        wn = n_np @ nmat
                        nl = np.linalg.norm(wn, axis=1, keepdims=True)
                        wn = wn / np.where(nl < 1e-8, 1.0, nl)

                        wt = t_np @ m33
                        tl = np.linalg.norm(wt, axis=1, keepdims=True)
                        wt = wt / np.where(tl < 1e-8, 1.0, tl)

                all_v.append(np.ascontiguousarray(wv, dtype=np.float32))
                all_n.append(np.ascontiguousarray(wn, dtype=np.float32))
                all_t.append(np.ascontiguousarray(wt, dtype=np.float32))
                all_h.append(h_np)
                all_uv.append(uv_np)
                all_m0.append(mat9_row)
                all_m1.append(num_batch_tris)

        if not all_v:
            empty_bvh = np.zeros((0, 4), dtype=np.float32)
            if not include_uvs:
                return (
                    empty_bvh,
                    np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 4), dtype=np.float32),
                    0,
                    0,
                )
            return (
                empty_bvh,
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
                0,
                0,
                [],
                [],
                [],
            )

        verts_cat = np.concatenate(all_v, axis=0)
        norms_cat = np.concatenate(all_n, axis=0)
        tans_cat = np.concatenate(all_t, axis=0)
        h_cat = np.concatenate(all_h, axis=0)
        uvs_cat = np.concatenate(all_uv, axis=0)
        batch_mat9 = np.stack(all_m0, axis=0)  # (N_draws, 9, 4)
        tri_counts = np.asarray(all_m1, dtype=np.int32)
        draw_of_tri = np.repeat(np.arange(len(all_m1), dtype=np.int32), tri_counts)

        num_tris = len(verts_cat) // 3
        tri_verts = verts_cat.reshape(num_tris, 3, 3)
        v0, v1, v2 = tri_verts[:, 0, :], tri_verts[:, 1, :], tri_verts[:, 2, :]
        tri_mins = np.minimum(np.minimum(v0, v1), v2) - np.float32(1e-4)
        tri_maxs = np.maximum(np.maximum(v0, v1), v2) + np.float32(1e-4)
        tri_cents = np.float32(0.5) * (tri_mins + tri_maxs)

        bvh_arr, order, num_nodes = cls._build_sah_bvh(tri_mins, tri_maxs, tri_cents)

        # Reorder triangle data by BVH leaf order
        ord_draws = draw_of_tri[order]

        if not include_uvs:
            v_ord = np.ascontiguousarray(verts_cat.reshape(num_tris, 3, 3)[order].reshape(-1, 3))
            n_ord = np.ascontiguousarray(norms_cat.reshape(num_tris, 3, 3)[order].reshape(-1, 3))
            m0_ord = batch_mat9[ord_draws, 0, :]
            return bvh_arr, v_ord, n_ord, m0_ord, num_nodes, num_tris

        tris_v4_in = np.empty((len(verts_cat), 4), dtype=np.float32)
        tris_v4_in[:, :3] = verts_cat
        tris_v4_in[:, 3] = uvs_cat[:, 0]
        tris_n4_in = np.empty((len(norms_cat), 4), dtype=np.float32)
        tris_n4_in[:, :3] = norms_cat
        tris_n4_in[:, 3] = uvs_cat[:, 1]
        tris_t4_in = np.empty((len(tans_cat), 4), dtype=np.float32)
        tris_t4_in[:, :3] = tans_cat
        tris_t4_in[:, 3] = h_cat.reshape(-1)

        tris_v4 = np.ascontiguousarray(tris_v4_in.reshape(num_tris, 3, 4)[order].reshape(-1, 4))
        tris_n4 = np.ascontiguousarray(tris_n4_in.reshape(num_tris, 3, 4)[order].reshape(-1, 4))
        tris_t4 = np.ascontiguousarray(tris_t4_in.reshape(num_tris, 3, 4)[order].reshape(-1, 4))

        tris_mats9 = np.ascontiguousarray(batch_mat9[ord_draws], dtype=np.float32).reshape(-1, 4)

        if opacity_paths_out is not None:
            opacity_paths_out[:] = opacity_paths

        return (
            bvh_arr,
            tris_v4,
            tris_n4,
            tris_t4,
            tris_mats9,
            num_nodes,
            num_tris,
            diff_paths,
            norm_paths,
            rough_paths,
        )

    @classmethod
    def _collect_tex_seed(
        cls,
        batches: Sequence[Any],
        active_purposes: Optional[set] = None,
        exclude_proxy: bool = True,
        tex_limit_diff: int = 64,
        tex_limit_norm: int = 32,
        tex_limit_rough: int = 32,
        tex_limit_opacity: int = 32,
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Builds unified texture slot tables across static and dynamic batch subsets."""
        purposes = set(active_purposes) if active_purposes else {"default", "render"}
        if exclude_proxy:
            purposes.discard("proxy")
        dp: List[str] = []
        np_l: List[str] = []
        rp: List[str] = []
        op: List[str] = []
        dm: Dict[str, int] = {}
        nm: Dict[str, int] = {}
        rm: Dict[str, int] = {}
        om: Dict[str, int] = {}

        def _add(p: Optional[str], lst: List[str], mp: Dict[str, int], lim: int):
            if p and p not in mp and len(lst) < lim:
                mp[p] = len(lst)
                lst.append(p)

        for batch in batches or ():
            bp = getattr(batch, "purpose", "default")
            if (exclude_proxy and bp == "proxy") or (bp not in purposes):
                continue
            _add(getattr(batch, "diffuse_tex_path", None) or getattr(batch, "albedo_tex_path", None), dp, dm, tex_limit_diff)
            _add(getattr(batch, "normal_tex_path", None) or getattr(batch, "normal_map_path", None), np_l, nm, tex_limit_norm)
            _add(getattr(batch, "roughness_tex_path", None) or getattr(batch, "roughness_map_path", None), rp, rm, tex_limit_rough)
            _add(getattr(batch, "opacity_tex_path", None), op, om, tex_limit_opacity)
        return dp, np_l, rp, op

    @classmethod
    def build_split(
        cls,
        batches: Sequence[Any],
        active_purposes: Optional[set],
        target_path: str,
        exclude_proxy: bool = True,
        tex_limit_diff: int = 64,
        tex_limit_norm: int = 32,
        tex_limit_rough: int = 32,
        tex_limit_opacity: int = 32,
    ) -> Tuple[tuple, List[str], int, int, int]:
        """Builds a split (static + moving subtree) BVH so interactive transforms only update a mat4 uniform."""
        prefix = target_path.rstrip("/") + "/"
        static_batches: List[Any] = []
        dyn_batches: List[Any] = []
        for b in batches or ():
            bp = getattr(b, "prim_path", "") or ""
            if bp == target_path or bp.startswith(prefix):
                dyn_batches.append(b)
            else:
                static_batches.append(b)

        seed = cls._collect_tex_seed(
            batches,
            active_purposes=active_purposes,
            exclude_proxy=exclude_proxy,
            tex_limit_diff=tex_limit_diff,
            tex_limit_norm=tex_limit_norm,
            tex_limit_rough=tex_limit_rough,
            tex_limit_opacity=tex_limit_opacity,
        )
        op_all: List[str] = list(seed[3])
        if not dyn_batches:
            op_s: List[str] = []
            res_s = cls.build(
                static_batches,
                active_purposes=active_purposes,
                include_uvs=True,
                exclude_proxy=exclude_proxy,
                tex_limit_diff=tex_limit_diff,
                tex_limit_norm=tex_limit_norm,
                tex_limit_rough=tex_limit_rough,
                tex_limit_opacity=tex_limit_opacity,
                opacity_paths_out=op_s,
                seed_tex_paths=seed,
            )
            return res_s, op_s, int(res_s[5]), -1, 0

        if not static_batches:
            op_d: List[str] = []
            res_d = cls.build(
                dyn_batches,
                active_purposes=active_purposes,
                include_uvs=True,
                exclude_proxy=exclude_proxy,
                tex_limit_diff=tex_limit_diff,
                tex_limit_norm=tex_limit_norm,
                tex_limit_rough=tex_limit_rough,
                tex_limit_opacity=tex_limit_opacity,
                opacity_paths_out=op_d,
                seed_tex_paths=seed,
            )
            return res_d, op_d, 0, 0, 0

        op_s_out: List[str] = []
        res_s = cls.build(
            static_batches,
            active_purposes=active_purposes,
            include_uvs=True,
            exclude_proxy=exclude_proxy,
            tex_limit_diff=tex_limit_diff,
            tex_limit_norm=tex_limit_norm,
            tex_limit_rough=tex_limit_rough,
            tex_limit_opacity=tex_limit_opacity,
            opacity_paths_out=op_s_out,
            seed_tex_paths=seed,
        )
        op_d_out: List[str] = []
        res_d = cls.build(
            dyn_batches,
            active_purposes=active_purposes,
            include_uvs=True,
            exclude_proxy=exclude_proxy,
            tex_limit_diff=tex_limit_diff,
            tex_limit_norm=tex_limit_norm,
            tex_limit_rough=tex_limit_rough,
            tex_limit_opacity=tex_limit_opacity,
            opacity_paths_out=op_d_out,
            seed_tex_paths=seed,
        )

        n_s = int(res_s[5])
        t_s = int(res_s[6])
        n_d = int(res_d[5])
        t_d = int(res_d[6])
        if t_d <= 0 or n_d <= 0:
            return res_s, op_s_out, n_s, -1, 0
        if t_s <= 0 or n_s <= 0:
            return res_d, op_d_out, 0, 0, 0

        bvh_d = np.array(res_d[0], dtype=np.float32, copy=True)
        is_leaf = bvh_d[1::2, 3] > 0.0
        is_int = ~is_leaf
        if np.any(is_leaf):
            bvh_d[0::2, 3][is_leaf] += np.float32(t_s)
        if np.any(is_int):
            bvh_d[0::2, 3][is_int] += np.float32(n_s)
            bvh_d[1::2, 3][is_int] -= np.float32(n_s)

        bvh_all = np.concatenate([res_s[0], bvh_d], axis=0)
        v4_all = np.concatenate([res_s[1], res_d[1]], axis=0)
        n4_all = np.concatenate([res_s[2], res_d[2]], axis=0)
        t4_all = np.concatenate([res_s[3], res_d[3]], axis=0)
        mats_all = np.concatenate([res_s[4], res_d[4]], axis=0)
        merged = (
            bvh_all,
            v4_all,
            n4_all,
            t4_all,
            mats_all,
            n_s + n_d,
            t_s + t_d,
            list(seed[0]),
            list(seed[1]),
            list(seed[2]),
        )
        return merged, op_all, n_s, n_s, t_s


class GPUPathTracer:
    """Progressive OpenGL 3.3 Path Tracer with MRT À-Trous Denoiser and OCIO Display."""

    def __init__(self):
        self.pt_shader = PathTracerShader()
        self.compute_shader = PathTracerComputeShader()
        self.prefer_compute: bool = False
        self.prefer_optix: bool = True
        self._optix_engine: Optional[OptixPathTracerEngine] = None
        self._optix_active: bool = False
        self.denoise_shader = AtrousDenoiseShader()
        self.oidn_denoiser = OIDNDenoiser()
        self.display_shader = PathTracerDisplayShader()

        self.max_samples: int = 128
        self.max_bounces: int = 3
        self.interactive_scale: float = 0.5
        self.firefly_clamp: float = 10.0
        self.rtx_samples_per_frame: int = 1
        self.rtx_enable_denoiser: bool = True
        self.rtx_denoiser_mode: str = "auto"  # "auto" (SVGF + OIDN AI) | "svgf" | "oidn"
        self.rtx_enable_restir: bool = True
        self.adaptive_sampling: bool = True
        self.adaptive_min_samples: int = 24
        self.adaptive_threshold: float = 0.015
        self.is_converged: bool = False
        self.rtx_vram_guard_active: bool = False
        self.rtx_vram_guard_reason: str = ""
        self.rtx_vram_scale_cap: float = 1.0
        self._rtx_oidn_cuda_safe: bool = True

        # Render Resolution & Gate Settings
        self.render_resolution_mode: str = "viewport"  # "viewport" | "fixed"
        self.fixed_width: int = 1920
        self.fixed_height: int = 1080
        self.render_res_scale: float = 1.0  # 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125
        self.last_rt_width: int = 0
        self.last_rt_height: int = 0

        # Progressive Render Frame Timer (elapsed since last camera move / reset)
        self._render_start_time: float = 0.0
        self.render_elapsed_s: float = 0.0
        self._render_timer_done: bool = False

        self.sample_count: int = 0
        self._scene_dirty: bool = True
        self._material_dirty: bool = True
        self._temporal_reset_pending: bool = False
        self._interactive_active: bool = False
        self._last_vp_mat: Optional[bytes] = None
        self._last_light_state: Optional[tuple] = None
        self._last_gpu_ms: float = 0.0
        self._q_time: List[int] = [0, 0]
        self._q_any: List[int] = [0, 0]
        self._q_active: List[bool] = [False, False]
        self._q_idx: int = 0

        # Geometry TBOs & Compute SSBOs
        self._tbo_bufs: List[int] = []
        self._tbo_texs: List[int] = []
        self._ssbo_bufs: List[int] = []
        self._inst_tbo_buf: int = 0
        self._inst_tbo_tex: int = 0
        self._inst_ssbo: int = 0
        self._use_tlas: bool = False
        self._blas_cache = PrototypeBLASCache()
        self._refit_meta: Optional[Dict[str, Any]] = None
        self._refit_ssbos: List[int] = []
        self._last_gpu_refit_count: int = 0
        self._stats_ssbos: List[int] = [0, 0]
        self._q_used_compute: List[bool] = [False, False]
        self._num_nodes: int = 0
        self._num_tris: int = 0
        self._diff_paths: List[str] = []
        self._norm_paths: List[str] = []
        self._rough_paths: List[str] = []
        self._opacity_paths: List[str] = []
        self._udim_lut: List[int] = [1, 1, -1, -1]
        self._udim_ssbo: int = 0

        # Dual-slot MRT Accumulation FBOs (slot 0=full, slot 1=interactive)
        self._fbo_slots: Dict[int, Dict[str, Any]] = {}
        self._fbo_ids: List[int] = [0, 0]
        self._tex_accum: List[int] = [0, 0]
        self._tex_gbuf: List[int] = [0, 0]
        self._tex_albedo: List[int] = [0, 0]
        self._denoise_fbos: List[int] = [0, 0]
        self._denoise_texs: List[int] = [0, 0]
        self._oidn_tex: int = 0
        self._oidn_gen: int = 0
        self._oidn_tex_valid: bool = False
        self._oidn_last_sample: int = -1
        self._oidn_last_submitted_sample: int = -1
        self._fbo_w: int = 0
        self._fbo_h: int = 0
        self._ping_idx: int = 0

        # Fullscreen quad VBO & async BVH builder state
        self._quad_vbo: Optional[int] = None
        self._bvh_lock = threading.Lock()
        self._bvh_thread: Optional[threading.Thread] = None
        self._bvh_result: Optional[tuple] = None
        self._bvh_building: bool = False
        self._bvh_gen: int = 0
        self._uploaded_geom_sig: Optional[tuple] = None
        self._uploaded_mat_sig: Optional[tuple] = None
        self._building_geom_sig: Optional[tuple] = None
        self.bvh_rebuilds: int = 0
        self.last_render_ms: float = 0.0
        self._static_num_nodes: int = 0
        self._dyn_bvh_root: int = -1
        self._dyn_tri_start: int = 0
        self._dyn_target_path: Optional[str] = None
        self._dyn_ref_mat: Optional[np.ndarray] = None
        self._dyn_inv_ref_mat: Optional[np.ndarray] = None
        self._dyn_world_col: np.ndarray = np.eye(4, dtype=np.float32)
        self._dyn_inv_col: np.ndarray = np.eye(4, dtype=np.float32)
        self._dyn_norm_col: np.ndarray = np.eye(3, dtype=np.float32)
        self._dyn_splitting_path: Optional[str] = None
        self._pending_transform_request: Optional[Tuple[str, np.ndarray]] = None

    def is_bvh_building(self) -> bool:
        return bool(self._bvh_building)

    def _invalidate_oidn(self):
        self._oidn_gen = self.oidn_denoiser.invalidate()
        self._oidn_tex_valid = False
        self._oidn_last_sample = -1
        self._oidn_last_submitted_sample = -1

    def get_active_denoiser_label(self) -> str:
        if not self.rtx_enable_denoiser:
            return "Off"
        if self.rtx_denoiser_mode == "svgf":
            return "GPU SVGF"
        if self.oidn_denoiser._ensure_device():
            if self.rtx_denoiser_mode == "auto":
                return f"Auto ({self.oidn_denoiser.backend_label})"
            return self.oidn_denoiser.backend_label
        return "GPU SVGF"

    def _reset_dyn_transform(self):
        self._static_num_nodes = int(self._num_nodes)
        self._dyn_bvh_root = -1
        self._dyn_tri_start = 0
        self._dyn_target_path = None
        self._dyn_ref_mat = None
        self._dyn_inv_ref_mat = None
        self._dyn_world_col = np.eye(4, dtype=np.float32)
        self._dyn_inv_col = np.eye(4, dtype=np.float32)
        self._dyn_norm_col = np.eye(3, dtype=np.float32)
        self._dyn_splitting_path = None
        self._pending_transform_request = None

    def _update_dyn_matrices(self, world_mat: np.ndarray):
        if self._dyn_inv_ref_mat is None:
            return
        cur_m = np.asarray(world_mat, dtype=np.float32).reshape(4, 4)
        delta_usd = (self._dyn_inv_ref_mat @ cur_m).astype(np.float32)
        try:
            inv_delta_usd = np.linalg.inv(delta_usd).astype(np.float32)
        except np.linalg.LinAlgError:
            inv_delta_usd = np.linalg.pinv(delta_usd).astype(np.float32)
        self._dyn_world_col = np.ascontiguousarray(delta_usd.T, dtype=np.float32)
        self._dyn_inv_col = np.ascontiguousarray(inv_delta_usd.T, dtype=np.float32)
        m3 = delta_usd[:3, :3]
        try:
            self._dyn_norm_col = np.ascontiguousarray(np.linalg.inv(m3), dtype=np.float32)
        except np.linalg.LinAlgError:
            self._dyn_norm_col = np.eye(3, dtype=np.float32)

    def mark_scene_dirty(self):
        self._scene_dirty = True
        self._material_dirty = True
        self._uploaded_geom_sig = None
        self._uploaded_mat_sig = None
        self._building_geom_sig = None
        self.sample_count = 0
        self.is_converged = False
        self._q_active = [False, False]
        self._render_start_time = 0.0
        self.render_elapsed_s = 0.0
        self._render_timer_done = False
        self._invalidate_oidn()
        with self._bvh_lock:
            self._bvh_gen += 1
            self._bvh_result = None
            self._bvh_building = False
        self._reset_dyn_transform()

    @staticmethod
    def _freeze_sig_val(v: Any) -> Any:
        if isinstance(v, float):
            return round(float(v), 5)
        if isinstance(v, (int, bool, str, bytes)) or v is None:
            return v
        if isinstance(v, dict):
            return tuple(sorted((str(k), GPUPathTracer._freeze_sig_val(val)) for k, val in v.items()))
        if isinstance(v, (list, tuple, set, frozenset)):
            seq = [GPUPathTracer._freeze_sig_val(x) for x in v]
            return tuple(sorted(seq) if isinstance(v, (set, frozenset)) else seq)
        if hasattr(v, "__len__"):
            try:
                return tuple(GPUPathTracer._freeze_sig_val(x) for x in v)
            except Exception as _exc:
                _LOGGER.debug("Signature tuple freeze fallback for %s: %s", type(v).__name__, _exc)
        return str(v)

    @staticmethod
    def _compute_bvh_geom_sig(batches: Sequence[Any], purposes: set) -> tuple:
        """Pure geometry + transform + purpose signature for BVH/GAS lifetime."""
        p_sig = tuple(sorted(str(p) for p in purposes))
        b_sigs = []
        for b in batches:
            v = getattr(b, "vertices", None)
            n_v = int(len(v)) if v is not None else 0
            if n_v > 0:
                stride = max(1, n_v // 16)
                v_samp = v[0::stride]
                v_tag = (
                    n_v,
                    round(float(v_samp.sum()), 4),
                    round(float(np.abs(v_samp).sum()), 4),
                    round(float(v[-1].sum()), 4),
                )
            else:
                v_tag = (0, 0.0, 0.0, 0.0)
            nrm = getattr(b, "smooth_normals", None)
            if nrm is None:
                nrm = getattr(b, "normals", None)
            n_tag = (int(len(nrm)), round(float(nrm[0].sum()), 4)) if (nrm is not None and len(nrm) > 0) else (0, 0.0)
            mat = getattr(b, "transform_matrix", None)
            mat_tag = np.round(np.asarray(mat, dtype=np.float32), 5).tobytes() if mat is not None else b""
            imats = getattr(b, "instance_matrices", None)
            if imats is not None:
                imat_tag = (len(imats), round(float(imats.sum()), 4), round(float(np.abs(imats).sum()), 4))
                mat_tag = (mat_tag, imat_tag)
            b_sigs.append((
                str(getattr(b, "prim_path", "")),
                str(getattr(b, "purpose", "default")),
                v_tag,
                n_tag,
                mat_tag,
                int(getattr(b, "_gpu_deform_gen", 0)),
            ))
        return (p_sig, tuple(b_sigs))

    @classmethod
    def _compute_material_sig(cls, batches: Sequence[Any], purposes: set) -> tuple:
        """Comprehensive material signature covering MaterialX/MDL params, proc3d, coat/emission/specular/uv, and textures."""
        m_sigs = []
        fz = cls._freeze_sig_val
        for b in batches:
            purpose = getattr(b, "purpose", "default")
            if purpose == "proxy" or purpose not in purposes:
                continue
            mir = getattr(b, "material_ir", None)
            src = mir if mir is not None else b
            diff_src = getattr(src, "base_color", None) or getattr(b, "diffuse_color", (0.8, 0.8, 0.8))
            m_sigs.append((
                str(getattr(b, "prim_path", "")),
                str(getattr(mir, "shader_model", "") if mir is not None else ""),
                str(getattr(mir, "mtlx_topology_hash", "") if mir is not None else ""),
                fz(getattr(mir, "mdl_live_params", None) if mir is not None else None),
                str(getattr(mir, "mdl_compiled_handle", "") or getattr(b, "mdl_compiled_handle", "") or ""),
                str(getattr(mir, "mdl_source_path", "") or ""),
                str(getattr(mir, "mdl_subidentifier", "") or ""),
                fz(getattr(mir, "proc3d_spec", None) if mir is not None else None),
                tuple(round(float(c), 4) for c in (diff_src[:3])),
                round(float(getattr(src, "base_weight", 1.0)), 4),
                round(float(getattr(src, "base_gamma", 1.0)), 4),
                fz(getattr(src, "base_remap", (0.0, 1.0, 0.0, 1.0))),
                round(float(getattr(src, "roughness", 0.5)), 4),
                round(float(getattr(src, "rough_gamma", 1.0)), 4),
                fz(getattr(src, "rough_remap", (0.0, 1.0, 0.0, 1.0))),
                bool(getattr(src, "rough_gamma_encode", False)),
                bool(getattr(src, "rough_is_srgb", False)),
                round(float(getattr(src, "metallic", 0.0)), 4),
                round(float(getattr(src, "ior", 1.5)), 4),
                round(float(getattr(src, "specular_weight", 1.0)), 4),
                fz(getattr(src, "specular_color", (1.0, 1.0, 1.0))),
                round(float(getattr(src, "coat_weight", 0.0)), 4),
                round(float(getattr(src, "coat_roughness", 0.1)), 4),
                round(float(getattr(src, "coat_ior", 1.5)), 4),
                fz(getattr(src, "coat_color", (1.0, 1.0, 1.0))),
                fz(getattr(src, "emission_color", (0.0, 0.0, 0.0))),
                round(float(getattr(src, "emission_weight", 0.0)), 4),
                round(float(getattr(src, "transmission", 0.0)), 4),
                fz(getattr(src, "transmission_color", (1.0, 1.0, 1.0))),
                round(float(getattr(src, "transmission_depth", 0.0)), 4),
                bool(getattr(src, "thin_walled", False)),
                round(float(getattr(src, "subsurface", 0.0)), 4),
                fz(getattr(src, "subsurface_color", (1.0, 1.0, 1.0))),
                fz(getattr(src, "subsurface_radius", (1.0, 1.0, 1.0))),
                round(float(getattr(src, "subsurface_anisotropy", 0.0)), 4),
                round(float(getattr(src, "opacity", 1.0)), 4),
                bool(getattr(src, "alpha_cutout", False)),
                bool(getattr(src, "double_sided", False)),
                round(float(getattr(src, "normal_scale", 1.0)), 4),
                bool(getattr(src, "flip_tangent_u", False)),
                bool(getattr(src, "flip_tangent_v", False)),
                fz(getattr(src, "uv_translate", (0.0, 0.0))),
                round(float(getattr(src, "uv_rotate", 0.0)), 4),
                fz(getattr(src, "uv_scale", (1.0, 1.0))),
                bool(getattr(src, "enable_orm_texture", False)),
                str(getattr(src, "diffuse_tex_path", None) or getattr(b, "diffuse_texture_path", "") or ""),
                str(getattr(src, "normal_tex_path", None) or getattr(b, "normal_texture_path", "") or ""),
                str(getattr(src, "roughness_tex_path", None) or getattr(b, "roughness_texture_path", "") or ""),
                str(getattr(src, "metallic_tex_path", None) or ""),
                str(getattr(src, "opacity_tex_path", None) or getattr(b, "opacity_texture_path", "") or ""),
                str(getattr(src, "emission_tex_path", None) or ""),
                str(getattr(src, "orm_tex_path", None) or ""),
                str(getattr(src, "detail_normal_tex_path", None) or ""),
                str(getattr(src, "ao_tex_path", None) or ""),
                str(getattr(src, "displacement_tex_path", None) or ""),
                fz(getattr(src, "udim_tiles", None)),
                fz(getattr(src, "tex_authored_cs", None)),
                fz(getattr(src, "tex_channel_swizzle", None)),
            ))
        return tuple(m_sigs)

    @classmethod
    def _compute_bvh_scene_sig(cls, batches: Sequence[Any], purposes: set) -> tuple:
        """Compact content signature over mesh geometry, transforms, materials, and active purposes."""
        return (
            cls._compute_bvh_geom_sig(batches, purposes),
            cls._compute_material_sig(batches, purposes),
        )

    @staticmethod
    def _compute_light_sig(gl_renderer: Any) -> tuple:
        lmode = str(getattr(gl_renderer, "lighting_mode", "Scene Lights"))
        if lmode == "Default Lights":
            eff_lights: List[Any] = []
            dome_active = False
        else:
            is_muted_fn = getattr(gl_renderer, "_is_prim_locally_muted", None)
            if callable(is_muted_fn):
                eff_lights = [sl for sl in getattr(gl_renderer, "scene_lights", []) if not is_muted_fn(getattr(sl, "prim_path", None))]
                dome_active = bool(
                    getattr(gl_renderer, "has_dome_light", False)
                    and not is_muted_fn(getattr(gl_renderer, "dome_prim_path", None))
                )
            else:
                eff_lights = list(getattr(gl_renderer, "scene_lights", []))
                dome_active = bool(getattr(gl_renderer, "has_dome_light", False))
        dome_path = str(getattr(gl_renderer, "dome_texture_path", "") or "")
        dome_mtime = 0
        if dome_path:
            try:
                dome_mtime = int(os.stat(dome_path).st_mtime_ns)
            except Exception:
                dome_mtime = 0
        return (
            lmode,
            bool(dome_active),
            dome_path,
            dome_mtime,
            int(getattr(gl_renderer, "dome_texture_format", 0) or 0),
            round(float(getattr(gl_renderer, "dome_intensity", 1.0)), 4),
            tuple(round(float(x), 4) for x in (getattr(gl_renderer, "dome_color", (1.0, 1.0, 1.0)))),
            getattr(gl_renderer, "dome_rotation_mat", np.eye(3)).tobytes(),
            bool(getattr(gl_renderer, "show_dome_background", False)),
            bool(getattr(gl_renderer, "show_textures", True)),
            bool(getattr(gl_renderer, "show_meshes", True)),
            tuple(
                (
                    getattr(l, "light_type", "distant"),
                    tuple(round(float(c), 4) for c in getattr(l, "position", (0, 0, 0))),
                    tuple(round(float(c), 4) for c in getattr(l, "direction", (0, -1, 0))),
                    tuple(round(float(c), 4) for c in getattr(l, "color", (1, 1, 1))),
                    round(float(getattr(l, "intensity", 1.0)), 4),
                    round(float(getattr(l, "radius", 0.0) or 0.0), 4),
                    tuple(round(float(x), 4) for x in (getattr(l, "size", (1.0, 1.0)))),
                    round(float(getattr(l, "cone_angle", 180.0)), 4),
                    round(float(getattr(l, "cone_softness", 0.0)), 4),
                    bool(getattr(l, "is_dome_virtual", False)),
                )
                for l in eff_lights[:8]
            ),
        )

    def mark_stage_changed(self, gl_renderer: Any) -> bool:
        """Updates accumulation on stage cook while preserving existing BVH/GAS when only materials/lights/cameras changed."""
        if gl_renderer is None or self._num_nodes <= 0 or (self._uploaded_geom_sig is None and not self._bvh_building):
            self.mark_scene_dirty()
            return True
        batches, purposes = self._filter_active_batches(gl_renderer)
        cur_geom_sig = self._compute_bvh_geom_sig(batches, purposes)
        if self._bvh_building:
            if cur_geom_sig != self._building_geom_sig:
                self.mark_scene_dirty()
                return True
            self._material_dirty = True
            return False
        if cur_geom_sig != self._uploaded_geom_sig:
            self.mark_scene_dirty()
            return True
        cur_mat_sig = self._compute_material_sig(batches, purposes)
        if cur_mat_sig != self._uploaded_mat_sig:
            self._material_dirty = True
            self.reset_accumulation()
            return False
        if not self._scene_dirty:
            cur_lsig = self._compute_light_sig(gl_renderer)
            if cur_lsig != self._last_light_state:
                self.reset_accumulation()
            return False
        return False

    def reset_accumulation(self):
        self.sample_count = 0
        self.is_converged = False
        self._q_active = [False, False]
        self._render_start_time = 0.0
        self.render_elapsed_s = 0.0
        self._render_timer_done = False
        self._temporal_reset_pending = True
        self._invalidate_oidn()

    def notify_interactive_edit(self, geometry_dirty: bool = False, reset_temporal: bool = True):
        """Immediately restarts progressive accumulation for interactive scrubbing/dragging."""
        self._interactive_active = True
        self.sample_count = 0
        if reset_temporal:
            self._temporal_reset_pending = True
        self._invalidate_oidn()
        if geometry_dirty:
            self._scene_dirty = True

    def _filter_active_batches(self, gl_renderer: Any) -> Tuple[List[Any], set]:
        raw_batches = list(getattr(gl_renderer, "batches", []))
        is_muted_fn = getattr(gl_renderer, "_is_batch_locally_muted", None)
        batches = [
            b for b in raw_batches
            if getattr(b, "purpose", "default") != "proxy"
            and (is_muted_fn is None or not is_muted_fn(b))
        ]
        purposes = set(getattr(gl_renderer, "active_purposes", {"default", "render"}))
        purposes.discard("proxy")
        if not purposes:
            purposes = {"default", "render"}
        return batches, purposes

    def notify_interactive_transform(
        self,
        gl_renderer: Any,
        target_path: Optional[str],
        world_mat: Optional[np.ndarray],
        prepare_only: bool = False,
    ):
        """Smoothly updates a transformed prim subtree via GPU matrix uniforms without per-frame BVH rebuilds."""
        if not target_path or world_mat is None:
            if not prepare_only:
                self.notify_interactive_edit(geometry_dirty=True)
            return

        cur_m = np.asarray(world_mat, dtype=np.float32).reshape(4, 4)
        if not prepare_only:
            self._interactive_active = True
            self.sample_count = 0
            self.is_converged = False
            self._temporal_reset_pending = True
            self._invalidate_oidn()

        if self._use_optix_active() and self._optix_engine is not None and self._optix_active:
            if not prepare_only:
                self._scene_dirty = True
            return

        # Fast path: split BVH already uploaded for this exact target subtree -> 0ms matrix update
        if self._dyn_target_path == target_path and self._dyn_ref_mat is not None and not self._scene_dirty:
            if self._dyn_bvh_root >= 0:
                self._update_dyn_matrices(cur_m)
            return

        # Worker already running for this target: just record latest cursor transform without restarting
        if self._bvh_building and self._dyn_splitting_path == target_path:
            self._pending_transform_request = (target_path, cur_m.copy())
            return

        batches, purposes = self._filter_active_batches(gl_renderer)
        est_tris = sum(len(b.vertices) // 3 for b in batches if getattr(b, "vertices", None) is not None)
        ref_mat = cur_m.copy()
        try:
            inv_ref = np.linalg.inv(ref_mat).astype(np.float32)
        except np.linalg.LinAlgError:
            inv_ref = np.linalg.pinv(ref_mat).astype(np.float32)

        if not prepare_only and est_tris <= 60000:
            res, op_paths, s_nodes, d_root, d_t0 = FlatBVHBuilder.build_split(
                batches, purposes, target_path,
                exclude_proxy=True, tex_limit_diff=64, tex_limit_norm=32,
                tex_limit_rough=32, tex_limit_opacity=32,
            )
            self._upload_bvh_tuple(
                res, op_paths,
                static_num_nodes=s_nodes, dyn_bvh_root=d_root, dyn_tri_start=d_t0,
            )
            self._dyn_target_path = target_path
            self._dyn_ref_mat = ref_mat
            self._dyn_inv_ref_mat = inv_ref
            self._dyn_splitting_path = None
            self._pending_transform_request = None
            self._update_dyn_matrices(ref_mat)
            return

        with self._bvh_lock:
            self._bvh_gen += 1
            gen = self._bvh_gen
            self._bvh_building = True
            self._bvh_result = None
            self._dyn_splitting_path = target_path
            self._pending_transform_request = (target_path, cur_m.copy())

        def _split_worker():
            try:
                res, op_paths, s_nodes, d_root, d_t0 = FlatBVHBuilder.build_split(
                    batches, purposes, target_path,
                    exclude_proxy=True, tex_limit_diff=64, tex_limit_norm=32,
                    tex_limit_rough=32, tex_limit_opacity=32,
                )
                split_meta = (s_nodes, d_root, d_t0, target_path, ref_mat, inv_ref)
                with self._bvh_lock:
                    if gen == self._bvh_gen:
                        self._bvh_result = {
                            "kind": "split",
                            "res": res,
                            "op_paths": op_paths,
                            "split_meta": split_meta,
                            "refit_meta": None,
                            "batches": list(batches),
                            "purposes": set(purposes),
                        }
            except Exception as exc:
                print(f"[PathTracer BVH Split Worker Error]: {exc}")
            finally:
                with self._bvh_lock:
                    if gen == self._bvh_gen:
                        self._bvh_building = False

        t = threading.Thread(target=_split_worker, daemon=True)
        self._bvh_thread = t
        t.start()

    def set_interactive_hold(self, active: bool):
        """Enters/exits interactive low-res drag mode cleanly; exiting triggers full-res refine."""
        new_state = bool(active)
        if self._interactive_active and not new_state:
            self.sample_count = 0
            self._invalidate_oidn()
        self._interactive_active = new_state

    def _ensure_quad(self):
        if self._quad_vbo is not None:
            return
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        self._quad_vbo = int(vbo)
        self._quad_vaos = {}

    def _draw_quad(self, attrib_pos: int):
        if attrib_pos < 0 or self._quad_vbo is None:
            return
        vaos = getattr(self, "_quad_vaos", None)
        if vaos is None:
            vaos = {}
            self._quad_vaos = vaos
        ctx_id = int(_current_gl_ctx_id())
        vao_key = (ctx_id, int(attrib_pos))
        vao = vaos.get(vao_key, 0)
        if not vao:
            vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._quad_vbo)
            GL.glEnableVertexAttribArray(attrib_pos)
            GL.glVertexAttribPointer(attrib_pos, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            vaos[vao_key] = vao
        GL.glBindVertexArray(vao)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glBindVertexArray(0)

    def _destroy_tbos(self):
        texs = list(self._tbo_texs)
        if self._inst_tbo_tex:
            texs.append(self._inst_tbo_tex)
        for tid in texs:
            try:
                GL.glDeleteTextures([tid])
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures TBO cleanup failed: %s", _exc)
        bufs = list(self._tbo_bufs) + list(self._ssbo_bufs) + list(self._refit_ssbos)
        if getattr(self, "_inst_tbo_buf", 0):
            bufs.append(self._inst_tbo_buf)
        if getattr(self, "_inst_ssbo", 0):
            bufs.append(self._inst_ssbo)
        if getattr(self, "_udim_ssbo", 0):
            bufs.append(self._udim_ssbo)
        for bid in bufs:
            try:
                GL.glDeleteBuffers(1, [bid])
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers PT cleanup failed: %s", _exc)
        self._tbo_texs.clear()
        self._tbo_bufs.clear()
        self._ssbo_bufs.clear()
        self._refit_ssbos.clear()
        self._refit_meta = None
        self._inst_tbo_tex = 0
        self._inst_tbo_buf = 0
        self._inst_ssbo = 0
        self._udim_ssbo = 0

    def _destroy_slot_resources(self, slot: Dict[str, Any]):
        for f in set(slot.get("fbo_ids", []) + slot.get("denoise_fbos", [])) - {0}:
            try:
                GL.glDeleteFramebuffers(1, [f])
            except Exception as _exc:
                _LOGGER.debug("glDeleteFramebuffers PT slot cleanup failed: %s", _exc)
        oidn_t = int(slot.get("oidn_tex", 0) or 0)
        tex_set = (
            set(slot.get("tex_accum", []))
            | set(slot.get("tex_gbuf", []))
            | set(slot.get("tex_albedo", []))
            | set(slot.get("denoise_texs", []))
            | ({oidn_t} if oidn_t else set())
        ) - {0}
        if tex_set:
            try:
                GL.glDeleteTextures(list(tex_set))
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures PT slot cleanup failed: %s", _exc)

    def _destroy_fbos(self):
        for slot in self._fbo_slots.values():
            self._destroy_slot_resources(slot)
        self._fbo_slots.clear()
        for bid in self._stats_ssbos:
            if bid:
                try:
                    GL.glDeleteBuffers(1, [bid])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteBuffers PT stats cleanup failed: %s", _exc)
        self._stats_ssbos = [0, 0]
        for q in self._q_time + self._q_any:
            if q:
                try:
                    GL.glDeleteQueries(1, [q])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteQueries PT query cleanup failed: %s", _exc)
        self._q_time = [0, 0]
        self._q_any = [0, 0]
        self._q_active = [False, False]
        self._q_used_compute = [False, False]
        self._fbo_ids = [0, 0]
        self._tex_accum = [0, 0]
        self._tex_gbuf = [0, 0]
        self._tex_albedo = [0, 0]
        self._denoise_fbos = [0, 0]
        self._denoise_texs = [0, 0]
        self._oidn_tex = 0
        self._oidn_tex_valid = False
        self._fbo_w = 0
        self._fbo_h = 0

    def _alloc_tex2d(self, w: int, h: int, internal_fmt: int = GL.GL_RGBA32F) -> int:
        tid = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, int(internal_fmt), w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        return tid

    def _ensure_oidn_tex(self, w: int, h: int, slot_idx: int) -> int:
        slot = self._fbo_slots.get(slot_idx)
        if slot is None or slot["w"] != w or slot["h"] != h:
            return 0
        oidn_t = int(slot.get("oidn_tex", 0) or 0)
        if oidn_t == 0:
            oidn_t = self._alloc_tex2d(w, h, GL.GL_RGBA16F)
            slot["oidn_tex"] = oidn_t
            self._oidn_tex = oidn_t
        return oidn_t

    def _activate_slot(self, slot: Dict[str, Any]):
        self._fbo_ids = slot["fbo_ids"]
        self._tex_accum = slot["tex_accum"]
        self._tex_gbuf = slot["tex_gbuf"]
        self._tex_albedo = slot["tex_albedo"]
        self._denoise_fbos = slot["denoise_fbos"]
        self._denoise_texs = slot["denoise_texs"]
        self._oidn_tex = int(slot.get("oidn_tex", 0))
        self._fbo_w = slot["w"]
        self._fbo_h = slot["h"]

    def _ensure_queries_and_stats(self):
        if self._q_time[0] != 0 and self._stats_ssbos[0] != 0:
            return
        try:
            if self._q_time[0] == 0:
                qt = GL.glGenQueries(2)
                qa = GL.glGenQueries(2)
                self._q_time = [int(qt[0]), int(qt[1])]
                self._q_any = [int(qa[0]), int(qa[1])]
                self._q_active = [False, False]
                self._q_idx = 0
        except Exception:
            self._q_time = [0, 0]
            self._q_any = [0, 0]
            self._q_active = [False, False]
        try:
            if self._stats_ssbos[0] == 0 and hasattr(GL, "GL_SHADER_STORAGE_BUFFER"):
                zero = np.zeros((1,), dtype=np.uint32)
                for si in range(2):
                    bid = int(GL.glGenBuffers(1))
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, bid)
                    GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, 4, zero, GL.GL_DYNAMIC_READ)
                    self._stats_ssbos[si] = bid
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        except Exception:
            self._stats_ssbos = [0, 0]

    def _ensure_fbos(self, w: int, h: int, slot_idx: int = 0) -> bool:
        if w <= 0 or h <= 0:
            return False
        want_optix_slim = bool(self._use_optix_active())
        existing = self._fbo_slots.get(slot_idx)
        if existing is not None and existing["w"] == w and existing["h"] == h:
            if want_optix_slim or existing.get("has_full_gl_pingpong", True):
                self._activate_slot(existing)
                self._ensure_queries_and_stats()
                return True
        if existing is not None:
            self._destroy_slot_resources(existing)
            self._fbo_slots.pop(slot_idx, None)
        try:
            if want_optix_slim:
                ta0 = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                tg_shared = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                talb0 = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                fbo0 = int(GL.glGenFramebuffers(1))
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo0)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, ta0, 0)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, tg_shared, 0)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT2, GL.GL_TEXTURE_2D, talb0, 0)
                GL.glDrawBuffers(3, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1, GL.GL_COLOR_ATTACHMENT2])
                if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError("MRT PathTracer FBO incomplete")
                dtex0 = self._alloc_tex2d(w, h, GL.GL_RGBA16F)
                fbo_ids = [fbo0, fbo0]
                tex_accum = [ta0, ta0]
                tex_gbuf = [tg_shared, 0]
                tex_albedo = [talb0, talb0]
                denoise_fbos = [0, 0]
                denoise_texs = [dtex0, 0]
                oidn_tex = 0  # Lazy-allocated only when OIDN runs
                has_full = False
            else:
                fbo_ids = [0, 0]
                tex_accum = [0, 0]
                tex_gbuf = [0, 0]
                tex_albedo = [0, 0]
                denoise_fbos = [0, 0]
                denoise_texs = [0, 0]
                tg_shared = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                for i in range(2):
                    fbo = int(GL.glGenFramebuffers(1))
                    ta = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                    talb = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, ta, 0)
                    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, tg_shared, 0)
                    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT2, GL.GL_TEXTURE_2D, talb, 0)
                    GL.glDrawBuffers(3, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1, GL.GL_COLOR_ATTACHMENT2])
                    if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                        raise RuntimeError("MRT PathTracer FBO incomplete")
                    fbo_ids[i] = fbo
                    tex_accum[i] = ta
                    tex_gbuf[i] = tg_shared if i == 0 else 0
                    tex_albedo[i] = talb

                    dfbo = int(GL.glGenFramebuffers(1))
                    dtex = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, dfbo)
                    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, dtex, 0)
                    if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                        raise RuntimeError("Denoise FBO incomplete")
                    denoise_fbos[i] = dfbo
                    denoise_texs[i] = dtex
                oidn_tex = self._alloc_tex2d(w, h, GL.GL_RGBA32F)
                has_full = True

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            new_slot = {
                "fbo_ids": fbo_ids,
                "tex_accum": tex_accum,
                "tex_gbuf": tex_gbuf,
                "tex_albedo": tex_albedo,
                "denoise_fbos": denoise_fbos,
                "denoise_texs": denoise_texs,
                "oidn_tex": oidn_tex,
                "w": int(w),
                "h": int(h),
                "has_full_gl_pingpong": bool(has_full),
            }
            self._fbo_slots[slot_idx] = new_slot
            self._activate_slot(new_slot)
            self._ensure_queries_and_stats()
            self.sample_count = 0
            self.is_converged = False
            self._invalidate_oidn()
            return True
        except Exception as e:
            print(f"[GPUPathTracer FBO Error]: {e}")
            self._destroy_fbos()
            return False

    def _upload_tbo(self, arr: np.ndarray, internal_fmt: int) -> Tuple[int, int]:
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        if arr_c.nbytes == 0:
            arr_c = np.zeros((1, 4), dtype=np.float32)
        bid = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, bid)
        GL.glBufferData(GL.GL_TEXTURE_BUFFER, arr_c.nbytes, arr_c, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, 0)

        tid = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, tid)
        GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, internal_fmt, bid)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
        return bid, tid

    def _upload_ssbo(self, arr: np.ndarray) -> int:
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        if arr_c.nbytes == 0:
            arr_c = np.zeros((1, 4), dtype=np.float32)
        bid = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, bid)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr_c.nbytes, arr_c, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        return bid

    def _upload_bvh_tuple(
        self,
        res: tuple,
        opacity_paths: Optional[List[str]] = None,
        static_num_nodes: Optional[int] = None,
        dyn_bvh_root: int = -1,
        dyn_tri_start: int = 0,
    ):
        self._destroy_tbos()
        if len(res) >= 11:
            (
                bvh_arr, tris_v4, tris_n4, tris_t4, tris_mats5,
                num_nodes, num_tris, diff_paths, norm_paths, rough_paths, inst_arr,
            ) = res
        else:
            (
                bvh_arr, tris_v4, tris_n4, tris_t4, tris_mats5,
                num_nodes, num_tris, diff_paths, norm_paths, rough_paths,
            ) = res
            inst_arr = None
        self._num_nodes = int(num_nodes)
        self._num_tris = int(num_tris)
        self._use_tlas = bool(inst_arr is not None and len(inst_arr) > 0)
        self._static_num_nodes = int(num_nodes if static_num_nodes is None else static_num_nodes)
        self._dyn_bvh_root = int(dyn_bvh_root)
        self._dyn_tri_start = int(dyn_tri_start)
        self._diff_paths = diff_paths
        self._norm_paths = norm_paths
        self._rough_paths = rough_paths
        self._opacity_paths = list(opacity_paths) if opacity_paths is not None else []

        if getattr(self, "_udim_ssbo", 0):
            try:
                GL.glDeleteBuffers(1, [self._udim_ssbo])
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers _udim_ssbo cleanup failed: %s", _exc)
            self._udim_ssbo = 0
        self._udim_lut = [1, 1, -1, -1]
        use_compute = bool(self.prefer_compute and self.compute_shader.ensure_compiled())
        arrays = (bvh_arr, tris_v4, tris_n4, tris_t4, tris_mats5)
        if use_compute and hasattr(GL, "GL_SHADER_STORAGE_BUFFER"):
            for arr in arrays:
                self._ssbo_bufs.append(self._upload_ssbo(arr))
            self._inst_ssbo = self._upload_ssbo(inst_arr if inst_arr is not None else np.zeros((0, 4), dtype=np.float32))
        else:
            for arr in arrays:
                bid, tid = self._upload_tbo(arr, GL.GL_RGBA32F)
                self._tbo_bufs.append(bid)
                self._tbo_texs.append(tid)
            bid_i, tid_i = self._upload_tbo(inst_arr if inst_arr is not None else np.zeros((0, 4), dtype=np.float32), GL.GL_RGBA32F)
            self._inst_tbo_buf = bid_i
            self._inst_tbo_tex = tid_i

        self._scene_dirty = False
        self.sample_count = 0
        self._invalidate_oidn()

    def _apply_bvh_meta(
        self,
        refit_meta: Optional[Dict[str, Any]],
        batches: Sequence[Any],
        purposes: set,
    ):
        self._udim_lut = list((refit_meta or {}).get("udim_lut") or [1, 1, -1, -1])
        if getattr(self, "_udim_ssbo", 0):
            try:
                GL.glDeleteBuffers(1, [int(self._udim_ssbo)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers _apply_bvh_meta cleanup failed: %s", _exc)
            self._udim_ssbo = 0
        if self.prefer_compute and hasattr(GL, "GL_SHADER_STORAGE_BUFFER"):
            u_arr = np.ascontiguousarray(self._udim_lut, dtype=np.int32)
            self._udim_ssbo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._udim_ssbo)
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, u_arr.nbytes, u_arr, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        self._upload_refit_meta(refit_meta, batches, purposes)

    def _consume_ready_bvh_result(self) -> bool:
        with self._bvh_lock:
            ready = self._bvh_result
            if ready is not None:
                self._bvh_result = None
                self._bvh_building = False
        if ready is None:
            return False
        if isinstance(ready, dict):
            kind = ready.get("kind", "full")
            res_tup = ready["res"]
            op_paths = ready["op_paths"]
            if kind == "split":
                s_nodes, d_root, d_t0, target_path, ref_mat, inv_ref = ready["split_meta"]
                self._upload_bvh_tuple(
                    res_tup, op_paths,
                    static_num_nodes=s_nodes, dyn_bvh_root=d_root, dyn_tri_start=d_t0,
                )
                self._dyn_target_path = target_path
                self._dyn_ref_mat = ref_mat
                self._dyn_inv_ref_mat = inv_ref
                self._dyn_splitting_path = None
                req = self._pending_transform_request
                self._pending_transform_request = None
                if req is not None and req[0] == target_path:
                    self._update_dyn_matrices(req[1])
                else:
                    self._update_dyn_matrices(ref_mat)
            else:
                self._upload_bvh_tuple(res_tup, op_paths)
                self._reset_dyn_transform()
                self._apply_bvh_meta(ready.get("refit_meta"), ready.get("batches", ()), ready.get("purposes", set()))
        elif len(ready) == 3:
            res_tup, op_paths, split_meta = ready
            s_nodes, d_root, d_t0, target_path, ref_mat, inv_ref = split_meta
            self._upload_bvh_tuple(
                res_tup, op_paths,
                static_num_nodes=s_nodes, dyn_bvh_root=d_root, dyn_tri_start=d_t0,
            )
            self._dyn_target_path = target_path
            self._dyn_ref_mat = ref_mat
            self._dyn_inv_ref_mat = inv_ref
            self._dyn_splitting_path = None
            req = self._pending_transform_request
            self._pending_transform_request = None
            if req is not None and req[0] == target_path:
                self._update_dyn_matrices(req[1])
            else:
                self._update_dyn_matrices(ref_mat)
        else:
            res_tup, op_paths = ready
            self._upload_bvh_tuple(res_tup, op_paths)
            self._reset_dyn_transform()
        if self._building_geom_sig is not None:
            self._uploaded_geom_sig = self._building_geom_sig
            self._building_geom_sig = None
        return True

    @staticmethod
    def _compute_refit_topo_sig(batches: Sequence[Any], purposes: set) -> tuple:
        p_sig = tuple(sorted(str(p) for p in purposes))
        items = []
        for b in batches:
            purpose = getattr(b, "purpose", "default")
            if purpose == "proxy" or purpose not in purposes:
                continue
            v = getattr(b, "vertices", None)
            if v is None or len(v) < 3:
                continue
            im = getattr(b, "instance_matrices", None)
            n_inst = len(im) if (im is not None and len(im) > 0) else 1
            items.append((
                id(b),
                purpose,
                len(v),
                n_inst,
                getattr(b, "base_color", None),
                float(getattr(b, "roughness", 0.5)),
                float(getattr(b, "metallic", 0.0)),
                float(getattr(b, "opacity", 1.0)),
                float(getattr(b, "subsurface", 0.0)),
                float(getattr(b, "transmission", 0.0)),
                getattr(b, "diffuse_tex_path", None) or getattr(b, "texture_path", None),
                getattr(b, "normal_tex_path", None) or getattr(b, "normal_map_path", None),
                getattr(b, "roughness_tex_path", None) or getattr(b, "roughness_map_path", None),
                getattr(b, "opacity_tex_path", None),
            ))
        return (p_sig, tuple(items))

    @staticmethod
    def _compute_xform_sig(batches: Sequence[Any], purposes: set) -> tuple:
        tags = []
        for b in batches:
            purpose = getattr(b, "purpose", "default")
            if purpose == "proxy" or purpose not in purposes:
                continue
            v = getattr(b, "vertices", None)
            if v is None or len(v) < 3:
                continue
            im = getattr(b, "instance_matrices", None)
            if im is not None and len(im) > 0:
                tags.append((len(im), float(im.sum()), float(np.abs(im).sum())))
            else:
                tm = getattr(b, "transform_matrix", None)
                if tm is None:
                    tm = getattr(b, "world_matrix", None)
                tags.append(np.asarray(tm, dtype=np.float32).tobytes() if tm is not None else b"")
        return tuple(tags)

    def _upload_refit_meta(self, refit_meta: Optional[Dict[str, Any]], batches: Sequence[Any], purposes: set):
        if not refit_meta or not refit_meta.get("blas_entries"):
            self._refit_meta = None
            return
        if not hasattr(GL, "GL_SHADER_STORAGE_BUFFER"):
            self._refit_meta = None
            return

        def _make_int_ssbo(arr: np.ndarray) -> int:
            arr_c = np.ascontiguousarray(arr, dtype=np.int32)
            if arr_c.nbytes == 0:
                return 0
            bid = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, bid)
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr_c.nbytes, arr_c, GL.GL_STATIC_DRAW)
            self._refit_ssbos.append(bid)
            return bid

        for be in refit_meta["blas_entries"]:
            be["ssbo_tri_order"] = _make_int_ssbo(be["tri_order"])
            be["ssbo_leaf_nodes"] = _make_int_ssbo(be["leaf_nodes"])
            be["ssbo_rev_levels"] = [
                (_make_int_ssbo(lv), len(lv)) for lv in be["rev_levels"] if len(lv) > 0
            ]
            bx0 = be["batches"][0]
            be["last_deform_gen"] = int(getattr(bx0, "_gpu_deform_gen", 0))
            be["last_verts_ref"] = getattr(bx0, "vertices", None)

        refit_meta["ssbo_tlas_leaves"] = _make_int_ssbo(refit_meta["tlas_leaf_nodes"])
        refit_meta["ssbo_tlas_rev_levels"] = [
            (_make_int_ssbo(lv), len(lv)) for lv in refit_meta["tlas_rev_levels"] if len(lv) > 0
        ]
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        refit_meta["topo_sig"] = self._compute_refit_topo_sig(batches, purposes)
        refit_meta["last_xform_sig"] = self._compute_xform_sig(batches, purposes)
        self._refit_meta = refit_meta

    def _try_gpu_blas_refit(
        self,
        gl_renderer: Any,
        batches: Sequence[Any],
        purposes: set,
        geom_sig: tuple,
    ) -> bool:
        """Zero-copy GPU Compute BLAS+TLAS refit for deforming/animated meshes (< 1 ms)."""
        meta = self._refit_meta
        if meta is None or not self._use_tlas or self._num_nodes <= 0:
            return False
        deformer = getattr(gl_renderer, "_gl_deformer", None)
        if deformer is None or not deformer.ensure_refit_compiled():
            return False
        if self._compute_refit_topo_sig(batches, purposes) != meta.get("topo_sig"):
            return False

        use_compute = bool(self.prefer_compute and self.compute_shader.ensure_compiled())
        if use_compute:
            if not (self._ssbo_bufs and len(self._ssbo_bufs) >= 3 and self._inst_ssbo):
                return False
            bvh_buf, v4_buf, n4_buf = self._ssbo_bufs[0], self._ssbo_bufs[1], self._ssbo_bufs[2]
            inst_buf = self._inst_ssbo
        else:
            if not (self._tbo_bufs and len(self._tbo_bufs) >= 3 and self._inst_tbo_buf):
                return False
            bvh_buf, v4_buf, n4_buf = self._tbo_bufs[0], self._tbo_bufs[1], self._tbo_bufs[2]
            inst_buf = self._inst_tbo_buf

        any_blas_refit = False
        for be in meta["blas_entries"]:
            bxs = be["batches"]
            bx0 = bxs[0]
            cur_gen = int(getattr(bx0, "_gpu_deform_gen", 0))
            if cur_gen != be["last_deform_gen"]:
                if len(bxs) != 1:
                    return False
                gbuf = getattr(bx0, "gpu_buffers", None)
                if (
                    gbuf is None
                    or not getattr(gbuf, "vbo_pos", 0)
                    or not getattr(gbuf, "vbo_smooth_norm", 0)
                    or int(getattr(gbuf, "vertex_count", 0)) != be["num_tris"] * 3
                ):
                    return False
                ok = deformer.refit_blas_from_vbo(
                    gbuf.vbo_pos,
                    gbuf.vbo_smooth_norm,
                    be["ssbo_tri_order"],
                    be["tri_off"],
                    be["num_tris"],
                    be["ssbo_leaf_nodes"],
                    len(be["leaf_nodes"]),
                    be["ssbo_rev_levels"],
                    bvh_buf,
                    v4_buf,
                    n4_buf,
                )
                if not ok:
                    return False
                be["last_deform_gen"] = cur_gen
                be["last_verts_ref"] = getattr(bx0, "vertices", None)
                any_blas_refit = True
            elif getattr(bx0, "vertices", None) is not be["last_verts_ref"]:
                return False

        xform_sig = self._compute_xform_sig(batches, purposes)
        need_tlas_refit = False
        if xform_sig != meta.get("last_xform_sig"):
            chunks = []
            for b in batches:
                purpose = getattr(b, "purpose", "default")
                if purpose == "proxy" or purpose not in purposes:
                    continue
                v = getattr(b, "vertices", None)
                if v is None or len(v) < 3:
                    continue
                im = getattr(b, "instance_matrices", None)
                if im is not None and len(im) > 0:
                    chunks.append(np.ascontiguousarray(im, dtype=np.float32).reshape(-1, 4, 4))
                else:
                    tm = getattr(b, "transform_matrix", None)
                    if tm is None:
                        tm = getattr(b, "world_matrix", None)
                    chunks.append(
                        np.ascontiguousarray(tm, dtype=np.float32).reshape(1, 4, 4)
                        if tm is not None
                        else np.eye(4, dtype=np.float32).reshape(1, 4, 4)
                    )
            if not chunks:
                return False
            all_mats = np.concatenate(chunks, axis=0)
            inst_order = meta["inst_order"]
            if len(all_mats) != len(inst_order):
                return False
            ord_mats = all_mats[inst_order]
            inst_flat = TwoLevelBVHBuilder.pack_tlas_instances(ord_mats, meta["ord_roots"])
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, int(inst_buf))
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, inst_flat.nbytes, inst_flat)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            meta["last_xform_sig"] = xform_sig
            need_tlas_refit = True

        if not any_blas_refit and not need_tlas_refit:
            self._scene_dirty = False
            self._uploaded_geom_sig = geom_sig
            return True

        if not deformer.refit_tlas(
            inst_buf,
            meta["ssbo_tlas_leaves"],
            len(meta["tlas_leaf_nodes"]),
            meta["ssbo_tlas_rev_levels"],
            bvh_buf,
        ):
            return False

        self._uploaded_geom_sig = geom_sig
        self._building_geom_sig = None
        self._scene_dirty = False
        self.sample_count = 0
        self.is_converged = False
        self._invalidate_oidn()
        self._last_gpu_refit_count += 1
        return True

    def _use_optix_active(self) -> bool:
        if not self.prefer_optix:
            return False
        if self._optix_engine is not None and self._optix_engine._failed:
            return False
        return is_optix_interop_available()

    def _sync_optix_materials_only(self, gl_renderer: Any) -> bool:
        """Material-only sync on OptiX: updates MDL arg blocks or prototype d_mats9 in-place with 0 BVH rebuilds."""
        if not self._use_optix_active() or self._optix_engine is None or not self._optix_active:
            return self._rebuild_gpu_scene(gl_renderer, allow_async=True)
        if gl_renderer is not None:
            gl_renderer._last_enable_restir = bool(getattr(self, "rtx_enable_restir", True))
            gl_renderer._last_denoiser_mode = str(getattr(self, "rtx_denoiser_mode", "auto"))
        batches, purposes = self._filter_active_batches(gl_renderer)
        geom_sig = self._compute_bvh_geom_sig(batches, purposes)
        if geom_sig != self._uploaded_geom_sig:
            return self._rebuild_gpu_scene(gl_renderer, allow_async=True)
        mat_sig = self._compute_material_sig(batches, purposes)
        prev_bvh = int(getattr(self._optix_engine, "bvh_rebuilds", 0))
        prev_refits = self._optix_engine.gpu_refit_count
        try:
            ok, _changed = self._optix_engine.sync_scene(gl_renderer, batches, purposes, FlatBVHBuilder)
        except Exception as e:
            print(f"[OptiX Material Sync Fallback]: {e}")
            self._optix_engine._failed = True
            return self._rebuild_gpu_scene(gl_renderer, allow_async=True)
        if not ok:
            return self._rebuild_gpu_scene(gl_renderer, allow_async=True)
        new_bvh = int(getattr(self._optix_engine, "bvh_rebuilds", 0))
        if new_bvh > prev_bvh:
            self.bvh_rebuilds += (new_bvh - prev_bvh)
        new_refits = self._optix_engine.gpu_refit_count
        if new_refits > prev_refits:
            self._last_gpu_refit_count += (new_refits - prev_refits)
        if _changed:
            self.sample_count = 0
            self.is_converged = False
            self._temporal_reset_pending = True
            self._invalidate_oidn()
        self._diff_paths = list(self._optix_engine._diff_paths)
        self._norm_paths = list(self._optix_engine._norm_paths)
        self._rough_paths = list(self._optix_engine._rough_paths)
        self._opacity_paths = list(self._optix_engine._opacity_paths)
        self._uploaded_mat_sig = mat_sig
        self._material_dirty = False
        return True

    def _rebuild_gpu_scene(self, gl_renderer: Any, allow_async: bool = True) -> bool:
        if self._use_optix_active():
            if self._optix_engine is None:
                self._optix_engine = OptixPathTracerEngine()
            if gl_renderer is not None:
                gl_renderer._last_enable_restir = bool(getattr(self, "rtx_enable_restir", True))
                gl_renderer._last_denoiser_mode = str(getattr(self, "rtx_denoiser_mode", "auto"))
            batches, purposes = self._filter_active_batches(gl_renderer)
            geom_sig = self._compute_bvh_geom_sig(batches, purposes)
            mat_sig = self._compute_material_sig(batches, purposes)
            prev_refits = self._optix_engine.gpu_refit_count
            prev_bvh = int(getattr(self._optix_engine, "bvh_rebuilds", 0))
            try:
                ok, _changed = self._optix_engine.sync_scene(gl_renderer, batches, purposes, FlatBVHBuilder)
            except Exception as e:
                print(f"[OptiX Scene Sync Fallback]: {e}")
                self._optix_engine._failed = True
                ok = False
            if ok:
                new_bvh = int(getattr(self._optix_engine, "bvh_rebuilds", 0))
                if new_bvh > prev_bvh:
                    self.bvh_rebuilds += (new_bvh - prev_bvh)
                new_refits = self._optix_engine.gpu_refit_count
                if new_refits > prev_refits:
                    self._last_gpu_refit_count += (new_refits - prev_refits)
                if _changed and self.sample_count > 0:
                    self.sample_count = 0
                    self.is_converged = False
                    if new_bvh > prev_bvh:
                        self._temporal_reset_pending = True
                    self._invalidate_oidn()
                self._num_tris = self._optix_engine.num_tris
                self._num_nodes = max(1, self._optix_engine.num_protos)
                self._use_tlas = True
                self.rtx_vram_guard_active = bool(self._optix_engine.vram_guard_active)
                self.rtx_vram_guard_reason = str(self._optix_engine.vram_guard_reason or "")
                self.rtx_vram_scale_cap = float(getattr(self._optix_engine, "recommended_rtx_scale_cap", 1.0))
                self._rtx_oidn_cuda_safe = bool(getattr(self._optix_engine, "oidn_cuda_safe", True))
                self._diff_paths = list(self._optix_engine._diff_paths)
                self._norm_paths = list(self._optix_engine._norm_paths)
                self._rough_paths = list(self._optix_engine._rough_paths)
                self._opacity_paths = list(self._optix_engine._opacity_paths)
                self._uploaded_geom_sig = geom_sig
                self._uploaded_mat_sig = mat_sig
                self._building_geom_sig = None
                self._scene_dirty = False
                self._material_dirty = False
                self._optix_active = True
                return True
        self._optix_active = False

        if self._consume_ready_bvh_result():
            return True

        batches, purposes = self._filter_active_batches(gl_renderer)
        geom_sig = self._compute_bvh_geom_sig(batches, purposes)
        mat_sig = self._compute_material_sig(batches, purposes)
        if self._try_gpu_blas_refit(gl_renderer, batches, purposes, geom_sig):
            self._uploaded_mat_sig = mat_sig
            self._material_dirty = False
            return True

        if hasattr(gl_renderer, "sync_gpu_deformed_batches_to_cpu"):
            stage = getattr(gl_renderer, "_last_stage", None)
            tc = float(getattr(gl_renderer, "_last_time_code", 0.0))
            if stage is not None and any(getattr(b, "_gpu_deform_dirty_cpu", False) for b in batches):
                gl_renderer.sync_gpu_deformed_batches_to_cpu(stage, tc)
                batches, purposes = self._filter_active_batches(gl_renderer)
                geom_sig = self._compute_bvh_geom_sig(batches, purposes)
                mat_sig = self._compute_material_sig(batches, purposes)

        est_tris = sum(len(b.vertices) // 3 for b in batches if getattr(b, "vertices", None) is not None)

        if allow_async and est_tris > 750000:
            if not self._bvh_building:
                with self._bvh_lock:
                    gen = self._bvh_gen
                    self._bvh_building = True
                    self._building_geom_sig = geom_sig
                    self._bvh_result = None

                def _worker():
                    try:
                        op_paths: List[str] = []
                        refit_meta: Dict[str, Any] = {}
                        res = TwoLevelBVHBuilder.build(
                            FlatBVHBuilder, batches, purposes, exclude_proxy=True,
                            tex_limit_diff=256, tex_limit_norm=256, tex_limit_rough=256,
                            tex_limit_opacity=128, opacity_paths_out=op_paths,
                            blas_cache=self._blas_cache, refit_meta_out=refit_meta,
                        )
                        with self._bvh_lock:
                            if gen == self._bvh_gen:
                                self._bvh_result = {
                                    "kind": "full",
                                    "res": res,
                                    "op_paths": op_paths,
                                    "refit_meta": refit_meta,
                                    "batches": list(batches),
                                    "purposes": set(purposes),
                                }
                    except Exception as exc:
                        print(f"[PathTracer BVH Worker Error]: {exc}")
                    finally:
                        with self._bvh_lock:
                            if gen == self._bvh_gen:
                                self._bvh_building = False

                t = threading.Thread(target=_worker, daemon=True)
                self._bvh_thread = t
                t.start()
            return False

        op_paths: List[str] = []
        refit_meta: Dict[str, Any] = {}
        res = TwoLevelBVHBuilder.build(
            FlatBVHBuilder, batches, purposes, exclude_proxy=True,
            tex_limit_diff=256, tex_limit_norm=256, tex_limit_rough=256,
            tex_limit_opacity=128, opacity_paths_out=op_paths,
            blas_cache=self._blas_cache, refit_meta_out=refit_meta,
        )
        self._upload_bvh_tuple(res, op_paths)
        self._apply_bvh_meta(refit_meta, batches, purposes)
        self._uploaded_geom_sig = geom_sig
        self._uploaded_mat_sig = mat_sig
        self._material_dirty = False
        self._building_geom_sig = None
        self.bvh_rebuilds += 1
        return True

    def _bind_tex2d(self, unit: int, tid: Optional[int], loc: int):
        if loc < 0:
            return
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(tid or 0))
        GL.glUniform1i(loc, unit)

    def render(
        self,
        gl_renderer: Any,
        view_mat: np.ndarray,
        proj_mat: np.ndarray,
        eye_pos: Sequence[float],
        viewport_width: int,
        viewport_height: int,
        target_fbo: int = 0,
        rtx_mode: bool = False,
        camera_moved: bool = False,
        target_base_size: Optional[Tuple[int, int]] = None,
        display_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> bool:
        """Executes progressive path tracing, optional À-Trous denoising, and OCIO display.

        Returns True when additional progressive samples remain to be accumulated.
        """
        width = int(viewport_width)
        height = int(viewport_height)
        if width <= 0 or height <= 0:
            return False
        if not self._use_optix_active():
            if not self.pt_shader.ensure_compiled():
                return False
        if not self.display_shader.ensure_compiled():
            return False

        t_frame0 = time.perf_counter()
        self._ensure_quad()
        out_fbo = int(target_fbo) if int(target_fbo) > 0 else int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        prev_fbo = out_fbo

        if self._bvh_result is not None:
            self._consume_ready_bvh_result()

        if self._scene_dirty or (bool(self._use_optix_active()) != bool(self._optix_active)):
            ready = self._rebuild_gpu_scene(gl_renderer, allow_async=True)
            if not ready:
                return True
        elif self._material_dirty:
            if self._use_optix_active():
                ready = self._sync_optix_materials_only(gl_renderer)
            else:
                ready = self._rebuild_gpu_scene(gl_renderer, allow_async=True)
            if not ready:
                return True

        view = np.asarray(view_mat, dtype=np.float32).reshape(4, 4)
        proj = np.asarray(proj_mat, dtype=np.float32).reshape(4, 4)
        try:
            inv_proj = np.linalg.inv(proj).astype(np.float32)
            inv_view = np.linalg.inv(view).astype(np.float32)
        except np.linalg.LinAlgError:
            return False

        vp_bytes = view.tobytes() + proj.tobytes()
        if camera_moved or self._last_vp_mat != vp_bytes:
            self.sample_count = 0
            self.is_converged = False
            self._q_active = [False, False]
            self._render_start_time = 0.0
            self.render_elapsed_s = 0.0
            self._render_timer_done = False
            self._invalidate_oidn()
            self._last_vp_mat = vp_bytes

        # Render mode ignores L-menu overrides: always use authored Scene Lights + Shadows (fallback Default only when none exist)
        if hasattr(gl_renderer, "get_render_mode_lights"):
            eff_lights, _, dome_active, _ = gl_renderer.get_render_mode_lights()
        else:
            eff_lights, _, dome_active, _ = gl_renderer._get_effective_lights()
        light_sig = self._compute_light_sig(gl_renderer)
        if light_sig != self._last_light_state:
            self.sample_count = 0
            self.is_converged = False
            self._q_active = [False, False]
            self._render_start_time = 0.0
            self.render_elapsed_s = 0.0
            self._render_timer_done = False
            self._temporal_reset_pending = True
            self._invalidate_oidn()
            self._last_light_state = light_sig

        if target_base_size is not None:
            base_w, base_h = max(16, int(target_base_size[0])), max(16, int(target_base_size[1]))
        elif self.render_resolution_mode == "fixed":
            base_w, base_h = max(16, int(self.fixed_width)), max(16, int(self.fixed_height))
        else:
            base_w, base_h = width, height

        interactive_now = bool(camera_moved or self._interactive_active)
        res_scale = float(np.clip(self.render_res_scale, 0.03125, 1.0))
        if rtx_mode:
            eff_cap = float(np.clip(getattr(self, "rtx_vram_scale_cap", 1.0), 0.25, 1.0))
            res_scale = min(res_scale, eff_cap)
        scale = res_scale * (float(np.clip(self.interactive_scale, 0.2, 1.0)) if interactive_now else 1.0)
        rt_w = max(8, int(round(base_w * scale)))
        rt_h = max(8, int(round(base_h * scale)))
        if rt_w != self.last_rt_width or rt_h != self.last_rt_height:
            self.sample_count = 0
            self.is_converged = False
            self._q_active = [False, False]
            self._render_start_time = 0.0
            self.render_elapsed_s = 0.0
            self._render_timer_done = False
            self._invalidate_oidn()
        self.last_rt_width = rt_w
        self.last_rt_height = rt_h

        slot_idx = 1 if interactive_now else 0
        if not self._ensure_fbos(rt_w, rt_h, slot_idx=slot_idx):
            return False

        # Non-blocking check of previous frame's GPU time & active-pixel query / Compute SSBO
        prev_q = 1 - self._q_idx
        if self._q_active[prev_q]:
            try:
                qt_id = self._q_time[prev_q]
                t_avail = bool(qt_id and GL.glGetQueryObjectiv(qt_id, GL.GL_QUERY_RESULT_AVAILABLE))
                if t_avail:
                    gpu_ns = int(GL.glGetQueryObjectiv(qt_id, GL.GL_QUERY_RESULT))
                    self._last_gpu_ms = max(0.0, float(gpu_ns) / 1_000_000.0)
                if self._q_used_compute[prev_q]:
                    if t_avail and self._stats_ssbos[prev_q]:
                        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._stats_ssbos[prev_q])
                        out_u = (ctypes.c_uint32 * 1)()
                        GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, 4, out_u)
                        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
                        any_px = int(out_u[0])
                        self._q_active[prev_q] = False
                        if (
                            any_px == 0
                            and self.adaptive_sampling
                            and not interactive_now
                            and self.sample_count >= max(1, int(self.adaptive_min_samples))
                        ):
                            self.is_converged = True
                else:
                    qa_id = self._q_any[prev_q]
                    if qa_id and GL.glGetQueryObjectiv(qa_id, GL.GL_QUERY_RESULT_AVAILABLE):
                        any_px = int(GL.glGetQueryObjectiv(qa_id, GL.GL_QUERY_RESULT))
                        self._q_active[prev_q] = False
                        if (
                            any_px == 0
                            and self.adaptive_sampling
                            and not interactive_now
                            and self.sample_count >= max(1, int(self.adaptive_min_samples))
                        ):
                            self.is_converged = True
            except Exception:
                self._q_active[prev_q] = False

        target_samples = 1 if interactive_now else max(1, int(self.max_samples))
        spf = 1
        if self._render_start_time <= 0.0:
            self._render_start_time = t_frame0
            self.render_elapsed_s = 0.0
            self._render_timer_done = False

        if (not self.is_converged or interactive_now) and self.sample_count < target_samples:
            use_optix = bool(
                self._use_optix_active()
                and self._optix_engine is not None
                and self._optix_engine._initialized
            )
            use_compute = bool(
                (not use_optix)
                and self.prefer_compute
                and self.compute_shader.ensure_compiled()
                and len(self._ssbo_bufs) == 5
            )
            if interactive_now:
                spf = 1
            elif rtx_mode:
                req_spf = max(1, int(self.rtx_samples_per_frame))
                heavy_scene = bool(
                    int(getattr(self, "_num_tris", 0) or 0) > 250_000
                    or (int(rt_w) * int(rt_h)) > 1_200_000
                )
                if self._last_gpu_ms > 50.0 or (self.sample_count == 0 and heavy_scene):
                    spf = 1
                elif self._last_gpu_ms > 25.0:
                    spf = min(req_spf, 2)
                else:
                    spf = req_spf
            else:
                if self.sample_count == 0:
                    spf = 1
                elif self.sample_count < 8:
                    spf = 2
                elif self._last_gpu_ms < 25.0:
                    spf = 4
                else:
                    spf = 2
            spf = max(1, min(spf, target_samples - self.sample_count))

            write_idx = self._ping_idx
            read_idx = 1 - write_idx

            dome_tex_id = None
            dome_cdf_id = None
            has_dome_map = 0
            has_dome_cdf = 0
            dome_cs = 1
            dome_fmt = int(getattr(gl_renderer, "dome_texture_format", 0) or 0)
            dome_path = getattr(gl_renderer, "dome_texture_path", None)
            defer_dome = bool(getattr(gl_renderer, "_defer_uncached_dome_ibl", False))
            if dome_active and dome_path:
                dome_tex_id = TextureManager.peek_texture(dome_path) if defer_dome else TextureManager.get_texture(dome_path)
                if dome_tex_id:
                    has_dome_map = 1
                    try:
                        cm = ColorManager.get_instance()
                        dcs = cm.resolve_file_colorspace(dome_path).lower()
                        if "srgb encoded" in dcs:
                            dome_cs = 0
                        elif "acescg" in dcs:
                            dome_cs = 2
                        elif "aces2065" in dcs:
                            dome_cs = 3
                        else:
                            dome_cs = 1
                    except Exception:
                        low_p = str(dome_path).lower()
                        dome_cs = 1 if low_p.endswith((".exr", ".hdr", ".rat")) else 0
                    dome_cdf_id = (
                        TextureManager.peek_dome_cdf_texture(dome_path, dome_format=dome_fmt)
                        if defer_dome
                        else TextureManager.get_dome_cdf_texture(dome_path, dome_format=dome_fmt)
                    )
                    if dome_cdf_id:
                        has_dome_cdf = 1

            optix_rendered = False
            if use_optix:
                if not bool(getattr(self, "rtx_enable_restir", True)):
                    self._optix_engine.free_restir_buffers()
                t_opt0 = time.perf_counter()
                try:
                    active_px = self._optix_engine.render_frame(
                        gl_renderer,
                        self,
                        inv_view,
                        inv_proj,
                        eye_pos,
                        rt_w,
                        rt_h,
                        spf,
                        interactive_now,
                        write_idx,
                        eff_lights,
                        dome_active,
                        has_dome_map,
                        has_dome_cdf,
                        dome_cs,
                        dome_tex_id,
                        dome_cdf_id,
                        reset_temporal=bool(self._temporal_reset_pending),
                    )
                    self._last_gpu_ms = max(0.0, (time.perf_counter() - t_opt0) * 1000.0)
                    denoise_mode_chk = str(getattr(self, "rtx_denoiser_mode", "auto") or "auto").lower()
                    eff_min_smp = max(1, int(self.adaptive_min_samples))
                    if rtx_mode and getattr(self, "rtx_enable_restir", True) and denoise_mode_chk == "auto":
                        eff_min_smp = max(eff_min_smp, 48)
                    if (
                        active_px == 0
                        and self.adaptive_sampling
                        and not interactive_now
                        and (self.sample_count + spf) >= eff_min_smp
                    ):
                        self.is_converged = True
                    optix_rendered = True
                except Exception as e:
                    print(f"[OptiX Render Fallback]: {e}")
                    if self._optix_engine is not None:
                        self._optix_engine._failed = True
                    self._optix_active = False

            if not optix_rendered:
                self._render_glsl_trace(
                    gl_renderer, inv_proj, inv_view, eye_pos, rt_w, rt_h, spf, rtx_mode,
                    interactive_now, eff_lights, dome_active, has_dome_map, has_dome_cdf,
                    dome_cs, dome_tex_id, dome_cdf_id, use_compute, write_idx, read_idx,
                )

            self.sample_count += spf
            self._ping_idx = 1 - write_idx

        latest_idx = 1 - self._ping_idx
        accum_tex = self._tex_accum[latest_idx]
        gbuf_tex = self._tex_gbuf[0]
        albedo_tex = self._tex_albedo[latest_idx]

        # Hybrid Denoiser in RTX mode: Variance-Guided 5-Pass GPU SVGF + Deferred Intel OIDN AI (CUDA/CPU)
        display_tex = accum_tex
        remodulate = 0
        denoise_mode = str(getattr(self, "rtx_denoiser_mode", "auto") or "auto").lower()
        use_oidn_mode = bool(rtx_mode and self.rtx_enable_denoiser and denoise_mode in ("auto", "oidn"))

        if use_oidn_mode and not interactive_now:
            is_final = bool(self.is_converged or self.sample_count >= target_samples)
            oidn_min_smp = min(4, target_samples)
            is_oidn_milestone = bool(
                self.sample_count >= oidn_min_smp
                and (
                    self.sample_count in (4, 8, 16, 32, 64, 128)
                    or (self.sample_count % 32 == 0)
                )
            )
            # In "auto" mode, defer expensive OIDN until final convergence; in "oidn" mode run at >=4 SPP milestones / final.
            should_run_oidn_now = bool(is_final or (denoise_mode == "oidn" and is_oidn_milestone))
            used_zero_copy_oidn = False
            if should_run_oidn_now:
                s_key = getattr(self.oidn_denoiser, "_shared_key", None)
                already_oidn_alloc = bool(
                    self.oidn_denoiser._shared_filter is not None
                    and s_key is not None
                    and len(s_key) >= 6
                    and int(s_key[4]) == int(rt_w)
                    and int(s_key[5]) == int(rt_h)
                )
                allow_zc_cuda = bool(
                    self._optix_active
                    and self._optix_engine is not None
                    and self._optix_engine._initialized
                    and self.oidn_denoiser.is_cuda_shared_supported()
                )
                if allow_zc_cuda and denoise_mode == "auto" and not already_oidn_alloc:
                    free_b, _ = get_cuda_mem_info()
                    oidn_need_b = max(1_600_000_000, int(rt_w) * int(rt_h) * 340 + 700_000_000)
                    if (not getattr(self, "_rtx_oidn_cuda_safe", True)) or (free_b > 0 and free_b < oidn_need_b):
                        allow_zc_cuda = False
                        self._optix_engine.release_oidn_buffers()

                if allow_zc_cuda:
                    should_zc = (self._oidn_last_submitted_sample != self.sample_count)
                    if should_zc:
                        oidn_tid = self._ensure_oidn_tex(rt_w, rt_h, slot_idx)
                        if oidn_tid and self._optix_engine.denoise_to_gl_zero_copy(self.oidn_denoiser, oidn_tid, rt_w, rt_h):
                            self._oidn_tex_valid = True
                            self._oidn_last_sample = int(self.sample_count)
                            self._oidn_last_submitted_sample = int(self.sample_count)
                    used_zero_copy_oidn = bool(self._oidn_tex_valid and self._oidn_tex)

                if not used_zero_copy_oidn:
                    ready = self.oidn_denoiser.consume_ready(self._oidn_gen, rt_w, rt_h)
                    if ready is not None:
                        done_smp, out_rgba = ready
                        oidn_tid = self._ensure_oidn_tex(rt_w, rt_h, slot_idx)
                        if oidn_tid:
                            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, oidn_tid)
                            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, rt_w, rt_h, GL.GL_RGBA, GL.GL_FLOAT, out_rgba)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                            self._oidn_tex_valid = True
                            self._oidn_last_sample = int(done_smp)

                    if self.sample_count >= oidn_min_smp and not self.oidn_denoiser.is_busy():
                        should_submit = (self._oidn_last_submitted_sample != self.sample_count)
                        if should_submit:
                            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, accum_tex)
                            acc_raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, albedo_tex)
                            alb_raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, gbuf_tex)
                            gbuf_raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                            acc_np = np.frombuffer(acc_raw, dtype=np.float32).reshape(rt_h, rt_w, 4).copy()
                            alb_np = np.frombuffer(alb_raw, dtype=np.float32).reshape(rt_h, rt_w, 4).copy()
                            gbuf_np = np.frombuffer(gbuf_raw, dtype=np.float32).reshape(rt_h, rt_w, 4).copy()
                            if self.oidn_denoiser.submit_async(
                                self._oidn_gen,
                                self.sample_count,
                                acc_np,
                                alb_np,
                                gbuf_np,
                                force_cpu=(denoise_mode == "auto"),
                            ):
                                self._oidn_last_submitted_sample = self.sample_count

        if rtx_mode and self.rtx_enable_denoiser:
            if not interactive_now and use_oidn_mode and self._oidn_tex_valid and self._oidn_tex:
                display_tex = self._oidn_tex
                remodulate = 0
            elif (
                self._optix_active
                and self._optix_engine is not None
                and self._optix_engine._initialized
                and self._denoise_texs[0]
                and self._optix_engine.run_svgf_to_gl_zero_copy(
                    self._denoise_texs[0],
                    rt_w,
                    rt_h,
                    use_restir_demod=bool(getattr(self, "rtx_enable_restir", True)),
                    reset_history=bool(self._temporal_reset_pending or (not interactive_now and self.sample_count <= spf)),
                    sample_count=int(self.sample_count),
                    interactive_mode=bool(interactive_now),
                )
            ):
                display_tex = self._denoise_texs[0]
                remodulate = 0
                self._temporal_reset_pending = False
            elif self.denoise_shader.ensure_compiled():
                dsh = self.denoise_shader
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glDisable(GL.GL_CULL_FACE)
                GL.glDisable(GL.GL_BLEND)
                GL.glUseProgram(dsh.program)
                GL.glUniform2f(dsh.loc_texel_size, 1.0 / float(rt_w), 1.0 / float(rt_h))
                GL.glUniform1i(dsh.loc_sample_count, int(self.sample_count))

                self._bind_tex2d(1, gbuf_tex, dsh.loc_gbuf)
                self._bind_tex2d(2, albedo_tex, dsh.loc_albedo)

                passes = (
                    (accum_tex, 0, 1, 1, 0),
                    (self._denoise_texs[0], 1, 2, 0, 1),
                    (self._denoise_texs[1], 0, 4, 0, 2),
                    (self._denoise_texs[0], 1, 8, 0, 3),
                    (self._denoise_texs[1], 0, 16, 0, 4),
                )
                for src_tex, dst_idx, step_sz, demod_flag, pass_idx in passes:
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._denoise_fbos[dst_idx])
                    GL.glDrawBuffers(1, [GL.GL_COLOR_ATTACHMENT0])
                    GL.glViewport(0, 0, rt_w, rt_h)
                    self._bind_tex2d(0, src_tex, dsh.loc_input)
                    GL.glUniform1i(dsh.loc_step_size, int(step_sz))
                    GL.glUniform1i(dsh.loc_demodulate, int(demod_flag))
                    if dsh.loc_pass_idx >= 0:
                        GL.glUniform1i(dsh.loc_pass_idx, int(pass_idx))
                    self._draw_quad(dsh.attrib_pos)

                GL.glUseProgram(0)
                display_tex = self._denoise_texs[0]
                remodulate = 1

        self._temporal_reset_pending = False

        # Final OCIO ACES Display pass to viewport FBO
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, out_fbo)
        if display_rect is not None:
            gx, gy, gw, gh = [int(v) for v in display_rect]
            GL.glViewport(0, 0, width, height)
            GL.glClearColor(0.08, 0.08, 0.09, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glViewport(gx, gy, max(1, gw), max(1, gh))
        else:
            GL.glViewport(0, 0, width, height)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_ALWAYS)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

        d_sh = self.display_shader
        GL.glUseProgram(d_sh.program)
        self._bind_tex2d(0, display_tex, d_sh.loc_accum_tex)
        self._bind_tex2d(1, accum_tex, d_sh.loc_raw_accum_tex)
        self._bind_tex2d(2, albedo_tex, d_sh.loc_albedo_tex)
        gbuf_tex_id = int(self._tex_gbuf[0] or 0)
        self._bind_tex2d(4, gbuf_tex_id, d_sh.loc_gbuf_tex)
        if d_sh.loc_write_depth >= 0:
            GL.glUniform1i(d_sh.loc_write_depth, 1 if gbuf_tex_id else 0)
        if d_sh.loc_view_proj >= 0:
            vp_mat = np.ascontiguousarray(view @ proj, dtype=np.float32)
            GL.glUniformMatrix4fv(d_sh.loc_view_proj, 1, GL.GL_FALSE, vp_mat.ravel())
        if d_sh.loc_inv_proj >= 0:
            GL.glUniformMatrix4fv(d_sh.loc_inv_proj, 1, GL.GL_FALSE, inv_proj.ravel())
        if d_sh.loc_inv_view >= 0:
            GL.glUniformMatrix4fv(d_sh.loc_inv_view, 1, GL.GL_FALSE, inv_view.ravel())
        if d_sh.loc_eye_pos >= 0:
            GL.glUniform3f(d_sh.loc_eye_pos, float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2]))
        GL.glUniform1i(d_sh.loc_remodulate, int(remodulate))

        ocio_en = 1
        disp_mode = 0
        view_mode = 0
        try:
            from usd_composer.core.color_manager import ColorManager
            cm = ColorManager.get_instance()
            if cm is not None:
                ocio_en = 1 if getattr(cm, "ocio_enabled", True) else 0
                d_str = str(getattr(cm, "active_display", "sRGB"))
                v_str = str(getattr(cm, "active_view", "ACES"))
                if "P3" in d_str:
                    disp_mode = 1
                elif "1886" in d_str:
                    disp_mode = 2
                elif "Raw" in d_str:
                    disp_mode = 3
                if "Un-tone" in v_str:
                    view_mode = 1
                elif "Raw" in v_str:
                    view_mode = 2
        except Exception as _exc:
            _LOGGER.debug("ColorManager display/view lookup failed: %s", _exc)
        cmode_str = str(getattr(gl_renderer, "color_mode", "ACES"))
        if cmode_str == "Raw":
            view_mode = 2
        elif cmode_str == "sRGB":
            view_mode = 1

        GL.glUniform1i(d_sh.loc_ocio_enabled, int(ocio_en))
        GL.glUniform1i(d_sh.loc_display_mode, int(disp_mode))
        GL.glUniform1i(d_sh.loc_view_mode, int(view_mode))
        if getattr(d_sh, "loc_exposure", -1) >= 0:
            GL.glUniform1f(d_sh.loc_exposure, float(getattr(gl_renderer, "exposure", 0.0)))

        ocio_lut_tid = None
        if ocio_en and view_mode != 2:
            try:
                from usd_composer.core.color_manager import ColorManager
                ocio_lut_tid = TextureManager.get_ocio_lut_texture(ColorManager.get_instance())
            except Exception:
                ocio_lut_tid = None
        if ocio_lut_tid and d_sh.loc_ocio_lut3d >= 0:
            GL.glActiveTexture(GL.GL_TEXTURE3)
            GL.glBindTexture(GL.GL_TEXTURE_3D, int(ocio_lut_tid))
            GL.glUniform1i(d_sh.loc_ocio_lut3d, 3)
            GL.glUniform1i(d_sh.loc_has_ocio_lut, 1)
        elif d_sh.loc_has_ocio_lut >= 0:
            GL.glUniform1i(d_sh.loc_has_ocio_lut, 0)

        self._draw_quad(d_sh.attrib_pos)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glUseProgram(0)

        # Clean GL state
        GL.glViewport(0, 0, width, height)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        now_t = time.perf_counter()
        cpu_ms = (now_t - t_frame0) * 1000.0
        self.last_render_ms = max(cpu_ms, float(self._last_gpu_ms))
        trace_more = (not interactive_now) and (not self.is_converged) and (self.sample_count < target_samples)
        oidn_pending = bool(
            rtx_mode
            and self.rtx_enable_denoiser
            and not interactive_now
            and denoise_mode in ("auto", "oidn")
            and self.oidn_denoiser.is_busy()
        )
        more = trace_more or oidn_pending
        if not interactive_now and not self._render_timer_done and self._render_start_time > 0.0:
            self.render_elapsed_s = max(0.0, now_t - self._render_start_time)
            if not trace_more:
                self._render_timer_done = True
        return more

    def _render_glsl_trace(
        self,
        gl_renderer: Any,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        eye_pos: Sequence[float],
        rt_w: int,
        rt_h: int,
        spf: int,
        rtx_mode: bool,
        interactive_now: bool,
        eff_lights: Sequence[Any],
        dome_active: bool,
        has_dome_map: int,
        has_dome_cdf: int,
        dome_cs: int,
        dome_tex_id: Optional[int],
        dome_cdf_id: Optional[int],
        use_compute: bool,
        write_idx: int,
        read_idx: int,
    ):
        """Executes the legacy GLSL Compute/Fragment BVH path tracing pass."""
        if use_compute and not (self.compute_shader.ensure_compiled() and len(self._ssbo_bufs) == 5):
            use_compute = False
        sh = self.compute_shader if use_compute else self.pt_shader
        if not sh.ensure_compiled():
            return
        sh.bind()

        GL.glUniformMatrix4fv(sh.get_loc("u_inv_proj"), 1, GL.GL_FALSE, inv_proj.ravel())
        GL.glUniformMatrix4fv(sh.get_loc("u_inv_view"), 1, GL.GL_FALSE, inv_view.ravel())
        GL.glUniform3f(sh.get_loc("u_eye_pos"), float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2]))
        GL.glUniform2f(sh.get_loc("u_resolution"), float(rt_w), float(rt_h))
        GL.glUniform1i(sh.get_loc("u_sample_count"), int(self.sample_count))
        GL.glUniform1i(sh.get_loc("u_spf"), int(spf))
        GL.glUniform1i(sh.get_loc("u_max_bounces"), max(1, int(self.max_bounces)))
        GL.glUniform1i(sh.get_loc("u_num_tris"), int(self._num_tris))
        GL.glUniform1i(sh.get_loc("u_num_nodes"), int(self._num_nodes))
        GL.glUniform1i(sh.get_loc("u_static_num_nodes"), int(self._static_num_nodes))
        GL.glUniform1i(sh.get_loc("u_use_tlas"), 1 if self._use_tlas else 0)
        GL.glUniform1i(sh.get_loc("u_dyn_bvh_root"), int(self._dyn_bvh_root))
        GL.glUniform1i(sh.get_loc("u_dyn_tri_start"), int(self._dyn_tri_start))
        GL.glUniformMatrix4fv(sh.get_loc("u_dyn_world_mat"), 1, GL.GL_FALSE, self._dyn_world_col.ravel())
        GL.glUniformMatrix4fv(sh.get_loc("u_dyn_inv_mat"), 1, GL.GL_FALSE, self._dyn_inv_col.ravel())
        GL.glUniformMatrix3fv(sh.get_loc("u_dyn_norm_mat"), 1, GL.GL_FALSE, self._dyn_norm_col.ravel())
        GL.glUniform1f(sh.get_loc("u_firefly_clamp"), float(self.firefly_clamp))
        GL.glUniform1i(sh.get_loc("u_rtx_mode"), 1 if rtx_mode else 0)
        GL.glUniform1i(sh.get_loc("u_interactive_mode"), 1 if interactive_now else 0)
        GL.glUniform1f(sh.get_loc("u_frame_seed"), float((time.perf_counter() * 100.0) % 1000.0))
        GL.glUniform1i(sh.get_loc("u_adaptive_sampling"), 1 if (self.adaptive_sampling and not interactive_now) else 0)
        GL.glUniform1i(sh.get_loc("u_adaptive_min_samples"), max(4, int(self.adaptive_min_samples)))
        GL.glUniform1f(sh.get_loc("u_adaptive_threshold"), max(0.001, float(self.adaptive_threshold)))

        pt_lights = [l for l in eff_lights if not (has_dome_cdf and getattr(l, "is_dome_virtual", False))]
        n_lights = min(len(pt_lights), 8)
        has_any_scene_light = bool(n_lights > 0 or dome_active)
        is_empty_scene_lights = (
            str(getattr(gl_renderer, "lighting_mode", "Default Lights")) == "Scene Lights"
            and not has_any_scene_light
        )
        lmode_i = 1 if (has_any_scene_light or is_empty_scene_lights) else 0
        bg_rgb = (0.05, 0.05, 0.06) if is_empty_scene_lights else (0.0, 0.0, 0.0)
        GL.glUniform1i(sh.get_loc("u_lighting_mode"), lmode_i)
        GL.glUniform1i(sh.get_loc("u_has_dome_light"), 1 if dome_active else 0)
        GL.glUniform1i(sh.get_loc("u_has_dome_map"), int(has_dome_map))
        GL.glUniform1i(sh.get_loc("u_has_dome_cdf"), int(has_dome_cdf))
        GL.glUniform1i(sh.get_loc("u_dome_colorspace"), int(dome_cs))
        d_col = getattr(gl_renderer, "dome_color", (1.0, 1.0, 1.0))
        GL.glUniform3f(sh.get_loc("u_dome_color"), float(d_col[0]), float(d_col[1]), float(d_col[2]))
        GL.glUniform1f(sh.get_loc("u_dome_intensity"), float(getattr(gl_renderer, "dome_intensity", 1.0)))
        drot = np.asarray(getattr(gl_renderer, "dome_rotation_mat", np.eye(3)), dtype=np.float32).ravel()
        GL.glUniformMatrix3fv(sh.get_loc("u_dome_rot_mat"), 1, GL.GL_FALSE, drot)
        GL.glUniform1i(sh.get_loc("u_show_dome_bg"), 1 if getattr(gl_renderer, "show_dome_background", False) else 0)
        GL.glUniform3f(sh.get_loc("u_bg_color"), float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]))
        GL.glUniform1i(sh.get_loc("u_enable_shadows"), 1)
        GL.glUniform1i(sh.get_loc("u_enable_diffuse"), 1)
        GL.glUniform1i(sh.get_loc("u_enable_specular"), 1)
        GL.glUniform1f(sh.get_loc("u_meters_per_unit"), max(1e-4, min(100.0, float(getattr(gl_renderer, "stage_meters_per_unit", 1.0)))))

        GL.glUniform1i(sh.get_loc("u_num_lights"), n_lights)
        lt_map = {"distant": 0, "point": 1, "sphere": 1, "rect": 2, "disk": 3, "cylinder": 4, "spot": 5}
        for li in range(n_lights):
            lt = pt_lights[li]
            lt_raw = getattr(lt, "light_type", 0)
            lt_int = int(lt_raw) if isinstance(lt_raw, (int, np.integer)) else lt_map.get(str(lt_raw).lower(), 0)
            GL.glUniform1i(sh.loc_light_type[li], lt_int)
            pos = getattr(lt, "position", (0.0, 0.0, 0.0))
            ldir = getattr(lt, "direction", (0.0, -1.0, 0.0))
            lright = getattr(lt, "right", (1.0, 0.0, 0.0))
            lup = getattr(lt, "up", (0.0, 1.0, 0.0))
            lsize = getattr(lt, "size", (1.0, 1.0))
            lcol = getattr(lt, "color", (1.0, 1.0, 1.0))
            lrad = getattr(lt, "radius", None)
            if lrad is None:
                lrad = max(float(lsize[0]), float(lsize[1])) * 0.5
            GL.glUniform3f(sh.loc_light_pos[li], float(pos[0]), float(pos[1]), float(pos[2]))
            GL.glUniform3f(sh.loc_light_dir[li], float(ldir[0]), float(ldir[1]), float(ldir[2]))
            if sh.loc_light_right[li] >= 0:
                GL.glUniform3f(sh.loc_light_right[li], float(lright[0]), float(lright[1]), float(lright[2]))
            if sh.loc_light_up[li] >= 0:
                GL.glUniform3f(sh.loc_light_up[li], float(lup[0]), float(lup[1]), float(lup[2]))
            if sh.loc_light_size[li] >= 0:
                GL.glUniform2f(sh.loc_light_size[li], float(lsize[0]), float(lsize[1]))
            GL.glUniform3f(sh.loc_light_color[li], float(lcol[0]), float(lcol[1]), float(lcol[2]))
            GL.glUniform1f(sh.loc_light_intensity[li], float(getattr(lt, "intensity", 1.0)))
            GL.glUniform1f(sh.loc_light_radius[li], float(lrad))
            if sh.loc_light_cone_angle[li] >= 0:
                GL.glUniform1f(sh.loc_light_cone_angle[li], float(getattr(lt, "cone_angle", 180.0)))
            if sh.loc_light_cone_softness[li] >= 0:
                GL.glUniform1f(sh.loc_light_cone_softness[li], float(getattr(lt, "cone_softness", 0.0)))
            GL.glUniform1i(sh.loc_light_is_dome_virtual[li], 1 if getattr(lt, "is_dome_virtual", False) else 0)

        cur_q = self._q_idx
        started_q = False

        if use_compute:
            for b_idx, bid in enumerate(self._ssbo_bufs):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, b_idx, bid)
            if self._inst_ssbo:
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 6, self._inst_ssbo)
            stats_bid = self._stats_ssbos[cur_q]
            if stats_bid:
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, stats_bid)
                GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, 4, np.zeros((1,), dtype=np.uint32))
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 5, stats_bid)

            GL.glBindImageTexture(0, self._tex_accum[read_idx], 0, GL.GL_FALSE, 0, GL.GL_READ_ONLY, GL.GL_RGBA32F)
            GL.glBindImageTexture(1, self._tex_accum[write_idx], 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA32F)
            GL.glBindImageTexture(2, self._tex_gbuf[0], 0, GL.GL_FALSE, 0, GL.GL_READ_WRITE, GL.GL_RGBA32F)
            GL.glBindImageTexture(3, self._tex_albedo[read_idx], 0, GL.GL_FALSE, 0, GL.GL_READ_ONLY, GL.GL_RGBA32F)
            GL.glBindImageTexture(4, self._tex_albedo[write_idx], 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA32F)

            is_udim = bool(len(getattr(self, "_udim_lut", [])) > 4)
            diff_arr_id = TextureManager.get_texture_array(self._diff_paths, clamp_edge=is_udim) if self._diff_paths else None
            norm_arr_id = TextureManager.get_texture_array(self._norm_paths, clamp_edge=is_udim) if self._norm_paths else None
            rough_arr_id = TextureManager.get_texture_array(self._rough_paths, clamp_edge=is_udim) if self._rough_paths else None
            op_arr_id = TextureManager.get_texture_array(self._opacity_paths, clamp_edge=True) if self._opacity_paths else None
            if getattr(self, "_udim_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 9, self._udim_ssbo)

            for u_idx, tid, loc_has, arr_loc in (
                (0, diff_arr_id, "u_has_diff_array", "u_diff_array"),
                (1, norm_arr_id, "u_has_norm_array", "u_norm_array"),
                (2, rough_arr_id, "u_has_rough_array", "u_rough_array"),
                (5, op_arr_id, "u_has_opacity_array", "u_opacity_array"),
            ):
                GL.glActiveTexture(GL.GL_TEXTURE0 + u_idx)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, int(tid or 0))
                GL.glUniform1i(sh.get_loc(arr_loc), u_idx)
                GL.glUniform1i(sh.get_loc(loc_has), 1 if tid else 0)

            self._bind_tex2d(3, dome_tex_id, sh.get_loc("u_dome_map"))
            self._bind_tex2d(4, dome_cdf_id, sh.get_loc("u_dome_cdf"))

            try:
                if self._q_time[cur_q]:
                    GL.glBeginQuery(GL.GL_TIME_ELAPSED, self._q_time[cur_q])
                    started_q = True
            except Exception:
                started_q = False

            GL.glDispatchCompute((rt_w + 7) // 8, (rt_h + 7) // 8, 1)
            GL.glMemoryBarrier(
                GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                | GL.GL_TEXTURE_FETCH_BARRIER_BIT
                | GL.GL_SHADER_STORAGE_BARRIER_BIT
                | GL.GL_BUFFER_UPDATE_BARRIER_BIT
            )

            if started_q:
                try:
                    GL.glEndQuery(GL.GL_TIME_ELAPSED)
                    self._q_active[cur_q] = True
                    self._q_used_compute[cur_q] = True
                    self._q_idx = 1 - cur_q
                except Exception:
                    self._q_active[cur_q] = False
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        else:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ids[write_idx])
            if self.sample_count == 0:
                GL.glDrawBuffers(3, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1, GL.GL_COLOR_ATTACHMENT2])
            else:
                GL.glDrawBuffers(3, [GL.GL_COLOR_ATTACHMENT0, GL.GL_NONE, GL.GL_COLOR_ATTACHMENT2])
            GL.glViewport(0, 0, rt_w, rt_h)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glDisable(GL.GL_BLEND)

            tbo_names = ("u_bvh_tex", "u_tri_verts", "u_tri_norms", "u_tri_tans", "u_tri_mats")
            for u_idx, tname in enumerate(tbo_names):
                loc = sh.get_loc(tname)
                if loc >= 0 and u_idx < len(self._tbo_texs):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + u_idx)
                    GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self._tbo_texs[u_idx])
                    GL.glUniform1i(loc, u_idx)
            inst_loc = sh.get_loc("u_inst_tex")
            if inst_loc >= 0 and self._inst_tbo_tex:
                GL.glActiveTexture(GL.GL_TEXTURE12)
                GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self._inst_tbo_tex)
                GL.glUniform1i(inst_loc, 12)

            self._bind_tex2d(5, self._tex_accum[read_idx], sh.get_loc("u_prev_accum"))
            self._bind_tex2d(6, self._tex_albedo[read_idx], sh.get_loc("u_prev_albedo"))
            self._bind_tex2d(7, dome_tex_id, sh.get_loc("u_dome_map"))

            is_udim = bool(len(getattr(self, "_udim_lut", [])) > 4)
            diff_arr_id = TextureManager.get_texture_array(self._diff_paths, clamp_edge=is_udim) if self._diff_paths else None
            norm_arr_id = TextureManager.get_texture_array(self._norm_paths, clamp_edge=is_udim) if self._norm_paths else None
            rough_arr_id = TextureManager.get_texture_array(self._rough_paths, clamp_edge=is_udim) if self._rough_paths else None
            op_arr_id = TextureManager.get_texture_array(self._opacity_paths, clamp_edge=True) if self._opacity_paths else None
            if getattr(self, "_udim_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 9, self._udim_ssbo)
            for u_idx, tid, loc_has, arr_loc in (
                (8, diff_arr_id, "u_has_diff_array", "u_diff_array"),
                (9, norm_arr_id, "u_has_norm_array", "u_norm_array"),
                (10, rough_arr_id, "u_has_rough_array", "u_rough_array"),
                (11, op_arr_id, "u_has_opacity_array", "u_opacity_array"),
            ):
                GL.glActiveTexture(GL.GL_TEXTURE0 + u_idx)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, int(tid or 0))
                GL.glUniform1i(sh.get_loc(arr_loc), u_idx)
                GL.glUniform1i(sh.get_loc(loc_has), 1 if tid else 0)
            self._bind_tex2d(15, dome_cdf_id, sh.get_loc("u_dome_cdf"))

            try:
                if self._q_time[cur_q] and self._q_any[cur_q]:
                    GL.glBeginQuery(GL.GL_TIME_ELAPSED, self._q_time[cur_q])
                    GL.glBeginQuery(GL.GL_ANY_SAMPLES_PASSED, self._q_any[cur_q])
                    started_q = True
            except Exception:
                started_q = False

            self._draw_quad(sh.attrib_pos)

            if started_q:
                try:
                    GL.glEndQuery(GL.GL_ANY_SAMPLES_PASSED)
                    GL.glEndQuery(GL.GL_TIME_ELAPSED)
                    self._q_active[cur_q] = True
                    self._q_used_compute[cur_q] = False
                    self._q_idx = 1 - cur_q
                except Exception:
                    self._q_active[cur_q] = False

        sh.unbind()

    def cleanup(self):
        if self._optix_engine is not None:
            self._optix_engine.cleanup()
            self._optix_engine = None
        self._optix_active = False
        self.oidn_denoiser.destroy()
        self._destroy_tbos()
        self._destroy_fbos()
        vaos = getattr(self, "_quad_vaos", None)
        if vaos:
            cur_ctx = int(_current_gl_ctx_id())
            vao_list = [
                int(v)
                for k, v in vaos.items()
                if v and (not isinstance(k, tuple) or k[0] == cur_ctx or cur_ctx == 0)
            ]
            if vao_list:
                try:
                    GL.glDeleteVertexArrays(len(vao_list), vao_list)
                except Exception as _exc:
                    _LOGGER.debug("glDeleteVertexArrays quad cleanup failed: %s", _exc)
            vaos.clear()
        if self._quad_vbo is not None:
            try:
                GL.glDeleteBuffers(1, [self._quad_vbo])
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers quad_vbo cleanup failed: %s", _exc)
            self._quad_vbo = None
        for sh_attr in ("pt_shader", "compute_shader", "denoise_shader", "display_shader"):
            sh = getattr(self, sh_attr, None)
            if sh is not None and hasattr(sh, "dispose_gl"):
                sh.dispose_gl()

    def release_rtx_vram(self, release_optix: bool = True, release_oidn: bool = True):
        """Releases heavy RTX/OptiX/OIDN/PT-FBO/TBO VRAM while keeping contexts cheap to resume."""
        if release_optix:
            if self._optix_engine is not None and hasattr(self._optix_engine, "release_scene_vram"):
                self._optix_engine.release_scene_vram()
            self._uploaded_geom_sig = None
            self._uploaded_mat_sig = None
            self._scene_dirty = True
            self._material_dirty = True
            self._bvh_result = None
            self._bvh_building = False
        if release_oidn and getattr(self, "oidn_denoiser", None) is not None:
            self.oidn_denoiser.destroy()
            self._invalidate_oidn()
        self._destroy_fbos()
        self._destroy_tbos()
        self.rtx_vram_guard_active = False
        self.rtx_vram_guard_reason = ""
        self.rtx_vram_scale_cap = 1.0
        self._rtx_oidn_cuda_safe = True
        self.sample_count = 0
        self.is_converged = False
        self._q_active = [False, False]
        self._accum_reset_needed = True
