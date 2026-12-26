"""Two-Level Acceleration Structure (TLAS + per-prototype BLAS) builder with PrototypeBLASCache."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from usd_composer.renderer.material_compiler import CompiledMaterialIR, TextureSlotTable

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None


class PrototypeBLASCache:
    """Thread-safe cache of local-space triangle & SAH-BVH arrays per unique prototype mesh + material signature."""

    def __init__(self, max_entries: int = 512):
        self._lock = threading.Lock()
        self._entries: Dict[Any, Dict[str, Any]] = {}
        self._max_entries = int(max_entries)

    def clear(self):
        with self._lock:
            self._entries.clear()

    def get(self, key: Any, verts_ref: np.ndarray, norms_ref: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry["verts_ref"] is verts_ref and entry["norms_ref"] is norms_ref:
                return entry
            return None

    def put(self, key: Any, entry: Dict[str, Any]):
        with self._lock:
            if len(self._entries) >= self._max_entries:
                oldest_key = next(iter(self._entries))
                del self._entries[oldest_key]
            self._entries[key] = entry


class TwoLevelBVHBuilder:
    """Builds a GPU-ready Two-Level BVH: global TLAS referencing shared local-space prototype BLASes."""

    @staticmethod
    def _mat_sig(batch: Any, d_slot: int, n_slot: int, r_slot: int, op_slot: int) -> tuple:
        return CompiledMaterialIR.from_batch(batch).signature(d_slot, n_slot, r_slot, op_slot)

    @staticmethod
    def _build_local_blas(flat_builder_cls: Any, batch: Any, d_slot: int, n_slot: int, r_slot: int, op_slot: int) -> Dict[str, Any]:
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

        mat9_row = CompiledMaterialIR.from_batch(batch).to_mat9(d_slot, n_slot, r_slot, op_slot)

        if _NATIVE is not None and n_tris >= 512:
            tri_mins, tri_maxs, tri_cents = _NATIVE.compute_tri_aabbs(v_np)
        else:
            tri_v = v_np.reshape(n_tris, 3, 3)
            v0, v1, v2 = tri_v[:, 0, :], tri_v[:, 1, :], tri_v[:, 2, :]
            tri_mins = np.minimum(np.minimum(v0, v1), v2) - np.float32(1e-4)
            tri_maxs = np.maximum(np.maximum(v0, v1), v2) + np.float32(1e-4)
            tri_cents = np.float32(0.5) * (tri_mins + tri_maxs)

        if hasattr(flat_builder_cls, "_build_sah_bvh_with_meta"):
            local_bvh, order, local_num_nodes, leaf_nids, rev_levels = flat_builder_cls._build_sah_bvh_with_meta(
                tri_mins, tri_maxs, tri_cents
            )
        else:
            local_bvh, order, local_num_nodes = flat_builder_cls._build_sah_bvh(tri_mins, tri_maxs, tri_cents)
            leaf_nids = np.zeros((0,), dtype=np.int32)
            rev_levels = []

        v4_in = np.empty((n_v, 4), dtype=np.float32)
        v4_in[:, :3] = v_np
        v4_in[:, 3] = uv_np[:, 0]
        n4_in = np.empty((n_v, 4), dtype=np.float32)
        n4_in[:, :3] = n_np
        n4_in[:, 3] = uv_np[:, 1]
        t4_in = np.empty((n_v, 4), dtype=np.float32)
        t4_in[:, :3] = t_np
        t4_in[:, 3] = h_np

        v4_ord = np.ascontiguousarray(v4_in.reshape(n_tris, 3, 4)[order].reshape(-1, 4))
        n4_ord = np.ascontiguousarray(n4_in.reshape(n_tris, 3, 4)[order].reshape(-1, 4))
        t4_ord = np.ascontiguousarray(t4_in.reshape(n_tris, 3, 4)[order].reshape(-1, 4))
        mats9_ord = np.ascontiguousarray(np.broadcast_to(mat9_row[None, :, :], (n_tris, 9, 4)).reshape(-1, 4))

        loc_min = local_bvh[0, :3].copy()
        loc_max = local_bvh[1, :3].copy()

        return {
            "verts_ref": batch.vertices,
            "norms_ref": getattr(batch, "smooth_normals", None),
            "bvh": local_bvh,
            "num_nodes": int(local_num_nodes),
            "num_tris": int(n_tris),
            "v4": v4_ord,
            "n4": n4_ord,
            "t4": t4_ord,
            "mats9": mats9_ord,
            "loc_min": loc_min,
            "loc_max": loc_max,
            "order": np.ascontiguousarray(order, dtype=np.int32),
            "leaf_nids": leaf_nids,
            "rev_levels": rev_levels,
        }

    @staticmethod
    def pack_tlas_instances(ord_mats: np.ndarray, ord_roots: np.ndarray) -> np.ndarray:
        """Packs ordered (N_inst, 4, 4) world matrices and BLAS root offsets into (N_inst*10, 4) float32."""
        n_inst = len(ord_mats)
        try:
            inv_mats = np.linalg.inv(ord_mats).astype(np.float32)
        except np.linalg.LinAlgError:
            inv_mats = np.stack([np.linalg.pinv(m).astype(np.float32) for m in ord_mats], axis=0)
        try:
            norm_mats = np.linalg.inv(ord_mats[:, :3, :3]).astype(np.float32)
        except np.linalg.LinAlgError:
            norm_mats = np.stack([np.linalg.pinv(m[:3, :3]).astype(np.float32) for m in ord_mats], axis=0)

        inst_arr = np.zeros((n_inst, 10, 4), dtype=np.float32)
        inst_arr[:, 0, 0] = ord_roots
        # inv_col = inv_mats.transpose(0, 2, 1)[:, :3, :] -> rows of transpose = columns of inv_mats!
        inst_arr[:, 1:4, :] = inv_mats.transpose(0, 2, 1)[:, :3, :]
        # world_m3_col = ord_mats[:, :3, :3].transpose(0, 2, 1); .w holds world translation for TLAS refit
        inst_arr[:, 4:7, :3] = ord_mats[:, :3, :3].transpose(0, 2, 1)
        inst_arr[:, 4:7, 3] = ord_mats[:, 3, :3]
        # norm_m3_col = inv(ord_mats[:, :3, :3]) directly (row-major -> GLSL dot per row)
        inst_arr[:, 7:10, :3] = norm_mats
        return np.ascontiguousarray(inst_arr.reshape(-1, 4), dtype=np.float32)

    @classmethod
    def build(
        cls,
        flat_builder_cls: Any,
        batches: Sequence[Any],
        active_purposes: Optional[set] = None,
        exclude_proxy: bool = False,
        tex_limit_diff: int = 256,
        tex_limit_norm: int = 256,
        tex_limit_rough: int = 256,
        tex_limit_opacity: int = 128,
        opacity_paths_out: Optional[List[str]] = None,
        blas_cache: Optional[PrototypeBLASCache] = None,
        refit_meta_out: Optional[Dict[str, Any]] = None,
    ):
        """Builds compacted Two-Level BVH: (bvh_arr, v4, n4, t4, mats9, num_nodes, num_tris, diff_p, norm_p, rough_p, inst_arr)."""
        slots = TextureSlotTable(tex_limit_diff, tex_limit_norm, tex_limit_rough, tex_limit_opacity)
        diff_paths = slots.diff_paths
        norm_paths = slots.norm_paths
        rough_paths = slots.rough_paths
        opacity_paths = slots.opacity_paths

        unique_blas_list: List[Dict[str, Any]] = []
        blas_batches: List[List[Any]] = []
        blas_key_to_idx: Dict[Any, int] = {}
        inst_blas_idx: List[int] = []
        inst_mats_chunks: List[np.ndarray] = []

        for batch in batches:
            purpose = getattr(batch, "purpose", "default")
            if exclude_proxy and purpose == "proxy":
                continue
            if active_purposes is not None and purpose not in active_purposes:
                continue
            verts = getattr(batch, "vertices", None)
            if verts is None or len(verts) < 3:
                continue

            d_slot, n_slot, r_slot, op_slot = slots.assign_for_batch(batch)

            mat_sig = cls._mat_sig(batch, d_slot, n_slot, r_slot, op_slot)
            key = (id(batch.vertices), id(getattr(batch, "smooth_normals", None)), mat_sig)

            b_idx = blas_key_to_idx.get(key)
            if b_idx is None:
                entry = blas_cache.get(key, batch.vertices, getattr(batch, "smooth_normals", None)) if blas_cache is not None else None
                if entry is None:
                    entry = cls._build_local_blas(flat_builder_cls, batch, d_slot, n_slot, r_slot, op_slot)
                    if blas_cache is not None:
                        blas_cache.put(key, entry)
                b_idx = len(unique_blas_list)
                unique_blas_list.append(entry)
                blas_batches.append([batch])
                blas_key_to_idx[key] = b_idx
            else:
                blas_batches[b_idx].append(batch)

            imats = getattr(batch, "instance_matrices", None)
            if imats is not None and len(imats) > 0:
                mats_f32 = np.ascontiguousarray(imats, dtype=np.float32).reshape(-1, 4, 4)
            else:
                tm = getattr(batch, "transform_matrix", None)
                if tm is None:
                    tm = getattr(batch, "world_matrix", None)
                mats_f32 = (
                    np.ascontiguousarray(tm, dtype=np.float32).reshape(1, 4, 4)
                    if tm is not None
                    else np.eye(4, dtype=np.float32).reshape(1, 4, 4)
                )
            inst_mats_chunks.append(mats_f32)
            inst_blas_idx.extend([b_idx] * len(mats_f32))

        if not unique_blas_list or not inst_mats_chunks:
            empty = np.zeros((0, 4), dtype=np.float32)
            if opacity_paths_out is not None:
                opacity_paths_out[:] = opacity_paths
            return (empty, empty, empty, empty, empty, 0, 0, [], [], [], empty)

        all_mats = np.concatenate(inst_mats_chunks, axis=0)  # (N_inst, 4, 4)
        n_inst = len(all_mats)
        blas_idx_arr = np.asarray(inst_blas_idx, dtype=np.int32)

        # Compute world-space AABBs for all N_inst instances vectorized
        loc_mins = np.stack([b["loc_min"] for b in unique_blas_list], axis=0)[blas_idx_arr]  # (N_inst, 3)
        loc_maxs = np.stack([b["loc_max"] for b in unique_blas_list], axis=0)[blas_idx_arr]
        lc = np.float32(0.5) * (loc_mins + loc_maxs)
        le = np.float32(0.5) * (loc_maxs - loc_mins)
        m33 = all_mats[:, :3, :3]
        tr = all_mats[:, 3, :3]
        wc = np.einsum("nk,nkj->nj", lc, m33) + tr
        we = np.einsum("nk,nkj->nj", le, np.abs(m33))
        inst_mins = wc - we - np.float32(1e-4)
        inst_maxs = wc + we + np.float32(1e-4)
        inst_cents = wc

        # Build TLAS over instance AABBs
        if refit_meta_out is not None and hasattr(flat_builder_cls, "_build_sah_bvh_with_meta"):
            tlas_bvh, inst_order, tlas_num_nodes, tlas_leaf_nids, tlas_rev_levels = (
                flat_builder_cls._build_sah_bvh_with_meta(inst_mins, inst_maxs, inst_cents, max_leaf=2)
            )
        else:
            tlas_bvh, inst_order, tlas_num_nodes = flat_builder_cls._build_sah_bvh(
                inst_mins, inst_maxs, inst_cents, max_leaf=2
            )
            tlas_leaf_nids = np.zeros((0,), dtype=np.int32)
            tlas_rev_levels = []

        # Offset all unique BLASes sequentially right after [0 .. tlas_num_nodes)
        blas_roots = np.empty(len(unique_blas_list), dtype=np.int32)
        bvh_parts = [tlas_bvh]
        v4_parts, n4_parts, t4_parts, mats9_parts = [], [], [], []
        cur_node_off = int(tlas_num_nodes)
        cur_tri_off = 0
        refit_blas_entries: List[Dict[str, Any]] = []

        for k, b_ent in enumerate(unique_blas_list):
            blas_roots[k] = cur_node_off
            lb = b_ent["bvh"].copy()
            d1_w = lb[1::2, 3]
            is_leaf = d1_w > 0.0
            is_int = ~is_leaf
            if cur_tri_off > 0 and np.any(is_leaf):
                lb[0::2, 3][is_leaf] += float(cur_tri_off)
            if cur_node_off > 0 and np.any(is_int):
                lb[0::2, 3][is_int] += float(cur_node_off)
                lb[1::2, 3][is_int] -= float(cur_node_off)
            bvh_parts.append(lb)
            v4_parts.append(b_ent["v4"])
            n4_parts.append(b_ent["n4"])
            t4_parts.append(b_ent["t4"])
            mats9_parts.append(b_ent["mats9"])
            if refit_meta_out is not None:
                refit_blas_entries.append({
                    "batches": blas_batches[k],
                    "node_off": int(cur_node_off),
                    "num_nodes": int(b_ent["num_nodes"]),
                    "tri_off": int(cur_tri_off),
                    "num_tris": int(b_ent["num_tris"]),
                    "tri_order": b_ent["order"],
                    "leaf_nodes": np.ascontiguousarray(b_ent["leaf_nids"] + cur_node_off, dtype=np.int32),
                    "rev_levels": [np.ascontiguousarray(lv + cur_node_off, dtype=np.int32) for lv in b_ent["rev_levels"]],
                })
            cur_node_off += b_ent["num_nodes"]
            cur_tri_off += b_ent["num_tris"]

        bvh_all = np.ascontiguousarray(np.concatenate(bvh_parts, axis=0), dtype=np.float32)
        v4_all = np.ascontiguousarray(np.concatenate(v4_parts, axis=0), dtype=np.float32)
        n4_all = np.ascontiguousarray(np.concatenate(n4_parts, axis=0), dtype=np.float32)
        t4_all = np.ascontiguousarray(np.concatenate(t4_parts, axis=0), dtype=np.float32)
        mats9_all = np.ascontiguousarray(np.concatenate(mats9_parts, axis=0), dtype=np.float32)

        # Order and pack TLASInstance data (10 vec4 per instance -> (N_inst * 10, 4))
        ord_mats = all_mats[inst_order]  # (N_inst, 4, 4)
        ord_roots = blas_roots[blas_idx_arr[inst_order]].astype(np.float32)
        inst_flat = cls.pack_tlas_instances(ord_mats, ord_roots)

        if refit_meta_out is not None:
            refit_meta_out.clear()
            refit_meta_out.update({
                "blas_entries": refit_blas_entries,
                "tlas_leaf_nodes": np.ascontiguousarray(tlas_leaf_nids, dtype=np.int32),
                "tlas_rev_levels": tlas_rev_levels,
                "tlas_num_nodes": int(tlas_num_nodes),
                "inst_order": np.ascontiguousarray(inst_order, dtype=np.int32),
                "ord_roots": ord_roots,
                "udim_lut": list(slots.udim_lut),
            })

        if opacity_paths_out is not None:
            opacity_paths_out[:] = opacity_paths

        return (
            bvh_all,
            v4_all,
            n4_all,
            t4_all,
            mats9_all,
            cur_node_off,
            cur_tri_off,
            diff_paths,
            norm_paths,
            rough_paths,
            inst_flat,
        )
