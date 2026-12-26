"""Tests for Minifázis 3.1: C++20 + OpenMP + AVX2 nanobind geometry & LBVH accelerator."""

import time
import unittest
import numpy as np

from usd_composer.renderer import usd_composer_native
from usd_composer.renderer.pathtracer import FlatBVHBuilder
from usd_composer.renderer.prim_extractors import GprimBatchExtractor


class TestNativeAccel(unittest.TestCase):
    def test_triangulate_mixed_ngons_matches_python(self):
        rng = np.random.default_rng(42)
        counts = rng.choice([3, 4, 5, 6], size=500).astype(np.int32)
        total_idx = int(counts.sum())
        indices = rng.integers(0, 1000, size=total_idx, dtype=np.int32)

        n_tri, n_wire, n_fv = usd_composer_native.triangulate_mesh_arrays(counts, indices)
        # Force Python fallback by calling with < 64 or directly comparing expected fan logic
        py_tri, py_wire, py_fv = [], [], []
        off = 0
        for c in counts:
            ci = int(c)
            v0 = int(indices[off])
            for k in range(1, ci - 1):
                py_tri.extend([v0, int(indices[off + k]), int(indices[off + k + 1])])
                py_fv.extend([off, off + k, off + k + 1])
            for k in range(ci):
                py_wire.extend([int(indices[off + k]), int(indices[off + ((k + 1) % ci)])])
            off += ci

        np.testing.assert_array_equal(n_tri, np.array(py_tri, dtype=np.int32))
        np.testing.assert_array_equal(n_wire, np.array(py_wire, dtype=np.int32))
        np.testing.assert_array_equal(n_fv, np.array(py_fv, dtype=np.int32))

        # Also check GprimBatchExtractor uses it cleanly
        t2, w2, f2 = GprimBatchExtractor._triangulate_mesh_arrays(counts, indices)
        np.testing.assert_array_equal(t2, n_tri)
        np.testing.assert_array_equal(w2, n_wire)
        np.testing.assert_array_equal(f2, n_fv)

    def test_normals_and_tangents_match_expected(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(-5.0, 5.0, size=(900, 3)).astype(np.float32)
        tri_idx = np.arange(900, dtype=np.int32)

        for lh in (False, True):
            fn, flat_n, sm_n = usd_composer_native.compute_tri_and_angle_normals(pts, tri_idx, lh)
            self.assertEqual(fn.shape, (300, 3))
            self.assertEqual(flat_n.shape, (900, 3))
            self.assertEqual(sm_n.shape, (900, 3))
            # Unit lengths
            fn_lens = np.linalg.norm(fn, axis=1)
            self.assertTrue(np.allclose(fn_lens, 1.0, atol=1e-4))
            sm_lens = np.linalg.norm(sm_n, axis=1)
            self.assertTrue(np.allclose(sm_lens, 1.0, atol=1e-4))

        verts = pts[tri_idx]
        uvs = rng.uniform(0.0, 1.0, size=(900, 2)).astype(np.float32)
        tan = usd_composer_native.compute_tri_tangents(verts, uvs)
        self.assertEqual(tan.shape, (900, 3))
        t_lens = np.linalg.norm(tan, axis=1)
        self.assertTrue(np.all(t_lens > 0.99))

    def test_lbvh_640k_triangles_valid_and_fast(self):
        rng = np.random.default_rng(123)
        n_tris = 640_000
        centers = rng.uniform(-50.0, 50.0, size=(n_tris, 3)).astype(np.float32)
        v0 = centers + rng.uniform(-0.2, 0.2, size=(n_tris, 3)).astype(np.float32)
        v1 = centers + rng.uniform(-0.2, 0.2, size=(n_tris, 3)).astype(np.float32)
        v2 = centers + rng.uniform(-0.2, 0.2, size=(n_tris, 3)).astype(np.float32)
        verts = np.empty((n_tris * 3, 3), dtype=np.float32)
        verts[0::3] = v0
        verts[1::3] = v1
        verts[2::3] = v2

        t0 = time.perf_counter()
        tri_mins, tri_maxs, tri_cents = usd_composer_native.compute_tri_aabbs(verts)
        bvh_arr, order, num_nodes, leaf_nids, rev_levels = FlatBVHBuilder._build_sah_bvh_with_meta(
            tri_mins, tri_maxs, tri_cents, max_leaf=4
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(bvh_arr.shape, (num_nodes * 2, 4))
        self.assertEqual(len(order), n_tris)
        self.assertGreater(num_nodes, 0)
        self.assertGreater(len(leaf_nids), 0)
        self.assertGreater(len(rev_levels), 0)
        # Root node AABB must enclose all triangle bounds
        np.testing.assert_allclose(bvh_arr[0, :3], tri_mins.min(axis=0), atol=1e-3)
        np.testing.assert_allclose(bvh_arr[1, :3], tri_maxs.max(axis=0), atol=1e-3)
        # 640k tris C++ LBVH should finish far faster than Python (~15-100ms)
        self.assertLess(elapsed_ms, 1000.0, f"640k LBVH took {elapsed_ms:.1f} ms")
        print(f"\n[Native 640k LBVH] {elapsed_ms:.1f} ms ({num_nodes} nodes)")

    def test_subdiv_quads_and_uv_seams_match_python(self):
        import usd_composer.renderer.prim_extractors as pe

        # Build 10x10 open quad grid (100 quads >= 32 native threshold) with diagonal height + UV seam split
        nx, ny = 10, 10
        xs, ys = np.meshgrid(np.linspace(-2.0, 2.0, nx + 1), np.linspace(-2.0, 2.0, ny + 1), indexing="ij")
        zs = 0.25 * np.sin(xs) * np.cos(ys)
        pts = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3).astype(np.float32)
        quads = []
        fv_uvs = []
        for i in range(nx):
            for j in range(ny):
                v00 = i * (ny + 1) + j
                v10 = (i + 1) * (ny + 1) + j
                v11 = (i + 1) * (ny + 1) + (j + 1)
                v01 = i * (ny + 1) + (j + 1)
                quads.append([v00, v10, v11, v01])
                # Introduce a UV seam offset in the right half (i >= 5)
                u_off = 0.25 if i >= 5 else 0.0
                fv_uvs.extend([
                    [i / nx + u_off, j / ny],
                    [(i + 1) / nx + u_off, j / ny],
                    [(i + 1) / nx + u_off, (j + 1) / ny],
                    [i / nx + u_off, (j + 1) / ny],
                ])
        quads_np = np.array(quads, dtype=np.int32)
        uvs_np = np.array(fv_uvs, dtype=np.float32)

        for ib in ("edgeAndCorner", "edgeOnly", "none"):
            for fvar_m in ("cornersPlus1", "cornersOnly", "boundaries", "all"):
                topo_nat = []
                pts_nat, q_nat, uvs_nat = GprimBatchExtractor._subdivide_quads_step(
                    pts, quads_np, uvs_np, catmull_clark=True,
                    interpolate_boundary=ib, fvar_linear_mode=fvar_m, topo_out=topo_nat,
                )
                saved = pe._NATIVE
                pe._NATIVE = None
                try:
                    topo_py = []
                    pts_py, q_py, uvs_py = GprimBatchExtractor._subdivide_quads_step(
                        pts, quads_np, uvs_np, catmull_clark=True,
                        interpolate_boundary=ib, fvar_linear_mode=fvar_m, topo_out=topo_py,
                    )
                finally:
                    pe._NATIVE = saved

                np.testing.assert_allclose(pts_nat, pts_py, atol=1e-5)
                np.testing.assert_array_equal(q_nat, q_py)
                np.testing.assert_allclose(uvs_nat, uvs_py, atol=1e-5)
                self.assertEqual(len(topo_nat), 1)
                self.assertEqual(topo_nat[0]["n_e"], topo_py[0]["n_e"])


if __name__ == "__main__":
    unittest.main()
