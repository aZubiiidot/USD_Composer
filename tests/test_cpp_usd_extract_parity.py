"""Tests and benchmarks for Minifazis 2B (SDK-3): C++ pxr::UsdStage fast extractor parity & speedup."""

import os
import time
import unittest
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.prim_extractors import cpp_has_openusd, openusd_stage_cache_id
from usd_composer.renderer import usd_composer_native as _NATIVE

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ASSETS = [
    ("HumanFemale", "assets/HumanFemale/HumanFemale.walk.usd", 1.0),
    ("BookOpen", "assets/Davinci/BookOpen/BookOpen.usd", 0.0),
    ("CandleD", "assets/Davinci/CandleD/CandleD.usd", 0.0),
    ("Globe", "assets/Davinci/Globe/Globe.usd", 0.0),
    ("Hourglass", "assets/Davinci/Hourglass/Hourglass.usd", 0.0),
]


def _rebuild_pair(stage: Usd.Stage, time_code: float, subdiv_level: int = 0):
    r_py = UsdStageGLRenderer()
    r_py.use_cpp_usd_extract = False
    r_py.subdiv_level = subdiv_level
    r_py.rebuild_from_stage(stage, time_code=time_code)

    r_cpp = UsdStageGLRenderer()
    r_cpp.use_cpp_usd_extract = True
    r_cpp.subdiv_level = subdiv_level
    r_cpp.rebuild_from_stage(stage, time_code=time_code)
    return r_py, r_cpp


class TestCppUsdExtractParity(unittest.TestCase):
    def setUp(self):
        self.assertTrue(cpp_has_openusd(), "usd_composer_native built without UC_HAS_OPENUSD=1")

    def _assert_batches_parity(self, label: str, r_py: UsdStageGLRenderer, r_cpp: UsdStageGLRenderer):
        self.assertEqual(len(r_cpp.batches), len(r_py.batches), f"{label}: batch count mismatch")
        self.assertEqual(r_cpp.total_prims, r_py.total_prims, f"{label}: total_prims mismatch")
        self.assertEqual(r_cpp.total_verts, r_py.total_verts, f"{label}: total_verts mismatch")
        self.assertEqual(r_cpp.total_faces, r_py.total_faces, f"{label}: total_faces mismatch")
        self.assertEqual(r_cpp._deforming_mesh_paths, r_py._deforming_mesh_paths, f"{label}: deforming set mismatch")

        for b_py, b_cpp in zip(r_py.batches, r_cpp.batches):
            self.assertEqual(b_cpp.prim_path, b_py.prim_path)
            self.assertEqual(b_cpp.vertex_count, b_py.vertex_count, b_py.prim_path)
            self.assertEqual(b_cpp.face_count, b_py.face_count, b_py.prim_path)
            self.assertEqual(b_cpp.double_sided, b_py.double_sided, b_py.prim_path)
            self.assertEqual(b_cpp.is_cw, b_py.is_cw, b_py.prim_path)
            self.assertEqual(b_cpp.skel_path, b_py.skel_path, b_py.prim_path)
            self.assertEqual(b_cpp.geom_key, b_py.geom_key, b_py.prim_path)
            self.assertAlmostEqual(b_cpp.opacity, b_py.opacity, places=6, msg=b_py.prim_path)

            np.testing.assert_allclose(b_cpp.transform_matrix, b_py.transform_matrix, rtol=0, atol=1e-6, err_msg=b_py.prim_path)
            np.testing.assert_allclose(b_cpp.normal_matrix, b_py.normal_matrix, rtol=0, atol=1e-6, err_msg=b_py.prim_path)

            if b_py._tri_idx is not None and b_cpp._tri_idx is not None:
                np.testing.assert_array_equal(b_cpp._tri_idx, b_py._tri_idx, err_msg=f"{b_py.prim_path} _tri_idx")
            if b_py._wire_idx is not None and b_cpp._wire_idx is not None:
                np.testing.assert_array_equal(b_cpp._wire_idx, b_py._wire_idx, err_msg=f"{b_py.prim_path} _wire_idx")

            np.testing.assert_allclose(b_cpp.vertices, b_py.vertices, rtol=0, atol=1e-6, err_msg=f"{b_py.prim_path} vertices")
            np.testing.assert_allclose(b_cpp.wire_vertices, b_py.wire_vertices, rtol=0, atol=1e-6, err_msg=f"{b_py.prim_path} wire_vertices")
            np.testing.assert_allclose(b_cpp.uvs, b_py.uvs, rtol=0, atol=1e-6, err_msg=f"{b_py.prim_path} uvs")
            np.testing.assert_allclose(b_cpp.flat_normals, b_py.flat_normals, rtol=0, atol=1e-5, err_msg=f"{b_py.prim_path} flat_normals")
            np.testing.assert_allclose(b_cpp.smooth_normals, b_py.smooth_normals, rtol=0, atol=1e-5, err_msg=f"{b_py.prim_path} smooth_normals")
            np.testing.assert_allclose(b_cpp.tangents, b_py.tangents, rtol=0, atol=1e-5, err_msg=f"{b_py.prim_path} tangents")
            if b_py.tangent_signs is not None and b_cpp.tangent_signs is not None:
                np.testing.assert_array_equal(b_cpp.tangent_signs, b_py.tangent_signs, err_msg=f"{b_py.prim_path} tangent_signs")
            np.testing.assert_allclose(b_cpp.colors, b_py.colors, rtol=0, atol=1e-6, err_msg=f"{b_py.prim_path} colors")

            for k in range(3):
                self.assertAlmostEqual(float(b_cpp.local_bbox_min[k]), float(b_py.local_bbox_min[k]), places=5)
                self.assertAlmostEqual(float(b_cpp.local_bbox_max[k]), float(b_py.local_bbox_max[k]), places=5)
                self.assertAlmostEqual(float(b_cpp.world_bbox_min[k]), float(b_py.world_bbox_min[k]), places=5)
                self.assertAlmostEqual(float(b_cpp.world_bbox_max[k]), float(b_py.world_bbox_max[k]), places=5)

            if b_py.instance_matrices is not None:
                self.assertIsNotNone(b_cpp.instance_matrices)
                np.testing.assert_allclose(b_cpp.instance_matrices, b_py.instance_matrices, rtol=0, atol=1e-5)

    def test_01_synthetic_ngon_lefthanded_multi_uv_authored_normals_and_point_instancer(self):
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        xp = UsdGeom.Xform.Define(st, "/World")
        xp.AddTranslateOp().Set(Gf.Vec3d(1.5, -2.0, 0.5))
        xp.AddRotateYOp().Set(35.0)

        # Mixed tri + quad + pentagon (5-gon) with leftHanded orientation, st + st1 UVs, authored normals
        m = UsdGeom.Mesh.Define(st, "/World/NgonMesh")
        m.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateDoubleSidedAttr(True)
        pts = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
            (2.0, 0.0, 0.2), (2.5, 0.8, 0.3), (1.7, 1.3, 0.1),
        ]
        counts = [3, 4, 5]
        indices = [
            0, 1, 2,
            0, 2, 3, 1,
            1, 4, 5, 6, 2,
        ]
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr(counts)
        m.CreateFaceVertexIndicesAttr(indices)

        pv_api = UsdGeom.PrimvarsAPI(m.GetPrim())
        st_vals = [(float(i) * 0.07, float(i % 4) * 0.21) for i in range(len(indices))]
        st1_vals = [(float(i) * 0.13, 1.0 - float(i) * 0.05) for i in range(len(pts))]
        pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(st_vals)
        pv_api.CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(st1_vals)
        norms = [(0.0, 0.0, -1.0) if (i % 2 == 0) else (0.1, 0.2, -0.9) for i in range(len(indices))]
        m.CreateNormalsAttr(norms)
        m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

        # PointInstancer with invisibleIds mask
        proto_root = UsdGeom.Scope.Define(st, "/World/Protos")
        pm = UsdGeom.Mesh.Define(st, "/World/Protos/BoxMesh")
        pm.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pm.CreatePointsAttr([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)])
        pm.CreateFaceVertexCountsAttr([4])
        pm.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        pi = UsdGeom.PointInstancer.Define(st, "/World/Instancer")
        pi.CreatePrototypesRel().SetTargets([pm.GetPath()])
        pi.CreateProtoIndicesAttr([0, 0, 0, 0])
        pi.CreatePositionsAttr([(0, 0, 0), (2, 0, 0), (4, 0, 0), (6, 0, 0)])
        pi.CreateInvisibleIdsAttr([1])

        r_py, r_cpp = _rebuild_pair(st, 0.0, subdiv_level=0)
        self._assert_batches_parity("SyntheticNgon", r_py, r_cpp)

        # Verify st1 secondary UV channel extracted by C++ matches canonical tri_idx vertex indexing
        b_ngon = [b for b in r_cpp.batches if b.prim_path == "/World/NgonMesh"][0]
        self.assertIsNotNone(b_ngon.uvs1)
        expected_uvs1 = np.asarray(st1_vals, dtype=np.float32)[b_ngon._tri_idx]
        np.testing.assert_array_equal(b_ngon.uvs1, expected_uvs1)

        # Verify StageCache cleanup didn't leak transient stage entry
        from pxr import UsdUtils
        self.assertFalse(UsdUtils.StageCache.Get().Contains(st))

    def test_02_bit_parity_davinci_assets_and_human_female(self):
        tested = 0
        for name, rel, tc_val in ASSETS:
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                continue
            tested += 1
            stage = Usd.Stage.Open(path)
            r_py, r_cpp = _rebuild_pair(stage, tc_val, subdiv_level=0)
            self._assert_batches_parity(f"{name}@subdiv0", r_py, r_cpp)

            # Verify animated transform/skel refresh parity on HumanFemale at frame 5.0
            if name == "HumanFemale":
                self.assertTrue(r_py.refresh_from_stage_at_time(stage, 5.0, prefer_gpu_deform=False))
                self.assertTrue(r_cpp.refresh_from_stage_at_time(stage, 5.0, prefer_gpu_deform=False))
                self._assert_batches_parity(f"{name}@frame5", r_py, r_cpp)

        # Also check subdiv_level=1 raw C++ bridge path on BookOpen
        book_path = os.path.join(ROOT, "assets/Davinci/BookOpen/BookOpen.usd")
        if os.path.exists(book_path):
            stage = Usd.Stage.Open(book_path)
            r_py1, r_cpp1 = _rebuild_pair(stage, 0.0, subdiv_level=1)
            self._assert_batches_parity("BookOpen@subdiv1", r_py1, r_cpp1)

        self.assertEqual(tested, 5, "Expected HumanFemale and all 4 Davinci assets to be present")

    def test_03_benchmark_python_vs_cpp_extraction(self):
        # Benchmark 1: Full UsdStageGLRenderer rebuild on HumanFemale.walk.usd (89 skinned meshes)
        hf_path = os.path.join(ROOT, "assets/HumanFemale/HumanFemale.walk.usd")
        self.assertTrue(os.path.exists(hf_path))
        hf_stage = Usd.Stage.Open(hf_path)

        t0 = time.perf_counter()
        r_py = UsdStageGLRenderer()
        r_py.use_cpp_usd_extract = False
        r_py.subdiv_level = 0
        r_py.rebuild_from_stage(hf_stage, time_code=1.0)
        py_hf_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        r_cpp = UsdStageGLRenderer()
        r_cpp.use_cpp_usd_extract = True
        r_cpp.subdiv_level = 0
        r_cpp.rebuild_from_stage(hf_stage, time_code=1.0)
        cpp_hf_ms = (time.perf_counter() - t1) * 1000.0

        # Benchmark 2: Pure geometry+skel+tri+norm+tangent extraction loop (Python USD vs C++ usd_extract_stage_meshes)
        t2 = time.perf_counter()
        with openusd_stage_cache_id(hf_stage) as sid:
            res = _NATIVE.usd_extract_stage_meshes(int(sid), 1.0, [], [], True, 0, False, True)
        cpp_raw_hf_ms = (time.perf_counter() - t2) * 1000.0
        self.assertEqual(len(res["meshes"]), 89)

        # Benchmark 3: Heavy synthetic 50,000-quad mesh (100k tris) pure extraction C++ vs Python
        dense = Usd.Stage.CreateInMemory()
        nx, ny = 225, 225  # 50,176 quads -> 100,352 tris
        gx, gy = np.meshgrid(np.linspace(0, 10, nx, dtype=np.float32), np.linspace(0, 10, ny, dtype=np.float32))
        pts_arr = np.column_stack([gx.ravel(), gy.ravel(), np.sin(gx).ravel() * 0.2]).astype(np.float32)
        idx_i = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
        q0 = idx_i[:-1, :-1].ravel()
        q1 = idx_i[:-1, 1:].ravel()
        q2 = idx_i[1:, 1:].ravel()
        q3 = idx_i[1:, :-1].ravel()
        quad_idx = np.column_stack([q0, q1, q2, q3]).ravel()
        counts_arr = np.full((len(q0),), 4, dtype=np.int32)
        dm = UsdGeom.Mesh.Define(dense, "/DenseGrid")
        dm.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        dm.CreatePointsAttr(pts_arr)
        dm.CreateFaceVertexCountsAttr(counts_arr)
        dm.CreateFaceVertexIndicesAttr(quad_idx)
        UsdGeom.PrimvarsAPI(dm.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        ).Set(pts_arr[:, :2] * 0.1)

        t3 = time.perf_counter()
        rd_py = UsdStageGLRenderer()
        rd_py.use_cpp_usd_extract = False
        rd_py.subdiv_level = 0
        rd_py.rebuild_from_stage(dense, time_code=0.0)
        py_dense_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        rd_cpp = UsdStageGLRenderer()
        rd_cpp.use_cpp_usd_extract = True
        rd_cpp.subdiv_level = 0
        rd_cpp.rebuild_from_stage(dense, time_code=0.0)
        cpp_dense_ms = (time.perf_counter() - t4) * 1000.0

        # Benchmark 4: Davinci aggregate rebuild timing
        py_dav_ms = 0.0
        cpp_dav_ms = 0.0
        for name, rel, tc_val in ASSETS[1:]:
            ap = os.path.join(ROOT, rel)
            if not os.path.exists(ap):
                continue
            ds = Usd.Stage.Open(ap)
            ta = time.perf_counter()
            rp = UsdStageGLRenderer(); rp.use_cpp_usd_extract = False; rp.subdiv_level = 0
            rp.rebuild_from_stage(ds, time_code=tc_val)
            py_dav_ms += (time.perf_counter() - ta) * 1000.0

            tb = time.perf_counter()
            rc = UsdStageGLRenderer(); rc.use_cpp_usd_extract = True; rc.subdiv_level = 0
            rc.rebuild_from_stage(ds, time_code=tc_val)
            cpp_dav_ms += (time.perf_counter() - tb) * 1000.0

        print(
            f"\n[2B Benchmark] HumanFemale(89 skinned meshes): Python={py_hf_ms:.1f} ms | "
            f"C++ rebuild={cpp_hf_ms:.1f} ms ({py_hf_ms / max(cpp_hf_ms, 0.01):.2f}x) | "
            f"C++ usd_extract_stage_meshes alone={cpp_raw_hf_ms:.1f} ms"
        )
        print(
            f"[2B Benchmark] DenseGrid(50k quads / 100k tris): Python={py_dense_ms:.1f} ms | "
            f"C++ rebuild={cpp_dense_ms:.1f} ms ({py_dense_ms / max(cpp_dense_ms, 0.01):.2f}x)"
        )
        print(
            f"[2B Benchmark] Davinci(4 assets combined): Python={py_dav_ms:.1f} ms | "
            f"C++ rebuild={cpp_dav_ms:.1f} ms ({py_dav_ms / max(cpp_dav_ms, 0.01):.2f}x)"
        )

        self.assertLess(cpp_hf_ms, py_hf_ms)
        self.assertLess(cpp_dense_ms, py_dense_ms)


if __name__ == "__main__":
    unittest.main()
