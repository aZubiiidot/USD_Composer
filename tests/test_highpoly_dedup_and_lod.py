import os
import shutil
import sys
import tempfile
import time
import unittest

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()
import numpy as np
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.prim_extractors import cpp_has_openusd, openusd_stage_cache_id
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _make_grid_arrays(nx: int, ny: int, u_range=(0.0, 1.0), v_range=(0.0, 1.0)):
    gx, gy = np.meshgrid(
        np.linspace(-1.0, 1.0, nx, dtype=np.float32),
        np.linspace(-1.0, 1.0, ny, dtype=np.float32),
    )
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.sin(gx * 3.0).ravel() * 0.15]).astype(np.float32)
    idx_i = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    q0 = idx_i[:-1, :-1].ravel()
    q1 = idx_i[:-1, 1:].ravel()
    q2 = idx_i[1:, 1:].ravel()
    q3 = idx_i[1:, :-1].ravel()
    quad_idx = np.column_stack([q0, q1, q2, q3]).ravel()
    counts = np.full((len(q0),), 4, dtype=np.int32)

    ug, vg = np.meshgrid(
        np.linspace(u_range[0], u_range[1], nx, dtype=np.float32),
        np.linspace(v_range[0], v_range[1], ny, dtype=np.float32),
    )
    uvs = np.column_stack([ug.ravel(), vg.ravel()]).astype(np.float32)
    return pts, counts, quad_idx, uvs


class TestHighPolyDedupAndLod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @classmethod
    def tearDownClass(cls):
        import gc
        cls._app = None
        gc.collect()

    def setUp(self):
        self.assertTrue(cpp_has_openusd())
        self._vp = GLViewportWidget()
        self._vp.resize(320, 240)
        self._vp.show()
        self._app.processEvents()
        self._vp.makeCurrent()
        self._renderer = self._vp.renderer

    def tearDown(self):
        import gc
        from PySide6.QtCore import QCoreApplication, QEvent
        try:
            self._vp.doneCurrent()
        except Exception:
            pass
        self._vp.cleanup_gl()
        self._vp.close()
        self._vp.deleteLater()
        self._renderer = None
        self._vp = None
        self._app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self._app.processEvents()
        gc.collect()

    def test_01_property_stack_dedup_50x_100k_gl_and_optix(self):
        pts, counts, indices, uvs = _make_grid_arrays(225, 225)  # 50,176 quads -> 100,352 tris
        with tempfile.TemporaryDirectory() as tmp:
            asset_path = os.path.join(tmp, "grid_100k.usda")
            ast = Usd.Stage.CreateNew(asset_path)
            UsdGeom.SetStageUpAxis(ast, UsdGeom.Tokens.y)
            aroot = UsdGeom.Xform.Define(ast, "/Root")
            m = UsdGeom.Mesh.Define(ast, "/Root/Mesh")
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            m.CreatePointsAttr(pts)
            m.CreateFaceVertexCountsAttr(counts)
            m.CreateFaceVertexIndicesAttr(indices)
            UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(uvs)
            ast.SetDefaultPrim(aroot.GetPrim())
            ast.GetRootLayer().Save()

            stage_path = os.path.join(tmp, "scene_50x.usda")
            st = Usd.Stage.CreateNew(stage_path)
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            mat = UsdShade.Material.Define(st, "/World/SharedMat")
            sh = UsdShade.Shader.Define(st, "/World/SharedMat/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.25, 0.55, 0.85))
            sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

            for i in range(50):
                xp = UsdGeom.Xform.Define(st, f"/World/Copy_{i:02d}")
                xp.AddTranslateOp().Set(Gf.Vec3d((i % 10) * 2.5, (i // 10) * 2.5, 0.0))
                xp.GetPrim().GetReferences().AddReference(asset_path)
                UsdShade.MaterialBindingAPI.Apply(xp.GetPrim()).Bind(mat)
            dl = UsdLux.DistantLight.Define(st, "/World/Sun")
            dl.CreateIntensityAttr(3.0)
            st.GetRootLayer().Save()

            t0 = time.perf_counter()
            with openusd_stage_cache_id(st) as sid:
                res = _NATIVE.usd_extract_stage_meshes(
                    int(sid), 0.0, [], [], True, 0, False, True, False, 8_000_000, 25_000
                )
            extract_ms = (time.perf_counter() - t0) * 1000.0
            stats = res["stats"]
            self.assertEqual(stats["total_instances"], 50)
            self.assertEqual(stats["unique_protos"], 1)
            self.assertEqual(stats["source_dedup_hits"], 49)

            t1 = time.perf_counter()
            self._vp.set_stage(st)
            self._vp.focus_selection()
            self._vp.set_render_engine("OpenGL")
            self._vp.repaint()
            self._app.processEvents()
            gl_ms = (time.perf_counter() - t1) * 1000.0
            print(
                f"\n[Fázis B Benchmark] 50x 100k-tri (~5.0M tris) Dedup: "
                f"C++ extract={extract_ms:.1f} ms | GL rebuild+draw={gl_ms:.1f} ms | "
                f"protos={stats['unique_protos']} | source_hits={stats['source_dedup_hits']}"
            )

            self.assertEqual(len(self._renderer.batches), 50)
            b0 = self._renderer.batches[0]
            for bi in self._renderer.batches[1:]:
                self.assertIs(bi.vertices, b0.vertices, "50 copies must share single NumPy vertices buffer")
                self.assertEqual(bi.geom_key, b0.geom_key)
            self.assertEqual(len(self._renderer._gpu_mesh_cache), 1, "50 copies must share 1 OpenGL GPUMeshBuffers VAO")

            if is_optix_interop_available():
                self._vp.set_render_engine("RTX")
                self._vp.pathtracer.rtx_enable_restir = False
                for _ in range(3):
                    self._vp.repaint()
                    self._app.processEvents()
                eng = self._vp.pathtracer._optix_engine
                self.assertEqual(eng.num_protos, 1, f"Expected 1 shared OptiX GAS prototype, got {eng.num_protos}")
                self.assertEqual(eng._scene_mgr.instance_count(), 50)
                self._vp.set_render_engine("OpenGL")

    def test_02_secondary_content_hash_fallback_two_layers(self):
        pts, counts, indices, uvs = _make_grid_arrays(40, 40)
        with tempfile.TemporaryDirectory() as tmp:
            p_a = os.path.join(tmp, "layer_a.usda")
            p_b = os.path.join(tmp, "layer_b.usda")
            for p_file in (p_a, p_b):
                s = Usd.Stage.CreateNew(p_file)
                r = UsdGeom.Xform.Define(s, "/Root")
                m = UsdGeom.Mesh.Define(s, "/Root/Geo")
                m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                m.CreatePointsAttr(pts)
                m.CreateFaceVertexCountsAttr(counts)
                m.CreateFaceVertexIndicesAttr(indices)
                UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                ).Set(uvs)
                s.SetDefaultPrim(r.GetPrim())
                s.GetRootLayer().Save()

            root = Usd.Stage.CreateInMemory()
            xa = UsdGeom.Xform.Define(root, "/World/FromA")
            xa.GetPrim().GetReferences().AddReference(p_a)
            xb = UsdGeom.Xform.Define(root, "/World/FromB")
            xb.AddTranslateOp().Set(Gf.Vec3d(4.0, 0.0, 0.0))
            xb.GetPrim().GetReferences().AddReference(p_b)

            with openusd_stage_cache_id(root) as sid:
                res = _NATIVE.usd_extract_stage_meshes(int(sid), 0.0)
            stats = res["stats"]
            self.assertEqual(stats["total_instances"], 2)
            self.assertEqual(stats["source_dedup_hits"], 0)
            self.assertEqual(stats["content_dedup_hits"], 1)
            self.assertEqual(stats["unique_protos"], 1)

    def test_03_mesh_decimator_udim_seams_uvless_normals_and_render(self):
        # Build 3 separate UDIM tile charts (1001, 1002, 1011) touching at UV edges u=1.0, v=1.0
        verts_parts, norms_parts, uvs_parts, uvs1_parts = [], [], [], []
        tile_defs = [
            ((0.0, 1.0), (0.0, 1.0), 0.0),   # tile 1001
            ((1.0, 2.0), (0.0, 1.0), 2.0),   # tile 1002 shifted right in 3D, seam at edge
            ((0.0, 1.0), (1.0, 2.0), 0.0),   # tile 1011
        ]
        nx, ny = 80, 80  # ~12,800 tris per tile -> ~38,400 tris total
        for (u0, u1), (v0, v1), xoff in tile_defs:
            gx, gy = np.meshgrid(
                np.linspace(xoff, xoff + 2.0, nx, dtype=np.float32),
                np.linspace(0.0, 2.0, ny, dtype=np.float32),
            )
            ug, vg = np.meshgrid(
                np.linspace(u0, u1, nx, dtype=np.float32),
                np.linspace(v0, v1, ny, dtype=np.float32),
            )
            pts = np.column_stack([gx.ravel(), gy.ravel(), np.cos(gx * 2.0).ravel() * 0.1]).astype(np.float32)
            uv = np.column_stack([ug.ravel(), vg.ravel()]).astype(np.float32)
            uv1 = uv * 0.5
            idx_i = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
            q0, q1, q2, q3 = idx_i[:-1, :-1].ravel(), idx_i[:-1, 1:].ravel(), idx_i[1:, 1:].ravel(), idx_i[1:, :-1].ravel()
            tri_idx = np.column_stack([q0, q1, q2, q0, q2, q3]).ravel()
            verts_parts.append(pts[tri_idx])
            norms_parts.append(np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(tri_idx), 1)))
            uvs_parts.append(uv[tri_idx])
            uvs1_parts.append(uv1[tri_idx])

        verts_all = np.ascontiguousarray(np.vstack(verts_parts), dtype=np.float32)
        norms_all = np.ascontiguousarray(np.vstack(norms_parts), dtype=np.float32)
        uvs_all = np.ascontiguousarray(np.vstack(uvs_parts), dtype=np.float32)
        uvs1_all = np.ascontiguousarray(np.vstack(uvs1_parts), dtype=np.float32)

        dec = _NATIVE.decimate_mesh_arrays(verts_all, norms_all, uvs_all, uvs1_all, True, False, 8000)
        self.assertTrue(dec["applied"])
        self.assertLess(dec["final_tris"], dec["orig_tris"])
        self.assertGreater(dec["final_tris"], 500)

        out_v = dec["verts"]
        out_sn = dec["smooth_norms"]
        out_fn = dec["flat_norms"]
        out_uv = dec["uvs"]
        out_uv1 = dec["uvs1"]
        out_tan = dec["tangents"]
        out_ts = dec["tangent_signs"]
        self.assertIsNotNone(out_uv1)
        self.assertEqual(out_uv1.shape, (dec["final_tris"] * 3, 2))
        for arr in (out_v, out_sn, out_fn, out_uv, out_uv1, out_tan, out_ts):
            self.assertFalse(np.isnan(arr).any())
            self.assertFalse(np.isinf(arr).any())

        # No degenerate triangles & no cross-UDIM triangle spanning > 1 tile
        tris_v = out_v.reshape(-1, 3, 3)
        e1 = tris_v[:, 1] - tris_v[:, 0]
        e2 = tris_v[:, 2] - tris_v[:, 0]
        areas = np.linalg.norm(np.cross(e1, e2), axis=1)
        self.assertTrue(np.all(areas > 1e-10), "Degenerate triangles found after decimation")

        tris_uv = out_uv.reshape(-1, 3, 2)
        du_span = tris_uv[:, :, 0].max(axis=1) - tris_uv[:, :, 0].min(axis=1)
        dv_span = tris_uv[:, :, 1].max(axis=1) - tris_uv[:, :, 1].min(axis=1)
        self.assertLess(float(du_span.max()), 1.001, "Cross-UDIM U span merge detected")
        self.assertLess(float(dv_span.max()), 1.001, "Cross-UDIM V span merge detected")

        # UV-less mesh decimation safety check
        dec_no_uv = _NATIVE.decimate_mesh_arrays(verts_all, norms_all, None, None, False, False, 6000)
        self.assertTrue(dec_no_uv["applied"])
        self.assertFalse(np.isnan(dec_no_uv["smooth_norms"]).any())
        self.assertFalse(np.isnan(dec_no_uv["tangents"]).any())

    def test_04_auto_lod_budget_trigger_toggle_and_hud(self):
        # 4 unique high-poly meshes * ~31k tris = ~125k tris > 100k budget
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        for k in range(4):
            pts, counts, indices, uvs = _make_grid_arrays(126, 126, u_range=(0.0, 1.0), v_range=(0.0, 1.0))
            pts[:, 0] += float(k) * 3.0
            pts[:, 2] += np.sin(pts[:, 0] * float(k + 1)) * 0.05
            m = UsdGeom.Mesh.Define(st, f"/World/Heavy_{k}")
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            m.CreatePointsAttr(pts)
            m.CreateFaceVertexCountsAttr(counts)
            m.CreateFaceVertexIndicesAttr(indices)
            UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(uvs)

        self._renderer.auto_lod_poly_budget = 100_000
        self._renderer.auto_lod_enabled = True
        self._vp.set_render_engine("OpenGL")
        self._vp.set_stage(st)
        self._vp.focus_selection()
        self._vp.repaint()
        self._app.processEvents()

        stats = self._renderer.last_dedup_stats
        self.assertTrue(stats.get("lod_applied", False), f"Expected Auto-LOD to trigger: {stats}")
        self.assertLess(stats["lod_total_tris"], stats["unique_orig_tris"])
        hud_txt = self._vp.hud_label.text()
        self.assertIn("Scene LOD:", hud_txt)
        self.assertIn("LOD", hud_txt)

        # Toggle Auto-LOD off via DisplaySettingsPanel
        self._vp._toggle_display_settings_panel()
        panel = self._vp._display_settings_panel
        panel.sync_from_renderer()
        self.assertTrue(panel.chk_auto_lod.isChecked())
        panel.chk_auto_lod.setChecked(False)
        self._app.processEvents()

        stats_off = self._renderer.last_dedup_stats
        self.assertFalse(stats_off.get("lod_applied", True))
        self.assertEqual(stats_off["lod_total_tris"], stats_off["unique_orig_tris"])
        panel.hide()


if __name__ == "__main__":
    unittest.main()
