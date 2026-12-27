"""Regression and safety tests for the DomeLight Light-Only Fast Path, Async IBL/CDF, and HDR downsampler."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path
from usd_composer.nodes.base import NodeRegistry
from usd_composer.renderer.stage_diff import stages_differ_only_in_lights
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        import shutil
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv)


def _flush_qt() -> None:
    app = _ensure_app()
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _write_synthetic_instanced_scene(usda_path: str, count: int = 32) -> None:
    st = Usd.Stage.CreateNew(usda_path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())

    mats_scope = UsdGeom.Scope.Define(st, "/World/Looks")
    mat = UsdShade.Material.Define(st, "/World/Looks/Mat0")
    sh = UsdShade.Shader.Define(st, "/World/Looks/Mat0/PreviewSurface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.55, 0.65))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

    protos = UsdGeom.Scope.Define(st, "/World/Prototypes")
    proto_mesh = UsdGeom.Mesh.Define(st, "/World/Prototypes/UnitBox")
    pts = [
        Gf.Vec3f(-0.5, -0.5, 0.5), Gf.Vec3f(0.5, -0.5, 0.5),
        Gf.Vec3f(0.5, 0.5, 0.5), Gf.Vec3f(-0.5, 0.5, 0.5),
        Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, -0.5, -0.5),
        Gf.Vec3f(0.5, 0.5, -0.5), Gf.Vec3f(-0.5, 0.5, -0.5),
    ]
    proto_mesh.CreatePointsAttr(pts)
    proto_mesh.CreateFaceVertexCountsAttr([4] * 6)
    proto_mesh.CreateFaceVertexIndicesAttr([
        0, 1, 2, 3, 5, 4, 7, 6, 4, 0, 3, 7, 1, 5, 6, 2, 3, 2, 6, 7, 4, 5, 1, 0,
    ])
    UsdShade.MaterialBindingAPI.Apply(proto_mesh.GetPrim()).Bind(mat)

    inst = UsdGeom.PointInstancer.Define(st, "/World/Scatter")
    inst.CreatePrototypesRel().SetTargets([proto_mesh.GetPath()])
    inst.CreateProtoIndicesAttr([0] * count)
    cols = max(1, int(np.ceil(np.sqrt(count))))
    positions = [Gf.Vec3f((i % cols) * 1.5, 0.0, (i // cols) * 1.5) for i in range(count)]
    inst.CreatePositionsAttr(positions)
    st.GetRootLayer().Save()


def _write_large_exr(exr_path: str, w: int = 1024, h: int = 512) -> None:
    import OpenImageIO as oiio

    rng = np.random.default_rng(42)
    img = rng.uniform(0.05, 0.35, size=(h, w, 3)).astype(np.float32)
    # Place a localized sun peak so virtual sun + CDF peak extraction engage
    img[h // 3 - 8 : h // 3 + 8, w // 2 - 8 : w // 2 + 8] = np.array([25.0, 22.0, 16.0], dtype=np.float32)
    out = oiio.ImageOutput.create(exr_path)
    spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
    spec.attribute("compression", "none")
    out.open(exr_path, spec)
    out.write_image(img)
    out.close()


class TestDomeLightFastPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = _ensure_app()

    def test_01_domelight_fast_path_zero_rebuild_and_rtx_no_gas_rebuild(self):
        """Connecting/adding DomeLightNode must adopt in-place (+0 stage_rebuild_count, 0 release_lookdev_vram, 0 GAS rebuild)."""
        with tempfile.TemporaryDirectory() as td:
            usda = os.path.join(td, "instanced.usda")
            _write_synthetic_instanced_scene(usda, count=36)

            g = NodeGraph()
            sub = NodeRegistry.create("sublayer", "sub")
            sub.set_param_value("file_path", usda)
            dl = NodeRegistry.create("domelight", "dome")
            dl.set_param_value("prim_path", "/World/lights/dome")
            g.add_node(sub)
            g.add_node(dl)
            ev = Evaluator(g)

            st_geom = ev.evaluate_to_node(sub.id, 0.0)
            g.connect(sub.id, "output", dl.id, "input")
            st_dome = ev.evaluate_to_node(dl.id, 0.0)
            self.assertTrue(stages_differ_only_in_lights(st_geom, st_dome, 0.0, 0.0))

            # Verify SceneGraphTree incremental update preserves existing items
            tree = SceneGraphTree()
            tree.set_stage(st_geom)
            world_it = tree._prim_items_map.get("/World")
            self.assertIsNotNone(world_it)
            tree._populate_children_if_needed(world_it)
            world_it.setExpanded(True)
            tree._expanded_paths.add("/World")
            scatter_it_before = tree._prim_items_map.get("/World/Scatter")
            self.assertIsNotNone(scatter_it_before)

            tree.set_stage(st_dome)
            self.assertIs(tree._prim_items_map.get("/World/Scatter"), scatter_it_before)
            self.assertIn("/World/lights", tree._prim_items_map)
            tree.close()

            vp = GLViewportWidget()
            vp.resize(160, 120)
            vp.show()
            try:
                vp.set_stage(st_geom)
                vp.makeCurrent()
                vp.repaint()
                vp.doneCurrent()
                _flush_qt()

                rb_before = vp.renderer.stage_rebuild_count
                vram_epoch_before = vp.renderer._lookdev_vram_epoch

                vp.set_stage(st_dome)
                self.assertEqual(vp.renderer.stage_rebuild_count, rb_before, "DomeLight must NOT trigger rebuild_from_stage!")
                self.assertEqual(vp.renderer._lookdev_vram_epoch, vram_epoch_before, "Light-only adopt must NOT release LookDev VRAM!")
                self.assertTrue(vp.renderer.has_dome_light)
                self.assertEqual(vp.renderer.dome_prim_path, "/World/lights/dome")

                # Check RTX OptiX engine preserves prototypes without GAS rebuild across light-only stage updates
                if hasattr(vp.pathtracer, "_use_optix_active"):
                    vp.set_render_engine("RTX")
                    vp.makeCurrent()
                    vp.repaint()
                    vp.doneCurrent()
                    _flush_qt()

                    optix = vp.pathtracer._optix_engine
                    if bool(getattr(optix, "is_available", False)):
                        proto_next_before = optix._next_proto_id
                        vram_rtx_before = vp.renderer._lookdev_vram_epoch

                        dl2 = NodeRegistry.create("spherelight", "sph")
                        dl2.set_param_value("prim_path", "/World/lights/sph1")
                        g.add_node(dl2)
                        g.connect(dl.id, "output", dl2.id, "input")
                        st_dome_sph = ev.evaluate_to_node(dl2.id, 0.0)

                        vp.set_stage(st_dome_sph)
                        vp.makeCurrent()
                        vp.repaint()
                        vp.doneCurrent()
                        _flush_qt()

                        self.assertEqual(vp.renderer.stage_rebuild_count, rb_before)
                        self.assertEqual(vp.renderer._lookdev_vram_epoch, vram_rtx_before)
                        self.assertEqual(optix._next_proto_id, proto_next_before, "Adding light must NOT rebuild OptiX GAS prototypes!")
            finally:
                vp.close()
                _flush_qt()

    def test_02_non_light_changes_still_rebuild_without_false_positives(self):
        """Transform / Sphere / Mute changes touching non-light prims must NOT falsely trigger light-only adoption."""
        with tempfile.TemporaryDirectory() as td:
            usda = os.path.join(td, "geom.usda")
            st0 = Usd.Stage.CreateNew(usda)
            world = UsdGeom.Xform.Define(st0, "/World")
            st0.SetDefaultPrim(world.GetPrim())
            c = UsdGeom.Cube.Define(st0, "/World/Cube")
            c.CreateSizeAttr().Set(1.0)
            st0.GetRootLayer().Save()
            st0 = None

            g = NodeGraph()
            sub = NodeRegistry.create("sublayer", "sub")
            sub.set_param_value("file_path", usda)
            dl = NodeRegistry.create("domelight", "dome")
            tr = NodeRegistry.create("transform", "tr")
            tr.set_param_value("prim_path", "/World/Cube")
            tr.set_param_value("translate", (3.0, 0.0, 0.0))
            sph = NodeRegistry.create("sphere", "extra_sph")
            sph.set_param_value("prim_path", "/World/ExtraSphere")
            [g.add_node(n) for n in (sub, dl, tr, sph)]
            g.connect(sub.id, "output", dl.id, "input")
            g.connect(dl.id, "output", tr.id, "input")
            g.connect(dl.id, "output", sph.id, "input")

            ev = Evaluator(g)
            st_dome = ev.evaluate_to_node(dl.id, 0.0)
            st_tr = ev.evaluate_to_node(tr.id, 0.0)
            st_sph = ev.evaluate_to_node(sph.id, 0.0)

            self.assertFalse(stages_differ_only_in_lights(st_dome, st_tr, 0.0, 0.0))
            self.assertFalse(stages_differ_only_in_lights(st_dome, st_sph, 0.0, 0.0))

            vp = GLViewportWidget()
            vp.resize(128, 128)
            vp.show()
            try:
                vp.set_stage(st_dome)
                rb0 = vp.renderer.stage_rebuild_count
                vp.set_stage(st_tr)
                self.assertEqual(vp.renderer.stage_rebuild_count, rb0 + 1, "Mesh Transform must run rebuild_from_stage!")

                vp.set_stage(st_sph)
                self.assertEqual(vp.renderer.stage_rebuild_count, rb0 + 2, "New Sphere must run rebuild_from_stage!")
                self.assertTrue(any(b.prim_path == "/World/ExtraSphere" for b in vp.renderer.batches))
            finally:
                vp.close()
                _flush_qt()

    def test_03_non_divisible_downsample_hdr_grid_accuracy_and_speed(self):
        """Vectorized _downsample_hdr_grid matches reference box mean within 1e-4 and runs < 20 ms on non-divisible dims."""
        rng = np.random.default_rng(123)
        img = rng.uniform(0.0, 10.0, size=(1007, 2003, 3)).astype(np.float32)
        img[200:260, 800:880] += np.array([150.0, 90.0, 40.0], dtype=np.float32)

        out_h, out_w = 128, 256
        # Warm once, then benchmark
        _ = TextureManager._downsample_hdr_grid(img, out_h, out_w)
        t0 = time.perf_counter()
        fast = TextureManager._downsample_hdr_grid(img, out_h, out_w)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(dt_ms, 20.0, f"Vectorized _downsample_hdr_grid took {dt_ms:.2f} ms (expected < 20 ms)")
        self.assertEqual(fast.shape, (out_h, out_w, 3))
        self.assertEqual(fast.dtype, np.float32)

        # Compare spot rows against explicit slice mean
        ys = (np.arange(out_h + 1, dtype=np.int64) * img.shape[0]) // out_h
        xs = (np.arange(out_w + 1, dtype=np.int64) * img.shape[1]) // out_w
        for iy in (0, 17, 63, 127):
            for ix in (0, 51, 105, 255):
                ref = img[int(ys[iy]) : int(ys[iy + 1]), int(xs[ix]) : int(xs[ix + 1])].mean(axis=(0, 1), dtype=np.float64)
                np.testing.assert_allclose(fast[iy, ix], ref.astype(np.float32), rtol=1e-4, atol=1e-4)

    def test_04_async_ibl_worker_safe_discard_on_cleanup_and_invalidation(self):
        """Async Dome IBL/CDF worker completes offscreen/main cleanly and safely discards stale payloads on cleanup/invalidate."""
        with tempfile.TemporaryDirectory() as td:
            exr1 = os.path.join(td, "dome_one.exr")
            exr2 = os.path.join(td, "dome_two.exr")
            _write_large_exr(exr1, 1024, 512)
            _write_large_exr(exr2, 1024, 512)
            self.assertGreaterEqual(os.path.getsize(exr1), 262_144)

            st_exr1 = Usd.Stage.CreateInMemory()
            UsdGeom.Cube.Define(st_exr1, "/World/Box")
            d1 = UsdLux.DomeLight.Define(st_exr1, "/World/lights/Dome")
            d1.CreateTextureFileAttr(Sdf.AssetPath(exr1))
            d1.CreateIntensityAttr(1.0)

            st_exr2 = Usd.Stage.CreateInMemory()
            UsdGeom.Cube.Define(st_exr2, "/World/Box")
            d2 = UsdLux.DomeLight.Define(st_exr2, "/World/lights/Dome")
            d2.CreateTextureFileAttr(Sdf.AssetPath(exr2))
            d2.CreateIntensityAttr(1.0)

            # A. Cancel/discard safely when cleanup_gl() runs immediately during active async job
            vp = GLViewportWidget()
            vp.resize(128, 128)
            vp.async_dome_ibl = True
            vp.show()
            _flush_qt()
            vp.set_stage(st_exr1)
            self.assertTrue(vp.renderer._defer_uncached_dome_ibl)
            vp.cleanup_gl()
            vp.close()
            time.sleep(0.2)
            _flush_qt()
            cs1 = vp.color_mgr.resolve_file_colorspace(exr1)
            self.assertIsNone(TextureManager.peek_dome_ibl_bundle(exr1, colorspace=cs1, subtract_sun=False))

            # B. Stale payload after release_lookdev_vram() and stage change must be discarded; valid final job completes
            vp2 = GLViewportWidget()
            vp2.resize(128, 128)
            vp2.async_dome_ibl = True
            vp2.show()
            _flush_qt()
            try:
                sub_sun = bool(vp2.renderer.enable_shadows)
                cs1 = vp2.color_mgr.resolve_file_colorspace(exr1)
                cs2 = vp2.color_mgr.resolve_file_colorspace(exr2)

                vp2.set_stage(st_exr1)
                self.assertTrue(vp2.renderer._defer_uncached_dome_ibl)
                # Switch immediately to exr2 -> exr1 job is stale and must NOT pollute cache
                vp2.set_stage(st_exr2)
                vp2.wait_for_pending_ibl(5000)
                _flush_qt()

                vp2.makeCurrent()
                try:
                    self.assertIsNone(TextureManager.peek_dome_ibl_bundle(exr1, colorspace=cs1, subtract_sun=sub_sun))
                    self.assertFalse(vp2.renderer._defer_uncached_dome_ibl)
                    self.assertIsNotNone(TextureManager.peek_dome_ibl_bundle(exr2, colorspace=cs2, subtract_sun=sub_sun))
                    self.assertIsNotNone(TextureManager.peek_texture(exr2))
                    self.assertIsNotNone(TextureManager.peek_dome_cdf_texture(exr2))
                    self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

                    # C. release_lookdev_vram() mid-flight must increment epoch and discard pre-release payload cleanly
                    vp2._cancel_gl_convergence()
                    vp2._gl_interactive_timer.stop()
                    ep_before = int(vp2.renderer._lookdev_vram_epoch)
                    vp2.renderer.dome_texture_path = exr1
                    vp2.renderer.dome_texture_format = 0
                    vp2.renderer._defer_uncached_dome_ibl = True
                    vp2._ibl_coordinator.schedule(
                        exr1,
                        colorspace=cs1,
                        subtract_sun=sub_sun,
                        dome_format=0,
                        ctx_token=vp2._gl_ctx_token,
                        vram_epoch=ep_before,
                    )
                    vp2.renderer.release_lookdev_vram(release_arrays=True, ctx_token=vp2._gl_ctx_token)
                    self.assertGreater(vp2.renderer._lookdev_vram_epoch, ep_before)
                finally:
                    vp2.doneCurrent()
                vp2.wait_for_pending_ibl(5000)
                _flush_qt()
                vp2.makeCurrent()
                try:
                    self.assertIsNone(TextureManager.peek_dome_ibl_bundle(exr1, colorspace=cs1, subtract_sun=sub_sun))
                    self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                finally:
                    vp2.doneCurrent()
            finally:
                vp2.close()
                _flush_qt()


if __name__ == "__main__":
    unittest.main()
