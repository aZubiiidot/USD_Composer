"""Tests for Phase 1-3 Hybrid RTX Denoiser (5-Pass Variance-Guided SVGF + Intel OIDN CUDA)."""

from __future__ import annotations

import time
import unittest
import numpy as np
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QSurfaceFormat
from pxr import Usd, UsdGeom


def _ensure_app():
    app = QApplication.instance()
    if app is None:
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setSamples(0)
        fmt.setDepthBufferSize(24)
        QSurfaceFormat.setDefaultFormat(fmt)
        app = QApplication([])
    return app


class TestHybridRTXDenoiser(unittest.TestCase):
    def test_compute_and_fragment_gbuf_preserved_after_convergence(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(192, 192)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_denoiser_mode = "svgf"
            pt.adaptive_sampling = True
            pt.adaptive_min_samples = 8
            pt.adaptive_threshold = 0.05
            pt.max_samples = 48
            pt.rtx_samples_per_frame = 4
            vp.makeCurrent()

            for prefer_compute in (True, False):
                if prefer_compute and not pt.compute_shader.ensure_compiled():
                    continue
                pt.prefer_compute = prefer_compute
                pt._rebuild_gpu_scene(vp.renderer, allow_async=False)
                pt.reset_accumulation()
                for _ in range(12):
                    vp.repaint()
                    app.processEvents()
                    if pt.is_converged:
                        # Step 2 extra frames AFTER convergence to guarantee already_converged branch executes
                        for _ in range(2):
                            vp.repaint()
                            app.processEvents()
                        break

                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_gbuf[0])
                gbuf = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                ).reshape(pt._fbo_h, pt._fbo_w, 4)
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[1 - pt._ping_idx])
                alb = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                ).reshape(pt._fbo_h, pt._fbo_w, 4)
                geom_mask = alb[..., 3] > 0.8
                self.assertGreater(int(geom_mask.sum()), 300)
                neg_on_geom = int((gbuf[..., 3][geom_mask] < 0.0).sum())
                self.assertEqual(neg_on_geom, 0, f"prefer_compute={prefer_compute} wiped converged G-buffer depths!")
        finally:
            vp.close()

    def test_svgf_variance_guided_denoise_at_high_sample_counts_and_normal_bumps(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(256, 256)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_denoiser_mode = "svgf"
            pt.rtx_enable_denoiser = True
            vp.makeCurrent()
            pt._rebuild_gpu_scene(vp.renderer, allow_async=False)
            vp.repaint()
            app.processEvents()

            latest_idx = 1 - pt._ping_idx
            acc_tex = pt._tex_accum[latest_idx]
            alb_tex = pt._tex_albedo[latest_idx]
            gbuf_tex = pt._tex_gbuf[0]
            h, w = pt._fbo_h, pt._fbo_w

            GL.glBindTexture(GL.GL_TEXTURE_2D, alb_tex)
            alb = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 4)
            GL.glBindTexture(GL.GL_TEXTURE_2D, gbuf_tex)
            gbuf = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(h, w, 4).copy()

            geom_mask = alb[..., 3] > 0.8
            self.assertGreater(int(geom_mask.sum()), 500)

            # Inject mild normal-map micro-variation (~12 deg) so bumpy surfaces are verified too
            rng = np.random.default_rng(123)
            nrm = gbuf[..., :3] * 2.0 - 1.0
            nrm[geom_mask] += rng.normal(0.0, 0.12, size=(int(geom_mask.sum()), 3)).astype(np.float32)
            nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
            nrm = np.where(nlen > 1e-4, nrm / np.maximum(nlen, 1e-4), 0.0)
            gbuf[geom_mask, :3] = nrm[geom_mask] * 0.5 + 0.5
            GL.glBindTexture(GL.GL_TEXTURE_2D, gbuf_tex)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT, np.ascontiguousarray(gbuf))

            noisy = np.zeros((h, w, 4), dtype=np.float32)
            noisy[geom_mask, :3] = 0.7 + rng.normal(0.0, 0.25, size=(int(geom_mask.sum()), 3)).astype(np.float32)
            noisy[..., :3] = np.clip(noisy[..., :3], 0.01, 5.0)
            noisy[geom_mask, 3] = 24.0  # Welford M2
            GL.glBindTexture(GL.GL_TEXTURE_2D, acc_tex)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT, np.ascontiguousarray(noisy))

            cy0, cy1, cx0, cx1 = h // 2 - 20, h // 2 + 20, w // 2 - 20, w // 2 + 20
            raw_std = float(np.std(noisy[cy0:cy1, cx0:cx1, 0]))
            alb_safe = np.maximum(alb[..., :3], 0.12)

            for smp in (36, 64):
                pt.sample_count = smp
                pt.is_converged = True
                vp.repaint()
                app.processEvents()
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._denoise_texs[0])
                den = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                ).reshape(h, w, 4)
                remod = den[..., :3] * alb_safe
                den_std = float(np.std(remod[cy0:cy1, cx0:cx1, 0]))
                self.assertLess(
                    den_std,
                    raw_std * 0.35,
                    f"SVGF collapsed at sample_count={smp}: raw_std={raw_std:.4f}, den_std={den_std:.4f}",
                )
        finally:
            vp.close()

    def test_oidn_cuda_and_async_hybrid_rtx_integration(self):
        from usd_composer.renderer.oidn_denoiser import OIDNDenoiser
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        # 1. Standalone OIDN denoiser unit test (Beauty + Albedo + Normal)
        oidn = OIDNDenoiser()
        self.assertTrue(oidn._ensure_device(), "pyoidn should be available in portable runtime")
        self.assertIn("OIDN", oidn.backend_label)

        h, w = 128, 128
        rng = np.random.default_rng(7)
        acc = np.zeros((h, w, 4), dtype=np.float32)
        acc[..., :3] = 0.8 + rng.normal(0.0, 0.28, size=(h, w, 3)).astype(np.float32)
        acc[..., :3] = np.clip(acc[..., :3], 0.01, 5.0)
        alb = np.full((h, w, 4), 0.7, dtype=np.float32)
        gbuf = np.zeros((h, w, 4), dtype=np.float32)
        gbuf[..., :3] = (0.5, 1.0, 0.5)
        gbuf[..., 3] = 5.0
        out = oidn.denoise_sync(acc, alb, gbuf)
        self.assertIsNotNone(out)
        self.assertLess(float(np.std(out[16:112, 16:112, 0])), float(np.std(acc[16:112, 16:112, 0])) * 0.25)
        oidn.destroy()

        # 2. Full async Hybrid RTX Viewport integration
        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(192, 192)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_denoiser_mode = "auto"
            pt.max_samples = 16
            pt.adaptive_sampling = False
            pt.rtx_samples_per_frame = 4
            vp.makeCurrent()

            t_end = time.perf_counter() + 8.0
            while time.perf_counter() < t_end:
                vp.repaint()
                app.processEvents()
                if pt.sample_count >= 16 and pt._oidn_tex_valid and not pt.oidn_denoiser.is_busy():
                    break
                time.sleep(0.02)

            self.assertGreaterEqual(pt.sample_count, 16)
            self.assertTrue(pt._oidn_tex_valid, "Async OIDN did not complete and upload _oidn_tex in auto mode")
            self.assertEqual(pt._oidn_last_sample, pt.sample_count)
        finally:
            vp.close()

    def test_display_panel_rtx_mode_only_and_controls_sync(self):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        vp = GLViewportWidget()
        vp.resize(320, 240)
        vp.show()
        app.processEvents()
        panel = ViewportDisplayPanel(vp)
        try:
            vp.set_stage(st)
            vp.set_render_engine("OpenGL")
            panel.sync_from_renderer()
            self.assertTrue(panel.grp_rtx.isHidden())

            vp.set_render_engine("RTX")
            panel.sync_from_renderer()
            self.assertFalse(panel.grp_rtx.isHidden())

            vp.pathtracer.sample_count = 32
            svgf_idx = panel.cmb_rtx_denoise_mode.findData("svgf")
            self.assertGreaterEqual(svgf_idx, 0)
            panel.cmb_rtx_denoise_mode.setCurrentIndex(svgf_idx)
            self.assertEqual(vp.pathtracer.rtx_denoiser_mode, "svgf")

            # Toggling denoiser off/on must NOT throw away accumulated samples
            panel.chk_rtx_denoise.setChecked(False)
            self.assertFalse(vp.pathtracer.rtx_enable_denoiser)
            self.assertEqual(vp.pathtracer.sample_count, 32)
            self.assertIn("Denoise: Off", vp.hud_render_label.text())

            auto_idx = panel.cmb_rtx_denoise_mode.findData("auto")
            panel.chk_rtx_denoise.setChecked(True)
            panel.cmb_rtx_denoise_mode.setCurrentIndex(auto_idx)
            self.assertEqual(vp.pathtracer.rtx_denoiser_mode, "auto")
            self.assertIn("Denoise:", vp.hud_render_label.text())
        finally:
            panel.close()
            vp.close()

    def test_light_rotation_in_rtx_preserves_bvh_and_never_flashes_opengl(self):
        from pxr import Gf, UsdLux
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(st, "/World/Cube")
        UsdGeom.Xform.Define(st, "/World/Lights")
        UsdLux.DistantLight.Define(st, "/World/Lights/Sun")
        UsdLux.DomeLight.Define(st, "/World/Lights/Dome")

        vp = GLViewportWidget()
        vp.resize(200, 160)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("RTX")
            vp.makeCurrent()
            vp.repaint()
            app.processEvents()

            pt = vp.pathtracer
            self.assertGreater(pt._num_nodes, 0)
            self.assertFalse(pt._scene_dirty)
            self.assertFalse(pt.is_bvh_building())

            # Interactive drag on both direct light prim AND parent /World/Lights Xform must NOT dirty BVH
            for target_p in ("/World/Lights/Sun", "/World/Lights", "/World/Lights/Dome"):
                vp._apply_interactive_transform(
                    Gf.Vec3d(0.0, 0.0, 0.0),
                    Gf.Vec3d(25.0, 40.0, 0.0),
                    Gf.Vec3d(1.0, 1.0, 1.0),
                    target_prim_path=target_p,
                )
                self.assertFalse(pt._scene_dirty, f"Light drag dirtied BVH for {target_p}")
                self.assertFalse(pt.is_bvh_building(), f"Light drag started BVH rebuild for {target_p}")

            # Stage cook on release (both transform_only=True and full rebuild) must preserve BVH when geometry unchanged
            vp.set_stage(st, transform_only=True)
            self.assertFalse(pt._scene_dirty)
            self.assertFalse(pt.is_bvh_building())
            self.assertNotIn("Building BVH", vp.hud_render_label.text())

            vp.set_stage(st, transform_only=False)
            self.assertFalse(pt._scene_dirty)
            self.assertFalse(pt.is_bvh_building())
            self.assertNotIn("Building BVH", vp.hud_render_label.text())

            # Genuine mesh edit MUST mark BVH dirty
            cube = UsdGeom.Cube(st.GetPrimAtPath("/World/Cube"))
            cube.GetSizeAttr().Set(4.0)
            vp.set_stage(st, transform_only=False)
            self.assertTrue(pt._scene_dirty)
        finally:
            vp.close()

    def test_grazing_smooth_bevel_never_turns_black_opengl_and_rtx(self):
        from pxr import Gf, UsdLux
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = _ensure_app()
        st = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(st, "/World/GrazingQuad")
        # Front-facing quad in XY plane (+Z geometric normal), tilted slightly toward camera
        mesh.GetPointsAttr().Set([
            Gf.Vec3f(-1.0, -1.0, 0.0),
            Gf.Vec3f(1.0, -1.0, 0.0),
            Gf.Vec3f(1.0, 1.0, 0.0),
            Gf.Vec3f(-1.0, 1.0, 0.0),
        ])
        mesh.GetFaceVertexCountsAttr().Set([4])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        # Smooth bevel normals leaning back (-Y/+Z tilted slightly away from grazing +Y/+Z view)
        n_tilted = Gf.Vec3f(0.0, 0.96, 0.28).GetNormalized()
        n_opposite = Gf.Vec3f(0.0, -0.96, 0.28).GetNormalized()
        mesh.GetNormalsAttr().Set([n_opposite, n_opposite, n_tilted, n_tilted])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.GetDisplayColorAttr().Set([Gf.Vec3f(0.8, 0.7, 0.55)])

        dome = UsdLux.DomeLight.Define(st, "/World/Dome")
        dome.GetIntensityAttr().Set(1.5)

        vp = GLViewportWidget()
        vp.resize(160, 160)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            # View from shallow grazing angle (+Z slightly, +Y steeply) so upper vertices have dot(N_smooth, V) < 0 while front-facing (+Z)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 3.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 78.0
            vp.makeCurrent()

            # Check OpenGL
            vp.set_render_engine("OpenGL")
            vp.repaint()
            app.processEvents()
            gl_px = np.frombuffer(
                GL.glReadPixels(40, 40, 80, 80, GL.GL_RGB, GL.GL_FLOAT), dtype=np.float32
            ).reshape(80, 80, 3)
            # Center rows correspond to grazing bevel quad; background is pure dark (~0.08)
            self.assertGreater(float(gl_px.mean()), 0.15, f"Grazing quad turned dark in OpenGL: {gl_px.mean():.4f}")

            # Check Path Tracer / RTX (Fragment + Compute)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 4
            for prefer_compute in (False, True):
                vp.makeCurrent()
                if prefer_compute and not pt.compute_shader.ensure_compiled():
                    continue
                pt.prefer_compute = prefer_compute
                pt._rebuild_gpu_scene(vp.renderer, allow_async=False)
                pt.reset_accumulation()
                vp.repaint()
                app.processEvents()
                vp.makeCurrent()
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
                acc = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                ).reshape(pt._fbo_h, pt._fbo_w, 4)
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[1 - pt._ping_idx])
                alb = np.frombuffer(
                    GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32
                ).reshape(pt._fbo_h, pt._fbo_w, 4)
                geom = alb[..., 3] > 0.8
                self.assertGreater(int(geom.sum()), 200)
                min_lum = float(acc[..., :3][geom].min())
                mean_lum = float(acc[..., :3][geom].mean())
                self.assertGreater(min_lum, 0.08, f"Grazing bevel pixels went black (compute={prefer_compute}): min={min_lum:.4f}, mean={mean_lum:.4f}")
        finally:
            try:
                vp.cleanup_gl()
            except Exception:
                pass
            vp.close()
            app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_trash_bag_roughness_fix_gamma_curve_parity(self):
        import os
        from pathlib import Path
        from pxr import Gf, UsdLux
        from usd_composer.renderer.pipeline import UsdStageGLRenderer
        from usd_composer.renderer.pathtracer import FlatBVHBuilder
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        repo_root = Path(__file__).resolve().parent.parent
        tb_path = str(repo_root / "assets" / "Trash_Bag" / "Trash_Bag.usda")
        if not os.path.exists(tb_path):
            self.skipTest("Trash_Bag asset not present")

        st_tb = Usd.Stage.Open(tb_path)
        r = UsdStageGLRenderer()
        r.active_purposes = {"default", "render"}
        r.auto_subdiv_active = False
        r.enable_displacement = False
        r.rebuild_from_stage(st_tb, 0.0)
        tb_batches = [b for b in r.batches if "Trash_Bag_high" in b.prim_path]
        self.assertTrue(tb_batches)
        b = tb_batches[0]
        self.assertAlmostEqual(b.rough_gamma, 2.2, places=3)
        self.assertAlmostEqual(b.rough_remap[0], 0.4507858, places=4)
        self.assertAlmostEqual(b.rough_remap[1], 0.5583404, places=4)
        self.assertTrue(b.rough_gamma_encode)
        self.assertFalse(b.rough_is_srgb)

        # Animal_Skull must stay rough_gamma=1.0 (no in2 authored on Roughness_Fix_Gamma_Curve)
        sk_path = str(repo_root / "assets" / "Animal_Skull" / "Animal_Skull.usda")
        if os.path.exists(sk_path):
            st_sk = Usd.Stage.Open(sk_path)
            r.rebuild_from_stage(st_sk, 0.0)
            sk_batches = [b2 for b2 in r.batches if "Animal_Skull_high" in b2.prim_path]
            self.assertTrue(sk_batches)
            self.assertAlmostEqual(sk_batches[0].rough_gamma, 1.0, places=3)

        # Verify BVH packs rough_gamma=2.2 into m2.z upper bits without corrupting flags
        out10 = FlatBVHBuilder.build(tb_batches, {"default", "render"}, include_uvs=True)
        mats = out10[4]  # tris_mats5 (N_tris*9, 4)
        m2z = float(mats[2, 2])
        raw_code = int(np.floor(m2z + 0.5))
        self.assertEqual(raw_code & 15, 1)  # rough_gamma_encode=True, rough_is_srgb=False
        self.assertEqual(raw_code >> 4, 220)  # 2.20 * 100

        # Render Trash_Bag in OpenGL + RTX Fragment/Compute and verify crisp plastic specular highlights exist
        app = _ensure_app()
        st_scene = Usd.Stage.Open(tb_path)
        dome = UsdLux.DomeLight.Define(st_scene, "/World/Dome")
        hdri = str(repo_root / "assets" / "Gdansk_shipyard_buildings.exr")
        if os.path.exists(hdri):
            dome.GetTextureFileAttr().Set(hdri)
        dome.GetIntensityAttr().Set(1.5)
        vp = GLViewportWidget()
        vp.resize(256, 256)
        vp.show()
        app.processEvents()
        try:
            vp.renderer.subdiv_level = 0
            vp.renderer.enable_displacement = False
            vp.set_stage(st_scene)
            vp.set_render_engine("RTX")
            tb_b = [bat for bat in vp.renderer.batches if "Trash_Bag_high" in bat.prim_path][0]
            bmin, bmax = np.array(tb_b.local_bbox_min), np.array(tb_b.local_bbox_max)
            c = (bmin + bmax) * 0.5
            rad = float(np.linalg.norm(bmax - bmin)) * 0.5
            vp.camera.target = Gf.Vec3d(float(c[0]), float(c[1]), float(c[2]))
            vp.camera.distance = max(rad * 2.0, 0.3)
            vp.camera.yaw = 35.0
            vp.camera.pitch = 20.0

            def grab_gl_rgb() -> np.ndarray:
                qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGB888)
                ptr = qimg.constBits()
                arr = np.frombuffer(
                    ptr, dtype=np.uint8, count=qimg.height() * qimg.bytesPerLine()
                ).reshape(qimg.height(), qimg.bytesPerLine())[:, :qimg.width() * 3].reshape(
                    qimg.height(), qimg.width(), 3
                )
                return arr.astype(np.float32) / 255.0

            vp.makeCurrent()
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 8
            vp.repaint(); app.processEvents()
            vp.makeCurrent()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            acc_22 = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[1 - pt._ping_idx])
            alb = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)
            geom = alb[..., 3] > 0.8
            geom_gl = np.flipud(geom)
            self.assertGreater(int(geom.sum()), 500)
            rtx_vals_22 = acc_22[..., :3][geom].max(axis=1)
            rtx_p95_22 = float(np.percentile(rtx_vals_22, 95))
            rtx_max_22 = float(rtx_vals_22.max())
            self.assertGreater(rtx_p95_22, 0.12)
            self.assertGreater(rtx_max_22, 0.45)

            vp.set_render_engine("OpenGL")
            vp.repaint(); app.processEvents()
            gl_vals_mtlx = grab_gl_rgb()[geom_gl].max(axis=1)
            self.assertGreater(float(gl_vals_mtlx.max()), 0.38)

            # Verify DeferredGBufferShader SSBO parity and regression drop when rough_gamma drops 2.2 -> 1.0
            vp.renderer.enable_mtlx_gbuffer = False
            vp.renderer.reset_taa_history()
            vp.repaint(); app.processEvents()
            gl_vals_22 = grab_gl_rgb()[geom_gl].max(axis=1)
            gl_p95_22 = float(np.percentile(gl_vals_22, 95))
            self.assertGreater(float(gl_vals_22.max()), 0.40)

            tb_b.rough_gamma = 1.0
            vp.renderer.reset_taa_history()
            vp.repaint(); app.processEvents()
            gl_vals_10 = grab_gl_rgb()[geom_gl].max(axis=1)
            gl_p95_10 = float(np.percentile(gl_vals_10, 95))
            self.assertGreater(gl_p95_22, gl_p95_10 + 0.05)
            self.assertGreater(float(gl_vals_22.max()), float(gl_vals_10.max()) + 0.08)

            # Verify FlatBVHBuilder / GLSL PathTracer fallback (the consumer of m2.z) drops specular when rough_gamma=2.2 -> 1.0
            # (OptiX executes compiled MaterialX->MDL PTX directly and preserves MaterialX ND_power_float=2.2.)
            vp.set_render_engine("RTX")
            pt.use_optix = False
            pt._optix_active = False
            tb_b.rough_gamma = 2.2
            vp.makeCurrent()
            pt._rebuild_gpu_scene(vp.renderer, allow_async=False)
            pt.reset_accumulation()
            vp.repaint(); app.processEvents()
            vp.makeCurrent()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            pt_acc_22 = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)
            pt_max_22 = float(pt_acc_22[..., :3][geom].max())
            self.assertGreater(pt_max_22, 0.45)

            tb_b.rough_gamma = 1.0
            vp.makeCurrent()
            pt._rebuild_gpu_scene(vp.renderer, allow_async=False)
            pt.reset_accumulation()
            vp.repaint(); app.processEvents()
            vp.makeCurrent()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            acc_10 = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)
            pt_max_10 = float(acc_10[..., :3][geom].max())
            self.assertGreater(pt_max_22, pt_max_10 * 1.4)
        finally:
            try:
                vp.cleanup_gl()
            except Exception:
                pass
            vp.close()
            app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_timeline_scrub_updates_opengl_shadows_rtx_and_subdiv_skel(self):
        """Timeline scrubbing updates animated transforms, OpenGL shadow maps, RTX BVH, and subdivided UsdSkel."""
        import os
        from pxr import Gf, UsdLux
        from usd_composer.renderer.pipeline import UsdStageGLRenderer
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        # 1. Animated caster moving above a static ground plane under a static DistantLight
        st = Usd.Stage.CreateInMemory()
        ground = UsdGeom.Mesh.Define(st, "/World/Ground")
        ground.CreatePointsAttr([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)])
        ground.CreateFaceVertexCountsAttr([4])
        ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        caster = UsdGeom.Cube.Define(st, "/World/Mover")
        caster.CreateSizeAttr(1.5)
        t_op = caster.AddTranslateOp()
        t_op.Set(Gf.Vec3d(-2.0, 1.0, 0.0), time=1.0)
        t_op.Set(Gf.Vec3d(2.0, 1.0, 0.0), time=20.0)

        light = UsdLux.DistantLight.Define(st, "/World/Sun")
        light.CreateIntensityAttr(3.0)
        light.AddRotateXOp().Set(-60.0)

        app = _ensure_app()
        vp = GLViewportWidget()
        vp.resize(224, 224)
        vp.show()
        app.processEvents()
        try:
            vp.renderer.subdiv_level = 0
            vp.renderer.lighting_mode = "Scene Lights"
            vp.renderer.enable_shadows = True
            vp.camera.target = Gf.Vec3d(0.0, 0.4, 0.0)
            vp.camera.distance = 10.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 35.0
            vp.set_stage(st)

            def grab_gl():
                qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGB888)
                ptr = qimg.constBits()
                arr = np.frombuffer(ptr, dtype=np.uint8, count=qimg.height() * qimg.bytesPerLine()).reshape(
                    qimg.height(), qimg.bytesPerLine()
                )[:, :qimg.width() * 3].reshape(qimg.height(), qimg.width(), 3)
                return arr.astype(np.float32) / 255.0

            # Frame 1 in OpenGL
            vp.set_render_engine("OpenGL")
            vp.set_time_code(1.0)
            vp.repaint(); app.processEvents()
            gl_f1 = grab_gl()
            sig_f1 = vp.renderer._shadow_cache_sig

            # Frame 20 in OpenGL: both caster & ground shadow MUST shift right (shadow cache invalidated!)
            vp.set_time_code(20.0)
            vp.repaint(); app.processEvents()
            gl_f20 = grab_gl()
            sig_f20 = vp.renderer._shadow_cache_sig
            self.assertIsNotNone(sig_f1)
            self.assertNotEqual(sig_f1, sig_f20)
            self.assertGreater(float(np.mean(np.abs(gl_f20 - gl_f1))), 0.02)

            # Verify ground shadow region actually shifted from left half to right half
            ground_rows = slice(115, 190)
            left_diff = float(np.mean(np.abs(gl_f20[ground_rows, :112] - gl_f1[ground_rows, :112])))
            right_diff = float(np.mean(np.abs(gl_f20[ground_rows, 112:] - gl_f1[ground_rows, 112:])))
            self.assertGreater(left_diff, 0.01)
            self.assertGreater(right_diff, 0.01)

            # Frame 20 -> Frame 1 in RTX: scrubbing MUST update RTX rendered frame!
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2
            vp.repaint(); app.processEvents()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            rtx_f20 = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)[..., :3].copy()

            vp.set_time_code(1.0)
            vp._on_pt_interactive_idle()
            vp.repaint(); app.processEvents()
            GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[1 - pt._ping_idx])
            rtx_f1 = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(pt._fbo_h, pt._fbo_w, 4)[..., :3].copy()
            self.assertGreater(float(np.mean(np.abs(rtx_f20 - rtx_f1))), 0.01)
        finally:
            vp.close()

        # 2. Subdivided UsdSkel animation (HumanFemale.walk.usd) must scrub without IndexError at subdiv=2
        from pathlib import Path
        walk_usd = str(Path(__file__).resolve().parent.parent / "assets" / "HumanFemale" / "HumanFemale.walk.usd")
        if os.path.exists(walk_usd):
            ws = Usd.Stage.Open(walk_usd)
            r = UsdStageGLRenderer()
            r.subdiv_level = 2
            r.rebuild_from_stage(ws, 101.0)
            v101 = r.batches[0].vertices.copy()
            rev_before = r._xform_revision
            ok = r.refresh_from_stage_at_time(ws, 115.0)
            self.assertTrue(ok)
            v115 = r.batches[0].vertices.copy()
            self.assertGreater(float(np.max(np.abs(v115 - v101))), 1e-3)
            self.assertGreater(r._xform_revision, rev_before)

    def test_gpu_deformer_subdiv_parity_rtx_sync_and_no_flash(self):
        """GPU compute subdiv matches CPU arrays, syncs back on RTX switch, never flashes OpenGL during RTX scrub, and steps playback 1 frame at a time."""
        import ctypes
        import os
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.ui.timeline.transport_bar import TransportBar

        tb = TransportBar()
        tb.start_frame, tb.end_frame, tb.current_frame = 100.0, 129.0, 100.0
        tb._on_playback_step()
        self.assertEqual(tb.current_frame, 101.0)
        tb.close()

        from pathlib import Path
        walk_usd = str(Path(__file__).resolve().parent.parent / "assets" / "HumanFemale" / "HumanFemale.walk.usd")
        if not os.path.exists(walk_usd):
            self.skipTest("HumanFemale.walk.usd asset not present")

        app = _ensure_app()
        ws = Usd.Stage.Open(walk_usd)
        vp = GLViewportWidget()
        vp.resize(320, 240)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(ws)
            vp.renderer.subdiv_level = 2
            vp.renderer.rebuild_from_stage(ws, 100.0)
            vp.repaint()
            app.processEvents()

            vp.makeCurrent()
            ok_gpu = vp.renderer.refresh_from_stage_at_time(ws, 105.0, prefer_gpu_deform=True)
            self.assertTrue(ok_gpu)
            b0 = next(b for b in vp.renderer.batches if b.prim_path in vp.renderer._deforming_mesh_paths and b.gpu_buffers)
            self.assertTrue(b0._gpu_deform_dirty_cpu)
            if vp.renderer._gl_deformer._compiled:
                gpu_pos = np.empty_like(b0.vertices)
                gpu_sn = np.empty_like(b0.smooth_normals)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, b0.gpu_buffers.vbo_pos)
                GL.glGetBufferSubData(GL.GL_ARRAY_BUFFER, 0, gpu_pos.nbytes, ctypes.c_void_p(gpu_pos.ctypes.data))
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, b0.gpu_buffers.vbo_smooth_norm)
                GL.glGetBufferSubData(GL.GL_ARRAY_BUFFER, 0, gpu_sn.nbytes, ctypes.c_void_p(gpu_sn.ctypes.data))
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            else:
                gpu_pos = None
                gpu_sn = None
            vp.doneCurrent()

            ok_cpu = vp.renderer.refresh_from_stage_at_time(ws, 105.0, prefer_gpu_deform=False)
            self.assertTrue(ok_cpu)
            self.assertFalse(b0._gpu_deform_dirty_cpu)
            if gpu_pos is not None:
                self.assertLess(float(np.max(np.abs(gpu_pos - b0.vertices))), 1e-4)
                self.assertLess(float(np.max(np.abs(gpu_sn - b0.smooth_normals))), 1e-3)

            # Switching from GPU-deformed OpenGL (frame 112) to RTX synchronizes CPU pose cleanly
            vp.set_playback_active(True)
            vp.set_time_code(112.0)
            vp.set_playback_active(False)
            self.assertTrue(b0._gpu_deform_dirty_cpu)
            vp.set_render_engine("RTX")
            vp.repaint()
            app.processEvents()
            self.assertFalse(b0._gpu_deform_dirty_cpu)

            # RTX Auto (~640k tris) timeline scrub must stay synchronously in RTX (never OpenGL preview flash)
            vp.set_render_engine("OpenGL")
            vp.renderer.subdiv_level = -1
            vp.set_render_engine("RTX")
            vp.repaint()
            app.processEvents()
            self.assertFalse(vp.pathtracer.is_bvh_building())
            self.assertGreater(vp.pathtracer._num_tris, 500000)

            vp.set_time_code(106.0)
            vp.repaint()
            self.assertFalse(vp.pathtracer.is_bvh_building())
            self.assertTrue(vp.pathtracer._interactive_active)
            rt_scrub = (vp.pathtracer.last_rt_width, vp.pathtracer.last_rt_height)
            self.assertGreater(rt_scrub[0], 0)

            vp._on_pt_interactive_idle()
            vp.repaint()
            self.assertFalse(vp.pathtracer._interactive_active)
            self.assertGreaterEqual(vp.pathtracer.last_rt_width, rt_scrub[0])
        finally:
            vp.cleanup_gl()
            vp.close()


if __name__ == "__main__":
    unittest.main()
