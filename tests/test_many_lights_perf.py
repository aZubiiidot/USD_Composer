"""Minifazis 2 Verification: Many-Lights Scaling (50-150+ Lights), Culling, Batching & OptiX d_lights."""

import ctypes
import gc
import os
import subprocess
import sys
import time
import unittest

import numpy as np
from OpenGL import GL
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _assert_gl_ok(tag: str):
    err = int(GL.glGetError())
    assert err == 0, f"{tag}: OpenGL error {err}"


def _read_fbo_rgb(vp: GLViewportWidget) -> np.ndarray:
    vp.makeCurrent()
    dpr = float(vp.devicePixelRatioF())
    fb_w = max(1, int(round(vp.width() * dpr)))
    fb_h = max(1, int(round(vp.height() * dpr)))
    raw = GL.glReadPixels(0, 0, fb_w, fb_h, GL.GL_RGB, GL.GL_FLOAT)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(fb_h, fb_w, 3)
    return arr[::-1, :, :].copy()


def _create_quad(stage: Usd.Stage, path: str, p0, p1, p2, p3):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p0), Gf.Vec3f(*p1), Gf.Vec3f(*p2), Gf.Vec3f(*p3)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def _define_mat(stage: Usd.Stage, path: str, diffuse=(0.75, 0.75, 0.75), roughness=0.45, opacity=1.0, ior=1.5):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _build_many_lights_stage(num_lights: int, spread: float = 120.0, with_glass: bool = True) -> Usd.Stage:
    """Builds a spatially spread synthetic multi-light grid (mixed Sphere/Rect/Disk/Spot)."""
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)

    half = spread * 0.5 + 10.0
    floor = _create_quad(st, "/World/Floor", (-half, 0.0, half), (half, 0.0, half), (half, 0.0, -half), (-half, 0.0, -half))
    floor_mat = _define_mat(st, "/World/FloorMat", diffuse=(0.65, 0.65, 0.65), roughness=0.55)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_mat)

    if with_glass:
        pane = _create_quad(st, "/World/GlassPane", (-1.5, 0.2, 1.5), (1.5, 0.2, 1.5), (1.5, 2.2, 1.5), (-1.5, 2.2, 1.5))
        glass_mat = _define_mat(st, "/World/GlassMat", diffuse=(0.9, 0.96, 1.0), roughness=0.05, opacity=0.2, ior=1.5)
        UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(glass_mat)

    cols = max(1, int(np.ceil(np.sqrt(float(num_lights)))))
    step = spread / max(float(cols - 1), 1.0) if cols > 1 else 0.0
    for i in range(num_lights):
        r_idx = i // cols
        c_idx = i % cols
        lx = -spread * 0.5 + float(c_idx) * step
        lz = -spread * 0.5 + float(r_idx) * step
        kind = i % 3
        p = f"/World/Light_{i:03d}"
        if kind == 0:
            lt = UsdLux.SphereLight.Define(st, p)
            lt.CreateRadiusAttr().Set(0.45)
        elif kind == 1:
            lt = UsdLux.RectLight.Define(st, p)
            lt.CreateWidthAttr().Set(1.2)
            lt.CreateHeightAttr().Set(1.2)
            shaping = UsdLux.ShapingAPI.Apply(lt.GetPrim())
            shaping.CreateShapingConeAngleAttr().Set(55.0)
            shaping.CreateShapingConeSoftnessAttr().Set(0.25)
        else:
            lt = UsdLux.DiskLight.Define(st, p)
            lt.CreateRadiusAttr().Set(0.6)

        hue = float(i % 7) / 6.0
        lt.CreateColorAttr().Set(Gf.Vec3f(0.5 + 0.5 * hue, 0.75, 1.0 - 0.5 * hue))
        lt.CreateIntensityAttr().Set(8.0)
        lt.CreateNormalizeAttr().Set(True)
        # Only first 4 shadow-casters enable shadows to emulate practical production scenes
        sh_api = UsdLux.ShadowAPI.Apply(lt.GetPrim())
        sh_api.CreateShadowEnableAttr().Set(i < 4)

        xf = UsdGeom.XformCommonAPI(lt)
        xf.SetTranslate(Gf.Vec3d(lx, 3.5, lz))
        xf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

    return st


class TestManyLightsPerf(unittest.TestCase):
    def _make_viewport(self, w: int = 1280, h: int = 720) -> GLViewportWidget:
        _get_app()
        vp = GLViewportWidget()
        vp.resize(w, h)
        vp.show()
        QApplication.processEvents()
        vp.makeCurrent()
        vp.renderer.lighting_mode = "Scene Lights"
        vp.renderer.enable_shadows = True
        vp.renderer.enable_ao = True
        vp.renderer.ao_mode = "XeGTAO"
        vp.renderer.enable_ssr = True
        vp.renderer.enable_ssgi = False
        vp.renderer.enable_aa = False
        return vp

    def _teardown_vp(self, vp: GLViewportWidget):
        try:
            vp.makeCurrent()
            if getattr(vp, "pathtracer", None) is not None and getattr(vp.pathtracer, "_optix_engine", None) is not None:
                vp.pathtracer._optix_engine.release_scene_vram()
            vp.renderer.release_lookdev_vram(release_arrays=True)
            vp.doneCurrent()
        except Exception:
            pass
        vp.cleanup_gl()
        vp.close()
        QApplication.processEvents()

    def test_150_lights_zero_drops_clustering_and_tail_light_illumination(self):
        """150 lights: 0 dropped in GL High & OptiX, index #149 actually illuminates scene, no 64/64 saturation."""
        vp = self._make_viewport(640, 360)
        try:
            # Build 150 lights where lights 0..148 sit far off-screen and dim, and light #149 sits directly overhead at (0, 2.5, 0)
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            floor = _create_quad(st, "/World/Floor", (-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8))
            UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(_define_mat(st, "/World/FloorMat"))

            for i in range(149):
                lt = UsdLux.SphereLight.Define(st, f"/World/Far_{i:03d}")
                lt.CreateRadiusAttr().Set(0.2)
                lt.CreateIntensityAttr().Set(0.25)
                lt.CreateNormalizeAttr().Set(True)
                UsdGeom.XformCommonAPI(lt).SetTranslate(Gf.Vec3d(400.0 + float(i % 20) * 5.0, 3.0, 400.0 + float(i // 20) * 5.0))

            hero = UsdLux.SphereLight.Define(st, "/World/TailHero149")
            hero.CreateRadiusAttr().Set(0.4)
            hero.CreateIntensityAttr().Set(65.0)
            hero.CreateNormalizeAttr().Set(True)
            hero.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.85, 0.55))
            UsdGeom.XformCommonAPI(hero).SetTranslate(Gf.Vec3d(0.0, 2.5, 0.0))

            vp.set_stage(st)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 8.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 65.0

            # 1. OpenGL High: 0 dropped lights (150 uploaded into LightSSBO)
            vp.render_engine = "OpenGL"
            vp.renderer.lookdev_quality = "High"
            vp.renderer.lighting_mode = "Scene Lights"
            vp.makeCurrent()
            vp.paintGL()
            QApplication.processEvents()
            gl_img = _read_fbo_rgb(vp)
            self.assertEqual(len(vp.renderer.scene_lights), 150)
            self.assertEqual(vp.renderer._light_ssbo.num_lights, 150)
            self.assertGreater(float(gl_img[140:220, 260:380].mean()), 0.15, "Light #149 was dropped in GL High!")
            _assert_gl_ok("GL High 150 lights")

            # Verify ClusterBuildCS culled the 149 distant dim lights (zero 64/64 saturation!)
            tx, ty, tz = vp.renderer._cluster_dims
            n_clusters = tx * ty * tz
            raw_grid = np.empty((n_clusters, 2), dtype=np.uint32)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, vp.renderer._cluster_grid_ssbo)
            GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, raw_grid.nbytes, raw_grid.ctypes.data_as(ctypes.c_void_p))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            counts = raw_grid[:, 1]
            self.assertLess(float(counts.mean()), 4.0, f"Distant lights were not culled: mean={counts.mean()}")
            self.assertLess(int(counts.max()), 16, f"Unexpected cluster saturation: max={counts.max()}")

            # 2. OpenGL Draft: Prioritized Top-16 picks close bright light #149 above 149 far dim lights
            vp.renderer.quality_preset = "Draft"
            vp.renderer.lookdev_quality = "Draft"
            vp.makeCurrent()
            vp.paintGL()
            QApplication.processEvents()
            draft_img = _read_fbo_rgb(vp)
            self.assertGreater(float(draft_img[140:220, 260:380].mean()), 0.12, "Draft Top-16 failed to prioritize Light #149!")
            _assert_gl_ok("GL Draft 150 lights")

            # 3. OptiX RTX (ReSTIR ON & OFF): 0 dropped lights via OptixLight* d_lights + CDF
            if is_optix_interop_available():
                for restir_on in (True, False):
                    vp.render_engine = "RTX"
                    vp.pathtracer.rtx_enable_restir = restir_on
                    vp.pathtracer.samples_per_pixel = 1
                    vp.pathtracer.reset_accumulation()
                    for _ in range(4):
                        vp.makeCurrent()
                        vp.paintGL()
                        QApplication.processEvents()
                    rtx_img = _read_fbo_rgb(vp)
                    self.assertGreater(
                        float(rtx_img[140:220, 260:380].mean()),
                        0.08,
                        f"Light #149 was dropped or unlit in OptiX (ReSTIR={restir_on})!",
                    )
                    vram = vp.pathtracer._optix_engine.get_vram_usage()
                    self.assertGreater(int(vram.get("lights_bytes", 0)), 0)
                    _assert_gl_ok(f"OptiX ReSTIR={restir_on}")

                vp.pathtracer._optix_engine.release_scene_vram()
                vram_after = vp.pathtracer._optix_engine.get_vram_usage()
                self.assertEqual(int(vram_after.get("lights_bytes", 0)), 0, "d_lights / d_light_cdf leaked after release_scene_vram!")
        finally:
            self._teardown_vp(vp)

    def test_shadow_atlas_prioritization_and_batched_wireframe_icons(self):
        """Shadow atlas skips cast_shadows=False slots; 150 light icons draw in 1 batched call and pick cleanly."""
        vp = self._make_viewport(640, 360)
        try:
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            floor = _create_quad(st, "/World/Floor", (-15, 0, 15), (15, 0, 15), (15, 0, -15), (-15, 0, -15))
            UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(_define_mat(st, "/World/FloorMat"))

            # First 6 lights have shadow:enable = False -> must NOT consume atlas tiles!
            for i in range(6):
                lt = UsdLux.SphereLight.Define(st, f"/World/NoSh_{i:02d}")
                lt.CreateIntensityAttr().Set(5.0)
                UsdLux.ShadowAPI.Apply(lt.GetPrim()).CreateShadowEnableAttr().Set(False)
                UsdGeom.XformCommonAPI(lt).SetTranslate(Gf.Vec3d(-10.0 + i * 2.5, 3.0, -6.0))

            # Add 144 lights, last one (index 149) is brightest Shadow-Casting light at close range
            for i in range(143):
                lt = UsdLux.SphereLight.Define(st, f"/World/Fill_{i:03d}")
                lt.CreateIntensityAttr().Set(2.0)
                UsdLux.ShadowAPI.Apply(lt.GetPrim()).CreateShadowEnableAttr().Set(i < 2)
                UsdGeom.XformCommonAPI(lt).SetTranslate(Gf.Vec3d(-25.0 + float(i % 12) * 4.5, 4.0, -25.0 + float(i // 12) * 4.5))

            bright_sh = UsdLux.RectLight.Define(st, "/World/HeroShadowLight")
            bright_sh.CreateIntensityAttr().Set(120.0)
            UsdLux.ShadowAPI.Apply(bright_sh.GetPrim()).CreateShadowEnableAttr().Set(True)
            UsdGeom.XformCommonAPI(bright_sh).SetTranslate(Gf.Vec3d(0.0, 3.0, 0.0))
            UsdGeom.XformCommonAPI(bright_sh).SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

            vp.set_stage(st)
            vp.camera.target = Gf.Vec3d(0.0, 2.0, 0.0)
            vp.camera.distance = 12.0
            vp.camera.pitch = 25.0
            vp.renderer.lookdev_quality = "High"
            vp.renderer.lighting_mode = "Scene Lights"
            vp.renderer.show_lights = True
            vp.makeCurrent()
            vp.paintGL()
            QApplication.processEvents()

            # Shadow atlas slots must ONLY point to cast_shadows=True lights, and slot 0 must be index 149 (HeroShadowLight)
            slots = [idx for idx in vp.renderer._shadow_slot_light_indices if idx >= 0]
            self.assertGreaterEqual(len(slots), 1)
            for idx in slots:
                self.assertTrue(vp.renderer.scene_lights[idx].cast_shadows, f"Shadow slot assigned to non-shadow light index {idx}")
            self.assertEqual(slots[0], 149, f"Expected HeroShadowLight (idx 149) in shadow slot 0, got {slots}")

            # 150 light icons with 0 selection must issue exactly 1 batched GL draw call
            self.assertEqual(vp.renderer._last_light_icon_draw_calls, 1)

            # GPU picking with 150 batched light icons must execute without GL error and hit HeroShadowLight when projecting its world pos
            vp.makeCurrent()
            view_mat = vp.camera.get_view_matrix()
            proj_mat = vp.camera.get_projection_matrix(float(vp.width()) / float(max(1, vp.height())))
            clip = Gf.Vec4d(0.0, 3.0, 0.0, 1.0) * Gf.Matrix4d(view_mat) * Gf.Matrix4d(proj_mat)
            inv_w = 1.0 / max(abs(clip[3]), 1e-6)
            px = int(round((clip[0] * inv_w * 0.5 + 0.5) * vp.width()))
            py = int(round((1.0 - (clip[1] * inv_w * 0.5 + 0.5)) * vp.height()))
            picked = vp.renderer.pick_prim_at_pixel(px, py, view_mat, proj_mat, vp.width(), vp.height())
            self.assertEqual(picked, "/World/HeroShadowLight")
            self.assertFalse(vp._gl_interactive_timer.isActive())
            self.assertFalse(vp._gl_convergence_timer.isActive())
            self.assertEqual(int(getattr(vp, "_gl_convergence_remaining", 0)), 0)
            _assert_gl_ok("Shadow priority + batched light icons + picking")
        finally:
            self._teardown_vp(vp)

    def test_1280x720_many_lights_frame_time_and_cluster_metrics(self):
        """1280x720 benchmark across 10/50/150 lights: cluster mean < 32, max < 64, fast frame time."""
        vp = self._make_viewport(1280, 720)
        try:
            results = []
            for n_lights in (10, 50, 150):
                spread_n = 28.0 if n_lights <= 10 else (65.0 if n_lights <= 50 else 120.0)
                st = _build_many_lights_stage(n_lights, spread=spread_n, with_glass=True)
                vp.set_stage(st)
                vp.camera.target = Gf.Vec3d(0.0, 0.5, 0.0)
                vp.camera.distance = 45.0
                vp.camera.yaw = 35.0
                vp.camera.pitch = 32.0
                vp.renderer.show_lights = True

                # OpenGL High warmup + 5 timed frames
                vp.render_engine = "OpenGL"
                vp.renderer.quality_preset = "High"
                vp.renderer.lookdev_quality = "High"
                vp.show_grid = False
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                QApplication.processEvents()
                times_high = []
                for _ in range(5):
                    vp.makeCurrent()
                    t0 = time.perf_counter()
                    vp.paintGL()
                    GL.glFinish()
                    times_high.append((time.perf_counter() - t0) * 1000.0)
                med_high = float(np.median(times_high))

                # Read cluster fill metrics
                tx, ty, tz = vp.renderer._cluster_dims
                raw_grid = np.empty((max(1, tx * ty * tz), 2), dtype=np.uint32)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, vp.renderer._cluster_grid_ssbo)
                GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, raw_grid.nbytes, raw_grid.ctypes.data_as(ctypes.c_void_p))
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
                c_mean = float(raw_grid[:, 1].mean())
                c_max = int(raw_grid[:, 1].max())
                icon_calls = int(vp.renderer._last_light_icon_draw_calls)

                # OpenGL Draft warmup + 5 timed frames
                vp.renderer.quality_preset = "Draft"
                vp.renderer.lookdev_quality = "Draft"
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                times_draft = []
                for _ in range(5):
                    vp.makeCurrent()
                    t0 = time.perf_counter()
                    vp.paintGL()
                    GL.glFinish()
                    times_draft.append((time.perf_counter() - t0) * 1000.0)
                med_draft = float(np.median(times_draft))

                med_rtx_on = None
                med_rtx_off = None
                if is_optix_interop_available():
                    vp.render_engine = "RTX"
                    vp.pathtracer.samples_per_pixel = 1
                    vp.pathtracer.rtx_enable_oidn = False
                    for restir_flag in (True, False):
                        vp.pathtracer.rtx_enable_restir = restir_flag
                        vp.pathtracer.reset_accumulation()
                        vp.makeCurrent()
                        vp.paintGL()
                        GL.glFinish()
                        t_rtx = []
                        for _ in range(4):
                            vp.makeCurrent()
                            t0 = time.perf_counter()
                            vp.paintGL()
                            GL.glFinish()
                            t_rtx.append((time.perf_counter() - t0) * 1000.0)
                        med = float(np.median(t_rtx))
                        if restir_flag:
                            med_rtx_on = med
                        else:
                            med_rtx_off = med
                    vp.pathtracer._optix_engine.release_scene_vram()

                results.append((n_lights, med_high, med_draft, med_rtx_on, med_rtx_off, c_mean, c_max, icon_calls))
                self.assertEqual(vp.renderer._light_ssbo.num_lights, n_lights)
                self.assertEqual(icon_calls, 1)
                self.assertLess(c_mean, 28.0, f"n={n_lights} cluster mean too high: {c_mean}")
                if n_lights == 150:
                    self.assertLess(c_max, 64, f"150 lights saturated clusters at max={c_max}")
                    self.assertLess(med_high, 65.0, f"OpenGL High 150-light median {med_high:.2f}ms exceeded 65ms target")
                    if med_rtx_on is not None:
                        self.assertLess(med_rtx_on, 55.0, f"OptiX RTX 150-light ReSTIR-ON {med_rtx_on:.2f}ms exceeded 55ms target")
                _assert_gl_ok(f"Benchmark n={n_lights}")

            print("\n=== Minifazis 2 Many-Lights 1280x720 Benchmark ===")
            for n_l, mh, md, mron, mroff, cm, cx, ic in results:
                print(
                    f"  Lights={n_l:3d} | GL_High={mh:6.2f}ms | GL_Draft={md:6.2f}ms | "
                    f"OptiX_ReSTIR_ON={f'{mron:6.2f}ms' if mron is not None else 'N/A':>9s} | "
                    f"OptiX_OFF={f'{mroff:6.2f}ms' if mroff is not None else 'N/A':>9s} | "
                    f"ClusterMean={cm:5.2f} Max={cx:2d}/64 | IconDraws={ic}"
                )
        finally:
            self._teardown_vp(vp)

    def test_subprocess_clean_exit_zero_nanobind_leaks(self):
        """Fresh child process creating 150 lights in OpenGL & OptiX must exit 0 with zero nanobind/CUDA leaks."""
        child_code = """
import gc
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom, UsdLux
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
from usd_composer.renderer.optix_interop import is_optix_interop_available

app = QApplication([])
st = Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
mesh = UsdGeom.Mesh.Define(st, "/World/Floor")
mesh.CreatePointsAttr([(-10,0,10),(10,0,10),(10,0,-10),(-10,0,-10)])
mesh.CreateFaceVertexCountsAttr([4])
mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
for i in range(150):
    lt = UsdLux.SphereLight.Define(st, f"/World/L_{i:03d}")
    lt.CreateIntensityAttr().Set(5.0)
    UsdGeom.XformCommonAPI(lt).SetTranslate((-30 + (i%13)*5.0, 3.0, -30 + (i//13)*5.0))

vp = GLViewportWidget()
vp.resize(320, 240)
vp.show()
app.processEvents()
vp.set_stage(st)
vp.renderer.lighting_mode = "Scene Lights"
vp.makeCurrent()
vp.paintGL()
if is_optix_interop_available():
    vp.render_engine = "RTX"
    vp.makeCurrent()
    vp.paintGL()
    vp.pathtracer._optix_engine.release_scene_vram()
vp.cleanup_gl()
vp.close()
app.processEvents()
del vp
gc.collect()
"""
        env = dict(os.environ)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ""
        env["OCIO"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self.assertEqual(proc.returncode, 0, f"Child exited {proc.returncode}:\n{combined}")
        self.assertNotIn("nanobind: leaked", combined.lower(), f"nanobind leak detected:\n{combined}")


if __name__ == "__main__":
    unittest.main()
