"""Tests for Minifazis 4.2: Hardware OptiX 9.1 GAS/IAS Path Tracing Engine & Zero-Copy VBO Refit."""

import os
import shutil
import tempfile
import time
import unittest
import numpy as np
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.ui.viewport.hydra_viewport import HydraViewport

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


def _read_tex_rgba(tex_id: int, w: int, h: int) -> np.ndarray:
    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()


def _create_cube_stage(n_inst: int = 100) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    inst = UsdGeom.PointInstancer.Define(stage, "/World/Grid")
    proto = UsdGeom.Cube.Define(stage, "/World/Grid/Protos/Box")
    proto.CreateSizeAttr(0.6)
    inst.CreatePrototypesRel().AddTarget(proto.GetPath())

    cols = int(np.ceil(np.sqrt(n_inst)))
    positions = []
    for i in range(n_inst):
        r, c = divmod(i, cols)
        positions.append(Gf.Vec3f((c - cols * 0.5) * 1.1, 0.3, (r - cols * 0.5) * 1.1))
    inst.CreatePositionsAttr(positions)
    inst.CreateProtoIndicesAttr([0] * n_inst)

    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([(-40, 0, 40), (40, 0, 40), (40, 0, -40), (-40, 0, -40)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr("none")
    floor.CreateDoubleSidedAttr(True)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(4.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-45.0, 30.0, 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(0.8)
    dome.CreateColorAttr(Gf.Vec3f(0.4, 0.6, 0.9))
    return stage


def _create_deforming_stage() -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/DeformQuad")
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    pts = mesh.CreatePointsAttr()
    pts.Set([(-5.0, 0.0, 4.0), (-0.5, 0.0, 4.0), (-0.5, 0.0, -4.0), (-5.0, 0.0, -4.0)], 1.0)
    pts.Set([(0.5, 0.0, 4.0), (5.0, 0.0, 4.0), (5.0, 0.0, -4.0), (0.5, 0.0, -4.0)], 2.0)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(5.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-35.0, 25.0, 0.0))
    return stage


def _create_pbr_refraction_stage() -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()

    # Warm diffuse metal floor
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([(-6, -1, 6), (6, -1, 6), (6, -1, -6), (-6, -1, -6)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateDoubleSidedAttr(True)
    m_floor = UsdShade.Material.Define(stage, "/World/FloorMat")
    s_floor = UsdShade.Shader.Define(stage, "/World/FloorMat/PBR")
    s_floor.CreateIdAttr("UsdPreviewSurface")
    s_floor.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.25, 0.15))
    s_floor.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    m_floor.CreateSurfaceOutput().ConnectToSource(s_floor.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(floor).Bind(m_floor)

    # Transmissive glass cube in front
    cube = UsdGeom.Cube.Define(stage, "/World/GlassCube")
    cube.CreateSizeAttr(1.8)
    m_glass = UsdShade.Material.Define(stage, "/World/GlassMat")
    s_glass = UsdShade.Shader.Define(stage, "/World/GlassMat/PBR")
    s_glass.CreateIdAttr("UsdPreviewSurface")
    s_glass.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.98, 1.0))
    s_glass.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
    s_glass.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    s_glass.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.25)
    m_glass.CreateSurfaceOutput().ConnectToSource(s_glass.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(cube).Bind(m_glass)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(5.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-45.0, 25.0, 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(1.0)
    dome.CreateColorAttr(Gf.Vec3f(0.5, 0.7, 1.0))
    return stage


@unittest.skipUnless(is_optix_interop_available(), "CUDA/OptiX interop not available on this host")
class TestOptixPathTracerEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls._vp = HydraViewport()
        cls._vp.resize(200, 150)
        cls._vp.show()
        cls.app.processEvents()
        cls._vp.makeCurrent()
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        cls._shared_optix = OptixPathTracerEngine()
        assert cls._shared_optix.ensure_initialized()
        cls._vp.pathtracer._optix_engine = cls._shared_optix
        cls._vp.doneCurrent()

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            cls._vp.cleanup_gl()
            cls._vp.doneCurrent()
        except Exception:
            pass
        cls._shared_optix = None
        cls._vp.close()
        cls._vp.deleteLater()
        cls._vp = None
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        cls.app.processEvents()

    def setUp(self):
        vp = self._vp
        vp.makeCurrent()
        pt = vp.pathtracer
        eng = self._shared_optix
        if eng is not None and eng._initialized:
            for gm in list(getattr(vp.renderer, "_gpu_mesh_cache", {}).values()):
                for b_id in (getattr(gm, "vbo_pos", 0), getattr(gm, "vbo_smooth_norm", 0)):
                    if b_id:
                        eng._bridge.unregister_vbo(b_id)
            for batch in list(getattr(vp.renderer, "batches", []) or []):
                gb = getattr(batch, "gpu_buffers", None)
                if gb is not None:
                    for b_id in (getattr(gb, "vbo_pos", 0), getattr(gb, "vbo_smooth_norm", 0)):
                        if b_id:
                            eng._bridge.unregister_vbo(b_id)
            eng._scene_mgr.release_scene_vram()
            eng._bridge.release_transient_buffers()
            eng._proto_records.clear()
            eng._last_inst_sig = None
            eng._mdl_handles_sig = None
            eng._mdl_handle_to_slot.clear()
            eng._native_tile_keys.clear()
            eng._native_path_to_tile_idx.clear()
            eng._prev_view_proj = None
            eng._prev_eye_pos = None
            eng._prev_wh = (0, 0)
            eng._svgf_wh = (0, 0)
            eng._failed = False
            eng.num_tris = 0
            eng.num_protos = 0
            pt._optix_engine = eng

        vp.render_engine = "OpenGL"
        vp.engine = vp.renderer
        vp.renderer.auto_subdiv_active = False
        vp.renderer.clear()
        vp.stage = None
        vp._delta_tracker.detach()
        vp.doneCurrent()

        vp.camera.set_view_perspective()
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 10.0
        vp.camera.yaw = 45.0
        vp.camera.pitch = 30.0
        vp.camera.is_orthographic = False
        vp.camera.active_camera_path = None
        vp._camera_user_modified = False
        vp.current_time = 0.0
        pt._optix_active = False
        pt.prefer_optix = True
        pt.rtx_enable_denoiser = False
        pt.rtx_denoiser_mode = "auto"
        pt.rtx_enable_restir = True
        pt.rtx_samples_per_frame = 2
        pt.max_bounces = 3
        pt._last_vp_mat = None
        pt._last_light_state = None
        pt._uploaded_geom_sig = None
        pt._uploaded_mat_sig = None
        pt._refit_meta = None
        pt._scene_dirty = True
        pt.reset_accumulation()
        pt._oidn_tex_valid = False
        pt._oidn_last_sample = -1
        pt._oidn_last_submitted_sample = -1

    def test_optix_ias_point_instancer_and_progressive_accum(self):
        stage = _create_cube_stage(1000)
        vp = self._vp
        vp.resize(200, 150)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            self.assertTrue(pt.prefer_optix)
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            self.assertTrue(pt._optix_active)
            self.assertIsNotNone(pt._optix_engine)
            self.assertTrue(pt._optix_engine._initialized)
            # 12 triangles in box prototype + 2 triangles in floor = 14 unique GAS triangles across 1001 instances!
            self.assertEqual(pt._num_tris, 14)
            self.assertEqual(pt._optix_engine.num_protos, 2)
            self.assertEqual(pt.sample_count, 2)

            vp.paintGL()
            GL.glFinish()
            self.assertEqual(pt.sample_count, 4)

            rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
            latest = 1 - pt._ping_idx
            alb = _read_tex_rgba(pt._tex_albedo[latest], rt_w, rt_h)
            acc = _read_tex_rgba(pt._tex_accum[latest], rt_w, rt_h)
            vp.doneCurrent()

            hits = int((alb[..., 3] > 0.8).sum())
            self.assertGreater(hits, 200)
            self.assertGreater(float(acc[..., :3].mean()), 0.02)
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_deforming_gas_refit_and_fallback_toggle(self):
        stage = _create_deforming_stage()
        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            vp.set_time_code(1.0)
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            self.assertTrue(pt._optix_active)
            refits0 = pt._optix_engine.gpu_refit_count
            rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
            alb1 = _read_tex_rgba(pt._tex_albedo[1 - pt._ping_idx], rt_w, rt_h)
            vp.doneCurrent()

            # Scrub time -> triggers GLMeshDeformer + zero-copy VBO copy + OPTIX_BUILD_OPERATION_UPDATE
            vp.set_time_code(2.0)
            vp.makeCurrent()
            t0 = time.perf_counter()
            vp.paintGL()
            GL.glFinish()
            refit_ms = (time.perf_counter() - t0) * 1000.0
            self.assertGreater(pt._optix_engine.gpu_refit_count, refits0)
            alb2 = _read_tex_rgba(pt._tex_albedo[1 - pt._ping_idx], rt_w, rt_h)
            vp.doneCurrent()

            diff_px = int(np.logical_xor(alb1[..., 3] > 0.8, alb2[..., 3] > 0.8).sum())
            self.assertGreater(diff_px, 50, f"OptiX GAS update did not move geometry (ms={refit_ms:.2f})")

            # Toggle back to GLSL and back to OptiX seamlessly
            pt.prefer_optix = False
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            self.assertFalse(pt._optix_active)
            pt.prefer_optix = True
            vp.paintGL()
            GL.glFinish()
            self.assertTrue(pt._optix_active)
            vp.doneCurrent()
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_human_female_walk_gas_update(self):
        usd_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "HumanFemale", "HumanFemale.walk.usd")
        if not os.path.isfile(usd_path):
            self.skipTest("HumanFemale.walk.usd asset not found")
        stage = Usd.Stage.Open(usd_path)
        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 1

            vp.set_time_code(100.0)
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()
            refits0 = pt._optix_engine.gpu_refit_count

            t0 = time.perf_counter()
            for tc in (104.0, 108.0, 112.0):
                vp.set_time_code(tc)
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                vp.doneCurrent()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertGreaterEqual(pt._optix_engine.gpu_refit_count, refits0 + 3)
            self.assertLess(elapsed_ms, 2000.0)
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_pbr_refraction_and_dome_render(self):
        stage = _create_pbr_refraction_stage()
        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 4
            pt.max_bounces = 4

            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            self.assertTrue(pt._optix_active)
            rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
            latest = 1 - pt._ping_idx
            acc = _read_tex_rgba(pt._tex_accum[latest], rt_w, rt_h)
            alb = _read_tex_rgba(pt._tex_albedo[latest], rt_w, rt_h)
            gbuf = _read_tex_rgba(pt._tex_gbuf[0], rt_w, rt_h)
            vp.doneCurrent()

            hits = alb[..., 3] > 0.8
            self.assertGreater(int(hits.sum()), 200)
            self.assertGreater(float(acc[..., :3].mean()), 0.05)
            # Non-trivial normal & positive depth written to G-buffer AOV
            self.assertGreater(int((gbuf[..., 3] > 0.0).sum()), 200)
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_zero_copy_cuda_oidn_and_ser_pipeline(self):
        stage = _create_pbr_refraction_stage()
        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            if not pt.oidn_denoiser.is_cuda_shared_supported():
                self.skipTest("CUDA shared OIDN not available on this host")
            pt.rtx_enable_denoiser = True
            pt.rtx_denoiser_mode = "oidn"
            pt.rtx_samples_per_frame = 4
            pt.max_bounces = 4

            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            self.assertTrue(pt._optix_active)
            self.assertTrue(pt._oidn_tex_valid)
            self.assertEqual(pt._oidn_last_sample, 4)
            self.assertEqual(pt.oidn_denoiser.backend_label, "OIDN CUDA (Zero-Copy)")
            self.assertGreater(pt.oidn_denoiser.last_denoise_ms, 0.0)
            self.assertGreaterEqual(pt._optix_engine.ser_flags, 0)

            rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
            oidn_rgba = _read_tex_rgba(pt._oidn_tex, rt_w, rt_h)
            vp.doneCurrent()
            self.assertTrue(np.isfinite(oidn_rgba).all())
            self.assertGreater(float(oidn_rgba[..., :3].mean()), 0.05)
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_motion_vectors_camera_instance_deform_and_disocclusion(self):
        stage = _create_deforming_stage()
        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 1
            if pt._optix_engine is not None:
                pt._optix_engine._prev_view_proj = None
                pt._optix_engine._prev_eye_pos = None

            # Frame 1 (t=1.0): frame toward x=2.0 so left half of deformed t=2 quad comes from off-screen/disoccluded
            vp.set_time_code(1.0)
            vp.camera.target = Gf.Vec3d(2.0, 0.0, 0.0)
            vp.camera.distance = 11.0
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            w, h = pt.last_rt_width, pt.last_rt_height
            mv0 = pt._optix_engine.read_motion_buffer(w, h)
            self.assertIsNotNone(mv0)
            self.assertEqual(mv0.shape, (h, w, 4))
            self.assertLess(float(np.abs(mv0[..., :2]).max()), 1e-4)

            # Frame 2 (same pose, static camera): zero motion, high valid reprojection on hits
            pt.sample_count = 0
            vp.paintGL()
            GL.glFinish()
            mv_static = pt._optix_engine.read_motion_buffer(w, h)
            hits_static = mv_static[..., 2] > 0.0
            self.assertGreater(int(hits_static.sum()), 100)
            self.assertLess(float(np.abs(mv_static[hits_static, :2]).max()), 1e-3)
            self.assertGreater(float(mv_static[hits_static, 3].mean()), 0.95)

            # Frame 3 (camera orbit): coherent non-zero camera motion vectors
            vp.camera.yaw += 12.0
            vp.paintGL()
            GL.glFinish()
            mv_cam = pt._optix_engine.read_motion_buffer(w, h)
            hits_cam = mv_cam[..., 2] > 0.0
            self.assertGreater(int(hits_cam.sum()), 100)
            self.assertGreater(float(np.linalg.norm(mv_cam[hits_cam, :2], axis=-1).mean()), 0.01)

            # Frame 4 (deforming mesh t=1 -> t=2): strong object velocity & disocclusion detected
            vp.set_time_code(2.0)
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            mv_def = pt._optix_engine.read_motion_buffer(w, h)
            hits_def = mv_def[..., 2] > 0.0
            self.assertGreater(int(hits_def.sum()), 100)
            self.assertGreater(float(np.linalg.norm(mv_def[hits_def, :2], axis=-1).max()), 0.05)
            # Newly exposed pixels on deformed quad must fail depth/normal disocclusion check (w == 0)
            self.assertGreater(int((mv_def[hits_def, 3] < 0.5).sum()), 20)
            vp.doneCurrent()
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_restir_di_many_lights_and_gi_color_bleeding(self):
        stage = Usd.Stage.CreateInMemory()

        # Bright red floor to bounce warm GI color bleeding onto neutral grey wall
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateSubdivisionSchemeAttr("none")
        floor.CreateDoubleSidedAttr(True)
        m_floor = UsdShade.Material.Define(stage, "/World/RedMat")
        s_floor = UsdShade.Shader.Define(stage, "/World/RedMat/PBR")
        s_floor.CreateIdAttr("UsdPreviewSurface")
        s_floor.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.12, 0.08))
        s_floor.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        m_floor.CreateSurfaceOutput().ConnectToSource(s_floor.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(m_floor)

        # Back wall in neutral grey
        wall = UsdGeom.Mesh.Define(stage, "/World/Wall")
        wall.CreatePointsAttr([(-6, 0, -3), (6, 0, -3), (6, 5, -3), (-6, 5, -3)])
        wall.CreateFaceVertexCountsAttr([4])
        wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        wall.CreateSubdivisionSchemeAttr("none")
        wall.CreateDoubleSidedAttr(True)
        m_wall = UsdShade.Material.Define(stage, "/World/GreyMat")
        s_wall = UsdShade.Shader.Define(stage, "/World/GreyMat/PBR")
        s_wall.CreateIdAttr("UsdPreviewSurface")
        s_wall.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.65, 0.65, 0.65))
        s_wall.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        m_wall.CreateSurfaceOutput().ConnectToSource(s_wall.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(m_wall)

        # Shadow blocker cube
        box = UsdGeom.Cube.Define(stage, "/World/Blocker")
        box.CreateSizeAttr(1.6)
        UsdGeom.XformCommonAPI(box).SetTranslate(Gf.Vec3d(0.0, 0.8, 0.0))

        # 8 lights (1 strong hero RectLight + 7 surrounding PointLights) for ReSTIR DI stress test
        rect = UsdLux.RectLight.Define(stage, "/World/HeroRect")
        rect.CreateWidthAttr(2.0)
        rect.CreateHeightAttr(2.0)
        rect.CreateIntensityAttr(24.0)
        UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(1.5, 4.5, 2.5))
        UsdGeom.XformCommonAPI(rect).SetRotate(Gf.Vec3f(-65.0, 20.0, 0.0))

        for li in range(7):
            pl = UsdLux.SphereLight.Define(stage, f"/World/Fill_{li}")
            pl.CreateRadiusAttr(0.25)
            pl.CreateIntensityAttr(4.0)
            UsdGeom.XformCommonAPI(pl).SetTranslate(Gf.Vec3d(-3.0 + li * 1.0, 3.2, 3.5))

        vp = self._vp
        vp.resize(160, 120)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_enable_restir = True
            pt.rtx_samples_per_frame = 1
            pt.max_bounces = 2

            vp.makeCurrent()
            for _ in range(4):
                vp.paintGL()
            GL.glFinish()

            rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
            latest = 1 - pt._ping_idx
            acc = _read_tex_rgba(pt._tex_accum[latest], rt_w, rt_h)
            alb = _read_tex_rgba(pt._tex_albedo[latest], rt_w, rt_h)
            restir_bufs = pt._optix_engine.read_restir_buffers(rt_w, rt_h)
            self.assertIsNotNone(restir_bufs)
            demod, spec_alb = restir_bufs

            self.assertTrue(np.isfinite(acc).all())
            self.assertTrue(np.isfinite(demod).all())
            self.assertTrue(np.isfinite(spec_alb).all())

            hits = alb[..., 3] > 0.8
            self.assertGreater(int(hits.sum()), 300)
            self.assertGreater(float(acc[hits, :3].mean()), 0.03)
            self.assertGreater(float(demod[hits, :3].mean()), 0.05)

            # Verify fallback toggle rtx_enable_restir = False -> True runs cleanly
            pt.rtx_enable_restir = False
            pt.reset_accumulation()
            vp.paintGL()
            GL.glFinish()
            acc_pt = _read_tex_rgba(pt._tex_accum[1 - pt._ping_idx], rt_w, rt_h)
            self.assertTrue(np.isfinite(acc_pt).all())
            self.assertGreater(float(acc_pt[hits, :3].mean()), 0.03)

            pt.rtx_enable_restir = True
            pt.reset_accumulation()
            vp.paintGL()
            GL.glFinish()
            vp.doneCurrent()
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass

    def test_optix_cuda_temporal_svgf_and_remodulate(self):
        stage = _create_pbr_refraction_stage()
        vp = self._vp
        vp.resize(192, 144)
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = True
            pt.rtx_denoiser_mode = "svgf"
            pt.rtx_enable_restir = True
            pt.rtx_samples_per_frame = 1

            vp.makeCurrent()
            # Warmup frame so OptiX PTX JIT does not inflate per-frame SVGF timing
            vp.paintGL()
            GL.glFinish()
            # Interactive & temporal frames using CUDA Temporal SVGF + Motion Vectors
            t0 = time.perf_counter()
            for _ in range(4):
                vp.camera.yaw += 3.0
                vp.paintGL()
            GL.glFinish()
            svgf_ms = (time.perf_counter() - t0) * 1000.0

            w, h = pt.last_rt_width, pt.last_rt_height
            svgf_out = pt._optix_engine.read_svgf_buffer(w, h)
            gl_den = _read_tex_rgba(pt._denoise_texs[0], w, h)
            vp.doneCurrent()

            self.assertIsNotNone(svgf_out)
            self.assertEqual(svgf_out.shape, (h, w, 4))
            self.assertTrue(np.isfinite(svgf_out).all())
            self.assertTrue(np.isfinite(gl_den).all())
            self.assertGreater(float(svgf_out[..., :3].mean()), 0.04)
            # Zero-copy CUDA SVGF texture should match linear CUDA buffer
            self.assertLess(float(np.abs(gl_den - svgf_out).max()), 1e-4)
            self.assertLess(svgf_ms, 2000.0)
        finally:
            try:
                vp.doneCurrent()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
