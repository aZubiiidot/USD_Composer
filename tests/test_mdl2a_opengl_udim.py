"""MDL-2A verification tests: OpenGL UDIM LUT, textureGrad seam-free sampling, R8 optimization & VRAM bucketing."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Gf, Sdf, Vt
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.material_ssbo import MaterialSSBOManager
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


_APP = QApplication.instance() or QApplication(sys.argv)


def _read_fbo_rgb(vp: GLViewportWidget) -> np.ndarray:
    w, h = max(1, vp.renderer._gbuf_w), max(1, vp.renderer._gbuf_h)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, vp.renderer._hdr_scene_fbo)
    raw = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_FLOAT)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 3)


def _make_dummy_batch(prim_path: str, diff_path: str) -> RenderPrimBatch:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    norms = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    tans = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    cols = np.ones((3, 3), dtype=np.float32)
    return RenderPrimBatch(
        prim_path=prim_path,
        transform_matrix=np.eye(4, dtype=np.float64),
        world_bbox_min=Gf.Vec3d(0, 0, 0),
        world_bbox_max=Gf.Vec3d(1, 1, 0),
        local_bbox_min=Gf.Vec3d(0, 0, 0),
        local_bbox_max=Gf.Vec3d(1, 1, 0),
        vertices=verts,
        smooth_normals=norms,
        flat_normals=norms,
        uvs=uvs,
        tangents=tans,
        colors=cols,
        wire_vertices=verts,
        base_color=(1.0, 1.0, 1.0),
        roughness=0.5,
        metallic=0.0,
        diffuse_tex_path=diff_path,
        vertex_count=3,
        face_count=1,
    )


class TestMDL2AOpenGLUdim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vp = GLViewportWidget()
        cls.vp.resize(256, 256)
        cls.vp.show()
        _APP.processEvents()
        cls.vp.makeCurrent()

    @classmethod
    def tearDownClass(cls):
        cls.vp.close()

    def test_01_r8_single_channel_and_resolution_bucketing(self):
        self.vp.makeCurrent()
        with tempfile.TemporaryDirectory() as td:
            g1 = os.path.join(td, "gray_1001.png")
            g2 = os.path.join(td, "gray_1002.png")
            Image.fromarray(np.full((256, 256), 180, dtype=np.uint8), mode="L").save(g1)
            Image.fromarray(np.full((256, 256), 90, dtype=np.uint8), mode="L").save(g2)

            tid_r8 = TextureManager.get_texture_array([g1, g2], clamp_edge=True, allow_r8=True)
            self.assertIsNotNone(tid_r8)
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid_r8)
            fmt = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_INTERNAL_FORMAT))
            w = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_TEXTURE_WIDTH))
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
            self.assertEqual(fmt, int(GL.GL_R8), "Monochrome array must upload as 1-byte GL_R8")
            self.assertEqual(w, 256)

            # Separate resolution buckets in MaterialSSBOManager
            sm_p = os.path.join(td, "small.png")
            lg_p = os.path.join(td, "large.png")
            Image.fromarray(np.full((256, 256, 3), 200, dtype=np.uint8)).save(sm_p)
            Image.fromarray(np.full((3072, 3072, 3), 120, dtype=np.uint8)).save(lg_p)

            prev_cap = TextureManager.VIEWPORT_MAX_DIM
            TextureManager.VIEWPORT_MAX_DIM = 4096
            try:
                mgr = MaterialSSBOManager()
                mgr.build_and_upload([_make_dummy_batch("/A", sm_p), _make_dummy_batch("/B", lg_p)], True)
                self.assertEqual(len(mgr.bucket_tex_arrays), 2, "2K and 4K batches must use separate resolution buckets")
                mgr.clear()
            finally:
                TextureManager.VIEWPORT_MAX_DIM = prev_cap

    def test_02_synthetic_4tile_udim_seam_free_render(self):
        self.vp.makeCurrent()
        with tempfile.TemporaryDirectory() as td:
            # 1001=Red, 1002=Green, 1011=Blue, 1012=Yellow
            colors = {
                1001: (255, 20, 20),
                1002: (20, 255, 20),
                1011: (20, 40, 255),
                1012: (255, 240, 20),
            }
            for tid_num, rgb in colors.items():
                arr = np.zeros((128, 128, 3), dtype=np.uint8)
                arr[:, :] = rgb
                Image.fromarray(arr).save(os.path.join(td, f"tile.{tid_num}.png"))

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            m = UsdGeom.Mesh.Define(st, "/World/UdimQuad")
            m.CreatePointsAttr([Gf.Vec3f(-1, -1, 0), Gf.Vec3f(1, -1, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(-1, 1, 0)])
            m.CreateFaceVertexCountsAttr([4])
            m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            st_pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            st_pv.Set(Vt.Vec2fArray([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(2.0, 0.0), Gf.Vec2f(2.0, 2.0), Gf.Vec2f(0.0, 2.0)]))

            mat = UsdShade.Material.Define(st, "/World/UdimMat")
            sh = UsdShade.Shader.Define(st, "/World/UdimMat/Shader")
            sh.SetSourceAsset(Sdf.AssetPath("@OmniPBR.mdl@"), "mdl")
            sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
            sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.join(td, "tile.<UDIM>.png")))
            sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

            self.vp.set_stage(st)
            self.vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            self.vp.camera.distance = 2.6
            self.vp.camera.yaw = 0.0
            self.vp.camera.pitch = 0.0
            self.vp.renderer.lighting_mode = "Unlit"
            self.vp.renderer.quality_preset = "High"
            self.vp.renderer.enable_ao = False
            self.vp.renderer.enable_shadows = False
            self.vp.repaint()
            _APP.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

            img = _read_fbo_rgb(self.vp)
            h, w, _ = img.shape
            # GL bottom-up pixel rows: y_lo (v in [0..1]) = row h*0.35, y_hi (v in [1..2]) = row h*0.65
            y_lo, y_hi = int(h * 0.35), int(h * 0.65)
            x_lo, x_hi = int(w * 0.35), int(w * 0.65)
            q1001 = img[y_lo, x_lo]
            q1002 = img[y_lo, x_hi]
            q1011 = img[y_hi, x_lo]
            q1012 = img[y_hi, x_hi]
            self.assertGreater(float(q1001[0]), float(q1001[1]) * 3.0)  # Red
            self.assertGreater(float(q1002[1]), float(q1002[0]) * 3.0)  # Green
            self.assertGreater(float(q1011[2]), float(q1011[0]) * 3.0)  # Blue
            self.assertGreater(float(q1012[0]), 0.8)                    # Yellow R
            self.assertGreater(float(q1012[1]), 0.7)                    # Yellow G
            self.assertLess(float(q1012[2]), 0.25)                    # Yellow B low

            # Seam integrity: across center vertical/horizontal boundaries no black mip-bleed drop!
            seam_band_v = img[y_lo:y_hi, (w // 2) - 2:(w // 2) + 3]
            seam_band_h = img[(h // 2) - 2:(h // 2) + 3, x_lo:x_hi]
            self.assertGreater(float(seam_band_v.max(axis=2).min()), 0.5, "Vertical UDIM seam bled dark/black mip")
            self.assertGreater(float(seam_band_h.max(axis=2).min()), 0.5, "Horizontal UDIM seam bled dark/black mip")

    def test_03_davinci_bookopen_udim_lookdev_render(self):
        self.vp.makeCurrent()
        self.assertTrue(self.vp.renderer.gbuf_opaque_shader.is_valid)
        self.assertTrue(self.vp.renderer.gbuf_cutout_shader.is_valid)
        self.assertTrue(self.vp.renderer.hdr_translucent_shader.is_valid)

        for name in ("BookOpen", "Hourglass"):
            st = Usd.Stage.Open(f"assets/Davinci/{name}/{name}.usd")
            self.vp.set_stage(st)
            self.vp.renderer.lighting_mode = "Headlight"
            self.vp.renderer.quality_preset = "High"
            self.vp.repaint()
            _APP.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            ssbo = self.vp.renderer._material_ssbo
            self.assertGreater(len(ssbo.bucket_tex_arrays), 0, f"{name} produced no texture buckets")
            self.assertTrue(any(t > 0 for t in ssbo.bucket_tex_arrays), f"{name} produced empty texture handles")

    def test_04_compute_pathtracer_udim_glsl_valid(self):
        self.vp.makeCurrent()
        from usd_composer.renderer.shaders.pathtracer_compute import PathTracerComputeShader
        cs = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
        try:
            GL.glShaderSource(cs, PathTracerComputeShader.CS_CODE)
            GL.glCompileShader(cs)
            ok = int(GL.glGetShaderiv(cs, GL.GL_COMPILE_STATUS))
            log = GL.glGetShaderInfoLog(cs)
            self.assertEqual(ok, int(GL.GL_TRUE), f"Compute shader UDIM GLSL failed: {log}")
        finally:
            GL.glDeleteShader(cs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
