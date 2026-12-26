"""A/B GPU parity tests for Block II fixes:
1. OpenGL MtlxGBufferShader BC5_UNORM normal Z-reconstruction, ND_normalmap serialization,
   backface TBN parity, and color parity vs DeferredGBufferShader & OptiX RTX.
2. RTX interactive (slot 1, CUDA SVGF) vs converged (slot 0, CUDA OIDN) color/luminance
   parity across untextured & textured MaterialX MDL OpenPBR materials with ReSTIR on/off.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from PySide6 import QtGui, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.renderer import usd_composer_native as _native
from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
from usd_composer.renderer.pathtracer import GPUPathTracer
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.textures import TextureManager


class _OffscreenGL(QOpenGLWidget):
    def __init__(self) -> None:
        super().__init__()
        self.resize(256, 256)


def _oct_decode(xy: np.ndarray) -> np.ndarray:
    p = xy * 2.0 - 1.0
    n = np.stack([p[..., 0], p[..., 1], 1.0 - np.abs(p[..., 0]) - np.abs(p[..., 1])], axis=-1)
    t = np.maximum(-n[..., 2], 0.0)
    n[..., 0] += np.where(n[..., 0] >= 0.0, -t, t)
    n[..., 1] += np.where(n[..., 1] >= 0.0, -t, t)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(length, 1e-6)


def _read_tex_2d(tid: int, w: int, h: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tid))
    arr = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(arr, dtype=np.float32).reshape(h, w, 4)


def _alloc_fbo(w: int, h: int):
    fbo = int(GL.glGenFramebuffers(1))
    tex = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
    rbo = int(GL.glGenRenderbuffers(1))
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rbo)
    GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, w, h)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, rbo)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, 0)
    return fbo, tex, rbo


def _free_fbo(fbo: int, tex: int, rbo: int) -> None:
    if fbo:
        GL.glDeleteFramebuffers(1, [fbo])
    if tex:
        GL.glDeleteTextures([tex])
    if rbo:
        GL.glDeleteRenderbuffers(1, [rbo])


class TestGLAndRTXMaterialXParity(unittest.TestCase):
    _app = None
    _win = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        fmt = QtGui.QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
        QtGui.QSurfaceFormat.setDefaultFormat(fmt)
        cls._win = _OffscreenGL()
        cls._win.show()
        cls._app.processEvents()
        cls._win.makeCurrent()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._win is not None:
            cls._win.makeCurrent()
            TextureManager.clear()
            cls._win.close()
            cls._win = None

    def test_gl_mtlx_gbuffer_bc5_normal_nd_normalmap_and_color_parity(self) -> None:
        self._win.makeCurrent()
        for nrm_id in ("ND_normalmap", "ND_normalmap_float"):
            with self.subTest(normalmap_id=nrm_id), tempfile.TemporaryDirectory() as tmpdir:
                h, w = 64, 64
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                u = (xx + 0.5) / w * 2.0 - 1.0
                v = (yy + 0.5) / h * 2.0 - 1.0
                nx = -0.35 * u
                ny = -0.35 * v
                nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.01, 1.0))
                norm_u8 = np.stack([
                    np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
                    np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
                    np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
                ], axis=-1).astype(np.uint8)
                norm_png = os.path.join(tmpdir, "norm.png")
                Image.fromarray(norm_u8, "RGB").save(norm_png)

                col_u8 = np.zeros((h, w, 3), dtype=np.uint8)
                col_u8[h // 2 :, :, :] = [187, 110, 60]
                col_u8[: h // 2, :, :] = [60, 150, 200]
                col_png = os.path.join(tmpdir, "albedo.png")
                Image.fromarray(col_u8, "RGB").save(col_png)

                # Explicitly bake BC5 normal sidecar & BC7 sRGB color sidecar
                norm_dds = TextureManager.resolve_or_bake_sidecar_dds(norm_png, role="normal", is_srgb=False)
                col_dds = TextureManager.resolve_or_bake_sidecar_dds(col_png, role="color", is_srgb=True)
                self.assertIsNotNone(norm_dds)
                self.assertIsNotNone(col_dds)
                self.assertEqual(int(_native.dds_probe_header(norm_dds)["dxgi_format"]), 83)

                stage = Usd.Stage.CreateNew(os.path.join(tmpdir, "scene.usda"))
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)

                mesh = UsdGeom.Mesh.Define(stage, "/World/Quad")
                mesh.CreatePointsAttr([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)])
                mesh.CreateFaceVertexCountsAttr([4])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                mesh.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.CreateDoubleSidedAttr(True)
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                )

                dl = UsdLux.DistantLight.Define(stage, "/World/Sun")
                dl.CreateIntensityAttr(3.0)
                UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-25.0, 25.0, 0.0))

                mat = UsdShade.Material.Define(stage, "/World/MtlxMat")
                ng = UsdShade.NodeGraph.Define(stage, "/World/MtlxMat/NG")
                pbr = UsdShade.Shader.Define(stage, "/World/MtlxMat/OpenPBR")
                pbr.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
                pbr.CreateInput("base_weight", Sdf.ValueTypeNames.Float).Set(1.0)
                pbr.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.45)

                tex_c = UsdShade.Shader.Define(stage, "/World/MtlxMat/NG/ImgCol")
                tex_c.CreateIdAttr("ND_image_color3")
                fc = tex_c.CreateInput("file", Sdf.ValueTypeNames.Asset)
                fc.Set(Sdf.AssetPath(col_png))
                fc.GetAttr().SetColorSpace("srgb_texture")

                tex_n = UsdShade.Shader.Define(stage, "/World/MtlxMat/NG/ImgNorm")
                tex_n.CreateIdAttr("ND_image_vector3")
                fn = tex_n.CreateInput("file", Sdf.ValueTypeNames.Asset)
                fn.Set(Sdf.AssetPath(norm_png))
                fn.GetAttr().SetColorSpace("lin_rec709")

                nm = UsdShade.Shader.Define(stage, "/World/MtlxMat/NG/NormMap")
                nm.CreateIdAttr(nrm_id)
                nm.CreateInput("in", Sdf.ValueTypeNames.Float3).ConnectToSource(tex_n.CreateOutput("out", Sdf.ValueTypeNames.Float3))
                out_nm = nm.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)

                ng_c = ng.CreateOutput("base_color_out", Sdf.ValueTypeNames.Color3f)
                ng_c.ConnectToSource(tex_c.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
                ng_n = ng.CreateOutput("norm_out", Sdf.ValueTypeNames.Vector3f)
                ng_n.ConnectToSource(out_nm)

                pbr.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(ng_c)
                pbr.CreateInput("geometry_normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(ng_n)
                mat.CreateSurfaceOutput("mtlx").ConnectToSource(pbr.CreateOutput("out", Sdf.ValueTypeNames.Token))
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                stage.GetRootLayer().Save()

                # Verify canonicalized ND_normalmap passes validation & codegen for both GLSL & MDL
                ser = usdshade_to_mtlx_xml(mat.GetPrim())
                self.assertIsNotNone(ser)
                cg_glsl = _native.mtlx_generate_gbuffer_glsl(ser.xml, ser.material_name)
                self.assertTrue(cg_glsl.get("ok"), cg_glsl.get("error"))
                cg_mdl = _native.mtlx_generate_mdl(ser.xml, ser.material_name)
                self.assertTrue(cg_mdl.get("ok"), cg_mdl.get("error"))

                glr = UsdStageGLRenderer()
                glr.lighting_mode = "Scene Lights"
                glr.rebuild_from_stage(stage)

                view_gf = Gf.Matrix4d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -2.2, 1)
                fy = 1.0 / np.tan(np.radians(45.0) * 0.5)
                proj_gf = Gf.Matrix4d(fy, 0, 0, 0, 0, fy, 0, 0, 0, 0, -100.1 / 99.9, -1, 0, 0, -20.0 / 99.9, 0)
                out_fbo, out_tex, out_rbo = _alloc_fbo(256, 256)

                results = {}
                try:
                    for use_mtlx in (True, False):
                        glr.enable_mtlx_gbuffer = use_mtlx
                        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, out_fbo)
                        GL.glViewport(0, 0, 256, 256)
                        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
                        glr.render(
                            view_gf, proj_gf, Gf.Vec3d(0.0, 0.0, 2.2),
                            draw_mode="Smooth Shaded", viewport_width=256, viewport_height=256,
                            default_fbo=out_fbo, render_overlays_now=False,
                        )
                        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                        GL.glFinish()

                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, glr._gbuf_fbo)
                        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
                        rt0 = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
                        rt1 = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)

                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, out_fbo)
                        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
                        fin = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
                        results[use_mtlx] = (rt0, _oct_decode(rt1[:, :, :2]), fin)

                    self.assertTrue(TextureManager.is_texture_bc5(norm_png))
                    self.assertFalse(TextureManager.is_texture_bc5(col_png))

                    rt0_m, n_m, fin_m = results[True]
                    rt0_d, n_d, fin_d = results[False]
                    sl = slice(80, 176)

                    # Normals parity: < 0.02 MAE and ZERO cracked/inverted normals!
                    n_mae = float(np.mean(np.abs(n_m[sl, sl] - n_d[sl, sl])))
                    self.assertLess(n_mae, 0.02, f"RT1 normal MAE too high: {n_mae}")
                    self.assertEqual(int(np.sum(n_m[sl, sl, 2] < 0.7)), 0, f"Found inverted normals min_z={n_m[sl,sl,2].min()}")
                    self.assertLess(float(np.mean(np.abs(rt0_m[sl, sl, :3] - rt0_d[sl, sl, :3]))), 0.01)

                    # Zero black cracks & GL Lookdev mean parity
                    self.assertGreater(float(fin_m[sl, sl, :3].min()), 0.25)
                    self.assertLess(float(np.mean(np.abs(fin_m[sl, sl, :3].mean(axis=(0, 1)) - fin_d[sl, sl, :3].mean(axis=(0, 1))))), 0.02)

                    # OptiX RTX parity
                    pt = GPUPathTracer()
                    pt.max_samples = 8
                    pt.rtx_enable_denoiser = False
                    for _ in range(10):
                        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, out_fbo)
                        pt.render(glr, np.array(view_gf, dtype=np.float32), np.array(proj_gf, dtype=np.float32), np.array([0.0, 0.0, 2.2], dtype=np.float32), 256, 256, target_fbo=out_fbo, rtx_mode=True)
                        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                        GL.glFinish()
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, out_fbo)
                    GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
                    fin_rtx = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
                    delta_rtx = np.abs(fin_m[sl, sl, :3].mean(axis=(0, 1)) - fin_rtx[sl, sl, :3].mean(axis=(0, 1)))
                    self.assertLess(float(delta_rtx.max()), 0.02, f"GL Mtlx vs OptiX delta={delta_rtx}")
                    pt.cleanup()

                    # Backface TBN parity check (camera looking from -Z side of double-sided Quad)
                    view_back = Gf.Matrix4d()
                    view_back.SetLookAt(Gf.Vec3d(0.0, 0.0, -2.2), Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0))
                    glr.enable_mtlx_gbuffer = True
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, out_fbo)
                    glr.render(view_back, proj_gf, Gf.Vec3d(0.0, 0.0, -2.2), draw_mode="Smooth Shaded", viewport_width=256, viewport_height=256, default_fbo=out_fbo, render_overlays_now=False)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                    GL.glFinish()
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, glr._gbuf_fbo)
                    GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
                    rt1_back = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
                    n_back = _oct_decode(rt1_back[:, :, :2])
                    # View-space normal must point toward camera (+Z in view space)
                    self.assertGreater(float(n_back[sl, sl, 2].min()), 0.7)
                    self.assertEqual(int(GL.glGetError()), int(GL.GL_NO_ERROR))
                finally:
                    _free_fbo(out_fbo, out_tex, out_rbo)
                    glr.cleanup_gl()

    def test_rtx_interactive_svgf_vs_oidn_color_parity(self) -> None:
        self._win.makeCurrent()
        for textured in (False, True):
            for restir_on in (True, False):
                with self.subTest(textured=textured, restir=restir_on), tempfile.TemporaryDirectory() as tmpdir:
                    stage = Usd.Stage.CreateNew(os.path.join(tmpdir, "rtx_parity.usda"))
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
                    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                    mesh = UsdGeom.Mesh.Define(stage, "/World/Quad")
                    mesh.CreatePointsAttr([(-1.4, -1.4, 0.0), (1.4, -1.4, 0.0), (1.4, 1.4, 0.0), (-1.4, 1.4, 0.0)])
                    mesh.CreateFaceVertexCountsAttr([4])
                    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                    )

                    dl = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
                    dl.CreateIntensityAttr(4.0)
                    UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 35.0, 0.0))
                    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
                    dome.CreateIntensityAttr(0.75)
                    dome.CreateColorAttr(Gf.Vec3f(0.65, 0.78, 1.0))

                    mat = UsdShade.Material.Define(stage, "/World/OpenPBRMat")
                    sh = UsdShade.Shader.Define(stage, "/World/OpenPBRMat/OpenPBR")
                    sh.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
                    sh.CreateInput("base_weight", Sdf.ValueTypeNames.Float).Set(1.0)
                    if textured:
                        arr = np.zeros((64, 64, 3), dtype=np.uint8)
                        arr[:, :] = [187, 110, 60]
                        arr[16:48, 16:48] = [90, 175, 210]
                        tex_p = os.path.join(tmpdir, "diff.png")
                        Image.fromarray(arr, "RGB").save(tex_p)
                        tex = UsdShade.Shader.Define(stage, "/World/OpenPBRMat/ImgCol")
                        tex.CreateIdAttr("ND_image_color3")
                        fi = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
                        fi.Set(Sdf.AssetPath(tex_p))
                        fi.GetAttr().SetColorSpace("srgb_texture")
                        sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
                    else:
                        sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.102, 0.429, 0.644))
                    sh.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.35)
                    sh.CreateInput("specular_weight", Sdf.ValueTypeNames.Float).Set(1.0)
                    sh.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(0.4)
                    mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                    stage.GetRootLayer().Save()

                    glr = UsdStageGLRenderer()
                    glr.lighting_mode = "Scene Lights"
                    glr.rebuild_from_stage(stage)

                    pt = GPUPathTracer()
                    pt.rtx_denoiser_mode = "auto"
                    pt.rtx_enable_denoiser = True
                    pt.rtx_enable_restir = restir_on
                    pt.max_samples = 8

                    view_gf = Gf.Matrix4d()
                    view_gf.SetLookAt(Gf.Vec3d(1.2, 1.0, 2.2), Gf.Vec3d(0.0, 0.0, 0.2), Gf.Vec3d(0.0, 1.0, 0.0))
                    fy = 1.0 / np.tan(np.radians(45.0) * 0.5)
                    proj_gf = Gf.Matrix4d(fy, 0, 0, 0, 0, fy, 0, 0, 0, 0, -100.1 / 99.9, -1, 0, 0, -20.0 / 99.9, 0)
                    eye = np.array([1.2, 1.0, 2.2], dtype=np.float32)
                    disp_fbo, disp_tex, disp_rbo = _alloc_fbo(256, 256)

                    try:
                        # 1) Interactive=True (Slot 1, CUDA SVGF)
                        pt._interactive_active = True
                        for step in range(4):
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, disp_fbo)
                            GL.glViewport(0, 0, 256, 256)
                            pt.render(glr, np.array(view_gf, dtype=np.float32), np.array(proj_gf, dtype=np.float32), eye, 256, 256, target_fbo=disp_fbo, rtx_mode=True, camera_moved=(step == 0))
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                            GL.glFinish()
                        rw, rh = pt.last_rt_width, pt.last_rt_height
                        acc_int = _read_tex_2d(pt._tex_accum[1 - pt._ping_idx], rw, rh)
                        svgf_int = _read_tex_2d(pt._denoise_texs[0], rw, rh)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, disp_fbo)
                        disp_int = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)

                        sl_rt = slice(rh // 4, 3 * rh // 4)
                        acc_mean = acc_int[sl_rt, sl_rt, :3].mean(axis=(0, 1))
                        svgf_mean = svgf_int[sl_rt, sl_rt, :3].mean(axis=(0, 1))
                        rel_err = np.abs(svgf_mean - acc_mean) / np.maximum(acc_mean, 0.1)
                        self.assertLess(
                            float(rel_err.max()),
                            0.03,
                            f"SVGF energy/color drift >=3% (acc={acc_mean.tolist()}, svgf={svgf_mean.tolist()}, rel={rel_err.tolist()})",
                        )

                        # 2) Interactive=False (Slot 0, Converged + CUDA OIDN)
                        pt._interactive_active = False
                        pt.sample_count = 0
                        pt.is_converged = False
                        for _ in range(10):
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, disp_fbo)
                            GL.glViewport(0, 0, 256, 256)
                            pt.render(glr, np.array(view_gf, dtype=np.float32), np.array(proj_gf, dtype=np.float32), eye, 256, 256, target_fbo=disp_fbo, rtx_mode=True, camera_moved=False)
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                            GL.glFinish()
                        self.assertTrue(pt._oidn_tex_valid)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, disp_fbo)
                        disp_conv = np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(256, 256, 4)
                        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)

                        disp_delta = np.abs(disp_int[64:192, 64:192, :3].mean(axis=(0, 1)) - disp_conv[64:192, 64:192, :3].mean(axis=(0, 1)))
                        self.assertLess(
                            float(disp_delta.max()),
                            0.015,
                            f"Interactive SVGF vs OIDN display shift >=0.015: delta={disp_delta.tolist()}",
                        )
                        self.assertEqual(int(GL.glGetError()), int(GL.GL_NO_ERROR))
                    finally:
                        _free_fbo(disp_fbo, disp_tex, disp_rbo)
                        pt.cleanup()
                        glr.cleanup_gl()


if __name__ == "__main__":
    unittest.main()
