import math
import os
import tempfile
import unittest
import numpy as np
from OpenGL import GL
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.ui.viewport.hydra_viewport import HydraViewport


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _capture_vp_rgb(vp: HydraViewport) -> np.ndarray:
    vp.makeCurrent()
    vp.paintGL()
    GL.glFinish()
    err = GL.glGetError()
    qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
    vp.doneCurrent()
    assert err == GL.GL_NO_ERROR, f"OpenGL error during render: {err}"
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
    return arr[:, :, :3].copy()


def _luma(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


class TestGlassRefractionAndShadows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_01_classification_all_schemas_and_hourglass(self):
        with tempfile.TemporaryDirectory() as td:
            op_png = os.path.join(td, "soft_mask.png")
            arr = np.full((16, 16, 3), 140, dtype=np.uint8)
            Image.fromarray(arr).save(op_png)

            spec_mdl = os.path.join(td, "custom_spec_glass.mdl")
            with open(spec_mdl, "w", encoding="utf-8") as f:
                f.write(
                    """mdl 1.6;
import ::df::*;
export material CustomSpecGlass(
    uniform color glass_tint = color(0.85f, 0.96f, 1.0f),
    uniform float glass_ior = 1.52f
) = material(
    thin_walled: false,
    ior: color(glass_ior),
    surface: material_surface(
        scattering: df::fresnel_layer(
            ior: glass_ior,
            weight: 1.0f,
            layer: df::specular_bsdf(tint: color(1.0f), mode: df::scatter_reflect),
            base: df::specular_bsdf(tint: glass_tint, mode: df::scatter_transmit)
        )
    )
);
"""
                )

            st = Usd.Stage.CreateInMemory()
            resolver = MaterialResolver()

            def _bind_new(name: str):
                mesh = UsdGeom.Mesh.Define(st, f"/World/{name}")
                mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
                mesh.CreateFaceVertexCountsAttr([3])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
                mat = UsdShade.Material.Define(st, f"/World/{name}Mat")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                return mesh, mat

            # 1a. UsdPreviewSurface opacity < 1 WITHOUT explicit ior
            m_no_ior, mat_no_ior = _bind_new("PrevNoIor")
            sh = UsdShade.Shader.Define(st, "/World/PrevNoIorMat/S")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.35)
            mat_no_ior.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

            # 1b. UsdPreviewSurface opacity_tex WITHOUT opacityThreshold -> soft translucent mask (NOT cutout)
            m_soft, mat_soft = _bind_new("PrevSoftMask")
            sh_soft = UsdShade.Shader.Define(st, "/World/PrevSoftMaskMat/S")
            sh_soft.CreateIdAttr("UsdPreviewSurface")
            sh_soft.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
            otex = UsdShade.Shader.Define(st, "/World/PrevSoftMaskMat/OpTex")
            otex.CreateIdAttr("UsdUVTexture")
            otex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(op_png))
            sh_soft.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(otex.ConnectableAPI(), "r")
            mat_soft.CreateSurfaceOutput().ConnectToSource(sh_soft.ConnectableAPI(), "surface")

            # 1c. UsdPreviewSurface opacity_tex WITH opacityThreshold = 0.5 -> opaque alpha_cutout
            m_cut, mat_cut = _bind_new("PrevCutout")
            sh_cut = UsdShade.Shader.Define(st, "/World/PrevCutoutMat/S")
            sh_cut.CreateIdAttr("UsdPreviewSurface")
            sh_cut.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
            otex_c = UsdShade.Shader.Define(st, "/World/PrevCutoutMat/OpTex")
            otex_c.CreateIdAttr("UsdUVTexture")
            otex_c.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(op_png))
            sh_cut.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(otex_c.ConnectableAPI(), "r")
            mat_cut.CreateSurfaceOutput().ConnectToSource(sh_cut.ConnectableAPI(), "surface")

            # 2. MaterialX StandardSurface thin_walled + low transmission (previously wrongly excluded!)
            m_mtlx, mat_mtlx = _bind_new("MtlxThin")
            sh_m = UsdShade.Shader.Define(st, "/World/MtlxThinMat/S")
            sh_m.CreateIdAttr("ND_standard_surface_surfaceshader")
            sh_m.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
            sh_m.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(0.10)
            mat_mtlx.CreateSurfaceOutput("mtlx").ConnectToSource(sh_m.ConnectableAPI(), "out")

            # 3. OpenPBR glass + opacity_tex -> MUST remain translucent (not forced alpha_cutout)
            m_opbr, mat_opbr = _bind_new("OpenPbrEtchedGlass")
            sh_o = UsdShade.Shader.Define(st, "/World/OpenPbrEtchedGlassMat/S")
            sh_o.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
            sh_o.CreateInput("transmission_weight", Sdf.ValueTypeNames.Float).Set(0.95)
            otex_o = UsdShade.Shader.Define(st, "/World/OpenPbrEtchedGlassMat/OpImg")
            otex_o.CreateIdAttr("ND_image_float")
            otex_o.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(op_png)
            sh_o.CreateInput("geometry_opacity", Sdf.ValueTypeNames.Float).ConnectToSource(otex_o.ConnectableAPI(), "out")
            mat_opbr.CreateSurfaceOutput("mtlx").ConnectToSource(sh_o.ConnectableAPI(), "out")

            # 4. OmniGlass with absorption_coeff AND OmniGlass with default depth=0.001 + tint
            m_og_abs, mat_og_abs = _bind_new("OmniGlassAbs")
            sh_oga = UsdShade.Shader.Define(st, "/World/OmniGlassAbsMat/S")
            sh_oga.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
            sh_oga.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
            sh_oga.CreateInput("absorption_coeff", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.05, 0.2))
            mat_og_abs.CreateSurfaceOutput("mdl").ConnectToSource(sh_oga.ConnectableAPI(), "surface")

            m_og_tint, mat_og_tint = _bind_new("OmniGlassTint")
            sh_ogt = UsdShade.Shader.Define(st, "/World/OmniGlassTintMat/S")
            sh_ogt.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
            sh_ogt.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
            sh_ogt.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.4, 0.85, 0.95))
            sh_ogt.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.001)
            mat_og_tint.CreateSurfaceOutput("mdl").ConnectToSource(sh_ogt.ConnectableAPI(), "surface")

            # 5. OmniSurface with geometry_opacity = 0.0 (previously 0.0 or 1.0 -> 1.0 bug!)
            m_os0, mat_os0 = _bind_new("OmniSurfaceOp0")
            sh_os0 = UsdShade.Shader.Define(st, "/World/OmniSurfaceOp0Mat/S")
            sh_os0.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
            sh_os0.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
            sh_os0.CreateInput("geometry_opacity", Sdf.ValueTypeNames.Float).Set(0.0)
            mat_os0.CreateSurfaceOutput("mdl").ConnectToSource(sh_os0.ConnectableAPI(), "surface")

            # 6. Custom .mdl using df::specular_bsdf (mirror-smooth dielectric glass)
            m_cmdl, mat_cmdl = _bind_new("CustomSpecGlass")
            sh_cm = UsdShade.Shader.Define(st, "/World/CustomSpecGlassMat/S")
            sh_cm.SetSourceAsset(Sdf.AssetPath(spec_mdl), "mdl")
            sh_cm.SetSourceAssetSubIdentifier("CustomSpecGlass", "mdl")
            mat_cmdl.CreateSurfaceOutput("mdl").ConnectToSource(sh_cm.ConnectableAPI(), "surface")

            ir_no_ior = MaterialCompiler.compile_prim(resolver, m_no_ior.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertAlmostEqual(ir_no_ior.opacity, 0.35, places=3)
            self.assertFalse(ir_no_ior.alpha_cutout)

            ir_soft = MaterialCompiler.compile_prim(resolver, m_soft.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertFalse(ir_soft.alpha_cutout)
            self.assertIsNotNone(ir_soft.opacity_tex_path)

            ir_cut = MaterialCompiler.compile_prim(resolver, m_cut.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertTrue(ir_cut.alpha_cutout)

            ir_mtlx = MaterialCompiler.compile_prim(resolver, m_mtlx.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertTrue(ir_mtlx.thin_walled)
            self.assertAlmostEqual(ir_mtlx.transmission, 0.10, places=3)

            ir_opbr = MaterialCompiler.compile_prim(resolver, m_opbr.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertFalse(ir_opbr.alpha_cutout)
            self.assertGreater(ir_opbr.transmission, 0.9)

            ir_oga = MaterialCompiler.compile_prim(resolver, m_og_abs.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertAlmostEqual(ir_oga.transmission_depth, 1.0, places=3)
            self.assertAlmostEqual(ir_oga.transmission_color[0], math.exp(-0.5), places=2)
            self.assertAlmostEqual(ir_oga.transmission_color[1], math.exp(-0.05), places=2)

            ir_ogt = MaterialCompiler.compile_prim(resolver, m_og_tint.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertAlmostEqual(ir_ogt.transmission_depth, 0.001, places=4)
            self.assertAlmostEqual(ir_ogt.transmission_color[0], 0.4, places=3)

            ir_os0 = MaterialCompiler.compile_prim(resolver, m_os0.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertAlmostEqual(ir_os0.opacity, 0.0, places=4)

            ir_cmdl = MaterialCompiler.compile_prim(resolver, m_cmdl.GetPrim(), Usd.TimeCode.Default(), st)
            self.assertGreater(ir_cmdl.transmission, 0.9, f"Custom specular_bsdf MDL stayed opaque: {ir_cmdl}")
            self.assertLessEqual(ir_cmdl.roughness, 0.08)

            # Check batch classification in RenderPipeline
            class _FakeBatch:
                def __init__(self, ir):
                    self.alpha_cutout = ir.alpha_cutout
                    self.opacity_tex_path = ir.opacity_tex_path
                    self.opacity = ir.opacity
                    self.transmission = ir.transmission
                    self.thin_walled = ir.thin_walled

            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_no_ior)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_soft)))
            self.assertFalse(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_cut)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_mtlx)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_opbr)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_oga)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_os0)))
            self.assertTrue(UsdStageGLRenderer._is_batch_translucent(_FakeBatch(ir_cmdl)))

            # 7. Real asset Hourglass.usd glass classification
            hg_path = os.path.join(REPO_ROOT, "assets", "Davinci", "Hourglass", "Hourglass.usd")
            self.assertTrue(os.path.exists(hg_path))
            st_hg = Usd.Stage.Open(hg_path)
            rp = UsdStageGLRenderer()
            rp.rebuild_from_stage(st_hg)
            glass_batches = [b for b in rp.batches if b.transmission > 0.5]
            self.assertGreaterEqual(len(glass_batches), 1)
            for gb in glass_batches:
                self.assertTrue(rp._is_batch_translucent(gb))
                self.assertAlmostEqual(gb.transmission_depth, 0.001, places=4)
            rp.clear()

    def test_02_transparent_shadows_opengl_and_optix(self):
        with tempfile.TemporaryDirectory() as td:
            cut_png = os.path.join(td, "cut_card.png")
            cut_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            cut_arr[:, :8, :] = 255  # left opaque, right cutout hole
            Image.fromarray(cut_arr).save(cut_png)

            mdl_glass_p = os.path.join(td, "shadow_spec_glass.mdl")
            with open(mdl_glass_p, "w", encoding="utf-8") as mf:
                mf.write(
                    """mdl 1.6;
import ::df::*;
export material ShadowSpecGlass() = material(
    thin_walled: false,
    ior: color(1.5f),
    surface: material_surface(
        scattering: df::fresnel_layer(
            ior: 1.5f,
            weight: 1.0f,
            layer: df::specular_bsdf(tint: color(1.0f), mode: df::scatter_reflect),
            base: df::specular_bsdf(tint: color(0.95f, 0.98f, 1.0f), mode: df::scatter_transmit)
        )
    )
);
"""
                )

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # White/light grey receiving floor at y = 0
            floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
            floor.CreatePointsAttr([(-12, 0, 8), (12, 0, 8), (12, 0, -8), (-12, 0, -8)])
            floor.CreateFaceVertexCountsAttr([4])
            floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            floor.CreateNormalsAttr([(0, 1, 0)] * 4)
            floor.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            fmat = UsdShade.Material.Define(stage, "/World/FloorMat")
            fsh = UsdShade.Shader.Define(stage, "/World/FloorMat/S")
            fsh.CreateIdAttr("UsdPreviewSurface")
            fsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))
            fsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
            fmat.CreateSurfaceOutput().ConnectToSource(fsh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(fmat)

            # 1) Clear glass box on the left: x = -2.8, y = 1.6
            gbox = UsdGeom.Cube.Define(stage, "/World/GlassBox")
            gbox.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(gbox).SetTranslate(Gf.Vec3d(-2.8, 1.6, 0.0))
            UsdGeom.XformCommonAPI(gbox).SetScale(Gf.Vec3f(1.2, 0.8, 1.2))
            gmat = UsdShade.Material.Define(stage, "/World/GlassMat")
            gsh = UsdShade.Shader.Define(stage, "/World/GlassMat/S")
            gsh.CreateIdAttr("ND_standard_surface_surfaceshader")
            gsh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
            gsh.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.5)
            gsh.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
            gsh.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(1.0)
            gsh.CreateInput("transmission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.98, 1.0))
            gmat.CreateSurfaceOutput("mtlx").ConnectToSource(gsh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(gbox.GetPrim()).Bind(gmat)

            # 1b) Custom .mdl SPECULAR_BSDF glass box at x = -1.0, y = 1.6
            mbox = UsdGeom.Cube.Define(stage, "/World/MdlGlassBox")
            mbox.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(mbox).SetTranslate(Gf.Vec3d(-1.0, 1.6, 0.0))
            UsdGeom.XformCommonAPI(mbox).SetScale(Gf.Vec3f(1.2, 0.8, 1.2))
            mmat = UsdShade.Material.Define(stage, "/World/MdlGlassMat")
            msh = UsdShade.Shader.Define(stage, "/World/MdlGlassMat/S")
            msh.SetSourceAsset(Sdf.AssetPath(mdl_glass_p), "mdl")
            msh.SetSourceAssetSubIdentifier("ShadowSpecGlass", "mdl")
            mmat.CreateSurfaceOutput("mdl").ConnectToSource(msh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mbox.GetPrim()).Bind(mmat)

            # 2) Solid opaque box at x = +0.8, y = 1.6
            obox = UsdGeom.Cube.Define(stage, "/World/OpaqueBox")
            obox.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(obox).SetTranslate(Gf.Vec3d(0.8, 1.6, 0.0))
            UsdGeom.XformCommonAPI(obox).SetScale(Gf.Vec3f(1.2, 0.8, 1.2))
            omat = UsdShade.Material.Define(stage, "/World/OpaqueMat")
            osh = UsdShade.Shader.Define(stage, "/World/OpaqueMat/S")
            osh.CreateIdAttr("UsdPreviewSurface")
            osh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.35, 0.35))
            omat.CreateSurfaceOutput().ConnectToSource(osh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(obox.GetPrim()).Bind(omat)

            # 3) Alpha cutout caster on right: x = +2.8, y = 1.6 (left opaque casts shadow, right hole stays lit)
            cquad = UsdGeom.Mesh.Define(stage, "/World/CutoutCaster")
            cquad.CreatePointsAttr([(2.1, 1.6, 0.6), (3.5, 1.6, 0.6), (3.5, 1.6, -0.6), (2.1, 1.6, -0.6)])
            cquad.CreateFaceVertexCountsAttr([4])
            cquad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            cquad.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(cquad.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
            cmat = UsdShade.Material.Define(stage, "/World/CutMat")
            csh = UsdShade.Shader.Define(stage, "/World/CutMat/S")
            csh.CreateIdAttr("UsdPreviewSurface")
            csh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.3, 0.5, 0.3))
            csh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
            ctex = UsdShade.Shader.Define(stage, "/World/CutMat/Op")
            ctex.CreateIdAttr("UsdUVTexture")
            ctex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(cut_png))
            csh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(ctex.ConnectableAPI(), "r")
            cmat.CreateSurfaceOutput().ConnectToSource(csh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(cquad.GetPrim()).Bind(cmat)

            sun = UsdLux.DistantLight.Define(stage, "/World/TopSun")
            sun.CreateIntensityAttr(2.2)
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-65.0, 0.0, 0.0))

            vp = HydraViewport()
            vp.resize(320, 200)
            vp.show()
            self.app.processEvents()
            try:
                vp.set_stage(stage)
                vp.camera.focal_length = 24.0
                vp.camera.fov = math.degrees(2.0 * math.atan(vp.camera.vertical_aperture / (2.0 * 24.0)))
                vp.camera.target = Gf.Vec3d(0.0, 0.0, -0.5)
                vp.camera.distance = 22.0
                vp.camera.yaw = 0.0
                vp.camera.pitch = 42.0
                vp.renderer.lighting_mode = "Scene Lights"
                vp.renderer.enable_shadows = True
                vp.renderer.enable_ao = False
                vp.renderer.enable_ssgi = False

                def _proj_px(wx: float, wy: float, wz: float, w_img: int, h_img: int):
                    vp_mat = np.array(vp.camera.get_view_matrix(), dtype=np.float64).reshape(4, 4)
                    pr_mat = np.array(vp.camera.get_projection_matrix(float(w_img) / float(h_img)), dtype=np.float64).reshape(4, 4)
                    v = np.array([wx, wy, wz, 1.0], dtype=np.float64) @ vp_mat @ pr_mat
                    ndc = v[:3] / v[3]
                    px = int(round((ndc[0] * 0.5 + 0.5) * float(w_img)))
                    py = int(round((1.0 - (ndc[1] * 0.5 + 0.5)) * float(h_img)))
                    return px, py

                def _sample_patch(lum: np.ndarray, wx: float, wz: float, r: int = 3) -> float:
                    h_img, w_img = lum.shape[:2]
                    px, py = _proj_px(wx, 0.0, wz, w_img, h_img)
                    self.assertTrue(0 <= px < w_img and 0 <= py < h_img, f"Projected ({wx},{wz}) -> ({px},{py}) out of bounds ({w_img}x{h_img})")
                    x0, x1 = max(0, px - r), min(w_img, px + r + 1)
                    y0, y1 = max(0, py - r), min(h_img, py + r + 1)
                    return float(lum[y0:y1, x0:x1].mean())

                def _measure_shadows(img: np.ndarray, tag: str):
                    lum = _luma(img)
                    # -65 deg around X casts shadow onto y=0 at dz = -1.6 / tan(65 deg) = -0.746
                    dz = -1.6 / math.tan(math.radians(65.0))
                    lit_luma = _sample_patch(lum, -4.2, dz)
                    glass_shadow_luma = _sample_patch(lum, -2.8, dz)
                    mdl_shadow_luma = _sample_patch(lum, -1.0, dz)
                    opaque_shadow_luma = _sample_patch(lum, 0.8, dz)
                    cut_solid_luma = _sample_patch(lum, 2.4, dz)
                    cut_hole_luma = _sample_patch(lum, 3.2, dz)
                    self.assertGreater(
                        glass_shadow_luma,
                        opaque_shadow_luma + 28.0,
                        f"[{tag}] Glass shadow too dark vs opaque: glass={glass_shadow_luma:.1f}, opaque={opaque_shadow_luma:.1f}, lit={lit_luma:.1f}",
                    )
                    self.assertGreater(
                        mdl_shadow_luma,
                        opaque_shadow_luma + 25.0,
                        f"[{tag}] Custom MDL SPECULAR_BSDF glass shadow too dark: mdl={mdl_shadow_luma:.1f}, opaque={opaque_shadow_luma:.1f}, lit={lit_luma:.1f}",
                    )
                    self.assertGreater(
                        cut_hole_luma,
                        cut_solid_luma + 20.0,
                        f"[{tag}] Cutout shadow missing solid/hole contrast: solid={cut_solid_luma:.1f}, hole={cut_hole_luma:.1f}, lit={lit_luma:.1f}",
                    )

                # OpenGL High
                vp.set_render_engine("OpenGL")
                vp.renderer.quality_preset = "High"
                vp.renderer.interactive_nav = False
                for _ in range(3):
                    img_gl = _capture_vp_rgb(vp)
                _measure_shadows(img_gl, "OpenGL")

                # OptiX RTX
                vp.set_render_engine("RTX")
                vp.pathtracer.prefer_compute = True
                vp.pathtracer.adaptive_sampling = False
                vp.pathtracer.rtx_enable_denoiser = False
                vp.pathtracer.reset_accumulation()
                for _ in range(6):
                    img_rtx = _capture_vp_rgb(vp)
                _measure_shadows(img_rtx, "OptiX")
            finally:
                vp.close()

    def test_03_camera_angle_sweep_no_42deg_blackening(self):
        asset_path = os.path.join(REPO_ROOT, "assets", "test_refraction_transmission_sss.usda")
        self.assertTrue(os.path.exists(asset_path))
        st_glass = Usd.Stage.Open(asset_path)

        vp = HydraViewport()
        vp.resize(240, 180)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(st_glass)
            vp.renderer.lighting_mode = "Scene Lights"
            vp.renderer.show_dome_background = True
            vp.renderer.enable_ao = False
            vp.renderer.enable_ssgi = False

            targets = [
                ("ClearGlass_IOR15", Gf.Vec3d(-3.6, 0.85, 0.4), 2.8, True),
                ("EmeraldGlass_BeerLambert", Gf.Vec3d(-1.6, 0.85, 0.4), 2.8, True),
                ("ThinWindow_Amber", Gf.Vec3d(0.3, 1.2, 1.8), 2.6, False),
            ]
            angles = [0.0, 20.0, 45.0, 65.0, 85.0]

            for name, tgt, dist, is_sphere in targets:
                for mode_name, engine, preset in (
                    ("GL_High", "OpenGL", "High"),
                    ("GL_Draft", "OpenGL", "Draft"),
                    ("RTX", "RTX", "High"),
                ):
                    vp.set_render_engine(engine)
                    vp.renderer.quality_preset = preset
                    vp.renderer.interactive_nav = False
                    means = []
                    for ang in angles:
                        vp.camera.target = tgt
                        vp.camera.distance = dist
                        vp.camera.yaw = ang if not is_sphere else ang
                        vp.camera.pitch = 12.0 if not is_sphere else min(ang * 0.55, 50.0)
                        if engine == "RTX":
                            vp.pathtracer.prefer_compute = True
                            vp.pathtracer.adaptive_sampling = False
                            vp.pathtracer.rtx_enable_denoiser = False
                            vp.pathtracer.reset_accumulation()
                            for _ in range(4):
                                img = _capture_vp_rgb(vp)
                        else:
                            for _ in range(2):
                                img = _capture_vp_rgb(vp)
                        h, w = img.shape[:2]
                        crop = img[int(h * 0.30):int(h * 0.70), int(w * 0.30):int(w * 0.70), :]
                        mean_max = float(crop.max(axis=2).mean())
                        black_frac = float((crop.max(axis=2) < 8).mean())
                        means.append((ang, mean_max, black_frac))
                        self.assertGreater(
                            mean_max, 22.0,
                            f"[{name}/{mode_name}] blackening at angle={ang} deg: {means}",
                        )
                        self.assertLess(
                            black_frac, 0.10,
                            f"[{name}/{mode_name}] dark silhouette hole at angle={ang} deg: {means}",
                        )
                    # Ensure 45..85 deg never suffers a >65% brightness cliff relative to 0 deg
                    ref_0 = means[0][1]
                    for ang, mval, _ in means[2:]:
                        self.assertGreater(
                            mval, ref_0 * 0.35,
                            f"[{name}/{mode_name}] 42deg+ collapse vs 0deg ({ref_0:.1f} -> {mval:.1f} at {ang}deg): {means}",
                        )

            # Also verify Hourglass.usd (OmniGlass M_Glass.mdl + cm stage_meters_per_unit=0.01) across 0/45/80 deg
            hg_path = os.path.join(REPO_ROOT, "assets", "Davinci", "Hourglass", "Hourglass.usd")
            st_hg = Usd.Stage.Open(hg_path)
            vp.set_stage(st_hg)
            # Add gentle scene light + sky so glass bulb is well-illuminated across all angles
            dome = UsdLux.DomeLight.Define(st_hg, "/World/TestStudioDome")
            dome.CreateIntensityAttr(0.85)
            vp.set_stage(st_hg)
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render],
            )
            r_hg = bbox_cache.ComputeWorldBound(st_hg.GetPseudoRoot()).ComputeAlignedRange()
            base_tgt = (r_hg.GetMin() + r_hg.GetMax()) * 0.5
            base_dist = max(r_hg.GetSize().GetLength() * 1.35, 3.0)
            vp.camera.focus(base_tgt, distance=base_dist)
            for mode_name, engine in (("GL_High", "OpenGL"), ("RTX", "RTX")):
                vp.set_render_engine(engine)
                vp.renderer.quality_preset = "High"
                vp.renderer.interactive_nav = False
                for ang in (0.0, 45.0, 80.0):
                    vp.camera.target = base_tgt
                    vp.camera.distance = base_dist
                    vp.camera.yaw = ang
                    vp.camera.pitch = 15.0
                    if engine == "RTX":
                        vp.pathtracer.prefer_compute = True
                        vp.pathtracer.adaptive_sampling = False
                        vp.pathtracer.rtx_enable_denoiser = False
                        vp.pathtracer.reset_accumulation()
                        for _ in range(4):
                            img_hg = _capture_vp_rgb(vp)
                    else:
                        for _ in range(2):
                            img_hg = _capture_vp_rgb(vp)
                    h, w = img_hg.shape[:2]
                    crop_hg = img_hg[int(h * 0.28):int(h * 0.72), int(w * 0.35):int(w * 0.65), :]
                    self.assertGreater(
                        float(crop_hg.max(axis=2).mean()), 18.0,
                        f"[Hourglass/{mode_name}] bulb collapsed dark at yaw={ang}: {crop_hg.mean():.1f}",
                    )
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
