import os
import sys
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PIL import Image
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _read_fbo_rgb(vp: GLViewportWidget) -> np.ndarray:
    vp.makeCurrent()
    dpr = float(vp.devicePixelRatioF())
    fb_w = max(1, int(round(vp.width() * dpr)))
    fb_h = max(1, int(round(vp.height() * dpr)))
    raw = GL.glReadPixels(0, 0, fb_w, fb_h, GL.GL_RGB, GL.GL_FLOAT)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(fb_h, fb_w, 3)
    return arr[::-1, :, :].copy()


def _define_preview_mat(stage: Usd.Stage, path: str, **inputs):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    type_map = {
        "diffuseColor": Sdf.ValueTypeNames.Color3f,
        "emissiveColor": Sdf.ValueTypeNames.Color3f,
        "roughness": Sdf.ValueTypeNames.Float,
        "metallic": Sdf.ValueTypeNames.Float,
        "opacity": Sdf.ValueTypeNames.Float,
        "opacityThreshold": Sdf.ValueTypeNames.Float,
        "ior": Sdf.ValueTypeNames.Float,
    }
    for k, v in inputs.items():
        sh.CreateInput(k, type_map.get(k, Sdf.ValueTypeNames.Float)).Set(v)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _define_openpbr_mat(stage: Usd.Stage, path: str, **inputs):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    type_map = {
        "base_color": Sdf.ValueTypeNames.Color3f,
        "base_weight": Sdf.ValueTypeNames.Float,
        "specular_roughness": Sdf.ValueTypeNames.Float,
        "base_metalness": Sdf.ValueTypeNames.Float,
        "specular_ior": Sdf.ValueTypeNames.Float,
        "transmission_weight": Sdf.ValueTypeNames.Float,
        "transmission_color": Sdf.ValueTypeNames.Color3f,
        "transmission_depth": Sdf.ValueTypeNames.Float,
        "subsurface_weight": Sdf.ValueTypeNames.Float,
        "subsurface_color": Sdf.ValueTypeNames.Color3f,
        "subsurface_radius": Sdf.ValueTypeNames.Float,
        "subsurface_radius_scale": Sdf.ValueTypeNames.Color3f,
        "emission_luminance": Sdf.ValueTypeNames.Float,
        "emission_color": Sdf.ValueTypeNames.Color3f,
    }
    for k, v in inputs.items():
        sh.CreateInput(k, type_map.get(k, Sdf.ValueTypeNames.Float)).Set(v)
    sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def _create_quad(stage: Usd.Stage, path: str, p0, p1, p2, p3, uv_scale=(1.0, 1.0)):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p0), Gf.Vec3f(*p1), Gf.Vec3f(*p2), Gf.Vec3f(*p3)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(uv_scale[0], 0.0), Gf.Vec2f(uv_scale[0], uv_scale[1]), Gf.Vec2f(0.0, uv_scale[1])])
    return mesh


def _bind_mat(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)


class TestGL22AndGL3(unittest.TestCase):
    def test_ltc_area_lights_pcss_penumbra_and_shadow_fixes(self):
        app = _get_app()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create binary checkerboard opacity texture for cutout shadow test
            op_path = os.path.join(tmpdir, "cutout.png")
            tex_arr = np.zeros((64, 64), dtype=np.uint8)
            tex_arr[:32, :32] = 255
            tex_arr[32:, 32:] = 255
            Image.fromarray(tex_arr, mode="L").save(op_path)

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # Ground floor
            floor = _create_quad(stage, "/World/Floor", (-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8))
            m_floor = _define_preview_mat(stage, "/World/FloorMat", diffuseColor=Gf.Vec3f(0.75, 0.75, 0.75), roughness=0.22, metallic=0.1)
            UsdShade.MaterialBindingAPI(floor).Bind(m_floor)

            # Occluder pillar standing at (0, 1.5, 0) + cutout screen above
            pillar = UsdGeom.Cube.Define(stage, "/World/Pillar")
            pillar.GetSizeAttr().Set(1.0)
            UsdGeom.XformCommonAPI(pillar).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0))
            UsdShade.MaterialBindingAPI(pillar).Bind(m_floor)

            # Cutout caster above right side (lit holes through checkerboard)
            cut_quad = _create_quad(stage, "/World/CutoutCaster", (1.2, 2.0, 1.2), (3.6, 2.0, 1.2), (3.6, 2.0, -1.2), (1.2, 2.0, -1.2))
            cmat = UsdShade.Material.Define(stage, "/World/CutMat")
            csh = UsdShade.Shader.Define(stage, "/World/CutMat/Shader")
            csh.CreateIdAttr("UsdPreviewSurface")
            csh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.3, 0.6, 0.3))
            csh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
            csh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
            otex = UsdShade.Shader.Define(stage, "/World/CutMat/OpTex")
            otex.CreateIdAttr("UsdUVTexture")
            otex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(op_path))
            csh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(otex.ConnectableAPI(), "r")
            cmat.CreateSurfaceOutput().ConnectToSource(csh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI(cut_quad).Bind(cmat)

            # Off-center DiskLight aiming DOWN (testing ltype == 3 direction fix!)
            disk = UsdLux.DiskLight.Define(stage, "/World/DiskKey")
            disk.CreateRadiusAttr(0.8)
            disk.CreateIntensityAttr(18.0)
            disk.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.9))
            d_xf = UsdGeom.XformCommonAPI(disk)
            d_xf.SetTranslate(Gf.Vec3d(-1.5, 5.5, 0.0))
            d_xf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))  # emits along -Y (down)

            # RectLight at (+3.5, 2.2, -2.5) facing +Z/-Y toward camera-facing floor
            rect = UsdLux.RectLight.Define(stage, "/World/RectFill")
            rect.CreateWidthAttr(2.4)
            rect.CreateHeightAttr(1.2)
            rect.CreateIntensityAttr(12.0)
            rect.CreateColorAttr(Gf.Vec3f(0.4, 0.6, 1.0))
            r_xf = UsdGeom.XformCommonAPI(rect)
            r_xf.SetTranslate(Gf.Vec3d(-3.0, 1.5, -2.5))
            r_xf.SetRotate(Gf.Vec3f(-25.0, 180.0, 0.0))

            vp = GLViewportWidget()
            vp.resize(256, 256)
            vp.show()
            app.processEvents()
            try:
                vp.set_stage(stage)
                vp.makeCurrent()
                vp.renderer.quality_preset = "High"
                vp.renderer.enable_shadows = True
                vp.renderer.shadow_mode = "PCSS"
                vp.renderer.enable_ltc_lights = True
                vp.renderer.enable_ssr = False
                vp.renderer.enable_ssgi = False
                vp.renderer.lighting_mode = "Scene Lights"
                vp.camera.target = Gf.Vec3d(0.0, 0.5, 0.0)
                vp.camera.distance = 8.5
                vp.camera.yaw = 20.0
                vp.camera.pitch = 35.0

                GL.glGetError()
                vp.repaint()
                app.processEvents()
                err = GL.glGetError()
                self.assertEqual(err, GL.GL_NO_ERROR)
                img_ltc = _read_fbo_rgb(vp)
                self.assertTrue(np.isfinite(img_ltc).all())
                self.assertGreater(float(img_ltc.mean()), 0.05)

                # Verify shadow mode toggle PCF vs PCSS runs with zero errors
                vp.renderer.shadow_mode = "PCF"
                vp.repaint()
                app.processEvents()
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                img_pcf = _read_fbo_rgb(vp)
                self.assertTrue(np.isfinite(img_pcf).all())

                # Verify LTC toggle compares cleanly and non-LTC path is also finite
                vp.renderer.shadow_mode = "PCSS"
                vp.renderer.enable_ltc_lights = False
                vp.repaint()
                app.processEvents()
                img_no_ltc = _read_fbo_rgb(vp)
                self.assertTrue(np.isfinite(img_no_ltc).all())
                self.assertGreater(float(np.abs(img_ltc - img_no_ltc).mean()), 0.002)

                # Verify Spot cone_angle half-angle convention (30 deg half-angle) parity: Lookdev vs Draft
                spot_stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(spot_stage, UsdGeom.Tokens.y)
                s_floor = _create_quad(spot_stage, "/World/Floor", (-6, 0, 6), (6, 0, 6), (6, 0, -6), (-6, 0, -6))
                s_mat = _define_preview_mat(spot_stage, "/World/Mat", diffuseColor=Gf.Vec3f(0.8, 0.8, 0.8), roughness=0.5)
                _bind_mat(s_floor, s_mat)
                sp = UsdLux.SphereLight.Define(spot_stage, "/World/Spot")
                sp.CreateRadiusAttr(0.05)
                sp.CreateIntensityAttr(40.0)
                shaping = UsdLux.ShapingAPI.Apply(sp.GetPrim())
                shaping.CreateShapingConeAngleAttr(30.0)  # 30 deg half-angle -> at height 3, radius = 3*tan(30) = 1.732
                shaping.CreateShapingConeSoftnessAttr(0.2)
                sxf = UsdGeom.XformCommonAPI(sp)
                sxf.SetTranslate(Gf.Vec3d(0.0, 3.0, 0.0))
                sxf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

                vp.set_stage(spot_stage)
                vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                vp.camera.distance = 8.0
                vp.camera.yaw = 0.0
                vp.camera.pitch = 85.0
                vp.renderer.enable_shadows = False
                vp.renderer.quality_preset = "High"
                vp.repaint()
                app.processEvents()
                lookdev_spot = _read_fbo_rgb(vp)

                vp.renderer.quality_preset = "Draft"
                vp.repaint()
                app.processEvents()
                draft_spot = _read_fbo_rgb(vp)

                # Lit spot radius (>0.15) fraction must closely match between Clustered Lookdev and Draft PBR (half-angle parity!)
                r_lookdev = float((lookdev_spot.mean(axis=-1) > 0.20).mean())
                r_draft = float((draft_spot.mean(axis=-1) > 0.20).mean())
                self.assertGreater(r_lookdev, 0.05)
                self.assertLess(abs(r_lookdev - r_draft), 0.12)
            finally:
                vp.close()

    def test_npot_hiz_ssr_floor_reflection_and_ssgi_color_bleeding(self):
        app = _get_app()
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

        # Mirror floor (silver/chrome albedo so mirror reflections are bright!)
        floor = _create_quad(stage, "/World/Floor", (-5, 0, 5), (5, 0, 5), (5, 0, -5), (-5, 0, -5))
        m_mirror = _define_preview_mat(stage, "/World/MirrorMat", diffuseColor=Gf.Vec3f(0.90, 0.90, 0.90), roughness=0.06, metallic=0.95)
        _bind_mat(floor, m_mirror)

        # Tall bright emissive red pillar standing on the mirror floor
        pillar = UsdGeom.Cube.Define(stage, "/World/RedPillar")
        pillar.GetSizeAttr().Set(1.6)
        p_xf = UsdGeom.XformCommonAPI(pillar)
        p_xf.SetTranslate(Gf.Vec3d(0.0, 1.4, -0.8))
        m_red = _define_preview_mat(
            stage, "/World/RedMat", diffuseColor=Gf.Vec3f(0.95, 0.05, 0.05), emissiveColor=Gf.Vec3f(3.0, 0.05, 0.05), roughness=0.5
        )
        _bind_mat(pillar, m_red)

        # Matte white receiver wall next to the red pillar (for SSGI color bleeding!)
        wall = _create_quad(stage, "/World/WhiteWall", (0.85, 0.0, 1.5), (0.85, 0.0, -1.5), (0.85, 2.2, -1.5), (0.85, 2.2, 1.5))
        m_white = _define_preview_mat(stage, "/World/WhiteMat", diffuseColor=Gf.Vec3f(0.9, 0.9, 0.9), roughness=0.95, metallic=0.0)
        _bind_mat(wall, m_white)

        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(0.15)
        dome.CreateColorAttr(Gf.Vec3f(0.4, 0.4, 0.4))

        vp = GLViewportWidget()
        # Deliberate NPOT odd viewport size to stress NPOT Hi-Z pyramid
        w, h = 317, 211
        vp.resize(w, h)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(stage)
            vp.makeCurrent()
            vp.camera.target = Gf.Vec3d(0.2, 0.6, 0.0)
            vp.camera.distance = 4.2
            vp.camera.yaw = -25.0
            vp.camera.pitch = 20.0

            vp.renderer.quality_preset = "High"
            vp.renderer.lighting_mode = "Scene Lights"
            vp.renderer.enable_shadows = False
            vp.renderer.enable_ao = False
            vp.renderer.enable_ssr = False
            vp.renderer.enable_ssgi = False
            vp.repaint()
            app.processEvents()
            img_base = _read_fbo_rgb(vp)

            vp.renderer.enable_ssr = True
            vp.renderer.enable_ssgi = True
            vp.renderer.ssgi_half_res = True
            GL.glGetError()
            vp.repaint()
            app.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            # Second frame exercises temporal + previous-frame reprojection path
            vp.repaint()
            app.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            img_gi_ssr = _read_fbo_rgb(vp)

            # Lower foreground floor region must gain red reflection + red indirect bleed compared to OFF
            fh, fw, _ = img_base.shape
            floor_roi_base = img_base[int(fh * 0.65):int(fh * 0.92), int(fw * 0.25):int(fw * 0.75)]
            floor_roi_gi = img_gi_ssr[int(fh * 0.65):int(fh * 0.92), int(fw * 0.25):int(fw * 0.75)]
            self.assertGreater(float(floor_roi_gi[..., 0].mean()), float(floor_roi_base[..., 0].mean()) + 0.02)

            # Full-res SSGI + Orthographic projection stability check
            vp.renderer.ssgi_half_res = False
            vp.camera.is_orthographic = True
            vp.camera.ortho_size = 5.0
            vp.repaint()
            app.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            ortho_img = _read_fbo_rgb(vp)
            self.assertTrue(np.isfinite(ortho_img).all())
        finally:
            vp.close()

    def test_jimenez_ssss_preserves_specular_and_refraction_thickness_beer_lambert(self):
        app = _get_app()
        # 1. Jimenez SSSS test: sharp shadow terminator on high-SSS low-roughness sphere
        sss_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(sss_stage, UsdGeom.Tokens.y)
        sph = UsdGeom.Sphere.Define(sss_stage, "/World/SkinSphere")
        sph.GetRadiusAttr().Set(1.0)
        UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
        m_skin = _define_openpbr_mat(
            sss_stage,
            "/World/SkinMat",
            base_color=Gf.Vec3f(0.85, 0.80, 0.78),
            specular_roughness=0.14,
            base_metalness=0.0,
            subsurface_weight=1.0,
            subsurface_color=Gf.Vec3f(1.0, 0.20, 0.12),
            subsurface_radius=1.0,
            subsurface_radius_scale=Gf.Vec3f(1.0, 0.25, 0.10),
        )
        _bind_mat(sph, m_skin)
        dl = UsdLux.DistantLight.Define(sss_stage, "/World/KeySun")
        dl.CreateIntensityAttr(4.5)
        UsdGeom.XformCommonAPI(dl).SetRotate(Gf.Vec3f(-20.0, 65.0, 0.0))

        vp = GLViewportWidget()
        vp.resize(200, 200)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(sss_stage)
            vp.makeCurrent()
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 2.8
            vp.camera.yaw = 0.0
            vp.camera.pitch = 10.0

            vp.renderer.quality_preset = "High"
            vp.renderer.enable_ssss = False
            vp.renderer.enable_ssr = False
            vp.renderer.enable_ssgi = False
            vp.renderer.enable_ao = False
            vp.renderer.enable_aa = False
            vp.renderer.repaint_cnt = 0
            vp.repaint()
            app.processEvents()
            img_no_sss = _read_fbo_rgb(vp)
            gw, gh = vp.renderer._gbuf_w, vp.renderer._gbuf_h
            GL.glBindTexture(GL.GL_TEXTURE_2D, vp.renderer._tex_spec_emissive)
            spec_no_sss = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(gh, gw, 4)

            vp.renderer.enable_ssss = True
            vp.repaint()
            app.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            img_sss = _read_fbo_rgb(vp)
            GL.glBindTexture(GL.GL_TEXTURE_2D, vp.renderer._tex_spec_emissive)
            spec_sss = np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), dtype=np.float32).reshape(gh, gw, 4)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            # Specular buffer must be 100% untouched by Jimenez SSSS!
            self.assertLess(float(np.abs(spec_sss[..., :3] - spec_no_sss[..., :3]).max()), 1e-4)
            # Red scatter widens across the terminator relative to no-SSS
            diff_rb_sss = float((img_sss[..., 0] - img_sss[..., 2]).sum())
            diff_rb_base = float((img_no_sss[..., 0] - img_no_sss[..., 2]).sum())
            self.assertGreater(diff_rb_sss, diff_rb_base + 5.0)

            # 2. Screen-Space Refraction + Backface Thickness Beer-Lambert test
            ref_stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(ref_stage, UsdGeom.Tokens.y)
            bg = _create_quad(ref_stage, "/World/BgWall", (-4, -3, -2), (4, -3, -2), (4, 3, -2), (-4, 3, -2))
            m_bg = _define_preview_mat(ref_stage, "/World/BgMat", diffuseColor=Gf.Vec3f(1.0, 1.0, 1.0), emissiveColor=Gf.Vec3f(0.8, 0.8, 0.8), roughness=0.5)
            _bind_mat(bg, m_bg)

            glass = UsdGeom.Sphere.Define(ref_stage, "/World/EmeraldGlass")
            glass.GetRadiusAttr().Set(1.0)
            m_glass = _define_openpbr_mat(
                ref_stage,
                "/World/GlassMat",
                base_color=Gf.Vec3f(1.0, 1.0, 1.0),
                specular_roughness=0.05,
                specular_ior=1.52,
                transmission_weight=1.0,
                transmission_color=Gf.Vec3f(0.10, 0.92, 0.25),
                transmission_depth=0.6,
            )
            _bind_mat(glass, m_glass)
            r_dome = UsdLux.DomeLight.Define(ref_stage, "/World/Dome")
            r_dome.CreateIntensityAttr(0.8)

            vp.set_stage(ref_stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 10.5
            vp.camera.yaw = 0.0
            vp.camera.pitch = 0.0
            vp.renderer.enable_refraction = True
            vp.repaint()
            app.processEvents()
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            glass_img = _read_fbo_rgb(vp)

            # Center pixel (thickest path ~2.0 units) must be strongly emerald green (G >> R) via Beer-Lambert!
            gh2, gw2, _ = glass_img.shape
            cy, cx = gh2 // 2, gw2 // 2
            center_patch = glass_img[cy - 10:cy + 10, cx - 10:cx + 10].mean(axis=(0, 1))
            self.assertGreater(float(center_patch[1]), float(center_patch[0]) + 0.15)
            self.assertGreater(float(center_patch[1]), float(center_patch[2]) + 0.10)
        finally:
            vp.close()


if __name__ == "__main__":
    unittest.main()
