import os
import unittest
import numpy as np
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.pathtracer import FlatBVHBuilder
from usd_composer.ui.viewport.hydra_viewport import HydraViewport


def _capture_vp_rgb(vp: HydraViewport) -> np.ndarray:
    vp.paintGL()
    GL.glFinish()
    qimg = vp.grabFramebuffer()
    qimg = qimg.convertToFormat(qimg.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
    return arr[:, :, :3].copy()


class TestPhase7RefractionTransmissionSSS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_asset_parsing_openpbr_mtlx_and_bvh_packing(self):
        asset_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "assets", "test_refraction_transmission_sss.usda")
        )
        self.assertTrue(os.path.exists(asset_path))
        stage = Usd.Stage.Open(asset_path)
        self.assertIsNotNone(stage)

        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            by_name = {os.path.basename(b.prim_path): b for b in vp.renderer.batches}

            clear_b = by_name["ClearGlass_IOR15"]
            self.assertAlmostEqual(clear_b.ior, 1.5, places=3)
            self.assertAlmostEqual(clear_b.transmission, 1.0, places=3)
            self.assertFalse(clear_b.thin_walled)

            em_b = by_name["EmeraldGlass_BeerLambert"]
            self.assertAlmostEqual(em_b.ior, 1.52, places=3)
            self.assertAlmostEqual(em_b.transmission, 1.0, places=3)
            self.assertGreater(em_b.transmission_depth, 0.5)
            self.assertGreater(em_b.transmission_color[1], em_b.transmission_color[0] * 3.0)

            thin_b = by_name["ThinWindow_Amber"]
            self.assertTrue(thin_b.thin_walled)
            self.assertAlmostEqual(thin_b.transmission, 1.0, places=3)

            wax_b = by_name["WaxCone_SSS"]
            self.assertAlmostEqual(wax_b.subsurface, 1.0, places=3)
            self.assertAlmostEqual(wax_b.subsurface_radius[0], 1.8 * 0.55, places=3)
            self.assertAlmostEqual(wax_b.subsurface_anisotropy, 0.25, places=3)

            jade_b = by_name["JadeOrb_OpenPBR_SSS"]
            self.assertAlmostEqual(jade_b.subsurface, 1.0, places=3)
            self.assertAlmostEqual(jade_b.subsurface_radius[1], 0.85 * 1.15, places=3)
            self.assertAlmostEqual(jade_b.subsurface_anisotropy, 0.30, places=3)

            # Verify 9-texel material packing in FlatBVHBuilder
            res = FlatBVHBuilder.build(vp.renderer.batches, active_purposes={"default", "render"}, include_uvs=True)
            tris_mats9, num_tris = res[4], res[6]
            self.assertGreater(num_tris, 0)
            self.assertEqual(tris_mats9.shape, (num_tris * 9, 4))

            # OpenGL translucent preview renders without GL errors (with AO on!)
            vp.renderer.enable_ao = True
            vp.makeCurrent()
            _ = _capture_vp_rgb(vp)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            vp.doneCurrent()
        finally:
            vp.close()

    def test_usdpreviewsurface_opacity_with_authored_ior_maps_to_transmission(self):
        stage = Usd.Stage.CreateInMemory()
        sph = UsdGeom.Sphere.Define(stage, "/Glass")
        mat = UsdShade.Material.Define(stage, "/GlassMat")
        sh = UsdShade.Shader.Define(stage, "/GlassMat/PBR")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.1)
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.52)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(mat)

        vp = HydraViewport()
        vp.resize(100, 80)
        try:
            vp.set_stage(stage)
            b = vp.renderer.batches[0]
            self.assertAlmostEqual(b.ior, 1.52, places=3)
            self.assertAlmostEqual(b.transmission, 0.9, places=3)
            self.assertAlmostEqual(b.opacity, 1.0, places=3)
        finally:
            vp.close()

    def _run_glass_refraction_and_shadow_check(self, use_compute: bool):
        stage = Usd.Stage.CreateInMemory()
        # Bright red vertical wall behind glass at z=-3
        wall = UsdGeom.Cube.Define(stage, "/World/RedWall")
        wall.CreateSizeAttr(1.0)
        UsdGeom.XformCommonAPI(wall).SetTranslate(Gf.Vec3d(0, 0.5, -3.0))
        UsdGeom.XformCommonAPI(wall).SetScale(Gf.Vec3f(10.0, 6.0, 0.2))
        mat_w = UsdShade.Material.Define(stage, "/World/WallMat")
        sh_w = UsdShade.Shader.Define(stage, "/World/WallMat/S")
        sh_w.CreateIdAttr("UsdPreviewSurface")
        sh_w.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.12, 0.12))
        mat_w.CreateSurfaceOutput().ConnectToSource(sh_w.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(mat_w)

        # Light-grey ground at y=-1
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-6, -1, 6), (6, -1, 6), (6, -1, -6), (-6, -1, -6)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mat_f = UsdShade.Material.Define(stage, "/World/FloorMat")
        sh_f = UsdShade.Shader.Define(stage, "/World/FloorMat/S")
        sh_f.CreateIdAttr("UsdPreviewSurface")
        sh_f.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.75, 0.75, 0.75))
        mat_f.CreateSurfaceOutput().ConnectToSource(sh_f.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat_f)

        # Emerald glass sphere centered at (0, 0.2, 0) casting shadow downward onto Floor
        sph = UsdGeom.Sphere.Define(stage, "/World/EmeraldOrb")
        sph.CreateRadiusAttr(0.9)
        UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(0, 0.2, 0))
        mat_g = UsdShade.Material.Define(stage, "/World/EmeraldMat")
        sh_g = UsdShade.Shader.Define(stage, "/World/EmeraldMat/S")
        sh_g.CreateIdAttr("ND_standard_surface_surfaceshader")
        sh_g.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.5)
        sh_g.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
        sh_g.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(1.0)
        sh_g.CreateInput("transmission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.15, 0.95, 0.30))
        sh_g.CreateInput("transmission_depth", Sdf.ValueTypeNames.Float).Set(1.0)
        mat_g.CreateSurfaceOutput("mtlx").ConnectToSource(sh_g.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(mat_g)

        sun = UsdLux.DistantLight.Define(stage, "/World/TopSun")
        sun.CreateIntensityAttr(4.0)
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-88, 0, 0))

        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 4.2
            vp.camera.yaw = 0.0
            vp.camera.pitch = 15.0
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.prefer_compute = use_compute
            pt.max_bounces = 3
            pt.adaptive_sampling = False
            pt.rtx_enable_denoiser = False

            vp.makeCurrent()
            for _ in range(4):
                img = _capture_vp_rgb(vp)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            vp.doneCurrent()

            # Center of viewport hits the emerald refractive sphere -> bright & green-dominant, never black!
            center_patch = img[46:66, 68:92, :].mean(axis=(0, 1))
            self.assertGreater(float(center_patch.max()), 35.0, f"Center pixels unexpectedly dark: {center_patch}")
            self.assertGreater(float(center_patch[1]), float(center_patch[2]) + 5.0, f"Beer-Lambert green tint missing: {center_patch}")

            # Floor right underneath the sphere receives green-tinted architectural shadow light
            shadow_patch = img[82:94, 72:88, :].mean(axis=(0, 1))
            self.assertGreater(float(shadow_patch[1]), float(shadow_patch[0]) + 4.0, f"Tinted glass shadow missing: {shadow_patch}")
        finally:
            vp.close()

    def test_pathtracer_refraction_and_tinted_shadows_fragment_and_compute(self):
        self._run_glass_refraction_and_shadow_check(use_compute=False)
        self._run_glass_refraction_and_shadow_check(use_compute=True)

    def _run_backlit_sss_check(self, subsurface_weight: float, use_compute: bool) -> np.ndarray:
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/WaxSlab")
        cube.CreateSizeAttr(1.0)
        # Thin along Z (depth = 0.45) so backlight at z=-2.2 illuminates front face z=+0.225 via Random-Walk SSS
        UsdGeom.XformCommonAPI(cube).SetScale(Gf.Vec3f(2.4, 2.4, 0.45))
        mat = UsdShade.Material.Define(stage, "/World/WaxMat")
        sh = UsdShade.Shader.Define(stage, "/World/WaxMat/S")
        sh.CreateIdAttr("ND_standard_surface_surfaceshader")
        sh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.7, 0.6))
        sh.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        sh.CreateInput("subsurface", Sdf.ValueTypeNames.Float).Set(subsurface_weight)
        sh.CreateInput("subsurface_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.45, 0.25))
        sh.CreateInput("subsurface_radius", Sdf.ValueTypeNames.Vector3f).Set(Gf.Vec3f(1.8, 0.35, 0.12))
        sh.CreateInput("subsurface_scale", Sdf.ValueTypeNames.Float).Set(0.6)
        mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

        # Backlight behind the slab (-Z) pointing +Z; front side (+Z) has no light!
        back_light = UsdLux.SphereLight.Define(stage, "/World/BackLight")
        back_light.CreateIntensityAttr(0.8)
        back_light.CreateRadiusAttr(0.5)
        UsdGeom.XformCommonAPI(back_light).SetTranslate(Gf.Vec3d(0.0, 0.0, -1.6))

        vp = HydraViewport()
        vp.resize(128, 96)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 3.2
            vp.camera.yaw = 0.0
            vp.camera.pitch = 0.0
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.prefer_compute = use_compute
            pt.max_bounces = 3
            pt.adaptive_sampling = False
            pt.rtx_enable_denoiser = False

            vp.makeCurrent()
            for _ in range(6):
                img = _capture_vp_rgb(vp)
            self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
            vp.doneCurrent()
            return img[34:62, 48:80, :].mean(axis=(0, 1))
        finally:
            vp.close()

    def test_pathtracer_random_walk_sss_fragment_and_compute(self):
        for comp in (False, True):
            opaque_front = self._run_backlit_sss_check(0.0, comp)
            sss_front = self._run_backlit_sss_check(1.0, comp)
            # Without SSS, unlit front face stays near-black; with chromatic red-radius SSS it glows warm red
            self.assertLess(float(opaque_front.max()), 15.0, f"Unexpected light leak on opaque control (compute={comp}): {opaque_front}")
            self.assertGreater(float(sss_front[0]), float(opaque_front[0]) + 12.0, f"SSS translucency missing (compute={comp}): {sss_front}")
            self.assertGreater(float(sss_front[0]), float(sss_front[2]) * 1.4, f"SSS chromatic R>B missing (compute={comp}): {sss_front}")

    def test_opengl_foliage_opacity_cutout_zorder_and_twopass_translucent(self):
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            op_path = os.path.join(td, "leaf_op.png")
            # Left half opaque (255), right half cutout transparent (0)
            arr = np.zeros((32, 32, 3), dtype=np.uint8)
            arr[:, :16, :] = 255
            Image.fromarray(arr).save(op_path)

            stage = Usd.Stage.CreateInMemory()
            # Front green leaf quad at z=+0.5, rear red solid leaf quad at z=-0.5 inside same stage
            front = UsdGeom.Mesh.Define(stage, "/World/FrontLeaf")
            front.CreateDoubleSidedAttr(True)
            front.CreatePointsAttr([(-1.2, -1.2, 0.5), (1.2, -1.2, 0.5), (1.2, 1.2, 0.5), (-1.2, 1.2, 0.5)])
            front.CreateFaceVertexCountsAttr([4])
            front.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            UsdGeom.PrimvarsAPI(front.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
                [(0, 0), (1, 0), (1, 1), (0, 1)]
            )

            rear = UsdGeom.Mesh.Define(stage, "/World/RearBackdrop")
            rear.CreateDoubleSidedAttr(True)
            rear.CreatePointsAttr([(-1.8, -1.8, -0.5), (1.8, -1.8, -0.5), (1.8, 1.8, -0.5), (-1.8, 1.8, -0.5)])
            rear.CreateFaceVertexCountsAttr([4])
            rear.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

            mat_f = UsdShade.Material.Define(stage, "/World/LeafMat")
            sh_f = UsdShade.Shader.Define(stage, "/World/LeafMat/Surface")
            sh_f.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
            sh_f.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.15, 0.85, 0.2))
            sh_f.CreateInput("geometry_thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
            sh_f.CreateInput("transmission_weight", Sdf.ValueTypeNames.Float).Set(0.05)
            op_img = UsdShade.Shader.Define(stage, "/World/LeafMat/OpImg")
            op_img.CreateIdAttr("ND_image_color3")
            op_img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(op_path)
            op_sep = UsdShade.Shader.Define(stage, "/World/LeafMat/OpSep")
            op_sep.CreateIdAttr("ND_separate3_color3")
            op_sep.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(op_img.ConnectableAPI(), "out")
            sh_f.CreateInput("geometry_opacity", Sdf.ValueTypeNames.Float).ConnectToSource(op_sep.ConnectableAPI(), "outr")
            mat_f.CreateSurfaceOutput("mtlx").ConnectToSource(sh_f.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(front.GetPrim()).Bind(mat_f)

            mat_r = UsdShade.Material.Define(stage, "/World/RedMat")
            sh_r = UsdShade.Shader.Define(stage, "/World/RedMat/PBR")
            sh_r.CreateIdAttr("UsdPreviewSurface")
            sh_r.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.12, 0.12))
            mat_r.CreateSurfaceOutput().ConnectToSource(sh_r.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(rear.GetPrim()).Bind(mat_r)

            vp = HydraViewport()
            vp.resize(160, 120)
            vp.show()
            self.app.processEvents()
            try:
                vp.set_stage(stage)
                vp.renderer.lighting_mode = "Default Lights"
                vp.camera.target = Gf.Vec3d(0, 0, 0)
                vp.camera.distance = 3.2
                vp.camera.yaw = 0.0
                vp.camera.pitch = 0.0
                b_leaf = [b for b in vp.renderer.batches if b.prim_path == "/World/FrontLeaf"][0]
                self.assertEqual(os.path.normpath(b_leaf.opacity_tex_path), os.path.normpath(op_path))
                self.assertTrue(b_leaf.alpha_cutout)
                self.assertFalse(vp.renderer._is_batch_translucent(b_leaf))

                vp.makeCurrent()
                img = _capture_vp_rgb(vp)
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                vp.doneCurrent()

                # Left side of quad (u < 0.5): opaque green foreground leaf covers red rear quad cleanly
                oh, ow = img.shape[:2]
                left_patch = img[int(oh * 0.35):int(oh * 0.65), int(ow * 0.25):int(ow * 0.42), :].mean(axis=(0, 1))
                self.assertGreater(float(left_patch[1]), float(left_patch[0]) + 25.0, f"Opaque leaf cutout missing: {left_patch}")
                # Right side of quad (u > 0.5): cutout discarded -> red backdrop shines cleanly through
                right_patch = img[int(oh * 0.35):int(oh * 0.65), int(ow * 0.62):int(ow * 0.80), :].mean(axis=(0, 1))
                self.assertGreater(float(right_patch[0]), float(right_patch[1]) + 25.0, f"Transparent cutout region not discarded: {right_patch}")

                # Render Mode (Path Tracer Fragment & Compute) must also obey the exact opacity cutout mask
                for comp in (False, True):
                    vp.set_render_engine("RTX")
                    pt = vp.pathtracer
                    pt.prefer_compute = comp
                    pt.adaptive_sampling = False
                    pt.rtx_enable_denoiser = False
                    pt.reset_accumulation()
                    vp.makeCurrent()
                    for _ in range(4):
                        pt_img = _capture_vp_rgb(vp)
                    self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                    vp.doneCurrent()
                    ph, pw = pt_img.shape[:2]
                    pt_left = pt_img[int(ph * 0.35):int(ph * 0.65), int(pw * 0.25):int(pw * 0.42), :].mean(axis=(0, 1))
                    pt_right = pt_img[int(ph * 0.35):int(ph * 0.65), int(pw * 0.62):int(pw * 0.80), :].mean(axis=(0, 1))
                    self.assertGreater(float(pt_left[1]), float(pt_left[0]) + 15.0, f"PathTracer solid leaf missing (compute={comp}): {pt_left}")
                    self.assertGreater(float(pt_right[0]), float(pt_right[1]) + 15.0, f"PathTracer cutout passthrough missing (compute={comp}): {pt_right}")

                # Cutout over empty black void with bright DomeLight & show_dome_background=False must stay black!
                stage_void = Usd.Stage.CreateInMemory()
                leaf_v = UsdGeom.Mesh.Define(stage_void, "/World/LeafOnly")
                leaf_v.CreateDoubleSidedAttr(True)
                leaf_v.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
                leaf_v.CreateFaceVertexCountsAttr([4])
                leaf_v.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                UsdGeom.PrimvarsAPI(leaf_v.GetPrim()).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
                ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
                mat_v = UsdShade.Material.Define(stage_void, "/World/LeafMatV")
                sh_v = UsdShade.Shader.Define(stage_void, "/World/LeafMatV/S")
                sh_v.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
                sh_v.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.15, 0.85, 0.2))
                op_img_v = UsdShade.Shader.Define(stage_void, "/World/LeafMatV/OpImg")
                op_img_v.CreateIdAttr("ND_image_color3")
                op_img_v.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(op_path)
                sh_v.CreateInput("geometry_opacity", Sdf.ValueTypeNames.Float).ConnectToSource(op_img_v.ConnectableAPI(), "out")
                mat_v.CreateSurfaceOutput("mtlx").ConnectToSource(sh_v.ConnectableAPI(), "out")
                UsdShade.MaterialBindingAPI.Apply(leaf_v.GetPrim()).Bind(mat_v)
                dome_v = UsdLux.DomeLight.Define(stage_void, "/World/BrightSky")
                dome_v.CreateIntensityAttr(5.0)
                dome_v.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

                vp.set_stage(stage_void)
                vp.renderer.show_dome_background = False
                vp.renderer.show_lights = False
                vp.camera.target = Gf.Vec3d(0, 0, 0)
                vp.camera.distance = 3.2
                vp.camera.yaw = 0.0
                vp.camera.pitch = 0.0
                for comp in (False, True):
                    vp.set_render_engine("RTX")
                    vp.pathtracer.prefer_compute = comp
                    vp.pathtracer.adaptive_sampling = False
                    vp.pathtracer.rtx_enable_denoiser = False
                    vp.pathtracer.reset_accumulation()
                    vp.makeCurrent()
                    for _ in range(3):
                        void_img = _capture_vp_rgb(vp)
                    self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)
                    vp.doneCurrent()
                    vh, vw = void_img.shape[:2]
                    void_cutout = void_img[int(vh * 0.35):int(vh * 0.65), int(vw * 0.62):int(vw * 0.80), :].mean(axis=(0, 1))
                    self.assertLess(float(void_cutout.max()), 5.0, f"Dome leaked white into cutout over void (compute={comp}): {void_cutout}")
            finally:
                vp.close()


if __name__ == "__main__":
    unittest.main()
