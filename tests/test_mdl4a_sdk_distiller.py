"""MDL-4A Tests: NVIDIA MDL SDK 2026.0.2 Integration, IMdl_distiller_api & OpenGL Viewport Distill Baking."""

import os
import sys
import unittest
import numpy as np
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from PySide6.QtWidgets import QApplication

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SDK_EXAMPLES = os.path.join(
    ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl"
)


class TestMdl4aSdkDistiller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(192, 192)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()

    @classmethod
    def tearDownClass(cls):
        cls._vp.close()

    def test_01_mdl_sdk_distill_custom_and_procedural(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller

        self.assertTrue(N.has_mdl_sdk())
        self.assertTrue(MdlSdkDistiller.ensure_initialized())
        self.assertTrue(N.mdl_is_initialized())

        tut_mdl = os.path.join(SDK_EXAMPLES, "nvidia", "sdk_examples", "tutorials_distilling.mdl")
        noise_mdl = os.path.join(SDK_EXAMPLES, "nvidia", "sdk_examples", "procedural_noise.mdl")

        d_tut = N.mdl_distill_material(tut_mdl, "", {}, 1.0, 128, "transmissive_pbr")
        self.assertTrue(d_tut["ok"])
        self.assertEqual(d_tut["distilled_target"], "transmissive_pbr")
        self.assertTrue(str(d_tut["compiled_handle"]).startswith("uc_mdl_cm_"))
        self.assertIsNotNone(d_tut["base_color_bake"])
        self.assertEqual(d_tut["base_color_bake"].shape, (128, 128, 4))
        self.assertIsNotNone(d_tut["metallic_bake"])
        self.assertEqual(d_tut["metallic_bake"].shape, (128, 128))
        self.assertGreater(float(d_tut["coat_weight"]), 0.9)
        self.assertEqual(len(d_tut["resource_files"]), 3)

        if os.path.exists(noise_mdl):
            d_noise = N.mdl_distill_material(noise_mdl, "", {}, 1.0, 128, "transmissive_pbr")
            self.assertTrue(d_noise["ok"])
            self.assertIsNotNone(d_noise["base_color_bake"])
            self.assertGreater(float(d_noise["base_color_bake"][:, :, :3].std()), 1.0)

    def test_02_custom_mdl_stage_end_to_end_opengl_render(self):
        tut_mdl = os.path.join(SDK_EXAMPLES, "nvidia", "sdk_examples", "tutorials_distilling.mdl").replace("\\", "/")
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)

        mesh = UsdGeom.Mesh.Define(st, "/World/DistilledPlane")
        mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        st_api = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st_api.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

        mat = UsdShade.Material.Define(st, "/World/Looks/CustomTut")
        sh = UsdShade.Shader.Define(st, "/World/Looks/CustomTut/Shader")
        sh.SetSourceAsset(Sdf.AssetPath(tut_mdl), "mdl")
        sh.SetSourceAssetSubIdentifier("example_distilling1", "mdl")
        sh.CreateInput("tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.95, 0.35, 0.15))
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        dl = UsdLux.DistantLight.Define(st, "/World/KeyLight")
        dl.CreateIntensityAttr(4.0)

        self._vp.makeCurrent()
        self._vp.set_stage(st)
        self._vp.set_render_engine("OpenGL")
        self._vp.camera.target = Gf.Vec3d(0, 0, 0)
        self._vp.camera.distance = 2.4
        self._vp.camera.yaw = 0.0
        self._vp.camera.pitch = 0.0
        self._vp.repaint()
        self._app.processEvents()

        r = self._vp.renderer
        self.assertEqual(len(r.batches), 1)
        b = r.batches[0]
        self.assertIsNotNone(b.material_ir)
        self.assertTrue(str(b.material_ir.shader_model).startswith("mdl_distilled_"))
        self.assertIsNotNone(b.material_ir.mdl_compiled_handle)
        self.assertTrue(b.diffuse_tex_path and os.path.exists(b.diffuse_tex_path))
        self.assertTrue(b.metallic_tex_path and os.path.exists(b.metallic_tex_path))
        self.assertGreater(float(b.coat_weight), 0.9)

        # Readback rendered OpenGL image to confirm distilled procedural baked maps rendered cleanly
        qimg = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
        ptr = qimg.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=qimg.height() * qimg.bytesPerLine()).reshape(
            qimg.height(), qimg.bytesPerLine()
        )[:, : qimg.width() * 3].reshape(qimg.height(), qimg.width(), 3).astype(np.float32) / 255.0
        self.assertFalse(np.isnan(arr).any())
        self.assertGreater(float(arr.max()), 0.1)
        self.assertGreater(float(arr.std()), 0.02)

    def test_03_davinci_mdl_sdk_glass_and_emission_gate(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller
        MdlSdkDistiller.ensure_initialized()

        hg_mdl = os.path.join(ROOT, "assets", "Davinci", "Hourglass", "pub", "material", "M_Glass.mdl")
        if os.path.exists(hg_mdl):
            d_glass = N.mdl_distill_material(
                hg_mdl, "M_Glass", {"glass_color": (0.85, 0.95, 1.0), "glass_ior": 1.52}, 0.01, 64, "transmissive_pbr"
            )
            self.assertTrue(d_glass["ok"])
            self.assertGreater(float(d_glass["ior"]), 1.45)

        bk_mdl = os.path.join(ROOT, "assets", "Davinci", "BookOpen", "pub", "material", "BookOpen.mdl")
        if os.path.exists(bk_mdl):
            d_book = N.mdl_distill_material(
                bk_mdl, "BookOpen", {"enable_emission": False, "emissive_intensity": 250.0}, 0.01, 64, "transmissive_pbr"
            )
            self.assertTrue(d_book["ok"])
            self.assertLess(float(d_book["emission_weight"]), 0.01)


if __name__ == "__main__":
    unittest.main()
