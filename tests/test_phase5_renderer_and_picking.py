import os
import tempfile
import unittest
import numpy as np
from OpenGL import GL
from PIL import Image
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf
from PySide6.QtCore import QRect, QPoint, Qt
from PySide6.QtWidgets import QApplication

from usd_composer.ui.viewport.hydra_viewport import HydraViewport


class TestPhase5RendererAndPicking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_shaders_compile_and_dome_active_texture_restored(self):
        vp = HydraViewport()
        vp.resize(320, 240)
        vp.show()
        self.app.processEvents()
        try:
            stage = Usd.Stage.CreateInMemory()
            cube = UsdGeom.Cube.Define(stage, "/World/Cube")
            cube.GetSizeAttr().Set(1.5)
            dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
            dome.CreateIntensityAttr(1.0)
            vp.set_stage(stage)
            vp.renderer.show_dome_background = True
            vp.renderer.enable_ao = True
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            vp.renderer.picking_shader.init_gl()
            vp.renderer.outline_shader.init_gl()
            self.assertTrue(vp.renderer.pbr_shader.is_valid)
            self.assertTrue(vp.renderer.ssao_shader.is_valid)
            self.assertTrue(vp.renderer.ssao_blur_shader.is_valid)
            self.assertTrue(vp.renderer.picking_shader.is_valid)
            self.assertTrue(vp.renderer.outline_shader.is_valid)
            active_tex = int(GL.glGetIntegerv(GL.GL_ACTIVE_TEXTURE))
            self.assertEqual(active_tex, int(GL.GL_TEXTURE0))
            vp.doneCurrent()
        finally:
            vp.close()

    def test_domelight_does_not_block_mesh_and_bbox_curve_only_picking(self):
        vp = HydraViewport()
        vp.resize(320, 240)
        vp.show()
        self.app.processEvents()
        try:
            stage = Usd.Stage.CreateInMemory()
            UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1.0)
            cube = UsdGeom.Cube.Define(stage, "/World/Cube")
            cube.GetSizeAttr().Set(1.4)
            vp.set_stage(stage)
            vp.camera.target = Gf.Vec3d(0, 0, 0)
            vp.camera.distance = 6.0
            vp.camera.yaw = 18.0
            vp.camera.pitch = 12.0
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()

            # 1. Center click must pick /World/Cube through the DomeLight interior
            vp._pick_primitive(QPoint(160, 120), Qt.NoModifier)
            self.assertEqual(vp.selected_prim_path, "/World/Cube")

            # 2. Corner click in empty space inside DomeLight sphere (away from wire lines) must NOT select DomeLight
            vp._pick_primitive(QPoint(18, 18), Qt.NoModifier)
            self.assertIsNone(vp.selected_prim_path)

            # 3. Invisible BBox corner marquee in Smooth Shaded mode must NOT select /World/Cube
            vp.renderer.show_bboxes = False
            vp._select_prims_in_box(QRect(12, 12, 22, 22), Qt.NoModifier, commit=False)
            self.assertEqual(len(vp.selected_prim_paths), 0)

            # 4. Marquee over center in Smooth Shaded selects /World/Cube without picking DomeLight
            vp._select_prims_in_box(QRect(150, 110, 20, 20), Qt.NoModifier, commit=False)
            self.assertIn("/World/Cube", vp.selected_prim_paths)
            self.assertNotIn("/World/DomeLight", vp.selected_prim_paths)

            # 5. In Bounding Box mode, interior empty quadrant marquee selects NOTHING (curves only!)
            vp._select_draw_mode("Bounding Box")
            vp._select_prims_in_box(QRect(138, 108, 4, 4), Qt.NoModifier, commit=False)
            self.assertEqual(len(vp.selected_prim_paths), 0)

            vp.doneCurrent()
        finally:
            vp.close()

    def test_selection_outline_in_rtx_preserves_samples_and_static_shadow_cache(self):
        vp = HydraViewport()
        vp.resize(200, 150)
        vp.show()
        self.app.processEvents()
        try:
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Cube.Define(stage, "/World/Cube").GetSizeAttr().Set(1.5)
            dl = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
            dl.CreateIntensityAttr(3.0)
            vp.set_stage(stage)
            vp.renderer.enable_shadows = True
            vp.renderer.lighting_mode = "Scene Lights"

            # Static Shadow Atlas Cache: 2 camera frames should reuse cache
            vp.makeCurrent()
            vp.paintGL()
            sig1 = vp.renderer._shadow_cache_sig
            self.assertIsNotNone(sig1)
            vp.camera.yaw += 15.0
            vp.paintGL()
            self.assertEqual(vp.renderer._shadow_cache_sig, sig1)

            # Selection Outline in RTX mode must NOT reset sample_count
            vp.set_render_engine("RTX")
            vp.paintGL()
            GL.glFinish()
            vp.paintGL()
            GL.glFinish()
            sc_before = vp.pathtracer.sample_count
            self.assertGreater(sc_before, 0)
            vp.set_selected_prim("/World/Cube")
            vp.paintGL()
            GL.glFinish()
            self.assertGreater(vp.pathtracer.sample_count, sc_before)
            self.assertGreater(vp.renderer._outline_mask_tex, 0)
            vp.doneCurrent()
        finally:
            vp.close()

    def test_proxy_excludes_subdiv_disp_and_materialx_world_scale_displacement(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_path = os.path.join(tmpdir, "disp.png")
            # Constant 0.5 heightmap -> with MaterialX midlevel=0.0 & scale=0.2 => world offset 0.1
            Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(tex_path)

            stage = Usd.Stage.CreateInMemory()
            mat = UsdShade.Material.Define(stage, "/World/Mat")
            ng = UsdShade.NodeGraph.Define(stage, "/World/Mat/NG")
            img_sh = UsdShade.Shader.Define(stage, "/World/Mat/NG/Img")
            img_sh.CreateIdAttr("ND_image_float")
            img_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
            rng_sh = UsdShade.Shader.Define(stage, "/World/Mat/NG/Range")
            rng_sh.CreateIdAttr("ND_range_float")
            rng_sh.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(img_sh.ConnectableAPI(), "out")
            rng_sh.CreateInput("inlow", Sdf.ValueTypeNames.Float).Set(0.0)
            rng_sh.CreateInput("inhigh", Sdf.ValueTypeNames.Float).Set(1.0)
            rng_sh.CreateInput("outlow", Sdf.ValueTypeNames.Float).Set(0.0)
            rng_sh.CreateInput("outhigh", Sdf.ValueTypeNames.Float).Set(0.5)
            ng_out = ng.CreateOutput("out", Sdf.ValueTypeNames.Float)
            ng_out.ConnectToSource(rng_sh.ConnectableAPI(), "out")

            disp_sh = UsdShade.Shader.Define(stage, "/World/Mat/Disp")
            disp_sh.CreateIdAttr("ND_displacement_float")
            disp_sh.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(ng_out)
            disp_sh.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.2)  # exact world disp = 0.5 * 0.2 = 0.1
            mat.CreateDisplacementOutput("mtlx").ConnectToSource(disp_sh.ConnectableAPI(), "out")

            # Two quads facing +Y: one default/render scaled 100x, one proxy unscaled
            def _make_quad(path, purpose_tok, scale_val):
                m = UsdGeom.Mesh.Define(stage, path)
                m.CreatePointsAttr([(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)])
                m.CreateFaceVertexCountsAttr([4])
                m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                m.CreateSubdivisionSchemeAttr("catmullClark")
                m.CreatePurposeAttr(purpose_tok)
                pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
                if abs(scale_val - 1.0) > 1e-6:
                    UsdGeom.XformCommonAPI(m).SetScale(Gf.Vec3f(scale_val, scale_val, scale_val))
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
                return m

            _make_quad("/World/RenderQuad100", "render", 100.0)
            _make_quad("/World/ProxyQuad", "proxy", 1.0)

            r = UsdStageGLRenderer()
            r.set_active_purposes({"default", "render", "proxy"})
            self.assertEqual(r.active_purposes, {"default", "render", "proxy"})
            r.render_engine = "RTX"
            r.auto_subdiv_active = True
            r.subdiv_level = 1
            r.enable_displacement = True
            r.rebuild_from_stage(stage)

            b_render = next(b for b in r.batches if b.prim_path == "/World/RenderQuad100")
            b_proxy = next(b for b in r.batches if b.prim_path == "/World/ProxyQuad")

            # Proxy must remain unsubdivided (1 face = 2 tris, 6 verts) and zero Y-displacement
            self.assertEqual(b_proxy.face_count, 1)
            self.assertEqual(len(b_proxy.vertices), 6)
            self.assertAlmostEqual(float(np.max(np.abs(b_proxy.vertices[:, 1]))), 0.0, places=5)

            # Scaled 100x Render quad must be subdivided (>1 face) and its WORLD Y displacement must be 0.1 (NOT 10.0!)
            self.assertGreater(b_render.face_count, 1)
            world_y = float(b_render.world_bbox_max[1])
            self.assertAlmostEqual(world_y, 0.1, places=3)


if __name__ == "__main__":
    unittest.main()
