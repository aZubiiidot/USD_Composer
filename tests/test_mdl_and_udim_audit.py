"""MDL-7 End-to-End Regression & Parity Audit Suite: PropertyStack UDIMs, metersPerUnit, Seam-Free OpenGL/OptiX, Native MDL SDK & 4-Asset Davinci E2E."""

import os
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SDK_EXAMPLES = os.path.join(
    ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl"
)


class TestMdlAndUdimAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        cls._app = QApplication.instance() or QApplication([])
        cls._vp = GLViewportWidget()
        cls._vp.resize(256, 256)
        cls._vp.show()
        cls._app.processEvents()
        cls._vp.makeCurrent()
        cls._renderer = cls._vp.renderer
        assert cls._renderer is not None

    @classmethod
    def tearDownClass(cls):
        try:
            cls._vp.makeCurrent()
            if hasattr(cls._vp, "pathtracer") and cls._vp.pathtracer:
                cls._vp.pathtracer.cleanup()
            if cls._renderer:
                cls._renderer.cleanup()
        except Exception:
            pass
        cls._vp.close()

    def test_01_davinci_property_stack_udim_gates_and_meters_per_unit(self):
        from usd_composer.renderer.material_compiler import MaterialCompiler

        expected = {
            "BookOpen": {"mpu": 0.01, "min_udim_tiles": 10, "tile_id": 1011, "flip_v": True},
            "CandleD": {"mpu": 0.01, "min_udim_tiles": 6, "tile_id": 1006, "flip_v": True},
            "Globe": {"mpu": 0.01, "min_udim_tiles": 8, "tile_id": 1008, "flip_v": True},
            "Hourglass": {"mpu": 0.01, "min_udim_tiles": 0, "tile_id": None, "flip_v": None},
        }
        r = self._renderer
        for name, spec in expected.items():
            usd_path = os.path.join(ROOT, "assets", "Davinci", name, f"{name}.usd")
            if not os.path.exists(usd_path):
                continue
            stage = Usd.Stage.Open(usd_path)
            r.rebuild_from_stage(stage)
            self.assertAlmostEqual(float(r.stage_meters_per_unit), spec["mpu"], places=5, msg=name)

            render_batches = [b for b in r.batches if b.purpose in ("default", "render")]
            self.assertGreater(len(render_batches), 0, f"{name}: no render batches")

            # Verify boolean emission gate prevents leaky emissive_intensity on BookOpen & CandleD
            if name in ("BookOpen", "CandleD"):
                for b in render_batches:
                    self.assertLessEqual(float(getattr(b, "emission_weight", 0.0)), 1e-4, f"{name} emission gate leak on {b.prim_path}")

            if spec["min_udim_tiles"] > 0:
                max_tiles = max(
                    (len(tdict) for b in render_batches for tdict in (getattr(b, "udim_tiles", {}) or {}).values()),
                    default=0,
                )
                self.assertGreaterEqual(max_tiles, spec["min_udim_tiles"], f"{name}: resolved tiles={max_tiles}")
                all_ids = {
                    int(tid)
                    for b in render_batches
                    for tdict in (getattr(b, "udim_tiles", {}) or {}).values()
                    for tid in tdict.keys()
                }
                self.assertIn(spec["tile_id"], all_ids, f"{name}: missing tile {spec['tile_id']}")
                if spec["flip_v"]:
                    self.assertTrue(any(bool(getattr(b, "flip_tangent_v", False)) for b in render_batches), f"{name}: expected flip_tangent_v=True")

            if name == "Hourglass":
                glass_irs = [
                    b.material_ir for b in render_batches
                    if b.material_ir is not None and float(b.material_ir.transmission) > 0.5
                ]
                self.assertGreater(len(glass_irs), 0, "Hourglass M_Glass missing transmission")
                # Check Beer-Lambert physical parameter extraction: OmniGlass depth=0.001 m stored on IR alongside stage mpu=0.01
                self.assertTrue(any(0.0 < float(ir.transmission_depth) <= 0.005 for ir in glass_irs))

    def test_02_udim_2x2_seam_free_opengl_and_optix(self):
        from usd_composer.renderer.geometry import RenderPrimBatch
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine
        from usd_composer.renderer.pathtracer import GPUPathTracer, FlatBVHBuilder
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        self._vp.makeCurrent()
        r = self._renderer
        with tempfile.TemporaryDirectory() as tmp:
            cols_rgb = {
                1001: (230, 30, 30),   # Red (bottom-left u:[0,1], v:[0,1])
                1002: (30, 230, 30),   # Green (bottom-right u:[1,2], v:[0,1])
                1011: (30, 30, 230),   # Blue (top-left u:[0,1], v:[1,2])
                1012: (230, 220, 30),  # Yellow (top-right u:[1,2], v:[1,2])
            }
            tile_map = {}
            for tid, c in cols_rgb.items():
                p = os.path.join(tmp, f"quad.{tid}.png")
                img = np.zeros((64, 64, 4), dtype=np.uint8)
                img[:, :, 0], img[:, :, 1], img[:, :, 2], img[:, :, 3] = c[0], c[1], c[2], 255
                Image.fromarray(img, mode="RGBA").save(p)
                tile_map[tid] = p

            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/World/Udim2x2")
            mesh.CreatePointsAttr([(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            pv.Set([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])

            mat = UsdShade.Material.Define(st, "/World/Looks/Udim2x2Mat")
            sh = UsdShade.Shader.Define(st, "/World/Looks/Udim2x2Mat/Shader")
            sh.SetSourceAsset(Sdf.AssetPath("@OmniPBR.mdl@"), "mdl")
            sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
            sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.join(tmp, "quad.<UDIM>.png")))
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            dl = UsdLux.DistantLight.Define(st, "/World/KeyLight")
            dl.CreateIntensityAttr(3.0)

            self._vp.set_stage(st)
            self._vp.focus_selection()
            self._vp.camera.yaw = 0.0
            self._vp.camera.pitch = 0.0
            self._vp.camera.distance = 3.0
            self._vp.set_render_engine("OpenGL")
            self._vp.repaint()
            self._app.processEvents()

            qgl = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
            arr_gl = np.frombuffer(qgl.constBits(), np.uint8, count=qgl.height() * qgl.bytesPerLine()).reshape(qgl.height(), qgl.bytesPerLine())[:, : qgl.width() * 3].reshape(qgl.height(), qgl.width(), 3).astype(np.float32) / 255.0
            H, W = arr_gl.shape[:2]
            # Check center cross seams u=1.0 (col W//2) & v=1.0 (row H//2) are NOT crushed black (<0.05) due to fract()/dFdx mipmap seams
            seam_band = arr_gl[H // 2 - 2:H // 2 + 2, W // 2 - 2:W // 2 + 2, :].max(axis=2)
            self.assertGreater(float(seam_band.min()), 0.12, f"OpenGL UDIM seam dark band detected: min={seam_band.min()}")

            if is_optix_interop_available():
                self._vp.set_render_engine("RTX")
                self._vp.pathtracer.rtx_enable_restir = False
                for _ in range(4):
                    self._vp.repaint()
                    self._app.processEvents()
                qrtx = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
                arr_rtx = np.frombuffer(qrtx.constBits(), np.uint8, count=qrtx.height() * qrtx.bytesPerLine()).reshape(qrtx.height(), qrtx.bytesPerLine())[:, : qrtx.width() * 3].reshape(qrtx.height(), qrtx.width(), 3).astype(np.float32) / 255.0
                rtx_seam = arr_rtx[H // 2 - 2:H // 2 + 2, W // 2 - 2:W // 2 + 2, :].max(axis=2)
                self.assertGreater(float(rtx_seam.min()), 0.12, f"OptiX UDIM seam dark band detected: min={rtx_seam.min()}")
                self._vp.set_render_engine("OpenGL")

    def test_03_custom_mdl_dual_path_opengl_distiller_and_optix_ptx(self):
        from usd_composer.renderer import usd_composer_native as ox
        from usd_composer.renderer.mdl_parser import MdlSdkDistiller, inspect_mdl_shader_metadata
        from usd_composer.renderer.optix_interop import is_optix_interop_available

        if not getattr(ox, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")

        MdlSdkDistiller.ensure_initialized([SDK_EXAMPLES])
        tut_mdl = os.path.join(SDK_EXAMPLES, "nvidia", "sdk_examples", "tutorials_distilling.mdl").replace("\\", "/")

        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        mesh = UsdGeom.Mesh.Define(st, "/World/MdlSphereQuad")
        mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([(0, 0), (1, 0), (1, 1), (0, 1)])

        mat = UsdShade.Material.Define(st, "/World/Looks/CustomMdl")
        sh = UsdShade.Shader.Define(st, "/World/Looks/CustomMdl/Shader")
        sh.SetSourceAsset(Sdf.AssetPath(tut_mdl), "mdl")
        sh.SetSourceAssetSubIdentifier("example_distilling1", "mdl")
        sh.CreateInput("tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.25, 0.15))
        sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        dl = UsdLux.DistantLight.Define(st, "/World/Sun")
        dl.CreateIntensityAttr(3.5)

        # Verify Sdr-style Inspector metadata
        meta = inspect_mdl_shader_metadata(sh.GetPrim(), st)
        self.assertIsNotNone(meta)
        self.assertIn("CUDA PTX", meta["gpu_mode"])

        self._vp.set_stage(st)
        self._vp.focus_selection()
        self._vp.camera.yaw = 0.0
        self._vp.camera.pitch = 0.0
        self._vp.camera.distance = 2.6
        self._vp.set_render_engine("OpenGL")
        self._vp.repaint()
        self._app.processEvents()

        qgl = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
        arr_gl = np.frombuffer(qgl.constBits(), np.uint8, count=qgl.height() * qgl.bytesPerLine()).reshape(qgl.height(), qgl.bytesPerLine())[:, : qgl.width() * 3].reshape(qgl.height(), qgl.width(), 3).astype(np.float32) / 255.0
        self.assertFalse(np.isnan(arr_gl).any())
        self.assertGreater(float(arr_gl.mean()), 0.03)

        if is_optix_interop_available():
            self._vp.set_render_engine("RTX")
            self._vp.pathtracer.rtx_enable_restir = False
            for _ in range(4):
                self._vp.repaint()
                self._app.processEvents()
            qrtx = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
            arr_rtx = np.frombuffer(qrtx.constBits(), np.uint8, count=qrtx.height() * qrtx.bytesPerLine()).reshape(qrtx.height(), qrtx.bytesPerLine())[:, : qrtx.width() * 3].reshape(qrtx.height(), qrtx.width(), 3).astype(np.float32) / 255.0
            self.assertFalse(np.isnan(arr_rtx).any())
            self.assertGreater(float(arr_rtx.mean()), 0.02)
            # Confirm OptiX natively compiled and bound the MDL Direct Callable slot
            self.assertGreaterEqual(max(self._vp.pathtracer._optix_engine._mdl_handle_to_slot.values(), default=-1), 0)
            self._vp.set_render_engine("OpenGL")

    def test_04_globe_and_bookopen_shared_material_udims(self):
        davinci_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "assets", "Davinci"))
        globe_path = os.path.join(davinci_root, "Globe", "Globe.usd")
        book_path = os.path.join(davinci_root, "BookOpen", "BookOpen.usd")
        self.assertTrue(os.path.exists(globe_path), f"Missing {globe_path}")
        self.assertTrue(os.path.exists(book_path), f"Missing {book_path}")

        self._vp.makeCurrent()
        self._vp.set_render_engine("OpenGL")

        # 1. Globe: all 13 render meshes sharing M_Globe must preserve UDIM tiles
        st_globe = Usd.Stage.Open(globe_path)
        self._vp.set_stage(st_globe)
        globe_render = [b for b in self._renderer.batches if b.purpose in ("default", "render")]
        self.assertGreaterEqual(len(globe_render), 13)
        udim_batches = [b for b in globe_render if b.udim_tiles]
        self.assertEqual(
            len(udim_batches),
            len(globe_render),
            f"Expected all {len(globe_render)} Globe render meshes to have udim_tiles, got {len(udim_batches)}",
        )
        self._vp.focus_selection()
        self._vp.lighting_mode = "Default Lights"
        self._vp.repaint()
        self._app.processEvents()
        qgl = self._vp.grabFramebuffer().convertToFormat(self._vp.grabFramebuffer().Format.Format_RGB888)
        arr_gl = np.frombuffer(qgl.constBits(), np.uint8, count=qgl.height() * qgl.bytesPerLine()).reshape(
            qgl.height(), qgl.bytesPerLine()
        )[:, : qgl.width() * 3].reshape(qgl.height(), qgl.width(), 3).astype(np.float32)
        # Globe should not be crushed dark [12.8, 10.5, 9.2]
        self.assertGreater(float(arr_gl.max()), 80.0, f"Globe OpenGL render appears crushed dark: max={arr_gl.max()}")

        # 2. BookOpen: details_geo & blockPages_geo sharing materials must preserve UDIM tiles
        st_book = Usd.Stage.Open(book_path)
        self._vp.set_stage(st_book)
        book_render = {os.path.basename(b.prim_path): b for b in self._renderer.batches if b.purpose in ("default", "render")}
        for mesh_name in ("details_geo", "blockPages_geo"):
            matching = [b for k, b in book_render.items() if mesh_name in k]
            self.assertGreater(len(matching), 0, f"Missing {mesh_name} in BookOpen")
            self.assertTrue(any(bool(b.udim_tiles) for b in matching), f"{mesh_name} missing udim_tiles")

    def test_05_lowercase_udim_and_scene_index_clone_fields(self):
        from usd_composer.renderer.prim_extractors import MaterialResolver
        from usd_composer.renderer.scene_index import clone_batch_as_instance_group
        from usd_composer.renderer.geometry import RenderPrimBatch

        with tempfile.TemporaryDirectory() as tmp:
            for tid in (1001, 1002):
                p = os.path.join(tmp, f"lc_{tid}.png")
                img = np.full((16, 16, 4), 200, dtype=np.uint8)
                Image.fromarray(img, mode="RGBA").save(p)
            mr = MaterialResolver()
            primary, tiles = mr.resolve_udim_tiles(None, os.path.join(tmp, "lc_<udim>.png"))
            self.assertTrue(os.path.exists(primary))
            self.assertEqual(sorted(tiles.keys()), [1001, 1002])

            tmpl = RenderPrimBatch(
                prim_path="/World/Proto",
                transform_matrix=np.eye(4, dtype=np.float32),
                world_bbox_min=np.zeros(3, dtype=np.float32),
                world_bbox_max=np.ones(3, dtype=np.float32),
                local_bbox_min=np.zeros(3, dtype=np.float32),
                local_bbox_max=np.ones(3, dtype=np.float32),
                vertices=np.zeros((3, 3), dtype=np.float32),
                smooth_normals=np.zeros((3, 3), dtype=np.float32),
                flat_normals=np.zeros((3, 3), dtype=np.float32),
                uvs=np.zeros((3, 2), dtype=np.float32),
                tangents=np.zeros((3, 3), dtype=np.float32),
                colors=np.ones((3, 3), dtype=np.float32),
                wire_vertices=np.zeros((3, 3), dtype=np.float32),
                base_color=(0.5, 0.5, 0.5),
                roughness=0.5,
                metallic=0.0,
                udim_tiles=tiles,
                enable_orm_texture=True,
                orm_tex_path="orm_test.png",
                uv_translate=(0.25, 0.5),
                uv_rotate=15.0,
                uv_scale=(2.0, 3.0),
                flip_tangent_u=True,
                flip_tangent_v=True,
            )
            mats = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0)
            cloned = clone_batch_as_instance_group(tmpl, "/World/Inst", mats, "default")
            self.assertEqual(cloned.udim_tiles, tiles)
            self.assertTrue(cloned.enable_orm_texture)
            self.assertEqual(cloned.orm_tex_path, "orm_test.png")
            self.assertEqual(cloned.uv_translate, (0.25, 0.5))
            self.assertEqual(cloned.uv_rotate, 15.0)
            self.assertEqual(cloned.uv_scale, (2.0, 3.0))
            self.assertTrue(cloned.flip_tangent_u)
            self.assertTrue(cloned.flip_tangent_v)

    def test_06_opengl_subdiv_default_zero(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        fresh_r = UsdStageGLRenderer()
        self.assertEqual(fresh_r.subdiv_level, 0)

        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        mesh = UsdGeom.Mesh.Define(st, "/World/SubdivQuad")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.catmullClark)
        mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        self._vp.set_render_engine("OpenGL")
        self._vp.set_stage(st)
        batches = [b for b in self._renderer.batches if b.prim_path == "/World/SubdivQuad"]
        self.assertEqual(len(batches), 1)
        # Unsubdivided quad = 1 face (6 triangulated vertices), whereas level 2 would be 16 faces (96 verts)
        self.assertEqual(batches[0].face_count, 1, f"Expected unsubdivided 1 face in OpenGL, got {batches[0].face_count}")
        self.assertEqual(len(batches[0].vertices), 6)

        # Even if Auto (-1) is selected in OpenGL mode, it must stay at 0
        self._renderer.subdiv_level = -1
        self._renderer.auto_subdiv_active = False
        self._renderer.rebuild_from_stage(st)
        batches_auto = [b for b in self._renderer.batches if b.prim_path == "/World/SubdivQuad"]
        self.assertEqual(batches_auto[0].face_count, 1)


if __name__ == "__main__":
    unittest.main()
