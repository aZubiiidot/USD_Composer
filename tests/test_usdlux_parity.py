"""Minifazis 1 Verification: Official OpenUSD UsdLux Parity (Authoring + Extractor + OpenGL + OptiX)."""

import os
import shutil
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.nodes import discover_nodes
from usd_composer.nodes.base import NodeRegistry
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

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


def _create_quad(stage: Usd.Stage, path: str, p0, p1, p2, p3):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p0), Gf.Vec3f(*p1), Gf.Vec3f(*p2), Gf.Vec3f(*p3)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def _define_preview_mat(stage: Usd.Stage, path: str, diffuse=(0.75, 0.75, 0.75), roughness=0.45, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _write_test_hdr_latlong(path: str):
    """Writes a synthetic 64x32 float/PNG panoramic map with bright localized hotspot."""
    arr = np.full((32, 64, 3), 25, dtype=np.uint8)
    arr[12:20, 28:36, :] = [255, 220, 160]
    Image.fromarray(arr, mode="RGB").save(path)


def _write_test_ies(path: str):
    """Writes a minimal valid LM-63 IES file with tight 0..20 deg beam and 0 intensity >= 30 deg."""
    content = (
        "IESNA:LM-63-2002\n"
        "[MANUFAC] Test Narrow Beam\n"
        "TILT=NONE\n"
        "1 1000 1.0 5 1 1 2 0.1 0.1 0.1\n"
        "1.0 1.0 100.0\n"
        "0 10 20 35 90\n"
        "0\n"
        "1000 800 300 0 0\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


class TestUsdLuxParity(unittest.TestCase):
    def _configure_vp(self, vp: GLViewportWidget, stage: Usd.Stage, engine: str = "OpenGL", rtx_samples: int = 8):
        vp.set_stage(stage)
        vp.makeCurrent()
        vp.renderer.lighting_mode = "Scene Lights"
        vp.renderer.quality_preset = "High"
        vp.renderer.enable_ssr = False
        vp.renderer.enable_ssgi = False
        vp.renderer.enable_ao = False
        vp.renderer.enable_aa = False
        vp.renderer.show_meshes = True
        vp.renderer.show_lights = False
        vp.renderer.show_dome_background = False
        if engine == "RTX":
            vp.set_render_engine("RTX")
            for _ in range(rtx_samples):
                vp.repaint()
                _get_app().processEvents()
        else:
            vp.set_render_engine("OpenGL")
            vp.repaint()
            _get_app().processEvents()
        err = GL.glGetError()
        self.assertEqual(err, GL.GL_NO_ERROR, f"Unexpected GL error in {engine}: 0x{err:X}")
        return _read_fbo_rgb(vp)

    def test_01_all_7_usdlux_nodes_authoring_and_fast_sync(self):
        """Verify all 7 UsdLux node types author proper inputs:* attributes and fast-sync preserves area scale."""
        _get_app()
        discover_nodes()
        graph = NodeGraph()
        ev = Evaluator(graph)

        specs = [
            ("domelight", UsdLux.DomeLight, "/World/lights/domelight1"),
            ("distantlight", UsdLux.DistantLight, "/World/lights/distantlight1"),
            ("spherelight", UsdLux.SphereLight, "/World/lights/spherelight1"),
            ("rectlight", UsdLux.RectLight, "/World/lights/rectlight1"),
            ("disklight", UsdLux.DiskLight, "/World/lights/disklight1"),
            ("cylinderlight", UsdLux.CylinderLight, "/World/lights/cylinderlight1"),
            ("portallight", UsdLux.PortalLight, "/World/lights/portallight1"),
        ]
        for ntype, schema, ppath in specs:
            node = NodeRegistry.create(ntype, name=f"{ntype}1")
            self.assertIsNotNone(node)
            if ntype == "rectlight":
                node.set_param_value("width", 2.0)
                node.set_param_value("height", 3.0)
                node.set_param_value("cone_angle", 40.0)
                node.set_param_value("cone_softness", 0.25)
                node.set_param_value("shaping_focus", 2.0)
                node.set_param_value("shadow_enable", False)
                node.set_param_value("shadow_color", (0.2, 0.1, 0.0))
                node.set_param_value("diffuse", 0.8)
                node.set_param_value("specular", 0.5)
                node.set_param_value("enable_color_temperature", True)
                node.set_param_value("color_temperature", 3500.0)
            elif ntype == "spherelight":
                node.set_param_value("treat_as_point", True)
            elif ntype == "cylinderlight":
                node.set_param_value("treat_as_line", True)
            elif ntype == "domelight":
                node.set_param_value("enable_color_temperature", True)
                node.set_param_value("color_temperature", 4500.0)

            graph.add_node(node)
            stage = ev.evaluate_to_node(node.id)
            prim = stage.GetPrimAtPath(ppath)
            self.assertTrue(prim.IsValid(), ppath)
            self.assertTrue(prim.IsA(schema), f"{ppath} not {schema.__name__}")

            if ntype == "rectlight":
                self.assertAlmostEqual(float(prim.GetAttribute("inputs:diffuse").Get()), 0.8, places=5)
                self.assertAlmostEqual(float(prim.GetAttribute("inputs:specular").Get()), 0.5, places=5)
                self.assertTrue(prim.GetAttribute("inputs:enableColorTemperature").Get())
                self.assertAlmostEqual(float(prim.GetAttribute("inputs:colorTemperature").Get()), 3500.0, places=3)
                self.assertAlmostEqual(float(prim.GetAttribute("inputs:shaping:cone:angle").Get()), 40.0, places=4)
                self.assertAlmostEqual(float(prim.GetAttribute("inputs:shaping:focus").Get()), 2.0, places=4)
                self.assertFalse(bool(prim.GetAttribute("inputs:shadow:enable").Get()))
            elif ntype == "spherelight":
                self.assertTrue(bool(UsdLux.SphereLight(prim).GetTreatAsPointAttr().Get()))
            elif ntype == "cylinderlight":
                self.assertTrue(bool(UsdLux.CylinderLight(prim).GetTreatAsLineAttr().Get()))

        # Interactive fast-sync must preserve raw_area_scale on non-normalized RectLight
        vp = GLViewportWidget()
        vp.resize(128, 128)
        vp.show()
        try:
            rect_node = [n for n in graph.nodes.values() if n.node_type == "rectlight"][0]
            st_rect = ev.evaluate_to_node(rect_node.id)
            vp.set_stage(st_rect)
            sl = vp.renderer.scene_lights[0]
            self.assertAlmostEqual(sl.raw_area_scale, 6.0, places=3)  # 2 * 3 = 6
            rect_node.apply_interactive_viewport_sync("intensity", 10.0, [vp], [])
            self.assertAlmostEqual(sl.intensity, 60.0, places=3)
        finally:
            vp.close()
            vp.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            _get_app().processEvents()

    def test_02_extractor_legacy_visibility_portal_dome_scale_and_mpu(self):
        """Test legacy unprefixed attrs, visibility pruning, PortalLight exclusion, >8 lights w/ Dome peaks, scale, normalize & mpu."""
        _get_app()
        with tempfile.TemporaryDirectory() as tmpdir:
            hdr_path = os.path.join(tmpdir, "env.png")
            _write_test_hdr_latlong(hdr_path)

            # A. Legacy unprefixed + invisible parent + PortalLight + 12 lights + Dome peaks
            usda_path = os.path.join(tmpdir, "legacy_lights.usda")
            with open(usda_path, "w", encoding="utf-8") as f:
                f.write(
                    '#usda 1.0\n(\n    upAxis = "Y"\n    metersPerUnit = 1.0\n)\n'
                    'def Xform "World" {\n'
                    '    def Xform "Rig" (prepend apiSchemas = ["ShapingAPI"]) {\n'
                    '        double3 xformOp:translate = (0, 0, 0)\n'
                    '        float3 xformOp:rotateXYZ = (0, 90, 0)\n'
                    '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]\n'
                    f'        def DomeLight "EnvDome" {{\n'
                    f'            asset inputs:texture:file = @{hdr_path.replace(chr(92), "/")}@\n'
                    '            float inputs:intensity = 1.0\n'
                    '            bool inputs:enableColorTemperature = true\n'
                    '            float inputs:colorTemperature = 3000.0\n'
                    '        }\n'
                    '    }\n'
                    '    def Xform "HiddenGroup" {\n'
                    '        token visibility = "invisible"\n'
                    '        def SphereLight "HiddenLight" {\n'
                    '            float inputs:intensity = 50.0\n'
                    '        }\n'
                    '    }\n'
                    '    def PortalLight "WindowPortal" {\n'
                    '        float inputs:width = 2.0\n'
                    '        float inputs:height = 2.0\n'
                    '    }\n'
                    '    def SphereLight "LegacySphere" {\n'
                    '        float radius = 0.8\n'
                    '        float intensity = 2.0\n'
                    '        color3f color = (0.5, 1.0, 0.25)\n'
                    '        bool shadow:enable = false\n'
                    '        float shaping:cone:angle = 35.0\n'
                    '    }\n'
                    '}\n'
                )
            st = Usd.Stage.Open(usda_path)
            for idx in range(12):
                sp = UsdLux.SphereLight.Define(st, f"/World/Extra_{idx}")
                sp.CreateRadiusAttr().Set(0.25)
                sp.CreateIntensityAttr().Set(3.0)

            vp = GLViewportWidget()
            vp.resize(128, 128)
            vp.show()
            try:
                vp.set_stage(st)
                # PortalLight & HiddenLight must NOT be in scene_lights; LegacySphere + 12 Extra = 13
                paths = [sl.prim_path for sl in vp.renderer.scene_lights]
                self.assertNotIn("/World/HiddenGroup/HiddenLight", paths)
                self.assertNotIn("/World/WindowPortal", paths)
                self.assertIn("/World/LegacySphere", paths)
                self.assertEqual(len(vp.renderer.scene_lights), 13)

                # refresh_lights_from_stage must ALSO filter invisible prims
                vp.renderer.refresh_lights_from_stage(st)
                paths_ref = [sl.prim_path for sl in vp.renderer.scene_lights]
                self.assertNotIn("/World/HiddenGroup/HiddenLight", paths_ref)
                self.assertNotIn("/World/WindowPortal", paths_ref)

                # Legacy unprefixed attributes read properly
                leg = [sl for sl in vp.renderer.scene_lights if sl.prim_path == "/World/LegacySphere"][0]
                self.assertAlmostEqual(leg.radius, 0.8, places=4)
                self.assertAlmostEqual(leg.size[0], 0.8, places=4)
                self.assertAlmostEqual(leg.cone_angle, 35.0, places=3)
                self.assertFalse(leg.cast_shadows)
                self.assertAlmostEqual(leg.color[0], 0.5, places=3)
                self.assertAlmostEqual(leg.color[1], 1.0, places=3)

                # DomeLight inherited parent rotation (0, 90, 0) & warm 3000K colorTemperature
                self.assertGreater(vp.renderer.dome_color[0], vp.renderer.dome_color[2] * 1.4)
                self.assertLess(abs(float(vp.renderer.dome_rotation_euler[1]) - 90.0), 1.0)

                # _get_effective_lights must NOT truncate to 8 when Dome peaks exist!
                eff, has_a, dome_a, _ = vp.renderer._get_effective_lights()
                self.assertTrue(has_a and dome_a)
                self.assertGreaterEqual(len(eff), 13)

                # B. PortalLight-only scene must have has_authored_lights == False
                p_only = Usd.Stage.CreateInMemory()
                UsdLux.PortalLight.Define(p_only, "/World/OnlyPortal")
                vp.set_stage(p_only)
                self.assertEqual(len(vp.renderer.scene_lights), 0)
                self.assertFalse(vp.renderer.has_authored_lights)

                # C. World Transform Scale + normalize + metersPerUnit
                sc_stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(sc_stage, 0.01)
                r1 = UsdLux.RectLight.Define(sc_stage, "/World/R_Unnorm")
                r1.CreateWidthAttr().Set(10.0)
                r1.CreateHeightAttr().Set(20.0)
                r1.CreateIntensityAttr().Set(2.0)
                UsdGeom.XformCommonAPI(r1).SetScale(Gf.Vec3f(2.0, 3.0, 1.0))  # world 20 x 60 = 1200

                r2 = UsdLux.RectLight.Define(sc_stage, "/World/R_Norm")
                r2.CreateWidthAttr().Set(10.0)
                r2.CreateHeightAttr().Set(20.0)
                r2.CreateIntensityAttr().Set(2.0)
                r2.CreateNormalizeAttr().Set(True)

                vp.set_stage(sc_stage)
                by_p = {sl.prim_path: sl for sl in vp.renderer.scene_lights}
                self.assertAlmostEqual(by_p["/World/R_Unnorm"].size[0], 20.0, places=3)
                self.assertAlmostEqual(by_p["/World/R_Unnorm"].size[1], 60.0, places=3)
                self.assertAlmostEqual(by_p["/World/R_Unnorm"].intensity, 2.0 * 1200.0, places=1)
                # Normalize in cm (mpu=0.01) scales power intensity by 1/(0.01^2) = 10000
                self.assertAlmostEqual(by_p["/World/R_Norm"].intensity, 2.0 * 10000.0, places=1)
            finally:
                vp.close()
                vp.deleteLater()

    def test_03_opengl_optix_photometric_shaping_shadow_and_channel_parity(self):
        """GPU test verifying Sphere/Disk/Cylinder geometry, ShapingAPI, ShadowAPI, diffuse/specular, normalize & mpu across OpenGL and OptiX."""
        app = _get_app()
        has_optix = is_optix_interop_available()
        vp = GLViewportWidget()
        vp.resize(256, 256)
        vp.show()
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 8.0
        vp.camera.yaw = 0.0
        vp.camera.pitch = 78.0

        def _base_floor_stage(mpu: float = 1.0, roughness: float = 0.5):
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, mpu)
            s = 1.0 / mpu
            fl = _create_quad(st, "/World/Floor", (-6 * s, 0, 6 * s), (6 * s, 0, 6 * s), (6 * s, 0, -6 * s), (-6 * s, 0, -6 * s))
            mat = _define_preview_mat(st, "/World/FloorMat", diffuse=(0.75, 0.75, 0.75), roughness=roughness)
            UsdShade.MaterialBindingAPI.Apply(fl.GetPrim()).Bind(mat)
            return st

        try:
            # 1. DiskLight / RectLight / SphereLight normalize & metersPerUnit parity (GL High vs OptiX RTX)
            for lkind in ("rect", "disk", "sphere"):
                for is_norm in (False, True):
                    st_m = _base_floor_stage(mpu=1.0)
                    if lkind == "rect":
                        lt = UsdLux.RectLight.Define(st_m, "/World/L")
                        lt.CreateWidthAttr().Set(1.5)
                        lt.CreateHeightAttr().Set(1.5)
                    elif lkind == "disk":
                        lt = UsdLux.DiskLight.Define(st_m, "/World/L")
                        lt.CreateRadiusAttr().Set(0.75)
                    else:
                        lt = UsdLux.SphereLight.Define(st_m, "/World/L")
                        lt.CreateRadiusAttr().Set(0.5)
                    lt.CreateIntensityAttr().Set(6.0)
                    if is_norm:
                        lt.CreateNormalizeAttr().Set(True)
                    xf = UsdGeom.XformCommonAPI(lt)
                    xf.SetTranslate(Gf.Vec3d(0.0, 3.0, 0.0))
                    xf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

                    gl_m = self._configure_vp(vp, st_m, "OpenGL")
                    center_gl_m = float(gl_m[96:160, 96:160].mean())
                    self.assertGreater(center_gl_m, 0.05)

                    # Equivalent physical stage in centimeters (mpu=0.01) must match meter stage brightness
                    st_cm = _base_floor_stage(mpu=0.01)
                    if lkind == "rect":
                        lt2 = UsdLux.RectLight.Define(st_cm, "/World/L")
                        lt2.CreateWidthAttr().Set(150.0)
                        lt2.CreateHeightAttr().Set(150.0)
                    elif lkind == "disk":
                        lt2 = UsdLux.DiskLight.Define(st_cm, "/World/L")
                        lt2.CreateRadiusAttr().Set(75.0)
                    else:
                        lt2 = UsdLux.SphereLight.Define(st_cm, "/World/L")
                        lt2.CreateRadiusAttr().Set(50.0)
                    lt2.CreateIntensityAttr().Set(6.0)
                    if is_norm:
                        lt2.CreateNormalizeAttr().Set(True)
                    xf2 = UsdGeom.XformCommonAPI(lt2)
                    xf2.SetTranslate(Gf.Vec3d(0.0, 300.0, 0.0))
                    xf2.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

                    # Frame camera equivalently in cm scene
                    vp.camera.distance = 800.0
                    gl_cm = self._configure_vp(vp, st_cm, "OpenGL")
                    center_gl_cm = float(gl_cm[96:160, 96:160].mean())
                    self.assertAlmostEqual(center_gl_m, center_gl_cm, delta=0.06, msg=f"{lkind} norm={is_norm} mpu mismatch")

                    if has_optix:
                        vp.camera.distance = 8.0
                        rtx_m = self._configure_vp(vp, st_m, "RTX", rtx_samples=10)
                        center_rtx_m = float(rtx_m[96:160, 96:160].mean())
                        ratio = center_rtx_m / max(center_gl_m, 1e-4)
                        self.assertGreater(ratio, 0.65, f"{lkind} norm={is_norm} GL vs RTX too far: {center_gl_m} vs {center_rtx_m}")
                        self.assertLess(ratio, 1.55, f"{lkind} norm={is_norm} GL vs RTX too far: {center_gl_m} vs {center_rtx_m}")
                    vp.camera.distance = 8.0

            # 2. RectLight + ShapingAPI cone (previously broken in OptiX!) + IES profile
            with tempfile.TemporaryDirectory() as tmpdir:
                ies_p = os.path.join(tmpdir, "beam.ies")
                _write_test_ies(ies_p)

                st_spot = _base_floor_stage(mpu=1.0)
                rect_s = UsdLux.RectLight.Define(st_spot, "/World/SpotRect")
                rect_s.CreateWidthAttr().Set(0.5)
                rect_s.CreateHeightAttr().Set(0.5)
                rect_s.CreateIntensityAttr().Set(40.0)
                shaping = UsdLux.ShapingAPI.Apply(rect_s.GetPrim())
                shaping.CreateShapingConeAngleAttr().Set(20.0)
                shaping.CreateShapingConeSoftnessAttr().Set(0.1)
                shaping.CreateShapingFocusAttr().Set(3.0)
                xf = UsdGeom.XformCommonAPI(rect_s)
                xf.SetTranslate(Gf.Vec3d(0.0, 2.5, 0.0))
                xf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

                gl_spot = self._configure_vp(vp, st_spot, "OpenGL")
                self.assertGreater(float(gl_spot[115:140, 115:140].mean()), float(gl_spot[120:136, 15:35].mean()) * 4.0)
                if has_optix:
                    rtx_spot = self._configure_vp(vp, st_spot, "RTX", rtx_samples=10)
                    # Outer floor outside 20 deg cone must stay dark in OptiX too!
                    self.assertGreater(float(rtx_spot[115:140, 115:140].mean()), float(rtx_spot[120:136, 15:35].mean()) * 3.5)

                # IES Modulation test
                shaping.CreateShapingIesFileAttr().Set(Sdf.AssetPath(ies_p))
                shaping.CreateShapingConeAngleAttr().Set(180.0)
                gl_ies = self._configure_vp(vp, st_spot, "OpenGL")
                self.assertGreater(float(gl_ies[115:140, 115:140].mean()), float(gl_ies[120:136, 10:25].mean()) * 3.0)

            # 3. CylinderLight +X axis alignment & specular
            st_cyl = _base_floor_stage(mpu=1.0, roughness=0.35)
            cyl = UsdLux.CylinderLight.Define(st_cyl, "/World/Cyl")
            cyl.CreateRadiusAttr().Set(0.1)
            cyl.CreateLengthAttr().Set(6.0)
            cyl.CreateIntensityAttr().Set(1.0)
            UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0))
            vp.camera.distance = 14.0
            vp.camera.pitch = 85.0
            gl_cyl = self._configure_vp(vp, st_cyl, "OpenGL")
            # At equidistant offset from origin, points along +X tube axis are brighter than perpendicular Z points
            horiz_wing = float(gl_cyl[120:136, 55:85].mean())
            vert_wing = float(gl_cyl[55:85, 120:136].mean())
            self.assertGreater(horiz_wing, vert_wing * 1.25)
            if has_optix:
                rtx_cyl = self._configure_vp(vp, st_cyl, "RTX", rtx_samples=10)
                self.assertGreater(float(rtx_cyl[120:136, 55:85].mean()), float(rtx_cyl[55:85, 120:136].mean()) * 1.25)
            vp.camera.distance = 8.0
            vp.camera.pitch = 78.0

            # 4. ShadowAPI (shadow:enable=False & red shadow:color)
            st_sh = _base_floor_stage(mpu=1.0)
            blocker = UsdGeom.Cube.Define(st_sh, "/World/Blocker")
            blocker.CreateSizeAttr().Set(1.2)
            UsdGeom.XformCommonAPI(blocker).SetTranslate(Gf.Vec3d(0.0, 1.6, 1.5))
            sp_sh = UsdLux.SphereLight.Define(st_sh, "/World/SunPoint")
            sp_sh.CreateRadiusAttr().Set(0.05)
            sp_sh.CreateIntensityAttr().Set(40.0)
            sxf = UsdGeom.XformCommonAPI(sp_sh)
            sxf.SetTranslate(Gf.Vec3d(0.0, 4.0, 3.0))
            sxf.SetRotate(Gf.Vec3f(-53.0, 0.0, 0.0))  # aims -Z through blocker onto center of floor
            sh_api = UsdLux.ShadowAPI.Apply(sp_sh.GetPrim())
            sh_api.CreateShadowEnableAttr().Set(True)
            sh_api.CreateShadowColorAttr().Set(Gf.Vec3f(0.85, 0.0, 0.0))

            vp.renderer.enable_shadows = True
            gl_red_sh = self._configure_vp(vp, st_sh, "OpenGL")
            sh_api.CreateShadowEnableAttr().Set(False)
            gl_no_sh = self._configure_vp(vp, st_sh, "OpenGL")
            # Shadow falls near center of floor where G channel is suppressed while R stays high
            self.assertGreater(float(gl_no_sh[125:155, 110:146, 1].mean()), float(gl_red_sh[125:155, 110:146, 1].mean()) * 1.2)
            patch_gl = gl_red_sh[125:155, 110:146]
            self.assertGreater(float(patch_gl[:, :, 0].mean()), float(patch_gl[:, :, 2].mean()) * 1.3)

            if has_optix:
                sh_api.CreateShadowEnableAttr().Set(True)
                rtx_red_sh = self._configure_vp(vp, st_sh, "RTX", rtx_samples=8)
                sh_api.CreateShadowEnableAttr().Set(False)
                rtx_no_sh = self._configure_vp(vp, st_sh, "RTX", rtx_samples=8)
                self.assertGreater(float(rtx_no_sh[125:155, 110:146, 1].mean()), float(rtx_red_sh[125:155, 110:146, 1].mean()) * 1.2)
                patch_rtx = rtx_red_sh[125:155, 110:146]
                self.assertGreater(float(patch_rtx[:, :, 0].mean()), float(patch_rtx[:, :, 2].mean()) * 1.3)

            # 5. inputs:diffuse & inputs:specular channel multipliers
            st_ch = _base_floor_stage(mpu=1.0, roughness=0.2)
            sl_ch = UsdLux.SphereLight.Define(st_ch, "/World/ChLight")
            sl_ch.CreateRadiusAttr().Set(0.4)
            sl_ch.CreateIntensityAttr().Set(20.0)
            UsdGeom.XformCommonAPI(sl_ch).SetTranslate(Gf.Vec3d(0.0, 2.5, 0.0))

            sl_ch.GetPrim().CreateAttribute("inputs:diffuse", Sdf.ValueTypeNames.Float).Set(1.0)
            sl_ch.GetPrim().CreateAttribute("inputs:specular", Sdf.ValueTypeNames.Float).Set(0.0)
            gl_diff_only = self._configure_vp(vp, st_ch, "OpenGL")

            sl_ch.GetPrim().GetAttribute("inputs:diffuse").Set(0.0)
            sl_ch.GetPrim().GetAttribute("inputs:specular").Set(1.0)
            gl_spec_only = self._configure_vp(vp, st_ch, "OpenGL")
            self.assertGreater(float(gl_diff_only.mean()), float(gl_spec_only.mean()) * 1.5)
            self.assertGreater(float(gl_spec_only.max()), 0.05)

            if has_optix:
                rtx_spec_only = self._configure_vp(vp, st_ch, "RTX", rtx_samples=8)
                sl_ch.GetPrim().GetAttribute("inputs:diffuse").Set(1.0)
                sl_ch.GetPrim().GetAttribute("inputs:specular").Set(0.0)
                rtx_diff_only = self._configure_vp(vp, st_ch, "RTX", rtx_samples=8)
                self.assertGreater(float(rtx_diff_only.mean()), float(rtx_spec_only.mean()) * 1.5)
        finally:
            vp.renderer.enable_shadows = False
            vp.close()
            vp.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
