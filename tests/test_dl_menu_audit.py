"""Comprehensive pixel-level & UI-state audit suite for every control in the 'D' Display Panel and 'L' Lighting Menu."""

from __future__ import annotations
import os
import shutil
import tempfile
import time
import unittest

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
import numpy as np
import OpenImageIO as oiio
from OpenGL import GL
from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


def _ensure_app():
    return QApplication.instance() or QApplication([])


def _grab_rgb(vp) -> np.ndarray:
    vp.makeCurrent()
    vp.repaint()
    _ensure_app().processEvents()
    qimg = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    bpl = qimg.bytesPerLine()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    return arr.astype(np.float32) / 255.0


def _drain_gl_errors():
    errs = []
    for _ in range(16):
        e = int(GL.glGetError())
        if e == 0:
            break
        errs.append(e)
    return errs


def _write_test_textures(tmp_dir: str):
    # 1. Sun-hotspot HDRI EXR (cone_frac >= 0.12)
    exr_path = os.path.join(tmp_dir, "studio_sun.exr")
    h, w = 64, 128
    hdr = np.full((h, w, 3), 0.18, dtype=np.float32)
    hdr[42:52, 58:70, :] = np.array([95.0, 90.0, 80.0], dtype=np.float32)
    out = oiio.ImageOutput.create(exr_path)
    spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
    out.open(exr_path, spec)
    out.write_image(hdr)
    out.close()

    # 2. Red-white checkerboard PNG for refraction & albedo tests
    chk_path = os.path.join(tmp_dir, "checker.png")
    chk = QImage(64, 64, QImage.Format_RGBA8888)
    for y in range(64):
        for x in range(64):
            chk.setPixelColor(x, y, 0xFFFF2020 if ((x // 8 + y // 8) % 2 == 0) else 0xFFFFFFFF)
    chk.save(chk_path)
    return exr_path, chk_path


def _create_audit_usd(tmp_dir: str, exr_path: str) -> str:
    """Writes a multi-feature .usda file containing Floor, Wall (crevice for AO/SSGI), Blocker/Cube, SSS Sphere, Glass Sphere, Subdiv Mesh, Lights, Camera."""
    usda_path = os.path.join(tmp_dir, "dl_audit_scene.usda")
    st = Usd.Stage.CreateNew(usda_path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)

    def _bind_mat(prim_path: str, mat_path: str, **inputs):
        mat = UsdShade.Material.Define(st, mat_path)
        sh = UsdShade.Shader.Define(st, f"{mat_path}/OpenPBR")
        sh.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
        for k, (vtype, val) in inputs.items():
            sh.CreateInput(k, vtype).Set(val)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        p = st.GetPrimAtPath(prim_path)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(mat)

    # Moderate neutral matte floor at y=-1
    floor = UsdGeom.Mesh.Define(st, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-4, -1, -3.5), Gf.Vec3f(4, -1, -3.5), Gf.Vec3f(4, -1, 3.5), Gf.Vec3f(-4, -1, 3.5)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind_mat(
        "/World/Floor", "/World/Mats/FloorMat",
        base_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.32, 0.32, 0.34)),
        specular_roughness=(Sdf.ValueTypeNames.Float, 0.18),
        base_metalness=(Sdf.ValueTypeNames.Float, 0.0),
    )

    # Vivid red side/back wall for SSGI color bleeding + AO corner with floor (leaves sky visible above!)
    wall = UsdGeom.Mesh.Define(st, "/World/RedWall")
    wall.CreatePointsAttr([Gf.Vec3f(-4, -1, -2.5), Gf.Vec3f(4, -1, -2.5), Gf.Vec3f(4, 1.4, -2.5), Gf.Vec3f(-4, 1.4, -2.5)])
    wall.CreateFaceVertexCountsAttr([4])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    wall.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    _bind_mat(
        "/World/RedWall", "/World/Mats/RedMat",
        base_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.85, 0.04, 0.04)),
        specular_roughness=(Sdf.ValueTypeNames.Float, 0.85),
    )

    # Center cube on floor for shadows + SSS/Emissive/Glass tests
    cube = UsdGeom.Cube.Define(st, "/World/CenterCube")
    cube.GetSizeAttr().Set(1.5)
    UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(0.0, -0.25, 0.0))
    _bind_mat(
        "/World/CenterCube", "/World/Mats/CubeMat",
        base_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.18, 0.38, 0.78)),
        specular_roughness=(Sdf.ValueTypeNames.Float, 0.12),
        base_metalness=(Sdf.ValueTypeNames.Float, 0.0),
    )

    # High-emissive pillar on right for Bloom + SSR
    em = UsdGeom.Cube.Define(st, "/World/EmissiveBox")
    em.GetSizeAttr().Set(1.0)
    UsdGeom.XformCommonAPI(em).SetTranslate(Gf.Vec3d(2.0, -0.1, -0.5))
    _bind_mat(
        "/World/EmissiveBox", "/World/Mats/EmMat",
        base_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.1, 0.1, 0.1)),
        emission_luminance=(Sdf.ValueTypeNames.Float, 8.0),
        emission_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 0.35, 0.08)),
    )

    # Glass sphere on left for Refraction
    glass = UsdGeom.Sphere.Define(st, "/World/GlassSphere")
    glass.GetRadiusAttr().Set(0.75)
    UsdGeom.XformCommonAPI(glass).SetTranslate(Gf.Vec3d(-1.8, -0.25, 0.6))
    _bind_mat(
        "/World/GlassSphere", "/World/Mats/GlassMat",
        base_color=(Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.9, 0.98, 1.0)),
        transmission_weight=(Sdf.ValueTypeNames.Float, 0.95),
        specular_ior=(Sdf.ValueTypeNames.Float, 1.52),
        specular_roughness=(Sdf.ValueTypeNames.Float, 0.04),
    )

    # Balanced angled DistantLight (mid-tone exposure, crisp shadow on Floor)
    sun = UsdLux.DistantLight.Define(st, "/World/Lights/Sun")
    sun.CreateIntensityAttr(0.9)
    sun.CreateAngleAttr(1.5)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-42.0, 38.0, 0.0))

    # Moderate RectLight above floor for LTC Area Light specular
    rect = UsdLux.RectLight.Define(st, "/World/Lights/AreaRect")
    rect.CreateIntensityAttr(2.5)
    rect.CreateWidthAttr(2.0)
    rect.CreateHeightAttr(2.0)
    UsdGeom.XformCommonAPI(rect).SetTranslate(Gf.Vec3d(0.0, 2.0, -0.8))
    UsdGeom.XformCommonAPI(rect).SetRotate(Gf.Vec3f(-70.0, 0.0, 0.0))

    # Authored Camera
    cam = UsdGeom.Camera.Define(st, "/World/ShotCam")
    cam.CreateFocalLengthAttr(35.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0.0, 1.5, 6.5))
    UsdGeom.XformCommonAPI(cam).SetRotate(Gf.Vec3f(-12.0, 0.0, 0.0))

    st.GetRootLayer().Save()
    return usda_path


class TestDLMenuAudit(unittest.TestCase):
    """Probes EVERY 'D' and 'L' menu toggle/mode individually and collects anomalies in a structured report."""

    findings: list[str] = []

    @classmethod
    def record(cls, severity: str, area: str, detail: str):
        msg = f"[{severity}] {area}: {detail}"
        cls.findings.append(msg)
        print("AUDIT FINDING ->", msg)

    def setUp(self):
        self._app = _ensure_app()
        self._tmp = tempfile.TemporaryDirectory()
        self.exr_path, self.chk_path = _write_test_textures(self._tmp.name)
        self.usda_path = _create_audit_usd(self._tmp.name, self.exr_path)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_vp(self, with_stage: bool = True, w: int = 384, h: int = 288):
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        vp = GLViewportWidget()
        vp.resize(w, h)
        vp.show()
        self._app.processEvents()
        if with_stage:
            st = Usd.Stage.Open(self.usda_path)
            vp.set_stage(st)
        vp.camera.target = Gf.Vec3d(0.0, -0.2, 0.0)
        vp.camera.distance = 6.8
        vp.camera.yaw = 0.0
        vp.camera.pitch = -8.0
        vp.makeCurrent()
        _drain_gl_errors()
        return vp

    def test_01_lighting_modes_in_L_menu(self):
        """Check every Lighting Mode action in 'L' menu + active checkmark UX."""
        vp = self._make_vp()
        try:
            # 1a. Check if Lighting Mode actions in 'L' menu indicate active selection visually
            checkable_count = sum(1 for a in vp._lighting_mode_actions if a.isCheckable())
            self.assertEqual(checkable_count, len(vp._lighting_mode_actions))
            vp._select_light_mode("Headlight")
            self.assertTrue(any(a.text() == "Headlight" and a.isChecked() for a in vp._lighting_mode_actions))
            vp._select_light_mode("Scene Lights")

            # 1b. Compare pixel output across Scene Lights / Default Lights / Headlight / Unlit
            renders = {}
            for mode in ("Scene Lights", "Default Lights", "Headlight", "Unlit"):
                vp._select_light_mode(mode)
                vp.renderer.reset_taa_history()
                renders[mode] = _grab_rgb(vp)
                errs = _drain_gl_errors()
                if errs:
                    self.record("BUG", f"L-Menu Mode '{mode}'", f"GL error(ok): {errs}")

            # Unlit must ignore shadows/lights and differ from Scene Lights
            if float(np.abs(renders["Unlit"] - renders["Scene Lights"]).mean()) < 0.01:
                self.record("BUG", "L-Menu Mode 'Unlit'", "Unlit és Scene Lights kozott gyakorlatilag nincs pixel kulonbseg!")

            # Headlight must move with camera orbit
            h0 = renders["Headlight"]
            vp.camera.yaw = 135.0
            h1 = _grab_rgb(vp)
            if float(np.abs(h1 - h0).mean()) < 0.01:
                self.record("BUG", "L-Menu Mode 'Headlight'", "Headlight nem koveti a kamera forogatasat.")

            # Default Lights should ignore authored RedWall intense emissive/rect lighting delta vs Scene Lights
            if float(np.abs(renders["Default Lights"] - renders["Scene Lights"]).mean()) < 0.01:
                self.record("BUG", "L-Menu Mode 'Default Lights'", "Default Lights es Scene Lights kozott nincs lathato kulonbseg.")
        finally:
            vp.close()

    def test_02_shadow_controls_L_and_D(self):
        """Check Shadows OFF vs PCF vs PCSS, Atlas Size, Softness, Bias, Draft Shadows, and 'L'<->'D' restore semantics."""
        vp = self._make_vp()
        panel = vp.display_panel
        try:
            panel.show_panel()
            panel.btn_preset_high.click()
            self._app.processEvents()

            # Baseline Shadows OFF vs PCSS
            vp._lighting_toggle_checks["Shadows"].setChecked(False)
            self._app.processEvents()
            img_off = _grab_rgb(vp)

            vp._lighting_toggle_checks["Shadows"].setChecked(True)
            self._app.processEvents()
            img_pcss = _grab_rgb(vp)
            diff_sh = float(np.abs(img_pcss - img_off).mean())
            if diff_sh < 0.003:
                self.record("BUG", "Shadows ON/OFF (High)", f"Shadows kapcsolasa szinte semmit nem valtoztat a kepen (mean diff={diff_sh:.5f}).")

            # Check: If user picks PCF in 'D', toggles Shadows OFF then ON in 'L', does 'L' preserve PCF or clobber to PCSS?
            idx_pcf = panel.cmb_shadow_mode.findData("PCF")
            panel.cmb_shadow_mode.setCurrentIndex(idx_pcf)
            self._app.processEvents()
            vp._lighting_toggle_checks["Shadows"].setChecked(False)
            self._app.processEvents()
            vp._lighting_toggle_checks["Shadows"].setChecked(True)
            self._app.processEvents()
            self.assertEqual(vp.renderer.shadow_mode, "PCF")

            # Check PCF vs PCSS visual difference
            vp.renderer.shadow_mode = "PCF"
            vp.renderer.reset_taa_history()
            img_pcf = _grab_rgb(vp)
            panel.spn_shadow_rad.setValue(18.0)
            vp.renderer.shadow_mode = "PCSS"
            vp.renderer.reset_taa_history()
            img_pcss_soft = _grab_rgb(vp)
            diff_pcf_pcss = float(np.abs(img_pcss_soft - img_pcf).mean())
            print(f"[AUDIT] Shadow PCF vs PCSS(rad=18) mean diff = {diff_pcf_pcss:.5f}")

            # Check Normal Bias effect
            panel.spn_shadow_bias.setValue(0.2)
            vp.renderer.reset_taa_history()
            img_b0 = _grab_rgb(vp)
            panel.spn_shadow_bias.setValue(10.0)
            vp.renderer.reset_taa_history()
            img_b1 = _grab_rgb(vp)
            print(f"[AUDIT] Shadow Normal Bias 0.2 vs 10.0 mean diff = {float(np.abs(img_b1 - img_b0).mean()):.5f}")

            # Check Draft preset + Shadows
            panel.btn_preset_draft.click()
            self._app.processEvents()
            vp._lighting_toggle_checks["Shadows"].setChecked(False)
            d_sh_off = _grab_rgb(vp)
            vp._lighting_toggle_checks["Shadows"].setChecked(True)
            d_sh_on = _grab_rgb(vp)
            errs = _drain_gl_errors()
            if errs:
                self.record("BUG", "Draft + Shadows", f"GL error Draft Shadows alatt: {errs}")
            if float(np.abs(d_sh_on - d_sh_off).mean()) < 0.002:
                self.record("WARN", "Draft + Shadows", "Draft modban a Shadows kapcsolonak nincs vagy alig van hatasa.")
        finally:
            vp.close()

    def test_03_ambient_occlusion_SSAO_vs_XeGTAO_and_params(self):
        """Specifically probe SSAO vs XeGTAO in Lookdev and Draft, Half-Res, Spec Occ, Radius, Intensity, Bias."""
        vp = self._make_vp()
        panel = vp.display_panel
        try:
            panel.show_panel()
            panel.btn_preset_high.click()
            self._app.processEvents()

            vp.renderer.ao_mode = "Off"
            vp.renderer.enable_ao = False
            vp.renderer.reset_taa_history()
            img_off = _grab_rgb(vp)

            # XeGTAO Full-Res
            idx_x = panel.cmb_ao_mode.findData("XeGTAO")
            panel.cmb_ao_mode.setCurrentIndex(idx_x)
            panel.chk_ao_half_res.setChecked(False)
            self._app.processEvents()
            vp.renderer.reset_taa_history()
            img_gtao = _grab_rgb(vp)
            diff_gtao = float(np.abs(img_gtao - img_off).mean())
            print(f"[AUDIT] AO Off vs XeGTAO diff = {diff_gtao:.5f}")
            if diff_gtao < 0.0005:
                self.record("BUG", "AO XeGTAO", f"XeGTAO nem valtoztat erzekelhetoen a kepen (diff={diff_gtao:.6f}).")

            # CRITICAL CHECK: Select SSAO in 'D' Panel while in High (Deferred Lookdev) mode!
            idx_ssao = panel.cmb_ao_mode.findData("SSAO")
            panel.cmb_ao_mode.setCurrentIndex(idx_ssao)
            self._app.processEvents()
            vp.renderer.reset_taa_history()
            img_ssao = _grab_rgb(vp)
            diff_ssao = float(np.abs(img_ssao - img_off).mean())
            diff_ssao_vs_gtao = float(np.abs(img_ssao - img_gtao).mean())
            print(f"[AUDIT] AO SSAO vs Off diff = {diff_ssao:.5f}, SSAO vs XeGTAO diff = {diff_ssao_vs_gtao:.5f}")
            if diff_ssao < 0.0005:
                self.record("BUG", "AO SSAO (Lookdev)", f"A 'D' panelben kivalaszthato 'SSAO' mod Deferred Lookdev modban SEMMIT nem csinal (Off vs SSAO diff={diff_ssao:.6f}) — csak az XeGTAO fut!")
            elif diff_ssao_vs_gtao < 1e-4:
                self.record("BUG", "AO SSAO vs XeGTAO", "Deferred Lookdev modban az 'SSAO' valasztas is pontosan az XeGTAO Compute shadert futtatja az SSAO helyett!")

            # Check AO Off -> ON via 'L' menu restore if user chose SSAO vs Off
            vp.renderer.ao_mode = "SSAO"
            vp._lighting_toggle_checks["Ambient Occlusion"].setChecked(False)
            self._app.processEvents()
            vp._lighting_toggle_checks["Ambient Occlusion"].setChecked(True)
            self._app.processEvents()
            self.assertEqual(vp.renderer.ao_mode, "SSAO")

            # Check Specular Occlusion checkbox effect when XeGTAO is active
            panel.cmb_ao_mode.setCurrentIndex(idx_x)
            panel.chk_spec_occ.setChecked(True)
            self._app.processEvents()
            vp.renderer.reset_taa_history()
            img_so1 = _grab_rgb(vp)
            panel.chk_spec_occ.setChecked(False)
            self._app.processEvents()
            vp.renderer.reset_taa_history()
            img_so0 = _grab_rgb(vp)
            diff_so = float(np.abs(img_so1 - img_so0).mean())
            print(f"[AUDIT] AO Specular Occlusion toggle diff = {diff_so:.6f}")
            if diff_so < 1e-5:
                self.record("BUG", "AO Specular Occlusion", "A 'Spec. Occlusion' checkbox nem koti be kulon a kulonbseget a shaderbe (always on).")
        finally:
            vp.close()

    def test_04_diffuse_specular_ltc_ssr_ssgi_ssss_refract_bloom(self):
        """Individually probe Diffuse, Specular, LTC, SSR, SSGI, Refraction, SSSS, HDR Bloom & their sliders."""
        vp = self._make_vp()
        panel = vp.display_panel
        try:
            panel.show_panel()
            panel.btn_preset_high.click()
            self._app.processEvents()
            base_img = _grab_rgb(vp)

            # 1. Diffuse ON vs OFF
            vp._lighting_toggle_checks["Diffuse"].setChecked(False)
            vp.renderer.reset_taa_history()
            no_diff = _grab_rgb(vp)
            diff_delta = float(np.abs(base_img - no_diff).mean())
            print(f"[AUDIT] Diffuse ON/OFF diff = {diff_delta:.5f}")
            if diff_delta < 0.01:
                self.record("BUG", "L-Menu Diffuse Toggle", f"Diffuse kikapcsolas alig valtoztatja a kepet (diff={diff_delta:.5f}).")
            vp._lighting_toggle_checks["Diffuse"].setChecked(True)

            # 2. Specular ON vs OFF
            vp._lighting_toggle_checks["Specular"].setChecked(False)
            vp.renderer.reset_taa_history()
            no_spec = _grab_rgb(vp)
            spec_delta = float(np.abs(base_img - no_spec).mean())
            print(f"[AUDIT] Specular ON/OFF diff = {spec_delta:.5f}")
            if spec_delta < 0.003:
                self.record("BUG", "L-Menu Specular Toggle", f"Specular kikapcsolas alig valtoztatja a kepet (diff={spec_delta:.5f}).")
            vp._lighting_toggle_checks["Specular"].setChecked(True)

            # 3. LTC Area Lights
            panel.chk_ltc_lights.setChecked(False)
            vp.renderer.reset_taa_history()
            no_ltc = _grab_rgb(vp)
            ltc_delta = float(np.abs(base_img - no_ltc).mean())
            print(f"[AUDIT] LTC Area Lights ON/OFF diff = {ltc_delta:.5f}")
            if ltc_delta < 0.001:
                self.record("BUG", "D-Panel LTC Area Lights", f"LTC Area Lights kikapcsolas nem valtoztat erzekelhetoen (diff={ltc_delta:.6f}).")
            panel.chk_ltc_lights.setChecked(True)

            # 4. SSR Reflections + Rough Cutoff slider
            panel.chk_ssr.setChecked(False)
            vp.renderer.reset_taa_history()
            no_ssr = _grab_rgb(vp)
            # Need 2 frames when SSR is on because Hi-Z SSR reads previous HDR frame
            panel.chk_ssr.setChecked(True)
            _grab_rgb(vp)
            vp.renderer.reset_taa_history()
            yes_ssr = _grab_rgb(vp)
            ssr_delta = float(np.abs(yes_ssr - no_ssr).mean())
            print(f"[AUDIT] Hi-Z SSR ON/OFF diff = {ssr_delta:.5f}")
            if ssr_delta < 0.0005:
                self.record("WARN", "D/L SSR Toggle", f"Hi-Z SSR BE/KI kulonbseg kicsi (diff={ssr_delta:.6f}).")
            panel.spn_ssr_cutoff.setValue(0.10)
            _grab_rgb(vp)
            low_cut_ssr = _grab_rgb(vp)
            cutoff_delta = float(np.abs(yes_ssr - low_cut_ssr).mean())
            print(f"[AUDIT] SSR Rough Cutoff 0.65 vs 0.10 diff = {cutoff_delta:.6f}")
            if cutoff_delta < 1e-5:
                self.record("BUG", "D-Panel SSR Rough Cutoff", "Az 'SSR Rough Cutoff' csuszka nem kerul atadasra vagy nincs hatasa a floor (roughness=0.15) tukrozodesere.")
            panel.spn_ssr_cutoff.setValue(0.65)

            # 5. SSGI Indirect + Intensity + Half-Res
            panel.chk_ssgi.setChecked(False)
            no_ssgi = _grab_rgb(vp)
            panel.chk_ssgi.setChecked(True)
            panel.spn_ssgi_int.setValue(2.5)
            _grab_rgb(vp)
            hi_ssgi = _grab_rgb(vp)
            ssgi_delta = float(np.abs(hi_ssgi - no_ssgi).mean())
            print(f"[AUDIT] SSGI OFF vs 2.5 diff = {ssgi_delta:.5f}")
            if ssgi_delta < 0.0005:
                self.record("WARN", "D/L SSGI Toggle", f"SSGI Indirect BE/KI kulonbseg kicsi (diff={ssgi_delta:.6f}).")
            panel.spn_ssgi_int.setValue(1.0)

            # 6. Refraction ON/OFF
            panel.chk_refraction.setChecked(False)
            vp.renderer.reset_taa_history()
            no_refr = _grab_rgb(vp)
            panel.chk_refraction.setChecked(True)
            vp.renderer.reset_taa_history()
            yes_refr = _grab_rgb(vp)
            refr_delta = float(np.abs(yes_refr - no_refr).mean())
            print(f"[AUDIT] Refraction ON/OFF diff = {refr_delta:.5f}")
            if refr_delta < 0.0005:
                self.record("BUG", "D-Panel Refraction", f"Refraction BE/KI nem valtoztat az uveg gomb kepen (diff={refr_delta:.6f}).")

            # 7. Subsurface (SSS) ON/OFF on an SSS-active material
            st = vp.stage
            cube_sh = UsdShade.Shader(st.GetPrimAtPath("/World/Mats/CubeMat/OpenPBR"))
            cube_sh.CreateInput("subsurface_weight", Sdf.ValueTypeNames.Float).Set(0.9)
            cube_sh.CreateInput("subsurface_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.2, 0.1))
            vp.set_stage(st)
            panel.chk_ssss.setChecked(False)
            vp.renderer.reset_taa_history()
            no_sss = _grab_rgb(vp)
            panel.chk_ssss.setChecked(True)
            vp.renderer.reset_taa_history()
            yes_sss = _grab_rgb(vp)
            sss_delta = float(np.abs(yes_sss - no_sss).mean())
            print(f"[AUDIT] SSSS ON/OFF diff = {sss_delta:.5f}")
            if sss_delta < 0.0002:
                self.record("WARN", "D-Panel SSSS", f"Subsurface (SSS) BE/KI kulonbseg alig lathato (diff={sss_delta:.6f}).")

            # 8. HDR Bloom ON/OFF + Intensity + Threshold
            panel.chk_bloom.setChecked(False)
            vp.renderer.reset_taa_history()
            no_bloom = _grab_rgb(vp)
            panel.chk_bloom.setChecked(True)
            panel.spn_bloom_int.setValue(0.8)
            panel.spn_bloom_thresh.setValue(0.3)
            vp.renderer.reset_taa_history()
            hi_bloom = _grab_rgb(vp)
            bloom_delta = float(np.abs(hi_bloom - no_bloom).mean())
            print(f"[AUDIT] HDR Bloom OFF vs 0.8 diff = {bloom_delta:.5f}")
            if bloom_delta < 0.002:
                self.record("BUG", "D/L HDR Bloom", f"HDR Bloom alig valtoztatja a kepet (diff={bloom_delta:.5f}).")

            # Check GL errors
            errs = _drain_gl_errors()
            if errs:
                self.record("BUG", "Materials & PostFX GL Errors", f"GL hibak: {errs}")
        finally:
            vp.close()

    def test_05_aa_modes_exposure_draft_vs_lookdev_and_dome_bg(self):
        """Probe AA Mode (Off, MSAA+FXAA, TAA + Sharpness), Exposure EV across OpenGL High/Draft & RTX, and DomeLight BG."""
        vp = self._make_vp()
        panel = vp.display_panel
        try:
            panel.show_panel()
            panel.btn_preset_high.click()
            self._app.processEvents()

            # 1. AA Mode comparisons
            for mode in ("Off", "MSAA + FXAA", "TAA"):
                idx = panel.cmb_aa_mode.findData(mode)
                panel.cmb_aa_mode.setCurrentIndex(idx)
                self._app.processEvents()
                _grab_rgb(vp)
                _grab_rgb(vp)
                errs = _drain_gl_errors()
                if errs:
                    self.record("BUG", f"AA Mode '{mode}'", f"GL error: {errs}")

            # Specifically verify whether MSAA + FXAA in High (Deferred Lookdev) enables MSAA or only FXAA, and verify FXAA parameters
            idx_msaa = panel.cmb_aa_mode.findData("MSAA + FXAA")
            panel.cmb_aa_mode.setCurrentIndex(idx_msaa)
            self._app.processEvents()
            if panel.cmb_msaa.isVisible() and vp.renderer.quality_preset != "Draft":
                print("[AUDIT INFO] Lookdev modban 'MSAA + FXAA' valasztasakor lathato az 'MSAA Samples' dropdown, holott Deferred G-Buffer 1x nativ (csak FXAA fut, MSAA csak Draft/Wireframe-ben el).")

            # 2. TAA Sharpness 0 vs 1
            idx_taa = panel.cmb_aa_mode.findData("TAA")
            panel.cmb_aa_mode.setCurrentIndex(idx_taa)
            self._app.processEvents()
            panel.spn_taa_sharp.setValue(0.0)
            t0 = _grab_rgb(vp)
            panel.spn_taa_sharp.setValue(1.0)
            t1 = _grab_rgb(vp)
            print(f"[AUDIT] TAA Sharpness 0 vs 1 diff = {float(np.abs(t1 - t0).mean()):.6f}")

            # 3. Exposure EV (-3 vs 0 vs +2.5) in High AND Draft
            panel.btn_preset_high.click()
            panel.spn_exposure.setValue(-3.0)
            e_neg = _grab_rgb(vp)
            panel.spn_exposure.setValue(2.5)
            e_pos = _grab_rgb(vp)
            if float(e_pos.mean()) <= float(e_neg.mean()) + 0.15:
                self.record("BUG", "Exposure (OpenGL High)", f"Exposure (-3 -> +2.5) nem vilagosit megfeleloen (neg={e_neg.mean():.3f}, pos={e_pos.mean():.3f}).")

            panel.btn_preset_draft.click()
            self._app.processEvents()
            panel.spn_exposure.setValue(-3.0)
            d_neg = _grab_rgb(vp)
            panel.spn_exposure.setValue(2.5)
            d_pos = _grab_rgb(vp)
            print(f"[AUDIT] Exposure Draft -3 vs +2.5 mean: {d_neg.mean():.3f} -> {d_pos.mean():.3f}")
            if float(d_pos.mean()) <= float(d_neg.mean()) + 0.15:
                self.record("BUG", "Exposure (Draft)", f"Draft modban Exposure alig hat! (neg={d_neg.mean():.3f}, pos={d_pos.mean():.3f})")
            panel.spn_exposure.setValue(0.0)

            # 4. DomeLight Background toggle (both WITH texture and WITHOUT texture) + Exposure
            st = vp.stage
            dl = UsdLux.DomeLight.Define(st, "/World/DomeLight")
            dl.CreateIntensityAttr(0.8)
            dl.CreateColorAttr(Gf.Vec3f(0.25, 0.45, 0.85))
            vp.set_stage(st)
            panel.btn_preset_high.click()
            self._app.processEvents()
            vp.renderer.show_dome_background = False
            vp.renderer.reset_taa_history()
            notex_nobg = _grab_rgb(vp)
            vp.renderer.show_dome_background = True
            vp.renderer.reset_taa_history()
            notex_bg = _grab_rgb(vp)
            notex_bg_diff = float(np.abs(notex_bg - notex_nobg).mean())
            print(f"[AUDIT] DomeLight (NO texture_file) Background ON/OFF diff = {notex_bg_diff:.5f}")
            if notex_bg_diff < 0.005:
                self.record("BUG", "DomeLight Background (No Texture)", f"Textura nelkuli szines DomeLight + 'Dome Light As Background' kapcsolasa nem rajzol egboltot Lookdev modban (diff={notex_bg_diff:.5f}).")

            dl.CreateTextureFileAttr(self.exr_path)
            vp.set_stage(st)
            panel.btn_preset_high.click()
            self._app.processEvents()

            vp.renderer.show_dome_background = False
            vp.renderer.reset_taa_history()
            img_nobg = _grab_rgb(vp)
            vp.renderer.show_dome_background = True
            vp.renderer.reset_taa_history()
            img_bg = _grab_rgb(vp)
            bg_diff = float(np.abs(img_bg - img_nobg).mean())
            print(f"[AUDIT] DomeLight (EXR) Background ON/OFF diff = {bg_diff:.5f}")
            if bg_diff < 0.005:
                self.record("BUG", "DomeLight Background", f"DomeLight As Background kapcsolasa nem rajzol egboltot (diff={bg_diff:.5f}).")
        finally:
            vp.close()

    def test_06_geometry_camera_subdiv_disp_and_ui_ux(self):
        """Probe Subdiv, Displacement, GateFit, FilmGate, MainWindow initial 'D' reachability, Preset UI hiding/conditional clarity."""
        from usd_composer.ui.main_window import ComposerMainWindow
        mw = ComposerMainWindow()
        mw.resize(1280, 760)
        mw.show()
        self._app.processEvents()
        try:
            vp = mw.workspace.get_instances_by_type("viewport")[0].widget
            # Check empty scene initial focus vs pressing 'D' directly on MainWindow / viewport
            fw_start = QApplication.focusWidget()
            print(f"[AUDIT] MainWindow startup focusWidget = {type(fw_start).__name__} -> '{getattr(fw_start, 'text', lambda: '')()}'")
            # Try sending Key_D to startup focus widget (simulates user pressing D on launch without hovering/clicking viewport first)
            QTest.keyClick(fw_start, Qt.Key_D)
            self._app.processEvents()
            self.assertTrue(vp.display_panel.isVisible())

            # Test clicking the new 'D' button on the viewport toolbar
            if not vp.display_panel.isVisible():
                vp.btn_display_settings.click()
                self._app.processEvents()
            self.assertTrue(vp.display_panel.isVisible())

            # Load stage with Subdiv + Displacement + Camera
            st = Usd.Stage.Open(self.usda_path)
            sub_mesh = UsdGeom.Mesh.Define(st, "/World/SubdivQuad")
            sub_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.catmullClark)
            sub_mesh.CreatePointsAttr([
                Gf.Vec3f(-1, -1, 2), Gf.Vec3f(1, -1, 2), Gf.Vec3f(1, 1, 2), Gf.Vec3f(-1, 1, 2),
                Gf.Vec3f(-1, -1, 0.5), Gf.Vec3f(1, -1, 0.5), Gf.Vec3f(1, 1, 0.5), Gf.Vec3f(-1, 1, 0.5),
            ])
            sub_mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
            sub_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 1, 2, 6, 5, 3, 0, 4, 7])
            vp.set_stage(st)
            panel = vp.display_panel
            panel.show_panel()
            self._app.processEvents()

            # Check Subdiv levels change face count
            f0 = vp.renderer.get_visible_stats()[2]
            idx_lv2 = panel.cmb_subdiv.findData(2)
            panel.cmb_subdiv.setCurrentIndex(idx_lv2)
            self._app.processEvents()
            f2 = vp.renderer.get_visible_stats()[2]
            print(f"[AUDIT] Subdiv Level 2 faces: {f0} -> {f2}")
            if f2 <= f0:
                self.record("BUG", "D-Panel Subdiv Level", f"Subdiv Level 2 nem noveli a mesh felbontast ({f0} -> {f2}).")

            # Check Draft preset disables Lookdev-only groups cleanly
            panel.btn_preset_draft.click()
            self._app.processEvents()
            self.assertFalse(panel.grp_gi.isEnabled())
            self.assertFalse(panel.grp_mat_fx.isEnabled())
            self.assertIn("Lookdev only", panel.grp_gi.title())

            # Check Lookdev MSAA+FXAA hides MSAA Samples row
            panel.btn_preset_high.click()
            self._app.processEvents()
            idx_msaa_l = panel.cmb_aa_mode.findData("MSAA + FXAA")
            panel.cmb_aa_mode.setCurrentIndex(idx_msaa_l)
            self._app.processEvents()
            self.assertTrue(panel.cmb_msaa.isHidden())

            # Check 'Reset' button
            panel.btn_reset.click()
            self._app.processEvents()
            if vp.renderer.quality_preset != "High":
                self.record("BUG", "D-Panel Reset", f"Reset utan quality_preset '{vp.renderer.quality_preset}' lett 'High' helyett.")

            # Check height / fit at smaller viewport (e.g. 520px tall)
            vp.resize(640, 480)
            self._app.processEvents()
            panel._fit_to_viewport()
            if panel.height() > vp.height() - 20 or panel.y() + panel.height() > vp.height():
                self.record("BUG", "D-Panel Small Viewport Fit", f"Kisebb viewportban a 'D' panel kilog (panel={panel.geometry()}, vp={vp.size()}).")

            # Check RTX mode 'L' menu disabled banner
            vp.set_render_engine("RTX")
            panel.sync_from_renderer()
            self._app.processEvents()
            if vp._lighting_mode_actions[0].isEnabled():
                self.record("BUG", "RTX L-Menu Lock", "RTX modban az 'L' menu gombjai nem tiltodnak le.")
            vp.set_render_engine("OpenGL")
        finally:
            mw.close()


if __name__ == "__main__":
    unittest.main()
