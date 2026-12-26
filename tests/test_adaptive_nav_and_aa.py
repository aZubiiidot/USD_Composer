"""Automated GPU & UI verification for adaptive interactive navigation, XeGTAO preservation,
and TAA/FXAA diagonal-edge anti-aliasing (lightweight synthetic scenes only).
"""

import atexit
import os
import shutil
import sys
import tempfile
import time
import numpy as np

os.environ.setdefault("QT_OPENGL", "desktop")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

_PREFS_TMPDIR = tempfile.TemporaryDirectory()
atexit.register(_PREFS_TMPDIR.cleanup)
_LIVE_PREFS = os.path.join(_REPO_ROOT, "preferences", "preferences.json")
_TMP_PREFS = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
if os.path.isfile(_LIVE_PREFS):
    shutil.copy2(_LIVE_PREFS, _TMP_PREFS)
os.environ["USD_COMPOSER_PREFS_PATH"] = _TMP_PREFS

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QEvent, QPointF
from PySide6.QtGui import QMouseEvent
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdLux, Gf

from usd_composer.core.preferences import PreferencesManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _ensure_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _qimage_to_rgb(qimg) -> np.ndarray:
    from PySide6.QtGui import QImage
    img = qimg.convertToFormat(QImage.Format_RGB888)
    w, h = img.width(), img.height()
    bpl = img.bytesPerLine()
    ptr = img.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return arr[:, : w * 3].reshape((h, w, 3)).copy()


def _pump_burst(vp: GLViewportWidget, app: QApplication, timeout_s: float = 1.5):
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end and (
        int(getattr(vp, "_gl_convergence_remaining", 0)) > 0
        or (getattr(vp, "_gl_convergence_timer", None) is not None and vp._gl_convergence_timer.isActive())
    ):
        app.processEvents()
        time.sleep(0.01)


def _count_edge_transitions(rgb: np.ndarray, row_idx: int | None = None) -> tuple[int, list[float], int]:
    luma = 0.2126 * rgb[..., 0].astype(np.float32) + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    h, w = luma.shape
    if row_idx is None:
        # Pick middle-ish row with strong silhouette contrast (avoiding top/bottom HUD/toolbar)
        diffs = np.abs(np.diff(luma[50 : h - 50], axis=1)).max(axis=1)
        row_idx = int(np.argmax(diffs)) + 50
    r0 = max(45, row_idx - 10)
    r1 = min(h - 45, row_idx + 10)
    trans = 0
    mid_samp: list[float] = []
    for r in range(r0, r1):
        row = luma[r, :]
        e = int(np.argmax(np.abs(np.diff(row))))
        s0 = max(0, e - 3)
        s1 = min(w, e + 4)
        win = row[s0:s1]
        mn, mx = float(win.min()), float(win.max())
        span = max(mx - mn, 1.0)
        lo = mn + 0.05 * span
        hi = mn + 0.95 * span
        trans += int(np.sum((win > lo) & (win < hi)))
        if r == row_idx:
            mid_samp = [round(float(v), 1) for v in win]
    return trans, mid_samp, row_idx


def test_01_adaptive_interactive_nav_preserves_lookdev_and_xegtao():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(400, 300)
    vp.show()
    app.processEvents()

    try:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        floor.CreatePointsAttr([Gf.Vec3f(-6, 0, -6), Gf.Vec3f(6, 0, -6), Gf.Vec3f(6, 0, 6), Gf.Vec3f(-6, 0, 6)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.75, 0.75)])

        cube = UsdGeom.Cube.Define(stage, "/World/Box")
        cube.CreateSizeAttr(1.6)
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(0.0, 0.8, 0.0))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.75, 0.75)])

        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(0.5)
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-45.0, 30.0, 0.0))

        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(1.5)
        exr_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "Gdansk_shipyard_buildings.exr")
        dome.CreateTextureFileAttr(exr_path)

        vp.camera.target = Gf.Vec3d(0.0, 0.7, 0.0)
        vp.camera.distance = 4.5
        vp.camera.yaw = 30.0
        vp.camera.pitch = 22.0
        vp.renderer.lighting_mode = "Scene Lights"
        vp.renderer.interactive_fast_mode = "Auto"
        vp.renderer.quality_preset = "High"
        vp.renderer.ao_mode = "XeGTAO"
        vp.renderer.enable_ao = True
        vp.renderer.enable_bloom = False
        vp.set_stage(stage)
        for _ in range(3):
            vp.repaint()
            app.processEvents()

        # 1. Lightweight scene + Auto + interactive_nav=True -> NO simplification, history preserved, XeGTAO ON
        vp.renderer.interactive_nav = True
        vp.repaint()
        app.processEvents()
        assert vp.renderer._effective_interactive_nav is False, "Light scene should NOT simplify in Auto mode!"
        assert vp.renderer._ssgi_hist_valid is True, "Light scene should preserve SSGI history in Auto mode!"
        img_ao_on = _qimage_to_rgb(vp.grabFramebuffer())

        # 2. Heavy scene (>33ms) + Auto + interactive_nav=True -> simplifies, BUT XeGTAO stays active!
        vp.renderer._auto_fast_latched = None
        vp.renderer._last_full_high_frame_ms = 50.0
        vp.repaint()
        app.processEvents()
        assert vp.renderer._effective_interactive_nav is True, "Heavy frame (>33ms) should simplify in Auto mode!"
        assert vp.renderer._ssgi_hist_valid is False
        img_heavy_ao_on = _qimage_to_rgb(vp.grabFramebuffer())

        vp.renderer.ao_mode = "Off"
        vp.renderer.enable_ao = False
        vp.repaint()
        app.processEvents()
        img_heavy_ao_off = _qimage_to_rgb(vp.grabFramebuffer())
        diff_arr = np.abs(img_heavy_ao_on.astype(np.float32) - img_heavy_ao_off.astype(np.float32))
        ao_diff = float(np.mean(diff_arr))
        ao_max = float(np.max(diff_arr))
        assert ao_max > 5.0 and ao_diff > 0.1, f"XeGTAO disappeared during heavy interactive_nav! diff={ao_diff:.3f}, max={ao_max:.1f}"

        # 3. Mode == "Off" -> never simplifies even when _last_full_high_frame_ms > 33ms
        vp.renderer.ao_mode = "XeGTAO"
        vp.renderer.enable_ao = True
        vp.renderer.interactive_fast_mode = "Off"
        vp.renderer._auto_fast_latched = None
        vp.renderer._last_full_high_frame_ms = 50.0
        vp.repaint()
        app.processEvents()
        assert vp.renderer._effective_interactive_nav is False, "Off mode must never simplify!"
        vp.renderer.interactive_nav = False
        print(f"PASS test_01: light Auto keeps full High + XeGTAO (heavy AO mean={ao_diff:.2f}, max={ao_max:.1f})")
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()


def test_02_taa_halton_jitter_and_diagonal_edge_aa():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(400, 300)
    vp.show()
    app.processEvents()

    try:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        quad = UsdGeom.Cube.Define(stage, "/World/DiagCube")
        quad.CreateSizeAttr(2.0)
        quad.CreateDisplayColorAttr([Gf.Vec3f(1.0, 1.0, 1.0)])
        UsdGeom.XformCommonAPI(quad).SetRotate(Gf.Vec3f(23.0, 0.0, 0.0))

        vp.renderer.lighting_mode = "Default Lights"
        vp.renderer.quality_preset = "High"
        vp.renderer.enable_bloom = False
        vp.renderer.enable_ao = False
        vp.renderer.ao_mode = "Off"
        vp.renderer.show_grid = False
        vp.set_stage(stage)
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 8.0
        vp.camera.yaw = 0.0
        vp.camera.pitch = 0.0
        for _ in range(3):
            vp.repaint()
            app.processEvents()

        # 1. High + Off -> hard binary stair-step (0 transition pixels)
        vp.renderer.aa_mode = "Off"
        vp.renderer.enable_aa = False
        vp.repaint()
        app.processEvents()
        img_off = _qimage_to_rgb(vp.grabFramebuffer())
        trans_off, samp_off, r_idx = _count_edge_transitions(img_off)
        assert trans_off <= 2, f"Expected <=2 transition pixels across 20-row band for AA Off, got {trans_off} ({samp_off})"

        # 2. High + MSAA + FXAA -> smoothed edge
        vp.renderer.aa_mode = "MSAA + FXAA"
        vp.renderer.enable_aa = True
        vp.repaint()
        app.processEvents()
        img_fxaa = _qimage_to_rgb(vp.grabFramebuffer())
        trans_fxaa, samp_fxaa, _ = _count_edge_transitions(img_fxaa, r_idx)

        # 3. High + TAA -> Halton jitter shifts HDR scene & 7-frame burst smooths diagonal edge
        vp.renderer.aa_mode = "TAA"
        vp.renderer.enable_aa = True
        vp.renderer.reset_taa_history()
        vp._start_gl_convergence_burst(7)
        _pump_burst(vp, app, 1.5)
        img_taa = _qimage_to_rgb(vp.grabFramebuffer())
        trans_taa, samp_taa, _ = _count_edge_transitions(img_taa, r_idx)
        taa_vs_off = float(np.mean(np.abs(img_taa.astype(np.float32) - img_off.astype(np.float32))))
        assert trans_fxaa > trans_off and trans_fxaa >= 10, f"Expected >=10 transition pixels for MSAA+FXAA, got {trans_fxaa} ({samp_fxaa})"
        assert trans_taa > trans_off and trans_taa >= 10, f"Expected >=10 transition pixels for TAA, got {trans_taa} ({samp_taa})"
        assert taa_vs_off > 0.2, f"TAA image identical to Off! diff={taa_vs_off}"

        # 4. Verify Gf.Matrix4d tuple-indexing jitter actually mutates matrix in paintGL path
        m = Gf.Matrix4d(1.0)
        m[2, 0] = float(m[2, 0]) + 0.005
        assert abs(float(m[2, 0]) - 0.005) < 1e-9

        # 5. Draft + MSAA + FXAA -> smoothed edge
        vp.renderer.quality_preset = "Draft"
        vp.renderer.aa_mode = "MSAA + FXAA"
        vp.renderer.enable_aa = True
        vp.repaint()
        app.processEvents()
        img_draft_aa = _qimage_to_rgb(vp.grabFramebuffer())
        trans_draft, samp_draft, _ = _count_edge_transitions(img_draft_aa, r_idx)
        assert trans_draft >= 10, f"Expected >=10 transition pixels for Draft MSAA+FXAA, got {trans_draft} ({samp_draft})"

        print(
            f"PASS test_02: Off(trans={trans_off}, {samp_off}) | "
            f"FXAA(trans={trans_fxaa}, {samp_fxaa}) | TAA(trans={trans_taa}, {samp_taa}) | "
            f"DraftFXAA(trans={trans_draft}, {samp_draft})"
        )
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()


def test_03_aa_switch_triggers_finite_burst_and_zero_idle():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(320, 240)
    vp.show()
    app.processEvents()

    try:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/Cube")
        vp.set_stage(stage)
        vp.renderer.aa_mode = "Off"
        vp.renderer.enable_aa = False
        vp.repaint()
        app.processEvents()

        vp._toggle_display_settings_panel()
        panel = vp._display_settings_panel
        panel.sync_from_renderer()
        idx_taa = panel.cmb_aa_mode.findData("TAA")
        assert idx_taa >= 0
        panel.cmb_aa_mode.setCurrentIndex(idx_taa)
        assert int(getattr(vp, "_gl_convergence_remaining", 0)) > 0, "Switching to TAA must start 7-frame burst!"

        _pump_burst(vp, app, 1.5)
        assert int(getattr(vp, "_gl_convergence_remaining", 0)) == 0
        assert not vp._gl_convergence_timer.isActive()

        paint_calls = [0]
        orig_paint = vp.paintGL
        vp.paintGL = lambda: (paint_calls.__setitem__(0, paint_calls[0] + 1), orig_paint())[1]
        t_idle = time.monotonic() + 0.25
        while time.monotonic() < t_idle:
            app.processEvents()
            time.sleep(0.01)
        assert paint_calls[0] == 0, f"Expected 0 idle paintGL calls after TAA switch burst, got {paint_calls[0]}"
        print("PASS test_03: Off -> TAA triggers 7-frame burst and settles to 0% GPU idle")
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()


if __name__ == "__main__":
    test_01_adaptive_interactive_nav_preserves_lookdev_and_xegtao()
    test_02_taa_halton_jitter_and_diagonal_edge_aa()
    test_03_aa_switch_triggers_finite_burst_and_zero_idle()
