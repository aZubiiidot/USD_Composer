"""Regression tests for the 4 Viewport & LookDev fixes:
1. 'W' hotkey (Wireframe <-> Smooth Shaded) renders immediately on Frame 1.
2. SSGI temporal history reset + finite convergence burst (zero ghosting, 0% idle after burst, clean timer stop).
3. 'D' Display Panel Auto-LOD, Screen-Size Culling, and Interactive Nav Simplification live toggles + HUD & Prefs sync.
"""

import atexit
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_PREFS_TMPDIR = tempfile.TemporaryDirectory()
atexit.register(_PREFS_TMPDIR.cleanup)
_LIVE_PREFS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preferences", "preferences.json")
_TMP_PREFS = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
if os.path.isfile(_LIVE_PREFS):
    shutil.copy2(_LIVE_PREFS, _TMP_PREFS)
os.environ["USD_COMPOSER_PREFS_PATH"] = _TMP_PREFS

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.preferences import PreferencesManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _grab_rgb(vp: GLViewportWidget) -> np.ndarray:
    img = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)
    return raw[:, : w * 3].reshape(h, w, 3).astype(np.float32)


def _bind_color_mat(stage: Usd.Stage, prim, mat_path: str, color: tuple[float, float, float]):
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)


def test_01_w_key_wireframe_shaded_first_frame_not_empty():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    cube = UsdGeom.Cube.Define(stage, "/World/Box")
    cube.CreateSizeAttr(4.0)
    _bind_color_mat(stage, cube, "/World/Mat", (0.85, 0.55, 0.25))
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(4.0)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.renderer.enable_aa = True
    vp.renderer.aa_mode = "TAA"
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 8.0
    vp.camera.yaw = 35.0
    vp.camera.pitch = 25.0

    vp.repaint()
    app.processEvents()
    arr_shaded = _grab_rgb(vp)
    assert arr_shaded.mean() > 25.0, f"Expected lit Smooth Shaded frame, got mean={arr_shaded.mean():.2f}"

    # Press 'W' -> Wireframe
    ev_w1 = QKeyEvent(QEvent.KeyPress, Qt.Key_W, Qt.NoModifier)
    vp.keyPressEvent(ev_w1)
    assert vp.draw_mode_combo.currentText() == "Wireframe"
    vp.repaint()
    app.processEvents()
    arr_wire = _grab_rgb(vp)
    # Must show wireframe lines over background (~36)
    bg_diff = np.abs(arr_wire - 36.0).max()
    assert bg_diff > 20.0, f"Expected visible wireframe on Frame 1, max diff from bg={bg_diff:.2f}"

    # Press 'W' again -> Smooth Shaded (MUST render immediately on Frame 1 with NO camera move!)
    ev_w2 = QKeyEvent(QEvent.KeyPress, Qt.Key_W, Qt.NoModifier)
    vp.keyPressEvent(ev_w2)
    assert vp.draw_mode_combo.currentText() == "Smooth Shaded"
    vp.repaint()
    app.processEvents()
    arr_back = _grab_rgb(vp)
    mean_abs_diff = float(np.mean(np.abs(arr_back - arr_shaded)))
    assert arr_back.mean() > 25.0, f"Frame 1 after W->Smooth Shaded is BLANK! mean={arr_back.mean():.2f}"
    assert mean_abs_diff < 5.0, f"Frame 1 after W->Smooth Shaded differs from original shaded: diff={mean_abs_diff:.2f}"

    vp.cleanup_gl()
    vp.close()
    app.processEvents()


def test_02_ssgi_no_ghosting_and_finite_convergence_burst_idle():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(400, 300)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    red_wall = UsdGeom.Cube.Define(stage, "/World/RedWall")
    red_wall.CreateSizeAttr(8.0)
    UsdGeom.XformCommonAPI(red_wall).SetTranslate(Gf.Vec3d(-10.0, 0.0, 0.0))
    _bind_color_mat(stage, red_wall, "/World/RedMat", (0.95, 0.05, 0.05))

    blue_wall = UsdGeom.Cube.Define(stage, "/World/BlueWall")
    blue_wall.CreateSizeAttr(8.0)
    UsdGeom.XformCommonAPI(blue_wall).SetTranslate(Gf.Vec3d(10.0, 0.0, 0.0))
    _bind_color_mat(stage, blue_wall, "/World/BlueMat", (0.05, 0.25, 0.95))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(1.5)
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(3.0)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.renderer.enable_ssgi = True
    vp.renderer.enable_aa = True
    vp.renderer.aa_mode = "TAA"

    # View A: look directly at RedWall
    vp.camera.target = Gf.Vec3d(-10.0, 0.0, 0.0)
    vp.camera.distance = 7.0
    vp.camera.yaw = 90.0
    vp.camera.pitch = 0.0
    vp.repaint()
    app.processEvents()
    assert vp.renderer._ssgi_hist_valid is True

    # Navigate to View B (BlueWall) with interactive_nav=True & Always On simplification
    vp.renderer.interactive_fast_mode = "Always On"
    vp._trigger_gl_interactive_nav()
    vp.camera.target = Gf.Vec3d(10.0, 0.0, 0.0)
    vp.camera.distance = 7.0
    vp.camera.yaw = -90.0
    vp.camera.pitch = 0.0
    vp.repaint()
    app.processEvents()
    assert vp.renderer._ssgi_hist_valid is False, "Expected _ssgi_hist_valid == False during interactive_nav"

    # Count paintGL calls starting from mouseRelease / idle settle
    paint_calls = [0]
    orig_paint = vp.paintGL

    def _counting_paintGL():
        paint_calls[0] += 1
        return orig_paint()

    vp.paintGL = _counting_paintGL
    try:
        ev_rel = QMouseEvent(QEvent.MouseButtonRelease, QPointF(100, 100), Qt.LeftButton, Qt.NoButton, Qt.AltModifier)
        vp.mouseReleaseEvent(ev_rel)

        # Let finite convergence burst run (up to 1.0s)
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end and (vp._gl_convergence_remaining > 0 or vp._gl_convergence_timer.isActive()):
            app.processEvents()
            time.sleep(0.01)

        assert vp._gl_convergence_remaining == 0, f"Burst did not finish: remaining={vp._gl_convergence_remaining}"
        assert not vp._gl_convergence_timer.isActive(), "Convergence timer still active after burst!"
        burst_count = paint_calls[0]
        assert 2 <= burst_count <= 8, f"Expected finite burst (<=8 frames), got {burst_count}"

        # Wait 300ms at rest -> MUST have 0 extra paintGL calls (0% GPU idle!)
        t_idle = time.monotonic() + 0.30
        while time.monotonic() < t_idle:
            app.processEvents()
            time.sleep(0.01)
        assert paint_calls[0] == burst_count, f"Viewport kept rendering while idle! {paint_calls[0]} != {burst_count}"
    finally:
        vp.paintGL = orig_paint

    # Verify center pixels are blue, NOT contaminated by red ghosting from View A
    arr_b = _grab_rgb(vp)
    cy, cx = arr_b.shape[0] // 2, arr_b.shape[1] // 2
    center_rgb = arr_b[cy - 20 : cy + 20, cx - 20 : cx + 20].mean(axis=(0, 1))
    assert center_rgb[2] > center_rgb[0] + 30.0, f"Expected clean blue wall without red ghosting, got RGB={center_rgb}"

    # Verify cleanup_gl immediately stops convergence timer even if called mid-burst
    vp._start_gl_convergence_burst(7)
    vp.repaint()
    vp.cleanup_gl()
    assert not vp._gl_convergence_timer.isActive(), "cleanup_gl() failed to stop _gl_convergence_timer"
    assert vp._gl_convergence_remaining == 0
    vp.close()
    app.processEvents()


def test_03_display_panel_auto_lod_and_optimizations_live_toggle():
    app = _ensure_app()
    prefs = PreferencesManager.get_instance()
    prev_lod = prefs.get("viewport.auto_lod_enabled", True)
    prev_cull = prefs.get("viewport.enable_screen_size_culling", True)
    prev_fast = prefs.get("viewport.enable_interactive_fast", True)
    prev_fast_mode = prefs.get("viewport.interactive_fast_mode", "Auto")

    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    try:
        # Build 4 unique high-poly meshes (~125k tris > 100k budget) + a tiny distant mesh (<2px)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        n = 126
        counts = [4] * ((n - 1) * (n - 1))
        indices = []
        for iz in range(n - 1):
            for ix in range(n - 1):
                i0 = iz * n + ix
                indices.extend([i0, i0 + 1, i0 + n + 1, i0 + n])
        for k in range(4):
            mesh = UsdGeom.Mesh.Define(stage, f"/World/HighGrid_{k}")
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            pts = [
                Gf.Vec3f(float(ix) * 0.04 + float(k) * 3.0 - 6.0, 0.0, float(iz) * 0.04 - 2.5 + np.sin(ix * (k + 1) * 0.1) * 0.05)
                for iz in range(n)
                for ix in range(n)
            ]
            mesh.CreatePointsAttr(pts)
            mesh.CreateFaceVertexCountsAttr(counts)
            mesh.CreateFaceVertexIndicesAttr(indices)

        tiny = UsdGeom.Cube.Define(stage, "/World/TinyDetail")
        tiny.CreateSizeAttr(0.01)
        UsdGeom.XformCommonAPI(tiny).SetTranslate(Gf.Vec3d(0.0, 0.2, 0.0))

        vp.renderer.auto_lod_enabled = True
        vp.renderer.auto_lod_poly_budget = 100_000
        vp.renderer.auto_lod_instanced_budget = 100_000
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 11.0
        vp.camera.yaw = 0.0
        vp.camera.pitch = 25.0
        vp.set_stage(stage)
        vp.repaint()
        app.processEvents()

        assert vp.renderer.last_dedup_stats.get("lod_applied", False) is True
        raw_tris = int(vp.renderer.last_dedup_stats.get("unique_orig_tris", 0))
        assert raw_tris > 100_000

        vp._toggle_display_settings_panel()
        panel = vp._display_settings_panel
        panel.sync_from_renderer()
        assert panel.chk_auto_lod.isChecked() is True
        assert panel.chk_screen_cull.isChecked() is True
        assert panel.cmb_interactive_fast.currentData() == "Auto"

        # 1. Disable Auto-LOD -> restores raw geometry immediately + syncs HUD & Prefs
        panel.chk_auto_lod.setChecked(False)
        app.processEvents()
        assert vp.renderer.auto_lod_enabled is False
        assert vp.renderer.last_dedup_stats.get("lod_applied", False) is False
        assert int(vp.renderer.last_dedup_stats.get("lod_total_tris", 0)) == raw_tris
        assert prefs.get("viewport.auto_lod_enabled") is False
        assert "LOD:" not in vp.hud_label.text()

        # Re-enable Auto-LOD -> decimates again
        panel.chk_auto_lod.setChecked(True)
        app.processEvents()
        assert vp.renderer.last_dedup_stats.get("lod_applied", False) is True
        assert prefs.get("viewport.auto_lod_enabled") is True

        # 2. Disable Screen-Size Culling -> tiny <2px cube stays in visible_batches
        panel.chk_screen_cull.setChecked(False)
        app.processEvents()
        assert vp.renderer.enable_screen_size_culling is False
        assert prefs.get("viewport.enable_screen_size_culling") is False
        vp.repaint()
        app.processEvents()
        cache = getattr(vp.renderer, "_last_visible_cache", None) or {}
        assert cache.get("screen_cull_px", -1.0) == 0.0
        vis_paths = [b.prim_path for b, _ in cache.get("visible_batches", [])]
        assert "/World/TinyDetail" in vis_paths

        # 3. Interactive Nav Simplification ("Always On" freezes shadows; "Off" does NOT freeze shadows)
        idx_on = panel.cmb_interactive_fast.findData("Always On")
        assert idx_on >= 0
        panel.cmb_interactive_fast.setCurrentIndex(idx_on)
        app.processEvents()
        assert vp.renderer.interactive_fast_mode == "Always On"
        assert vp.renderer.enable_interactive_fast is True
        assert prefs.get("viewport.interactive_fast_mode") == "Always On"

        idx_off = panel.cmb_interactive_fast.findData("Off")
        assert idx_off >= 0
        panel.cmb_interactive_fast.setCurrentIndex(idx_off)
        app.processEvents()
        assert vp.renderer.interactive_fast_mode == "Off"
        assert vp.renderer.enable_interactive_fast is False
        assert prefs.get("viewport.interactive_fast_mode") == "Off"
        assert prefs.get("viewport.enable_interactive_fast") is False
        vp.renderer.interactive_nav = True
        hits_before = int(getattr(vp.renderer, "_shadow_freeze_hits", 0))
        vp.repaint()
        app.processEvents()
        hits_after = int(getattr(vp.renderer, "_shadow_freeze_hits", 0))
        assert hits_after == hits_before, "Shadow freeze ran even though interactive_fast_mode is Off!"
        vp.renderer.interactive_nav = False
    finally:
        prefs.set("viewport.auto_lod_enabled", prev_lod, save_now=False)
        prefs.set("viewport.enable_screen_size_culling", prev_cull, save_now=False)
        prefs.set("viewport.interactive_fast_mode", prev_fast_mode, save_now=False)
        prefs.set("viewport.enable_interactive_fast", prev_fast, save_now=True)
        vp.cleanup_gl()
        vp.close()
        app.processEvents()


if __name__ == "__main__":
    test_01_w_key_wireframe_shaded_first_frame_not_empty()
    test_02_ssgi_no_ghosting_and_finite_convergence_burst_idle()
    test_03_display_panel_auto_lod_and_optimizations_live_toggle()
    print("ALL test_viewport_lookdev_fixes PASSED")
