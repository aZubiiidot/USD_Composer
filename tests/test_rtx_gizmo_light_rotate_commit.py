"""Reproducer & regression test for RTX mode black screen after Light Gizmo rotate + mouseReleaseEvent."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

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


def _build_lit_stage(rot_y: float = 0.0) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

    cube = UsdGeom.Cube.Define(stage, "/World/Box")
    cube.CreateSizeAttr(4.0)
    mat = UsdShade.Material.Define(stage, "/World/Mat")
    sh = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.65, 0.45))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(5.0)
    xform = UsdGeom.XformCommonAPI(light)
    xform.SetRotate(Gf.Vec3f(-35.0, float(rot_y), 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(0.8)
    return stage


def test_rtx_light_gizmo_rotate_commit_not_black():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(400, 300)
    vp.show()
    app.processEvents()

    try:
        stage1 = _build_lit_stage(rot_y=15.0)
        vp.set_stage(stage1)
        vp.set_render_engine("RTX")
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 8.0
        vp.camera.yaw = 35.0
        vp.camera.pitch = 25.0

        for _ in range(3):
            vp.repaint()
            app.processEvents()

        arr_init = _grab_rgb(vp)
        assert arr_init.mean() > 15.0, f"Initial RTX render too dark: {arr_init.mean():.2f}"

        # Simulate Light Gizmo drag in RTX mode (live transform + interactive edit)
        vp.set_selected_prim("/World/KeyLight")
        light_prim = stage1.GetPrimAtPath("/World/KeyLight")
        UsdGeom.XformCommonAPI(light_prim).SetRotate(Gf.Vec3f(-35.0, 60.0, 0.0))
        vp.notify_pathtracer_interactive(geometry_changed=False)
        vp.repaint()
        app.processEvents()
        arr_drag = _grab_rgb(vp)
        assert arr_drag.mean() > 15.0, f"RTX drag render too dark: {arr_drag.mean():.2f}"

        # Simulate mouseReleaseEvent + graph re-cook delivering a new Usd.Stage with committed light rotation
        ev_rel = QMouseEvent(QEvent.MouseButtonRelease, QPointF(150, 150), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        vp.mouseReleaseEvent(ev_rel)
        stage_cooked = _build_lit_stage(rot_y=60.0)
        vp.set_stage(stage_cooked)
        vp._on_pt_interactive_idle()

        # Render several progressive + OIDN frames after commit
        for _ in range(6):
            vp.repaint()
            app.processEvents()

        err = int(GL.glGetError())
        assert err == 0, f"GL error after RTX light gizmo commit: {err}"
        optix = getattr(vp.pathtracer, "_optix_engine", None)
        if optix is not None:
            assert not bool(getattr(optix, "_failed", False)), "OptiX engine entered _failed state!"

        arr_after = _grab_rgb(vp)
        assert not np.isnan(arr_after).any(), "NaN detected in framebuffer after RTX light gizmo commit!"
        assert arr_after.mean() > 15.0, (
            f"BLACK SCREEN after RTX Light Gizmo mouseReleaseEvent + stage cook! "
            f"mean={arr_after.mean():.2f} (init={arr_init.mean():.2f}, drag={arr_drag.mean():.2f})"
        )
        print(
            f"RTX_GIZMO_LIGHT_COMMIT_OK init={arr_init.mean():.2f} drag={arr_drag.mean():.2f} after={arr_after.mean():.2f}"
        )
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()


if __name__ == "__main__":
    test_rtx_light_gizmo_rotate_commit_not_black()
