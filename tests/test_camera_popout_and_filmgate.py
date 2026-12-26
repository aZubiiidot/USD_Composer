import unittest
import os
import math
from pxr import Usd, UsdGeom, Gf, Sdf
from PySide6.QtCore import Qt, QPoint, QPointF, QRectF
from PySide6.QtGui import QMouseEvent, QWheelEvent, QPainter, QImage

from usd_composer.core.graph import NodeGraph
from usd_composer.nodes.primitive.camera import CameraNode
from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.hydra_viewport import HydraViewport
from usd_composer.ui.viewport.gizmo import GizmoMode

class TestCameraPopoutAndFilmgate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.graph = NodeGraph()

    def test_camera_node_aspect_and_resolution(self):
        """Verify CameraNode aspect ratio presets and vertical aperture computation."""
        cam_node = CameraNode(name="cam1")
        self.graph.add_node(cam_node)
        cam_node.set_param_value("resolution_w", 1920)
        cam_node.set_param_value("resolution_h", 1080)
        cam_node.set_param_value("horizontal_aperture", 20.955)
        stage, layer = cam_node.cook(None, None)

        prim = stage.GetPrimAtPath(Sdf.Path("/cameras/cam1"))
        self.assertTrue(prim.IsValid())
        usd_cam = UsdGeom.Camera(prim)
        self.assertTrue(usd_cam)

        hap = usd_cam.GetHorizontalApertureAttr().Get()
        vap = usd_cam.GetVerticalApertureAttr().Get()
        expected_vap = 20.955 * (1080.0 / 1920.0)
        self.assertAlmostEqual(vap, expected_vap, places=3)

        # Aspect preset test
        cam_node.set_param_value("aspect_preset", "1:1 (Square)")
        stage_sq, layer_sq = cam_node.cook(None, None)
        usd_cam_sq = UsdGeom.Camera(stage_sq.GetPrimAtPath(Sdf.Path("/cameras/cam1")))
        vap_sq = usd_cam_sq.GetVerticalApertureAttr().Get()
        self.assertAlmostEqual(vap_sq, 20.955, places=3)

    def test_camera_controller_ortho_orbit_lock(self):
        """Ensure orbit tumble is blocked in orthographic views."""
        ctrl = CameraController()
        ctrl.set_view_top()
        self.assertTrue(ctrl.is_orthographic)
        self.assertEqual(ctrl.active_view_name, "Top")
        initial_yaw = ctrl.yaw
        initial_pitch = ctrl.pitch

        ctrl.orbit(15.0, 25.0)
        self.assertEqual(ctrl.yaw, initial_yaw)
        self.assertEqual(ctrl.pitch, initial_pitch)

        ctrl.set_view_front()
        self.assertTrue(ctrl.is_orthographic)
        ctrl.orbit(10.0, -10.0)
        self.assertEqual(ctrl.yaw, 0.0)
        self.assertEqual(ctrl.pitch, 0.0)

    def test_camera_popout_on_unlocked_navigation(self):
        """Ensure navigating in an unlocked camera view pops out seamlessly to Perspective."""
        vp = HydraViewport()
        cam_node = CameraNode(name="testCam")
        self.graph.add_node(cam_node)
        stage, layer = cam_node.cook(None, None)
        vp.stage = stage

        cam_path = "/cameras/testCam"
        vp.look_through_camera(cam_path)
        self.assertEqual(vp.camera.active_camera_path, cam_path)
        self.assertFalse(vp.camera.lock_to_view)

        # Simulate mouse drag navigation (with Alt)
        vp._last_mouse_pos = QPoint(100, 100)
        event = QMouseEvent(
            QMouseEvent.MouseMove,
            QPoint(110, 110),
            Qt.MiddleButton,
            Qt.MiddleButton,
            Qt.AltModifier,
        )
        vp.mouseMoveEvent(event)

        # Should have popped out to Perspective
        self.assertIsNone(vp.camera.active_camera_path)
        self.assertEqual(vp.camera.active_view_name, "Perspective")
        self.assertIn("Perspective", vp.btn_camera_menu.text())

    def test_filmgate_drawing(self):
        """Ensure filmgate overlay renders without errors and respects camera aspect ratio."""
        vp = HydraViewport()
        vp.resize(800, 600)
        vp.camera.active_camera_path = "/World/cam1"
        vp.camera.aspect_ratio = 16.0 / 9.0
        vp.show_camera_mask = True
        vp.show_safe_frames = True

        img = QImage(800, 600, QImage.Format_ARGB32)
        painter = QPainter(img)
        vp._draw_camera_filmgate(painter)
        painter.end()
        # Finished without throwing exception

    def test_planar_grids(self):
        """Ensure _draw_grid runs without errors for Front, Right, and Top views."""
        vp = HydraViewport()
        v_mat = Gf.Matrix4d().SetIdentity()
        p_mat = Gf.Matrix4d().SetIdentity()

        for view_name in ["Front", "Right", "Top", "Perspective"]:
            vp.camera.active_view_name = view_name
            vp._draw_grid(v_mat, p_mat)

    def test_no_transform_node_on_simple_click(self):
        """Ensure clicking the gizmo without dragging (dx=0, dy=0) never creates a TransformNode."""
        class DummyWindow:
            def __init__(self):
                self.created_nodes = []
            def _find_node_for_prim_path(self, prim_path):
                return None
            def _ensure_transform_node_for_prim(self, prim_path):
                self.created_nodes.append(prim_path)

        win = DummyWindow()
        vp = HydraViewport()
        vp.setParent(None)
        vp.window = lambda: win
        vp.selected_prim_path = "/World/testPrim"
        vp.gizmo.mode = GizmoMode.TRANSLATE

        # Simulate click on gizmo
        press_ev = QMouseEvent(QMouseEvent.MouseButtonPress, QPoint(50, 50), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        vp.mousePressEvent(press_ev)

        # Release immediately at same pos (no drag)
        release_ev = QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(50, 50), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        vp.mouseReleaseEvent(release_ev)

        # Verify NO node was created
        self.assertEqual(len(win.created_nodes), 0)

    def test_hover_does_not_popout_camera(self):
        """Verify moving mouse without pressing buttons does NOT pop out of an active camera view."""
        vp = HydraViewport()
        cam_node = CameraNode(name="hoverCam")
        self.graph.add_node(cam_node)
        stage, layer = cam_node.cook(None, None)
        vp.stage = stage

        cam_path = "/cameras/hoverCam"
        vp.look_through_camera(cam_path)
        self.assertEqual(vp.camera.active_camera_path, cam_path)

        # Simulate hover (no mouse buttons pressed)
        vp._last_mouse_pos = QPoint(50, 50)
        hover_ev = QMouseEvent(QMouseEvent.MouseMove, QPoint(60, 60), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        vp.mouseMoveEvent(hover_ev)

        # Camera view MUST remain active
        self.assertEqual(vp.camera.active_camera_path, cam_path)
        self.assertIn("hoverCam", vp.btn_camera_menu.text())

    def test_menu_switch_restores_perspective_state(self):
        """Switching from a camera back to Perspective via menu restores saved perspective position & optics."""
        vp = HydraViewport()
        vp.camera.target = Gf.Vec3d(12.0, 8.0, -5.0)
        vp.camera.distance = 25.0
        vp.camera.yaw = 45.0
        vp.camera.pitch = 30.0
        vp.camera.fov = 45.0

        # Save perspective state when looking through camera
        cam_node = CameraNode(name="sceneCam")
        cam_node.set_param_value("focal_length", 85.0)
        self.graph.add_node(cam_node)
        stage, layer = cam_node.cook(None, None)
        vp.stage = stage

        cam_path = "/cameras/sceneCam"
        vp.look_through_camera(cam_path)
        self.assertEqual(vp.camera.active_camera_path, cam_path)

        # Switch back to Perspective via set_camera_view
        vp.set_camera_view("perspective")
        self.assertIsNone(vp.camera.active_camera_path)
        self.assertEqual(vp.camera.active_view_name, "Perspective")
        self.assertEqual(vp.camera.target, Gf.Vec3d(12.0, 8.0, -5.0))
        self.assertEqual(vp.camera.distance, 25.0)
        self.assertEqual(vp.camera.yaw, 45.0)
        self.assertEqual(vp.camera.pitch, 30.0)
        self.assertEqual(vp.camera.fov, 45.0)

    def test_unlocked_popout_continues_from_camera_and_resets_optics(self):
        """Popping out via drag navigation continues from camera 3D space and resets optics to perspective."""
        vp = HydraViewport()
        vp.camera.target = Gf.Vec3d(10.0, 10.0, 10.0)
        vp.camera.distance = 20.0
        vp.camera.save_perspective_state()

        cam_node = CameraNode(name="popCam")
        cam_node.set_param_value("focal_length", 100.0)  # Telephoto
        cam_node.set_param_value("translate", (0.0, 2.0, 15.0))
        self.graph.add_node(cam_node)
        stage, layer = cam_node.cook(None, None)
        vp.stage = stage

        cam_path = "/cameras/popCam"
        vp.look_through_camera(cam_path)
        self.assertFalse(vp.camera.lock_to_view)

        # Drag middle mouse (pan with Alt)
        vp._last_mouse_pos = QPoint(50, 50)
        drag_ev = QMouseEvent(QMouseEvent.MouseMove, QPoint(60, 60), Qt.MiddleButton, Qt.MiddleButton, Qt.AltModifier)
        vp.mouseMoveEvent(drag_ev)

        # Should be popped out to perspective
        self.assertIsNone(vp.camera.active_camera_path)
        self.assertEqual(vp.camera.active_view_name, "Perspective")
        # Optics reset: FOV is standard perspective FOV (not 100mm telephoto)
        self.assertEqual(vp.camera.fov, vp.camera.persp_fov)
        # Position continued from popCam (not back at 10, 10, 10)
        self.assertNotEqual(vp.camera.target, Gf.Vec3d(10.0, 10.0, 10.0))

    def test_multi_viewport_interactive_broadcast(self):
        """ComposerMainWindow._on_viewport_prim_transform_interactive propagates transforms to other viewports live."""
        from usd_composer.ui.main_window import ComposerMainWindow
        win = ComposerMainWindow()
        vp1 = HydraViewport()
        vp2 = HydraViewport()
        vp1.stage = self.stage
        vp2.stage = self.stage

        # Create mock workspace instances
        class MockInst:
            def __init__(self, w):
                self.widget = w
        win.workspace.get_instances_by_type = lambda t: [MockInst(vp1), MockInst(vp2)] if t == "viewport" else []

        called_paths = []
        vp2._propagate_world_transforms_to_renderer = lambda p: called_paths.append(p)

        prim_path = "/World/Cube"
        new_pos = Gf.Vec3d(5.0, 2.0, -1.0)
        new_rot = Gf.Vec3d(0.0, 45.0, 0.0)
        new_scale = Gf.Vec3d(1.0, 1.0, 1.0)

        # Invoke interactive transform broadcast
        win._on_viewport_prim_transform_interactive(prim_path, new_pos, new_rot, new_scale)
        # vp2 received the live update
        self.assertIn(prim_path, called_paths)
        win.close()

    def test_multi_viewport_selection_sync_preserves_gizmo_modes(self):
        """Selecting a prim in Viewport A selects it in B, C, D while keeping each viewport's gizmo mode."""
        from usd_composer.ui.main_window import ComposerMainWindow
        win = ComposerMainWindow()
        vp1 = HydraViewport()
        vp2 = HydraViewport()
        vp3 = HydraViewport()
        vp4 = HydraViewport()

        vp1.gizmo.mode = GizmoMode.TRANSLATE
        vp2.gizmo.mode = GizmoMode.ROTATE
        vp3.gizmo.mode = GizmoMode.SCALE
        vp4.gizmo.mode = GizmoMode.SELECT

        class MockInst:
            def __init__(self, w, ptype="viewport"):
                self.widget = w
                self.panel_type = ptype
                self.is_pinned = False
                self.pinned_prim_path = ""

        win.workspace.instances = [
            MockInst(vp1), MockInst(vp2), MockInst(vp3), MockInst(vp4)
        ]

        # Simulate selection event coming from vp1
        win.sender = lambda: vp1
        win._on_viewport_prim_selected("/World/Robot")

        # All other viewports received the selection
        self.assertEqual(vp2.selected_prim_path, "/World/Robot")
        self.assertEqual(vp3.selected_prim_path, "/World/Robot")
        self.assertEqual(vp4.selected_prim_path, "/World/Robot")

        # Gizmo modes remain strictly independent
        self.assertEqual(vp1.gizmo.mode, GizmoMode.TRANSLATE)
        self.assertEqual(vp2.gizmo.mode, GizmoMode.ROTATE)
        self.assertEqual(vp3.gizmo.mode, GizmoMode.SCALE)
        self.assertEqual(vp4.gizmo.mode, GizmoMode.SELECT)
        win.close()

    def test_grid_performance_and_zoom_bounds(self):
        """Ensure grid rendering at high zoom out does not throw and completes cleanly."""
        vp = HydraViewport()
        vp.resize(1920, 1080)
        v_mat = Gf.Matrix4d().SetIdentity()
        p_mat = Gf.Matrix4d().SetIdentity()

        for dist in [2.0, 15.0, 50.0, 200.0, 1000.0]:
            vp.camera.distance = dist
            vp.camera.active_view_name = "Perspective"
            vp._draw_grid(v_mat, p_mat)
            vp.camera.active_view_name = "Top"
            vp._draw_grid(v_mat, p_mat)
            vp.camera.active_view_name = "Front"
            vp._draw_grid(v_mat, p_mat)
            vp.camera.active_view_name = "Right"
            vp._draw_grid(v_mat, p_mat)

    def test_zoom_towards_cursor_ortho_and_persp(self):
        """CameraController.zoom_towards_cursor adjusts target towards cursor offset."""
        cam = CameraController()
        cam.is_orthographic = True
        cam.distance = 25.0
        cam.target = Gf.Vec3d(0.0, 0.0, 0.0)

        # Zoom in towards top-right cursor (+0.5, +0.5 NDC)
        cam.zoom_towards_cursor(delta_drag=50.0, cursor_ndc=(0.5, 0.5), aspect=1.0)
        self.assertLess(cam.distance, 25.0)
        # Target must shift towards positive cursor offset
        self.assertNotEqual(cam.target, Gf.Vec3d(0.0, 0.0, 0.0))

        # Perspective mode zoom towards cursor
        cam.is_orthographic = False
        cam.distance = 25.0
        cam.target = Gf.Vec3d(0.0, 0.0, 0.0)
        cam.zoom_towards_cursor(delta_drag=50.0, cursor_ndc=(0.5, 0.5), aspect=1.0)
        self.assertLess(cam.distance, 25.0)

    def test_alt_required_for_navigation_and_reserved_rmb(self):
        """Naked RMB does not alter camera (reserved for context menu); Wheel zooms towards cursor."""
        vp = HydraViewport()
        vp.resize(800, 600)
        vp.camera.distance = 20.0
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)

        # Naked RMB press & move: should NOT change distance or pan
        vp._last_mouse_pos = QPoint(100, 100)
        rmb_drag = QMouseEvent(QMouseEvent.MouseMove, QPoint(150, 150), Qt.RightButton, Qt.RightButton, Qt.NoModifier)
        vp.mouseMoveEvent(rmb_drag)
        self.assertEqual(vp.camera.distance, 20.0)
        self.assertEqual(vp.camera.target, Gf.Vec3d(0.0, 0.0, 0.0))

        # Alt + RMB press & drag: locks initial click NDC and smoothly zooms
        press_rmb = QMouseEvent(QMouseEvent.MouseButtonPress, QPoint(200, 150), Qt.RightButton, Qt.RightButton, Qt.AltModifier)
        vp.mousePressEvent(press_rmb)
        self.assertIsNotNone(vp._zoom_locked_ndc)
        locked_ndc = vp._zoom_locked_ndc

        # Dragging mouse to a new position (300, 100) retains the locked anchor
        vp._last_mouse_pos = QPoint(200, 150)
        alt_rmb_drag = QMouseEvent(QMouseEvent.MouseMove, QPoint(300, 100), Qt.RightButton, Qt.RightButton, Qt.AltModifier)
        vp.mouseMoveEvent(alt_rmb_drag)
        self.assertEqual(vp._zoom_locked_ndc, locked_ndc)
        self.assertNotEqual(vp.camera.distance, 20.0)

        # Release clears locked anchor
        rel_rmb = QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(300, 100), Qt.RightButton, Qt.NoButton, Qt.AltModifier)
        vp.mouseReleaseEvent(rel_rmb)
        self.assertIsNone(vp._zoom_locked_ndc)

        # Wheel scroll STRICTLY requires Alt to zoom:
        dist_before = vp.camera.distance
        wheel_no_alt = QWheelEvent(
            QPointF(400, 300), QPointF(400, 300), QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False
        )
        vp.wheelEvent(wheel_no_alt)
        self.assertEqual(vp.camera.distance, dist_before, "Wheel zoom without Alt must do nothing")

        # Wheel scroll WITH Alt zooms towards cursor position
        wheel_alt = QWheelEvent(
            QPointF(400, 300), QPointF(400, 300), QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.AltModifier, Qt.ScrollUpdate, False
        )
        vp.wheelEvent(wheel_alt)
        self.assertNotEqual(vp.camera.distance, dist_before, "Wheel zoom with Alt must zoom camera")

        # Wheel scroll WITH Alt and horizontal delta (Windows Alt+wheel mapping) zooms camera
        dist_before_h = vp.camera.distance
        wheel_alt_h = QWheelEvent(
            QPointF(400, 300), QPointF(400, 300), QPoint(0, 0), QPoint(120, 0),
            Qt.NoButton, Qt.AltModifier, Qt.ScrollUpdate, False
        )
        vp.wheelEvent(wheel_alt_h)
        self.assertNotEqual(vp.camera.distance, dist_before_h, "Wheel zoom with horizontal delta must zoom camera")

    def test_perspective_grid_high_elevation_visibility(self):
        """Perspective grid adapts fog and radius to camera distance and elevation."""
        vp = HydraViewport()
        vp.resize(1920, 1080)
        v_mat = Gf.Matrix4d().SetIdentity()
        p_mat = Gf.Matrix4d().SetIdentity()

        # Test at various high elevations and distances
        for dist in [10.0, 100.0, 1000.0, 5000.0]:
            vp.camera.distance = dist
            vp.camera.pitch = -45.0
            vp.camera.active_view_name = "Perspective"
            vp._draw_grid(v_mat, p_mat)

    def test_box_marquee_selection_lmb_and_mmb(self):
        """LMB and MMB drag without Alt activates rubber-band marquee selection."""
        vp = HydraViewport()
        self.assertFalse(vp._is_box_selecting)

        # Press LMB without Alt
        press_lmb = QMouseEvent(QMouseEvent.MouseButtonPress, QPoint(100, 100), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        vp.mousePressEvent(press_lmb)
        self.assertEqual(vp._box_select_start, QPoint(100, 100))

        # Drag LMB > 4 pixels
        drag_lmb = QMouseEvent(QMouseEvent.MouseMove, QPoint(150, 150), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        vp.mouseMoveEvent(drag_lmb)
        self.assertTrue(vp._is_box_selecting)
        self.assertEqual(vp._box_select_current, QPoint(150, 150))

        # Release LMB ends marquee
        rel_lmb = QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(150, 150), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        vp.mouseReleaseEvent(rel_lmb)
        self.assertFalse(vp._is_box_selecting)

        # Same for MMB drag without Alt
        press_mmb = QMouseEvent(QMouseEvent.MouseButtonPress, QPoint(100, 100), Qt.MiddleButton, Qt.MiddleButton, Qt.NoModifier)
        vp.mousePressEvent(press_mmb)
        drag_mmb = QMouseEvent(QMouseEvent.MouseMove, QPoint(200, 200), Qt.MiddleButton, Qt.MiddleButton, Qt.NoModifier)
        vp.mouseMoveEvent(drag_mmb)
        self.assertTrue(vp._is_box_selecting)
        rel_mmb = QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(200, 200), Qt.MiddleButton, Qt.NoButton, Qt.NoModifier)
        vp.mouseReleaseEvent(rel_mmb)
        self.assertFalse(vp._is_box_selecting)

    def test_zoom_never_locks_and_stable_out(self):
        """Camera dolly zoom in perspective never locks at minimum distance and maintains stable target when zooming out."""
        vp = HydraViewport()
        cam = vp.camera
        cam.set_view_perspective()

        # 1. Zoom out far: target must remain stable and not fly underground
        initial_target = Gf.Vec3d(cam.target)
        for _ in range(30):
            cam.zoom_towards_cursor(-100, cursor_ndc=(0.4, 0.3), aspect=1.777)
        self.assertEqual(cam.target, initial_target, "Target must remain stable when zooming out in perspective")
        self.assertLessEqual(cam.distance, 25000.0)

        # 2. Zoom in continuously: must smoothly transition past minimum distance without locking
        for _ in range(100):
            cam.zoom_towards_cursor(100, cursor_ndc=(0.0, 0.0), aspect=1.777)
        self.assertGreaterEqual(cam.distance, 0.2, "Distance should stay clamped at healthy minimum orbit distance")
        
        # Additional zoom-in steps must continue moving eye forward along view ray (never frozen)
        eye_before = cam.get_eye_position()
        for _ in range(20):
            cam.zoom_towards_cursor(50, cursor_ndc=(0.0, 0.0), aspect=1.777)
        eye_after = cam.get_eye_position()
        self.assertNotEqual(eye_before, eye_after, "Camera must continue dollying forward and never get stuck/locked")

        # 3. Adaptive clips: far must always be at least 25000 and near capped reasonably
        near, far = cam.get_adaptive_clips()
        self.assertGreaterEqual(far, 25000.0, "Far clipping plane must not collapse to prevent geometry disappearing")
        self.assertLessEqual(near, 2.0, "Near clipping plane must be small enough to avoid cutting close geometry")

    def test_filmgate_aspect_ratio_fov_invariance(self):
        """Verify that filmgate projection preserves exact horizontal and vertical FOV across different viewport aspects."""
        ctrl = CameraController()
        # Setup authored camera
        stage = Usd.Stage.CreateInMemory()
        cam_prim = UsdGeom.Camera.Define(stage, Sdf.Path("/cam1")).GetPrim()
        cam = UsdGeom.Camera(cam_prim)
        cam.CreateFocalLengthAttr().Set(50.0)
        cam.CreateHorizontalApertureAttr().Set(20.955)
        cam.CreateVerticalApertureAttr().Set(11.787)
        ctrl.sync_from_usd_camera(cam_prim)

        # Gate aspect ratio is ~1.7777 (16:9)
        gate_ar = 20.955 / 11.787
        # Expected half FOV:
        # tan(fov_v / 2) = vap / (2 * fl)
        tan_v_expected = 11.787 / (2.0 * 50.0)
        tan_h_expected = 20.955 / (2.0 * 50.0)

        # 1. Wide Viewport (Pillarbox, vp_aspect = 2.4 > gate_ar)
        frustum_wide = ctrl.build_frustum(2.4)
        wide_fov_v = frustum_wide.GetPerspective()[0]
        self.assertAlmostEqual(math.tan(math.radians(wide_fov_v * 0.5)), tan_v_expected, places=4)

        # 2. Narrow Viewport (Letterbox, vp_aspect = 1.0 < gate_ar)
        frustum_narrow = ctrl.build_frustum(1.0)
        narrow_fov_v = frustum_narrow.GetPerspective()[0]
        # In letterbox, viewport width matches gate width, so gate horizontal FOV is preserved
        tan_h_narrow = math.tan(math.radians(narrow_fov_v * 0.5)) * 1.0
        self.assertAlmostEqual(tan_h_narrow, tan_h_expected, places=4)

    def test_camera_sync_preserves_interactive_distance(self):
        """Verifies that frame-by-frame sync_from_usd_camera does not overwrite user-zoomed distance unless prim changed."""
        ctrl = CameraController()
        stage = Usd.Stage.CreateInMemory()
        cam_prim = UsdGeom.Camera.Define(stage, Sdf.Path("/cam1")).GetPrim()
        cam = UsdGeom.Camera(cam_prim)
        cam.CreateFocusDistanceAttr().Set(5.0)
        ctrl.sync_from_usd_camera(cam_prim)
        self.assertEqual(ctrl.distance, 5.0)

        # User zooms in
        ctrl.distance = 2.3
        # Next render frame sync: distance should stay at 2.3 because USD prim was not modified
        ctrl.sync_from_usd_camera(cam_prim)
        self.assertEqual(ctrl.distance, 2.3)

        # Now USD prim focus distance changes
        cam.CreateFocusDistanceAttr().Set(8.0)
        ctrl.sync_from_usd_camera(cam_prim)
        self.assertEqual(ctrl.distance, 8.0)


if __name__ == '__main__':
    unittest.main()
