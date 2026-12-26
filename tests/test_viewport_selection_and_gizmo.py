import unittest
import numpy as np
from pxr import Usd, UsdGeom, UsdLux, Gf, Sdf
from PySide6.QtWidgets import QApplication, QCheckBox
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent

from usd_composer.ui.main_window import ComposerMainWindow
from usd_composer.nodes import NodeRegistry
from usd_composer.ui.viewport.gizmo import GizmoMode


class TestViewportSelectionAndGizmo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = ComposerMainWindow()

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()

    def test_show_menu_items_and_defaults(self):
        """Test Show menu toggles, bounding box default False, and relocated Dome Light background."""
        vp = self.win.viewport_3d
        self.assertFalse(vp.renderer.show_bboxes, "Bounding box must be False (off) by default.")
        self.assertTrue(vp.show_grid, "Grid must be True by default.")
        self.assertTrue(vp.renderer.show_selection_highlight, "Selection highlight must be True by default.")

        # Verify all show menu labels
        action_labels = []
        for act in vp.show_menu.actions():
            w = act.defaultWidget()
            if w:
                for child in w.children():
                    if hasattr(child, "text") and child.text():
                        action_labels.append(child.text())

        self.assertIn("Grid", action_labels)
        self.assertIn("Meshes", action_labels)
        self.assertIn("Lights", action_labels)
        self.assertIn("Textures", action_labels)
        self.assertIn("Bounding Boxes", action_labels)
        self.assertIn("Selection Highlight", action_labels)
        self.assertIn("Dome Light As Background", action_labels)

        # Verify Dome Light as Background is NO LONGER in Lighting menu
        lighting_labels = [act.text() for act in vp.lighting_menu.actions() if act.text()]
        self.assertNotIn("Dome Light as Background", lighting_labels)

    def test_triangle_picking_ignores_empty_bbox_volume(self):
        """Test that clicking empty space inside an object's bounding box does NOT select the mesh."""
        cube = NodeRegistry.create("cube", name="cube1")
        cube.set_param_value("prim_path", "/World/cube1")
        cube.set_param_value("size", 2.0)  # Extents: [-1, -1, -1] to [1, 1, 1]
        self.win.graph.add_node(cube)
        self.win.graph.set_display_node(cube.id)
        self.win._cook_graph()

        vp = self.win.viewport_3d
        self.assertEqual(len(vp.renderer.batches), 1)

        # 1. Ray aiming at center of cube face -> must hit
        ray_hit = Gf.Ray(Gf.Vec3d(0.0, 0.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0))
        self.assertEqual(vp.renderer.pick_prim(ray_hit), "/World/cube1")

        # 2. Ray aiming outside cube (e.g. at (2.0, 2.0, 5.0)) -> must NOT hit
        ray_miss = Gf.Ray(Gf.Vec3d(2.0, 2.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0))
        self.assertIsNone(vp.renderer.pick_prim(ray_miss))

    def test_light_picking_and_direct_selection(self):
        """Test that light visualizers can be picked even when a larger mesh bounding box surrounds them."""
        # Cube with size 10 (bounding box [-5, -5, -5] to [5, 5, 5])
        cube = NodeRegistry.create("cube", name="cube1")
        cube.set_param_value("prim_path", "/World/cube1")
        cube.set_param_value("size", 10.0)
        self.win.graph.add_node(cube)

        # Light positioned above cube surface (y=6, above cube's y=5)
        light = NodeRegistry.create("spherelight", name="light1")
        light.set_param_value("prim_path", "/World/lights/light1")
        light.set_param_value("position", [0.0, 6.0, 0.0])
        self.win.graph.add_node(light)

        merge = NodeRegistry.create("merge", name="merge1")
        self.win.graph.add_node(merge)
        self.win.graph.connect(cube.id, "output", merge.id, "inputs")
        self.win.graph.connect(light.id, "output", merge.id, "inputs")

        self.win.graph.set_display_node(merge.id)
        self.win._cook_graph()

        vp = self.win.viewport_3d
        self.assertEqual(len(vp.renderer.light_batches), 1)

        # Ray aiming directly at light position (0, 6, 0) from z=15
        ray = Gf.Ray(Gf.Vec3d(0.0, 6.0, 15.0), Gf.Vec3d(0.0, 0.0, -1.0))
        hit_prim = vp.renderer.pick_prim(ray)
        # Must pick the light, not the cube's bounding box!
        self.assertEqual(hit_prim, "/World/lights/light1")

        # Ray aiming in empty space near the light (y=7.5 is 1.5 units away from light at y=6.0)
        # Must NOT select the light!
        ray_miss_light = Gf.Ray(Gf.Vec3d(0.0, 7.5, 15.0), Gf.Vec3d(0.0, 0.0, -1.0))
        self.assertIsNone(vp.renderer.pick_prim(ray_miss_light))

    def test_gizmo_rotation_euler_accumulation_no_gimbal_flip(self):
        """Test that rotating gizmo past 90 degrees on Y axis does NOT flip X and Z to 180 and accumulates past 360."""
        vp = self.win.viewport_3d
        vp.gizmo.mode = GizmoMode.ROTATE
        vp.gizmo.active_axis = "Y"
        vp.gizmo.is_dragging = True

        # Start from (0, 0, 0)
        vp._gizmo_drag_start_rot = Gf.Vec3d(0.0, 0.0, 0.0)
        vp._gizmo_initial_mouse = QPoint(100, 100)

        # 1. Rotate Y by 120 degrees (dx = 240, dy = 0 -> deg_delta = 120)
        event120 = QMouseEvent(
            QMouseEvent.MouseMove,
            QPoint(340, 100),
            Qt.NoButton,
            Qt.LeftButton,
            Qt.NoModifier
        )
        vp.mouseMoveEvent(event120)

        cur_rot = vp._gizmo_current_rot
        self.assertAlmostEqual(cur_rot[0], 0.0, places=2, msg="X axis must stay 0, not flip to 180!")
        self.assertAlmostEqual(cur_rot[1], 120.0, places=2, msg="Y axis must be 120 degrees!")
        self.assertAlmostEqual(cur_rot[2], 0.0, places=2, msg="Z axis must stay 0, not flip to 180!")

        # 2. Rotate Y past full circle: 400 degrees (dx = 800, dy = 0 -> deg_delta = 400)
        event400 = QMouseEvent(
            QMouseEvent.MouseMove,
            QPoint(900, 100),
            Qt.NoButton,
            Qt.LeftButton,
            Qt.NoModifier
        )
        vp.mouseMoveEvent(event400)

        cur_rot400 = vp._gizmo_current_rot
        self.assertAlmostEqual(cur_rot400[0], 0.0, places=2, msg="X axis must stay 0!")
        self.assertAlmostEqual(cur_rot400[1], 400.0, places=2, msg="Y axis must accumulate to 400 degrees, not wrap!")
        self.assertAlmostEqual(cur_rot400[2], 0.0, places=2, msg="Z axis must stay 0!")


if __name__ == "__main__":
    unittest.main()
