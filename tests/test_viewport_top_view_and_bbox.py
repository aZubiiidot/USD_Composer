"""
Unit tests for Viewport Top View Gimbal-Lock Elimination, View Presets,
Orientation Tripod Projection, Bounding Box Purpose Caching, and GL Renderer AABB Updates.
"""

import unittest
import numpy as np
from pxr import Usd, UsdGeom, Sdf, Gf
from PySide6.QtWidgets import QApplication

from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.gl_renderer import UsdStageGLRenderer
from usd_composer.ui.viewport.hydra_viewport import HydraViewport
from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
from usd_composer.core.xform_utils import build_houdini_transform_matrix


app = QApplication.instance() or QApplication([])


class TestViewportTopViewAndBBox(unittest.TestCase):

    def test_camera_top_view_orthonormal_and_no_gimbal_lock(self):
        """Verify CameraController view matrix does not degenerate or skew diagonally at pitch 89.5."""
        cam = CameraController()
        cam.set_view_top()

        self.assertEqual(cam.yaw, 0.0)
        self.assertEqual(cam.pitch, 89.5)

        vm = cam.get_view_matrix()
        # View matrix must be orthonormal: determinant == 1.0
        self.assertAlmostEqual(vm.GetDeterminant(), 1.0, places=4)

        # In top view (yaw = 0, pitch = 89.5):
        # World +X must point directly screen right (cam X = +1, cam Y = 0)
        vx = vm.TransformDir(Gf.Vec3d.XAxis())
        self.assertAlmostEqual(vx[0], 1.0, places=4)
        self.assertAlmostEqual(vx[1], 0.0, places=4)

        # World +Y points towards the viewer (cam Z ~ 1.0, optical axis)
        vy = vm.TransformDir(Gf.Vec3d.YAxis())
        self.assertAlmostEqual(vy[2], 1.0, places=2)

        # World +Z points screen down (cam Y ~ -1.0)
        vz = vm.TransformDir(Gf.Vec3d.ZAxis())
        self.assertAlmostEqual(vz[1], -1.0, places=2)

    def test_camera_view_presets(self):
        """Verify camera view preset helper methods set expected yaw and pitch."""
        cam = CameraController()

        cam.set_view_perspective()
        self.assertEqual(cam.yaw, 45.0)
        self.assertEqual(cam.pitch, 30.0)

        cam.set_view_top()
        self.assertEqual(cam.yaw, 0.0)
        self.assertEqual(cam.pitch, 89.5)

        cam.set_view_front()
        self.assertEqual(cam.yaw, 0.0)
        self.assertEqual(cam.pitch, 0.0)

        cam.set_view_right()
        self.assertEqual(cam.yaw, 90.0)
        self.assertEqual(cam.pitch, 0.0)

    def test_hydra_viewport_set_camera_view(self):
        """Verify HydraViewport.set_camera_view switches camera angles properly."""
        from usd_composer.ui.viewport.hydra_viewport import HydraViewport
        vp = HydraViewport()
        vp.set_camera_view("top")
        self.assertEqual(vp.camera.pitch, 89.5)
        self.assertEqual(vp.camera.yaw, 0.0)

        vp.set_camera_view("front")
        self.assertEqual(vp.camera.pitch, 0.0)
        self.assertEqual(vp.camera.yaw, 0.0)

        vp.set_camera_view("right")
        self.assertEqual(vp.camera.yaw, 90.0)

        vp.set_camera_view("persp")
        self.assertEqual(vp.camera.yaw, 45.0)
        self.assertEqual(vp.camera.pitch, 30.0)

    def test_tripod_projection_vectors(self):
        """Verify camera space projection for orientation tripod matches 3D viewport axes."""
        cam = CameraController()
        cam.set_view_front()  # yaw = 0, pitch = 0

        vm = cam.get_view_matrix()
        vx = vm.TransformDir(Gf.Vec3d.XAxis())
        vy = vm.TransformDir(Gf.Vec3d.YAxis())
        vz = vm.TransformDir(Gf.Vec3d.ZAxis())

        # Front view: X is right, Y is up, Z is depth
        self.assertAlmostEqual(vx[0], 1.0, places=4)
        self.assertAlmostEqual(vy[1], 1.0, places=4)
        self.assertAlmostEqual(vz[2], 1.0, places=4)

    def test_details_panel_bounding_box_with_render_purpose(self):
        """Verify SceneGraphDetails includes render/proxy purpose prims and avoids FLT_MAX."""
        stage = Usd.Stage.CreateInMemory()
        xform = stage.DefinePrim("/Asset", "Xform")
        mesh_prim = stage.DefinePrim("/Asset/geo", "Mesh")
        mesh = UsdGeom.Mesh(mesh_prim)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.render)
        mesh.CreatePointsAttr([
            Gf.Vec3f(-2.0, 0.0, -1.0),
            Gf.Vec3f(3.0, 0.0, -1.0),
            Gf.Vec3f(3.0, 4.0, 2.0),
            Gf.Vec3f(-2.0, 4.0, 2.0),
        ])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

        panel = SceneGraphDetails()
        panel.set_stage(stage)
        panel.inspect_prim("/Asset")

        bbox_row = next((r for r in panel._current_rows_data if r["name"] == "World Bounding Box"), None)
        self.assertIsNotNone(bbox_row)
        # Must not contain 3.40282e+38 or FLT_MAX
        self.assertNotIn("3.40282", bbox_row["value"])
        self.assertIn("Min[-2", bbox_row["value"])
        self.assertIn("Max[3", bbox_row["value"])

    def test_gl_renderer_aabb_computation_and_transform_update(self):
        """Verify UsdStageGLRenderer calculates exact tight bounds and updates on set_prim_transform_matrix_exact."""
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/TestCube")
        cube.GetSizeAttr().Set(2.0)  # local bounds (-1, -1, -1) to (1, 1, 1)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 0.0)

        self.assertEqual(len(renderer.batches), 1)
        b = renderer.batches[0]

        # Initial bounds without transform: (-1, -1, -1) to (1, 1, 1)
        self.assertAlmostEqual(b.local_bbox_min[0], -1.0, places=3)
        self.assertAlmostEqual(b.local_bbox_max[0], 1.0, places=3)
        self.assertAlmostEqual(b.world_bbox_min[0], -1.0, places=3)
        self.assertAlmostEqual(b.world_bbox_max[0], 1.0, places=3)

        # Apply transformation: Translate by (10, 20, 30)
        new_mat = np.eye(4, dtype=np.float32)
        new_mat[3, 0] = 10.0
        new_mat[3, 1] = 20.0
        new_mat[3, 2] = 30.0

        renderer.set_prim_transform_matrix_exact("/World/TestCube", new_mat)

        # World bounds must update to (9, 19, 29) to (11, 21, 31)
        self.assertAlmostEqual(b.world_bbox_min[0], 9.0, places=3)
        self.assertAlmostEqual(b.world_bbox_min[1], 19.0, places=3)
        self.assertAlmostEqual(b.world_bbox_min[2], 29.0, places=3)
        self.assertAlmostEqual(b.world_bbox_max[0], 11.0, places=3)
        self.assertAlmostEqual(b.world_bbox_max[1], 21.0, places=3)
        self.assertAlmostEqual(b.world_bbox_max[2], 31.0, places=3)

    def test_camera_pan_in_top_view(self):
        """Verify that panning in top view moves across X and Z ground plane, not Y height."""
        cam = CameraController()
        cam.set_view_top()
        orig_target = Gf.Vec3d(cam.target)

        # Pan horizontally by 10 pixels
        cam.pan(10.0, 0.0)
        # Should change X, Y height stays nearly zero (< 0.01)
        self.assertAlmostEqual(cam.target[1], orig_target[1], places=2)
        self.assertNotEqual(cam.target[0], orig_target[0])

        # Reset and pan vertically by 10 pixels
        cam.target = Gf.Vec3d(orig_target)
        cam.pan(0.0, 10.0)
        # In top view, screen vertical corresponds to Z axis
        self.assertAlmostEqual(cam.target[1], orig_target[1], places=2)
        self.assertNotEqual(cam.target[2], orig_target[2])

    def test_ray_box_edges_intersect_closest_points(self):
        """Verify _ray_box_edges_intersect correctly unpacks 5-tuple from Gf.FindClosestPoints."""
        # Aim ray close to the top-right box edge (x=1.0, y=1.0, z from -1 to 1)
        ray = Gf.Ray(Gf.Vec3d(1.0, 1.05, 10), Gf.Vec3d(0, 0, -1))
        b_min = Gf.Vec3d(-1, -1, -1)
        b_max = Gf.Vec3d(1, 1, 1)
        # Should not raise ValueError: too many values to unpack (expected 3)
        t = UsdStageGLRenderer._ray_box_edges_intersect(ray, b_min, b_max, threshold=0.2)
        self.assertIsNotNone(t)
        self.assertAlmostEqual(t, 9.0, places=1)

    def test_hydra_viewport_camera_c_button(self):
        """Verify HydraViewport has btn_camera_menu and camera preset methods."""
        vp = HydraViewport()
        self.assertTrue(hasattr(vp, "btn_camera_menu"))
        self.assertIn("Perspective", vp.btn_camera_menu.text())

        # Test view switches
        vp.set_camera_view("top")
        self.assertIn("Top", vp.btn_camera_menu.text())
        self.assertAlmostEqual(vp.camera.pitch, 89.5, places=1)
        vp.set_camera_view("front")
        self.assertIn("Front", vp.btn_camera_menu.text())
        self.assertAlmostEqual(vp.camera.pitch, 0.0, places=1)
        self.assertAlmostEqual(vp.camera.yaw, 0.0, places=1)
        vp.set_camera_view("right")
        self.assertIn("Right", vp.btn_camera_menu.text())
        self.assertAlmostEqual(vp.camera.yaw, 90.0, places=1)
        vp.set_camera_view("persp")
        self.assertIn("Perspective", vp.btn_camera_menu.text())
        self.assertAlmostEqual(vp.camera.yaw, 45.0, places=1)

    def test_show_bboxes_no_attribute_error(self):
        """Verify show_bboxes uses batch.purpose / batch.prim_purpose without raising AttributeError."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/World/TestCube")

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 0.0)
        renderer.show_bboxes = True

        self.assertTrue(len(renderer.batches) > 0)
        b = renderer.batches[0]
        self.assertEqual(b.prim_purpose, b.purpose)

        # Mock render call setup to ensure no AttributeError 'prim_purpose' occurs
        try:
            for batch in renderer.batches:
                if batch.purpose not in renderer.active_purposes:
                    continue
                col = (1.0, 0.75, 0.25)
                # Ensure world_bbox_min and world_bbox_max are valid Gf.Vec3d
                self.assertIsInstance(batch.world_bbox_min, Gf.Vec3d)
                self.assertIsInstance(batch.world_bbox_max, Gf.Vec3d)
        except AttributeError as e:
            self.fail(f"Raised unexpected AttributeError: {e}")

    def test_pan_vertical_direction_inverted(self):
        """Verify dragging mouse downwards (+delta_y) moves target upwards (+cam_up)."""
        cam = CameraController()
        cam.set_view_perspective()
        orig_target = Gf.Vec3d(cam.target)

        # Dragging mouse down (+10 pixels) should move target in direction of +cam_up
        cam.pan(0.0, 10.0)
        self.assertGreater(cam.target[1], orig_target[1])


if __name__ == "__main__":
    unittest.main()
