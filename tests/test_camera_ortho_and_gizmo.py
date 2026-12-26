"""
Unit tests for CameraNode, true Orthographic projection, Camera frustum rendering,
planar Gizmo handles (XY, XZ, YZ), snapping system, and parent-to-world transform compensation.
"""

import math
import unittest
import numpy as np
from pxr import Usd, Sdf, UsdGeom, Gf

from usd_composer.core.graph import NodeGraph
from usd_composer.nodes.primitive.camera import CameraNode
from usd_composer.nodes.primitive.transform import TransformNode
from usd_composer.core.xform_utils import build_houdini_transform_matrix
from usd_composer.nodes.primitive.primitive import PrimitiveNode
from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.gl_renderer import LightVisualizer, UsdStageGLRenderer
from usd_composer.ui.viewport.gizmo import TransformGizmo, GizmoMode, CoordSpace


class TestCameraNode(unittest.TestCase):
    def test_camera_node_cook_perspective(self):
        graph = NodeGraph()
        cam_node = CameraNode(name="cam1")
        graph.add_node(cam_node)
        cam_node.set_parameter("translate", (1.0, 2.0, 5.0))
        cam_node.set_parameter("focal_length", 35.0)
        cam_node.set_parameter("projection", "perspective")
        cam_node.set_parameter("near_clip", 0.05)
        cam_node.set_parameter("far_clip", 5000.0)

        stage, layer = cam_node.cook(None, None)
        self.assertIsNotNone(stage)
        prim = stage.GetPrimAtPath("/cameras/cam1")
        self.assertTrue(prim.IsValid())
        self.assertTrue(prim.IsA(UsdGeom.Camera))

        cam = UsdGeom.Camera(prim)
        self.assertEqual(cam.GetProjectionAttr().Get(), UsdGeom.Tokens.perspective)
        self.assertAlmostEqual(cam.GetFocalLengthAttr().Get(), 35.0, places=4)
        clips = cam.GetClippingRangeAttr().Get()
        self.assertAlmostEqual(clips[0], 0.05, places=4)
        self.assertAlmostEqual(clips[1], 5000.0, places=4)

        # Check transform op
        ops = cam.GetOrderedXformOps()
        self.assertTrue(len(ops) >= 1)
        mat = ops[0].Get()
        eye = mat.ExtractTranslation()
        self.assertAlmostEqual(eye[0], 1.0, places=4)
        self.assertAlmostEqual(eye[1], 2.0, places=4)
        self.assertAlmostEqual(eye[2], 5.0, places=4)

    def test_camera_node_cook_orthographic(self):
        graph = NodeGraph()
        cam_node = CameraNode(name="ortho_cam")
        graph.add_node(cam_node)
        cam_node.set_parameter("projection", "orthographic")

        stage, _ = cam_node.cook(None, None)
        prim = stage.GetPrimAtPath("/cameras/ortho_cam")
        self.assertTrue(prim.IsValid())
        cam = UsdGeom.Camera(prim)
        self.assertEqual(cam.GetProjectionAttr().Get(), UsdGeom.Tokens.orthographic)


class TestCameraControllerOrthoAndSync(unittest.TestCase):
    def test_orthographic_and_perspective_views(self):
        ctrl = CameraController()
        ctrl.set_view_perspective()
        self.assertFalse(ctrl.is_orthographic)
        self.assertEqual(ctrl.active_view_name, "Perspective")

        proj_persp = ctrl.get_projection_matrix(1.5)
        self.assertIsNotNone(proj_persp)

        ctrl.set_view_top()
        self.assertTrue(ctrl.is_orthographic)
        self.assertEqual(ctrl.active_view_name, "Top")

        proj_top = ctrl.get_projection_matrix(1.5)
        self.assertIsNotNone(proj_top)
        # In orthographic matrix, w component row 3 col 3 is 1.0, row 2 col 3 is 0.0
        # In perspective matrix, row 2 col 3 is -1.0
        self.assertAlmostEqual(proj_top[3][3], 1.0, places=4)
        self.assertAlmostEqual(proj_top[2][3], 0.0, places=4)
        self.assertAlmostEqual(proj_persp[2][3], -1.0, places=4)

    def test_sync_from_usd_camera(self):
        stage = Usd.Stage.CreateInMemory()
        cam_prim = UsdGeom.Camera.Define(stage, "/World/TestCam")
        cam_prim.CreateFocalLengthAttr().Set(85.0)
        cam_prim.CreateHorizontalApertureAttr().Set(24.0)
        cam_prim.CreateClippingRangeAttr().Set(Gf.Vec2f(0.2, 8000.0))
        cam_prim.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)

        mat = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.0, 5.0, 15.0))
        cam_prim.AddTransformOp().Set(mat)

        ctrl = CameraController()
        success = ctrl.sync_from_usd_camera(cam_prim.GetPrim())
        self.assertTrue(success)
        self.assertEqual(ctrl.active_camera_path, "/World/TestCam")
        self.assertAlmostEqual(ctrl.near_clip, 0.2, places=4)
        self.assertAlmostEqual(ctrl.far_clip, 8000.0, places=4)

        eye = ctrl.get_eye_position()
        self.assertAlmostEqual(eye[0], 0.0, places=3)
        self.assertAlmostEqual(eye[1], 5.0, places=3)
        self.assertAlmostEqual(eye[2], 15.0, places=3)


class TestCameraFrustumVisualization(unittest.TestCase):
    def test_make_camera_frustum(self):
        wire = LightVisualizer.make_camera_frustum(fl=50.0, hap=20.955, vap=15.2908, sz=0.6)
        self.assertIsInstance(wire, np.ndarray)
        self.assertEqual(wire.dtype, np.float32)
        self.assertEqual(wire.shape[1], 3)
        self.assertTrue(len(wire) >= 24)


class TestGizmoPlanarHandlesAndSnapping(unittest.TestCase):
    def test_planar_handles_hit_test(self):
        gizmo = TransformGizmo()
        gizmo.mode = GizmoMode.TRANSLATE
        gizmo.coord_space = CoordSpace.WORLD
        gizmo.world_position = Gf.Vec3d(0, 0, 0)
        gizmo.set_transform(np.eye(4, dtype=np.float32))

        camera_eye = Gf.Vec3d(0, 0, 10)
        scale = gizmo.compute_screen_scale(camera_eye)

        # Ray towards point (0.2 * scale, 0.2 * scale, 0) on the XY plane
        ray_origin = Gf.Vec3d(0.25 * scale, 0.25 * scale, 5.0)
        ray_dir = Gf.Vec3d(0, 0, -1)
        hit = gizmo.test_hit(ray_origin, ray_dir, camera_eye)
        self.assertEqual(hit, "XY")

        # Ray towards point (0.25 * scale, 0, 0.25 * scale) on XZ plane
        camera_eye_y = Gf.Vec3d(0, 10, 0)
        ray_origin_xz = Gf.Vec3d(0.25 * scale, 5.0, 0.25 * scale)
        ray_dir_xz = Gf.Vec3d(0, -1, 0)
        hit_xz = gizmo.test_hit(ray_origin_xz, ray_dir_xz, camera_eye_y)
        self.assertEqual(hit_xz, "XZ")

        # Ray towards point (0, 0.25 * scale, 0.25 * scale) on YZ plane
        camera_eye_x = Gf.Vec3d(10, 0, 0)
        ray_origin_yz = Gf.Vec3d(5.0, 0.25 * scale, 0.25 * scale)
        ray_dir_yz = Gf.Vec3d(-1, 0, 0)
        hit_yz = gizmo.test_hit(ray_origin_yz, ray_dir_yz, camera_eye_x)
        self.assertEqual(hit_yz, "YZ")

    def test_snapping_properties(self):
        gizmo = TransformGizmo()
        self.assertFalse(gizmo.snap_enabled)
        gizmo.snap_enabled = True
        gizmo.snap_translate = 0.5
        gizmo.snap_rotate = 45.0
        gizmo.snap_scale = 0.25

        self.assertTrue(gizmo.snap_enabled)
        self.assertEqual(gizmo.snap_translate, 0.5)
        self.assertEqual(gizmo.snap_rotate, 45.0)
        self.assertEqual(gizmo.snap_scale, 0.25)


class TestParentToWorldCompensation(unittest.TestCase):
    def test_world_to_parent_compensation_calculation(self):
        # Suppose /World is rotated 90 degrees around Y axis
        # A child under /World at local position (0, 0, 0)
        stage = Usd.Stage.CreateInMemory()
        world_prim = UsdGeom.Xform.Define(stage, "/World")
        # Rotate 90 deg around Y: (X -> -Z, Z -> X)
        m_world = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 90.0))
        world_prim.AddTransformOp().Set(m_world)

        child_prim = UsdGeom.Xform.Define(stage, "/World/Child")
        child_op = child_prim.AddTransformOp()
        child_op.Set(Gf.Matrix4d(1.0))

        # Test parent-to-world
        p_to_w = child_prim.ComputeParentToWorldTransform(Usd.TimeCode.Default())
        w_to_p = p_to_w.GetInverse()

        # If user drags along World X by +2.0 units:
        world_delta = Gf.Vec3d(2.0, 0.0, 0.0)
        # Transforming world delta to parent:
        parent_delta = w_to_p.TransformDir(world_delta)

        # Since /World rotates Y by +90 deg:
        # local Z -> world X. So moving in world +X must correspond to local +Z!
        self.assertAlmostEqual(parent_delta[0], 0.0, places=4)
        self.assertAlmostEqual(parent_delta[1], 0.0, places=4)
        self.assertAlmostEqual(parent_delta[2], 2.0, places=4)

        # Applying this to child local transform:
        child_local_mat = Gf.Matrix4d().SetTranslate(parent_delta)
        child_op.Set(child_local_mat)

        # Verifying child's resulting world position:
        child_world_mat = child_prim.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        child_world_pos = child_world_mat.ExtractTranslation()
        self.assertAlmostEqual(child_world_pos[0], 2.0, places=4)
        self.assertAlmostEqual(child_world_pos[1], 0.0, places=4)
        self.assertAlmostEqual(child_world_pos[2], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
