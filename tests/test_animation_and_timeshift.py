"""
Unit tests for Phase 2.1: Animation playback, Deforming Mesh in-place updates,
TimeShiftNode, and assets/test_animation.usda validation.
"""

import os
import unittest
import numpy as np
from pxr import Usd, UsdGeom

from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import discover_nodes, NodeRegistry
from usd_composer.renderer import UsdStageGLRenderer


class TestAnimationAndTimeShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover_nodes()

    def test_test_animation_usda_loads_and_refreshes_in_place(self):
        usda_path = os.path.join("assets", "test_animation.usda")
        self.assertTrue(os.path.exists(usda_path), f"Missing test asset: {usda_path}")

        stage = Usd.Stage.Open(usda_path)
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 1.0)

        self.assertIn("/AnimTest/WaveMesh", renderer._deforming_mesh_paths)
        cube_idx = renderer._batch_index_by_path["/AnimTest/OrbitCube"][0]
        wave_idx = renderer._batch_index_by_path["/AnimTest/WaveMesh"][0]

        cube_mat_f1 = renderer.batches[cube_idx].transform_matrix.copy()
        wave_verts_f1 = renderer.batches[wave_idx].vertices.copy()

        ok = renderer.refresh_from_stage_at_time(stage, 25.0)
        self.assertTrue(ok)

        cube_mat_f25 = renderer.batches[cube_idx].transform_matrix
        wave_verts_f25 = renderer.batches[wave_idx].vertices

        self.assertFalse(np.allclose(cube_mat_f1, cube_mat_f25))
        self.assertFalse(np.allclose(wave_verts_f1, wave_verts_f25))

    def test_time_shift_node_offset_scale_freeze(self):
        usda_path = os.path.join("assets", "test_animation.usda")
        graph = NodeGraph()
        sub = NodeRegistry.create("sublayer", name="sub1")
        sub.set_param_value("file_path", usda_path)
        ts = NodeRegistry.create("time_shift", name="ts1")
        graph.add_node(sub)
        graph.add_node(ts)
        graph.connect(sub.id, "output", ts.id, "input")
        ev = Evaluator(graph)

        # Offset +10 frames: frame 11 on output == frame 1 on input
        ts.set_param_value("mode", "Offset")
        ts.set_param_value("offset", 10.0)
        stage_off = ev.evaluate_to_node(ts.id)
        in_stage = Usd.Stage.Open(usda_path)
        t_in_1 = UsdGeom.Xformable(in_stage.GetPrimAtPath("/AnimTest/OrbitCube")).ComputeLocalToWorldTransform(1.0)
        t_out_11 = UsdGeom.Xformable(stage_off.GetPrimAtPath("/AnimTest/OrbitCube")).ComputeLocalToWorldTransform(11.0)
        self.assertTrue(np.allclose(np.array(t_in_1), np.array(t_out_11), atol=1e-4))

        # Freeze at frame 30: frame 1 and frame 80 on output both equal frame 30 on input
        ts.set_param_value("mode", "Freeze")
        ts.set_param_value("frame", 30.0)
        graph._mark_node_and_downstream_dirty(ts.id)
        stage_frz = ev.evaluate_to_node(ts.id)
        t_in_30 = UsdGeom.Xformable(in_stage.GetPrimAtPath("/AnimTest/OrbitCube")).ComputeLocalToWorldTransform(30.0)
        t_frz_1 = UsdGeom.Xformable(stage_frz.GetPrimAtPath("/AnimTest/OrbitCube")).ComputeLocalToWorldTransform(1.0)
        t_frz_80 = UsdGeom.Xformable(stage_frz.GetPrimAtPath("/AnimTest/OrbitCube")).ComputeLocalToWorldTransform(80.0)
        self.assertTrue(np.allclose(np.array(t_in_30), np.array(t_frz_1), atol=1e-4))
        self.assertTrue(np.allclose(np.array(t_in_30), np.array(t_frz_80), atol=1e-4))
