"""Tests for Phase 2.2: Native USD Instancing, UsdGeom.PointInstancer, ConfigurePrimitive instanceable, and InstancerNode."""

import unittest
from pathlib import Path
from pxr import Gf, Usd, UsdGeom

from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import NodeRegistry, discover_nodes
from usd_composer.renderer import UsdStageGLRenderer


class TestInstancing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover_nodes()

    def test_test_instancing_asset_extraction(self):
        asset_path = Path(__file__).resolve().parent.parent / "assets" / "test_instancing.usda"
        if not asset_path.exists():
            self.skipTest("assets/test_instancing.usda not present")

        stage = Usd.Stage.Open(str(asset_path))
        self.assertIsNotNone(stage)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=1.0)

        # Native instances: 6 pillars * 3 subprims (Base, Shaft, Cap) = 18 instances across 3 prototype batches
        def _count_instances(batches, fallback_single: int = 0) -> int:
            total = 0
            for b in batches:
                mats = getattr(b, "instance_matrices", None)
                total += len(mats) if mats is not None else fallback_single
            return total

        native_batches = [
            b for b in renderer.batches if b.prim_path.startswith("/World/NativeInstances/")
        ]
        self.assertEqual(len(native_batches), 3)
        self.assertEqual(_count_instances(native_batches, fallback_single=1), 18)
        # Identical prototypes across the 6 pillars should share geom_key (3 unique keys)
        native_geom_keys = {b.geom_key for b in native_batches}
        self.assertEqual(len(native_geom_keys), 3)

        # PointInstancer: 4*5 = 20 positions minus 2 invisibleIds ([6, 13]) = 18 visible instances across 3 prototype batches
        pi_batches = [
            b for b in renderer.batches if b.instancer_path == "/World/PointInstancer"
        ]
        self.assertEqual(len(pi_batches), 3)
        self.assertEqual(_count_instances(pi_batches), 18)
        # 3 prototypes -> 3 shared geom_keys
        pi_geom_keys = {b.geom_key for b in pi_batches}
        self.assertEqual(len(pi_geom_keys), 3)

        # Prototype children under /World/PointInstancer/Prototypes must NOT be double-rendered
        proto_origin_batches = [
            b
            for b in renderer.batches
            if b.instancer_path is None and b.prim_path.startswith("/World/PointInstancer/Prototypes")
        ]
        self.assertEqual(len(proto_origin_batches), 0)

        # Local mute (Scene Graph V -> OFF) on CubeProto must mute all CubeProto instances
        renderer.set_locally_muted_prims({"/World/PointInstancer/Prototypes/CubeProto"})
        cube_muted = [b for b in pi_batches if b.prototype_path == "/World/PointInstancer/Prototypes/CubeProto"]
        other_unmuted = [b for b in pi_batches if b.prototype_path != "/World/PointInstancer/Prototypes/CubeProto"]
        self.assertGreater(len(cube_muted), 0)
        cube_muted_instances = _count_instances(cube_muted)
        self.assertEqual(cube_muted_instances, 6)
        self.assertTrue(all(renderer._is_batch_locally_muted(b) for b in cube_muted))
        self.assertTrue(all(not renderer._is_batch_locally_muted(b) for b in other_unmuted))
        renderer.set_locally_muted_prims(set())

        # USD visibility=invisible on CubeProto must also omit CubeProto instances
        cube_prim = stage.GetPrimAtPath("/World/PointInstancer/Prototypes/CubeProto")
        UsdGeom.Imageable(cube_prim).MakeInvisible()
        renderer.rebuild_from_stage(stage, time_code=1.0)
        pi_after_hide = [b for b in renderer.batches if b.instancer_path == "/World/PointInstancer"]
        self.assertEqual(len(pi_after_hide), 3 - len(cube_muted))
        self.assertEqual(_count_instances(pi_after_hide), 18 - cube_muted_instances)

    def test_configure_primitive_set_instanceable(self):
        graph = NodeGraph()
        cube = NodeRegistry.create("cube")
        cfg = NodeRegistry.create("configure_primitive")
        self.assertIsNotNone(cube)
        self.assertIsNotNone(cfg)

        cfg.set_param_value("prim_path", "/World/geo/cube1")
        cfg.set_param_value("set_kind", False)
        cfg.set_param_value("set_transform", False)
        cfg.set_param_value("set_instanceable", True)
        cfg.set_param_value("instanceable", True)

        graph.add_node(cube)
        graph.add_node(cfg)
        graph.connect(cube.id, "output", cfg.id, "input")

        evaluator = Evaluator(graph)
        stage = evaluator.evaluate_to_node(cfg.id, time_code=1.0)
        self.assertIsNotNone(stage)
        prim = stage.GetPrimAtPath("/World/geo/cube1")
        self.assertTrue(prim.IsValid())
        self.assertTrue(prim.IsInstanceable())

    def test_instancer_node_patterns_and_render(self):
        graph = NodeGraph()
        cube = NodeRegistry.create("cube")
        inst = NodeRegistry.create("instancer")
        self.assertIsNotNone(cube)
        self.assertIsNotNone(inst)

        graph.add_node(cube)
        graph.add_node(inst)
        graph.connect(cube.id, "output", inst.id, "input")

        # Grid 3x4 = 12 instances
        inst.set_param_value("prim_path", "/World/instancer1")
        inst.set_param_value("prototype_paths", "/cube")
        inst.set_param_value("pattern", "Grid")
        inst.set_param_value("count_x", 3)
        inst.set_param_value("count_z", 4)
        inst.set_param_value("random_yaw", True)
        inst.set_param_value("scale_min", 0.5)
        inst.set_param_value("scale_max", 1.5)

        evaluator = Evaluator(graph)
        stage = evaluator.evaluate_to_node(inst.id, time_code=1.0)
        self.assertIsNotNone(stage)
        pi_prim = stage.GetPrimAtPath("/World/instancer1")
        self.assertTrue(pi_prim.IsValid())
        self.assertTrue(pi_prim.IsA(UsdGeom.PointInstancer))

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=1.0)
        pi_batches = [b for b in renderer.batches if b.instancer_path == "/World/instancer1"]
        self.assertEqual(len(pi_batches), 1)
        self.assertEqual(len(pi_batches[0].instance_matrices), 12)

        # Circle 7 instances
        inst.set_param_value("pattern", "Circle")
        inst.set_param_value("count_x", 7)
        stage = evaluator.evaluate_to_node(inst.id, time_code=1.0)
        renderer.rebuild_from_stage(stage, time_code=1.0)
        pi_batches = [b for b in renderer.batches if b.instancer_path == "/World/instancer1"]
        self.assertEqual(len(pi_batches), 1)
        self.assertEqual(len(pi_batches[0].instance_matrices), 7)

        # Random 9 instances
        inst.set_param_value("pattern", "Random")
        inst.set_param_value("count_x", 9)
        stage = evaluator.evaluate_to_node(inst.id, time_code=1.0)
        renderer.rebuild_from_stage(stage, time_code=1.0)
        pi_batches = [b for b in renderer.batches if b.instancer_path == "/World/instancer1"]
        self.assertEqual(len(pi_batches), 1)
        self.assertEqual(len(pi_batches[0].instance_matrices), 9)


if __name__ == "__main__":
    unittest.main()
