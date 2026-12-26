"""Tests for Phase 2.4: UsdSkel skinning, Skeleton wireframe, and timeline playback."""

import unittest
from pathlib import Path
import numpy as np
from pxr import Usd

from usd_composer.renderer import UsdStageGLRenderer


class TestUsdSkel(unittest.TestCase):
    def test_test_skel_asset_skinning_and_playback(self):
        asset_path = Path(__file__).resolve().parent.parent / "assets" / "test_skel.usda"
        self.assertTrue(asset_path.exists(), "assets/test_skel.usda should exist")

        stage = Usd.Stage.Open(str(asset_path))
        self.assertIsNotNone(stage)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=1.0)

        # Skeleton wireframe should be in light_batches
        skel_batches = [lb for lb in renderer.light_batches if lb.light_type == "Skeleton"]
        self.assertEqual(len(skel_batches), 1)
        self.assertEqual(skel_batches[0].prim_path, "/World/SkelCharacter/Rig")
        self.assertGreater(len(skel_batches[0].wire_lines), 0)

        # Skinned mesh should be tracked in _deforming_mesh_paths
        self.assertIn("/World/SkelCharacter/Body", renderer._deforming_mesh_paths)

        body_batches = [b for b in renderer.batches if b.prim_path == "/World/SkelCharacter/Body"]
        self.assertEqual(len(body_batches), 1)
        verts_f1 = body_batches[0].vertices.copy()
        skel_f1 = skel_batches[0].wire_lines.copy()

        # Scrub to frame 16 (peak bend) via fast-path refresh_from_stage_at_time
        renderer.show_skeletons = True
        ok = renderer.refresh_from_stage_at_time(stage, time_code=16.0)
        self.assertTrue(ok)

        verts_f16 = body_batches[0].vertices
        skel_f16 = skel_batches[0].wire_lines

        # Both skinned mesh vertices and skeleton wireframe must deform noticeably
        self.assertGreater(float(np.max(np.abs(verts_f16 - verts_f1))), 0.1)
        self.assertGreater(float(np.max(np.abs(skel_f16 - skel_f1))), 0.1)

    def test_human_female_walk_skel_shoes_blendshapes_and_mute_tpose(self):
        hf_path = Path(__file__).resolve().parent.parent / "assets" / "HumanFemale" / "HumanFemale.walk.usd"
        if not hf_path.exists():
            self.skipTest("HumanFemale/HumanFemale.walk.usd not present")

        stage = Usd.Stage.Open(str(hf_path))
        renderer = UsdStageGLRenderer()
        self.assertFalse(renderer.show_skeletons)
        renderer.rebuild_from_stage(stage, time_code=105.0)

        by_path = {b.prim_path: b for b in renderer.batches}
        body = by_path["/HumanFemale_Group/HumanFemale/Geom/Body/Body_sbdv"]
        shoe = by_path["/HumanFemale_Group/ShoesHumanFlats/Geom/LShoe/Body/ShoeBody_sbdv"]
        sock = by_path["/HumanFemale_Group/SocksHuman/Geom/LSock/AnkleSock_sbdv"]

        # All skinned meshes must share the Skeleton's transform_matrix & skel_path
        self.assertEqual(body.skel_path, "/HumanFemale_Group/Rig/Skel")
        self.assertEqual(shoe.skel_path, "/HumanFemale_Group/Rig/Skel")
        self.assertEqual(sock.skel_path, "/HumanFemale_Group/Rig/Skel")
        self.assertTrue(np.allclose(body.transform_matrix, shoe.transform_matrix, atol=1e-5))
        self.assertTrue(np.allclose(body.transform_matrix, sock.transform_matrix, atol=1e-5))

        anim_verts = body.vertices.copy()

        # Muting SkelAnim (OFF in Scene Graph) must snap character back to T-Pose
        renderer.set_locally_muted_prims({"/HumanFemale_Group/SkelAnim"})
        tpose_verts = body.vertices.copy()
        self.assertGreater(float(np.max(np.abs(anim_verts - tpose_verts))), 1.0)

        # Unmuting restores animated pose
        renderer.set_locally_muted_prims(set())
        restored_verts = body.vertices.copy()
        self.assertTrue(np.allclose(anim_verts, restored_verts, atol=1e-5))

    def test_transform_node_rotates_referenced_skelroot_animation(self):
        hf_path = Path(__file__).resolve().parent.parent / "assets" / "HumanFemale" / "HumanFemale.walk.usd"
        if not hf_path.exists():
            self.skipTest("HumanFemale/HumanFemale.walk.usd not present")

        from usd_composer.core.graph import NodeGraph
        from usd_composer.core.evaluator import Evaluator
        from usd_composer.nodes import discover_nodes, NodeRegistry

        discover_nodes()
        graph = NodeGraph()
        ref = NodeRegistry.create("reference")
        xform = NodeRegistry.create("transform")
        ref.set_param_value("asset_path", str(hf_path))
        ref.set_param_value("prim_path", "/World/ref1")
        xform.set_param_value("prim_path", "/World/ref1")
        xform.set_param_value("rotate", [-90.0, 0.0, 0.0])

        graph.add_node(ref)
        graph.add_node(xform)
        graph.connect(ref.id, "output", xform.id, "input")

        stage = Evaluator(graph).evaluate_to_node(xform.id, time_code=101.0)
        self.assertIsNotNone(stage)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=101.0)
        body = next(b for b in renderer.batches if b.prim_path == "/World/ref1/HumanFemale/Geom/Body/Body_sbdv")
        y_101 = float(body.transform_matrix[3, 1])
        z_101 = float(body.transform_matrix[3, 2])

        renderer.refresh_from_stage_at_time(stage, time_code=129.0)
        y_129 = float(body.transform_matrix[3, 1])
        z_129 = float(body.transform_matrix[3, 2])

        # With -90 deg X rotation prepended, walking moves horizontally along +Z, not downwards along -Y
        self.assertAlmostEqual(y_101, y_129, places=3)
        self.assertGreater(z_129 - z_101, 50.0)


if __name__ == "__main__":
    unittest.main()
