"""Tests for Phase 2.3: UsdGeom.BasisCurves, UsdGeom.NurbsCurves, and UsdGeom.Points extraction."""

import unittest
from pathlib import Path
from pxr import Usd

from usd_composer.renderer import UsdStageGLRenderer


class TestCurvesAndPoints(unittest.TestCase):
    def test_test_curves_points_asset_extraction(self):
        asset_path = Path(__file__).resolve().parent.parent / "assets" / "test_curves_points.usda"
        if not asset_path.exists():
            self.skipTest("assets/test_curves_points.usda not present")

        stage = Usd.Stage.Open(str(asset_path))
        self.assertIsNotNone(stage)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=0.0)

        by_path = {b.prim_path: b for b in renderer.batches}

        expected_curves = [
            "/World/Curves/LinearZigZag",
            "/World/Curves/CubicCatmullRomSpiral",
            "/World/Curves/CubicBezierLoop",
            "/World/Curves/NurbsCurveRibbon",
        ]
        for p in expected_curves:
            self.assertIn(p, by_path, f"Missing curve batch: {p}")
            b = by_path[p]
            self.assertGreater(b.vertex_count, 0)
            self.assertGreater(b.face_count, 0)
            self.assertEqual(len(b.vertices), b.vertex_count)
            self.assertEqual(len(b.colors), b.vertex_count)
            self.assertGreater(len(b.wire_vertices), 0)

        # ParticleCloud: 120 points * 24 octahedron vertices = 2880 vertices
        self.assertIn("/World/Points/ParticleCloud", by_path)
        pts_batch = by_path["/World/Points/ParticleCloud"]
        self.assertEqual(pts_batch.vertex_count, 120 * 24)
        self.assertEqual(pts_batch.face_count, 120 * 8)
        self.assertEqual(len(pts_batch.colors), 120 * 24)
        # Verify per-point color gradient was preserved (not all identical)
        self.assertGreater(float(pts_batch.colors[:, 0].max() - pts_batch.colors[:, 0].min()), 0.5)


if __name__ == "__main__":
    unittest.main()
