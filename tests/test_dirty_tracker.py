"""Tests for Milestone 1.2: Usd.Notice.ObjectsChanged StageDeltaTracker and incremental viewport updates."""

import unittest
from unittest.mock import patch
from pxr import Usd, UsdGeom, UsdLux, Gf

from usd_composer.renderer.dirty_tracker import DirtyBits, StageDeltaTracker
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget


class TestStageDeltaTracker(unittest.TestCase):
    def test_notice_classification_light_xform_points_resync(self):
        st = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(st, "/World/Box")
        t_op = cube.AddTranslateOp()
        mesh = UsdGeom.Mesh.Define(st, "/World/Deform")
        mesh.CreatePointsAttr([(-1, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        sun = UsdLux.DistantLight.Define(st, "/World/Sun")
        sun.CreateIntensityAttr(1.0)

        tracker = StageDeltaTracker()
        tracker.attach(st)
        try:
            sun.GetIntensityAttr().Set(5.0)
            bits, prims = tracker.consume()
            self.assertEqual(bits, DirtyBits.LIGHT)
            self.assertIn("/World/Sun", prims)

            t_op.Set(Gf.Vec3d(3.0, 0.0, 0.0))
            bits, prims = tracker.consume()
            self.assertEqual(bits, DirtyBits.XFORM)
            self.assertIn("/World/Box", prims)

            mesh.GetPointsAttr().Set([(-1, 1, 0), (1, 1, 0), (0, 2, 0)])
            bits, prims = tracker.consume()
            self.assertEqual(bits, DirtyBits.POINTS)
            self.assertIn("/World/Deform", prims)

            UsdGeom.Sphere.Define(st, "/World/NewSphere")
            bits, _ = tracker.consume()
            self.assertTrue(bool(bits & DirtyBits.RESYNC))
        finally:
            tracker.detach()

    def test_viewport_incremental_light_and_xform_skip_full_rebuild_and_preserve_rtx_bvh(self):
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        st = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(st, "/World/Box")
        t_op = cube.AddTranslateOp()
        sun = UsdLux.DistantLight.Define(st, "/World/Sun")
        sun.CreateIntensityAttr(2.0)

        vp = GLViewportWidget()
        vp.resize(200, 160)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("RTX")
            vp.repaint()
            app.processEvents()

            pt = vp.pathtracer
            orig_sig = pt._uploaded_geom_sig
            self.assertIsNotNone(orig_sig)
            orig_batch_id = id(vp.renderer.batches[0])
            orig_scene_rev = vp.renderer._scene_revision

            with patch.object(vp.renderer, "rebuild_from_stage", wraps=vp.renderer.rebuild_from_stage) as spy_rebuild:
                # 1. Direct stage light edit caught via Usd.Notice in paintGL (no rebuild_from_stage!)
                sun.GetIntensityAttr().Set(8.5)
                vp.repaint()
                app.processEvents()
                self.assertEqual(spy_rebuild.call_count, 0)
                self.assertEqual(id(vp.renderer.batches[0]), orig_batch_id)
                self.assertEqual(vp.renderer._scene_revision, orig_scene_rev)
                self.assertAlmostEqual(vp.renderer.scene_lights[0].intensity, 8.5, places=3)
                self.assertEqual(pt._uploaded_geom_sig, orig_sig)
                self.assertFalse(pt._scene_dirty)

                # 2. set_stage(same_stage) after xform edit updates incrementally without rebuild_from_stage!
                t_op.Set(Gf.Vec3d(4.0, 1.0, 0.0))
                vp.set_stage(st)
                self.assertEqual(spy_rebuild.call_count, 0)
                self.assertEqual(id(vp.renderer.batches[0]), orig_batch_id)
                self.assertAlmostEqual(float(vp.renderer.batches[0].transform_matrix[3, 0]), 4.0, places=4)
        finally:
            vp.cleanup_gl()
            vp.close()


if __name__ == "__main__":
    unittest.main()
