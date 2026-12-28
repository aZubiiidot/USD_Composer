"""2027 Audit Coverage Tests: GraphViewportBridge, GizmoInteraction & SchemaCatalog.

Strictly synthetic / in-memory tests targeting under-tested UI bridge, gizmo math,
and USD schema catalog surfaces identified in docs/2027_audit/01_MASTER_AUDIT_AND_INVENTORY.md.
Production code bugs (if triggered) are asserted strictly without workarounds.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest
from types import SimpleNamespace

from PySide6.QtCore import QPoint, QRect, QTimer
from PySide6.QtGui import QUndoStack
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import usd_composer.nodes  # noqa: F401
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.schema_catalog import get_available_primitive_types
from usd_composer.core.stage_cache import StageCache
from usd_composer.nodes.base import NodeRegistry
from usd_composer.schemas.schema_registry import (
    apply_api_schema,
    ensure_plugins_registered,
    get_applied_api_schemas,
)
from usd_composer.ui.graph_viewport_bridge import GraphViewportBridgeMixin
from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.gizmo import CoordSpace, GizmoMode, TransformGizmo
from usd_composer.ui.viewport.gizmo_interaction import GizmoInteractionMixin


_APP = QApplication.instance() or QApplication(sys.argv[:1])


class _DummyWorkspace:
    def __init__(self):
        self.instances = []

    def get_instances_by_type(self, panel_type: str):
        return [i for i in self.instances if i.panel_type == panel_type]


class _BridgeHarness(GraphViewportBridgeMixin):
    """Minimal headless host for testing GraphViewportBridgeMixin logic directly."""

    def __init__(self):
        self.graph = NodeGraph()
        self.stage_cache = StageCache()
        self.evaluator = Evaluator(self.graph, self.stage_cache)
        self.undo_stack = QUndoStack()
        self.workspace = _DummyWorkspace()
        self.current_frame = 0.0
        self._active_selected_node_id = None
        self.fast_cook_calls = []
        self.full_cook_calls = 0
        self.node_scene = SimpleNamespace(
            selectedItems=lambda: [],
            node_items={},
            sync_from_graph=lambda: None,
        )

    def _cook_graph(self):
        self.full_cook_calls += 1

    def _cook_viewport_fast(self, node_id: str, material_only: bool = False):
        self.fast_cook_calls.append((node_id, material_only))


class _GizmoHost(GizmoInteractionMixin):
    """Minimal headless host exercising GizmoInteractionMixin ray, pivot, and marquee paths."""

    def __init__(self, stage: Usd.Stage, w: int = 400, h: int = 300):
        self.stage = stage
        self._w = w
        self._h = h
        self.current_time = 0.0
        self.selected_prim_path = None
        self.selected_prim_paths = []
        self.camera = CameraController()
        self.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        self.camera.distance = 10.0
        self.camera.yaw = 0.0
        self.camera.pitch = 0.0
        self.gizmo = TransformGizmo()
        self.gizmo.mode = GizmoMode.TRANSLATE
        self.gizmo.coord_space = CoordSpace.WORLD
        self.renderer = SimpleNamespace(batches=[])

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def window(self):
        return None


class TestSchemaCatalogAndRegistry(unittest.TestCase):
    def test_01_schema_catalog_returns_core_usd_prim_types(self):
        ensure_plugins_registered()
        types = get_available_primitive_types()
        self.assertIsInstance(types, list)
        self.assertGreater(len(types), 25)
        for expected in ("Xform", "Scope", "Mesh", "Cube", "Sphere", "Camera", "Material", "Shader", "PointInstancer"):
            self.assertIn(expected, types, f"Missing expected USD prim type '{expected}' in schema catalog")
        # Ensure sorted and deduplicated
        self.assertEqual(len(types), len(set(types)))

    def test_02_custom_usdcomposer_asset_api_schema_applies_cleanly(self):
        ensure_plugins_registered()
        stage = Usd.Stage.CreateInMemory()
        prim = UsdGeom.Xform.Define(stage, "/World/Asset").GetPrim()
        ok = apply_api_schema(prim, "USDComposerAssetAPI")
        self.assertTrue(ok)
        applied = get_applied_api_schemas()
        self.assertIn("USDComposerAssetAPI", applied)
        self.assertIn("USDComposerAssetAPI", list(prim.GetAppliedSchemas()))


class TestGraphViewportBridge(unittest.TestCase):
    def test_01_find_node_for_prim_path_exact_match_does_not_steal_child_to_parent(self):
        """P1-UI-5 regression check: dragging a child prim /World/Group/Child must NOT match parent /World/Group node."""
        h = _BridgeHarness()
        grp = NodeRegistry.create("primitive", name="grp1")
        grp.set_param_value("prim_paths", "/World/Group")
        h.graph.add_node(grp)
        h.graph.set_display_node(grp.id)

        # Exact match works
        self.assertIs(h._find_node_for_prim_path("/World/Group"), grp)
        # Child prim under /World/Group must NOT falsely resolve to parent PrimitiveNode!
        child_match = h._find_node_for_prim_path("/World/Group/ChildMesh")
        self.assertIsNone(
            child_match,
            f"Prefix-match bug: child prim '/World/Group/ChildMesh' wrongly matched parent node '{getattr(child_match, 'name', None)}'",
        )

    def test_02_interactive_parameter_routes_material_vs_displacement(self):
        """Interactive roughness scrub -> material_only=True; displacement scale scrub -> scheduled geometry cook."""
        h = _BridgeHarness()
        mlib = NodeRegistry.create("material_library", name="matlib1")
        h.graph.add_node(mlib)
        h.graph.set_display_node(mlib.id)

        b = mlib.material_network.create_builder("materialx", name="TestMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        out = next(n for n in b.nodes.values() if n.is_output_node)
        disp = b.add_node("mtlx:displacement", name="Disp1")
        b.connect(disp.id, "out", out.id, "displacement")

        # 1. Surface parameter scrub -> immediate material_only=True fast cook
        h.fast_cook_calls.clear()
        h._on_parameter_interactive_changed(surf.id, "specular_roughness", 0.35)
        self.assertEqual(h.fast_cook_calls, [(mlib.id, True)])

        # 2. Displacement parameter scrub -> coalesced QTimer without TypeError -> material_only=False
        h.fast_cook_calls.clear()
        try:
            with self.assertNoLogs("usd_composer.ui.graph_viewport_bridge", level="WARNING"):
                h._on_parameter_interactive_changed(disp.id, "scale", 0.12)
            self.assertEqual(h.fast_cook_calls, [], "Displacement scrub should coalesce on 16ms QTimer")
            self.assertEqual(getattr(h, "_disp_scrub_pending_gid", None), mlib.id)
            timer = getattr(h, "_disp_scrub_timer", None)
            self.assertIsInstance(timer, QTimer)
            self.assertTrue(timer.isActive())
            h._flush_displacement_interactive_cook()
            self.assertEqual(h.fast_cook_calls, [(mlib.id, False)])
        finally:
            timer = getattr(h, "_disp_scrub_timer", None)
            if timer is not None:
                timer.stop()


class TestGizmoInteraction(unittest.TestCase):
    def test_01_pick_ray_and_pivot_computation(self):
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/CubeA")
        xapi = UsdGeom.XformCommonAPI(cube)
        xapi.SetTranslate(Gf.Vec3d(2.0, 3.0, -1.0))
        xapi.SetPivot(Gf.Vec3f(0.5, 0.0, 0.0))

        host = _GizmoHost(stage)
        origin, direction = host._get_pick_ray(QPoint(200, 150))
        self.assertAlmostEqual(direction.GetLength(), 1.0, places=4)
        self.assertGreater(origin.GetLength(), 1.0)

        prim = stage.GetPrimAtPath("/World/CubeA")
        wmat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode(0.0))
        piv = host._compute_prim_pivot_world_position(prim, wmat)
        self.assertIsNotNone(piv)
        self.assertAlmostEqual(float(piv[0]), 2.5, places=4)
        self.assertAlmostEqual(float(piv[1]), 3.0, places=4)
        self.assertAlmostEqual(float(piv[2]), -1.0, places=4)

    def test_02_init_prim_transform_state_reads_nested_parent_world_matrix(self):
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/World/Parent")
        UsdGeom.XformCommonAPI(parent).SetTranslate(Gf.Vec3d(10.0, 0.0, 0.0))
        UsdGeom.XformCommonAPI(parent).SetRotate(Gf.Vec3f(0.0, 90.0, 0.0))
        child = UsdGeom.Cube.Define(stage, "/World/Parent/Child")
        UsdGeom.XformCommonAPI(child).SetTranslate(Gf.Vec3d(0.0, 2.0, 5.0))

        host = _GizmoHost(stage)
        host.selected_prim_path = "/World/Parent/Child"
        host._init_prim_transform_state()
        self.assertAlmostEqual(float(host._gizmo_drag_start_pos[1]), 2.0, places=4)
        self.assertAlmostEqual(float(host._gizmo_drag_start_pos[2]), 5.0, places=4)
        # Parent rotated +90 deg around Y maps local (0, 2, 5) -> world (10 + 5, 2, 0) = (15, 2, 0)
        self.assertAlmostEqual(float(host._gizmo_drag_start_world_pos[0]), 15.0, places=3)
        self.assertAlmostEqual(float(host._gizmo_drag_start_world_pos[1]), 2.0, places=3)
        self.assertAlmostEqual(float(host._gizmo_drag_start_world_pos[2]), 0.0, places=3)

    def test_03_transform_gizmo_hit_test_and_drag_plane(self):
        gizmo = TransformGizmo()
        gizmo.mode = GizmoMode.TRANSLATE
        gizmo.world_position = Gf.Vec3d(0.0, 0.0, 0.0)
        # Ray along -Z hitting X-axis handle
        eye = Gf.Vec3d(0.0, 0.0, 5.0)
        scale = gizmo.compute_screen_scale(eye)
        axis = gizmo.test_hit(Gf.Vec3d(scale * 0.6, 0.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0), eye)
        self.assertEqual(axis, "X")
        # Ray missing all axes returns None
        miss = gizmo.test_hit(Gf.Vec3d(50.0, 50.0, 5.0), Gf.Vec3d(0.0, 0.0, -1.0), eye)
        self.assertIsNone(miss)

    def test_04_single_apply_interactive_matrix_and_preserves_upstream_trs(self):
        """Regression test: _apply_interactive_matrix is defined once and preserves upstream TRS xformOps."""
        gizmo_path = os.path.join(ROOT, "usd_composer", "ui", "viewport", "gizmo_interaction.py")
        with open(gizmo_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=gizmo_path)

        defs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "GizmoInteractionMixin":
                defs = [
                    sub for sub in node.body
                    if isinstance(sub, ast.FunctionDef) and sub.name == "_apply_interactive_matrix"
                ]
        self.assertEqual(len(defs), 1, f"Expected single _apply_interactive_matrix definition, found {len(defs)}")

        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        xf.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))

        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 15.0, 0.0))

        host = _GizmoHost(stage)
        host.renderer = SimpleNamespace(
            batches=[],
            light_batches=[],
            scene_lights=[],
            set_prim_transform_matrix_exact=lambda *_a, **_kw: None,
            set_dome_rotation_matrix_from_world=lambda mat: setattr(host, "_dome_rot_mat", mat),
        )
        host.notify_pathtracer_interactive = lambda **kw: setattr(host, "_pt_notified", kw)

        # Applying op_suffix="transform2" must preserve upstream Translate/RotateXYZ/Scale ops
        delta_mat = Gf.Matrix4d().SetTranslate(Gf.Vec3d(5.0, 0.0, 0.0))
        host._apply_interactive_matrix("/World/Cube", delta_mat, op_suffix="transform2")

        op_names = [op.GetOpName() for op in xf.GetOrderedXformOps()]
        self.assertEqual(op_names[0], "xformOp:transform:transform2")
        self.assertIn("xformOp:translate", op_names)
        self.assertIn("xformOp:rotateXYZ", op_names)
        self.assertIn("xformOp:scale", op_names)
        self.assertEqual(xf.GetOrderedXformOps()[1].Get(), Gf.Vec3d(1.0, 2.0, 3.0))

        world_t = xf.ComputeLocalToWorldTransform(Usd.TimeCode(0.0)).ExtractTranslation()
        self.assertAlmostEqual(float(world_t[0]), 6.0, places=4)
        self.assertAlmostEqual(float(world_t[1]), 2.0, places=4)
        self.assertAlmostEqual(float(world_t[2]), 3.0, places=4)

        # DomeLight interactive matrix triggers _finalize_interactive_prim_xform dome sync & PT notice
        dome_mat = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 45.0))
        host._apply_interactive_matrix("/World/Dome", dome_mat, op_suffix="xform_dome")
        self.assertTrue(hasattr(host, "_dome_rot_mat"))
        self.assertFalse(host._pt_notified["geometry_changed"])


if __name__ == "__main__":
    unittest.main()
