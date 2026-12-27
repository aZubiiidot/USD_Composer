"""
Tests for extensible node auto-discovery, 1-file node plugin isolation (BaseNode capability hooks
+ ParamType.BUTTON + default SVG fallback), and renderer/viewport compatibility re-exports.
"""

import unittest
from unittest.mock import patch
from pxr import Usd, Sdf
from PySide6.QtWidgets import QApplication, QPushButton

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.nodes import discover_nodes, NodeRegistry
from usd_composer.nodes.base import BaseNode, NodeAction
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.node_editor.node_item import NodeItem
from usd_composer.renderer import UsdStageGLRenderer as NewRenderer
from usd_composer.ui.viewport import GLViewportWidget
from usd_composer.ui.viewport.gl_renderer import UsdStageGLRenderer as CompatRenderer
from usd_composer.ui.viewport.hydra_viewport import HydraViewport as CompatViewport


app = QApplication.instance() or QApplication([])


class _DummyPluginNode(BaseNode):
    """Simulates a 1-file custom node plugin using only BaseNode capability hooks."""

    node_type = "_test_dummy_plugin"
    display_name = "Dummy Plugin"
    category = "Utility"
    icon_name = "nonexistent_custom_icon"

    def __init__(self, name: str = "dummy1", node_id=None):
        super().__init__(name=name, node_id=node_id)
        self.action_triggered = False

    def _init_parameters(self):
        self.add_parameter(Parameter(name="prim_path", param_type=ParamType.STRING, label="Prim Path", default="/DummyPrim"))
        self.add_parameter(Parameter(name="run_btn", param_type=ParamType.BUTTON, label="Run Action", default=None))

    def get_actions(self):
        return [NodeAction(name="run_btn", label="Run Action")]

    def execute_action(self, action_name: str, context=None):
        if action_name == "run_btn":
            self.action_triggered = True
            return True, "Triggered"
        return False, "Unknown"

    def execute(self, inputs, time_code=0.0):
        layer = Sdf.Layer.CreateAnonymous()
        stage = Usd.Stage.Open(layer)
        return stage, layer


class TestArchitectureAndNodePlugin(unittest.TestCase):
    def test_discover_nodes_registers_all_builtin_types(self):
        discover_nodes()
        registered = set(NodeRegistry._registry.keys())
        expected = {
            "assign_material", "camera", "capsule", "cone", "configure_layer",
            "configure_primitive", "cube", "cylinder", "cylinderlight", "disklight",
            "distantlight", "domelight", "material_library", "merge", "plane",
            "primitive", "python_script", "rectlight", "reference", "rop_usd",
            "sphere", "spherelight", "sublayer", "transform", "set_variant",
        }
        missing = expected - registered
        self.assertEqual(missing, set(), f"Missing auto-discovered node types: {missing}")

    def test_single_file_plugin_node_isolation(self):
        NodeRegistry.register(_DummyPluginNode)
        try:
            graph = NodeGraph()
            node = NodeRegistry.create("_test_dummy_plugin", name="plugin1")
            graph.add_node(node)

            # 1. NodeEditor item uses default SVG fallback without errors
            item = NodeItem(node)
            self.assertIsNotNone(item)

            # 2. ParameterPanel renders ParamType.BUTTON and dispatches execute_action
            panel = ParameterPanel()
            panel.set_node(node)
            btn = panel.param_widgets.get("run_btn")
            self.assertIsInstance(btn, QPushButton)
            with patch("usd_composer.ui.parameters.parameter_panel.QMessageBox.information") as mock_info:
                btn.click()
                mock_info.assert_called_once()
            self.assertTrue(node.action_triggered)

            # 3. Evaluator cooks cleanly
            ev = Evaluator(graph)
            stage = ev.evaluate_to_node(node.id)
            self.assertIsNotNone(stage)
        finally:
            NodeRegistry._registry.pop("_test_dummy_plugin", None)

    def test_compatibility_reexports_and_dead_code_cleanup(self):
        self.assertIs(CompatRenderer, NewRenderer)
        self.assertIs(CompatViewport, GLViewportWidget)
        with self.assertRaises(ModuleNotFoundError):
            import usd_composer.ui.viewport.viewport_options  # noqa: F401

    def test_e2e_nodes_d_menu_viewport_render_and_gizmo(self):
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtGui import QMouseEvent, QWheelEvent
        from usd_composer.ui.main_window import ComposerMainWindow

        discover_nodes()
        win = ComposerMainWindow()
        win.resize(800, 600)
        win.show()
        app.processEvents()
        try:
            # 1. All 26 built-in nodes instantiate, select, and cook without NameError/ImportError
            for ntype in sorted(NodeRegistry._registry.keys()):
                node = NodeRegistry.create(ntype, name=f"e2e_{ntype}")
                win.graph.add_node(node)
                win.graph.display_node_id = node.id
                win._on_node_selected(node.id)
                win._cook_graph()
                app.processEvents()

            # 2. Viewport 'D' menu opens and handles mouse/wheel events cleanly
            vp = win.viewport_3d
            vp._toggle_display_settings_panel()
            app.processEvents()
            panel = vp._display_settings_panel
            self.assertIsNotNone(panel)
            self.assertTrue(panel.isVisible())
            panel.mousePressEvent(
                QMouseEvent(QMouseEvent.MouseButtonPress, QPoint(10, 10), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            )
            panel.mouseMoveEvent(
                QMouseEvent(QMouseEvent.MouseMove, QPoint(20, 20), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            )
            panel.mouseReleaseEvent(
                QMouseEvent(QMouseEvent.MouseButtonRelease, QPoint(20, 20), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
            )
            panel.wheelEvent(
                QWheelEvent(QPoint(10, 10), QPoint(10, 10), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            )
            vp._toggle_display_settings_panel()
            app.processEvents()

            # 3. Cube + Transform render + gizmo + grid labels via grabFramebuffer
            win.graph.clear()
            cube = NodeRegistry.create("cube", name="cube1")
            xform = NodeRegistry.create("transform", name="xform1")
            win.graph.add_node(cube)
            win.graph.add_node(xform)
            win.graph.connect(cube.id, "output", xform.id, "input")
            win.graph.display_node_id = xform.id
            win._cook_graph()
            win._on_node_selected(xform.id)
            img = vp.grabFramebuffer()
            self.assertFalse(img.isNull())
            self.assertGreater(len(vp.renderer.batches), 0)
            self.assertIsNotNone(vp.selected_prim_path)
        finally:
            win._skip_close_save_prompt = True
            win.close()
            app.processEvents()
