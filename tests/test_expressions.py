"""
Unit tests for the Expression Engine ($OS, $LASTPRIM, etc.) and Node evaluation.
"""

import unittest
from usd_composer.core.graph import NodeGraph
from usd_composer.core.expressions import ExpressionEngine
from usd_composer.nodes.primitive.primitive import PrimitiveNode
from usd_composer.nodes.primitive.configure_primitive import ConfigurePrimitiveNode
from usd_composer.core.evaluator import Evaluator


class TestExpressions(unittest.TestCase):

    def setUp(self):
        self.graph = NodeGraph()
        self.evaluator = Evaluator(self.graph)

    def test_resolve_os(self):
        node = PrimitiveNode(name="ASSET")
        self.graph.add_node(node)

        # Basic $OS
        result = ExpressionEngine.resolve("$OS", node, self.graph)
        self.assertEqual(result, "ASSET")

        # In path
        result = ExpressionEngine.resolve("/$OS/geo", node, self.graph)
        self.assertEqual(result, "/ASSET/geo")

        # In node get_param_value
        node.set_param_value("prim_paths", "/$OS/model")
        self.assertEqual(node.get_param_value("prim_paths"), "/ASSET/model")
        # Raw value still intact
        self.assertEqual(node.get_param_value("prim_paths", evaluate=False), "/$OS/model")

    def test_resolve_lastprim_unconnected(self):
        node = PrimitiveNode(name="render")
        self.graph.add_node(node)

        # Unconnected $LASTPRIM should resolve to empty string
        result = ExpressionEngine.resolve("$LASTPRIM", node, self.graph)
        self.assertEqual(result, "")

        result = ExpressionEngine.resolve("$LASTPRIM/$OS", node, self.graph)
        self.assertEqual(result, "/render")

    def test_resolve_lastprim_connected(self):
        node1 = PrimitiveNode(name="ASSET")
        self.graph.add_node(node1)
        node1.set_param_value("prim_paths", "/World/geo")

        node2 = PrimitiveNode(name="render")
        self.graph.add_node(node2)
        node2.set_param_value("prim_paths", "$LASTPRIM/$OS")

        self.graph.connect(node1.id, "output", node2.id, "input")

        # $LASTPRIM from node1 should resolve to /World/geo
        self.assertEqual(ExpressionEngine.resolve("$LASTPRIM", node2, self.graph), "/World/geo")

        # $LASTPRIM/$OS should resolve to /World/geo/render
        self.assertEqual(ExpressionEngine.resolve("$LASTPRIM/$OS", node2, self.graph), "/World/geo/render")

    def test_chained_expressions_and_cooking(self):
        # node1: ASSET -> /ASSET/geo
        node1 = PrimitiveNode(name="ASSET")
        self.graph.add_node(node1)
        node1.set_param_value("prim_paths", "/$OS/geo")

        # node2: render -> $LASTPRIM/$OS -> /ASSET/geo/render
        node2 = PrimitiveNode(name="render")
        self.graph.add_node(node2)
        node2.set_param_value("prim_paths", "$LASTPRIM/$OS")
        self.graph.connect(node1.id, "output", node2.id, "input")

        # Evaluate stage at node2
        stage = self.evaluator.evaluate_to_node(node2.id)
        self.assertIsNotNone(stage)

        # Verify prims exist in the composed USD stage
        prim_asset = stage.GetPrimAtPath("/ASSET")
        self.assertTrue(prim_asset.IsValid())

        prim_geo = stage.GetPrimAtPath("/ASSET/geo")
        self.assertTrue(prim_geo.IsValid())

        prim_render = stage.GetPrimAtPath("/ASSET/geo/render")
        self.assertTrue(prim_render.IsValid())

    def test_node_rename_updates_expression(self):
        node1 = PrimitiveNode(name="ASSET")
        self.graph.add_node(node1)
        node1.set_param_value("prim_paths", "/$OS")

        self.assertEqual(node1.get_param_value("prim_paths"), "/ASSET")

        # Rename node
        node1.name = "HERO_CHAR"
        self.assertEqual(node1.get_param_value("prim_paths"), "/HERO_CHAR")

    def test_multi_prim_lastprim(self):
        node1 = PrimitiveNode(name="source")
        self.graph.add_node(node1)
        node1.set_param_value("prim_paths", "/World/geo/Box /World/geo/Sphere")

        node2 = PrimitiveNode(name="sub")
        self.graph.add_node(node2)
        node2.set_param_value("prim_paths", "$LASTPRIM/$OS")
        self.graph.connect(node1.id, "output", node2.id, "input")

        # Last prim from node1 is /World/geo/Sphere
        self.assertEqual(ExpressionEngine.resolve("$LASTPRIM", node2, self.graph), "/World/geo/Sphere")
        self.assertEqual(node2.get_param_value("prim_paths"), "/World/geo/Sphere/sub")

    def test_expression_line_edit_resolved_view_toggle(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])

        from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit
        node = PrimitiveNode(name="MyAsset")
        self.graph.add_node(node)

        edit = ExpressionLineEdit(default_val="/$OS/model", node=node)
        self.assertEqual(edit.text(), "/$OS/model")
        self.assertFalse(edit.is_resolved_view())

        # Toggle to resolved view
        edit.toggle_resolved_view()
        self.assertTrue(edit.is_resolved_view())
        self.assertEqual(edit.text(), "/MyAsset/model")

        # Toggle back to raw view
        edit.toggle_resolved_view()
        self.assertFalse(edit.is_resolved_view())
        self.assertEqual(edit.text(), "/$OS/model")

    def test_expression_autocomplete_insertion(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])

        from usd_composer.ui.parameters.expression_completer import ExpressionLineEdit
        edit = ExpressionLineEdit(default_val="/geo/$O")
        edit.setCursorPosition(len("/geo/$O"))
        # Insert completion (popup item data is "OS")
        edit._insert_completion("OS")
        self.assertEqual(edit.text(), "/geo/$OS")

    def test_popup_houdini_filtering(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])

        from usd_composer.ui.parameters.expression_completer import ExpressionPopup
        popup = ExpressionPopup()

        # Filter empty "$"
        res = popup.filter_token("$")
        self.assertTrue(res)
        tokens = [popup.item(i).text() for i in range(popup.count())]
        self.assertEqual(tokens, ["OS", "LASTPRIM", "DEFAULTPRIMITIVE"])

        # Filter "$OS" -> matches OS only
        res = popup.filter_token("$OS")
        self.assertTrue(res)
        tokens = [popup.item(i).text() for i in range(popup.count())]
        self.assertEqual(tokens, ["OS"])

        # Filter "$L" -> matches LASTPRIM (starts with L) and DEFAULTPRIMITIVE (contains L)
        res = popup.filter_token("$L")
        self.assertTrue(res)
        tokens = [popup.item(i).text() for i in range(popup.count())]
        self.assertEqual(tokens, ["LASTPRIM", "DEFAULTPRIMITIVE"])

        # Filter "$D" -> matches DEFAULTPRIMITIVE
        res = popup.filter_token("$D")
        self.assertTrue(res)
        tokens = [popup.item(i).text() for i in range(popup.count())]
        self.assertEqual(tokens, ["DEFAULTPRIMITIVE"])

    def test_code_editor_keeps_dollar_sign_on_completion(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])

        from usd_composer.ui.parameters.widget_factory import CodeEditorWidget
        editor = CodeEditorWidget(default_text="/$")
        cursor = editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        editor.setTextCursor(cursor)

        # Autocomplete inserting "OS"
        editor._insert_completion("OS")
        # Must result in "/$OS", NOT "/OS"!
        self.assertEqual(editor.toPlainText(), "/$OS")

    def test_code_editor_triggers_at_autocomplete_and_dollar_tokens_only_official(self):
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["", "-platform", "offscreen"])

        from usd_composer.core.expressions import ExpressionEngine
        from usd_composer.ui.parameters.widget_factory import CodeEditorWidget

        editor = CodeEditorWidget(default_text="/@prim")
        cursor = editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        editor.setTextCursor(cursor)
        editor._check_autocomplete()
        self.assertIsNotNone(editor._popup)
        self.assertTrue(editor._popup.isVisible())
        labels = [editor._popup.item(i).text() for i in range(editor._popup.count())]
        self.assertTrue(any("@primname" in lbl for lbl in labels))
        self.assertTrue(any("@primpath" in lbl for lbl in labels))
        editor._popup.hide()

        # Unrequested tokens ($F, $FF, $T, $HIP, $HIPNAME) must remain untouched
        self.assertEqual(ExpressionEngine.resolve("$F $FF $T $HIP $HIPNAME"), "$F $FF $T $HIP $HIPNAME")



if __name__ == "__main__":
    unittest.main()
