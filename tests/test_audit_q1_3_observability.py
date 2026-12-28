"""Q1.3 Observability Verification Suite: logging, crash hook, GL_KHR_debug, node error/fallback badges, QProgressBar, except:pass."""

from __future__ import annotations

import ast
import gc
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

from OpenGL import GL
import OpenGL
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QImage, QPainter, QSurfaceFormat
from PySide6.QtWidgets import QApplication, QStyleOptionGraphicsItem

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.core.busy_progress import busy_scope, register_busy_handler, unregister_busy_handler
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.logging_setup import (
    get_crash_log_file_path,
    get_log_file_path,
    resolve_log_dir,
    setup_logging,
    shutdown_logging,
    uninstall_excepthook,
    _should_show_crash_dialog,
)
from usd_composer.core.material_network import MaterialBuilder
from usd_composer.nodes.base import BaseNode, SocketDef
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.ui.material_network.node_item import MaterialBuilderItem, MaterialShaderNodeItem
from usd_composer.ui.material_network.scene import MaterialNetworkScene
from usd_composer.ui.node_editor.node_item import NodeItem
from usd_composer.ui.node_editor.scene import NodeScene
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


class _FailableCookNode(BaseNode):
    node_type = "_test_failable_q1_3"
    nice_name = "Test Failable"
    category = "Utility"

    def __init__(self, name: str = "fail_test1"):
        super().__init__(name=name)
        self.should_fail = True

    def _init_sockets(self):
        self.outputs.append(SocketDef(name="output", socket_type="stage"))

    def cook(self, in_stage, in_layer, time_code=0.0):
        if self.should_fail:
            raise RuntimeError("simulated cook failure for q1_3 badge test")
        return self.create_layer_and_stage(in_stage)


class TestAuditQ13Observability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _flush_qt(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self._app.processEvents()
        gc.collect()

    def test_1_logging_rotation_and_nonblocking_excepthook(self):
        orig_log_dir = os.environ.get("USD_COMPOSER_LOG_DIR")
        orig_log_lvl = os.environ.get("USD_COMPOSER_LOG_LEVEL")
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                log_dir = os.path.join(tmpdir, "custom_logs")
                os.environ["USD_COMPOSER_LOG_DIR"] = log_dir
                os.environ["USD_COMPOSER_LOG_LEVEL"] = "DEBUG"

                resolved = setup_logging(max_bytes=256, backup_count=2)
                self.assertEqual(os.path.normpath(resolved), os.path.normpath(os.path.abspath(log_dir)))
                self.assertTrue(os.path.isfile(get_log_file_path()))
                self.assertTrue(os.path.isfile(get_crash_log_file_path()))

                logger = logging.getLogger("usd_composer.test_q1_3")
                for i in range(15):
                    logger.info("Q1.3 rotation log probe line %02d - payload xxxxxxxxxxxxxxxxxxxxx", i)
                for h in logging.getLogger("usd_composer").handlers:
                    h.flush()

                rotated = get_log_file_path() + ".1"
                self.assertTrue(os.path.isfile(rotated), "Expected RotatingFileHandler to create .1 backup file")

                # Unwritable USD_COMPOSER_LOG_DIR must fall back cleanly to a writable directory
                blocker_file = os.path.join(tmpdir, "not_a_directory")
                with open(blocker_file, "w", encoding="utf-8") as bf:
                    bf.write("x")
                os.environ["USD_COMPOSER_LOG_DIR"] = os.path.join(blocker_file, "nested")
                fb_dir = resolve_log_dir()
                self.assertNotEqual(os.path.normpath(fb_dir), os.path.normpath(os.environ["USD_COMPOSER_LOG_DIR"]))
                self.assertTrue(os.path.isdir(fb_dir))

                # sys.excepthook must log unhandled traceback cleanly without GUI modal blocking
                self.assertFalse(_should_show_crash_dialog())
                try:
                    raise ValueError("q1_3_excepthook_sentinel_991")
                except ValueError:
                    sys.excepthook(*sys.exc_info())

                with open(get_log_file_path(), "r", encoding="utf-8") as lf:
                    content = lf.read()
                self.assertIn("ValueError: q1_3_excepthook_sentinel_991", content)
            finally:
                uninstall_excepthook()
                shutdown_logging()
                if orig_log_dir is None:
                    os.environ.pop("USD_COMPOSER_LOG_DIR", None)
                else:
                    os.environ["USD_COMPOSER_LOG_DIR"] = orig_log_dir
                if orig_log_lvl is None:
                    os.environ.pop("USD_COMPOSER_LOG_LEVEL", None)
                else:
                    os.environ["USD_COMPOSER_LOG_LEVEL"] = orig_log_lvl

    def test_2_optin_gl_khr_debug_and_clean_teardown(self):
        orig_dbg = os.environ.get("USD_COMPOSER_GL_DEBUG")
        is_offscreen = (
            os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
            or (self._app is not None and self._app.platformName().strip().lower() == "offscreen")
        )
        vp = None
        skipped_reason = None
        try:
            # Verify default release setting stays ERROR_CHECKING == False
            self.assertFalse(bool(OpenGL.ERROR_CHECKING))

            os.environ["USD_COMPOSER_GL_DEBUG"] = "1"
            vp = GLViewportWidget()
            self.assertTrue(
                bool(vp.format().options() & QSurfaceFormat.FormatOption.DebugContext),
                "DebugContext option should be enabled when USD_COMPOSER_GL_DEBUG=1",
            )
            vp.resize(160, 120)
            vp.show()
            self._app.processEvents()
            vp.makeCurrent()
            try:
                if is_offscreen and not getattr(vp, "_gl_debug_installed", False):
                    skipped_reason = (
                        "QT_QPA_PLATFORM=offscreen lacks a WGL 4.5 debug context; "
                        "teardown verified, hardware GL_KHR_debug probe skipped"
                    )
                else:
                    self.assertTrue(getattr(vp, "_gl_debug_installed", False))
                    self.assertIsNotNone(getattr(vp, "_gl_debug_callback_ref", None))
                    with self.assertLogs("usd_composer.ui.viewport.viewport_widget", level="ERROR") as cm:
                        GL.glDebugMessageInsert(
                            GL.GL_DEBUG_SOURCE_APPLICATION,
                            GL.GL_DEBUG_TYPE_ERROR,
                            4242,
                            GL.GL_DEBUG_SEVERITY_HIGH,
                            -1,
                            b"q1_3_gl_debug_probe_message",
                        )
                    joined = "\n".join(cm.output)
                    self.assertIn("q1_3_gl_debug_probe_message", joined)
                    self.assertEqual(int(GL.glGetError()), int(GL.GL_NO_ERROR))
            finally:
                vp.doneCurrent()

            self.assertFalse(bool(OpenGL.ERROR_CHECKING))
            vp.close()
            vp.cleanup_gl()
            self.assertTrue(getattr(vp, "_gl_cleaned", False))
            self.assertFalse(getattr(vp, "_gl_debug_installed", True))
            self.assertIsNone(getattr(vp, "_gl_debug_callback_ref", "not-none"))
            del vp
            vp = None
            self._flush_qt()

            # Verify a fresh context created right after teardown has zero lingering GL errors
            os.environ["USD_COMPOSER_GL_DEBUG"] = "0"
            vp2 = GLViewportWidget()
            try:
                vp2.resize(64, 64)
                vp2.show()
                self._app.processEvents()
                vp2.makeCurrent()
                try:
                    self.assertFalse(getattr(vp2, "_gl_debug_installed", False))
                    ctx2 = vp2.context()
                    if not is_offscreen or (ctx2 is not None and ctx2.isValid()):
                        self.assertEqual(int(GL.glGetError()), int(GL.GL_NO_ERROR))
                finally:
                    vp2.doneCurrent()
            finally:
                vp2.close()
                vp2.cleanup_gl()
                self.assertTrue(getattr(vp2, "_gl_cleaned", False))
                del vp2

            if skipped_reason is not None:
                self.skipTest(skipped_reason)
        finally:
            if vp is not None:
                vp.close()
                vp.cleanup_gl()
                del vp
            if orig_dbg is None:
                os.environ.pop("USD_COMPOSER_GL_DEBUG", None)
            else:
                os.environ["USD_COMPOSER_GL_DEBUG"] = orig_dbg
            self._flush_qt()

    def test_3a_lop_node_error_badge_and_recovery(self):
        graph = NodeGraph()
        ev = Evaluator(graph)
        scene = NodeScene(graph)
        try:
            node = _FailableCookNode("broken_node")
            graph.add_node(node)
            graph.set_display_node(node.id)
            item = scene.node_items[node.id]

            # 1. Failing cook sets last_error, activates red border / '!' badge & tooltip
            res = ev.evaluate_to_node(node.id)
            self.assertIsNone(res)
            self.assertIsNotNone(node.last_error)
            self.assertIn("simulated cook failure for q1_3 badge test", node.last_error)

            scene.sync_node_error_states()
            self.assertIn("simulated cook failure", item.toolTip())

            img_err = QImage(160, 80, QImage.Format_ARGB32_Premultiplied)
            img_err.fill(0)
            p1 = QPainter(img_err)
            try:
                p1.translate(30, 25)
                item.paint(p1, QStyleOptionGraphicsItem(), None)
            finally:
                p1.end()
            self.assertIsNotNone(item.error_badge_rect)

            # Verify red badge pixel inside the drawn '!' circle center
            bx = int(30 + item.error_badge_rect.center().x())
            by = int(25 + item.error_badge_rect.center().y())
            # Find any crisp red pixel around border/badge
            has_red = False
            for y in range(10, 65):
                for x in range(25, 130):
                    c = img_err.pixelColor(x, y)
                    if c.red() >= 200 and c.green() <= 80 and c.blue() <= 80 and c.alpha() >= 200:
                        has_red = True
                        break
                if has_red:
                    break
            self.assertTrue(has_red, "Expected red error border/'!' badge pixels on failing NodeItem")

            # 2. Successful re-cook clears last_error, badge, and tooltip
            node.should_fail = False
            node.mark_dirty()
            stage_ok = ev.evaluate_to_node(node.id)
            self.assertIsNotNone(stage_ok)
            self.assertIsNone(node.last_error)

            scene.sync_node_error_states()
            self.assertEqual(item.toolTip(), "")

            img_ok = QImage(160, 80, QImage.Format_ARGB32_Premultiplied)
            img_ok.fill(0)
            p2 = QPainter(img_ok)
            try:
                p2.translate(30, 25)
                item.paint(p2, QStyleOptionGraphicsItem(), None)
            finally:
                p2.end()
            self.assertIsNone(item.error_badge_rect)
        finally:
            scene.clear()
            self._flush_qt()

    def test_3b_material_network_error_and_gl_fallback_badges(self):
        from usd_composer.nodes.base import NodeRegistry

        lib = NodeRegistry.create("material_library", "matlib1")
        self.assertIsNotNone(lib)
        graph = NodeGraph()
        ev = Evaluator(graph)
        graph.add_node(lib)
        graph.set_display_node(lib.id)

        # Case A: Invalid external MDL path produces error badge + tooltip on both MaterialBuilder & ShaderNode
        b_mdl = lib.material_network.create_builder("mdl", "broken_mdl_mat", with_starter_nodes=False)
        bad_sh = b_mdl.add_node("mdl:OmniPBR", name="bad_mdl_shader")
        bad_sh.mdl_asset = r"C:\__nonexistent_q1_3__\missing_shader.mdl"
        out_mdl = b_mdl.add_node("mdl:__output__", name="mdl_out")
        b_mdl.connect(bad_sh.id, "out", out_mdl.id, "surface")

        # Case B: UDIM MaterialX builder triggers GL fallback indicator + tooltip
        b_mtlx = lib.material_network.create_builder("materialx", "udim_fb_mat", with_starter_nodes=True)
        img_node = b_mtlx.add_node("mtlx:image", name="udim_tex")
        if img_node is not None and "file" in img_node.parameters:
            img_node.set_param_value("file", "textures/albedo.<UDIM>.png")
        surf_mtlx = next((n for n in b_mtlx.nodes.values() if not n.is_output_node and n is not img_node), None)
        if img_node is not None and surf_mtlx is not None:
            b_mtlx.connect(img_node.id, "out", surf_mtlx.id, "base_color")

        st = ev.evaluate_to_node(lib.id)
        self.assertIsNotNone(st)
        self.assertIsNotNone(b_mdl.last_error)
        self.assertIn("Missing MDL source file", b_mdl.last_error)
        self.assertIsNotNone(bad_sh.last_error)

        self.assertIsNotNone(b_mtlx.gl_fallback_reason)
        self.assertIn("UDIM", b_mtlx.gl_fallback_reason)

        mscene = MaterialNetworkScene()
        try:
            mscene.set_context(lib, None)
            mscene.sync_diagnostics()

            b_mdl_item = mscene.builder_items[b_mdl.id]
            b_mtlx_item = mscene.builder_items[b_mtlx.id]
            self.assertIn("Error:", b_mdl_item.toolTip())
            self.assertIn("OpenGL Fallback:", b_mtlx_item.toolTip())

            for item, expect_err, expect_fb in (
                (b_mdl_item, True, False),
                (b_mtlx_item, False, True),
            ):
                img = QImage(240, 100, QImage.Format_ARGB32_Premultiplied)
                img.fill(0)
                p = QPainter(img)
                try:
                    item.paint(p, QStyleOptionGraphicsItem(), None)
                finally:
                    p.end()
                if expect_err:
                    self.assertIsNotNone(item.error_badge_rect)
                else:
                    self.assertIsNone(item.error_badge_rect)
                if expect_fb:
                    self.assertIsNotNone(item.fallback_badge_rect)
                else:
                    self.assertIsNone(item.fallback_badge_rect)

            # Dive into broken MDL builder and verify ShaderNodeItem displays error badge too
            mscene.set_context(lib, b_mdl.id)
            mscene.sync_diagnostics()
            s_item = mscene.shader_items[bad_sh.id]
            img_s = QImage(240, 100, QImage.Format_ARGB32_Premultiplied)
            img_s.fill(0)
            ps = QPainter(img_s)
            try:
                s_item.paint(ps, QStyleOptionGraphicsItem(), None)
            finally:
                ps.end()
            self.assertIsNotNone(s_item.error_badge_rect)
            self.assertIn("Error:", s_item.toolTip())

            # Record explicit MaterialCompiler diagnostic and verify MaterialBuilderItem reads it
            MaterialCompiler.record_diagnostic(
                b_mtlx.get_material_prim_path("/World/materials"),
                gl_fallback_reason="GLSL fallback probe",
            )
            mscene.set_context(lib, None)
            mscene.sync_diagnostics()
            self.assertIn("OpenGL Fallback:", mscene.builder_items[b_mtlx.id].toolTip())
        finally:
            MaterialCompiler.clear_material_diagnostics()
            mscene.clear()
            self._flush_qt()

    def test_4_progressbar_busy_lifecycle_and_exception_cleanup(self):
        from usd_composer.nodes.base import NodeRegistry
        from usd_composer.ui.main_window import ComposerMainWindow

        win = ComposerMainWindow()
        try:
            # Progress bar and label start hidden
            self.assertTrue(win.busy_progress.isHidden())
            self.assertTrue(win.busy_label.isHidden())

            # Help -> Open Log Folder action is registered
            help_actions = []
            for act in win.menuBar().actions():
                if act.menu() is not None and "Help" in act.text().replace("&", ""):
                    help_actions = [sub.text().replace("&", "") for sub in act.menu().actions()]
            self.assertIn("Open Log Folder", help_actions)

            win.begin_busy("Baking DDS...", maximum=10)
            self.assertFalse(win.busy_progress.isHidden())
            self.assertFalse(win.busy_label.isHidden())
            self.assertEqual(win.busy_label.text(), "Baking DDS...")
            self.assertEqual(win.busy_progress.maximum(), 10)

            win.update_busy(7, label="Baking 7/10...")
            self.assertEqual(win.busy_progress.value(), 7)
            self.assertEqual(win.busy_label.text(), "Baking 7/10...")

            # Nested exception inside busy_scope must restore outer state and finally hide
            with self.assertRaises(RuntimeError):
                with busy_scope("Exporting USD..."):
                    self.assertEqual(win.busy_label.text(), "Exporting USD...")
                    self.assertFalse(win.busy_progress.isHidden())
                    raise RuntimeError("simulated export failure")

            # Outer busy state restored cleanly
            self.assertFalse(win.busy_progress.isHidden())
            self.assertEqual(win.busy_label.text(), "Baking 7/10...")

            win.end_busy()
            self.assertTrue(win.busy_progress.isHidden())
            self.assertTrue(win.busy_label.isHidden())

            # Verify RopUsd.export_to_disk also cleans up busy bar even on failure
            rop = NodeRegistry.create("rop_usd", "rop1")
            ok, _msg = rop.export_to_disk(None)
            self.assertFalse(ok)
            self.assertTrue(win.busy_progress.isHidden())
        finally:
            unregister_busy_handler()
            win._skip_close_save_prompt = True
            win.close()
            del win
            self._flush_qt()

    def test_5_static_silent_except_pass_below_100(self):
        pkg_root = pathlib.Path(ROOT) / "usd_composer"
        total = 0
        for p in sorted(pkg_root.rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                        total += 1
        self.assertLess(total, 100, f"Expected < 100 silent except:pass blocks across usd_composer/, got {total}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
