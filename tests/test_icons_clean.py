"""CI Gate: Verify 100% custom Qt-clean HiDPI SVG icons, zero Houdini remnants, and UI wiring."""

from __future__ import annotations

import os
import re
import shutil
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None
_ORIG_LOG_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV, _ORIG_LOG_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _ORIG_LOG_ENV = os.environ.get("USD_COMPOSER_LOG_DIR")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    os.environ["USD_COMPOSER_LOG_DIR"] = os.path.join(_PREFS_TMPDIR.name, "logs")
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    if _ORIG_LOG_ENV is None:
        os.environ.pop("USD_COMPOSER_LOG_DIR", None)
    else:
        os.environ["USD_COMPOSER_LOG_DIR"] = _ORIG_LOG_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


from PySide6.QtCore import QCoreApplication, QEvent, QSize, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

import usd_composer.nodes  # noqa: F401 - populates NodeRegistry
from usd_composer.nodes.base import NodeRegistry
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.node_editor.node_item import get_node_svg_renderer


_REPO_ROOT = Path(__file__).resolve().parent.parent
_UI_ICONS_ROOT = _REPO_ROOT / "usd_composer" / "ui" / "resources" / "icons"
_LEGACY_DUP_ICONS = _REPO_ROOT / "usd_composer" / "resources" / "icons"

_FORBIDDEN_SVG_SUBSTRINGS = (
    "<filter",
    "<feDropShadow",
    "<feGaussianBlur",
    "<mask",
    "<style",
    "currentColor",
    "<linearGradient",
    "<radialGradient",
    "xmlns:inkscape",
    "xmlns:sodipodi",
    "xmlns:serif",
    "inkscape:",
    "sodipodi:",
    "Adobe",
    "Sketch",
    "Affinity",
    "XMLID_",
    "houdini",
    "karma",
)

_FORBIDDEN_ORPHAN_RELPATHS = (
    "primitive.svg",
    "layers/locked_on.svg",
    "layers/mute.svg",
    "scenegraph/types/primtype_houdinifieldasset.svg",
    "scenegraph/types/primtype_houdinilayerinfo.svg",
    "scenegraph/types/primtype_karmalightfilter.svg",
    "scenegraph/types/primtype_karmaskyatmosphere.svg",
    "scenegraph/types/primtype_karmaskydomelight.svg",
)


def _read_ico_dimensions(ico_path: Path) -> set[tuple[int, int]]:
    data = ico_path.read_bytes()
    _reserved, ico_type, count = struct.unpack_from("<HHH", data, 0)
    if ico_type != 1 or count < 1:
        return set()
    dims: set[tuple[int, int]] = set()
    for i in range(count):
        w, h = struct.unpack_from("<BB", data, 6 + i * 16)
        dims.add((256 if w == 0 else w, 256 if h == 0 else h))
    return dims


def _render_svg_non_empty(renderer: QSvgRenderer, px_size: int) -> bool:
    img = QImage(px_size, px_size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        renderer.render(painter, img.rect().toRectF())
    finally:
        painter.end()
    raw = bytes(img.constBits())
    # Alpha byte is every 4th byte (index 3) in ARGB32 little-endian BGRA layout
    return any(b != 0 for b in raw[3::4])


class TestIconsClean(unittest.TestCase):
    _app = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_no_legacy_duplicate_dir_or_orphan_houdini_files(self) -> None:
        self.assertFalse(
            _LEGACY_DUP_ICONS.exists(),
            f"Legacy duplicate icon folder must not exist: {_LEGACY_DUP_ICONS}",
        )
        self.assertTrue(_UI_ICONS_ROOT.is_dir())

        outside_svgs = [
            p
            for p in (_REPO_ROOT / "usd_composer").rglob("*.svg")
            if _UI_ICONS_ROOT not in p.parents
        ]
        self.assertEqual(
            outside_svgs,
            [],
            f"Found SVG files outside ui/resources/icons/: {outside_svgs}",
        )

        for rel in _FORBIDDEN_ORPHAN_RELPATHS:
            self.assertFalse(
                (_UI_ICONS_ROOT / rel).exists(),
                f"Legacy Houdini/orphan SVG still present: {rel}",
            )

        bad_names = [
            p
            for p in _UI_ICONS_ROOT.rglob("*.svg")
            if "houdini" in p.name.lower() or "karma" in p.name.lower()
        ]
        self.assertEqual(bad_names, [], f"Forbidden icon filenames found: {bad_names}")

    def test_all_svgs_valid_xml_clean_metadata_and_render_16_and_32(self) -> None:
        svgs = sorted(_UI_ICONS_ROOT.rglob("*.svg"))
        self.assertGreaterEqual(len(svgs), 190, f"Expected >= 190 SVGs, got {len(svgs)}")

        for svg_path in svgs:
            text = svg_path.read_text(encoding="utf-8")
            low = text.lower()
            for token in _FORBIDDEN_SVG_SUBSTRINGS:
                self.assertNotIn(
                    token.lower(),
                    low,
                    f"Forbidden token '{token}' found in {svg_path.relative_to(_REPO_ROOT)}",
                )
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"), f"Unexpected root tag in {svg_path}")

            renderer = QSvgRenderer(str(svg_path))
            self.assertTrue(
                renderer.isValid(),
                f"QSvgRenderer rejected {svg_path.relative_to(_REPO_ROOT)}",
            )
            self.assertTrue(
                _render_svg_non_empty(renderer, 16),
                f"16x16 render is empty for {svg_path.relative_to(_REPO_ROOT)}",
            )
            self.assertTrue(
                _render_svg_non_empty(renderer, 32),
                f"32x32 render is empty for {svg_path.relative_to(_REPO_ROOT)}",
            )

    def test_all_33_lop_nodes_have_valid_icons(self) -> None:
        registry = NodeRegistry.get_all()
        self.assertEqual(len(registry), 33)
        for node_type, node_cls in sorted(registry.items()):
            svg_file = _UI_ICONS_ROOT / "nodes" / f"{node_type}.svg"
            self.assertTrue(svg_file.is_file(), f"Missing node SVG: {svg_file}")
            renderer = get_node_svg_renderer(
                node_type,
                icon_name=getattr(node_cls, "icon_name", None),
                category=getattr(node_cls, "category", ""),
            )
            self.assertIsNotNone(renderer, f"Null renderer for {node_type}")
            self.assertTrue(renderer.isValid(), f"Invalid renderer for {node_type}")
            icon = IconManager.get_node_icon(node_type, size=16)
            self.assertFalse(icon.isNull(), f"Null QIcon for {node_type}")
        self.assertTrue((_UI_ICONS_ROOT / "nodes" / "default_node.svg").is_file())

    def test_multires_ico_and_hidpi_icon_manager(self) -> None:
        ico = _UI_ICONS_ROOT / "app" / "usd_composer.ico"
        self.assertTrue(ico.is_file())
        dims = _read_ico_dimensions(ico)
        for req in (16, 32, 48, 64, 128, 256):
            self.assertIn((req, req), dims, f"Missing {req}x{req} layer in {ico}")

        IconManager.clear_cache()
        icon_2x = IconManager.get_icon("app/usd_composer.svg", size=16, dpr=2.0)
        self.assertFalse(icon_2x.isNull())
        pm = icon_2x.pixmap(QSize(16, 16), 2.0)
        self.assertGreaterEqual(pm.width(), 32)
        self.assertGreaterEqual(pm.height(), 32)

    def test_theme_no_temp_svg_write_and_uses_builtin_chevron(self) -> None:
        import importlib
        import usd_composer.ui.theme as theme_mod

        theme_src = (_REPO_ROOT / "usd_composer" / "ui" / "theme.py").read_text(encoding="utf-8")
        self.assertNotIn("uc_combo_down_arrow", theme_src)
        self.assertNotIn("tempfile", theme_src)

        with tempfile.TemporaryDirectory() as td:
            old_tmp = os.environ.get("TMP")
            old_temp = os.environ.get("TEMP")
            old_tempfile_dir = tempfile.tempdir
            os.environ["TMP"] = td
            os.environ["TEMP"] = td
            tempfile.tempdir = td
            try:
                importlib.reload(theme_mod)
            finally:
                tempfile.tempdir = old_tempfile_dir
                if old_tmp is None:
                    os.environ.pop("TMP", None)
                else:
                    os.environ["TMP"] = old_tmp
                if old_temp is None:
                    os.environ.pop("TEMP", None)
                else:
                    os.environ["TEMP"] = old_temp

            self.assertFalse(os.path.exists(os.path.join(td, "uc_combo_down_arrow.svg")))
            expected_chevron = (_UI_ICONS_ROOT / "actions" / "chevron_down.svg").as_posix()
            self.assertIn(expected_chevron, theme_mod.HOUDINI_DARK_QSS)

    def test_ui_widgets_wired_with_svg_icons_and_no_emojis(self) -> None:
        from usd_composer.ui.main_window import ComposerMainWindow
        from usd_composer.ui.material_network.panel import MaterialNetworkPanel
        from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
        from usd_composer.ui.scene_graph.layers_panel import SceneGraphLayers
        from usd_composer.ui.timeline.transport_bar import TransportBar
        from usd_composer.ui.workspace import PANEL_TYPES, TabControlButtons

        tb = TransportBar()
        try:
            for btn in (tb.btn_to_start, tb.btn_prev, tb.btn_play, tb.btn_next, tb.btn_to_end):
                self.assertFalse(btn.icon().isNull())
                self.assertEqual(btn.text(), "")
            self.assertTrue(tb.btn_play.toolTip())
            self.assertTrue(tb.btn_next.toolTip())
            self.assertNotEqual(tb.btn_play.toolTip(), tb.btn_next.toolTip())
        finally:
            tb.close()
            tb.deleteLater()

        tbtns = TabControlButtons(is_pinned=False)
        try:
            self.assertFalse(tbtns.pin_btn.icon().isNull())
            self.assertFalse(tbtns.close_btn.icon().isNull())
            self.assertNotIn("📌", tbtns.pin_btn.text())
            self.assertNotIn("✕", tbtns.close_btn.text())
        finally:
            tbtns.close()
            tbtns.deleteLater()

        mnet = MaterialNetworkPanel()
        try:
            self.assertFalse(mnet.btn_add.icon().isNull())
            self.assertFalse(mnet.btn_layout.icon().isNull())
            self.assertFalse(mnet.btn_up.icon().isNull())
        finally:
            mnet.close()
            mnet.deleteLater()

        det = SceneGraphDetails()
        lyr = SceneGraphLayers()
        try:
            for b in (det.btn_hide_bottom, det.btn_show_bottom, det.btn_show_right, lyr.btn_hide_ascii, lyr.btn_show_ascii):
                self.assertFalse(b.icon().isNull())
        finally:
            det.close()
            det.deleteLater()
            lyr.close()
            lyr.deleteLater()

        win = ComposerMainWindow()
        try:
            self.assertFalse(win.windowIcon().isNull())
            vp = win.workspace.get_instances_by_type("viewport")[0].widget
            for b in (
                vp.btn_selection_mode,
                vp.btn_view_mode,
                vp.btn_purpose_menu,
                vp.btn_lighting_menu,
                vp.btn_proxy,
                vp.btn_display_settings,
                vp.btn_gizmo_select,
                vp.btn_gizmo_translate,
                vp.btn_gizmo_scale,
                vp.btn_gizmo_rotate,
                vp.btn_gizmo_space,
                vp.btn_gizmo_snap,
            ):
                self.assertFalse(b.icon().isNull())
            self.assertFalse(vp.render_engine_combo.itemIcon(0).isNull())
            self.assertFalse(vp.render_engine_combo.itemIcon(1).isNull())
            self.assertNotIn("🔒", vp.btn_camera_menu.text())

            for pane in win.workspace.panes:
                for idx in range(pane.count()):
                    w = pane.widget(idx)
                    inst = win.workspace.get_instance_by_widget(w)
                    if inst and inst.panel_type in PANEL_TYPES:
                        self.assertFalse(pane.tabIcon(idx).isNull())
        finally:
            for inst in list(win.workspace.instances):
                w = inst.widget
                if hasattr(w, "cleanup_gl"):
                    w.cleanup_gl()
            win.close()
            win.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
