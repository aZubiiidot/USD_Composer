"""Menu bar, keyboard shortcuts, and project file/about actions for ComposerMainWindow."""

from __future__ import annotations
import os
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QActionGroup, QShortcut

from usd_composer.core.project import Project
from usd_composer.core.preferences import PreferencesManager
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.workspace import PANEL_TYPE_ICON_MAP, PANEL_TYPES


class MenuBuilderMixin:
    """Mixin providing menu bar construction, shortcuts, and File/Help actions."""

    def _setup_shortcuts(self):
        """Registers Ctrl+Tab, Ctrl+Shift+Tab, and Alt+1..9 tab navigation shortcuts."""
        sc_next = QShortcut(QKeySequence("Ctrl+Tab"), self)
        sc_next.setContext(Qt.ApplicationShortcut)
        sc_next.activated.connect(lambda: self.workspace.cycle_active_pane_tab(1))

        sc_prev = QShortcut(QKeySequence("Ctrl+Shift+Tab"), self)
        sc_prev.setContext(Qt.ApplicationShortcut)
        sc_prev.activated.connect(lambda: self.workspace.cycle_active_pane_tab(-1))

        for i in range(1, 10):
            sc_num = QShortcut(QKeySequence(f"Alt+{i}"), self)
            sc_num.setContext(Qt.ApplicationShortcut)
            sc_num.activated.connect(lambda idx=i - 1: self.workspace.select_active_pane_tab_index(idx))

    def _setup_menus(self):
        menubar = self.menuBar()
        menubar.setNativeMenuBar(False)
        menubar.setMinimumHeight(24)

        # File Menu
        file_menu = menubar.addMenu("&File")

        new_act = QAction(IconManager.get_icon("actions/file_new.svg", 16), "&New Project", self)
        new_act.setShortcut(QKeySequence.New)
        new_act.triggered.connect(self._new_project)
        file_menu.addAction(new_act)

        open_act = QAction(IconManager.get_icon("actions/file_open.svg", 16), "&Open Project...", self)
        open_act.setShortcut(QKeySequence.Open)
        open_act.triggered.connect(self._open_project)
        file_menu.addAction(open_act)

        self.recent_projects_menu = file_menu.addMenu("Open &Recent")
        self._rebuild_recent_projects_menu()

        save_act = QAction(IconManager.get_icon("actions/file_save.svg", 16), "&Save Project", self)
        save_act.setShortcut(QKeySequence.Save)
        save_act.triggered.connect(self._save_project)
        file_menu.addAction(save_act)

        save_as_act = QAction(IconManager.get_icon("actions/file_export.svg", 16), "Save Project &As...", self)
        save_as_act.setShortcut(QKeySequence.SaveAs)
        save_as_act.triggered.connect(self._save_project_as)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()

        exit_act = QAction("E&xit", self)
        exit_act.setShortcut(QKeySequence.Quit)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        # Edit Menu
        edit_menu = menubar.addMenu("&Edit")

        undo_act = self.undo_stack.createUndoAction(self, "&Undo")
        undo_act.setIcon(IconManager.get_icon("actions/edit_undo.svg", 16))
        undo_act.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(undo_act)

        redo_act = self.undo_stack.createRedoAction(self, "&Redo")
        redo_act.setIcon(IconManager.get_icon("actions/edit_redo.svg", 16))
        redo_act.setShortcut(QKeySequence.Redo)
        edit_menu.addAction(redo_act)
        self.undo_stack.indexChanged.connect(self._on_undo_stack_changed)

        edit_menu.addSeparator()

        copy_act = QAction(IconManager.get_icon("actions/edit_copy.svg", 16), "&Copy", self)
        copy_act.setShortcut(QKeySequence.Copy)
        copy_act.triggered.connect(self._dispatch_edit_copy)
        edit_menu.addAction(copy_act)

        paste_act = QAction(IconManager.get_icon("actions/edit_paste.svg", 16), "&Paste", self)
        paste_act.setShortcut(QKeySequence.Paste)
        paste_act.triggered.connect(self._dispatch_edit_paste)
        edit_menu.addAction(paste_act)

        edit_menu.addSeparator()
        prefs_act = QAction(IconManager.get_icon("actions/prefs_gear.svg", 16), "&Preferences...", self)
        prefs_act.setShortcut(QKeySequence("Ctrl+,"))
        prefs_act.triggered.connect(self._open_preferences_dialog)
        edit_menu.addAction(prefs_act)

        # View / Windows Menu
        view_menu = menubar.addMenu("&View")
        snap_grid_act = QAction(IconManager.get_icon("actions/grid_snap.svg", 16), "&Snap to Grid", self)
        snap_grid_act.setCheckable(True)
        snap_grid_act.setChecked(False)
        snap_grid_act.toggled.connect(self._toggle_snap_to_grid)
        view_menu.addAction(snap_grid_act)

        wire_style_menu = view_menu.addMenu("&Wire Style")
        wire_style_group = QActionGroup(self)
        wire_style_group.setExclusive(True)

        rounded_act = QAction(IconManager.get_icon("actions/wire_rounded.svg", 16), "&Rounded", self)
        rounded_act.setCheckable(True)
        rounded_act.setChecked(True)
        rounded_act.triggered.connect(lambda: self.shared_node_scene.set_wire_style("rounded"))
        wire_style_group.addAction(rounded_act)
        wire_style_menu.addAction(rounded_act)

        straight_act = QAction(IconManager.get_icon("actions/wire_straight.svg", 16), "&Straight", self)
        straight_act.setCheckable(True)
        straight_act.triggered.connect(lambda: self.shared_node_scene.set_wire_style("straight"))
        wire_style_group.addAction(straight_act)
        wire_style_menu.addAction(straight_act)

        view_menu.addSeparator()

        ocio_act = QAction(IconManager.get_icon("actions/ocio_palette.svg", 16), "&OCIO Color Management...", self)
        ocio_act.triggered.connect(self._open_ocio_editor)
        view_menu.addAction(ocio_act)

        add_panel_menu = view_menu.addMenu("Add &Panel Tab")
        for p_type, p_label in PANEL_TYPES.items():
            p_icon_rel = PANEL_TYPE_ICON_MAP.get(p_type, "panels/panel_viewport.svg")
            act = add_panel_menu.addAction(IconManager.get_icon(p_icon_rel, 16), p_label)
            act.triggered.connect(
                lambda checked=False, pt=p_type: self.workspace.create_panel_in_pane(
                    pt, self.workspace.get_active_pane()
                )
            )

        # Help Menu
        help_menu = menubar.addMenu("&Help")
        open_logs_act = QAction(IconManager.get_icon("actions/folder_browse.svg", 16), "Open &Log Folder", self)
        open_logs_act.triggered.connect(self._open_log_folder)
        help_menu.addAction(open_logs_act)
        help_menu.addSeparator()
        about_act = QAction(IconManager.get_icon("app/usd_composer.svg", 16), "&About USD Composer", self)
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    def _confirm_save_if_modified(self) -> bool:
        if not self.project.is_modified:
            return True
        if not PreferencesManager.get_instance().get("general.confirm_unsaved_on_close", True):
            return True
        res = QMessageBox.question(
            self,
            "Save Project",
            "Current project has unsaved changes. Do you want to save?",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes,
        )
        if res == QMessageBox.Yes:
            return self._save_project()
        if res == QMessageBox.No:
            return True
        return False

    def _new_project(self):
        if not self._confirm_save_if_modified():
            return
        self.project.new_project()
        self.undo_stack.clear()
        self._on_node_selected("")
        self._active_selected_prim_path = None
        self.stage_cache.clear()
        if hasattr(self.shared_node_scene, "_on_graph_cleared"):
            self.shared_node_scene._on_graph_cleared()
        self._cook_graph()
        self._update_window_title()
        self.status_bar.showMessage("New project created.")

    def _rebuild_recent_projects_menu(self):
        if not hasattr(self, "recent_projects_menu") or self.recent_projects_menu is None:
            return
        self.recent_projects_menu.clear()
        prefs = PreferencesManager.get_instance()
        recents = prefs.get_recent_projects(existing_only=False)
        if not recents:
            empty_act = self.recent_projects_menu.addAction("(No Recent Projects)")
            empty_act.setEnabled(False)
            return

        for idx, p in enumerate(recents, start=1):
            base = os.path.basename(p)
            exists = os.path.isfile(p)
            label = f"&{idx}. {base}  —  {p}" if exists else f"&{idx}. {base} (Missing)  —  {p}"
            act = self.recent_projects_menu.addAction(label)
            act.setEnabled(exists)
            act.triggered.connect(lambda _=False, target=p: self._open_recent_project(target))

        self.recent_projects_menu.addSeparator()
        clear_act = self.recent_projects_menu.addAction("Clear Recent Projects")
        clear_act.triggered.connect(self._clear_recent_projects)

    def _clear_recent_projects(self):
        PreferencesManager.get_instance().clear_recent_projects()
        self._rebuild_recent_projects_menu()

    def _open_recent_project(self, path: str) -> bool:
        if not self._confirm_save_if_modified():
            return False
        return self._load_project_from_path(path)

    def _load_project_from_path(self, path: str) -> bool:
        if not path or not os.path.isfile(path):
            return False
        if self.project.load_project(path):
            self.undo_stack.clear()
            self._active_selected_node_id = None
            self._cook_graph()
            if hasattr(self, "apply_ui_state"):
                self.apply_ui_state(self.project.ui_state)
            self._update_window_title()
            PreferencesManager.get_instance().add_recent_project(path)
            self._rebuild_recent_projects_menu()
            self.status_bar.showMessage(f"Loaded project: {path}")
            return True
        return False

    def _open_preferences_dialog(self):
        from usd_composer.ui.preferences_dialog import PreferencesDialog
        dlg = PreferencesDialog(self)
        if dlg.exec():
            if hasattr(self, "apply_preferences"):
                self.apply_preferences()

    def _open_project(self):
        if not self._confirm_save_if_modified():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open USD Composer Project",
            "",
            "USD Composer Project (*.aZusd);;Legacy Project (*.usdcmp);;All Files (*.*)",
        )
        if path:
            self._load_project_from_path(path)

    def _save_project(self) -> bool:
        if not self.project.file_path:
            return self._save_project_as()
        ui_state = self.collect_ui_state() if hasattr(self, "collect_ui_state") else None
        if self.project.save_project(ui_state=ui_state):
            self._update_window_title()
            PreferencesManager.get_instance().add_recent_project(self.project.file_path)
            self._rebuild_recent_projects_menu()
            self.status_bar.showMessage(f"Saved project: {self.project.file_path}")
            return True
        return False

    def _dispatch_edit_copy(self):
        import shiboken6
        fw = QApplication.focusWidget()
        if fw is not None and shiboken6.isValid(fw):
            # Resolve owning QGraphicsView if focus sits on QAbstractScrollArea viewport
            target_w = fw
            if fw.parentWidget() is not None and hasattr(fw.parentWidget(), "copy_selected"):
                target_w = fw.parentWidget()
            if hasattr(target_w, "copy_selected"):
                target_w.copy_selected()
                return
            if hasattr(target_w, "scene") and callable(target_w.scene):
                sc = target_w.scene()
                if sc is not None and hasattr(sc, "copy_selected"):
                    sc.copy_selected()
                    return
            if hasattr(fw, "copy_selection_to_clipboard"):
                fw.copy_selection_to_clipboard()
                return
            owner = getattr(fw, "_owner_inspector", None)
            if owner is not None and hasattr(owner, "copy_smart"):
                owner.copy_smart()
                return
            if hasattr(fw, "copy"):
                fw.copy()
                return
        nv = getattr(self, "node_view", None)
        if nv is not None and shiboken6.isValid(nv):
            nv.copy_selected()

    def _dispatch_edit_paste(self):
        import shiboken6
        fw = QApplication.focusWidget()
        if fw is not None and shiboken6.isValid(fw):
            target_w = fw
            if fw.parentWidget() is not None and (
                hasattr(fw.parentWidget(), "paste_at")
                or (hasattr(fw.parentWidget(), "scene") and hasattr(fw.parentWidget().scene(), "paste_clipboard"))
            ):
                target_w = fw.parentWidget()
            if hasattr(target_w, "paste_at"):
                target_w.paste_at(
                    target_w.mapToScene(target_w.mapFromGlobal(self.cursor().pos()))
                )
                return
            if hasattr(target_w, "scene") and callable(target_w.scene):
                sc = target_w.scene()
                if sc is not None and hasattr(sc, "paste_clipboard"):
                    c_local = target_w.viewport().mapFromGlobal(self.cursor().pos()) if hasattr(target_w, "viewport") else target_w.mapFromGlobal(self.cursor().pos())
                    pos = target_w.mapToScene(c_local) if (hasattr(target_w, "viewport") and target_w.viewport().rect().contains(c_local)) else None
                    sc.paste_clipboard(target_pos=pos, record_undo=True)
                    return
            if hasattr(fw, "paste"):
                is_ro = getattr(fw, "isReadOnly", lambda: False)()
                if not is_ro:
                    fw.paste()
                    return
        nv = getattr(self, "node_view", None)
        if nv is not None and shiboken6.isValid(nv):
            nv.paste_at(
                nv.mapToScene(nv.mapFromGlobal(self.cursor().pos()))
            )

    def _save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save USD Composer Project",
            "",
            "USD Composer Project (*.aZusd);;All Files (*.*)",
        )
        if not path:
            return False
        if not path.lower().endswith(".azusd"):
            path += ".aZusd"
        ui_state = self.collect_ui_state() if hasattr(self, "collect_ui_state") else None
        if self.project.save_project(path, ui_state=ui_state):
            self._update_window_title()
            PreferencesManager.get_instance().add_recent_project(path)
            self._rebuild_recent_projects_menu()
            self.status_bar.showMessage(f"Saved project as: {path}")
            return True
        return False

    def _open_log_folder(self):
        from usd_composer.core.logging_setup import get_log_dir, open_log_folder
        log_dir = get_log_dir()
        if open_log_folder():
            self.status_bar.showMessage(f"Opened log folder: {log_dir}", 4000)
        else:
            self.status_bar.showMessage(f"Log folder: {log_dir}", 4000)

    def _show_about(self):
        QMessageBox.about(
            self,
            "About USD Composer",
            "<b>USD Composer</b><br>"
            "A Houdini Solaris (LOP) style node-based OpenUSD authoring and composition tool.<br><br>"
            "<b>Shortcuts:</b><br>"
            "• <b>TAB</b> in Node Editor: Open node search menu<br>"
            "• <b>Ctrl+Tab / Ctrl+Shift+Tab</b>: Cycle tabs in active pane<br>"
            "• <b>Alt+1..9</b>: Switch directly to tab 1..9 in active pane<br>"
            "• <b>Delete</b>: Remove selected node / wire<br>"
            "• <b>Alt + LMB / MMB / RMB</b> in Viewport: Orbit / Pan / Zoom<br>"
            "• <b>F</b>: Focus / Frame selection<br>"
            "• <b>Ctrl+Z / Ctrl+Y</b>: Undo / Redo",
        )
