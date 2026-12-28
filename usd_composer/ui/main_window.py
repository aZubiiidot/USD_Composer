"""
Main Window for USD Composer with Houdini Solaris-style PaneTab & Splitter workspace,
multi-instance panels, Pin (selection lock), and keyboard tab navigation.
"""

from typing import Optional
import logging
import os
import sys
import threading
import time
import shiboken6
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QSplitter,
    QStatusBar,
    QLabel,
    QProgressBar,
    QApplication,
    QLineEdit,
    QTextEdit,
    QPlainTextEdit,
    QAbstractSpinBox,
    QComboBox,
    QSlider,
    QCheckBox,
    QGraphicsTextItem,
    QGraphicsProxyWidget,
    QGraphicsView,
)
from PySide6.QtCore import Qt, QEvent, QTimer, Signal
from PySide6.QtGui import QUndoStack, QIcon, QCursor

from pxr import Gf
from usd_composer.core.busy_progress import register_busy_handler, unregister_busy_handler
from usd_composer.core.graph import NodeGraph
from usd_composer.core.evaluator import Evaluator
from usd_composer.core.stage_cache import StageCache
from usd_composer.core.project import Project
from usd_composer.ui.theme import HOUDINI_DARK_QSS
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.workspace import WorkspaceManager
from usd_composer.ui.node_editor.scene import NodeScene
from usd_composer.ui.node_editor.view import NodeView
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
from usd_composer.ui.scene_graph.details_panel import SceneGraphDetails
from usd_composer.ui.scene_graph.layers_panel import SceneGraphLayers
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget as HydraViewport
from usd_composer.ui.timeline.transport_bar import TransportBar


from usd_composer.ui.menu_builder import MenuBuilderMixin
from usd_composer.ui.graph_viewport_bridge import GraphViewportBridgeMixin

_LOGGER = logging.getLogger(__name__)


class ComposerMainWindow(MenuBuilderMixin, GraphViewportBridgeMixin, QMainWindow):
    _busy_begin_sig = Signal(str, int)
    _busy_update_sig = Signal(int, object, object)
    _busy_end_sig = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy_stack = []
        self._skip_close_save_prompt: bool = False
        self._in_event_filter_forward: bool = False
        self._busy_begin_sig.connect(self._on_busy_begin_gui, Qt.QueuedConnection)
        self._busy_update_sig.connect(self._on_busy_update_gui, Qt.QueuedConnection)
        self._busy_end_sig.connect(self._on_busy_end_gui, Qt.QueuedConnection)
        app_icon = IconManager.get_icon("app/usd_composer.ico", size=32)
        if app_icon.isNull():
            app_icon = IconManager.get_icon("app/usd_composer.svg", size=32)
        self.setWindowIcon(app_icon)
        self.resize(1600, 1000)
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.setStyleSheet(HOUDINI_DARK_QSS)
        else:
            self.setStyleSheet(HOUDINI_DARK_QSS)

        # Core engine
        self.graph = NodeGraph()
        self.stage_cache = StageCache()
        self.evaluator = Evaluator(self.graph, self.stage_cache)
        self.project = Project(self.graph)
        self._update_window_title()
        self.undo_stack = QUndoStack(self)

        # Shared NodeScene so multiple Node Editor tabs view/edit the same graph
        self.shared_node_scene = NodeScene(self.graph, parent=self)
        self._active_selected_node_id: Optional[str] = None
        self._active_selected_prim_path: Optional[str] = None
        self._pending_transform_only_cook: bool = False

        # Central container (Workspace Splitters + Bottom TransportBar)
        self.central_container = QWidget(self)
        central_layout = QVBoxLayout(self.central_container)
        central_layout.setContentsMargins(2, 2, 2, 2)
        central_layout.setSpacing(2)
        self.setCentralWidget(self.central_container)

        self.workspace = WorkspaceManager(self._create_panel_widget, self.central_container)
        central_layout.addWidget(self.workspace.root_splitter, 1)

        self.transport_bar = TransportBar(self.central_container)
        central_layout.addWidget(self.transport_bar, 0)

        self._setup_default_workspace()
        self._setup_menus()
        self._setup_shortcuts()
        self._wire_core_signals()
        self.workspace.panel_pin_changed.connect(self._on_panel_pin_changed)
        self.apply_preferences(initial_startup=True)

        app = QApplication.instance()
        if app:
            app.installEventFilter(self)

        # Give initial focus to the primary viewport so 'D'/'W'/'Q'/'E'/'R'/'F' shortcuts work immediately on empty scenes
        vps = self.workspace.get_instances_by_type("viewport")
        if vps and getattr(vps[0], "widget", None) is not None:
            vps[0].widget.setFocus(Qt.OtherFocusReason)

    def _create_panel_widget(self, panel_type: str) -> QWidget:
        """Factory creating and wiring a new panel widget instance of the requested type."""
        if panel_type == "node_editor":
            from usd_composer.ui.node_editor.panel import NodeEditorPanel

            panel = NodeEditorPanel(
                self.graph,
                undo_stack=self.undo_stack,
                shared_scene=self.shared_node_scene,
                parent=self,
            )
            panel.node_selected.connect(self._on_node_selected)
            panel.material_selection_changed.connect(
                lambda obj, p=panel.material_panel: self._on_material_network_selection_changed(obj, p)
            )
            panel.material_graph_modified.connect(self._on_material_network_modified)
            return panel

        elif panel_type == "viewport":
            vp = HydraViewport(self)
            vp.undo_stack = self.undo_stack
            vp.prim_selected.connect(self._on_viewport_prim_selected)
            vp.prims_selected.connect(self._on_viewport_prims_selected)
            vp.prim_transform_interactive.connect(self._on_viewport_prim_transform_interactive)
            vp.prim_transform_committed.connect(self._on_viewport_prim_transform_committed)
            try:
                vp.prim_transform_committed[str, object, object, object, object, object, object].connect(
                    self._on_viewport_prim_transform_committed
                )
            except Exception as _exc:
                _LOGGER.debug("Overloaded prim_transform_committed connect fallback: %s", _exc)
            if self.graph.display_node_id:
                vp.current_time = float(self.transport_bar.current_frame)
                st = self.evaluator.evaluate_to_node(
                    target_node_id=self.graph.display_node_id,
                    time_code=self.transport_bar.current_frame,
                )
                vp.set_stage(st)
            return vp

        elif panel_type == "parameters":
            panel = ParameterPanel(self)
            panel.undo_stack = self.undo_stack
            panel.node_renamed.connect(self._on_node_renamed)
            panel.parameter_changed.connect(self._on_parameter_panel_changed)
            panel.parameter_interactive_changed.connect(self._on_parameter_interactive_changed)
            if self._active_selected_node_id:
                panel.set_node(self.graph.get_node(self._active_selected_node_id))
            return panel

        elif panel_type == "scene_tree":
            tree = SceneGraphTree(self)
            tree.prim_selected.connect(self._on_tree_prim_selected)
            tree.prims_selected.connect(self._on_tree_prims_selected)
            tree.prim_double_clicked.connect(
                lambda _p: self.viewport_3d.focus_selection() if self.viewport_3d is not None else None
            )
            tree.local_mute_changed.connect(self._on_tree_local_mute_changed)
            st = self._get_current_inspection_stage()
            if st:
                tree.set_stage(st)
            return tree

        elif panel_type == "scene_details":
            details = SceneGraphDetails(self)
            details.layer_selected.connect(self._on_layer_selected_from_details)
            st = self._get_current_inspection_stage()
            if st:
                details.set_stage(st)
            if self._active_selected_prim_path:
                details.inspect_prim(self._active_selected_prim_path)
            return details

        elif panel_type == "scene_layers":
            layers = SceneGraphLayers(self, stage_cache=self.stage_cache)
            layers.layer_selected.connect(self._on_layer_selected_from_details)
            st = self._get_current_inspection_stage()
            if st:
                layers.set_stage(st)
            return layers

        elif panel_type == "ascii_inspector":
            ascii_insp = AsciiInspector(self.stage_cache, self)
            if self._active_selected_node_id:
                ascii_insp.set_selected_node(self.graph.get_node(self._active_selected_node_id))
            st = self._get_current_inspection_stage()
            if st:
                ascii_insp.set_stage(st)
            return ascii_insp

        return QWidget(self)

    def _update_window_title(self):
        project_path = self.project.file_path if (hasattr(self, "project") and self.project and self.project.file_path) else "Untitled"
        self.setWindowTitle(f"USD Composer | {project_path}")

    def _setup_default_workspace(self):
        """Builds the default layout matching the reference screenshot:
        - Top-left: 3D Viewport
        - Bottom-left: Scene Graph Tree, Scene Graph Details, and Scene Graph Layers / ASCII Inspector
        - Top-right: Parameters
        - Bottom-right: Node Editor
        """
        self.workspace.root_splitter.setOrientation(Qt.Horizontal)
        self.workspace.root_splitter.setChildrenCollapsible(False)

        # Left column (Vertical): Viewport on top, Outliner & Inspectors below
        left_splitter = QSplitter(Qt.Vertical, self.workspace.root_splitter)
        self.left_splitter = left_splitter
        left_splitter.setChildrenCollapsible(False)
        pane_viewport = self.workspace.create_pane()
        left_splitter.addWidget(pane_viewport)

        # Bottom row of left column (Horizontal): Tree | Details | (Layers / ASCII)
        bottom_left_splitter = QSplitter(Qt.Horizontal, left_splitter)
        self.bottom_left_splitter = bottom_left_splitter
        bottom_left_splitter.setChildrenCollapsible(False)

        pane_tree = self.workspace.create_pane()
        bottom_left_splitter.addWidget(pane_tree)

        pane_layers = self.workspace.create_pane()
        bottom_left_splitter.addWidget(pane_layers)
        bottom_left_splitter.setSizes([740, 560])

        left_splitter.addWidget(bottom_left_splitter)
        left_splitter.setSizes([640, 380])

        # Right column (Vertical): Parameters on top, Node Editor below (split 50/50)
        right_splitter = QSplitter(Qt.Vertical, self.workspace.root_splitter)
        self.right_splitter = right_splitter
        right_splitter.setChildrenCollapsible(False)
        pane_params = self.workspace.create_pane()
        pane_nodes = self.workspace.create_pane()
        right_splitter.addWidget(pane_params)
        right_splitter.addWidget(pane_nodes)
        right_splitter.setStretchFactor(0, 1)
        right_splitter.setStretchFactor(1, 1)
        right_splitter.setSizes([500, 500])

        self.workspace.root_splitter.addWidget(left_splitter)
        self.workspace.root_splitter.addWidget(right_splitter)
        self.workspace.root_splitter.setSizes([1300, 620])

        # Populate instances
        inst_vp = self.workspace.create_panel_in_pane("viewport", pane_viewport)
        inst_tree = self.workspace.create_panel_in_pane("scene_tree", pane_tree)
        inst_layers = self.workspace.create_panel_in_pane("scene_layers", pane_layers)
        inst_params = self.workspace.create_panel_in_pane("parameters", pane_params)
        inst_nodes = self.workspace.create_panel_in_pane("node_editor", pane_nodes)

        self.scene_tree: SceneGraphTree = inst_tree.widget
        self.scene_details: SceneGraphDetails = self.scene_tree.details_panel
        self.scene_layers: SceneGraphLayers = inst_layers.widget
        self.viewport_3d: HydraViewport = inst_vp.widget
        self.node_editor_panel = inst_nodes.widget
        self.node_view: NodeView = inst_nodes.widget.stage_view
        self.param_panel: ParameterPanel = inst_params.widget
        self.ascii_inspector: AsciiInspector = self.scene_layers.ascii_inspector

        # Starting layout: Metadata/Value tabs collapsed, Tree/Details split ~32/68, right-side ASCII Inspector visible
        self.scene_details.btn_hide_bottom.setChecked(True)
        self.scene_tree.splitter.setSizes([240, 500])
        self.scene_layers.btn_show_ascii.setChecked(True)

        # Double-click prim in tree to frame/focus in 3D Viewport
        self.scene_tree.prim_double_clicked.connect(
            lambda _p: self.viewport_3d.focus_selection() if self.viewport_3d is not None else None
        )

        # Forward layer clicks in Details panel and Layers panel to ASCII Inspector
        self.scene_tree.layer_selected.connect(self._on_layer_selected_from_details)
        self.scene_layers.layer_selected.connect(self._on_layer_selected_from_details)

        # Backward-compatibility alias for tests referencing dock_params
        self.dock_params = inst_params.widget

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.busy_label = QLabel("", self.status_bar)
        self.busy_label.setObjectName("BusyStatusLabel")
        self.busy_label.setVisible(False)
        self.busy_progress = QProgressBar(self.status_bar)
        self.busy_progress.setRange(0, 0)
        self.busy_progress.setFixedWidth(150)
        self.busy_progress.setMaximumHeight(14)
        self.busy_progress.setTextVisible(False)
        self.busy_progress.setVisible(False)
        self.status_bar.addPermanentWidget(self.busy_label)
        self.status_bar.addPermanentWidget(self.busy_progress)
        register_busy_handler(self.begin_busy, self.update_busy, self.end_busy)
        self.status_bar.showMessage("Ready. Press TAB in the Node Editor to add nodes.")

    def begin_busy(self, label: str = "Working...", maximum: int = 0) -> None:
        if threading.current_thread() is threading.main_thread():
            self._on_busy_begin_gui(str(label or "Working..."), int(maximum))
        else:
            self._busy_begin_sig.emit(str(label or "Working..."), int(maximum))

    def update_busy(self, value: int = 0, label: Optional[str] = None, maximum: Optional[int] = None) -> None:
        if threading.current_thread() is threading.main_thread():
            self._on_busy_update_gui(int(value), label, maximum)
        else:
            self._busy_update_sig.emit(int(value), label, maximum)

    def end_busy(self) -> None:
        if threading.current_thread() is threading.main_thread():
            self._on_busy_end_gui()
        else:
            self._busy_end_sig.emit()

    def _on_busy_begin_gui(self, label: str, maximum: int) -> None:
        if not shiboken6.isValid(self) or not shiboken6.isValid(self.busy_progress) or not shiboken6.isValid(self.busy_label):
            return
        max_v = max(0, int(maximum))
        self._busy_stack.append([str(label or "Working..."), 0, max_v])
        self.busy_label.setText(self._busy_stack[-1][0])
        self.busy_progress.setRange(0, max_v)
        if max_v > 0:
            self.busy_progress.setValue(0)
        self.busy_label.setVisible(True)
        self.busy_progress.setVisible(True)

    def _on_busy_update_gui(self, value: int, label: Optional[str], maximum: Optional[int]) -> None:
        if not self._busy_stack or not shiboken6.isValid(self) or not shiboken6.isValid(self.busy_progress):
            return
        top = self._busy_stack[-1]
        if label is not None:
            top[0] = str(label)
            if shiboken6.isValid(self.busy_label):
                self.busy_label.setText(top[0])
        if maximum is not None:
            top[2] = max(0, int(maximum))
            self.busy_progress.setRange(0, top[2])
        top[1] = int(value)
        if top[2] > 0:
            self.busy_progress.setValue(max(0, min(top[2], top[1])))

    def _on_busy_end_gui(self) -> None:
        if self._busy_stack:
            self._busy_stack.pop()
        if not shiboken6.isValid(self) or not shiboken6.isValid(self.busy_progress) or not shiboken6.isValid(self.busy_label):
            return
        if self._busy_stack:
            lbl, val, max_v = self._busy_stack[-1]
            self.busy_label.setText(lbl)
            self.busy_progress.setRange(0, max_v)
            if max_v > 0:
                self.busy_progress.setValue(max(0, min(max_v, val)))
            self.busy_label.setVisible(True)
            self.busy_progress.setVisible(True)
        else:
            self.busy_progress.setRange(0, 0)
            self.busy_progress.setVisible(False)
            self.busy_label.setText("")
            self.busy_label.setVisible(False)

    @property
    def node_editor_panel(self):
        return self._resolve_live_panel("_node_editor_panel_ref", "node_editor")

    @node_editor_panel.setter
    def node_editor_panel(self, val):
        self._node_editor_panel_ref = val

    @property
    def node_view(self) -> Optional[NodeView]:
        w = getattr(self, "_node_view_ref", None)
        if w is not None and shiboken6.isValid(w):
            return w
        nep = self.node_editor_panel
        if nep is not None and shiboken6.isValid(nep):
            sv = getattr(nep, "stage_view", None)
            if sv is not None and shiboken6.isValid(sv):
                self._node_view_ref = sv
                return sv
        self._node_view_ref = None
        return None

    @node_view.setter
    def node_view(self, val):
        self._node_view_ref = val

    @property
    def dock_params(self):
        w = getattr(self, "_dock_params_ref", None)
        if w is not None and shiboken6.isValid(w):
            return w
        return self.param_panel

    @dock_params.setter
    def dock_params(self, val):
        self._dock_params_ref = val

    def _resolve_live_panel(self, cached_attr: str, panel_type: str):
        w = getattr(self, cached_attr, None)
        if hasattr(self, "workspace"):
            insts = self.workspace.get_instances_by_type(panel_type)
            live_widgets = [i.widget for i in insts]
            if w is not None and shiboken6.isValid(w) and w in live_widgets:
                return w
            if live_widgets:
                setattr(self, cached_attr, live_widgets[0])
                return live_widgets[0]
            setattr(self, cached_attr, None)
            return None
        if w is not None and shiboken6.isValid(w):
            return w
        setattr(self, cached_attr, None)
        return None

    @property
    def viewport_3d(self) -> Optional[HydraViewport]:
        return self._resolve_live_panel("_viewport_3d_ref", "viewport")

    @viewport_3d.setter
    def viewport_3d(self, val):
        self._viewport_3d_ref = val

    @property
    def param_panel(self) -> Optional[ParameterPanel]:
        return self._resolve_live_panel("_param_panel_ref", "parameters")

    @param_panel.setter
    def param_panel(self, val):
        self._param_panel_ref = val

    @property
    def scene_tree(self) -> Optional[SceneGraphTree]:
        return self._resolve_live_panel("_scene_tree_ref", "scene_tree")

    @scene_tree.setter
    def scene_tree(self, val):
        self._scene_tree_ref = val

    @property
    def scene_details(self) -> Optional[SceneGraphDetails]:
        w = getattr(self, "_scene_details_ref", None)
        if w is not None and shiboken6.isValid(w):
            return w
        st = self.scene_tree
        if st is not None and hasattr(st, "details_panel") and shiboken6.isValid(st.details_panel):
            self._scene_details_ref = st.details_panel
            return st.details_panel
        return self._resolve_live_panel("_scene_details_ref", "scene_details")

    @scene_details.setter
    def scene_details(self, val):
        self._scene_details_ref = val

    @property
    def scene_layers(self) -> Optional[SceneGraphLayers]:
        return self._resolve_live_panel("_scene_layers_ref", "scene_layers")

    @scene_layers.setter
    def scene_layers(self, val):
        self._scene_layers_ref = val

    @property
    def ascii_inspector(self) -> Optional[AsciiInspector]:
        w = getattr(self, "_ascii_inspector_ref", None)
        if w is not None and shiboken6.isValid(w):
            return w
        sl = self.scene_layers
        if sl is not None and hasattr(sl, "ascii_inspector") and shiboken6.isValid(sl.ascii_inspector):
            self._ascii_inspector_ref = sl.ascii_inspector
            return sl.ascii_inspector
        return self._resolve_live_panel("_ascii_inspector_ref", "ascii_inspector")

    @ascii_inspector.setter
    def ascii_inspector(self, val):
        self._ascii_inspector_ref = val

    def _wire_core_signals(self):
        self.graph.on_graph_dirty.append(self._cook_graph)
        self.evaluator.on_evaluation_error.append(self._on_evaluation_error)
        self.evaluator.on_evaluation_cancelled.append(self._on_evaluation_cancelled)
        self.transport_bar.frame_changed.connect(self._on_frame_changed)
        self.transport_bar.playback_state_changed.connect(self._on_playback_state_changed)
        self.graph.on_display_changed.append(self._on_display_flag_changed)

    def _on_escape_pressed(self):
        self.evaluator.request_cancel()

    def _on_evaluation_cancelled(self):
        self.status_bar.showMessage("Cooking cancelled by user (ESC). Next edit will restart.", 4000)

    def _get_current_inspection_stage(self):
        target_id = self._active_selected_node_id or self.graph.display_node_id
        if target_id and target_id in self.graph.nodes:
            return self.evaluator.evaluate_to_node(
                target_node_id=target_id, time_code=self.transport_bar.current_frame
            )
        return None

    def _toggle_snap_to_grid(self, checked: bool):
        self.shared_node_scene.snap_to_grid = checked
        status = "enabled" if checked else "disabled"
        self.status_bar.showMessage(f"Snap to Grid {status}.", 2000)

    def _cook_graph(self):
        if not self.graph.nodes:
            self.stage_cache.clear()
            for inst in self.workspace.instances:
                w = inst.widget
                if w is None or not shiboken6.isValid(w):
                    continue
                inst._last_stage_token = None
                if inst.panel_type == "parameters":
                    w.set_node(None)
                elif inst.panel_type == "ascii_inspector":
                    w.set_selected_node(None)
                    w.set_stage(None)
                elif inst.panel_type in ("scene_tree", "scene_details", "scene_layers", "viewport"):
                    w.set_stage(None)
            self.status_bar.showMessage("Graph is empty.", 2000)
            return

        transform_only = self._pending_transform_only_cook
        self._pending_transform_only_cook = False

        t0 = time.perf_counter()
        cur_frame = self.transport_bar.current_frame
        self.begin_busy("Cooking stage...")
        try:
            display_stage = self.evaluator.evaluate_to_node(
                target_node_id=self.graph.display_node_id,
                time_code=cur_frame,
            )
            dur_ms = (time.perf_counter() - t0) * 1000.0
            eval_ver = self.evaluator.eval_version

            # Update all panels (including Pinned panels, using their locked node_id!)
            for inst in self.workspace.instances:
                w = inst.widget
                if w is None or not shiboken6.isValid(w):
                    continue
                target_nid = inst.pinned_node_id if inst.is_pinned else (self._active_selected_node_id or self.graph.display_node_id)

                if inst.panel_type == "viewport":
                    vp_nid = inst.pinned_node_id if inst.is_pinned else self.graph.display_node_id
                    if vp_nid and vp_nid != self.graph.display_node_id:
                        st = self.evaluator.evaluate_to_node(vp_nid, time_code=cur_frame)
                    else:
                        st = display_stage
                    token = (id(st), self.evaluator.eval_version, cur_frame)
                    if getattr(inst, "_last_stage_token", None) != token:
                        inst._last_stage_token = token
                        w.set_stage(st, transform_only=transform_only)

                elif inst.panel_type == "parameters":
                    w.refresh_resolved_displays()

                elif inst.panel_type in ("scene_tree", "scene_details", "scene_layers"):
                    if transform_only and inst.panel_type in ("scene_tree", "scene_layers"):
                        continue
                    tree_nid = inst.pinned_node_id if inst.is_pinned else (self._active_selected_node_id or self.graph.display_node_id)
                    st = (
                        self.evaluator.evaluate_to_node(tree_nid, time_code=cur_frame)
                        if (tree_nid and tree_nid != self.graph.display_node_id)
                        else display_stage
                    )
                    if st:
                        token = (id(st), self.evaluator.eval_version, cur_frame)
                        if getattr(inst, "_last_stage_token", None) != token:
                            inst._last_stage_token = token
                            w.set_stage(st)

                elif inst.panel_type == "ascii_inspector":
                    st = (
                        self.evaluator.evaluate_to_node(target_nid, time_code=cur_frame)
                        if (target_nid and target_nid != self.graph.display_node_id)
                        else display_stage
                    )
                    if st:
                        token = (id(st), self.evaluator.eval_version, cur_frame, target_nid)
                        if getattr(inst, "_last_stage_token", None) != token:
                            inst._last_stage_token = token
                            w.set_stage(st)
        finally:
            self.end_busy()

        if hasattr(self, "shared_node_scene") and self.shared_node_scene is not None:
            self.shared_node_scene.sync_node_error_states()
        for ne_inst in self.workspace.get_instances_by_type("node_editor"):
            ne_w = ne_inst.widget
            mp = getattr(ne_w, "material_panel", None) if (ne_w is not None and shiboken6.isValid(ne_w)) else None
            if mp is not None and getattr(mp, "scene", None) is not None and hasattr(mp.scene, "sync_diagnostics"):
                mp.scene.sync_diagnostics()

        vp_live = self.viewport_3d
        renderer = getattr(vp_live, "renderer", None) if (vp_live is not None and shiboken6.isValid(vp_live)) else None
        prims = getattr(renderer, "total_prims", 0) if renderer else 0
        verts = getattr(renderer, "total_verts", 0) if renderer else 0
        self.status_bar.showMessage(
            f"Cook: {dur_ms:.1f}ms | Prims: {prims} | Verts: {verts:,}", 3000
        )

    def _on_evaluation_complete(self, stage, node_id: Optional[str]):
        if node_id == self.graph.display_node_id:
            prev_id = getattr(self, "_last_eval_stage_id", None)
            transform_only = prev_id is not None and prev_id == id(stage)
            self._last_eval_stage_id = id(stage) if stage is not None else None
            for inst in self.workspace.get_instances_by_type("viewport"):
                if not inst.is_pinned and inst.widget is not None and shiboken6.isValid(inst.widget):
                    inst.widget.set_stage(stage, transform_only=transform_only)
            has_active_sel = bool(getattr(self, "_active_selected_node_id", None) and self._active_selected_node_id in self.graph.nodes)
            if not has_active_sel and stage is not None:
                for ptype in ("scene_tree", "scene_details", "scene_layers", "ascii_inspector"):
                    for inst in self.workspace.get_instances_by_type(ptype):
                        w = inst.widget
                        if not inst.is_pinned and w is not None and shiboken6.isValid(w) and w.isVisible():
                            if hasattr(w, "set_stage"):
                                w.set_stage(stage)

    def _on_evaluation_error(self, node_id: str, message: str):
        _LOGGER.error("Node evaluation error (%s): %s", node_id, message)
        self.status_bar.showMessage(f"Evaluation error on node: {node_id}", 5000)
        if hasattr(self, "shared_node_scene") and self.shared_node_scene is not None:
            self.shared_node_scene.sync_node_error_states()

    def _on_playback_state_changed(self, playing: bool):
        for inst in self.workspace.get_instances_by_type("viewport"):
            if inst.widget is not None and shiboken6.isValid(inst.widget) and hasattr(inst.widget, "set_playback_active"):
                inst.widget.set_playback_active(playing)

    def _on_frame_changed(self, frame: float):
        # Viewports already update animated transforms & deforming meshes in-place via set_time_code().
        for n in self.graph.nodes.values():
            if getattr(n, "node_type", "") == "python_script":
                n.mark_dirty()
                self.graph._mark_node_and_downstream_dirty(n.id)
        needs_eval = any(n.is_dirty for n in self.graph.nodes.values())
        for inst in self.workspace.get_instances_by_type("viewport"):
            if inst.widget is not None and shiboken6.isValid(inst.widget):
                inst.widget.set_time_code(frame)
        st_tree = self.scene_tree
        if st_tree is not None and shiboken6.isValid(st_tree):
            dp = getattr(st_tree, "details_panel", None)
            if dp is not None and shiboken6.isValid(dp) and hasattr(dp, "set_time_code"):
                dp.set_time_code(frame)
        for inst in self.workspace.get_instances_by_type("scene_details"):
            if inst.widget is not None and shiboken6.isValid(inst.widget) and hasattr(inst.widget, "set_time_code"):
                inst.widget.set_time_code(frame)
        if needs_eval:
            st = self.evaluator.evaluate_to_node(time_code=frame)
            self._on_evaluation_complete(st, self.graph.display_node_id)
            if st is not None:
                for ptype in ("scene_tree", "scene_layers", "ascii_inspector"):
                    for inst in self.workspace.get_instances_by_type(ptype):
                        w = inst.widget
                        if w is not None and shiboken6.isValid(w) and hasattr(w, "set_stage"):
                            w.set_stage(st)
        for inst in self.workspace.get_instances_by_type("parameters"):
            if inst.widget is not None and shiboken6.isValid(inst.widget):
                inst.widget.refresh_resolved_displays()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._on_escape_pressed()
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        if getattr(self, "_in_event_filter_forward", False):
            return False
        if event.type() != QEvent.KeyPress:
            return False
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return False
        if isinstance(watched, QWidget) and watched.window() is not self:
            return False
        # Preserve inline/text/control focus without stealing keys on pointer drift
        fw = QApplication.focusWidget()
        if fw is not None and shiboken6.isValid(fw):
            if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QSlider, QCheckBox, QComboBox)):
                return super().eventFilter(watched, event)
            if isinstance(fw, QGraphicsView):
                sc = fw.scene() if hasattr(fw, "scene") else None
                fi = sc.focusItem() if sc is not None else None
                if isinstance(fi, QGraphicsTextItem) and bool(fi.textInteractionFlags() & Qt.TextEditorInteraction):
                    return super().eventFilter(watched, event)
                if isinstance(fi, QGraphicsProxyWidget) and isinstance(fi.widget(), (QLineEdit, QTextEdit, QPlainTextEdit)):
                    return super().eventFilter(watched, event)

        # Determine widget under mouse cursor
        pos = QCursor.pos()
        under_mouse = QApplication.widgetAt(pos)
        if under_mouse is not None and shiboken6.isValid(under_mouse):
            target_focus = None
            # Check Details instances first (may be docked inside SceneGraphTree splitter)
            st_live = self.scene_tree
            embedded_dp = getattr(st_live, "details_panel", None) if (st_live is not None and shiboken6.isValid(st_live)) else None
            if embedded_dp is not None and shiboken6.isValid(embedded_dp) and (embedded_dp.isAncestorOf(under_mouse) or embedded_dp == under_mouse):
                target_focus = getattr(embedded_dp, "summary_tree", embedded_dp)
            if not target_focus:
                for inst in (self.workspace.get_instances_by_type("scene_details") + self.workspace.get_instances_by_type("details")):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w) and (w.isAncestorOf(under_mouse) or w == under_mouse):
                        target_focus = getattr(w, "summary_tree", w)
                        break
            # Check Tree instances
            if not target_focus:
                for inst in (self.workspace.get_instances_by_type("scene_tree") + self.workspace.get_instances_by_type("tree")):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w) and (w.isAncestorOf(under_mouse) or w == under_mouse):
                        target_focus = getattr(w, "tree", w)
                        break
            # Check Viewport instances (forward 'D' from Display Panel to close it, otherwise preserve panel focus)
            if not target_focus:
                for inst in self.workspace.get_instances_by_type("viewport"):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w) and (w.isAncestorOf(under_mouse) or w == under_mouse):
                        dp = getattr(w, "_display_settings_panel", None) or getattr(w, "display_panel", None)
                        if dp is not None and shiboken6.isValid(dp) and (dp.isAncestorOf(under_mouse) or dp == under_mouse):
                            if hasattr(event, "key") and event.key() == Qt.Key_D and event.modifiers() == Qt.NoModifier:
                                target_focus = w
                                break
                            return super().eventFilter(watched, event)
                        target_focus = w
                        break
            # Check Node Editor instances (routes focus to Stage NodeView or nested MaterialNetworkView)
            if not target_focus:
                for inst in self.workspace.get_instances_by_type("node_editor"):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w) and (w.isAncestorOf(under_mouse) or w == under_mouse):
                        target_focus = w.get_active_focus_widget() if hasattr(w, "get_active_focus_widget") else w
                        break
            # Check Ascii Inspector instances
            if not target_focus:
                for inst in self.workspace.get_instances_by_type("ascii_inspector"):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w) and (w.isAncestorOf(under_mouse) or w == under_mouse):
                        target_focus = getattr(w, "text_edit", w)
                        break
            # Check Layers Inspector (which embeds an AsciiInspector or Tree)
            if not target_focus:
                for inst in self.workspace.get_instances_by_type("scene_layers"):
                    w = inst.widget
                    if w is not None and shiboken6.isValid(w):
                        ai = getattr(w, "ascii_inspector", None)
                        if ai is not None and shiboken6.isValid(ai) and (ai.isAncestorOf(under_mouse) or ai == under_mouse):
                            target_focus = getattr(ai, "text_edit", ai)
                            break
                        if w.isAncestorOf(under_mouse) or w == under_mouse:
                            target_focus = getattr(w, "tree", w)
                            break

            if target_focus is not None and shiboken6.isValid(target_focus) and target_focus != fw:
                effective_target = target_focus.focusProxy() or target_focus
                if (
                    target_focus is watched
                    or effective_target is watched
                    or effective_target == fw
                    or (fw is not None and shiboken6.isValid(fw) and target_focus.isAncestorOf(fw))
                ):
                    return super().eventFilter(watched, event)

                target_focus.setFocus(Qt.MouseFocusReason)
                self._in_event_filter_forward = True
                try:
                    QApplication.sendEvent(target_focus, event)
                finally:
                    self._in_event_filter_forward = False
                return True

        return super().eventFilter(watched, event)

    def apply_preferences(self, initial_startup: bool = False):
        """Applies user preferences from PreferencesManager to undo stack, node scene, and viewports."""
        from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
        from usd_composer.renderer.textures import TextureManager
        prev_tex_caps = (
            int(getattr(TextureManager, "VIEWPORT_MAX_DIM", 2048) or 2048),
            int(getattr(TextureManager, "DDS_SIDECAR_MAX_DIM", 2048) or 0),
        )
        prefs = PreferencesManager.get_instance()
        apply_runtime_preferences(prefs)
        cur_tex_caps = (
            int(getattr(TextureManager, "VIEWPORT_MAX_DIM", 2048) or 2048),
            int(getattr(TextureManager, "DDS_SIDECAR_MAX_DIM", 2048) or 0),
        )
        tex_caps_changed = (not initial_startup) and (prev_tex_caps != cur_tex_caps)
        self.undo_stack.setUndoLimit(max(10, int(prefs.get("general.undo_limit", 100) or 100)))
        ws = str(prefs.get("general.wire_style", "rounded") or "rounded")
        if hasattr(self.shared_node_scene, "set_wire_style"):
            self.shared_node_scene.set_wire_style(ws)
        snap = bool(prefs.get("general.snap_to_grid", False))
        self.shared_node_scene.snap_to_grid = snap

        low_spec = bool(prefs.get("viewport.low_spec_mode", False))
        raw_msaa = prefs.get("viewport.msaa_samples", 4)
        msaa = 0 if low_spec else int(4 if raw_msaa is None else raw_msaa)
        fxaa = False if low_spec else bool(prefs.get("viewport.enable_fxaa", True))
        def_eng = str(prefs.get("viewport.default_renderer", "OpenGL") or "OpenGL")
        res_mode = str(prefs.get("viewport.vram_residency_mode", "exclusive") or "exclusive").strip().lower()
        if res_mode not in ("exclusive", "keep_both"):
            res_mode = "exclusive"

        for inst in self.workspace.get_instances_by_type("viewport"):
            vp = inst.widget
            if not vp:
                continue
            vp.vram_residency_mode = res_mode
            vp.renderer.vram_residency_mode = res_mode
            if low_spec:
                vp.renderer.apply_quality_preset("Draft")
                vp.renderer.aa_msaa_samples = 0
                vp.renderer.enable_ao = False
                vp.renderer.ao_mode = "Off"
                vp.renderer.enable_shadows = False
                vp.renderer.shadow_mode = "Off"
                vp.renderer.enable_aa = False
                vp.renderer.aa_mode = "Off"
            else:
                if initial_startup:
                    preset_pref = str(prefs.get("viewport.opengl_quality_preset", "High") or "High")
                    if preset_pref in ("Draft", "Standard", "High", "Ultra"):
                        vp.renderer.apply_quality_preset(preset_pref)
                sh_mode = str(prefs.get("viewport.shadow_mode", "PCSS"))
                ao_mode = str(prefs.get("viewport.ao_mode", "XeGTAO"))
                aa_mode = str(prefs.get("viewport.aa_mode", "TAA"))
                if not bool(prefs.get("viewport.enable_shadows_by_default", True)):
                    sh_mode = "Off"
                if not bool(prefs.get("viewport.enable_ssao_by_default", True)):
                    ao_mode = "Off"
                vp.renderer.shadow_mode = sh_mode
                if sh_mode != "Off":
                    vp.renderer._last_shadow_mode = sh_mode
                vp.renderer.enable_shadows = (sh_mode != "Off")
                vp.renderer.shadow_map_size = int(prefs.get("viewport.shadow_map_resolution", 2048) or 2048)
                vp.renderer.ao_mode = ao_mode
                if ao_mode != "Off":
                    vp.renderer._last_ao_mode = ao_mode
                vp.renderer.enable_ao = (ao_mode != "Off")
                vp.renderer.enable_ltc_lights = bool(prefs.get("viewport.enable_ltc_lights", True))
                vp.renderer.enable_ssr = bool(prefs.get("viewport.enable_ssr", True))
                vp.renderer.enable_ssgi = bool(prefs.get("viewport.enable_ssgi", True))
                vp.renderer.enable_refraction = bool(prefs.get("viewport.enable_refraction", True))
                vp.renderer.enable_ssss = bool(prefs.get("viewport.enable_ssss", True))
                vp.renderer.enable_bloom = bool(prefs.get("viewport.enable_bloom", False))
                vp.renderer.aa_mode = aa_mode
                if aa_mode != "Off":
                    vp.renderer._last_aa_mode = aa_mode
                vp.renderer.aa_msaa_samples = msaa
                vp.renderer.enable_aa = (aa_mode != "Off") and (fxaa or (msaa > 0) or (aa_mode == "TAA"))
                raw_taa_sharp = prefs.get("viewport.taa_sharpness", 0.25)
                vp.renderer.taa_sharpness = float(0.25 if raw_taa_sharp is None else raw_taa_sharp)
                raw_exposure = prefs.get("viewport.exposure", 0.0)
                vp.renderer.exposure = float(0.0 if raw_exposure is None else raw_exposure)
            if initial_startup:
                def_shading = str(prefs.get("viewport.default_shading_mode", "Smooth Shaded"))
                if hasattr(vp, "draw_mode_combo") and vp.draw_mode_combo.findText(def_shading) >= 0:
                    vp.renderer.shading_mode = def_shading
            if hasattr(vp, "pathtracer") and vp.pathtracer is not None:
                vp.pathtracer.max_samples = int(prefs.get("viewport.pathtracer_max_samples", 128) or 128)
                vp.pathtracer.max_bounces = int(prefs.get("viewport.pathtracer_bounces", 3) or 3)
                vp.pathtracer.interactive_scale = 0.35 if low_spec else float(prefs.get("viewport.pathtracer_interactive_scale", 0.5) or 0.5)
                vp.pathtracer.rtx_enable_restir = bool(prefs.get("viewport.rtx_enable_restir", True))
                d_mode = str(prefs.get("viewport.rtx_denoiser_mode", "auto") or "auto").strip().lower()
                vp.pathtracer.rtx_denoiser_mode = d_mode
                vp.pathtracer.rtx_enable_denoiser = (d_mode != "off")
                vp.pathtracer.reset_accumulation()
            if tex_caps_changed:
                vp._scene_dirty = True
                if hasattr(vp.renderer, "invalidate_material_ssbo"):
                    vp.renderer.invalidate_material_ssbo(clear_gpu=False)
                if hasattr(vp, "pathtracer") and vp.pathtracer is not None and hasattr(vp.pathtracer, "mark_scene_dirty"):
                    vp.pathtracer.mark_scene_dirty()
            if hasattr(vp, "sync_ui_from_renderer"):
                vp.sync_ui_from_renderer()
            elif getattr(vp, "display_panel", None) is not None:
                vp.display_panel.sync_from_renderer()
            if initial_startup and hasattr(vp, "set_render_engine"):
                vp.set_render_engine(def_eng)
            vp.update()

        if hasattr(self, "_rebuild_recent_projects_menu"):
            self._rebuild_recent_projects_menu()

        if initial_startup and bool(prefs.get("general.reopen_last_project", False)):
            if not getattr(self, "_startup_file_loaded", False):
                recents = prefs.get_recent_projects()
                if recents and os.path.exists(recents[0]):
                    last_path = recents[0]
                    if hasattr(self, "_load_project_from_path"):
                        QTimer.singleShot(0, lambda p=last_path: self._load_project_from_path(p))

    def _on_material_network_selection_changed(self, obj, source_panel=None):
        if obj is None:
            return
        for inst in self.workspace.get_instances_by_type("parameters"):
            if not inst.is_pinned and inst.widget is not None and shiboken6.isValid(inst.widget):
                inst.widget.set_node(obj)

    def _on_material_network_modified(self, lib_node):
        if lib_node is not None:
            lib_node.mark_dirty()
            self.graph._mark_node_and_downstream_dirty(lib_node.id)
        for inst in self.workspace.get_instances_by_type("parameters"):
            if inst.widget is not None and shiboken6.isValid(inst.widget) and hasattr(inst.widget, "refresh_driven_inputs"):
                inst.widget.refresh_driven_inputs()
        self._cook_graph()

    def _on_parameter_panel_changed(self, nid: str, param_name: str, val: object):
        from usd_composer.core.material_network import MaterialBuilder, ShaderNodeInstance

        # Flush any queued displacement interactive scrub timer before committing full cook
        disp_timer = getattr(self, "_disp_scrub_timer", None)
        if disp_timer is not None:
            disp_timer.stop()
        self._disp_scrub_pending_gid = None

        # If a MaterialBuilder or ShaderNodeInstance was edited, mark its owning MaterialLibraryNode dirty
        sender_panel = self.sender()
        cur_obj = getattr(sender_panel, "current_node", None) if sender_panel is not None else None
        if isinstance(cur_obj, (MaterialBuilder, ShaderNodeInstance)):
            for inst in self.workspace.get_instances_by_type("node_editor"):
                ne = inst.widget
                mnet = getattr(ne, "material_panel", None) if (ne is not None and shiboken6.isValid(ne)) else None
                if mnet is not None and mnet.current_library_node is not None:
                    lib = mnet.current_library_node
                    if isinstance(cur_obj, MaterialBuilder) and cur_obj.id in lib.material_network.builders:
                        ne.refresh_from_library()
                        self._on_material_network_modified(lib)
                        return
                    if isinstance(cur_obj, ShaderNodeInstance):
                        b = mnet.scene.get_active_builder()
                        if b is not None and cur_obj.id in b.nodes:
                            if param_name == "__signature__":
                                b.prune_invalid_connections()
                            ne.refresh_from_library()
                            self._on_material_network_modified(lib)
                            return
        self._cook_graph()

    def _on_panel_pin_changed(self, inst, pinned: bool):
        if pinned:
            return
        inst.pinned_node_id = None
        w = getattr(inst, "widget", None)
        if w is None or not shiboken6.isValid(w):
            return
        pt = getattr(inst, "panel_type", "")
        if pt == "parameters":
            sel_id = getattr(self, "_active_selected_node_id", None)
            w.set_node(self.graph.get_node(sel_id) if sel_id else None)
        elif pt == "viewport":
            disp_id = getattr(self.graph, "display_node_id", None)
            if disp_id:
                st = self.evaluator.evaluate_to_node(
                    target_node_id=disp_id,
                    time_code=self.transport_bar.current_frame,
                )
                w.set_stage(st)
            else:
                w.set_stage(None)
        elif pt in ("scene_tree", "scene_details", "scene_layers", "ascii_inspector"):
            st = self._get_current_inspection_stage() if hasattr(self, "_get_current_inspection_stage") else None
            if hasattr(w, "set_stage"):
                w.set_stage(st)
            if pt == "scene_details" and getattr(self, "_active_selected_prim_path", None):
                w.inspect_prim(self._active_selected_prim_path)

    def collect_ui_state(self) -> dict:
        """Captures window layout, splitter sizes, node selection, camera, and viewport flags."""
        vp = self.viewport_3d
        cam = vp.camera if vp is not None else None
        ren = vp.renderer if vp is not None else None

        details_mode = "hide"
        sd = self.scene_details
        if sd is not None:
            if sd.btn_show_bottom.isChecked():
                details_mode = "bottom"
            elif sd.btn_show_right.isChecked():
                details_mode = "right"

        st = self.scene_tree
        sl = self.scene_layers

        nv_center = None
        try:
            c_pt = self.node_view.mapToScene(self.node_view.viewport().rect().center())
            t = self.node_view.transform()
            nv_center = [float(c_pt.x()), float(c_pt.y())]
            nv_scale = [float(t.m11()), float(t.m22())]
        except Exception:
            nv_scale = [1.0, 1.0]

        return {
            "window": {
                "maximized": bool(self.isMaximized()),
                "geometry": [self.x(), self.y(), self.width(), self.height()],
            },
            "splitters": {
                "root": self.workspace.root_splitter.sizes(),
                "left": self.left_splitter.sizes() if hasattr(self, "left_splitter") else [],
                "bottom_left": self.bottom_left_splitter.sizes() if hasattr(self, "bottom_left_splitter") else [],
                "right": self.right_splitter.sizes() if hasattr(self, "right_splitter") else [],
                "tree": st.splitter.sizes() if st is not None else [],
                "details": sd.splitter.sizes() if sd is not None else [],
                "layers": sl.splitter.sizes() if sl is not None else [],
            },
            "panels": {
                "details_mode": details_mode,
                "layers_show_ascii": bool(sl.btn_show_ascii.isChecked()) if sl is not None else False,
            },
            "active_selected_node_id": self._active_selected_node_id,
            "selected_prim_paths": st.get_selected_prims() if st is not None else [],
            "current_frame": float(self.transport_bar.current_frame),
            "node_editor": {
                "center": nv_center,
                "scale": nv_scale,
            },
            "camera": ({
                "target": [float(cam.target[0]), float(cam.target[1]), float(cam.target[2])],
                "distance": float(cam.distance),
                "yaw": float(cam.yaw),
                "pitch": float(cam.pitch),
                "focal_length": float(cam.focal_length),
                "horizontal_aperture": float(cam.horizontal_aperture),
                "vertical_aperture": float(cam.vertical_aperture),
                "fov": float(cam.fov),
                "near_clip": float(cam.near_clip),
                "far_clip": float(cam.far_clip),
                "persp_target": [float(cam.persp_target[0]), float(cam.persp_target[1]), float(cam.persp_target[2])],
                "persp_distance": float(cam.persp_distance),
                "persp_yaw": float(cam.persp_yaw),
                "persp_pitch": float(cam.persp_pitch),
                "persp_focal_length": float(cam.persp_focal_length),
                "persp_fov": float(cam.persp_fov),
                "active_view_name": cam.active_view_name,
                "active_camera_path": cam.active_camera_path,
                "is_orthographic": bool(cam.is_orthographic),
                "lock_to_view": bool(cam.lock_to_view),
            } if cam is not None else {}),
            "viewport": ({
                "show_grid": bool(vp.show_grid),
                "show_camera_mask": bool(vp.show_camera_mask),
                "show_safe_frames": bool(vp.show_safe_frames),
                "selection_kind_mode": vp.selection_kind_mode,
                "lighting_mode": getattr(ren, "lighting_mode", "Scene Lights"),
                "shading_mode": getattr(ren, "shading_mode", "Smooth Shaded"),
                "color_mode": getattr(ren, "color_mode", "ACES"),
                "show_dome_background": bool(getattr(ren, "show_dome_background", False)),
                "show_meshes": bool(getattr(ren, "show_meshes", True)),
                "show_lights": bool(getattr(ren, "show_lights", True)),
                "show_skeletons": bool(getattr(ren, "show_skeletons", False)),
                "show_textures": bool(getattr(ren, "show_textures", True)),
                "show_bboxes": bool(getattr(ren, "show_bboxes", False)),
                "enable_ao": bool(getattr(ren, "enable_ao", False)),
                "enable_shadows": bool(getattr(ren, "enable_shadows", False)),
                "enable_diffuse": bool(getattr(ren, "enable_diffuse", True)),
                "enable_specular": bool(getattr(ren, "enable_specular", True)),
                "enable_aa": bool(getattr(ren, "enable_aa", True)),
                "purpose_render": bool(vp.btn_render.isChecked()) if hasattr(vp, "btn_render") else True,
                "purpose_proxy": bool(vp.btn_proxy.isChecked()) if hasattr(vp, "btn_proxy") else False,
                "purpose_guide": bool(vp.btn_guide.isChecked()) if hasattr(vp, "btn_guide") else False,
            } if vp is not None else {}),
        }

    def apply_ui_state(self, state: dict):
        """Restores window layout, splitter sizes, node selection, camera, and viewport flags."""
        if not state or not isinstance(state, dict):
            return
        from pxr import Gf
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QTransform

        win_st = state.get("window", {})
        if win_st:
            if win_st.get("maximized"):
                self.showMaximized()
            elif isinstance(win_st.get("geometry"), list) and len(win_st["geometry"]) == 4:
                x, y, w, h = win_st["geometry"]
                self.setGeometry(int(x), int(y), int(w), int(h))

        panels_st = state.get("panels", {})
        d_mode = panels_st.get("details_mode")
        sd = self.scene_details
        if sd is not None and shiboken6.isValid(sd):
            if d_mode == "bottom":
                sd.btn_show_bottom.setChecked(True)
            elif d_mode == "right":
                sd.btn_show_right.setChecked(True)
            elif d_mode == "hide":
                sd.btn_hide_bottom.setChecked(True)

        sl = self.scene_layers
        if "layers_show_ascii" in panels_st and sl is not None and shiboken6.isValid(sl):
            if panels_st["layers_show_ascii"]:
                sl.btn_show_ascii.setChecked(True)
            else:
                sl.btn_hide_ascii.setChecked(True)

        spl = state.get("splitters", {})
        if spl.get("root") and shiboken6.isValid(self.workspace.root_splitter):
            self.workspace.root_splitter.setSizes(spl["root"])
        if spl.get("left") and hasattr(self, "left_splitter") and shiboken6.isValid(self.left_splitter):
            self.left_splitter.setSizes(spl["left"])
        if spl.get("bottom_left") and hasattr(self, "bottom_left_splitter") and shiboken6.isValid(self.bottom_left_splitter):
            self.bottom_left_splitter.setSizes(spl["bottom_left"])
        if spl.get("right") and hasattr(self, "right_splitter") and shiboken6.isValid(self.right_splitter):
            self.right_splitter.setSizes(spl["right"])
        st_live = self.scene_tree
        if spl.get("tree") and st_live is not None and shiboken6.isValid(st_live):
            st_live.splitter.setSizes(spl["tree"])
        if spl.get("details") and sd is not None and shiboken6.isValid(sd):
            sd.splitter.setSizes(spl["details"])
        if spl.get("layers") and sl is not None and shiboken6.isValid(sl):
            sl.splitter.setSizes(spl["layers"])

        if "current_frame" in state and getattr(self, "transport_bar", None) is not None and shiboken6.isValid(self.transport_bar):
            try:
                self.transport_bar.set_frame(float(state["current_frame"]))
            except Exception as _exc:
                _LOGGER.debug("apply_ui_state transport_bar frame restore skipped: %s", _exc)

        nv_st = state.get("node_editor", {})
        nv = self.node_view
        if nv is not None and shiboken6.isValid(nv):
            if nv_st.get("scale") and len(nv_st["scale"]) == 2:
                sx, sy = nv_st["scale"]
                if sx > 0 and sy > 0:
                    nv.setTransform(QTransform().scale(sx, sy))
            if nv_st.get("center") and len(nv_st["center"]) == 2:
                cx, cy = nv_st["center"]
                nv.centerOn(QPointF(cx, cy))

        vp = self.viewport_3d
        if vp is not None and shiboken6.isValid(vp):
            cam = vp.camera
            ren = vp.renderer
            cam_st = state.get("camera", {})
            if cam_st and cam is not None:
                if isinstance(cam_st.get("target"), list) and len(cam_st["target"]) == 3:
                    cam.target = Gf.Vec3d(*cam_st["target"])
                for attr in (
                    "distance", "yaw", "pitch", "focal_length", "horizontal_aperture",
                    "vertical_aperture", "fov", "near_clip", "far_clip",
                    "persp_distance", "persp_yaw", "persp_pitch", "persp_focal_length", "persp_fov",
                ):
                    if attr in cam_st:
                        setattr(cam, attr, float(cam_st[attr]))
                if isinstance(cam_st.get("persp_target"), list) and len(cam_st["persp_target"]) == 3:
                    cam.persp_target = Gf.Vec3d(*cam_st["persp_target"])
                for attr in ("active_view_name", "active_camera_path"):
                    if attr in cam_st:
                        setattr(cam, attr, cam_st[attr])
                for attr in ("is_orthographic", "lock_to_view"):
                    if attr in cam_st:
                        setattr(cam, attr, bool(cam_st[attr]))

            vp_st = state.get("viewport", {})
            if vp_st:
                for attr in ("show_grid", "show_camera_mask", "show_safe_frames"):
                    if attr in vp_st:
                        setattr(vp, attr, bool(vp_st[attr]))
                if "selection_kind_mode" in vp_st:
                    vp.selection_kind_mode = vp_st["selection_kind_mode"]
                if ren is not None:
                    for attr in ("lighting_mode", "shading_mode", "color_mode"):
                        if attr in vp_st:
                            setattr(ren, attr, vp_st[attr])
                    for attr in (
                        "show_dome_background", "show_meshes", "show_lights",
                        "show_skeletons", "show_textures", "show_bboxes",
                        "enable_ao", "enable_shadows", "enable_diffuse",
                        "enable_specular", "enable_aa",
                    ):
                        if attr in vp_st:
                            setattr(ren, attr, bool(vp_st[attr]))
                    if "enable_shadows" in vp_st:
                        if ren.enable_shadows and getattr(ren, "shadow_mode", "Off") == "Off":
                            ren.shadow_mode = str(getattr(ren, "_last_shadow_mode", "PCSS") or "PCSS")
                        elif not ren.enable_shadows:
                            ren.shadow_mode = "Off"
                    if "enable_ao" in vp_st:
                        if ren.enable_ao and getattr(ren, "ao_mode", "Off") == "Off":
                            ren.ao_mode = str(getattr(ren, "_last_ao_mode", "XeGTAO") or "XeGTAO")
                        elif not ren.enable_ao:
                            ren.ao_mode = "Off"
                    if "enable_aa" in vp_st:
                        if ren.enable_aa and getattr(ren, "aa_mode", "Off") == "Off":
                            ren.aa_mode = str(getattr(ren, "_last_aa_mode", "TAA") or "TAA")
                        elif not ren.enable_aa:
                            ren.aa_mode = "Off"
                if hasattr(vp, "btn_render") and "purpose_render" in vp_st:
                    vp.btn_render.setChecked(bool(vp_st["purpose_render"]))
                if hasattr(vp, "btn_proxy") and "purpose_proxy" in vp_st:
                    vp.btn_proxy.setChecked(bool(vp_st["purpose_proxy"]))
                if hasattr(vp, "btn_guide") and "purpose_guide" in vp_st:
                    vp.btn_guide.setChecked(bool(vp_st["purpose_guide"]))
                if hasattr(vp, "sync_ui_from_renderer"):
                    vp.sync_ui_from_renderer()
                elif getattr(vp, "light_combo", None) is not None and "lighting_mode" in vp_st:
                    vp.light_combo.setCurrentText(str(vp_st["lighting_mode"]))
            vp.update()

        sel_nid = state.get("active_selected_node_id")
        if sel_nid and sel_nid in self.graph.nodes:
            self.shared_node_scene.blockSignals(True)
            self.shared_node_scene.clearSelection()
            ni = self.shared_node_scene.node_items.get(sel_nid)
            if ni:
                ni.setSelected(True)
            self.shared_node_scene.blockSignals(False)
            self._on_node_selected(sel_nid)

        sel_prims = state.get("selected_prim_paths")
        if isinstance(sel_prims, list) and sel_prims:
            if st_live is not None and shiboken6.isValid(st_live):
                st_live.select_prims(sel_prims)
            if vp is not None and shiboken6.isValid(vp):
                vp.set_selected_prims(sel_prims)

    def _cleanup_workspace_gl(self):
        ws = getattr(self, "workspace", None)
        if ws is None:
            return
        for inst in list(getattr(ws, "instances", []) or []):
            w = getattr(inst, "widget", None)
            if w is not None and hasattr(w, "cleanup_gl"):
                try:
                    w.cleanup_gl()
                except Exception as _exc:
                    _LOGGER.debug("Workspace cleanup_gl error: %s", _exc)

    def _uninstall_app_event_filter(self):
        app = QApplication.instance()
        if app is not None:
            try:
                app.removeEventFilter(self)
            except Exception as _exc:
                _LOGGER.debug("removeEventFilter failed: %s", _exc)

    def closeEvent(self, event):
        suppress_prompt = (
            not self.isVisible()
            or "unittest" in sys.modules
            or bool(getattr(self, "_skip_close_save_prompt", False))
            or os.environ.get("USD_COMPOSER_SUPPRESS_SAVE_PROMPT") == "1"
        )
        if suppress_prompt or self._confirm_save_if_modified():
            unregister_busy_handler()
            self._busy_stack.clear()
            self._uninstall_app_event_filter()
            self._cleanup_workspace_gl()
            event.accept()
        else:
            event.ignore()
