"""Viewport HUD toolbar, floating menus, OCIO controls, and gizmo/display toggles."""

from __future__ import annotations
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QPushButton,
    QLabel,
    QMenu,
    QButtonGroup,
    QSizePolicy,
    QWidgetAction,
    QCheckBox,
)
from PySide6.QtCore import Qt, QPoint, QSize
from PySide6.QtGui import QAction, QActionGroup, QIcon
from pxr import Sdf, Usd, UsdGeom

from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.viewport.gizmo import GizmoMode, CoordSpace
from usd_composer.ui.viewport.hud_theme import VerticalShowButton
from usd_composer.ui.viewport.display_panel import ViewportDisplayPanel


class ToolbarMenusMixin:
    """Mixin providing Viewport HUD toolbars, dropdown menus, and display settings panel wiring."""

    def _setup_overlay_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(2, 2, 2, 2)
        top_bar.setSpacing(4)

        bar_container = QWidget(self)
        bar_container.setFixedHeight(22)
        bar_container.setMinimumWidth(0)
        bar_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        bar_container.setStyleSheet(
            "background-color: rgba(24, 24, 24, 210); border: 1px solid #383838; border-radius: 3px;"
        )
        bar_layout = QHBoxLayout(bar_container)
        bar_layout.setContentsMargins(3, 1, 3, 1)
        bar_layout.setSpacing(3)

        top_btn_style = """
            QPushButton {
                background: #2b2b2b;
                border: 1px solid #444;
                color: #ccc;
                font-size: 8pt;
                font-weight: bold;
                min-width: 20px;
                height: 18px;
                padding: 0px 2px;
                border-radius: 2px;
            }
            QPushButton:hover {
                background: #383838;
                color: #fff;
                border-color: #666;
            }
            QPushButton::menu-indicator {
                image: none;
                width: 0px;
            }
        """

        # Top viewport controls (HiDPI SVG icons, preserving objectNames/tooltips/menus)
        self.btn_selection_mode = QPushButton("", bar_container)
        self.btn_selection_mode.setObjectName("SelectionModeBtn")
        self.btn_selection_mode.setIcon(IconManager.get_icon("viewport/gizmo_select.svg", 14))
        self.btn_selection_mode.setIconSize(QSize(14, 14))
        self.btn_selection_mode.setToolTip("Selection Mode (Component, Group, Assembly, Subcomponent, Prims)")
        self.btn_selection_mode.setFixedHeight(18)
        self.btn_selection_mode.setFixedWidth(22)
        self.btn_selection_mode.setStyleSheet(top_btn_style)
        self._build_selection_menu()
        bar_layout.addWidget(self.btn_selection_mode)

        self.btn_view_mode = QPushButton("", bar_container)
        self.btn_view_mode.setObjectName("ViewModeBtn")
        self.btn_view_mode.setIcon(IconManager.get_icon("viewport/shading_smooth.svg", 14))
        self.btn_view_mode.setIconSize(QSize(14, 14))
        self.btn_view_mode.setToolTip("Viewport Shading Mode (Smooth, Flat, Wireframe, Points, etc.)")
        self.btn_view_mode.setFixedHeight(18)
        self.btn_view_mode.setFixedWidth(22)
        self.btn_view_mode.setStyleSheet(top_btn_style)
        self._build_view_mode_menu()
        bar_layout.addWidget(self.btn_view_mode)

        self.btn_purpose_menu = QPushButton("", bar_container)
        self.btn_purpose_menu.setObjectName("PurposeMenuBtn")
        self.btn_purpose_menu.setIcon(IconManager.get_icon("viewport/purpose_filter.svg", 14))
        self.btn_purpose_menu.setIconSize(QSize(14, 14))
        self.btn_purpose_menu.setToolTip("Purpose Mask (Render, Proxy, Guide, Default)")
        self.btn_purpose_menu.setFixedHeight(18)
        self.btn_purpose_menu.setFixedWidth(22)
        self.btn_purpose_menu.setStyleSheet(top_btn_style)
        self.purpose_default_checked = True
        self._build_purpose_menu()
        bar_layout.addWidget(self.btn_purpose_menu)

        self.btn_lighting_menu = QPushButton("", bar_container)
        self.btn_lighting_menu.setObjectName("LightingMenuBtn")
        self.btn_lighting_menu.setIcon(IconManager.get_icon("viewport/lighting_toggle.svg", 14))
        self.btn_lighting_menu.setIconSize(QSize(14, 14))
        self.btn_lighting_menu.setToolTip("Lighting Mode & Dome Background")
        self.btn_lighting_menu.setFixedHeight(18)
        self.btn_lighting_menu.setFixedWidth(22)
        self.btn_lighting_menu.setStyleSheet(top_btn_style)

        # Legacy widgets kept instantiated and hidden for seamless backwards compatibility with tests
        self.kind_combo = QComboBox(bar_container)
        self.kind_combo.addItems(["Component", "Primitive", "Group", "Model", "Assembly"])
        self.kind_combo.currentTextChanged.connect(self._on_kind_mode_changed)
        self.kind_combo.hide()

        self.draw_mode_combo = QComboBox(bar_container)
        self.draw_mode_combo.addItems([
            "Smooth Shaded",
            "Flat Shaded",
            "Wireframe On Surface",
            "Wireframe",
            "Points",
            "Bounding Box",
        ])
        self.draw_mode_combo.currentTextChanged.connect(self._on_draw_mode_changed)
        self.draw_mode_combo.hide()

        self.btn_render = QPushButton("[R]", bar_container)
        self.btn_render.setCheckable(True)
        self.btn_render.setChecked(True)
        self.btn_render.hide()

        self.btn_proxy = QPushButton("", bar_container)
        self.btn_proxy.setObjectName("ProxyPurposeBtn")
        self.btn_proxy.setIcon(IconManager.get_icon("viewport/proxy_toggle.svg", 14))
        self.btn_proxy.setIconSize(QSize(14, 14))
        self.btn_proxy.setToolTip("Toggle USD 'proxy' Purpose Geometry (Default: OFF)")
        self.btn_proxy.setCheckable(True)
        self.btn_proxy.setChecked(False)
        self.btn_proxy.setFixedHeight(18)
        self.btn_proxy.setFixedWidth(22)
        self.btn_proxy.setStyleSheet(
            top_btn_style
            + " QPushButton:checked { background: #3b4f6b; color: #ffffff; border: 1px solid #63b3ed; }"
        )
        bar_layout.addWidget(self.btn_proxy)

        self.btn_guide = QPushButton("[G]", bar_container)
        self.btn_guide.setCheckable(True)
        self.btn_guide.setChecked(False)
        self.btn_guide.hide()

        for b, pname in ((self.btn_render, "Render"), (self.btn_proxy, "Proxy"), (self.btn_guide, "Guide")):
            def _make_sync(btn_ref, name_ref):
                def _on_btn_toggled(checked):
                    chk = getattr(self, "purpose_checks", {}).get(name_ref)
                    if chk is not None and chk.isChecked() != checked:
                        chk.blockSignals(True)
                        chk.setChecked(checked)
                        chk.blockSignals(False)
                    self._on_purpose_toggled()
                return _on_btn_toggled
            b.toggled.connect(_make_sync(b, pname))

        self.light_combo = QComboBox(bar_container)
        self.light_combo.addItems(["Scene Lights", "Default Lights", "Headlight", "Unlit"])
        self.light_combo.currentTextChanged.connect(self._on_light_mode_changed)
        self.light_combo.hide()

        self.btn_dome_bg = QPushButton("Dome BG", bar_container)
        self.btn_dome_bg.setCheckable(True)
        self.btn_dome_bg.setChecked(False)
        self.btn_dome_bg.toggled.connect(self._on_dome_bg_toggled)
        self.btn_dome_bg.hide()

        self._build_lighting_menu()
        bar_layout.addWidget(self.btn_lighting_menu)

        self.btn_display_settings = QPushButton("", bar_container)
        self.btn_display_settings.setObjectName("DisplaySettingsBtn")
        self.btn_display_settings.setIcon(IconManager.get_icon("viewport/display_settings.svg", 14))
        self.btn_display_settings.setIconSize(QSize(14, 14))
        self.btn_display_settings.setToolTip("Display Settings Panel (D)")
        self.btn_display_settings.setFixedHeight(18)
        self.btn_display_settings.setFixedWidth(22)
        self.btn_display_settings.setFocusPolicy(Qt.NoFocus)
        self.btn_display_settings.setStyleSheet(top_btn_style)
        self.btn_display_settings.clicked.connect(self._toggle_display_settings_panel)
        bar_layout.addWidget(self.btn_display_settings)

        # Pre-instantiate hidden display panel so Preferences / 'L' menu sync immediately even before first 'D' press
        if getattr(self, "_display_settings_panel", None) is None:
            _panel = ViewportDisplayPanel(self)
            self._display_settings_panel = _panel
            self.display_panel = _panel

        # OCIO Display and View controls (moved to floating bottom-right corner)
        menu_btn_style = """
            QPushButton {
                background: #2b2b2b;
                border: 1px solid #444;
                color: #ccc;
                font-size: 7.5pt;
                padding: 1px 5px;
                min-height: 14px;
                text-align: left;
            }
            QPushButton:hover {
                background: #383838;
                color: #fff;
            }
        """

        self.btn_display = QPushButton(f"{self.color_mgr.active_display}  ▾", self)
        self.btn_display.setFixedHeight(18)
        self.btn_display.setStyleSheet(menu_btn_style)
        self._build_display_menu()

        self.btn_view = QPushButton(f"{self._shorten_view_name(self.color_mgr.active_view)}  ▾", self)
        self.btn_view.setFixedHeight(18)
        self.btn_view.setStyleSheet(menu_btn_style)
        self._build_view_menu()

        # Floating bottom-right colorspace overlay
        self.bottom_right_bar = QWidget(self)
        self.bottom_right_bar.setStyleSheet(
            "background-color: rgba(24, 24, 24, 220); border: 1px solid #383838; border-radius: 3px;"
        )
        br_layout = QHBoxLayout(self.bottom_right_bar)
        br_layout.setContentsMargins(4, 2, 4, 2)
        br_layout.setSpacing(4)
        br_layout.addWidget(self.btn_display)
        br_layout.addWidget(self.btn_view)
        self.bottom_right_bar.raise_()

        # Legacy compatibility combo (hidden)
        self.color_combo = QComboBox(self)
        self.color_combo.addItems(["ACES", "sRGB", "Raw"])
        self.color_combo.setCurrentText(self.color_mgr.active_mode)
        self.color_combo.currentTextChanged.connect(self._on_color_mode_changed)
        self.color_combo.hide()

        top_bar.addWidget(bar_container, 0, Qt.AlignTop)
        top_bar.addStretch()

        self.render_engine_combo = QComboBox(self)
        self.render_engine_combo.addItems(["OpenGL", "RTX"])
        self.render_engine_combo.setIconSize(QSize(14, 14))
        self.render_engine_combo.setItemIcon(0, IconManager.get_icon("viewport/engine_opengl.svg", 14))
        self.render_engine_combo.setItemIcon(1, IconManager.get_icon("viewport/engine_rtx.svg", 14))
        self.render_engine_combo.setCurrentText(getattr(self, "render_engine", "OpenGL"))
        self.render_engine_combo.setFixedHeight(20)
        self.render_engine_combo.setMinimumWidth(98)
        self.render_engine_combo.setToolTip("Viewport Render Engine: OpenGL (Realtime) or RTX (Denoised Accelerated)")
        self.render_engine_combo.setStyleSheet("""
            QComboBox {
                background-color: rgba(24, 24, 24, 220);
                color: #38bdf8;
                border: 1px solid #383838;
                border-radius: 3px;
                font-weight: bold;
                font-size: 8pt;
                padding: 1px 6px;
            }
            QComboBox:hover {
                background-color: #383838;
                border-color: #38bdf8;
            }
        """)
        self.render_engine_combo.currentTextChanged.connect(self._on_render_engine_changed)
        top_bar.addWidget(self.render_engine_combo, 0, Qt.AlignTop)

        self.btn_camera_menu = QPushButton("Perspective  ▾", self)
        self.btn_camera_menu.setFixedHeight(20)
        self.btn_camera_menu.setMinimumWidth(80)
        self.btn_camera_menu.setToolTip("Camera Views (Perspective, Top, Front, Right)")
        self.btn_camera_menu.setStyleSheet("""
            QPushButton {
                background-color: rgba(24, 24, 24, 220);
                color: #e57e25;
                border: 1px solid #383838;
                border-radius: 3px;
                font-weight: bold;
                font-size: 8pt;
                padding: 1px 6px;
            }
            QPushButton:hover {
                background-color: #383838;
                color: #ff9d47;
                border-color: #e57e25;
            }
            QPushButton::menu-indicator {
                image: none;
                width: 0px;
            }
        """)
        self._build_camera_menu()
        self._update_camera_menu_btn_visual()
        top_bar.addWidget(self.btn_camera_menu, 0, Qt.AlignTop)

        hud_col = QWidget(self)
        hud_col.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        hud_vbox = QVBoxLayout(hud_col)
        hud_vbox.setContentsMargins(0, 0, 0, 0)
        hud_vbox.setSpacing(2)

        self.hud_label = QLabel("Prims: 0 | Verts: 0 | Faces: 0 | Up: Y | FPS: --", hud_col)
        self.hud_label.setFixedHeight(20)
        self.hud_label.setStyleSheet(
            "background-color: rgba(20, 20, 20, 180); color: #9a9a9a; padding: 1px 6px; "
            "border-radius: 3px; font-family: Consolas, monospace; font-size: 7.5pt;"
        )
        hud_vbox.addWidget(self.hud_label)

        self.hud_render_label = QLabel("", hud_col)
        self.hud_render_label.setFixedHeight(19)
        self.hud_render_label.setStyleSheet(
            "background-color: rgba(20, 20, 20, 195); color: #7dd3fc; padding: 1px 6px; "
            "border-radius: 3px; font-family: Consolas, monospace; font-size: 7.5pt;"
        )
        self.hud_render_label.hide()
        hud_vbox.addWidget(self.hud_render_label)

        self.hud_light_warn_label = QLabel("Scene Lights: No lights in stage", hud_col)
        self.hud_light_warn_label.setFixedHeight(19)
        self.hud_light_warn_label.setStyleSheet(
            "background-color: rgba(45, 32, 10, 210); color: #fbbf24; padding: 1px 6px; "
            "border: 1px solid rgba(251, 191, 36, 95); border-radius: 3px; "
            "font-family: Consolas, monospace; font-size: 7.5pt; font-weight: bold;"
        )
        self.hud_light_warn_label.hide()
        hud_vbox.addWidget(self.hud_light_warn_label)

        self.hud_rtx_guard_label = QLabel("RTX VRAM Guard Active", hud_col)
        self.hud_rtx_guard_label.setFixedHeight(19)
        self.hud_rtx_guard_label.setStyleSheet(
            "background-color: rgba(56, 28, 8, 220); color: #fb923c; padding: 1px 6px; "
            "border: 1px solid rgba(251, 146, 60, 120); border-radius: 3px; "
            "font-family: Consolas, monospace; font-size: 7.5pt; font-weight: bold;"
        )
        self.hud_rtx_guard_label.hide()
        hud_vbox.addWidget(self.hud_rtx_guard_label)

        top_bar.addWidget(hud_col, 0, Qt.AlignTop)
        main_layout.addLayout(top_bar)

        # Body area: Left-hand vertical toolstrip + Viewport space
        body_layout = QHBoxLayout()
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        # Vertical Gizmo Toolbar on Left
        self.left_toolbar = QWidget(self)
        self.left_toolbar.setFixedWidth(28)
        self.left_toolbar.setStyleSheet(
            "background-color: rgba(24, 24, 24, 220); border: 1px solid #383838; border-radius: 3px;"
        )
        tb_layout = QVBoxLayout(self.left_toolbar)
        tb_layout.setContentsMargins(2, 3, 2, 3)
        tb_layout.setSpacing(3)

        tool_btn_style = """
            QPushButton {
                background: #2b2b2b;
                border: 1px solid #444;
                color: #bbb;
                font-size: 8pt;
                font-weight: bold;
                border-radius: 2px;
                padding: 0px;
                margin: 0px;
            }
            QPushButton:hover {
                background: #383838;
                color: #ffffff;
                border-color: #666;
            }
            QPushButton:checked {
                background: #e57e25;
                border-color: #ff9d47;
                color: #ffffff;
            }
        """

        self.btn_gizmo_select = QPushButton("", self.left_toolbar)
        self.btn_gizmo_select.setObjectName("GizmoSelectBtn")
        self.btn_gizmo_select.setIcon(IconManager.get_icon("viewport/gizmo_select.svg", 14))
        self.btn_gizmo_select.setIconSize(QSize(14, 14))
        self.btn_gizmo_select.setCheckable(True)
        self.btn_gizmo_select.setToolTip("Select Mode (Q)")
        self.btn_gizmo_select.setStyleSheet(tool_btn_style)
        self.btn_gizmo_select.setFixedSize(22, 22)

        self.btn_gizmo_translate = QPushButton("", self.left_toolbar)
        self.btn_gizmo_translate.setObjectName("GizmoTranslateBtn")
        self.btn_gizmo_translate.setIcon(IconManager.get_icon("viewport/gizmo_translate.svg", 14))
        self.btn_gizmo_translate.setIconSize(QSize(14, 14))
        self.btn_gizmo_translate.setCheckable(True)
        self.btn_gizmo_translate.setChecked(True)
        self.btn_gizmo_translate.setToolTip("Transform Mode (T)")
        self.btn_gizmo_translate.setStyleSheet(tool_btn_style)
        self.btn_gizmo_translate.setFixedSize(22, 22)

        self.btn_gizmo_scale = QPushButton("", self.left_toolbar)
        self.btn_gizmo_scale.setObjectName("GizmoScaleBtn")
        self.btn_gizmo_scale.setIcon(IconManager.get_icon("viewport/gizmo_scale.svg", 14))
        self.btn_gizmo_scale.setIconSize(QSize(14, 14))
        self.btn_gizmo_scale.setCheckable(True)
        self.btn_gizmo_scale.setToolTip("Scale Mode (E)")
        self.btn_gizmo_scale.setStyleSheet(tool_btn_style)
        self.btn_gizmo_scale.setFixedSize(22, 22)

        self.btn_gizmo_rotate = QPushButton("", self.left_toolbar)
        self.btn_gizmo_rotate.setObjectName("GizmoRotateBtn")
        self.btn_gizmo_rotate.setIcon(IconManager.get_icon("viewport/gizmo_rotate.svg", 14))
        self.btn_gizmo_rotate.setIconSize(QSize(14, 14))
        self.btn_gizmo_rotate.setCheckable(True)
        self.btn_gizmo_rotate.setToolTip("Rotate Mode (R)")
        self.btn_gizmo_rotate.setStyleSheet(tool_btn_style)
        self.btn_gizmo_rotate.setFixedSize(22, 22)

        self.gizmo_btn_group = QButtonGroup(self.left_toolbar)
        self.gizmo_btn_group.setExclusive(True)
        self.gizmo_btn_group.addButton(self.btn_gizmo_select, 0)
        self.gizmo_btn_group.addButton(self.btn_gizmo_translate, 1)
        self.gizmo_btn_group.addButton(self.btn_gizmo_scale, 2)
        self.gizmo_btn_group.addButton(self.btn_gizmo_rotate, 3)

        self.btn_gizmo_select.clicked.connect(lambda: self._set_gizmo_mode(GizmoMode.SELECT))
        self.btn_gizmo_translate.clicked.connect(lambda: self._set_gizmo_mode(GizmoMode.TRANSLATE))
        self.btn_gizmo_scale.clicked.connect(lambda: self._set_gizmo_mode(GizmoMode.SCALE))
        self.btn_gizmo_rotate.clicked.connect(lambda: self._set_gizmo_mode(GizmoMode.ROTATE))

        tb_layout.addWidget(self.btn_gizmo_select)
        tb_layout.addWidget(self.btn_gizmo_translate)
        tb_layout.addWidget(self.btn_gizmo_scale)
        tb_layout.addWidget(self.btn_gizmo_rotate)

        # Separator line
        sep = QWidget(self.left_toolbar)
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: #444;")
        tb_layout.addWidget(sep)

        # Coordinate space toggle button: World / Local SVG icons. Explicitly NO hotkey!
        self.btn_gizmo_space = QPushButton("", self.left_toolbar)
        self.btn_gizmo_space.setObjectName("GizmoSpaceBtn")
        self.btn_gizmo_space.setIcon(IconManager.get_icon("viewport/space_world.svg", 14))
        self.btn_gizmo_space.setIconSize(QSize(14, 14))
        self.btn_gizmo_space.setToolTip("Coordinate Space: World (Click to switch to Local)")
        self.btn_gizmo_space.setStyleSheet("""
            QPushButton {
                background: #202020;
                border: 1px solid #555;
                color: #e57e25;
                font-size: 8pt;
                font-weight: bold;
                border-radius: 2px;
                padding: 0px;
                margin: 0px;
            }
            QPushButton:hover {
                background: #2d2d2d;
                border-color: #888;
                color: #ff9d47;
            }
        """)
        self.btn_gizmo_space.setFixedSize(22, 22)
        self.btn_gizmo_space.clicked.connect(self._toggle_gizmo_space)
        tb_layout.addWidget(self.btn_gizmo_space)

        # Snap toggle button (Magnet SVG). Left click: Toggle on/off. Right click: Menu for snap increments.
        self.btn_gizmo_snap = QPushButton("", self.left_toolbar)
        self.btn_gizmo_snap.setObjectName("GizmoSnapBtn")
        self.btn_gizmo_snap.setIcon(IconManager.get_icon("viewport/snap_magnet.svg", 14))
        self.btn_gizmo_snap.setIconSize(QSize(14, 14))
        self.btn_gizmo_snap.setCheckable(True)
        self.btn_gizmo_snap.setChecked(False)
        self.btn_gizmo_snap.setToolTip("Snapping: Off (S to toggle, Right Click for Snap Options)")
        self.btn_gizmo_snap.setStyleSheet("""
            QPushButton {
                background: #202020;
                border: 1px solid #555;
                color: #888;
                font-size: 8pt;
                font-weight: bold;
                border-radius: 2px;
                padding: 0px;
                margin: 0px;
            }
            QPushButton:hover {
                background: #2d2d2d;
                border-color: #888;
                color: #bbb;
            }
            QPushButton:checked {
                background: #e57e25;
                border-color: #ff9d47;
                color: #ffffff;
            }
        """)
        self.btn_gizmo_snap.setFixedSize(22, 22)
        self.btn_gizmo_snap.toggled.connect(self._toggle_gizmo_snap)
        self.btn_gizmo_snap.setContextMenuPolicy(Qt.CustomContextMenu)
        self.btn_gizmo_snap.customContextMenuRequested.connect(self._show_snap_menu)
        tb_layout.addWidget(self.btn_gizmo_snap)
        tb_layout.addStretch()

        body_layout.addWidget(self.left_toolbar, 0, Qt.AlignTop | Qt.AlignLeft)
        body_layout.addStretch(1)

        # Right-hand side Show button
        self.btn_show_menu = VerticalShowButton("Show", self)
        self.btn_show_menu.setToolTip("Show / Hide Elements (Meshes, Lights, Textures, Bounding Boxes)")
        self._build_show_menu()
        body_layout.addWidget(self.btn_show_menu, 0, Qt.AlignVCenter | Qt.AlignRight)

        main_layout.addLayout(body_layout, 1)

    def _reposition_bottom_right_bar(self):
        if hasattr(self, "bottom_right_bar") and self.bottom_right_bar:
            sz = self.bottom_right_bar.sizeHint()
            w = max(sz.width(), 170)
            h = max(sz.height(), 24)
            self.bottom_right_bar.setGeometry(self.width() - w - 8, self.height() - h - 8, w, h)
            self.bottom_right_bar.raise_()

    def _toggle_gizmo_snap(self, checked: bool):
        self.gizmo.snap_enabled = checked
        state_str = "On" if checked else "Off"
        self.btn_gizmo_snap.setToolTip(f"Snapping: {state_str} (S to toggle, Right Click for Snap Options)")
        self.update()

    def _show_snap_menu(self, pos: QPoint):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 18px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        h_trans = menu.addAction("Translate Snap")
        h_trans.setEnabled(False)
        for val in [0.1, 0.25, 0.5, 1.0]:
            act = menu.addAction(f"  {val} m")
            act.setCheckable(True)
            act.setChecked(abs(self.gizmo.snap_translate - val) < 1e-4)
            act.triggered.connect(lambda chk=False, v=val: setattr(self.gizmo, "snap_translate", v))

        menu.addSeparator()
        h_rot = menu.addAction("Rotate Snap")
        h_rot.setEnabled(False)
        for val in [5.0, 15.0, 45.0]:
            act = menu.addAction(f"  {int(val)}°")
            act.setCheckable(True)
            act.setChecked(abs(self.gizmo.snap_rotate - val) < 1e-4)
            act.triggered.connect(lambda chk=False, v=val: setattr(self.gizmo, "snap_rotate", v))

        menu.addSeparator()
        h_scale = menu.addAction("Scale Snap")
        h_scale.setEnabled(False)
        for val in [0.1, 0.25, 0.5]:
            act = menu.addAction(f"  {val}x")
            act.setCheckable(True)
            act.setChecked(abs(self.gizmo.snap_scale - val) < 1e-4)
            act.triggered.connect(lambda chk=False, v=val: setattr(self.gizmo, "snap_scale", v))

        menu.exec(self.btn_gizmo_snap.mapToGlobal(pos))

    def _build_camera_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; min-width: 170px; } "
            "QMenu::item { padding: 4px 20px 4px 14px; min-width: 150px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        menu.aboutToShow.connect(lambda m=menu: self._populate_camera_menu(m))
        self.btn_camera_menu.setMenu(menu)

    def _populate_camera_menu(self, menu: QMenu):
        menu.clear()
        views = [
            ("Perspective", lambda: self.set_camera_view("perspective")),
            ("Top", lambda: self.set_camera_view("top")),
            ("Front", lambda: self.set_camera_view("front")),
            ("Right", lambda: self.set_camera_view("right")),
        ]
        for name, callback in views:
            act = menu.addAction(name)
            act.setCheckable(True)
            is_active = (self.camera.active_view_name.lower() == name.lower()
                         and self.camera.active_camera_path is None)
            act.setChecked(is_active)
            act.triggered.connect(lambda chk=False, cb=callback: cb())

        menu.addSeparator()
        act_ortho = menu.addAction("Orthographic Projection")
        act_ortho.setCheckable(True)
        act_ortho.setChecked(self.camera.is_orthographic)
        # When looking through an authored scene camera, its own projection parameter controls the view
        act_ortho.setEnabled(self.camera.active_camera_path is None)
        def toggle_ortho(checked):
            self.camera.is_orthographic = checked
            self.update()
        act_ortho.toggled.connect(toggle_ortho)

        menu.addSeparator()
        h_cam = menu.addAction("Scene Cameras")
        h_cam.setEnabled(False)

        found_cameras = []
        if self.stage:
            for p in Usd.PrimRange.Stage(self.stage, Usd.TraverseInstanceProxies()):
                if p.IsActive() and p.IsA(UsdGeom.Camera):
                    found_cameras.append(p.GetPath().pathString)

        if not found_cameras:
            act_none = menu.addAction("  (No Cameras Found)")
            act_none.setEnabled(False)
        else:
            for cam_path in found_cameras:
                cam_name = cam_path.split("/")[-1]
                act_cam = menu.addAction(f"  {cam_name}")
                act_cam.setCheckable(True)
                act_cam.setChecked(self.camera.active_camera_path == cam_path)
                act_cam.triggered.connect(lambda chk=False, cp=cam_path: self.look_through_camera(cp))

        menu.addSeparator()
        act_lock = menu.addAction("Lock Camera to View")
        act_lock.setCheckable(True)
        act_lock.setChecked(self.camera.lock_to_view)
        def toggle_lock(checked):
            self.camera.lock_to_view = checked
            self._update_camera_menu_btn_visual()
        act_lock.toggled.connect(toggle_lock)

    def look_through_camera(self, camera_path: str):
        if not self.stage:
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(camera_path))
        if prim.IsValid() and prim.IsA(UsdGeom.Camera):
            if self.camera.active_camera_path is None and not self.camera.is_orthographic:
                self.camera.save_perspective_state()
            self.camera.sync_from_usd_camera(prim, self.current_time)
            if hasattr(self, "renderer"):
                self.renderer.active_camera_path = camera_path
            self._update_camera_menu_btn_visual()
            self.update()

    def _update_camera_menu_btn_visual(self):
        if self.camera.active_camera_path:
            cam_name = self.camera.active_camera_path.split("/")[-1]
            icon_rel = "viewport/camera_lock.svg" if self.camera.lock_to_view else "viewport/camera_unlock.svg"
            self.btn_camera_menu.setIcon(IconManager.get_icon(icon_rel, 14))
            self.btn_camera_menu.setIconSize(QSize(14, 14))
            text = f"{cam_name}  ▾"
            self.btn_camera_menu.setText(text)
            self.btn_camera_menu.setToolTip(f"Looking through: {cam_name} ({'Locked' if self.camera.lock_to_view else 'Unlocked'})")
            extra_w = 34
        else:
            name = self.camera.active_view_name or "Perspective"
            self.btn_camera_menu.setIcon(QIcon())
            text = f"{name}  ▾"
            self.btn_camera_menu.setText(text)
            self.btn_camera_menu.setToolTip(f"Camera View: {name}")
            extra_w = 18

        fm = self.btn_camera_menu.fontMetrics()
        w = max(75, fm.horizontalAdvance(self.btn_camera_menu.text()) + extra_w)
        self.btn_camera_menu.setFixedWidth(w)

    def _sync_active_camera_to_node(self):
        if not self.camera.lock_to_view or not self.camera.active_camera_path:
            return
        cam_path = self.camera.active_camera_path
        eye, euler_deg, scale = self.camera.compute_camera_trs()
        t_val = (float(eye[0]), float(eye[1]), float(eye[2]))
        r_val = (float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2]))

        win = self.window()
        node = None
        if hasattr(win, "_find_node_for_prim_path"):
            node = win._find_node_for_prim_path(cam_path)

        if node:
            # Update node parameters silently without cooking graph or rebuilding geometry batches!
            if "translate" in node.parameters:
                node.set_param_value("translate", t_val, mark_dirty=False)
            elif "position" in node.parameters:
                node.set_param_value("position", t_val, mark_dirty=False)

            if "rotate" in node.parameters:
                node.set_param_value("rotate", r_val, mark_dirty=False)
            elif "rotation" in node.parameters:
                node.set_param_value("rotation", r_val, mark_dirty=False)

            # Update ParameterPanel widgets silently in-place without rebuilding panel
            if hasattr(win, "workspace"):
                for inst in win.workspace.get_instances_by_type("parameters"):
                    panel = inst.widget
                    if panel and getattr(panel, "current_node", None) == node:
                        for p_name, p_val in [("translate", t_val), ("position", t_val), ("rotate", r_val), ("rotation", r_val)]:
                            w = panel.param_widgets.get(p_name)
                            if w and hasattr(w, "set_value"):
                                w.blockSignals(True)
                                w.set_value(p_val)
                                w.blockSignals(False)

        # In-place stage USD prim transform update
        self._apply_interactive_transform(eye, euler_deg, scale, target_prim_path=cam_path)

        # Broadcast to other viewports to update camera frustum visualizer
        if hasattr(win, "workspace"):
            sender_vp = self
            for inst in win.workspace.get_instances_by_type("viewport"):
                vp = inst.widget
                if vp and vp != sender_vp and getattr(vp, "stage", None):
                    vp._propagate_world_transforms_to_renderer(cam_path)
                    vp.update()

    def _handle_unlocked_camera_popout(self):
        """If user navigates while looking through an unlocked scene camera,
        pop out into Perspective at the camera's current 3D position and orientation,
        restoring standard perspective optical attributes."""
        if self.camera.active_camera_path and not self.camera.lock_to_view:
            self.camera.pop_out_to_perspective()
            if hasattr(self, "renderer"):
                self.renderer.active_camera_path = None
            self._update_camera_menu_btn_visual()

    def _build_selection_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 20px 4px 14px; min-width: 120px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        for kind in ["Component", "Group", "Assembly", "Subcomponent", "Prims"]:
            act = menu.addAction(kind)
            actual_kind = "Primitive" if kind == "Prims" else kind
            act.triggered.connect(lambda checked=False, k=actual_kind: self._select_kind_mode(k))
        self.selection_menu = menu
        self.btn_selection_mode.setMenu(self.selection_menu)

    def _select_kind_mode(self, kind: str):
        self.kind_combo.setCurrentText(kind)
        self._on_kind_mode_changed(kind)

    def _build_view_mode_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 20px 4px 14px; min-width: 140px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        for mode in ["Smooth Shaded", "Flat Shaded", "Wireframe On Surface", "Wireframe", "Points", "Bounding Box"]:
            act = menu.addAction(mode)
            act.triggered.connect(lambda checked=False, m=mode: self._select_draw_mode(m))
        self.view_mode_menu = menu
        self.btn_view_mode.setMenu(self.view_mode_menu)

    def _update_view_mode_icon(self, mode: str):
        if not hasattr(self, "btn_view_mode"):
            return
        icon_rel = (
            "viewport/shading_wire.svg"
            if mode in ("Wireframe", "Wireframe On Surface", "Bounding Box")
            else "viewport/shading_smooth.svg"
        )
        self.btn_view_mode.setIcon(IconManager.get_icon(icon_rel, 14))

    def _on_draw_mode_changed(self, mode: str):
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer.shading_mode = str(mode or "Smooth Shaded")
            if hasattr(self.renderer, "reset_temporal_history"):
                self.renderer.reset_temporal_history()
            elif hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
        self._update_view_mode_icon(str(mode or "Smooth Shaded"))
        self.update()

    def _select_draw_mode(self, mode: str):
        if self.draw_mode_combo.currentText() == mode:
            self._on_draw_mode_changed(mode)
        else:
            self.draw_mode_combo.setCurrentText(mode)

    def _build_purpose_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 16px; min-width: 120px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        self.purpose_checks = {}
        for name, initial in [("Render", True), ("Proxy", False), ("Guide", False), ("Default", True)]:
            wa = QWidgetAction(menu)
            row = QWidget(menu)
            row.setStyleSheet("QWidget:hover { background: #333; }")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(10, 3, 10, 3)
            lbl = QLabel(name, row)
            lbl.setStyleSheet("color: #ddd; font-size: 8pt; background: transparent;")
            layout.addWidget(lbl)
            layout.addStretch()
            chk = QCheckBox(row)
            chk.setChecked(initial)
            chk.setStyleSheet("QCheckBox { background: transparent; }")
            layout.addWidget(chk)

            def make_toggled(n, c):
                def on_toggled(checked):
                    if n == "Render":
                        self.btn_render.setChecked(checked)
                    elif n == "Proxy":
                        self.btn_proxy.setChecked(checked)
                    elif n == "Guide":
                        self.btn_guide.setChecked(checked)
                    elif n == "Default":
                        self.purpose_default_checked = checked
                        self._on_purpose_toggled()
                return on_toggled

            chk.toggled.connect(make_toggled(name, chk))

            def make_row_click(c):
                def mouse_press(event):
                    c.setChecked(not c.isChecked())
                    event.accept()
                return mouse_press

            row.mousePressEvent = make_row_click(chk)
            wa.setDefaultWidget(row)
            menu.addAction(wa)
            self.purpose_checks[name] = chk

        self.purpose_menu = menu
        self.btn_purpose_menu.setMenu(self.purpose_menu)

    def _build_lighting_menu(self):
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; min-width: 210px; } "
            "QMenu::item { padding: 4px 20px 4px 14px; min-width: 190px; } "
            "QMenu::item:disabled { color: #777; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        self._lighting_render_banner = menu.addAction("Render Mode: Scene Lights + Shadows Active")
        self._lighting_render_banner.setEnabled(False)
        self._lighting_render_banner.setVisible(False)

        self._lighting_mode_group = QActionGroup(menu)
        self._lighting_mode_group.setExclusive(True)
        self._lighting_mode_actions = []
        cur_lmode = getattr(self.renderer, "lighting_mode", "Scene Lights")
        mode_tips = {
            "Scene Lights": "Uses lights defined in the USD (Universal Scene Description) stage (DistantLight, SphereLight, RectLight, DomeLight).",
            "Default Lights": "Built-in 3-point studio lighting (Key + Fill + Rim) for quick lookdev and model inspection.",
            "Headlight": "Camera-attached directional light: illuminates objects from the current viewing direction.",
            "Unlit": "Raw albedo / texture view without lighting or shading.",
        }
        for mode in ["Scene Lights", "Default Lights", "Headlight", "Unlit"]:
            act = menu.addAction(mode)
            act.setCheckable(True)
            act.setChecked(mode == cur_lmode)
            act.setToolTip(mode_tips.get(mode, mode))
            act.triggered.connect(lambda checked=False, m=mode: self._select_light_mode(m))
            self._lighting_mode_group.addAction(act)
            self._lighting_mode_actions.append(act)

        menu.addSeparator()

        lighting_toggles = [
            ("Shadows", lambda: self.renderer.enable_shadows, lambda v: setattr(self.renderer, "enable_shadows", v)),
            ("Ambient Occlusion", lambda: self.renderer.enable_ao, lambda v: setattr(self.renderer, "enable_ao", v)),
            ("SSR Reflections", lambda: getattr(self.renderer, "enable_ssr", True), lambda v: setattr(self.renderer, "enable_ssr", v)),
            ("SSGI Indirect", lambda: getattr(self.renderer, "enable_ssgi", True), lambda v: setattr(self.renderer, "enable_ssgi", v)),
            ("HDR Bloom", lambda: getattr(self.renderer, "enable_bloom", True), lambda v: setattr(self.renderer, "enable_bloom", v)),
            ("Diffuse", lambda: self.renderer.enable_diffuse, lambda v: setattr(self.renderer, "enable_diffuse", v)),
            ("Specular", lambda: self.renderer.enable_specular, lambda v: setattr(self.renderer, "enable_specular", v)),
            ("Anti-Aliasing", lambda: self.renderer.enable_aa, lambda v: setattr(self.renderer, "enable_aa", v)),
        ]
        self._lighting_toggle_checks = {}
        self._lighting_toggle_rows = []

        toggle_tips = {
            "Shadows": "Toggle real-time shadows (PCF [Percentage-Closer Filtering] / PCSS [Percentage-Closer Soft Shadows]) in OpenGL and RTX (Ray Tracing) modes.",
            "Ambient Occlusion": "Screen-space contact shadowing (XeGTAO [Xe Ground-Truth Ambient Occlusion] / SSAO [Screen-Space Ambient Occlusion]) to deepen crevices and corners.",
            "SSR Reflections": "SSR (Screen-Space Reflections): real-time reflections on smooth surfaces.",
            "SSGI Indirect": "SSGI (Screen-Space Global Illumination): indirect diffuse bounce and color bleeding.",
            "HDR Bloom": "Soft optical glow around bright areas in HDR (High Dynamic Range) mode.",
            "Diffuse": "Enable diffuse (matte) surface shading.",
            "Specular": "Enable specular (glossy / reflective) highlights.",
            "Anti-Aliasing": "Toggle AA (Anti-Aliasing: TAA [Temporal Anti-Aliasing] or MSAA [Multisample Anti-Aliasing] + FXAA [Fast Approximate Anti-Aliasing]) edge smoothing.",
        }
        for label_text, getter, setter in lighting_toggles:
            wa = QWidgetAction(menu)
            row = QWidget(menu)
            row.setMinimumWidth(205)
            row.setMinimumHeight(24)
            row.setStyleSheet("QWidget:hover { background: #333; }")
            tip = toggle_tips.get(label_text, label_text)
            wa.setToolTip(tip)
            row.setToolTip(tip)
            layout = QHBoxLayout(row)
            layout.setContentsMargins(10, 3, 10, 3)
            lbl = QLabel(label_text, row)
            lbl.setStyleSheet("color: #ddd; font-size: 8.5pt; font-weight: bold; background: transparent;")
            lbl.setToolTip(tip)
            layout.addWidget(lbl)
            layout.addStretch()
            chk = QCheckBox(row)
            chk.setChecked(getter())
            chk.setStyleSheet("QCheckBox { background: transparent; }")
            chk.setToolTip(tip)
            layout.addWidget(chk)
            self._lighting_toggle_checks[label_text] = chk
            self._lighting_toggle_rows.append((wa, row, lbl, chk))

            def make_toggled_handler(s=setter, lbl_name=label_text):
                def on_toggled(checked):
                    if lbl_name == "Shadows":
                        if checked:
                            if getattr(self.renderer, "shadow_mode", "Off") == "Off":
                                last_m = str(getattr(self.renderer, "_last_shadow_mode", "PCSS") or "PCSS")
                                self.renderer.shadow_mode = last_m if last_m != "Off" else "PCSS"
                        else:
                            cur_m = str(getattr(self.renderer, "shadow_mode", "PCSS") or "PCSS")
                            if cur_m != "Off":
                                self.renderer._last_shadow_mode = cur_m
                            self.renderer.shadow_mode = "Off"
                    elif lbl_name == "Ambient Occlusion":
                        if checked:
                            if getattr(self.renderer, "ao_mode", "Off") == "Off":
                                last_m = str(getattr(self.renderer, "_last_ao_mode", "XeGTAO") or "XeGTAO")
                                self.renderer.ao_mode = last_m if last_m != "Off" else "XeGTAO"
                        else:
                            cur_m = str(getattr(self.renderer, "ao_mode", "XeGTAO") or "XeGTAO")
                            if cur_m != "Off":
                                self.renderer._last_ao_mode = cur_m
                            self.renderer.ao_mode = "Off"
                    elif lbl_name == "Anti-Aliasing":
                        if checked:
                            if getattr(self.renderer, "aa_mode", "Off") == "Off":
                                last_m = str(getattr(self.renderer, "_last_aa_mode", "TAA") or "TAA")
                                self.renderer.aa_mode = last_m if last_m != "Off" else "TAA"
                        else:
                            cur_m = str(getattr(self.renderer, "aa_mode", "TAA") or "TAA")
                            if cur_m != "Off":
                                self.renderer._last_aa_mode = cur_m
                            self.renderer.aa_mode = "Off"
                    s(checked)
                    if lbl_name in ("Shadows", "Ambient Occlusion", "SSR Reflections", "SSGI Indirect", "HDR Bloom", "Anti-Aliasing"):
                        self.renderer.quality_preset = "Custom"
                    if hasattr(self.renderer, "reset_taa_history"):
                        self.renderer.reset_taa_history()
                    if getattr(self, "display_panel", None) is not None:
                        self.display_panel.sync_from_renderer()
                    panel = getattr(self, "_display_settings_panel", None)
                    if panel is not None and panel is not getattr(self, "display_panel", None):
                        panel.sync_from_renderer()
                    if (
                        lbl_name == "Anti-Aliasing"
                        and bool(getattr(self.renderer, "enable_aa", True))
                        and str(getattr(self.renderer, "aa_mode", "Off")) == "TAA"
                        and hasattr(self, "_start_gl_convergence_burst")
                    ):
                        self._start_gl_convergence_burst(7)
                    else:
                        self.update()
                return on_toggled

            chk.toggled.connect(make_toggled_handler())

            def make_row_click(c):
                def mouse_press(e):
                    c.toggle()
                    e.accept()
                return mouse_press

            row.mousePressEvent = make_row_click(chk)
            wa.setDefaultWidget(row)
            menu.addAction(wa)

        self.lighting_menu = menu
        self.btn_lighting_menu.setMenu(self.lighting_menu)

    def _build_show_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; min-width: 220px; } "
            "QMenu::item { padding: 4px 20px 4px 14px; min-width: 210px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        self._show_menu_checks = {}

        def _toggle_dome_bg(v: bool):
            self.renderer.show_dome_background = bool(v)
            if hasattr(self, "btn_dome_bg"):
                self.btn_dome_bg.blockSignals(True)
                self.btn_dome_bg.setChecked(bool(v))
                self.btn_dome_bg.blockSignals(False)
            if hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
            if hasattr(self, "pathtracer") and self.pathtracer is not None:
                self.pathtracer.reset_accumulation()

        show_items = [
            ("Grid", lambda: getattr(self, "show_grid", True), lambda v: setattr(self, "show_grid", v)),
            ("Camera Mask", lambda: getattr(self, "show_camera_mask", True), lambda v: setattr(self, "show_camera_mask", v)),
            ("Safe Frames", lambda: getattr(self, "show_safe_frames", False), lambda v: setattr(self, "show_safe_frames", v)),
            ("Meshes", lambda: self.renderer.show_meshes, lambda v: setattr(self.renderer, "show_meshes", v)),
            ("Lights", lambda: self.renderer.show_lights, lambda v: setattr(self.renderer, "show_lights", v)),
            ("Skeletons", lambda: getattr(self.renderer, "show_skeletons", False), lambda v: setattr(self.renderer, "show_skeletons", v)),
            ("Textures", lambda: self.renderer.show_textures, lambda v: setattr(self.renderer, "show_textures", v)),
            ("Bounding Boxes", lambda: self.renderer.show_bboxes, lambda v: setattr(self.renderer, "show_bboxes", v)),
            ("Selection Highlight", lambda: self.renderer.show_selection_highlight, lambda v: setattr(self.renderer, "show_selection_highlight", v)),
            ("Dome Light As Background", lambda: self.renderer.show_dome_background, _toggle_dome_bg),
        ]

        for label_text, getter, setter in show_items:
            wa = QWidgetAction(menu)
            row = QWidget(menu)
            row.setMinimumWidth(215)
            row.setMinimumHeight(24)
            row.setStyleSheet("QWidget:hover { background: #333; }")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(10, 3, 10, 3)
            lbl = QLabel(label_text, row)
            lbl.setStyleSheet("color: #ddd; font-size: 8.5pt; font-weight: bold; background: transparent;")
            layout.addWidget(lbl)
            layout.addStretch()
            chk = QCheckBox(row)
            chk.setChecked(getter())
            chk.setStyleSheet("QCheckBox { background: transparent; }")
            layout.addWidget(chk)
            self._show_menu_checks[label_text] = chk

            def make_toggled_handler(s=setter, lbl_name=label_text):
                def on_toggled(checked):
                    s(checked)
                    if lbl_name == "Camera Mask":
                        panel = getattr(self, "_display_settings_panel", None) or getattr(self, "display_panel", None)
                        if panel is not None and hasattr(panel, "chk_filmgate"):
                            panel.chk_filmgate.blockSignals(True)
                            panel.chk_filmgate.setChecked(bool(checked))
                            panel.chk_filmgate.blockSignals(False)
                    elif lbl_name in ("Textures", "Meshes"):
                        if hasattr(self.renderer, "reset_taa_history"):
                            self.renderer.reset_taa_history()
                        if hasattr(self, "pathtracer") and self.pathtracer is not None:
                            self.pathtracer.reset_accumulation()
                    self.update()
                return on_toggled

            chk.toggled.connect(make_toggled_handler(setter, label_text))

            def make_row_click(c=chk):
                def row_press(event):
                    c.setChecked(not c.isChecked())
                    event.accept()
                return row_press
            row.mousePressEvent = make_row_click(chk)

            wa.setDefaultWidget(row)
            menu.addAction(wa)

        self.show_menu = menu
        self.btn_show_menu.setMenu(self.show_menu)

    def _select_light_mode(self, mode: str):
        self.light_combo.setCurrentText(mode)
        self._on_light_mode_changed(mode)
        for act in getattr(self, "_lighting_mode_actions", []):
            act.blockSignals(True)
            act.setChecked(act.text() == mode)
            act.blockSignals(False)

    def _shorten_view_name(self, name: str) -> str:
        if name.startswith("ACES 2.0 - SDR 100"):
            return "ACES 2.0 - SDR 100"
        if len(name) > 20:
            return name[:18] + "..."
        return name

    def _build_display_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 18px 4px 20px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        self.act_enable_ocio = QAction("Enable OpenColorIO", menu)
        self.act_enable_ocio.setCheckable(True)
        self.act_enable_ocio.setChecked(self.color_mgr.ocio_enabled)
        self.act_enable_ocio.toggled.connect(self._on_enable_ocio_toggled)
        menu.addAction(self.act_enable_ocio)
        menu.addSeparator()

        hdr = menu.addAction("Display")
        hdr.setEnabled(False)

        self.display_act_group = QActionGroup(menu)
        self.display_act_group.setExclusive(True)
        for d in self.color_mgr.get_displays():
            act = QAction(d, menu)
            act.setCheckable(True)
            if d == self.color_mgr.active_display:
                act.setChecked(True)
            act.triggered.connect(lambda checked, name=d: self._on_display_selected(name))
            self.display_act_group.addAction(act)
            menu.addAction(act)

        menu.addSeparator()
        act_editor = QAction("OCIO Editor...", menu)
        act_editor.triggered.connect(self._open_ocio_editor)
        menu.addAction(act_editor)

        self.display_menu = menu
        self.btn_display.setMenu(self.display_menu)

    def _open_ocio_editor(self):
        from usd_composer.ui.color_management.ocio_editor import OCIOEditorDialog
        dlg = OCIOEditorDialog(self)
        dlg.exec()

    def _on_render_engine_changed(self, text: str):
        if hasattr(self, "set_render_engine"):
            self.set_render_engine(text)

    def _on_ocio_rules_applied(self):
        if getattr(self, "_gl_cleaned", False):
            return
        self.btn_display.setText(f"{self.color_mgr.active_display}  ▾")
        self.btn_view.setText(f"{self._shorten_view_name(self.color_mgr.active_view)}  ▾")
        self._build_display_menu()
        self._build_view_menu()
        self.renderer.color_mode = self.color_mgr.active_mode
        tex_sig = (
            tuple(tuple(sorted(r.items())) for r in (self.color_mgr.file_rules or [])),
            str(self.color_mgr.render_working_space),
        )
        if tex_sig != getattr(self, "_last_ocio_tex_sig", None):
            self._last_ocio_tex_sig = tex_sig
            made_current = False
            try:
                if self.context() is not None and self.context().isValid():
                    self.makeCurrent()
                    made_current = True
            except Exception:
                made_current = False
            try:
                from usd_composer.renderer import TextureManager
                TextureManager.clear()
                if getattr(self, "stage", None):
                    tc = getattr(self, "current_time", 0.0)
                    self.renderer.rebuild_from_stage(self.stage, tc)
            finally:
                if made_current:
                    try:
                        self.doneCurrent()
                    except Exception:
                        pass
        self.update()

    def _build_view_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #222; border: 1px solid #444; color: #ddd; padding: 4px; } "
            "QMenu::item { padding: 4px 18px 4px 20px; } "
            "QMenu::item:selected { background: #e57e25; color: #fff; }"
        )
        hdr = menu.addAction("View")
        hdr.setEnabled(False)

        self.view_act_group = QActionGroup(menu)
        self.view_act_group.setExclusive(True)
        views = self.color_mgr.get_views(self.color_mgr.active_display)
        for v in views:
            act = QAction(v, menu)
            act.setCheckable(True)
            if v == self.color_mgr.active_view:
                act.setChecked(True)
            act.triggered.connect(lambda checked, name=v: self._on_view_selected(name))
            self.view_act_group.addAction(act)
            menu.addAction(act)

        self.view_menu = menu
        self.btn_view.setMenu(self.view_menu)

    def _on_enable_ocio_toggled(self, checked: bool):
        self.color_mgr.set_ocio_enabled(checked)
        self.renderer.color_mode = self.color_mgr.active_mode
        self._build_display_menu()
        self._build_view_menu()
        self.color_combo.blockSignals(True)
        self.color_combo.setCurrentText(self.color_mgr.active_mode)
        self.color_combo.blockSignals(False)
        self.update()

    def _on_display_selected(self, name: str):
        self.color_mgr.set_display_and_view(name, self.color_mgr.active_view)
        self.btn_display.setText(f"{name}  ▾")
        self._build_display_menu()
        self._build_view_menu()
        self.renderer.color_mode = self.color_mgr.active_mode
        self.update()

    def _on_view_selected(self, name: str):
        self.color_mgr.set_display_and_view(self.color_mgr.active_display, name)
        self.btn_view.setText(f"{self._shorten_view_name(name)}  ▾")
        self._build_display_menu()
        self._build_view_menu()
        self.renderer.color_mode = self.color_mgr.active_mode
        self.color_combo.blockSignals(True)
        self.color_combo.setCurrentText(self.color_mgr.active_mode)
        self.color_combo.blockSignals(False)
        self.update()

    def _toggle_gizmo_space(self):
        if self.gizmo.coord_space == CoordSpace.WORLD:
            self.gizmo.coord_space = CoordSpace.LOCAL
            self.btn_gizmo_space.setIcon(IconManager.get_icon("viewport/space_local.svg", 14))
            self.btn_gizmo_space.setToolTip("Coordinate Space: Local (Click to switch to World)")
        else:
            self.gizmo.coord_space = CoordSpace.WORLD
            self.btn_gizmo_space.setIcon(IconManager.get_icon("viewport/space_world.svg", 14))
            self.btn_gizmo_space.setToolTip("Coordinate Space: World (Click to switch to Local)")
        self.update()

    def _set_gizmo_mode(self, mode: GizmoMode):
        self.gizmo.mode = mode
        if mode == GizmoMode.SELECT:
            self.btn_gizmo_select.setChecked(True)
        elif mode == GizmoMode.TRANSLATE:
            self.btn_gizmo_translate.setChecked(True)
        elif mode == GizmoMode.SCALE:
            self.btn_gizmo_scale.setChecked(True)
        elif mode == GizmoMode.ROTATE:
            self.btn_gizmo_rotate.setChecked(True)
        self.update()


    def _on_light_mode_changed(self, mode: str):
        self.renderer.lighting_mode = mode
        if hasattr(self.renderer, "reset_taa_history"):
            self.renderer.reset_taa_history()
        if hasattr(self, "pathtracer"):
            self.pathtracer.reset_accumulation()
        self.update()

    def _on_dome_bg_toggled(self, checked: bool):
        self.renderer.show_dome_background = bool(checked)
        chk = getattr(self, "_show_menu_checks", {}).get("Dome Light As Background")
        if chk is not None:
            chk.blockSignals(True)
            chk.setChecked(bool(checked))
            chk.blockSignals(False)
        if hasattr(self.renderer, "reset_taa_history"):
            self.renderer.reset_taa_history()
        if hasattr(self, "pathtracer"):
            self.pathtracer.reset_accumulation()
        self.update()

    def _on_color_mode_changed(self, mode: str):
        self.renderer.color_mode = mode
        if hasattr(self, "pathtracer"):
            self.pathtracer.reset_accumulation()
        self.update()

    def _on_kind_mode_changed(self, mode: str):
        self.selection_kind_mode = mode

    def _on_purpose_toggled(self):
        purposes = set()
        if getattr(self, "purpose_default_checked", True):
            purposes.add("default")
        if self.btn_render.isChecked():
            purposes.add("render")
        if self.btn_proxy.isChecked():
            purposes.add("proxy")
        if self.btn_guide.isChecked():
            purposes.add("guide")
        if not purposes:
            purposes.add("default")
        self.renderer.set_active_purposes(purposes)
        if hasattr(self, "pathtracer"):
            self.pathtracer.mark_scene_dirty()
        self._update_hud()
        self.update()

    def set_locally_muted_prims(self, muted_prims):
        if hasattr(self, "renderer") and self.renderer:
            self.renderer.set_locally_muted_prims(set(muted_prims or set()))
            if hasattr(self, "pathtracer"):
                self.pathtracer.mark_scene_dirty()
            self._update_hud()
            self.update()

    def _sync_lighting_menu_render_mode(self, is_render_mode: bool):
        banner = getattr(self, "_lighting_render_banner", None)
        if banner is not None:
            banner.setVisible(bool(is_render_mode))
        for act in getattr(self, "_lighting_mode_actions", []):
            act.setEnabled(not is_render_mode)
        for wa, row, lbl, chk in getattr(self, "_lighting_toggle_rows", []):
            wa.setEnabled(not is_render_mode)
            row.setEnabled(not is_render_mode)
            chk.setEnabled(not is_render_mode)
            lbl.setStyleSheet(
                f"color: {'#777' if is_render_mode else '#ddd'}; font-size: 8.5pt; font-weight: bold; background: transparent;"
            )

    def _update_hud(self):
        prims, verts, faces = self.renderer.get_visible_stats()
        fps_val = getattr(self, "_fps_smooth", 0.0)
        ms_val = getattr(self, "_frame_ms_smooth", 0.0)
        fps_str = f"{fps_val:.0f} ({ms_val:.1f} ms)" if fps_val > 0.0 else "--"
        lod_suffix = ""
        dstats = getattr(self.renderer, "last_dedup_stats", None) or {}
        if dstats:
            total_inst = int(dstats.get("total_instances", 0) or 0)
            unique_protos = max(1, int(dstats.get("unique_protos", 0) or 0))
            raw_tris = int(dstats.get("raw_total_tris", 0) or 0)
            lod_tris = int(dstats.get("lod_total_tris", 0) or 0)
            lod_on = bool(dstats.get("lod_applied", False))
            dedup_ratio = float(total_inst) / float(unique_protos) if total_inst > 0 else 1.0
            if lod_on and raw_tris > 0:
                lod_m = float(lod_tris) / 1_000_000.0
                raw_m = float(raw_tris) / 1_000_000.0
                if dedup_ratio >= 1.1:
                    lod_suffix = f" | Scene LOD: {lod_m:.1f}M / {raw_m:.1f}M tris (Dedup {dedup_ratio:.1f}x + LOD)"
                else:
                    lod_suffix = f" | Scene LOD: {lod_m:.1f}M / {raw_m:.1f}M tris (LOD)"
            elif dedup_ratio >= 1.1 and raw_tris > 0:
                lod_m = float(lod_tris) / 1_000_000.0
                lod_suffix = f" | Scene LOD: {lod_m:.1f}M tris (Dedup {dedup_ratio:.1f}x)"
        self.hud_label.setText(
            f"Prims: {prims} | "
            f"Verts: {verts:,} | "
            f"Faces: {faces:,} | "
            f"Up: {self.renderer.stage_up_axis} | "
            f"FPS: {fps_str}{lod_suffix}"
        )

        is_render = getattr(self, "render_engine", "OpenGL") == "RTX"
        if hasattr(self, "hud_render_label"):
            self.hud_render_label.setVisible(is_render)
            if is_render:
                pt = getattr(self, "pathtracer", None)
                if pt is not None:
                    if hasattr(pt, "is_bvh_building") and pt.is_bvh_building():
                        self.hud_render_label.setText("Samples: Building BVH... | Time: 0.00s | Res: --")
                    else:
                        max_s = max(1, int(getattr(pt, "max_samples", 128)))
                        cur_s = min(max_s, max(0, int(getattr(pt, "sample_count", 0))))
                        conv_tag = " (Converged)" if bool(getattr(pt, "is_converged", False)) else ""
                        elapsed_s = float(getattr(pt, "render_elapsed_s", 0.0))
                        rt_w = int(getattr(pt, "last_rt_width", 0) or 0)
                        rt_h = int(getattr(pt, "last_rt_height", 0) or 0)
                        res_txt = f"{rt_w}x{rt_h}" if rt_w > 0 and rt_h > 0 else "--"
                        sc = float(getattr(pt, "render_res_scale", 1.0))
                        sc_lbl = "Full" if abs(sc - 1.0) < 0.01 else f"1/{max(2, int(round(1.0 / sc)))}"
                        d_suffix = ""
                        if getattr(self, "render_engine", "OpenGL") == "RTX" and hasattr(pt, "get_active_denoiser_label"):
                            d_suffix = f" | Denoise: {pt.get_active_denoiser_label()}"
                        self.hud_render_label.setText(
                            f"Samples: {cur_s}/{max_s}{conv_tag} | Time: {elapsed_s:.2f}s | Res: {res_txt} ({sc_lbl}){d_suffix}"
                        )

        if hasattr(self, "hud_light_warn_label"):
            lmode = str(getattr(self.renderer, "lighting_mode", "Default Lights"))
            has_dome = bool(getattr(self.renderer, "has_dome_light", False))
            n_scene_lights = len(getattr(self.renderer, "scene_lights", ()) or ())
            show_warn = (lmode == "Scene Lights") and (not has_dome) and (n_scene_lights == 0)
            self.hud_light_warn_label.setVisible(show_warn)

        if hasattr(self, "hud_rtx_guard_label"):
            pt = getattr(self, "pathtracer", None)
            guard_on = bool(
                is_render
                and (
                    getattr(self.renderer, "rtx_vram_guard_active", False)
                    or getattr(pt, "rtx_vram_guard_active", False)
                    or getattr(getattr(pt, "_optix_engine", None), "vram_guard_active", False)
                )
            )
            if guard_on:
                reason = (
                    getattr(self.renderer, "rtx_vram_guard_reason", "")
                    or getattr(pt, "rtx_vram_guard_reason", "")
                    or getattr(getattr(pt, "_optix_engine", None), "vram_guard_reason", "")
                )
                txt = f"RTX VRAM Guard Active ({reason})" if reason else "RTX VRAM Guard Active (LOD Kept + Tex Capped)"
                self.hud_rtx_guard_label.setText(txt)
            self.hud_rtx_guard_label.setVisible(guard_on)

    def _sync_lighting_toggle_check(self, label_text: str, checked: bool):
        chk = getattr(self, "_lighting_toggle_checks", {}).get(label_text)
        if chk is not None:
            chk.blockSignals(True)
            chk.setChecked(bool(checked))
            chk.blockSignals(False)

    def _sync_lighting_menu(self):
        r = getattr(self, "renderer", None)
        if r is None:
            return
        cur_lmode = str(getattr(r, "lighting_mode", "Scene Lights") or "Scene Lights")
        if hasattr(self, "light_combo") and self.light_combo.findText(cur_lmode) >= 0:
            self.light_combo.blockSignals(True)
            self.light_combo.setCurrentText(cur_lmode)
            self.light_combo.blockSignals(False)
        for act in getattr(self, "_lighting_mode_actions", []):
            act.blockSignals(True)
            act.setChecked(act.text() == cur_lmode)
            act.blockSignals(False)
        toggle_map = {
            "Shadows": bool(getattr(r, "enable_shadows", False)),
            "Ambient Occlusion": bool(getattr(r, "enable_ao", False)),
            "SSR Reflections": bool(getattr(r, "enable_ssr", True)),
            "SSGI Indirect": bool(getattr(r, "enable_ssgi", True)),
            "HDR Bloom": bool(getattr(r, "enable_bloom", False)),
            "Diffuse": bool(getattr(r, "enable_diffuse", True)),
            "Specular": bool(getattr(r, "enable_specular", True)),
            "Anti-Aliasing": bool(getattr(r, "enable_aa", True)),
        }
        for label_text, val in toggle_map.items():
            self._sync_lighting_toggle_check(label_text, val)
        self._sync_lighting_menu_render_mode(getattr(self, "render_engine", "OpenGL") == "RTX")

    def _sync_show_menu(self):
        r = getattr(self, "renderer", None)
        if r is None:
            return
        show_map = {
            "Grid": bool(getattr(self, "show_grid", True)),
            "Camera Mask": bool(getattr(self, "show_camera_mask", True)),
            "Safe Frames": bool(getattr(self, "show_safe_frames", False)),
            "Meshes": bool(getattr(r, "show_meshes", True)),
            "Lights": bool(getattr(r, "show_lights", True)),
            "Skeletons": bool(getattr(r, "show_skeletons", False)),
            "Textures": bool(getattr(r, "show_textures", True)),
            "Bounding Boxes": bool(getattr(r, "show_bboxes", False)),
            "Selection Highlight": bool(getattr(r, "show_selection_highlight", True)),
            "Dome Light As Background": bool(getattr(r, "show_dome_background", False)),
        }
        for label_text, val in show_map.items():
            chk = getattr(self, "_show_menu_checks", {}).get(label_text)
            if chk is not None:
                chk.blockSignals(True)
                chk.setChecked(bool(val))
                chk.blockSignals(False)

    def sync_ui_from_renderer(self):
        """Bidirectionally synchronizes all viewport toolbars, menus, and Display Settings from renderer state."""
        if getattr(self, "_gl_cleaned", False):
            return
        r = getattr(self, "renderer", None)
        if r is None:
            return

        synced_panels = set()
        for panel_attr in ("display_panel", "_display_settings_panel"):
            panel = getattr(self, panel_attr, None)
            if panel is not None and id(panel) not in synced_panels and hasattr(panel, "sync_from_renderer"):
                synced_panels.add(id(panel))
                panel.sync_from_renderer()

        self._sync_lighting_menu()
        self._sync_show_menu()

        if hasattr(self, "btn_dome_bg"):
            self.btn_dome_bg.blockSignals(True)
            self.btn_dome_bg.setChecked(bool(getattr(r, "show_dome_background", False)))
            self.btn_dome_bg.blockSignals(False)

        shading_mode = str(getattr(r, "shading_mode", "") or "")
        if not shading_mode and hasattr(self, "draw_mode_combo"):
            shading_mode = self.draw_mode_combo.currentText()
        if not shading_mode:
            shading_mode = "Smooth Shaded"
        r.shading_mode = shading_mode
        if hasattr(self, "draw_mode_combo") and self.draw_mode_combo.findText(shading_mode) >= 0:
            self.draw_mode_combo.blockSignals(True)
            self.draw_mode_combo.setCurrentText(shading_mode)
            self.draw_mode_combo.blockSignals(False)
        self._update_view_mode_icon(shading_mode)

        c_mode = str(getattr(r, "color_mode", "ACES") or "ACES")
        if hasattr(self, "color_combo") and self.color_combo.findText(c_mode) >= 0:
            self.color_combo.blockSignals(True)
            self.color_combo.setCurrentText(c_mode)
            self.color_combo.blockSignals(False)

        k_mode = str(getattr(self, "selection_kind_mode", "Component") or "Component")
        if hasattr(self, "kind_combo") and self.kind_combo.findText(k_mode) >= 0:
            self.kind_combo.blockSignals(True)
            self.kind_combo.setCurrentText(k_mode)
            self.kind_combo.blockSignals(False)

        eng = str(getattr(self, "render_engine", "OpenGL") or "OpenGL")
        if hasattr(self, "render_engine_combo") and self.render_engine_combo.findText(eng) >= 0:
            self.render_engine_combo.blockSignals(True)
            self.render_engine_combo.setCurrentText(eng)
            self.render_engine_combo.blockSignals(False)

        if hasattr(self, "_sync_purpose_controls") and hasattr(r, "active_purposes"):
            self._sync_purpose_controls(r.active_purposes)

    def _toggle_display_settings_panel(self):
        panel = getattr(self, "_display_settings_panel", None)
        if panel is None:
            panel = ViewportDisplayPanel(self)
            self._display_settings_panel = panel
            self.display_panel = panel
        if panel.isVisible():
            panel.hide()
        else:
            panel.show_panel()
