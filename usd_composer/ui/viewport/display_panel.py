"""Viewport Display Settings floating panel (OpenGL Lookdev/Draft & RTX settings)."""

from __future__ import annotations
import logging
from typing import TYPE_CHECKING
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout, QGroupBox,
    QLabel, QPushButton, QComboBox, QCheckBox, QSlider, QDoubleSpinBox,
    QScrollArea, QSpinBox, QButtonGroup,
)
from PySide6.QtCore import Qt, QPoint, QLocale

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from usd_composer.ui.viewport.viewport_widget import HydraViewport


class _FlexDoubleSpinBox(QDoubleSpinBox):
    """DoubleSpinBox accepting both '.' and ',' decimal separators regardless of OS locale."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())

    def validate(self, text: str, pos: int):
        return super().validate(text.replace(",", "."), pos)

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(text.replace(",", "."))


class ViewportDisplayPanel(QWidget):
    """Floating viewport display settings panel ('D' hotkey): OpenGL Lookdev/Draft & RTX."""

    _PRESET_NAMES = ("Draft", "Standard", "High", "Ultra")

    def __init__(self, viewport: "HydraViewport"):
        super().__init__(viewport)
        self.vp = viewport
        self._syncing = False
        self._drag_pos: QPoint | None = None
        self.setObjectName("ViewportDisplayPanel")
        self.setMinimumWidth(392)
        self.setMaximumWidth(440)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("""
            QWidget#ViewportDisplayPanel {
                background-color: rgba(34, 34, 38, 240);
                border: 1px solid #4E4E56;
                border-radius: 6px;
            }
            QGroupBox {
                color: #DDD;
                font-weight: bold;
                font-size: 11px;
                border: 1px solid #44444C;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 6px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QLabel, QCheckBox {
                color: #CCC;
                font-size: 11px;
            }
            QComboBox, QDoubleSpinBox, QSpinBox {
                background-color: #26262A;
                color: #EEE;
                border: 1px solid #4A4A52;
                border-radius: 3px;
                padding: 2px 4px;
                font-size: 11px;
            }
            QPushButton#PresetBtn {
                background-color: #2A2A30;
                color: #CCC;
                border: 1px solid #4A4A52;
                border-radius: 3px;
                padding: 3px 6px;
                font-size: 11px;
            }
            QPushButton#PresetBtn:checked {
                background-color: #3B6EA5;
                color: #FFF;
                border-color: #5C9CE6;
                font-weight: bold;
            }
        """)

        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(8, 8, 8, 8)
        main_lay.setSpacing(6)

        # Header bar (draggable)
        hdr = QWidget(self)
        hdr.setCursor(Qt.OpenHandCursor)
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(2, 0, 2, 2)
        title = QLabel("Display Settings", hdr)
        title.setStyleSheet("color: #FFF; font-weight: bold; font-size: 12px;")
        hdr_lay.addWidget(title)
        hdr_lay.addStretch()

        self.btn_reset = QPushButton("Reset", hdr)
        self.btn_reset.setFixedSize(48, 20)
        self.btn_reset.setStyleSheet("font-size: 10px; padding: 1px 4px;")
        self.btn_reset.clicked.connect(self._reset_defaults)
        hdr_lay.addWidget(self.btn_reset)

        from usd_composer.ui.icon_manager import IconManager
        from PySide6.QtCore import QSize as _QSize
        self.btn_close = QPushButton("", hdr)
        self.btn_close.setIcon(IconManager.get_icon("panels/tab_close.svg", 14))
        self.btn_close.setIconSize(_QSize(14, 14))
        self.btn_close.setToolTip("Close Display Settings")
        self.btn_close.setFixedSize(20, 20)
        self.btn_close.setStyleSheet("border: none; padding: 0px;")
        self.btn_close.clicked.connect(self.hide)
        hdr_lay.addWidget(self.btn_close)
        main_lay.addWidget(hdr)

        def hdr_press(e):
            if e.button() == Qt.LeftButton:
                self._drag_pos = e.globalPosition().toPoint() - self.pos()
                hdr.setCursor(Qt.ClosedHandCursor)

        def hdr_move(e):
            if self._drag_pos is not None:
                self.move(e.globalPosition().toPoint() - self._drag_pos)

        def hdr_release(_e):
            self._drag_pos = None
            hdr.setCursor(Qt.OpenHandCursor)

        hdr.mousePressEvent = hdr_press
        hdr.mouseMoveEvent = hdr_move
        hdr.mouseReleaseEvent = hdr_release

        # Fixed OpenGL Quality Preset Bar (outside scroll area, hidden in RTX mode)
        self.preset_bar = QWidget(self)
        pb_lay = QVBoxLayout(self.preset_bar)
        pb_lay.setContentsMargins(2, 0, 2, 2)
        pb_lay.setSpacing(4)
        pb_top = QHBoxLayout()
        pb_lbl = QLabel("Quality Preset", self.preset_bar)
        pb_lbl.setStyleSheet("color: #E2E2E6; font-weight: bold; font-size: 11px;")
        self.lbl_preset_custom = QLabel("", self.preset_bar)
        self.lbl_preset_custom.setStyleSheet("color: #F0A84B; font-size: 10px; font-weight: bold;")
        pb_top.addWidget(pb_lbl)
        pb_top.addWidget(self.lbl_preset_custom)
        pb_top.addStretch()
        pb_lay.addLayout(pb_top)

        pb_btns = QHBoxLayout()
        pb_btns.setSpacing(4)
        self._preset_group = QButtonGroup(self)
        self._preset_group.setExclusive(True)
        self.btn_preset_draft = QPushButton("Draft", self.preset_bar)
        self.btn_preset_standard = QPushButton("Standard", self.preset_bar)
        self.btn_preset_high = QPushButton("High", self.preset_bar)
        self.btn_preset_ultra = QPushButton("Ultra", self.preset_bar)
        self._preset_buttons = {
            "Draft": self.btn_preset_draft,
            "Standard": self.btn_preset_standard,
            "High": self.btn_preset_high,
            "Ultra": self.btn_preset_ultra,
        }
        for pname, btn in self._preset_buttons.items():
            btn.setObjectName("PresetBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk, n=pname: self._on_preset_clicked(n))
            self._preset_group.addButton(btn)
            pb_btns.addWidget(btn)
        pb_lay.addLayout(pb_btns)
        main_lay.addWidget(self.preset_bar)

        # Scrollable groups
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea { background: transparent; }")

        self._scroll_content = QWidget()
        self._scroll_content.setStyleSheet("background: transparent;")
        content_lay = QVBoxLayout(self._scroll_content)
        content_lay.setContentsMargins(0, 0, 4, 0)
        content_lay.setSpacing(6)

        # 1. Render Resolution Group (RTX)
        self.grp_render_res = QGroupBox("Render Resolution", self._scroll_content)
        f_res = QFormLayout(self.grp_render_res)
        f_res.setContentsMargins(8, 6, 8, 6)
        f_res.setSpacing(4)

        self.cmb_res_mode = QComboBox(self.grp_render_res)
        self.cmb_res_mode.addItem("Viewport", "viewport")
        self.cmb_res_mode.addItem("Fix Resolution", "fixed")
        self.cmb_res_mode.currentIndexChanged.connect(self._on_res_mode_changed)
        f_res.addRow("Target Mode:", self.cmb_res_mode)

        self._fix_res_row_widget = QWidget(self.grp_render_res)
        fix_lay = QHBoxLayout(self._fix_res_row_widget)
        fix_lay.setContentsMargins(0, 0, 0, 0)
        fix_lay.setSpacing(4)
        self.spn_fix_w = QSpinBox(self._fix_res_row_widget)
        self.spn_fix_w.setRange(64, 8192)
        self.spn_fix_w.setSingleStep(16)
        self.spn_fix_w.valueChanged.connect(self._on_fix_res_changed)
        self.spn_fix_h = QSpinBox(self._fix_res_row_widget)
        self.spn_fix_h.setRange(64, 8192)
        self.spn_fix_h.setSingleStep(16)
        self.spn_fix_h.valueChanged.connect(self._on_fix_res_changed)
        fix_lay.addWidget(self.spn_fix_w, 1)
        fix_lay.addWidget(QLabel("×", self._fix_res_row_widget))
        fix_lay.addWidget(self.spn_fix_h, 1)
        f_res.addRow("Width × Height:", self._fix_res_row_widget)
        self._fix_res_label = f_res.labelForField(self._fix_res_row_widget)

        self.cmb_res_scale = QComboBox(self.grp_render_res)
        for lbl, sc in (
            ("100% (1.0x)", 1.0), ("75% (0.75x)", 0.75),
            ("50% (0.5x)", 0.5), ("25% (0.25x)", 0.25), ("12.5% (0.125x)", 0.125),
        ):
            self.cmb_res_scale.addItem(lbl, sc)
        self.cmb_res_scale.currentIndexChanged.connect(self._on_res_scale_changed)
        f_res.addRow("Resolution Scale:", self.cmb_res_scale)

        self.lbl_res_cam_note = QLabel("Stage Camera overrides base resolution (Scale still active).", self.grp_render_res)
        self.lbl_res_cam_note.setStyleSheet("color: #9EC5FE; font-size: 10px;")
        self.lbl_res_cam_note.setWordWrap(True)
        self.lbl_res_cam_note.setVisible(False)
        f_res.addRow(self.lbl_res_cam_note)
        content_lay.addWidget(self.grp_render_res)

        # 2. Shadows Group (OpenGL)
        self.grp_shadow = QGroupBox("Shadows", self._scroll_content)
        f_shadow = QFormLayout(self.grp_shadow)
        f_shadow.setContentsMargins(8, 6, 8, 6)
        f_shadow.setSpacing(4)

        self.cmb_shadow_mode = QComboBox(self.grp_shadow)
        for m in ("Off", "PCF", "PCSS"):
            self.cmb_shadow_mode.addItem(m, m)
        self.cmb_shadow_mode.currentIndexChanged.connect(self._on_shadow_mode_changed)
        f_shadow.addRow("Mode:", self.cmb_shadow_mode)

        self.cmb_shadow_size = QComboBox(self.grp_shadow)
        for sz in (1024, 2048, 4096):
            self.cmb_shadow_size.addItem(f"{sz} x {sz}", sz)
        self.cmb_shadow_size.currentIndexChanged.connect(self._on_shadow_size_changed)
        f_shadow.addRow("Atlas Size:", self.cmb_shadow_size)
        self._lbl_shadow_size = f_shadow.labelForField(self.cmb_shadow_size)

        self.sld_shadow_rad, self.spn_shadow_rad = self._make_slider_spin(self.grp_shadow, 0.0, 20.0, 0.5, 1, self._on_shadow_params)
        self._row_shadow_rad = self._pair_widget(self.grp_shadow, self.sld_shadow_rad, self.spn_shadow_rad)
        f_shadow.addRow("Softness:", self._row_shadow_rad)
        self._lbl_shadow_rad = f_shadow.labelForField(self._row_shadow_rad)

        self.sld_shadow_bias, self.spn_shadow_bias = self._make_slider_spin(self.grp_shadow, 0.0, 10.0, 0.2, 2, self._on_shadow_params)
        self._row_shadow_bias = self._pair_widget(self.grp_shadow, self.sld_shadow_bias, self.spn_shadow_bias)
        f_shadow.addRow("Normal Bias:", self._row_shadow_bias)
        self._lbl_shadow_bias = f_shadow.labelForField(self._row_shadow_bias)
        content_lay.addWidget(self.grp_shadow)

        # 3. Ambient Occlusion Group (OpenGL)
        self.grp_ao = QGroupBox("Ambient Occlusion", self._scroll_content)
        f_ao = QFormLayout(self.grp_ao)
        f_ao.setContentsMargins(8, 6, 8, 6)
        f_ao.setSpacing(4)

        self.chk_ao = QCheckBox("Enable Ambient Occlusion", self.grp_ao)
        self.chk_ao.setVisible(False)
        self.chk_ao.toggled.connect(self._on_ao_toggled)

        self.cmb_ao_mode = QComboBox(self.grp_ao)
        for m in ("Off", "SSAO", "XeGTAO"):
            self.cmb_ao_mode.addItem(m, m)
        self.cmb_ao_mode.currentIndexChanged.connect(self._on_ao_mode_changed)
        f_ao.addRow("Method:", self.cmb_ao_mode)

        self._ao_gtao_row = QWidget(self.grp_ao)
        ao_g = QGridLayout(self._ao_gtao_row)
        ao_g.setContentsMargins(0, 0, 0, 0)
        ao_g.setHorizontalSpacing(8)
        self.chk_ao_half_res = QCheckBox("Half-Res", self._ao_gtao_row)
        self.chk_ao_half_res.toggled.connect(self._on_ao_params)
        self.chk_spec_occ = QCheckBox("Spec. Occlusion", self._ao_gtao_row)
        self.chk_spec_occ.toggled.connect(self._on_ao_params)
        ao_g.addWidget(self.chk_ao_half_res, 0, 0)
        ao_g.addWidget(self.chk_spec_occ, 0, 1)
        f_ao.addRow(self._ao_gtao_row)

        self.sld_ao_rad, self.spn_ao_rad = self._make_slider_spin(self.grp_ao, 0.05, 3.0, 0.05, 2, self._on_ao_params)
        self._row_ao_rad = self._pair_widget(self.grp_ao, self.sld_ao_rad, self.spn_ao_rad)
        f_ao.addRow("Radius:", self._row_ao_rad)
        self._lbl_ao_rad = f_ao.labelForField(self._row_ao_rad)

        self.sld_ao_int, self.spn_ao_int = self._make_slider_spin(self.grp_ao, 0.0, 3.0, 0.05, 2, self._on_ao_params)
        self._row_ao_int = self._pair_widget(self.grp_ao, self.sld_ao_int, self.spn_ao_int)
        f_ao.addRow("Intensity:", self._row_ao_int)
        self._lbl_ao_int = f_ao.labelForField(self._row_ao_int)

        self.sld_ao_bias, self.spn_ao_bias = self._make_slider_spin(self.grp_ao, 0.0, 0.2, 0.005, 3, self._on_ao_params)
        self._row_ao_bias = self._pair_widget(self.grp_ao, self.sld_ao_bias, self.spn_ao_bias)
        f_ao.addRow("Bias:", self._row_ao_bias)
        self._lbl_ao_bias = f_ao.labelForField(self._row_ao_bias)
        content_lay.addWidget(self.grp_ao)

        # 4. Lighting & Lumen-lite GI (OpenGL)
        self.grp_gi = QGroupBox("Lighting && Lumen-lite GI", self._scroll_content)
        v_gi = QVBoxLayout(self.grp_gi)
        v_gi.setContentsMargins(8, 6, 8, 6)
        v_gi.setSpacing(4)
        gi_grid = QGridLayout()
        gi_grid.setHorizontalSpacing(8)
        gi_grid.setVerticalSpacing(3)
        self.chk_ltc_lights = QCheckBox("LTC Area Lights", self.grp_gi)
        self.chk_ltc_lights.toggled.connect(self._on_gi_changed)
        self.chk_ssr = QCheckBox("Hi-Z SSR", self.grp_gi)
        self.chk_ssr.toggled.connect(self._on_gi_changed)
        self.chk_ssgi = QCheckBox("SSGI Indirect", self.grp_gi)
        self.chk_ssgi.toggled.connect(self._on_gi_changed)
        self.chk_ssgi_half_res = QCheckBox("SSGI Half-Res", self.grp_gi)
        self.chk_ssgi_half_res.toggled.connect(self._on_gi_changed)
        gi_grid.addWidget(self.chk_ltc_lights, 0, 0)
        gi_grid.addWidget(self.chk_ssr, 0, 1)
        gi_grid.addWidget(self.chk_ssgi, 1, 0)
        gi_grid.addWidget(self.chk_ssgi_half_res, 1, 1)
        v_gi.addLayout(gi_grid)

        f_gi = QFormLayout()
        f_gi.setContentsMargins(0, 2, 0, 0)
        f_gi.setSpacing(4)
        self.sld_ssr_cutoff, self.spn_ssr_cutoff = self._make_slider_spin(self.grp_gi, 0.1, 1.0, 0.05, 2, self._on_gi_changed)
        self._row_ssr_cutoff = self._pair_widget(self.grp_gi, self.sld_ssr_cutoff, self.spn_ssr_cutoff)
        f_gi.addRow("SSR Rough Cutoff:", self._row_ssr_cutoff)
        self._lbl_ssr_cutoff = f_gi.labelForField(self._row_ssr_cutoff)

        self.sld_ssgi_int, self.spn_ssgi_int = self._make_slider_spin(self.grp_gi, 0.0, 2.5, 0.05, 2, self._on_gi_changed)
        self._row_ssgi_int = self._pair_widget(self.grp_gi, self.sld_ssgi_int, self.spn_ssgi_int)
        f_gi.addRow("SSGI Intensity:", self._row_ssgi_int)
        self._lbl_ssgi_int = f_gi.labelForField(self._row_ssgi_int)
        v_gi.addLayout(f_gi)
        content_lay.addWidget(self.grp_gi)

        # 5. Materials & Post-FX (OpenGL)
        self.grp_mat_fx = QGroupBox("Materials && Post-FX", self._scroll_content)
        v_fx = QVBoxLayout(self.grp_mat_fx)
        v_fx.setContentsMargins(8, 6, 8, 6)
        v_fx.setSpacing(4)
        fx_grid = QGridLayout()
        fx_grid.setHorizontalSpacing(8)
        fx_grid.setVerticalSpacing(3)
        self.chk_refraction = QCheckBox("Refraction", self.grp_mat_fx)
        self.chk_refraction.toggled.connect(self._on_mat_fx_changed)
        self.chk_ssss = QCheckBox("Subsurface (SSS)", self.grp_mat_fx)
        self.chk_ssss.toggled.connect(self._on_mat_fx_changed)
        self.chk_bloom = QCheckBox("HDR Bloom", self.grp_mat_fx)
        self.chk_bloom.toggled.connect(self._on_mat_fx_changed)
        fx_grid.addWidget(self.chk_refraction, 0, 0)
        fx_grid.addWidget(self.chk_ssss, 0, 1)
        fx_grid.addWidget(self.chk_bloom, 1, 0)
        v_fx.addLayout(fx_grid)

        f_fx = QFormLayout()
        f_fx.setContentsMargins(0, 2, 0, 0)
        f_fx.setSpacing(4)
        self.sld_bloom_int, self.spn_bloom_int = self._make_slider_spin(self.grp_mat_fx, 0.0, 1.0, 0.02, 2, self._on_mat_fx_changed)
        self._row_bloom_int = self._pair_widget(self.grp_mat_fx, self.sld_bloom_int, self.spn_bloom_int)
        f_fx.addRow("Bloom Intensity:", self._row_bloom_int)
        self._lbl_bloom_int = f_fx.labelForField(self._row_bloom_int)

        self.sld_bloom_thresh, self.spn_bloom_thresh = self._make_slider_spin(self.grp_mat_fx, 0.2, 5.0, 0.1, 2, self._on_mat_fx_changed)
        self._row_bloom_thresh = self._pair_widget(self.grp_mat_fx, self.sld_bloom_thresh, self.spn_bloom_thresh)
        f_fx.addRow("Bloom Threshold:", self._row_bloom_thresh)
        self._lbl_bloom_thresh = f_fx.labelForField(self._row_bloom_thresh)
        v_fx.addLayout(f_fx)
        content_lay.addWidget(self.grp_mat_fx)

        # 6. Anti-Aliasing Group (OpenGL)
        self.grp_aa = QGroupBox("Anti-Aliasing", self._scroll_content)
        f_aa = QFormLayout(self.grp_aa)
        f_aa.setContentsMargins(8, 6, 8, 6)
        f_aa.setSpacing(4)

        self.chk_aa = QCheckBox("Enable Anti-Aliasing", self.grp_aa)
        self.chk_aa.setVisible(False)
        self.chk_aa.toggled.connect(self._on_aa_toggled)

        self.cmb_aa_mode = QComboBox(self.grp_aa)
        for m in ("Off", "MSAA + FXAA", "TAA"):
            self.cmb_aa_mode.addItem(m, m)
        self.cmb_aa_mode.currentIndexChanged.connect(self._on_aa_mode_changed)
        f_aa.addRow("AA Mode:", self.cmb_aa_mode)

        self.cmb_msaa = QComboBox(self.grp_aa)
        for smp, label in ((0, "Off (1x)"), (2, "2x MSAA"), (4, "4x MSAA"), (8, "8x MSAA")):
            self.cmb_msaa.addItem(label, smp)
        self.cmb_msaa.currentIndexChanged.connect(self._on_msaa_changed)
        f_aa.addRow("MSAA Samples:", self.cmb_msaa)
        self._lbl_msaa = f_aa.labelForField(self.cmb_msaa)

        self.sld_aa_sub, self.spn_aa_sub = self._make_slider_spin(self.grp_aa, 0.0, 1.0, 0.05, 2, self._on_aa_params)
        self._row_aa_sub = self._pair_widget(self.grp_aa, self.sld_aa_sub, self.spn_aa_sub)
        f_aa.addRow("FXAA Subpixel:", self._row_aa_sub)
        self._lbl_aa_sub = f_aa.labelForField(self._row_aa_sub)

        self.sld_aa_thr, self.spn_aa_thr = self._make_slider_spin(self.grp_aa, 0.03, 0.33, 0.01, 3, self._on_aa_params)
        self._row_aa_thr = self._pair_widget(self.grp_aa, self.sld_aa_thr, self.spn_aa_thr)
        f_aa.addRow("Edge Thresh:", self._row_aa_thr)
        self._lbl_aa_thr = f_aa.labelForField(self._row_aa_thr)

        self.sld_taa_sharp, self.spn_taa_sharp = self._make_slider_spin(self.grp_aa, 0.0, 1.0, 0.05, 2, self._on_aa_params)
        self._row_taa_sharp = self._pair_widget(self.grp_aa, self.sld_taa_sharp, self.spn_taa_sharp)
        f_aa.addRow("TAA Sharpness:", self._row_taa_sharp)
        self._lbl_taa_sharp = f_aa.labelForField(self._row_taa_sharp)
        content_lay.addWidget(self.grp_aa)

        # 7. Display & Exposure (SHARED across OpenGL and RTX)
        self.grp_display = QGroupBox("Display && Exposure", self._scroll_content)
        f_disp = QFormLayout(self.grp_display)
        f_disp.setContentsMargins(8, 6, 8, 6)
        f_disp.setSpacing(4)
        self.sld_exposure, self.spn_exposure = self._make_slider_spin(self.grp_display, -5.0, 5.0, 0.1, 2, self._on_exposure_changed)
        f_disp.addRow("Exposure (EV):", self._pair_widget(self.grp_display, self.sld_exposure, self.spn_exposure))
        content_lay.addWidget(self.grp_display)

        # 8. Path Tracer Sampling (RTX only)
        self.grp_pt = QGroupBox("Path Tracer Sampling", self._scroll_content)
        f_pt = QFormLayout(self.grp_pt)
        f_pt.setContentsMargins(8, 6, 8, 6)
        f_pt.setSpacing(4)

        self.sld_pt_samples, self.spn_pt_samples = self._make_slider_spin(self.grp_pt, 16.0, 1024.0, 16.0, 0, self._on_pt_samples_changed)
        f_pt.addRow("Max Samples:", self._pair_widget(self.grp_pt, self.sld_pt_samples, self.spn_pt_samples))

        self.sld_pt_bounces, self.spn_pt_bounces = self._make_slider_spin(self.grp_pt, 1.0, 8.0, 1.0, 0, self._on_pt_bounces_changed)
        f_pt.addRow("Max Bounces:", self._pair_widget(self.grp_pt, self.sld_pt_bounces, self.spn_pt_bounces))

        self.sld_pt_scale, self.spn_pt_scale = self._make_slider_spin(self.grp_pt, 0.25, 1.0, 0.05, 2, self._on_pt_scale_changed)
        f_pt.addRow("Orbit Res Scale:", self._pair_widget(self.grp_pt, self.sld_pt_scale, self.spn_pt_scale))

        self.chk_adaptive = QCheckBox("Adaptive Sampling (Variance Stop)", self.grp_pt)
        self.chk_adaptive.toggled.connect(self._on_adaptive_toggled)
        f_pt.addRow(self.chk_adaptive)

        self.sld_adaptive_thr, self.spn_adaptive_thr = self._make_slider_spin(self.grp_pt, 0.002, 0.08, 0.002, 3, self._on_adaptive_thr_changed)
        f_pt.addRow("Noise Threshold:", self._pair_widget(self.grp_pt, self.sld_adaptive_thr, self.spn_adaptive_thr))

        self.spn_adaptive_min = QSpinBox(self.grp_pt)
        self.spn_adaptive_min.setRange(4, 128)
        self.spn_adaptive_min.setSingleStep(4)
        self.spn_adaptive_min.valueChanged.connect(self._on_adaptive_min_changed)
        f_pt.addRow("Adaptive Min Samples:", self.spn_adaptive_min)
        content_lay.addWidget(self.grp_pt)

        # 9. RTX Denoiser & Resampling (RTX only)
        self.grp_rtx = QGroupBox("RTX Denoiser && Resampling", self._scroll_content)
        f_rtx = QFormLayout(self.grp_rtx)
        f_rtx.setContentsMargins(8, 6, 8, 6)
        f_rtx.setSpacing(4)

        self.chk_rtx_restir = QCheckBox("Enable ReSTIR DI/GI", self.grp_rtx)
        self.chk_rtx_restir.toggled.connect(self._on_rtx_restir_toggled)
        f_rtx.addRow(self.chk_rtx_restir)

        self.lbl_rtx_backend = QLabel("GLSL Compute", self.grp_rtx)
        self.lbl_rtx_backend.setStyleSheet("color: #8FC8FF; font-size: 11px;")
        f_rtx.addRow("Tracing Backend:", self.lbl_rtx_backend)

        self.chk_rtx_denoise = QCheckBox("Enable Denoiser", self.grp_rtx)
        self.chk_rtx_denoise.toggled.connect(self._on_rtx_denoise_toggled)
        f_rtx.addRow(self.chk_rtx_denoise)

        self.cmb_rtx_denoise_mode = QComboBox(self.grp_rtx)
        self.cmb_rtx_denoise_mode.addItem("Auto (SVGF -> OIDN)", "auto")
        self.cmb_rtx_denoise_mode.addItem("OIDN Final Only", "oidn")
        self.cmb_rtx_denoise_mode.addItem("SVGF Interactive", "svgf")
        self.cmb_rtx_denoise_mode.addItem("Off", "off")
        self.cmb_rtx_denoise_mode.currentIndexChanged.connect(self._on_rtx_denoise_mode_changed)
        f_rtx.addRow("Denoiser Mode:", self.cmb_rtx_denoise_mode)

        self.lbl_rtx_denoise_status = QLabel("OIDN: Checking...", self.grp_rtx)
        self.lbl_rtx_denoise_status.setStyleSheet("color: #9EC5FE; font-size: 10px;")
        f_rtx.addRow("Backend Status:", self.lbl_rtx_denoise_status)

        self.sld_rtx_spf, self.spn_rtx_spf = self._make_slider_spin(self.grp_rtx, 1.0, 16.0, 1.0, 0, self._on_rtx_spf_changed)
        f_rtx.addRow("Samples / Frame:", self._pair_widget(self.grp_rtx, self.sld_rtx_spf, self.spn_rtx_spf))

        self.cmb_vram_residency = QComboBox(self.grp_rtx)
        self.cmb_vram_residency.addItem("Exclusive (Free Inactive)", "exclusive")
        self.cmb_vram_residency.addItem("Keep Both Resident", "keep_both")
        self.cmb_vram_residency.currentIndexChanged.connect(self._on_vram_residency_changed)
        f_rtx.addRow("VRAM Residency:", self.cmb_vram_residency)
        content_lay.addWidget(self.grp_rtx)

        # 10. Geometry & Camera (Subdivision, Displacement, Film Gate)
        self.grp_geom = QGroupBox("Geometry && Camera", self._scroll_content)
        f_geom = QFormLayout(self.grp_geom)
        f_geom.setContentsMargins(8, 6, 8, 6)
        f_geom.setSpacing(4)

        self.cmb_subdiv = QComboBox(self.grp_geom)
        self.cmb_subdiv.addItem("Auto (0 in GL / 2 in RTX)", -1)
        for lv in (0, 1, 2, 3):
            self.cmb_subdiv.addItem(f"Level {lv}", lv)
        self.cmb_subdiv.currentIndexChanged.connect(self._on_subdiv_changed)
        f_geom.addRow("Subdivision:", self.cmb_subdiv)

        self.chk_disp = QCheckBox("Enable Displacement", self.grp_geom)
        self.chk_disp.toggled.connect(self._on_disp_toggled)
        f_geom.addRow(self.chk_disp)

        self.sld_disp_scale, self.spn_disp_scale = self._make_slider_spin(self.grp_geom, 0.0, 5.0, 0.05, 2, self._on_disp_scale_changed)
        f_geom.addRow("Disp Scale:", self._pair_widget(self.grp_geom, self.sld_disp_scale, self.spn_disp_scale))

        self.chk_adaptive_disp = QCheckBox("Adaptive Auto-Subdiv", self.grp_geom)
        self.chk_adaptive_disp.toggled.connect(self._on_adaptive_disp_toggled)
        f_geom.addRow(self.chk_adaptive_disp)

        self.chk_auto_lod = QCheckBox("Auto Viewport LOD", self.grp_geom)
        self.chk_auto_lod.setToolTip("Automatically decimate high-poly meshes in OpenGL LookDev to fit the polygon budget. Disable to inspect full raw geometry.")
        self.chk_auto_lod.toggled.connect(self._on_auto_lod_toggled)
        f_geom.addRow(self.chk_auto_lod)

        self.chk_screen_cull = QCheckBox("Screen-Size Culling (<2.5px)", self.grp_geom)
        self.chk_screen_cull.setToolTip("Cull tiny sub-pixel objects (< 2.5 px) in OpenGL LookDev for higher FPS. Disable to inspect fine micro-details.")
        self.chk_screen_cull.toggled.connect(self._on_screen_cull_toggled)
        f_geom.addRow(self.chk_screen_cull)

        self.cmb_interactive_fast = QComboBox(self.grp_geom)
        for label, key in (
            ("Off", "Off"),
            ("Auto (>4M / <30fps)", "Auto"),
            ("Always On", "Always On"),
        ):
            self.cmb_interactive_fast.addItem(label, key)
        self.cmb_interactive_fast.setToolTip(
            "Auto simplifies GI/SSR/LTC/shadows during camera navigation only on heavy scenes (>4M tris or <30 FPS). "
            "XeGTAO stays active in all modes."
        )
        self.cmb_interactive_fast.currentIndexChanged.connect(self._on_interactive_fast_mode_changed)
        f_geom.addRow("Interactive Nav:", self.cmb_interactive_fast)

        self.cmb_gate_fit = QComboBox(self.grp_geom)
        for label, key in (
            ("Best (Full Image)", "best"), ("Fill", "fill"), ("Overscan", "overscan"),
            ("Horizontal", "horizontal"), ("Vertical", "vertical"),
        ):
            self.cmb_gate_fit.addItem(label, key)
        self.cmb_gate_fit.currentIndexChanged.connect(self._on_gate_fit_changed)
        f_geom.addRow("Gate Fit:", self.cmb_gate_fit)

        self.chk_filmgate = QCheckBox("Show Film Gate", self.grp_geom)
        self.chk_filmgate.toggled.connect(self._on_filmgate_toggled)
        f_geom.addRow(self.chk_filmgate)
        content_lay.addWidget(self.grp_geom)

        content_lay.addStretch()
        self._apply_tooltips(
            f_res, f_shadow, f_ao, f_gi, f_fx, f_aa, f_disp, f_pt, f_rtx, f_geom
        )
        self.scroll_area.setWidget(self._scroll_content)
        main_lay.addWidget(self.scroll_area)

        self.hide()

    @staticmethod
    def _tip(text: str, *widgets):
        for w in widgets:
            if w is not None:
                w.setToolTip(text)

    @classmethod
    def _tip_row(cls, form_lay, field_widget, text: str, *extra_widgets):
        lbl = form_lay.labelForField(field_widget) if form_lay is not None else None
        cls._tip(text, lbl, field_widget, *extra_widgets)

    def _apply_tooltips(self, f_res, f_shadow, f_ao, f_gi, f_fx, f_aa, f_disp, f_pt, f_rtx, f_geom):
        self._tip("Reset all display and rendering settings to their defaults.", self.btn_reset)
        self._tip("Close the Display Settings panel (shortcut: D).", self.btn_close)
        preset_tips = {
            "Draft": "Fast draft preview: lower-resolution / simplified OpenGL effects.",
            "Standard": "Balanced OpenGL Lookdev quality with medium shadow and AO (Ambient Occlusion) settings.",
            "High": "High-quality Lookdev: PCSS (Percentage-Closer Soft Shadows), XeGTAO (Xe Ground-Truth Ambient Occlusion), SSR (Screen-Space Reflections), SSGI (Screen-Space Global Illumination), and TAA (Temporal Anti-Aliasing).",
            "Ultra": "Maximum OpenGL quality with high-resolution shadow maps and refined filtering.",
        }
        for name, btn in getattr(self, "_preset_btns", {}).items():
            self._tip(preset_tips.get(name, name), btn)

        # Render Resolution (RTX)
        self._tip_row(f_res, self.cmb_res_mode, "Source of render resolution: current Viewport size or a Fixed pixel size.")
        self._tip_row(f_res, self._fix_res_row_widget, "Fixed render width and height in pixels (when Target Mode is Fixed).", self.spn_fix_w, self.spn_fix_h)
        self._tip_row(f_res, self.cmb_res_scale, "Internal path-tracer resolution scale (lower = faster preview and higher FPS [Frames Per Second]).")

        # Shadows (OpenGL)
        self._tip_row(f_shadow, self.cmb_shadow_mode, "Shadow filtering mode: Off, PCF (Percentage-Closer Filtering), or PCSS (Percentage-Closer Soft Shadows).")
        self._tip_row(f_shadow, self.cmb_shadow_size, "Shadow Atlas texture resolution in pixels. Higher values produce sharper shadows.")
        self._tip_row(f_shadow, self.sld_shadow_rad, "PCSS (Percentage-Closer Soft Shadows) / PCF (Percentage-Closer Filtering) penumbra softness radius.", self.spn_shadow_rad)
        self._tip_row(f_shadow, self.sld_shadow_bias, "Normal-direction bias to prevent shadow acne (self-shadowing artifacts).", self.spn_shadow_bias)

        # Ambient Occlusion
        self._tip_row(f_ao, self.cmb_ao_mode, "AO (Ambient Occlusion) method: Off, SSAO (Screen-Space Ambient Occlusion), or XeGTAO (Xe Ground-Truth Ambient Occlusion).")
        self._tip("Enable AO (Ambient Occlusion) contact shadowing.", self.chk_ao)
        self._tip("Compute AO (Ambient Occlusion) at half resolution for faster performance.", self.chk_ao_half_res)
        self._tip("Specular Occlusion: attenuates unrealistic specular reflections in occluded crevices and corners.", self.chk_spec_occ)
        self._tip_row(f_ao, self.sld_ao_rad, "World-space sampling radius for AO (Ambient Occlusion) in meters.", self.spn_ao_rad)
        self._tip_row(f_ao, self.sld_ao_int, "Strength / contrast of AO (Ambient Occlusion) darkening.", self.spn_ao_int)
        self._tip_row(f_ao, self.sld_ao_bias, "Self-occlusion bias to reduce AO (Ambient Occlusion) noise on flat surfaces.", self.spn_ao_bias)

        # Lighting & Lumen-lite GI
        self._tip("LTC (Linearly Transformed Cosines) accurate area-light (Rect / Disk) specular shading in OpenGL.", self.chk_ltc_lights)
        self._tip("Hi-Z (Hierarchical-Z) SSR (Screen-Space Reflections): real-time screen-space reflections.", self.chk_ssr)
        self._tip("SSGI (Screen-Space Global Illumination): indirect diffuse bounce lighting in OpenGL.", self.chk_ssgi)
        self._tip("Compute SSGI (Screen-Space Global Illumination) at half resolution for better performance.", self.chk_ssgi_half_res)
        self._tip_row(f_gi, self.sld_ssr_cutoff, "Maximum surface roughness cutoff where SSR (Screen-Space Reflections) remains active.", self.spn_ssr_cutoff)
        self._tip_row(f_gi, self.sld_ssgi_int, "Intensity of indirect SSGI (Screen-Space Global Illumination) bounce lighting.", self.spn_ssgi_int)

        # Materials & Post-FX
        self._tip("Enable screen-space refraction on transmissive / glass materials in OpenGL.", self.chk_refraction)
        self._tip("SSS (Subsurface Scattering): light transport through translucent materials like skin, wax, or marble.", self.chk_ssss)
        self._tip("Enable HDR (High Dynamic Range) Bloom post-processing.", self.chk_bloom)
        self._tip_row(f_fx, self.sld_bloom_int, "Strength of the HDR (High Dynamic Range) Bloom glow.", self.spn_bloom_int)
        self._tip_row(f_fx, self.sld_bloom_thresh, "Luminance threshold above which HDR (High Dynamic Range) Bloom is triggered.", self.spn_bloom_thresh)

        # Anti-Aliasing
        self._tip("Enable AA (Anti-Aliasing) edge smoothing.", self.chk_aa)
        self._tip_row(f_aa, self.cmb_aa_mode, "AA (Anti-Aliasing) mode: Off, MSAA (Multisample Anti-Aliasing) + FXAA (Fast Approximate Anti-Aliasing), or TAA (Temporal Anti-Aliasing).")
        self._tip_row(f_aa, self.cmb_msaa, "Hardware MSAA (Multisample Anti-Aliasing) sample count (used in MSAA + FXAA mode).")
        self._tip_row(f_aa, self.sld_aa_sub, "FXAA (Fast Approximate Anti-Aliasing) subpixel smoothing strength.", self.spn_aa_sub)
        self._tip_row(f_aa, self.sld_aa_thr, "FXAA (Fast Approximate Anti-Aliasing) edge-detection contrast threshold.", self.spn_aa_thr)
        self._tip_row(f_aa, self.sld_taa_sharp, "TAA (Temporal Anti-Aliasing) post-resolve CAS (Contrast Adaptive Sharpening) strength.", self.spn_taa_sharp)

        # Display & Exposure
        self._tip_row(f_disp, self.sld_exposure, "Camera exposure compensation in EV (Exposure Value) stops.", self.spn_exposure)

        # Path Tracer Sampling (RTX)
        self._tip_row(f_pt, self.sld_pt_samples, "Maximum SPP (Samples Per Pixel) for progressive RTX (Ray Tracing) rendering.", self.spn_pt_samples)
        self._tip_row(f_pt, self.sld_pt_bounces, "Maximum GI (Global Illumination) light bounce depth.", self.spn_pt_bounces)
        self._tip_row(f_pt, self.sld_pt_scale, "Temporary resolution scale while orbiting/panning the camera.", self.spn_pt_scale)
        self._tip("Adaptive Sampling: stops tracing pixels once their variance falls below the noise threshold.", self.chk_adaptive)
        self._tip_row(f_pt, self.sld_adaptive_thr, "Convergence noise threshold for Adaptive Sampling (lower = cleaner image).", self.spn_adaptive_thr)
        self._tip_row(f_pt, self.spn_adaptive_min, "Minimum SPP (Samples Per Pixel) before Adaptive Sampling can stop a pixel.")

        # RTX Denoiser & Resampling
        self._tip("ReSTIR (Reservoir-based SpatioTemporal Importance Resampling) DI/GI (Direct/Global Illumination): accelerates convergence in complex lighting.", self.chk_rtx_restir)
        self._tip_row(f_rtx, self.lbl_rtx_backend, "Active ray-tracing execution backend (OptiX Hardware RT [Ray Tracing] or GLSL Compute).")
        self._tip("Enable AI / SVGF (Spatiotemporal Variance-Guided Filtering) denoiser in RTX (Ray Tracing) mode.", self.chk_rtx_denoise)
        self._tip_row(f_rtx, self.cmb_rtx_denoise_mode, "Denoiser strategy: Auto (SVGF [Spatiotemporal Variance-Guided Filtering] interactive + OIDN [Open Image Denoise] final), OIDN only, SVGF only, or Off.")
        self._tip_row(f_rtx, self.lbl_rtx_denoise_status, "Intel OIDN (Open Image Denoise) device status (CUDA [Compute Unified Device Architecture] GPU or CPU).")
        self._tip_row(f_rtx, self.sld_rtx_spf, "SPF (Samples Per Frame) traced per progressive accumulation step.", self.spn_rtx_spf)

        # Geometry & Camera
        self._tip_row(f_geom, self.cmb_subdiv, "Catmull-Clark / Loop subdivision level (Level 0 default in OpenGL; Auto = 0 in OpenGL / 2 in RTX).")
        self._tip("Enable MaterialX / USD (Universal Scene Description) displacement-map geometry offset.", self.chk_disp)
        self._tip_row(f_geom, self.sld_disp_scale, "Multiplier for displacement-map height / offset.", self.spn_disp_scale)
        self._tip("Adaptive automatic subdivision on meshes with displacement maps.", self.chk_adaptive_disp)
        self._tip("Automatically decimate high-poly (>25k tri) meshes in OpenGL when scene exceeds poly budget.", self.chk_auto_lod)
        self._tip_row(f_geom, self.cmb_gate_fit, "Camera Film Gate fitting mode relative to the viewport aspect ratio.")
        self._tip("Display the camera Film Gate overlay frame in the viewport.", self.chk_filmgate)

    def _make_slider_spin(self, parent, min_v, max_v, step, decimals, slot):
        sld = QSlider(Qt.Horizontal, parent)
        scale = int(round(1.0 / step)) if step < 1.0 else 1
        sld.setRange(int(round(min_v * scale)), int(round(max_v * scale)))

        spn = _FlexDoubleSpinBox(parent)
        spn.setRange(min_v, max_v)
        spn.setSingleStep(step)
        spn.setDecimals(decimals)
        spn.setFixedWidth(82)

        def on_sld(val):
            spn.blockSignals(True)
            spn.setValue(val / scale)
            spn.blockSignals(False)
            slot()

        def on_spn(val):
            sld.blockSignals(True)
            sld.setValue(int(round(val * scale)))
            sld.blockSignals(False)
            slot()

        sld.valueChanged.connect(on_sld)
        spn.valueChanged.connect(on_spn)
        sld._scale = scale
        return sld, spn

    @staticmethod
    def _pair_widget(parent, sld, spn):
        w = QWidget(parent)
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(sld, 1)
        lay.addWidget(spn)
        return w

    @staticmethod
    def _set_pair(sld, spn, val):
        scale = getattr(sld, "_scale", 1)
        sld.blockSignals(True)
        spn.blockSignals(True)
        spn.setValue(float(val))
        sld.setValue(int(round(float(val) * scale)))
        sld.blockSignals(False)
        spn.blockSignals(False)

    def _update_conditional_rows(self):
        ren = self.vp.renderer
        is_draft = (str(getattr(ren, "quality_preset", "High")) == "Draft")

        self.grp_gi.setEnabled(not is_draft)
        self.grp_gi.setTitle("Lighting & Lumen-lite GI (Lookdev only)" if is_draft else "Lighting & Lumen-lite GI")
        self.grp_mat_fx.setEnabled(not is_draft)
        self.grp_mat_fx.setTitle("Materials & Post-FX (Lookdev only)" if is_draft else "Materials & Post-FX")

        sh_on = str(getattr(ren, "shadow_mode", "PCSS")) != "Off" and bool(getattr(ren, "enable_shadows", True))
        for w in (self._lbl_shadow_size, self.cmb_shadow_size, self._lbl_shadow_rad, self._row_shadow_rad, self._lbl_shadow_bias, self._row_shadow_bias):
            if w is not None:
                w.setVisible(sh_on)

        ao_mode = str(getattr(ren, "ao_mode", "XeGTAO")) if bool(getattr(ren, "enable_ao", True)) else "Off"
        ao_on = (ao_mode != "Off")
        self._ao_gtao_row.setVisible(ao_mode == "XeGTAO" and not is_draft)
        for w in (self._lbl_ao_rad, self._row_ao_rad, self._lbl_ao_int, self._row_ao_int, self._lbl_ao_bias, self._row_ao_bias):
            if w is not None:
                w.setVisible(ao_on)

        ssr_on = bool(getattr(ren, "enable_ssr", True))
        ssgi_on = bool(getattr(ren, "enable_ssgi", True))
        for w in (self._lbl_ssr_cutoff, self._row_ssr_cutoff):
            if w is not None:
                w.setVisible(ssr_on)
        for w in (self._lbl_ssgi_int, self._row_ssgi_int):
            if w is not None:
                w.setVisible(ssgi_on)

        bloom_on = bool(getattr(ren, "enable_bloom", True))
        for w in (self._lbl_bloom_int, self._row_bloom_int, self._lbl_bloom_thresh, self._row_bloom_thresh):
            if w is not None:
                w.setVisible(bloom_on)

        aa_mode = str(getattr(ren, "aa_mode", "TAA")) if bool(getattr(ren, "enable_aa", True)) else "Off"
        is_msaa_fxaa = (aa_mode == "MSAA + FXAA")
        is_taa = (aa_mode == "TAA") and (not is_draft)
        # Deferred Lookdev uses 1x native G-Buffer (only FXAA runs, MSAA is Draft/non-shaded only)
        for w in (self._lbl_msaa, self.cmb_msaa):
            if w is not None:
                w.setVisible(is_msaa_fxaa and is_draft)
        for w in (self._lbl_aa_sub, self._row_aa_sub, self._lbl_aa_thr, self._row_aa_thr):
            if w is not None:
                w.setVisible(is_msaa_fxaa)
        for w in (self._lbl_taa_sharp, self._row_taa_sharp):
            if w is not None:
                w.setVisible(is_taa)

    def _sync_lighting_menu(self):
        if hasattr(self.vp, "_sync_lighting_menu"):
            self.vp._sync_lighting_menu()
        elif hasattr(self.vp, "_sync_lighting_toggle_check"):
            r = self.vp.renderer
            self.vp._sync_lighting_toggle_check("Shadows", bool(r.enable_shadows))
            self.vp._sync_lighting_toggle_check("Ambient Occlusion", bool(r.enable_ao))
            self.vp._sync_lighting_toggle_check("SSR Reflections", bool(getattr(r, "enable_ssr", True)))
            self.vp._sync_lighting_toggle_check("SSGI Indirect", bool(getattr(r, "enable_ssgi", True)))
            self.vp._sync_lighting_toggle_check("HDR Bloom", bool(getattr(r, "enable_bloom", False)))
            self.vp._sync_lighting_toggle_check("Diffuse", bool(getattr(r, "enable_diffuse", True)))
            self.vp._sync_lighting_toggle_check("Specular", bool(getattr(r, "enable_specular", True)))
            self.vp._sync_lighting_toggle_check("Anti-Aliasing", bool(r.enable_aa))

    def _mark_custom_preset(self):
        self.vp.renderer.quality_preset = "Custom"
        self.lbl_preset_custom.setText("(Custom)")

    def _fit_to_viewport(self):
        vp_w = max(340, self.vp.width())
        vp_h = max(320, self.vp.height())
        max_h = max(240, vp_h - 60)
        self._scroll_content.adjustSize()
        self.layout().activate()
        ideal_h = self._scroll_content.sizeHint().height() + (92 if not self.preset_bar.isHidden() else 54)
        self.resize(408, min(max_h, max(240, ideal_h)))
        x = min(max(8, self.x()), max(8, vp_w - self.width() - 12))
        y = min(max(36, self.y()), max(36, vp_h - self.height() - 12))
        self.move(x, y)

    def show_panel(self):
        self.show()
        self.sync_from_renderer()
        self._fit_to_viewport()
        self.move(max(12, self.vp.width() - self.width() - 14), 46)
        self.raise_()

    def sync_from_renderer(self):
        self._syncing = True
        r = self.vp.renderer
        pt = getattr(self.vp, "pathtracer", None)
        is_rtx = (getattr(self.vp, "render_engine", "OpenGL") == "RTX")

        self.preset_bar.setVisible(not is_rtx)
        for grp in (self.grp_shadow, self.grp_ao, self.grp_gi, self.grp_mat_fx, self.grp_aa):
            grp.setVisible(not is_rtx)
        self.grp_display.setVisible(True)
        self.grp_render_res.setVisible(is_rtx)
        self.grp_pt.setVisible(is_rtx)
        self.grp_rtx.setVisible(is_rtx)
        self.grp_geom.setVisible(True)

        # Quality Preset indicator
        qp = str(getattr(r, "quality_preset", "High"))
        if qp in self._preset_buttons:
            self._preset_buttons[qp].setChecked(True)
            self.lbl_preset_custom.setText("")
        else:
            self._preset_group.setExclusive(False)
            for b in self._preset_buttons.values():
                b.setChecked(False)
            self._preset_group.setExclusive(True)
            self.lbl_preset_custom.setText("(Custom)")

        # Shadows
        sh_mode = str(getattr(r, "shadow_mode", "PCSS")) if r.enable_shadows else "Off"
        idx = self.cmb_shadow_mode.findData(sh_mode)
        if idx >= 0:
            self.cmb_shadow_mode.setCurrentIndex(idx)
        idx = self.cmb_shadow_size.findData(int(r.shadow_map_size))
        if idx >= 0:
            self.cmb_shadow_size.setCurrentIndex(idx)
        self._set_pair(self.sld_shadow_rad, self.spn_shadow_rad, r.shadow_pcf_radius)
        self._set_pair(self.sld_shadow_bias, self.spn_shadow_bias, r.shadow_normal_bias)

        # AO
        ao_mode = str(getattr(r, "ao_mode", "XeGTAO")) if r.enable_ao else "Off"
        self.chk_ao.setChecked(bool(r.enable_ao and ao_mode != "Off"))
        idx = self.cmb_ao_mode.findData(ao_mode)
        if idx >= 0:
            self.cmb_ao_mode.setCurrentIndex(idx)
        self.chk_ao_half_res.setChecked(bool(getattr(r, "ao_half_res", False)))
        self.chk_spec_occ.setChecked(bool(getattr(r, "enable_specular_occlusion", True)))
        self._set_pair(self.sld_ao_rad, self.spn_ao_rad, r.ao_radius)
        self._set_pair(self.sld_ao_int, self.spn_ao_int, r.ao_intensity)
        self._set_pair(self.sld_ao_bias, self.spn_ao_bias, r.ao_bias)

        # Lighting & Lumen-lite GI
        self.chk_ltc_lights.setChecked(bool(getattr(r, "enable_ltc_lights", True)))
        self.chk_ssr.setChecked(bool(getattr(r, "enable_ssr", True)))
        self.chk_ssgi.setChecked(bool(getattr(r, "enable_ssgi", True)))
        self.chk_ssgi_half_res.setChecked(bool(getattr(r, "ssgi_half_res", True)))
        self._set_pair(self.sld_ssr_cutoff, self.spn_ssr_cutoff, getattr(r, "ssr_roughness_cutoff", 0.65))
        self._set_pair(self.sld_ssgi_int, self.spn_ssgi_int, getattr(r, "ssgi_intensity", 1.0))

        # Materials & Post-FX
        self.chk_refraction.setChecked(bool(getattr(r, "enable_refraction", True)))
        self.chk_ssss.setChecked(bool(getattr(r, "enable_ssss", True)))
        self.chk_bloom.setChecked(bool(getattr(r, "enable_bloom", True)))
        self._set_pair(self.sld_bloom_int, self.spn_bloom_int, getattr(r, "bloom_intensity", 0.12))
        self._set_pair(self.sld_bloom_thresh, self.spn_bloom_thresh, getattr(r, "bloom_threshold", 1.0))

        # Anti-Aliasing
        aa_mode = str(getattr(r, "aa_mode", "TAA")) if r.enable_aa else "Off"
        self.chk_aa.setChecked(bool(r.enable_aa and aa_mode != "Off"))
        idx = self.cmb_aa_mode.findData(aa_mode)
        if idx >= 0:
            self.cmb_aa_mode.setCurrentIndex(idx)
        idx = self.cmb_msaa.findData(int(getattr(r, "aa_msaa_samples", 4)))
        if idx >= 0:
            self.cmb_msaa.setCurrentIndex(idx)
        self._set_pair(self.sld_aa_sub, self.spn_aa_sub, r.aa_subpixel)
        self._set_pair(self.sld_aa_thr, self.spn_aa_thr, r.aa_edge_threshold)
        self._set_pair(self.sld_taa_sharp, self.spn_taa_sharp, getattr(r, "taa_sharpness", 0.25))

        # Shared Display & Exposure
        self._set_pair(self.sld_exposure, self.spn_exposure, getattr(r, "exposure", 0.0))

        # RTX groups
        if pt is not None:
            res_mode = str(getattr(pt, "render_resolution_mode", "viewport") or "viewport")
            idx = self.cmb_res_mode.findData(res_mode)
            if idx >= 0:
                self.cmb_res_mode.setCurrentIndex(idx)
            self.spn_fix_w.setValue(int(getattr(pt, "fixed_width", 1920) or 1920))
            self.spn_fix_h.setValue(int(getattr(pt, "fixed_height", 1080) or 1080))
            res_scale = float(getattr(pt, "render_res_scale", 1.0) or 1.0)
            best_idx = 0
            best_diff = 999.0
            for i in range(self.cmb_res_scale.count()):
                diff = abs(float(self.cmb_res_scale.itemData(i)) - res_scale)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = i
            self.cmb_res_scale.setCurrentIndex(best_idx)
            has_cam = bool(getattr(self.vp.camera, "active_camera_path", None))
            self.lbl_res_cam_note.setVisible(has_cam)
            show_fix = (res_mode == "fixed") and not has_cam
            self._fix_res_row_widget.setVisible(show_fix)
            if self._fix_res_label is not None:
                self._fix_res_label.setVisible(show_fix)
            self.cmb_res_mode.setEnabled(not has_cam)

            self._set_pair(self.sld_pt_samples, self.spn_pt_samples, float(getattr(pt, "max_samples", 128)))
            self._set_pair(self.sld_pt_bounces, self.spn_pt_bounces, float(getattr(pt, "max_bounces", 3)))
            self._set_pair(self.sld_pt_scale, self.spn_pt_scale, float(getattr(pt, "interactive_scale", 0.5)))
            self.chk_adaptive.setChecked(bool(getattr(pt, "adaptive_sampling", True)))
            self._set_pair(self.sld_adaptive_thr, self.spn_adaptive_thr, float(getattr(pt, "adaptive_threshold", 0.015)))
            self.spn_adaptive_min.setValue(int(getattr(pt, "adaptive_min_samples", 24) or 24))

            self.chk_rtx_restir.setChecked(bool(getattr(pt, "rtx_enable_restir", True)))
            self.lbl_rtx_backend.setText("OptiX Hardware RT" if bool(getattr(pt, "_optix_active", False)) else "GLSL Compute")
            self.chk_rtx_denoise.setChecked(bool(getattr(pt, "rtx_enable_denoiser", True)))
            d_mode = str(getattr(pt, "rtx_denoiser_mode", "auto") or "auto").lower()
            idx = self.cmb_rtx_denoise_mode.findData(d_mode)
            if idx >= 0:
                self.cmb_rtx_denoise_mode.setCurrentIndex(idx)
            self.lbl_rtx_denoise_status.setText(self._format_oidn_status(pt))
            self._set_pair(self.sld_rtx_spf, self.spn_rtx_spf, float(getattr(pt, "rtx_samples_per_frame", 1)))
            res_mode = str(getattr(self.vp, "vram_residency_mode", "exclusive") or "exclusive").lower()
            r_idx = self.cmb_vram_residency.findData(res_mode)
            if r_idx >= 0:
                self.cmb_vram_residency.setCurrentIndex(r_idx)

        # Geometry & Camera
        idx = self.cmb_subdiv.findData(int(getattr(r, "subdiv_level", 0)))
        if idx >= 0:
            self.cmb_subdiv.setCurrentIndex(idx)
        self.chk_disp.setChecked(bool(getattr(r, "enable_displacement", True)))
        self._set_pair(self.sld_disp_scale, self.spn_disp_scale, float(getattr(r, "displacement_scale", 1.0)))
        self.chk_adaptive_disp.setChecked(bool(getattr(r, "adaptive_displacement", True)))
        self.chk_auto_lod.setChecked(bool(getattr(r, "auto_lod_enabled", True)))
        self.chk_screen_cull.setChecked(bool(getattr(r, "enable_screen_size_culling", True)))
        fast_mode = str(getattr(r, "interactive_fast_mode", "Auto") or "Auto")
        if not bool(getattr(r, "enable_interactive_fast", True)):
            fast_mode = "Off"
        f_idx = self.cmb_interactive_fast.findData(fast_mode)
        if f_idx >= 0:
            self.cmb_interactive_fast.setCurrentIndex(f_idx)
        idx = self.cmb_gate_fit.findData(str(getattr(self.vp.camera, "gate_fit", "best") or "best"))
        if idx >= 0:
            self.cmb_gate_fit.setCurrentIndex(idx)
        self.chk_filmgate.setChecked(bool(getattr(self.vp, "show_camera_mask", getattr(self.vp, "show_camera_filmgate", True))))

        self._update_conditional_rows()
        self._syncing = False
        if not self.isHidden():
            self._fit_to_viewport()

    def _on_preset_clicked(self, name: str):
        if self._syncing:
            return
        self.vp.renderer.apply_quality_preset(name)
        self.sync_from_renderer()
        self._sync_lighting_menu()
        self.vp.update()

    def _on_shadow_mode_changed(self):
        if self._syncing:
            return
        mode = str(self.cmb_shadow_mode.currentData() or "Off")
        r = self.vp.renderer
        r.shadow_mode = mode
        if mode != "Off":
            r._last_shadow_mode = mode
        r.enable_shadows = (mode != "Off")
        self._mark_custom_preset()
        self._update_conditional_rows()
        self._sync_lighting_menu()
        if not self.isHidden():
            self._fit_to_viewport()
        self.vp.update()

    def _on_shadow_size_changed(self):
        if self._syncing:
            return
        sz = self.cmb_shadow_size.currentData()
        if sz:
            self.vp.renderer.shadow_map_size = int(sz)
            self._mark_custom_preset()
            self.vp.update()

    def _on_shadow_params(self):
        if self._syncing:
            return
        self.vp.renderer.shadow_pcf_radius = float(self.spn_shadow_rad.value())
        self.vp.renderer.shadow_normal_bias = float(self.spn_shadow_bias.value())
        self._mark_custom_preset()
        self.vp.update()

    def _on_ao_toggled(self, checked: bool):
        if self._syncing:
            return
        r = self.vp.renderer
        r.enable_ao = bool(checked)
        r.ao_mode = "XeGTAO" if checked and str(getattr(r, "ao_mode", "Off")) == "Off" else (r.ao_mode if checked else "Off")
        self._mark_custom_preset()
        self.sync_from_renderer()
        self._sync_lighting_menu()
        self.vp.update()

    def _on_ao_mode_changed(self):
        if self._syncing:
            return
        mode = str(self.cmb_ao_mode.currentData() or "Off")
        r = self.vp.renderer
        r.ao_mode = mode
        if mode != "Off":
            r._last_ao_mode = mode
        r.enable_ao = (mode != "Off")
        self._mark_custom_preset()
        self._update_conditional_rows()
        self._sync_lighting_menu()
        if not self.isHidden():
            self._fit_to_viewport()
        self.vp.update()

    def _on_ao_params(self):
        if self._syncing:
            return
        r = self.vp.renderer
        r.ao_half_res = bool(self.chk_ao_half_res.isChecked())
        r.enable_specular_occlusion = bool(self.chk_spec_occ.isChecked())
        r.ao_radius = float(self.spn_ao_rad.value())
        r.ao_intensity = float(self.spn_ao_int.value())
        r.ao_bias = float(self.spn_ao_bias.value())
        self._mark_custom_preset()
        self.vp.update()

    def _on_gi_changed(self):
        if self._syncing:
            return
        r = self.vp.renderer
        r.enable_ltc_lights = bool(self.chk_ltc_lights.isChecked())
        r.enable_ssr = bool(self.chk_ssr.isChecked())
        r.enable_ssgi = bool(self.chk_ssgi.isChecked())
        r.ssgi_half_res = bool(self.chk_ssgi_half_res.isChecked())
        r.ssr_roughness_cutoff = float(self.spn_ssr_cutoff.value())
        r.ssgi_intensity = float(self.spn_ssgi_int.value())
        self._mark_custom_preset()
        self._update_conditional_rows()
        self._sync_lighting_menu()
        if not self.isHidden():
            self._fit_to_viewport()
        self.vp.update()

    def _on_mat_fx_changed(self):
        if self._syncing:
            return
        r = self.vp.renderer
        r.enable_refraction = bool(self.chk_refraction.isChecked())
        r.enable_ssss = bool(self.chk_ssss.isChecked())
        r.enable_bloom = bool(self.chk_bloom.isChecked())
        r.bloom_intensity = float(self.spn_bloom_int.value())
        r.bloom_threshold = float(self.spn_bloom_thresh.value())
        self._mark_custom_preset()
        self._update_conditional_rows()
        self._sync_lighting_menu()
        if not self.isHidden():
            self._fit_to_viewport()
        self.vp.update()

    def _on_aa_toggled(self, checked: bool):
        if self._syncing:
            return
        r = self.vp.renderer
        r.enable_aa = bool(checked)
        if checked and str(getattr(r, "aa_mode", "Off")) == "Off":
            r.aa_mode = "TAA"
        elif not checked:
            r.aa_mode = "Off"
        r.reset_taa_history()
        self._mark_custom_preset()
        self.sync_from_renderer()
        self._sync_lighting_menu()
        if bool(getattr(r, "enable_aa", True)) and str(getattr(r, "aa_mode", "Off")) == "TAA" and hasattr(self.vp, "_start_gl_convergence_burst"):
            self.vp._start_gl_convergence_burst(7)
        else:
            self.vp.update()

    def _on_aa_mode_changed(self):
        if self._syncing:
            return
        mode = str(self.cmb_aa_mode.currentData() or "Off")
        r = self.vp.renderer
        r.aa_mode = mode
        if mode != "Off":
            r._last_aa_mode = mode
        r.enable_aa = (mode != "Off")
        r.reset_taa_history()
        self._mark_custom_preset()
        self._update_conditional_rows()
        self._sync_lighting_menu()
        if not self.isHidden():
            self._fit_to_viewport()
        if bool(getattr(r, "enable_aa", True)) and mode == "TAA" and hasattr(self.vp, "_start_gl_convergence_burst"):
            self.vp._start_gl_convergence_burst(7)
        else:
            self.vp.update()

    def _on_msaa_changed(self):
        if self._syncing:
            return
        smp = self.cmb_msaa.currentData()
        if smp is not None:
            self.vp.renderer.aa_msaa_samples = int(smp)
            self._mark_custom_preset()
            self.vp.update()

    def _on_aa_params(self):
        if self._syncing:
            return
        r = self.vp.renderer
        r.aa_subpixel = float(self.spn_aa_sub.value())
        r.aa_edge_threshold = float(self.spn_aa_thr.value())
        r.taa_sharpness = float(self.spn_taa_sharp.value())
        self._mark_custom_preset()
        self.vp.update()

    def _on_exposure_changed(self):
        if self._syncing:
            return
        self.vp.renderer.exposure = float(self.spn_exposure.value())
        self.vp.update()

    def _on_pt_samples_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.max_samples = max(1, int(round(self.spn_pt_samples.value())))
            pt.is_converged = False
            self.vp.update()

    def _on_pt_bounces_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.max_bounces = max(1, min(8, int(round(self.spn_pt_bounces.value()))))
            pt.reset_accumulation()
            self.vp.update()

    def _on_pt_scale_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.interactive_scale = max(0.2, min(1.0, float(self.spn_pt_scale.value())))
            self.vp.update()

    def _on_adaptive_toggled(self, checked: bool):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.adaptive_sampling = bool(checked)
            pt.is_converged = False
            self.vp.update()

    def _on_adaptive_thr_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.adaptive_threshold = max(0.001, float(self.spn_adaptive_thr.value()))
            pt.is_converged = False
            self.vp.update()

    def _on_adaptive_min_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.adaptive_min_samples = max(4, int(self.spn_adaptive_min.value()))
            pt.is_converged = False
            self.vp.update()

    @staticmethod
    def _format_oidn_status(pt) -> str:
        dn = getattr(pt, "oidn_denoiser", None)
        if dn is None:
            return "OIDN: Unavailable"
        try:
            dn._ensure_device()
        except Exception as _exc:
            _LOGGER.debug("OIDN _ensure_device probe failed: %s", _exc)
        if bool(getattr(dn, "is_available", False)):
            return f"OIDN: Ready ({getattr(dn, 'backend_label', 'CPU/CUDA')})"
        label = str(getattr(dn, "backend_label", "") or "").strip()
        return label if label.startswith("OIDN") else f"OIDN: {label or 'Unavailable'}"

    def _on_rtx_restir_toggled(self, checked: bool):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.rtx_enable_restir = bool(checked)
            pt.reset_accumulation()
            self.vp.update()

    def _on_vram_residency_changed(self):
        if self._syncing:
            return
        mode = str(self.cmb_vram_residency.currentData() or "exclusive").lower()
        if mode not in ("exclusive", "keep_both"):
            mode = "exclusive"
        self.vp.vram_residency_mode = mode
        try:
            from usd_composer.core.preferences import PreferencesManager
            from usd_composer.renderer.textures import TextureManager
            PreferencesManager.get_instance().set("viewport.vram_residency_mode", mode, save_now=True)
            TextureManager.VRAM_RESIDENCY_MODE = mode
        except Exception as _exc:
            _LOGGER.debug("Persisting vram_residency_mode failed: %s", _exc)

    def _on_rtx_denoise_toggled(self, checked: bool):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.rtx_enable_denoiser = bool(checked)
            if checked and str(getattr(pt, "rtx_denoiser_mode", "auto") or "auto").lower() == "off":
                pt.rtx_denoiser_mode = "auto"
                self.cmb_rtx_denoise_mode.blockSignals(True)
                idx = self.cmb_rtx_denoise_mode.findData("auto")
                if idx >= 0:
                    self.cmb_rtx_denoise_mode.setCurrentIndex(idx)
                self.cmb_rtx_denoise_mode.blockSignals(False)
            if hasattr(self.vp, "_update_hud"):
                self.vp._update_hud()
            self.vp.update()

    def _on_rtx_denoise_mode_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            mode = self.cmb_rtx_denoise_mode.currentData()
            if mode:
                mode_str = str(mode).lower()
                pt.rtx_denoiser_mode = mode_str
                pt.rtx_enable_denoiser = (mode_str != "off")
                self.chk_rtx_denoise.blockSignals(True)
                self.chk_rtx_denoise.setChecked(pt.rtx_enable_denoiser)
                self.chk_rtx_denoise.blockSignals(False)
                if hasattr(self.vp, "_update_hud"):
                    self.vp._update_hud()
                self.vp.update()

    def _on_rtx_spf_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.rtx_samples_per_frame = max(1, min(16, int(round(self.spn_rtx_spf.value()))))
            self.vp.update()

    def _on_res_mode_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            mode = str(self.cmb_res_mode.currentData() or "viewport")
            pt.render_resolution_mode = mode
            has_cam = bool(getattr(self.vp.camera, "active_camera_path", None))
            show_fix = (mode == "fixed") and not has_cam
            self._fix_res_row_widget.setVisible(show_fix)
            if self._fix_res_label is not None:
                self._fix_res_label.setVisible(show_fix)
            if not self.isHidden():
                self._fit_to_viewport()
            pt.reset_accumulation()
            self.vp.update()

    def _on_fix_res_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.fixed_width = int(self.spn_fix_w.value())
            pt.fixed_height = int(self.spn_fix_h.value())
            pt.reset_accumulation()
            self.vp.update()

    def _on_res_scale_changed(self):
        if self._syncing:
            return
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            sc = self.cmb_res_scale.currentData()
            if sc is not None:
                pt.render_res_scale = float(sc)
                pt.reset_accumulation()
                self.vp.update()

    def _on_subdiv_changed(self):
        if self._syncing:
            return
        lv = self.cmb_subdiv.currentData()
        if lv is not None:
            self.vp.renderer.subdiv_level = int(lv)
            self._rebuild_geometry()

    def _on_disp_toggled(self, checked: bool):
        if self._syncing:
            return
        self.vp.renderer.enable_displacement = bool(checked)
        self._rebuild_geometry()

    def _on_disp_scale_changed(self):
        if self._syncing:
            return
        self.vp.renderer.displacement_scale = float(self.spn_disp_scale.value())
        self._rebuild_geometry()

    def _on_adaptive_disp_toggled(self, checked: bool):
        if self._syncing:
            return
        self.vp.renderer.adaptive_displacement = bool(checked)
        self._rebuild_geometry()

    def _on_auto_lod_toggled(self, checked: bool):
        if self._syncing:
            return
        val = bool(checked)
        self.vp.renderer.auto_lod_enabled = val
        try:
            from usd_composer.core.preferences import PreferencesManager
            PreferencesManager.get_instance().set("viewport.auto_lod_enabled", val, save_now=True)
        except Exception as _exc:
            _LOGGER.debug("Persisting auto_lod_enabled failed: %s", _exc)
        if hasattr(self.vp.renderer, "mesh_cache") and isinstance(self.vp.renderer.mesh_cache, dict):
            self.vp.renderer.mesh_cache.clear()
        self._rebuild_geometry()

    def _on_screen_cull_toggled(self, checked: bool):
        if self._syncing:
            return
        val = bool(checked)
        self.vp.renderer.enable_screen_size_culling = val
        self.vp.renderer._last_visible_cache = None
        try:
            from usd_composer.core.preferences import PreferencesManager
            PreferencesManager.get_instance().set("viewport.enable_screen_size_culling", val, save_now=True)
        except Exception as _exc:
            _LOGGER.debug("Persisting enable_screen_size_culling failed: %s", _exc)
        self.vp.update()

    def _on_interactive_fast_mode_changed(self):
        if self._syncing:
            return
        mode = str(self.cmb_interactive_fast.currentData() or "Auto")
        r = self.vp.renderer
        r.interactive_fast_mode = mode
        r.enable_interactive_fast = (mode != "Off")
        r._auto_fast_latched = None
        r._last_visible_cache = None
        try:
            from usd_composer.core.preferences import PreferencesManager
            _prefs = PreferencesManager.get_instance()
            _prefs.set("viewport.interactive_fast_mode", mode, save_now=False)
            _prefs.set("viewport.enable_interactive_fast", (mode != "Off"), save_now=True)
        except Exception as _exc:
            _LOGGER.debug("Persisting interactive_fast_mode failed: %s", _exc)
        self.vp.update()

    def _on_gate_fit_changed(self):
        if self._syncing:
            return
        key = self.cmb_gate_fit.currentData()
        if key:
            self.vp.camera.gate_fit = str(key)
            pt = getattr(self.vp, "pathtracer", None)
            if pt is not None and getattr(self.vp, "render_engine", "OpenGL") == "RTX":
                pt.reset_accumulation()
            self.vp.update()

    def _on_filmgate_toggled(self, checked: bool):
        if self._syncing:
            return
        self.vp.show_camera_mask = bool(checked)
        if hasattr(self.vp, "_sync_show_menu"):
            self.vp._sync_show_menu()
        self.vp.update()

    def _rebuild_geometry(self):
        r = self.vp.renderer
        st = getattr(self.vp, "stage", None)
        if st is not None:
            made_current = False
            try:
                ctx = self.vp.context() if hasattr(self.vp, "context") else None
                if ctx is not None and ctx.isValid():
                    self.vp.makeCurrent()
                    made_current = True
            except Exception:
                made_current = False
            try:
                r.rebuild_from_stage(st, getattr(self.vp, "current_time", 0.0))
            finally:
                if made_current:
                    try:
                        self.vp.doneCurrent()
                    except Exception as _exc:
                        _LOGGER.debug("DisplayPanel doneCurrent failed: %s", _exc)
        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.mark_scene_dirty()
        if hasattr(self.vp, "_update_hud"):
            self.vp._update_hud()
        self.vp.update()

    def _reset_defaults(self):
        r = self.vp.renderer
        r.apply_quality_preset("High")
        r.shadow_pcf_radius = 8.0
        r.shadow_normal_bias = 3.0
        r.ao_radius = float(getattr(type(r), "DEFAULT_AO_RADIUS", 0.35))
        r.ao_intensity = float(getattr(type(r), "DEFAULT_AO_INTENSITY", 1.0))
        r.ao_bias = float(getattr(type(r), "DEFAULT_AO_BIAS", 0.03))
        r.ssr_roughness_cutoff = 0.65
        r.ssgi_intensity = 1.0
        r.bloom_intensity = 0.12
        r.bloom_threshold = 1.0
        r.aa_subpixel = 0.75
        r.aa_edge_threshold = 0.0625
        r.taa_sharpness = 0.25
        r.exposure = 0.0

        geom_dirty = (
            r.subdiv_level != 0
            or not r.enable_displacement
            or abs(r.displacement_scale - 1.0) > 1e-4
            or not r.adaptive_displacement
            or not r.auto_lod_enabled
        )
        r.subdiv_level = 0
        r.enable_displacement = True
        r.displacement_scale = 1.0
        r.adaptive_displacement = True
        r.auto_lod_enabled = True
        r.enable_screen_size_culling = True
        r.interactive_fast_mode = "Auto"
        r.enable_interactive_fast = True
        r._auto_fast_latched = None
        r._last_visible_cache = None
        try:
            from usd_composer.core.preferences import PreferencesManager
            _prefs = PreferencesManager.get_instance()
            _prefs.set("viewport.auto_lod_enabled", True, save_now=False)
            _prefs.set("viewport.enable_screen_size_culling", True, save_now=False)
            _prefs.set("viewport.interactive_fast_mode", "Auto", save_now=False)
            _prefs.set("viewport.enable_interactive_fast", True, save_now=True)
        except Exception as _exc:
            _LOGGER.debug("Resetting display prefs failed: %s", _exc)

        pt = getattr(self.vp, "pathtracer", None)
        if pt is not None:
            pt.max_samples = 128
            pt.max_bounces = 3
            pt.interactive_scale = 0.5
            pt.adaptive_sampling = True
            pt.adaptive_threshold = 0.015
            pt.adaptive_min_samples = 24
            pt.rtx_enable_restir = True
            pt.rtx_enable_denoiser = True
            pt.rtx_denoiser_mode = "auto"
            pt.rtx_samples_per_frame = 1
            pt.render_resolution_mode = "viewport"
            pt.fixed_width = 1920
            pt.fixed_height = 1080
            pt.render_res_scale = 1.0
            pt.reset_accumulation()

        self.vp.camera.gate_fit = "best"
        self.vp.show_camera_filmgate = True
        if hasattr(self.vp, "sync_ui_from_renderer"):
            self.vp.sync_ui_from_renderer()
        else:
            self.sync_from_renderer()
            self._sync_lighting_menu()
        if geom_dirty:
            self._rebuild_geometry()
        else:
            self.vp.update()
