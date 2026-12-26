"""
Application Preferences Dialog for USD Composer (Edit -> Preferences...).
Provides tabs for General, Viewport & Performance (including Low-Spec & Path Tracer/RTX settings),
and USD & Schema Plugin directories.
"""

from __future__ import annotations
import os
from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
from usd_composer.schemas import ensure_plugins_registered


class PreferencesDialog(QDialog):
    """Modal Preferences Editor reading and writing PreferencesManager."""

    def __init__(self, parent: Optional[QWidget] = None, prefs: Optional[PreferencesManager] = None):
        super().__init__(parent)
        self.setWindowTitle("USD Composer Preferences")
        self.resize(560, 460)
        self.prefs = prefs or PreferencesManager.get_instance()

        self.setStyleSheet(
            "QDialog { background-color: #222222; color: #dddddd; }"
            "QLabel { font-size: 8.5pt; color: #cccccc; }"
            "QCheckBox { font-size: 8.5pt; color: #dddddd; spacing: 6px; }"
            "QComboBox, QSpinBox, QDoubleSpinBox, QListWidget { background: #1a1a1a; color: #e0e0e0; border: 1px solid #3c3c3c; padding: 2px 4px; font-size: 8.5pt; }"
            "QPushButton { background: #333333; color: #e0e0e0; border: 1px solid #4a4a4a; border-radius: 3px; padding: 4px 10px; font-size: 8.5pt; }"
            "QPushButton:hover { background: #424242; }"
            "QTabWidget::pane { border: 1px solid #3a3a3a; background: #262626; padding: 8px; }"
            "QTabBar::tab { background: #2d2d2d; color: #bbbbbb; padding: 5px 12px; border: 1px solid #3a3a3a; border-bottom: none; }"
            "QTabBar::tab:selected { background: #3c3c3c; color: #ffffff; font-weight: bold; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self._build_general_tab()
        self._build_viewport_tab()
        self._build_usd_tab()

        # Bottom buttons
        btn_row = QHBoxLayout()
        self.btn_reset = QPushButton("Reset to Defaults", self)
        self.btn_reset.clicked.connect(self._on_reset_defaults)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch(1)

        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_save = QPushButton("Save && Apply", self)
        self.btn_save.setStyleSheet(
            "QPushButton { background: #2b6cb0; color: white; font-weight: bold; border: 1px solid #4299e1; }"
            "QPushButton:hover { background: #3182ce; }"
        )
        self.btn_save.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_save)
        root.addLayout(btn_row)

        self._load_from_prefs()

    def _build_general_tab(self):
        tab = QWidget(self)
        form = QFormLayout(tab)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setSpacing(8)

        self.chk_reopen_last = QCheckBox("Reopen last project automatically on startup", tab)
        form.addRow("Startup:", self.chk_reopen_last)

        self.chk_confirm_unsaved = QCheckBox("Prompt to save unsaved changes before closing", tab)
        form.addRow("Safety:", self.chk_confirm_unsaved)

        self.spn_undo_limit = QSpinBox(tab)
        self.spn_undo_limit.setRange(10, 500)
        form.addRow("Undo History Limit:", self.spn_undo_limit)

        self.spn_max_recent = QSpinBox(tab)
        self.spn_max_recent.setRange(1, 30)
        form.addRow("Max Recent Projects:", self.spn_max_recent)

        self.cmb_wire_style = QComboBox(tab)
        self.cmb_wire_style.addItems(["rounded", "straight"])
        form.addRow("Default Node Wire Style:", self.cmb_wire_style)

        self.chk_snap_grid = QCheckBox("Snap nodes to grid by default", tab)
        form.addRow("Node Graph:", self.chk_snap_grid)

        lbl_cfg = QLabel(f"Config File: {self.prefs.config_path}", tab)
        lbl_cfg.setStyleSheet("color: #888888; font-size: 7.5pt;")
        lbl_cfg.setWordWrap(True)
        form.addRow("", lbl_cfg)

        self.tabs.addTab(tab, "General")

    def _build_viewport_tab(self):
        tab = QWidget(self)
        form = QFormLayout(tab)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setSpacing(8)

        self.cmb_default_renderer = QComboBox(tab)
        self.cmb_default_renderer.addItems(["OpenGL", "RTX"])
        form.addRow("Default Viewport Engine:", self.cmb_default_renderer)

        self.cmb_default_shading = QComboBox(tab)
        self.cmb_default_shading.addItems([
            "Smooth Shaded",
            "Flat Shaded",
            "Wireframe On Surface",
            "Wireframe",
            "Points",
            "Bounding Box",
        ])
        form.addRow("Default Shading Mode:", self.cmb_default_shading)

        self.chk_low_spec = QCheckBox("Enable Low-Spec / Weak GPU Mode (disables MSAA, SSAO, Shadows)", tab)
        form.addRow("Performance Preset:", self.chk_low_spec)

        self.cmb_msaa = QComboBox(tab)
        self.cmb_msaa.addItems(["0", "2", "4", "8"])
        form.addRow("MSAA Antialiasing Samples:", self.cmb_msaa)

        self.chk_fxaa = QCheckBox("Enable FXAA Post-Process Antialiasing", tab)
        form.addRow("FXAA:", self.chk_fxaa)

        self.cmb_aa_mode = QComboBox(tab)
        self.cmb_aa_mode.addItems(["Off", "MSAA + FXAA", "TAA"])
        form.addRow("OpenGL Anti-Aliasing Mode:", self.cmb_aa_mode)

        self.cmb_shadow_mode = QComboBox(tab)
        self.cmb_shadow_mode.addItems(["Off", "PCF", "PCSS"])
        form.addRow("Default Shadow Mode:", self.cmb_shadow_mode)

        self.cmb_shadow_res = QComboBox(tab)
        self.cmb_shadow_res.addItems(["1024", "2048", "4096"])
        form.addRow("Default Shadow Resolution:", self.cmb_shadow_res)

        self.cmb_ao_mode = QComboBox(tab)
        self.cmb_ao_mode.addItems(["Off", "SSAO", "XeGTAO"])
        form.addRow("Default Ambient Occlusion:", self.cmb_ao_mode)

        self.chk_ltc = QCheckBox("Enable LTC Area Lights", tab)
        form.addRow("Area Lights:", self.chk_ltc)

        self.chk_ssr = QCheckBox("Enable Hi-Z SSR Reflections", tab)
        form.addRow("SSR:", self.chk_ssr)

        self.chk_ssgi = QCheckBox("Enable SSGI Indirect GI", tab)
        form.addRow("SSGI:", self.chk_ssgi)

        self.chk_refraction = QCheckBox("Enable Snell Refraction", tab)
        form.addRow("Refraction:", self.chk_refraction)

        self.chk_ssss = QCheckBox("Enable Subsurface Scattering (SSSS)", tab)
        form.addRow("Subsurface:", self.chk_ssss)

        self.chk_bloom = QCheckBox("Enable HDR Bloom", tab)
        form.addRow("HDR Bloom:", self.chk_bloom)

        self.spn_taa_sharp = QDoubleSpinBox(tab)
        self.spn_taa_sharp.setRange(0.0, 1.0)
        self.spn_taa_sharp.setSingleStep(0.05)
        self.spn_taa_sharp.setDecimals(2)
        form.addRow("TAA Sharpness (RCAS):", self.spn_taa_sharp)

        self.spn_exposure = QDoubleSpinBox(tab)
        self.spn_exposure.setRange(-5.0, 5.0)
        self.spn_exposure.setSingleStep(0.1)
        self.spn_exposure.setDecimals(2)
        form.addRow("Default Exposure (EV):", self.spn_exposure)

        self.spn_pt_samples = QSpinBox(tab)
        self.spn_pt_samples.setRange(4, 2048)
        self.spn_pt_samples.setSingleStep(16)
        form.addRow("Path Tracer Max Samples:", self.spn_pt_samples)

        self.spn_pt_bounces = QSpinBox(tab)
        self.spn_pt_bounces.setRange(1, 8)
        form.addRow("Path Tracer Max Bounces:", self.spn_pt_bounces)

        self.spn_pt_scale = QDoubleSpinBox(tab)
        self.spn_pt_scale.setRange(0.25, 1.0)
        self.spn_pt_scale.setSingleStep(0.05)
        self.spn_pt_scale.setDecimals(2)
        form.addRow("Interactive Orbit Resolution Scale:", self.spn_pt_scale)

        self.chk_rtx_restir = QCheckBox("Enable RTX ReSTIR DI/GI Resampling", tab)
        form.addRow("RTX ReSTIR:", self.chk_rtx_restir)

        self.cmb_rtx_denoiser = QComboBox(tab)
        self.cmb_rtx_denoiser.addItems(["auto", "oidn", "svgf", "off"])
        form.addRow("RTX Denoiser Mode:", self.cmb_rtx_denoiser)

        self.cmb_tex_cap = QComboBox(tab)
        self.cmb_tex_cap.addItems(["1024", "2048", "4096"])
        self.cmb_tex_cap.setToolTip("Maximum OpenGL viewport texture array / UDIM tile dimension")
        form.addRow("Viewport Texture Resolution Cap:", self.cmb_tex_cap)

        self.cmb_vram_residency = QComboBox(tab)
        self.cmb_vram_residency.addItem("Exclusive (Recommended for 8-12GB)", "exclusive")
        self.cmb_vram_residency.addItem("Keep Both Resident", "keep_both")
        self.cmb_vram_residency.setToolTip("Exclusive frees inactive OpenGL/RTX GPU buffers on engine switch; Keep Both keeps both resident for instant toggle")
        form.addRow("VRAM Residency Mode:", self.cmb_vram_residency)

        self.cmb_dds_sidecar_dim = QComboBox(tab)
        self.cmb_dds_sidecar_dim.addItems(["1024", "2048", "4096", "Native"])
        self.cmb_dds_sidecar_dim.setToolTip("Maximum dimension when baking BC4/BC5/BC7 mipmapped sidecar .dds textures")
        form.addRow("Sidecar .dds Max Resolution:", self.cmb_dds_sidecar_dim)

        self.chk_auto_dds = QCheckBox("Auto-Generate Sidecar .dds (Arnold Auto-TX style)", tab)
        self.chk_auto_dds.setToolTip("Automatically bakes mipmapped .dds sidecars next to source textures; disable to read existing .dds only")
        form.addRow("Auto-Generate .dds:", self.chk_auto_dds)

        self.chk_auto_lod = QCheckBox("Enable Auto Viewport LOD in OpenGL for high-poly scenes", tab)
        self.chk_auto_lod.setToolTip("Automatically decimates large (>25k tri) unique meshes when OpenGL scene exceeds polygon budget")
        form.addRow("Auto Viewport LOD:", self.chk_auto_lod)

        self.spn_auto_lod_budget = QSpinBox(tab)
        self.spn_auto_lod_budget.setRange(1_000_000, 50_000_000)
        self.spn_auto_lod_budget.setSingleStep(1_000_000)
        self.spn_auto_lod_budget.setToolTip("Target deduplicated OpenGL scene triangle budget before Auto-LOD activates")
        form.addRow("Auto LOD Polygon Budget:", self.spn_auto_lod_budget)

        self.spn_auto_lod_instanced_budget = QSpinBox(tab)
        self.spn_auto_lod_instanced_budget.setRange(1_000_000, 200_000_000)
        self.spn_auto_lod_instanced_budget.setSingleStep(2_000_000)
        self.spn_auto_lod_instanced_budget.setToolTip("Target total instanced OpenGL triangle budget before instance-weighted Auto-LOD activates")
        form.addRow("Auto LOD Instanced Budget:", self.spn_auto_lod_instanced_budget)

        self.spn_vram_budget = QSpinBox(tab)
        self.spn_vram_budget.setRange(512, 65536)
        self.spn_vram_budget.setSingleStep(512)
        self.spn_vram_budget.setSuffix(" MB")
        self.spn_vram_budget.setToolTip("GPU texture memory budget (MB) before high-resolution mipmaps are downscaled")
        form.addRow("VRAM Texture Budget (MB):", self.spn_vram_budget)

        self.tabs.addTab(tab, "Viewport && Rendering")

    def _build_usd_tab(self):
        tab = QWidget(self)
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(8)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.cmb_up_axis = QComboBox(tab)
        self.cmb_up_axis.addItems(["Y", "Z"])
        form.addRow("Default Stage Up Axis:", self.cmb_up_axis)

        self.spn_mpu = QDoubleSpinBox(tab)
        self.spn_mpu.setRange(0.0001, 100.0)
        self.spn_mpu.setDecimals(4)
        self.spn_mpu.setSingleStep(0.01)
        form.addRow("Default Meters Per Unit:", self.spn_mpu)

        self.chk_suppress_crate = QCheckBox("Suppress legacy Crate v0.7.0 deprecation warnings", tab)
        self.chk_suppress_crate.setToolTip("Sets PXR_USDC_EMIT_DEPRECATION_WARNINGS=0 for cleaner console output")
        form.addRow("Console Warnings:", self.chk_suppress_crate)

        self.chk_use_system_mdl = QCheckBox("Inherit OS MDL_SYSTEM_PATH / MDL_USER_PATH / USD_MDL_SEARCH_PATHS", tab)
        self.chk_use_system_mdl.setToolTip(
            "Disabled by default for 100% standalone isolation using bundled third_party/mdl/core/"
        )
        form.addRow("System MDL Env:", self.chk_use_system_mdl)
        vbox.addLayout(form)

        vbox.addWidget(QLabel("Custom OpenUSD Schema Plugin Directories:", tab))
        self.schema_list = QListWidget(tab)
        vbox.addWidget(self.schema_list, 1)

        btn_row = QHBoxLayout()
        btn_add = QPushButton("+ Add Schema Folder...", tab)
        btn_add.clicked.connect(self._on_add_schema_dir)
        btn_row.addWidget(btn_add)

        btn_rem = QPushButton("- Remove Selected", tab)
        btn_rem.clicked.connect(self._on_remove_schema_dir)
        btn_row.addWidget(btn_rem)

        btn_reload = QPushButton("Reload Schemas Now", tab)
        btn_reload.clicked.connect(self._on_reload_schemas)
        btn_row.addWidget(btn_reload)
        btn_row.addStretch(1)
        vbox.addLayout(btn_row)

        vbox.addWidget(QLabel("MDL Library Search Paths (MDL_SYSTEM_PATH / Omniverse / SimReady):", tab))
        self.mdl_list = QListWidget(tab)
        vbox.addWidget(self.mdl_list, 1)

        mdl_row = QHBoxLayout()
        btn_add_mdl = QPushButton("+ Add MDL Folder...", tab)
        btn_add_mdl.clicked.connect(self._on_add_mdl_dir)
        mdl_row.addWidget(btn_add_mdl)

        btn_rem_mdl = QPushButton("- Remove Selected", tab)
        btn_rem_mdl.clicked.connect(self._on_remove_mdl_dir)
        mdl_row.addWidget(btn_rem_mdl)

        btn_upgrade = QPushButton("Upgrade Legacy .usdc...", tab)
        btn_upgrade.setToolTip("Losslessly re-export an older Crate (.usdc) file to current OpenUSD format")
        btn_upgrade.clicked.connect(self._on_upgrade_usdc_file)
        mdl_row.addWidget(btn_upgrade)
        mdl_row.addStretch(1)
        vbox.addLayout(mdl_row)

        self.tabs.addTab(tab, "USD && Schemas")

    def _on_add_schema_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select OpenUSD Schema Plugin Directory", "")
        if folder:
            norm = os.path.normpath(os.path.abspath(folder))
            existing = [self.schema_list.item(i).text() for i in range(self.schema_list.count())]
            if norm not in existing:
                self.schema_list.addItem(norm)

    def _on_remove_schema_dir(self):
        row = self.schema_list.currentRow()
        if row >= 0:
            self.schema_list.takeItem(row)

    def _on_reload_schemas(self):
        self._save_to_prefs()
        ensure_plugins_registered()

    def _on_add_mdl_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select MDL Library Search Directory", "")
        if folder:
            norm = os.path.normpath(os.path.abspath(folder))
            existing = [self.mdl_list.item(i).text() for i in range(self.mdl_list.count())]
            if norm not in existing:
                self.mdl_list.addItem(norm)

    def _on_remove_mdl_dir(self):
        row = self.mdl_list.currentRow()
        if row >= 0:
            self.mdl_list.takeItem(row)

    def _on_upgrade_usdc_file(self):
        src, _ = QFileDialog.getOpenFileName(self, "Select Legacy Crate (.usdc/.usd) File", "", "USD Files (*.usdc *.usd)")
        if not src:
            return
        from usd_composer.renderer.mdl_parser import upgrade_usdc_file
        ok, msg = upgrade_usdc_file(src)
        if ok:
            QMessageBox.information(self, "USD Crate Upgrade", msg)
        else:
            QMessageBox.warning(self, "USD Crate Upgrade", msg)

    def _load_from_prefs(self):
        p = self.prefs
        self.chk_reopen_last.setChecked(bool(p.get("general.reopen_last_project", False)))
        self.chk_confirm_unsaved.setChecked(bool(p.get("general.confirm_unsaved_on_close", True)))
        self.spn_undo_limit.setValue(int(p.get("general.undo_limit", 100) or 100))
        self.spn_max_recent.setValue(int(p.get("general.max_recent_projects", 10) or 10))
        self.cmb_wire_style.setCurrentText(str(p.get("general.wire_style", "rounded")))
        self.chk_snap_grid.setChecked(bool(p.get("general.snap_to_grid", False)))

        self.cmb_default_renderer.setCurrentText(str(p.get("viewport.default_renderer", "OpenGL")))
        self.cmb_default_shading.setCurrentText(str(p.get("viewport.default_shading_mode", "Smooth Shaded")))
        self.chk_low_spec.setChecked(bool(p.get("viewport.low_spec_mode", False)))
        self.cmb_msaa.setCurrentText(str(p.get("viewport.msaa_samples", 4)))
        self.chk_fxaa.setChecked(bool(p.get("viewport.enable_fxaa", True)))
        self.cmb_aa_mode.setCurrentText(str(p.get("viewport.aa_mode", "TAA")))
        self.cmb_shadow_mode.setCurrentText(str(p.get("viewport.shadow_mode", "PCSS")))
        self.cmb_shadow_res.setCurrentText(str(int(p.get("viewport.shadow_map_resolution", 2048) or 2048)))
        self.cmb_ao_mode.setCurrentText(str(p.get("viewport.ao_mode", "XeGTAO")))
        self.chk_ltc.setChecked(bool(p.get("viewport.enable_ltc_lights", True)))
        self.chk_ssr.setChecked(bool(p.get("viewport.enable_ssr", True)))
        self.chk_ssgi.setChecked(bool(p.get("viewport.enable_ssgi", True)))
        self.chk_refraction.setChecked(bool(p.get("viewport.enable_refraction", True)))
        self.chk_ssss.setChecked(bool(p.get("viewport.enable_ssss", True)))
        self.chk_bloom.setChecked(bool(p.get("viewport.enable_bloom", False)))
        self.spn_taa_sharp.setValue(float(p.get("viewport.taa_sharpness", 0.25) or 0.25))
        self.spn_exposure.setValue(float(p.get("viewport.exposure", 0.0) or 0.0))
        self.spn_pt_samples.setValue(int(p.get("viewport.pathtracer_max_samples", 128) or 128))
        self.spn_pt_bounces.setValue(int(p.get("viewport.pathtracer_bounces", 3) or 3))
        self.spn_pt_scale.setValue(float(p.get("viewport.pathtracer_interactive_scale", 0.5) or 0.5))
        self.chk_rtx_restir.setChecked(bool(p.get("viewport.rtx_enable_restir", True)))
        self.cmb_rtx_denoiser.setCurrentText(str(p.get("viewport.rtx_denoiser_mode", "auto")))
        self.cmb_tex_cap.setCurrentText(str(int(p.get("viewport.viewport_texture_res_cap", 2048) or 2048)))
        res_mode = str(p.get("viewport.vram_residency_mode", "exclusive") or "exclusive").strip().lower()
        res_idx = self.cmb_vram_residency.findData(res_mode)
        self.cmb_vram_residency.setCurrentIndex(res_idx if res_idx >= 0 else 0)
        raw_dds = p.get("viewport.dds_sidecar_max_dim", 2048)
        if raw_dds == 0 or (isinstance(raw_dds, str) and raw_dds.strip().lower() == "native"):
            self.cmb_dds_sidecar_dim.setCurrentText("Native")
        else:
            self.cmb_dds_sidecar_dim.setCurrentText(str(int(raw_dds or 2048)))
        self.chk_auto_dds.setChecked(bool(p.get("viewport.auto_generate_dds_sidecars", True)))
        self.chk_auto_lod.setChecked(bool(p.get("viewport.auto_lod_enabled", True)))
        self.spn_auto_lod_budget.setValue(int(p.get("viewport.auto_lod_poly_budget", 8000000) or 8000000))
        self.spn_auto_lod_instanced_budget.setValue(int(p.get("viewport.auto_lod_instanced_budget", 24000000) or 24000000))
        self.spn_vram_budget.setValue(int(p.get("viewport.vram_texture_budget_mb", 4096) or 4096))

        self.cmb_up_axis.setCurrentText(str(p.get("usd.default_up_axis", "Y")))
        self.spn_mpu.setValue(float(p.get("usd.default_meters_per_unit", 1.0) or 1.0))
        self.chk_suppress_crate.setChecked(bool(p.get("usd.suppress_crate_warnings", True)))
        self.chk_use_system_mdl.setChecked(bool(p.get("usd.use_system_mdl_paths", False)))
        self.schema_list.clear()
        for d in (p.get("usd.custom_schema_dirs", []) or []):
            if isinstance(d, str) and d.strip():
                self.schema_list.addItem(d.strip())
        self.mdl_list.clear()
        for d in (p.get("usd.mdl_search_paths", []) or []):
            if isinstance(d, str) and d.strip():
                self.mdl_list.addItem(d.strip())

    def _save_to_prefs(self):
        p = self.prefs
        p.set("general.reopen_last_project", self.chk_reopen_last.isChecked(), save_now=False)
        p.set("general.confirm_unsaved_on_close", self.chk_confirm_unsaved.isChecked(), save_now=False)
        p.set("general.undo_limit", int(self.spn_undo_limit.value()), save_now=False)
        p.set("general.max_recent_projects", int(self.spn_max_recent.value()), save_now=False)
        p.set("general.wire_style", self.cmb_wire_style.currentText(), save_now=False)
        p.set("general.snap_to_grid", self.chk_snap_grid.isChecked(), save_now=False)

        p.set("viewport.default_renderer", self.cmb_default_renderer.currentText(), save_now=False)
        p.set("viewport.default_shading_mode", self.cmb_default_shading.currentText(), save_now=False)
        p.set("viewport.low_spec_mode", self.chk_low_spec.isChecked(), save_now=False)
        p.set("viewport.msaa_samples", int(self.cmb_msaa.currentText()), save_now=False)
        p.set("viewport.enable_fxaa", self.chk_fxaa.isChecked(), save_now=False)
        p.set("viewport.aa_mode", self.cmb_aa_mode.currentText(), save_now=False)
        p.set("viewport.shadow_mode", self.cmb_shadow_mode.currentText(), save_now=False)
        p.set("viewport.enable_shadows_by_default", self.cmb_shadow_mode.currentText() != "Off", save_now=False)
        p.set("viewport.shadow_map_resolution", int(self.cmb_shadow_res.currentText()), save_now=False)
        p.set("viewport.ao_mode", self.cmb_ao_mode.currentText(), save_now=False)
        p.set("viewport.enable_ssao_by_default", self.cmb_ao_mode.currentText() != "Off", save_now=False)
        p.set("viewport.enable_ltc_lights", self.chk_ltc.isChecked(), save_now=False)
        p.set("viewport.enable_ssr", self.chk_ssr.isChecked(), save_now=False)
        p.set("viewport.enable_ssgi", self.chk_ssgi.isChecked(), save_now=False)
        p.set("viewport.enable_refraction", self.chk_refraction.isChecked(), save_now=False)
        p.set("viewport.enable_ssss", self.chk_ssss.isChecked(), save_now=False)
        p.set("viewport.enable_bloom", self.chk_bloom.isChecked(), save_now=False)
        p.set("viewport.taa_sharpness", float(self.spn_taa_sharp.value()), save_now=False)
        p.set("viewport.exposure", float(self.spn_exposure.value()), save_now=False)
        p.set("viewport.pathtracer_max_samples", int(self.spn_pt_samples.value()), save_now=False)
        p.set("viewport.pathtracer_bounces", int(self.spn_pt_bounces.value()), save_now=False)
        p.set("viewport.pathtracer_interactive_scale", float(self.spn_pt_scale.value()), save_now=False)
        p.set("viewport.rtx_enable_restir", self.chk_rtx_restir.isChecked(), save_now=False)
        p.set("viewport.rtx_denoiser_mode", self.cmb_rtx_denoiser.currentText(), save_now=False)
        p.set("viewport.viewport_texture_res_cap", int(self.cmb_tex_cap.currentText()), save_now=False)
        p.set("viewport.vram_residency_mode", str(self.cmb_vram_residency.currentData() or "exclusive"), save_now=False)
        dds_txt = self.cmb_dds_sidecar_dim.currentText()
        p.set("viewport.dds_sidecar_max_dim", 0 if dds_txt == "Native" else int(dds_txt), save_now=False)
        p.set("viewport.auto_generate_dds_sidecars", self.chk_auto_dds.isChecked(), save_now=False)
        p.set("viewport.auto_lod_enabled", self.chk_auto_lod.isChecked(), save_now=False)
        p.set("viewport.auto_lod_poly_budget", int(self.spn_auto_lod_budget.value()), save_now=False)
        p.set("viewport.auto_lod_instanced_budget", int(self.spn_auto_lod_instanced_budget.value()), save_now=False)
        p.set("viewport.vram_texture_budget_mb", int(self.spn_vram_budget.value()), save_now=False)

        p.set("usd.default_up_axis", self.cmb_up_axis.currentText(), save_now=False)
        p.set("usd.default_meters_per_unit", float(self.spn_mpu.value()), save_now=False)
        p.set("usd.suppress_crate_warnings", self.chk_suppress_crate.isChecked(), save_now=False)
        p.set("usd.use_system_mdl_paths", self.chk_use_system_mdl.isChecked(), save_now=False)
        dirs = [self.schema_list.item(i).text() for i in range(self.schema_list.count())]
        p.set("usd.custom_schema_dirs", dirs, save_now=False)
        mdl_dirs = [self.mdl_list.item(i).text() for i in range(self.mdl_list.count())]
        p.set("usd.mdl_search_paths", mdl_dirs, save_now=True)
        apply_runtime_preferences(p)
        ensure_plugins_registered()

    def _on_reset_defaults(self):
        self.prefs.reset_to_defaults(save_now=False)
        self._load_from_prefs()

    def accept(self):
        self._save_to_prefs()
        super().accept()
