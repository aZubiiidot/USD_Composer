"""Tab population logic for SceneGraphDetails (Metadata, Layer Stack, Composition, Material, Primvars)."""

from __future__ import annotations
from typing import Optional
from pxr import Sdf, Usd, UsdGeom, UsdShade
from PySide6.QtWidgets import QTreeWidgetItem, QTableWidgetItem
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QBrush, QFont


class DetailsTabsMixin:
    """Mixin providing lazy tab population for SceneGraphDetails."""

    def _lazy_populate_current_tab(self):
        """Populates only the active tab on demand to prevent UI freezing."""
        if not self._current_prim or not self._current_prim.IsValid():
            return

        current_idx = self.tabs.currentIndex()
        if current_idx == 0:  # Value tab
            pass
        elif current_idx == 1:  # Metadata tab
            if self._tabs_dirty.get("metadata", False):
                self._populate_metadata_tab()
                self._tabs_dirty["metadata"] = False
        elif current_idx == 2:  # Layer Stack tab
            if self._tabs_dirty.get("layer_stack", False):
                self._populate_layer_stack_tab()
                self._tabs_dirty["layer_stack"] = False
        elif current_idx == 3:  # Composition tab
            if self._tabs_dirty.get("composition", False):
                self._populate_composition_tab()
                self._tabs_dirty["composition"] = False
        elif current_idx == 4:  # Material Binding tab
            if self._tabs_dirty.get("material", False):
                self._populate_material_tab()
                self._tabs_dirty["material"] = False
        elif current_idx == 5:  # Primvars & Geometry tab
            if self._tabs_dirty.get("primvars", False):
                self._populate_primvars_tab()
                self._tabs_dirty["primvars"] = False

    def _populate_metadata_tab(self):
        self.meta_tree.clear()
        if hasattr(self, "meta_value_text"):
            self.meta_value_text.clear()
        item = self.summary_tree.currentItem()
        row_idx = item.data(0, Qt.UserRole) if item else None

        if row_idx is None:
            # Prim header row selected -> display full USD Prim Metadata (nested dicts + variants)
            p_path = item.data(0, Qt.UserRole + 1) if item else None
            prim = self._current_prim
            if p_path and self.stage and Sdf.Path.IsValidPathString(p_path):
                cand = self.stage.GetPrimAtPath(Sdf.Path(p_path))
                if cand and cand.IsValid():
                    prim = cand
            if not prim or not prim.IsValid():
                return

            parent_item = QTreeWidgetItem(self.meta_tree)
            parent_item.setText(0, prim.GetPath().pathString)
            parent_item.setForeground(0, QBrush(QColor("#e5c07b")))
            parent_item.setFont(0, QFont("Segoe UI", 9, QFont.Bold))

            def _add_dict_rows(parent_node: QTreeWidgetItem, data_dict: dict):
                for dk in sorted(data_dict.keys()):
                    dv = data_dict[dk]
                    c_it = QTreeWidgetItem(parent_node)
                    c_it.setText(0, str(dk))
                    c_it.setForeground(0, QBrush(QColor("#cccccc")))
                    if isinstance(dv, dict):
                        _add_dict_rows(c_it, dv)
                    else:
                        full_s = str(dv)
                        c_it.setText(1, self._format_summary_value(dv))
                        c_it.setData(0, Qt.UserRole, full_s)

            try:
                meta_dict = dict(prim.GetAllMetadata())
                meta_dict["specifier"] = str(prim.GetSpecifier())
                if prim.GetTypeName():
                    meta_dict["typeName"] = prim.GetTypeName()
                kind_val = Usd.ModelAPI(prim).GetKind()
                if kind_val:
                    meta_dict["kind"] = kind_val
                for k in sorted(meta_dict.keys()):
                    child_item = QTreeWidgetItem(parent_item)
                    child_item.setText(0, str(k))
                    child_item.setForeground(0, QBrush(QColor("#cccccc")))
                    val = meta_dict[k]
                    if isinstance(val, dict):
                        _add_dict_rows(child_item, val)
                    else:
                        child_item.setText(1, self._format_summary_value(val))
                        child_item.setData(0, Qt.UserRole, str(val))
                if prim.HasVariantSets():
                    vsets = prim.GetVariantSets()
                    for vs_name in vsets.GetNames():
                        vset = vsets.GetVariantSet(vs_name)
                        v_it = QTreeWidgetItem(parent_item)
                        v_it.setText(0, f"variant {vs_name}")
                        v_txt = f"{vset.GetVariantSelection()} {vset.GetVariantNames()}"
                        v_it.setText(1, v_txt)
                        v_it.setData(0, Qt.UserRole, v_txt)
                        v_it.setForeground(0, QBrush(QColor("#cccccc")))
            except Exception:
                pass
            self.meta_tree.expandAll()
            return

        if not self._current_rows_data or int(row_idx) >= len(self._current_rows_data):
            return
        row_data = self._current_rows_data[int(row_idx)]

        name = row_data["name"]
        attr: Optional[Usd.Attribute] = row_data.get("attr")

        parent_item = QTreeWidgetItem(self.meta_tree)
        parent_item.setText(0, name)
        parent_item.setForeground(0, QBrush(QColor("#e5a93b")))
        parent_item.setFont(0, QFont("Segoe UI", 9, QFont.Bold))

        if attr and attr.IsValid():
            try:
                meta_dict = attr.GetAllMetadata()
                meta_dict["custom"] = attr.IsCustom()
                meta_dict["typeName"] = str(attr.GetTypeName())
                meta_dict["variability"] = str(attr.GetVariability())
                doc = attr.GetDocumentation()
                if doc:
                    meta_dict["documentation"] = doc

                for k in sorted(meta_dict.keys()):
                    child_item = QTreeWidgetItem(parent_item)
                    child_item.setText(0, k)
                    child_item.setText(1, self._format_summary_value(meta_dict[k]))
                    child_item.setData(0, Qt.UserRole, str(meta_dict[k]))
                    child_item.setForeground(0, QBrush(QColor("#cccccc")))
            except Exception:
                pass
        self.meta_tree.expandAll()

    def _populate_layer_stack_tab(self):
        self.layer_stack_table.setRowCount(0)
        if not self._current_prim:
            return
        rows = []
        try:
            # Prim LIVRPS Opinions
            prim_stack = self._current_prim.GetPrimStack()
            for spec in prim_stack:
                layer = spec.layer
                layer_name = layer.GetDisplayName() or layer.identifier
                spec_str = str(spec.specifier).replace("Sdf.Specifier", "").strip() if spec.specifier else ""
                if spec.typeName:
                    spec_str += f" [{spec.typeName}]"
                rows.append((
                    layer_name,
                    spec.path.pathString,
                    f"Prim Opinion ({spec_str})",
                    layer,
                    "#4ea8de" if not layer.anonymous else "#e5a93b"
                ))

            self.layer_stack_table.setRowCount(len(rows))
            for idx, (name, path, info, layer_obj, col_hex) in enumerate(rows):
                it_name = QTableWidgetItem(name)
                it_name.setData(Qt.UserRole, layer_obj)
                it_name.setForeground(QBrush(QColor(col_hex)))

                it_path = QTableWidgetItem(path)
                it_path.setData(Qt.UserRole, layer_obj)
                it_path.setForeground(QBrush(QColor(col_hex)))

                it_info = QTableWidgetItem(info)
                it_info.setData(Qt.UserRole, layer_obj)
                it_info.setForeground(QBrush(QColor("#777777")))

                self.layer_stack_table.setItem(idx, 0, it_name)
                self.layer_stack_table.setItem(idx, 1, it_path)
                self.layer_stack_table.setItem(idx, 2, it_info)
        except Exception:
            pass

    def _populate_composition_tab(self):
        self.comp_tree.clear()
        if not self._current_prim:
            return
        try:
            prim_index = self._current_prim.GetPrimIndex()
            if not prim_index.IsValid():
                return

            def add_pcp_node(parent_item, pcp_node):
                layers = pcp_node.layerStack.layers if pcp_node.layerStack else []
                first_layer = layers[0] if layers else None
                layer_display = first_layer.GetDisplayName() or first_layer.identifier if first_layer else "<none>"
                arc_type_str = str(pcp_node.arcType).replace("Pcp.ArcType", "").lower()
                path_str = pcp_node.site.path.pathString if pcp_node.site else ""
                has_specs = "yes" if pcp_node.hasSpecs else "no"

                item = QTreeWidgetItem(parent_item) if parent_item is not None else QTreeWidgetItem(self.comp_tree)
                item.setText(0, layer_display)
                item.setText(1, arc_type_str)
                item.setText(2, path_str)
                item.setText(3, has_specs)

                color = "#4ea8de"
                if arc_type_str == "root":
                    color = "#e57e25"
                elif arc_type_str == "reference":
                    color = "#a3be8c"
                elif arc_type_str == "payload":
                    color = "#b48ead"
                elif arc_type_str == "variant":
                    color = "#ebcb8b"
                item.setForeground(0, QBrush(QColor(color)))
                item.setData(0, Qt.UserRole, first_layer)

                for child in pcp_node.children:
                    add_pcp_node(item, child)

            add_pcp_node(None, prim_index.rootNode)
            self.comp_tree.expandAll()
        except Exception:
            pass

    def _populate_material_tab(self):
        self.material_table.setRowCount(0)
        self.material_text.clear()
        if not self._current_prim:
            return
        try:
            mat_api = UsdShade.MaterialBindingAPI(self._current_prim)
            mat, rel = mat_api.ComputeBoundMaterial()
            rows = []
            for rel_name in ("material:binding", "material:binding:preview", "material:binding:full"):
                rel_obj = self._current_prim.GetRelationship(rel_name)
                if rel_obj and rel_obj.HasAuthoredTargets():
                    targets = [t.pathString for t in rel_obj.GetTargets()]
                    rows.append((rel_name, ", ".join(targets), "Authored Direct", "strongerThanDescendants"))

            if mat:
                rows.append(("Computed Bound Material", mat.GetPath().pathString, "Effective", str(mat_api.GetMaterialBindingStrength(rel) if rel else "fallback")))

            self.material_table.setRowCount(len(rows))
            for idx, (prop, target, purpose, strength) in enumerate(rows):
                self.material_table.setItem(idx, 0, QTableWidgetItem(prop))
                self.material_table.setItem(idx, 1, QTableWidgetItem(target))
                self.material_table.setItem(idx, 2, QTableWidgetItem(purpose))
                self.material_table.setItem(idx, 3, QTableWidgetItem(str(strength)))

            if mat:
                details_lines = [
                    f"Bound Material: {mat.GetPath().pathString}",
                    f"Prim Type: {mat.GetPrim().GetTypeName()}",
                ]
                seen_shaders = set()
                for surf_name, render_ctx in (("mtlx:surface", "mtlx"), ("mdl:surface", "mdl"), ("surface", "")):
                    surf_out = mat.GetOutput(surf_name) or (mat.GetSurfaceOutput(render_ctx) if render_ctx else mat.GetSurfaceOutput())
                    if surf_out:
                        conns = surf_out.GetConnectedSources()
                        if conns and conns[0]:
                            src_sh = conns[0][0].source
                            sh_path = src_sh.GetPath().pathString
                            if (surf_name, sh_path) in seen_shaders:
                                continue
                            seen_shaders.add((surf_name, sh_path))
                            details_lines.append(f"\nSurface Shader [{surf_name}]: {sh_path} [{src_sh.GetPrim().GetTypeName()}]")
                            try:
                                from usd_composer.renderer.mdl_parser import inspect_mdl_shader_metadata
                                mdl_meta = inspect_mdl_shader_metadata(src_sh.GetPrim(), self.stage)
                            except Exception:
                                mdl_meta = None
                            if mdl_meta:
                                details_lines.append("MDL & Sdr Metadata:")
                                details_lines.append(f"  - Classification: {mdl_meta.get('classification', '')}")
                                details_lines.append(f"  - Source Asset: {mdl_meta.get('mdl_source', '')}")
                                if mdl_meta.get("resolved_mdl_path"):
                                    details_lines.append(f"  - Resolved Path: {mdl_meta['resolved_mdl_path']}")
                                if mdl_meta.get("subidentifier"):
                                    details_lines.append(f"  - SubIdentifier: {mdl_meta['subidentifier']}")
                                if mdl_meta.get("sdr_native") and mdl_meta.get("sdr_identifier"):
                                    details_lines.append(f"  - Sdr Node Identifier (usdMdl): {mdl_meta['sdr_identifier']}")
                                details_lines.append(f"  - GPU Execution Mode: {mdl_meta.get('gpu_mode', '')}")
                                sdr_inputs = mdl_meta.get("sdr_inputs") or []
                                if sdr_inputs:
                                    details_lines.append(f"  - Sdr Typed Ports ({len(sdr_inputs)}):")
                                    for sp in sdr_inputs[:24]:
                                        details_lines.append(
                                            f"      * {sp.get('name')} ({sp.get('type')}): default={sp.get('default')}"
                                        )
                                udim_info = mdl_meta.get("udim_summary") or {}
                                if udim_info:
                                    details_lines.append("  - UDIM Tile Maps:")
                                    for pname, desc in udim_info.items():
                                        details_lines.append(f"      * {pname}: {desc}")
                            shader = UsdShade.Shader(src_sh.GetPrim())
                            tc = getattr(self, "_current_time_code", Usd.TimeCode.Default())
                            details_lines.append("Shader Inputs:")
                            for s_in in shader.GetInputs():
                                val = s_in.Get(tc)
                                details_lines.append(f"  - {s_in.GetBaseName()} ({s_in.GetTypeName()}): {val}")

                self.material_text.setPlainText("\n".join(details_lines))
            else:
                self.material_text.setPlainText("# No material bound to this primitive.")
        except Exception as e:
            self.material_text.setPlainText(f"# Error inspecting material: {e}")

    def _populate_primvars_tab(self):
        self.primvars_table.setRowCount(0)
        self.geom_table.setRowCount(0)
        if not self._current_prim:
            return
        try:
            # 1. Primvars Table
            tc = getattr(self, "_current_time_code", Usd.TimeCode.Default())
            pv_api = UsdGeom.PrimvarsAPI(self._current_prim)
            primvars = pv_api.GetPrimvars()
            self.primvars_table.setRowCount(len(primvars))
            for idx, pv in enumerate(primvars):
                val = pv.Get(tc)
                cnt = len(val) if hasattr(val, "__len__") and not isinstance(val, (str, bytes, dict)) else (1 if val is not None else 0)
                it_name = QTableWidgetItem(pv.GetPrimvarName())
                it_type = QTableWidgetItem(str(pv.GetTypeName()))
                it_interp = QTableWidgetItem(str(pv.GetInterpolation()))
                it_cnt = QTableWidgetItem(f"{cnt:,}")
                self.primvars_table.setItem(idx, 0, it_name)
                self.primvars_table.setItem(idx, 1, it_type)
                self.primvars_table.setItem(idx, 2, it_interp)
                self.primvars_table.setItem(idx, 3, it_cnt)

            # 2. Geometry Details (if Mesh)
            if self._current_prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(self._current_prim)
                pts = mesh.GetPointsAttr().Get(tc)
                counts = mesh.GetFaceVertexCountsAttr().Get(tc)
                v_len = len(pts) if pts else 0
                f_len = len(counts) if counts else 0
                quads = sum(1 for c in counts if c == 4) if counts else 0
                tris = sum(1 for c in counts if c == 3) if counts else 0
                ngons = f_len - quads - tris

                geom_rows = [
                    ("Points Count", f"{v_len:,}"),
                    ("Faces Count", f"{f_len:,}"),
                    ("Quad Faces", f"{quads:,} ({quads/f_len*100:.1f}%)" if f_len else "0"),
                    ("Triangle Faces", f"{tris:,} ({tris/f_len*100:.1f}%)" if f_len else "0"),
                    ("N-gon Faces", f"{ngons:,}" if f_len else "0"),
                    ("Subdivision Scheme", str(mesh.GetSubdivisionSchemeAttr().Get(tc) or "none")),
                    ("Orientation", str(mesh.GetOrientationAttr().Get(tc) or "rightHanded")),
                    ("Double Sided", str(mesh.GetDoubleSidedAttr().Get(tc) or False)),
                ]
                ext = mesh.GetExtentAttr().Get(tc)
                if ext and len(ext) >= 2:
                    geom_rows.append(("Extent Min", f"[{ext[0][0]:.2f}, {ext[0][1]:.2f}, {ext[0][2]:.2f}]"))
                    geom_rows.append(("Extent Max", f"[{ext[1][0]:.2f}, {ext[1][1]:.2f}, {ext[1][2]:.2f}]"))

                self.geom_table.setRowCount(len(geom_rows))
                for idx, (k, v) in enumerate(geom_rows):
                    self.geom_table.setItem(idx, 0, QTableWidgetItem(k))
                    self.geom_table.setItem(idx, 1, QTableWidgetItem(v))
        except Exception:
            pass
