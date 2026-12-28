"""Bridge between NodeGraph, ParameterPanel, SceneGraphTree, and GLViewportWidget."""

from __future__ import annotations
import logging
from typing import Optional, List
import shiboken6
import numpy as np
from pxr import Usd, Gf, Sdf, UsdGeom

_LOGGER = logging.getLogger(__name__)

from usd_composer.nodes.base import BaseNode, NodeRegistry
from usd_composer.ui.inspector.ascii_inspector import AsciiInspector
from usd_composer.ui.parameters.parameter_panel import ParameterPanel
from usd_composer.ui.parameters.widget_factory import sync_widget_value
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget as HydraViewport


class GraphViewportBridgeMixin:
    """Mixin coordinating graph evaluation, selection sync, and interactive gizmo/parameter updates."""

    def _on_node_selected(self, node_id: str):
        if node_id == "__MULTIPLE__":
            selected_items = self.shared_node_scene.selected_node_items()
            if selected_items:
                node_id = selected_items[-1].node.id
            else:
                node_id = ""

        if not node_id:
            prev_id = getattr(self, "_active_selected_node_id", None)
            if prev_id and prev_id in self.graph.nodes:
                return
            self._active_selected_node_id = None
            for inst in self.workspace.instances:
                w = inst.widget
                if inst.is_pinned or w is None or not shiboken6.isValid(w):
                    continue
                inst.pinned_node_id = None
                if inst.panel_type == "parameters":
                    w.set_node(None)
                elif inst.panel_type == "node_editor":
                    if hasattr(w, "refresh_from_library"):
                        w.refresh_from_library()
                elif inst.panel_type == "ascii_inspector":
                    w.set_selected_node(None)
                    if not self.graph.nodes:
                        w.set_stage(None)
                elif not self.graph.nodes and inst.panel_type in ("scene_tree", "scene_details", "scene_layers", "viewport"):
                    w.set_stage(None)
            return

        self._active_selected_node_id = node_id

        node = self.graph.get_node(node_id)
        selected_nodes = [item.node for item in self.shared_node_scene.selected_node_items()]
        if node and node not in selected_nodes:
            selected_nodes.append(node)

        # Node selection updates Parameter Panel plus inspection panels (Tree, Details, Layers, Ascii)
        # while Viewport stays locked to the Display flag; gizmo sync still previews selected transform nodes.
        if node and getattr(node, "supports_transform_gizmo", False):
            target_paths = node.get_target_prim_paths()
            target_prim_path = target_paths[0] if target_paths else None
            if target_prim_path:
                try:
                    for inst in self.workspace.get_instances_by_type("viewport"):
                        vp = inst.widget
                        if vp.stage:
                            resolved_path = None
                            if Sdf.Path.IsValidPathString(target_prim_path) and vp.stage.GetPrimAtPath(Sdf.Path(target_prim_path)).IsValid():
                                resolved_path = target_prim_path
                            else:
                                from usd_composer.core.prim_pattern import is_prim_pattern, resolve_prim_patterns
                                raw_pat = " ".join(target_paths)
                                if is_prim_pattern(raw_pat):
                                    matched = resolve_prim_patterns(vp.stage, raw_pat)
                                    if matched:
                                        resolved_path = matched[0].GetPath().pathString
                            if resolved_path:
                                vp.selected_prim_path = resolved_path
                                vp._sync_gizmo_from_stage()
                                vp.update()
                except Exception as _exc:
                    _LOGGER.debug("Node selection gizmo sync skipped: %s", _exc)

        win_shown = self.isVisible()

        def _is_tab_active(inst) -> bool:
            w = inst.widget
            if not w or not shiboken6.isValid(w):
                return False
            return bool(w.isVisible()) if win_shown else (not w.isHidden())

        selected_stage = None
        needs_selected_stage = any(
            not inst.is_pinned
            and inst.panel_type in ("scene_tree", "scene_details", "scene_layers", "ascii_inspector")
            and _is_tab_active(inst)
            for inst in self.workspace.instances
        )
        if needs_selected_stage:
            selected_stage = self.evaluator.evaluate_to_node(
                target_node_id=node_id, time_code=self.transport_bar.current_frame
            )

        cur_frame = self.transport_bar.current_frame
        eval_ver = self.evaluator.eval_version
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            inst.pinned_node_id = node_id

            if inst.panel_type == "parameters":
                w.set_node(node, selected_nodes=selected_nodes)
            elif inst.panel_type == "ascii_inspector":
                w.set_selected_node(node)
                if selected_stage:
                    inst._last_stage_token = (id(selected_stage), eval_ver, cur_frame, node_id)
                    w.set_stage(selected_stage)
            elif inst.panel_type == "scene_layers":
                if hasattr(w, "set_selected_node"):
                    w.set_selected_node(node)
                if selected_stage and _is_tab_active(inst):
                    inst._last_stage_token = (id(selected_stage), eval_ver, cur_frame)
                    w.set_stage(selected_stage)
            elif inst.panel_type in ("scene_tree", "scene_details"):
                if selected_stage and _is_tab_active(inst):
                    inst._last_stage_token = (id(selected_stage), eval_ver, cur_frame)
                    w.set_stage(selected_stage)

    def _on_display_flag_changed(self, node_id: Optional[str]):
        cur_frame = self.transport_bar.current_frame
        viewport_stage = (
            self.evaluator.evaluate_to_node(target_node_id=node_id, time_code=cur_frame)
            if node_id
            else None
        )
        eval_ver = self.evaluator.eval_version
        stage_tok = (id(viewport_stage), eval_ver, cur_frame) if viewport_stage is not None else None
        has_active_sel = bool(getattr(self, "_active_selected_node_id", None) and self._active_selected_node_id in self.graph.nodes)
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            if inst.panel_type == "viewport":
                inst.pinned_node_id = node_id
                inst._last_stage_token = stage_tok
                w.set_stage(viewport_stage)
            elif not has_active_sel and inst.panel_type in ("scene_tree", "scene_details", "scene_layers"):
                inst.pinned_node_id = node_id
                if viewport_stage is not None:
                    inst._last_stage_token = stage_tok
                    w.set_stage(viewport_stage)

    def _on_node_renamed(self, old_name: str, new_name: str):
        renamed_node = None
        for n in self.graph.nodes.values():
            if n.name == new_name:
                renamed_node = n
                break
        if renamed_node:
            setattr(renamed_node, "_last_op_suffix", old_name)
            renamed_node.mark_dirty()
            self.graph._mark_node_and_downstream_dirty(renamed_node.id)

        self.shared_node_scene.update()
        for inst in self.workspace.get_instances_by_type("parameters"):
            curr_node = inst.widget.current_node
            if curr_node:
                if hasattr(curr_node, "mark_dirty"):
                    curr_node.mark_dirty()
                    self.graph._mark_node_and_downstream_dirty(curr_node.id)
                else:
                    # ShaderNodeInstance or MaterialBuilder renamed from ParameterPanel / RenameNodeCommand
                    from usd_composer.core.material_network import MaterialBuilder, ShaderNodeInstance
                    for m_inst in self.workspace.get_instances_by_type("node_editor"):
                        ne = m_inst.widget
                        mnet = getattr(ne, "material_panel", None) if ne else None
                        lib = getattr(mnet, "current_library_node", None) if mnet else None
                        if lib is None:
                            continue
                        if isinstance(curr_node, MaterialBuilder) and curr_node.id in lib.material_network.builders:
                            if curr_node.name != new_name:
                                final_n = lib.material_network.rename_builder(curr_node.id, new_name)
                            else:
                                final_n = curr_node.name
                            it = mnet.scene.builder_items.get(curr_node.id) if getattr(mnet, "scene", None) else None
                            if it is not None:
                                it.title_item.setPlainText(final_n)
                                it.update()
                                mnet._update_header()
                            else:
                                ne.refresh_from_library()
                            lib.mark_dirty()
                            self.graph._mark_node_and_downstream_dirty(lib.id)
                        elif isinstance(curr_node, ShaderNodeInstance):
                            b = mnet.scene.get_active_builder()
                            if b is None or curr_node.id not in b.nodes:
                                b = next((cand for cand in lib.material_network.builders.values() if curr_node.id in cand.nodes), None)
                            if b is not None and curr_node.id in b.nodes:
                                if curr_node.name != new_name:
                                    final_n = b.rename_node(curr_node.id, new_name)
                                else:
                                    final_n = curr_node.name
                                it = mnet.scene.shader_items.get(curr_node.id) if getattr(mnet, "scene", None) else None
                                if it is not None:
                                    it.title_item.setPlainText(final_n)
                                    it.update()
                                    mnet._update_header()
                                else:
                                    ne.refresh_from_library()
                                lib.mark_dirty()
                                self.graph._mark_node_and_downstream_dirty(lib.id)
            inst.widget.refresh_resolved_displays()

        for n_inst in self.workspace.get_instances_by_type("node_editor"):
            if hasattr(n_inst.widget, "refresh_breadcrumbs"):
                n_inst.widget.refresh_breadcrumbs()

        self._cook_graph()

        # Update ASCII inspectors so newly renamed layer and xformOp is immediately shown
        for inst in self.workspace.get_instances_by_type("ascii_inspector"):
            insp = inst.widget
            if insp.current_node and (insp.current_node.name == new_name or (renamed_node and insp.current_node.id == renamed_node.id)):
                new_layer = self.stage_cache.get_layer(insp.current_node.id)
                if new_layer:
                    insp.selected_external_layer = new_layer
                insp._refresh()

    def _on_viewport_prim_selected(self, prim_path_str: str):
        self._active_selected_prim_path = prim_path_str
        sender_vp = self.sender()
        is_multi = bool(
            sender_vp is not None
            and hasattr(sender_vp, "selected_prim_paths")
            and len(sender_vp.selected_prim_paths) > 1
        )
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            inst.pinned_prim_path = prim_path_str
            if is_multi:
                continue
            if inst.panel_type == "scene_tree":
                w.select_prim(prim_path_str)
            elif inst.panel_type == "scene_details":
                w.inspect_prim(prim_path_str)
            elif inst.panel_type == "viewport":
                if w != sender_vp and hasattr(w, "set_selected_prim"):
                    w.set_selected_prim(prim_path_str)

    def _on_viewport_prims_selected(self, prim_paths: List[str]):
        sender_vp = self.sender()
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            if inst.panel_type == "scene_tree":
                w.select_prims(prim_paths)
            elif inst.panel_type == "viewport":
                if w != sender_vp and hasattr(w, "set_selected_prims"):
                    w.set_selected_prims(prim_paths)

    def _on_tree_local_mute_changed(self, muted_prims):
        for inst in self.workspace.instances:
            w = inst.widget
            if w is not None and shiboken6.isValid(w) and inst.panel_type == "viewport" and hasattr(w, "set_locally_muted_prims"):
                w.set_locally_muted_prims(muted_prims)

    def _on_tree_prim_selected(self, prim_path_str: str):
        self._active_selected_prim_path = prim_path_str
        sender_tree = self.sender()
        is_multi = bool(
            sender_tree is not None
            and hasattr(sender_tree, "get_selected_prims")
            and len(sender_tree.get_selected_prims()) > 1
        )
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            inst.pinned_prim_path = prim_path_str
            if is_multi:
                continue
            if inst.panel_type == "viewport":
                w.set_selected_prim(prim_path_str)
            elif inst.panel_type == "scene_details":
                w.inspect_prim(prim_path_str)

    def _on_tree_prims_selected(self, prim_paths: List[str]):
        for inst in self.workspace.instances:
            w = inst.widget
            if inst.is_pinned or w is None or not shiboken6.isValid(w):
                continue
            if inst.panel_type == "viewport":
                w.set_selected_prim(prim_paths) if hasattr(w, "set_selected_prims") is False else w.set_selected_prims(prim_paths)

    def _on_layer_selected_from_details(self, layer):
        if not layer:
            return
        for inst in self.workspace.get_instances_by_type("scene_layers"):
            w = inst.widget
            if w is not None and shiboken6.isValid(w) and hasattr(w, "ascii_inspector"):
                w.ascii_inspector.set_layer(layer)
        for inst in self.workspace.get_instances_by_type("ascii_inspector"):
            w = inst.widget
            if w is not None and shiboken6.isValid(w) and isinstance(w, AsciiInspector):
                w.set_layer(layer)

    @staticmethod
    def _node_matches_prim_path(node: BaseNode, prim_path: str) -> bool:
        p = (
            node.get_evaluated_param_value("prim_path")
            or node.get_evaluated_param_value("prim_paths")
            or node.get_param_value("prim_path")
            or node.get_param_value("prim_paths")
        )
        if not p:
            return False
        if p == prim_path:
            return True
        tokens = str(p).split()
        return bool(tokens and tokens[0] == prim_path)

    def _find_node_for_prim_path(self, prim_path: str):
        if not prim_path:
            return None
        # 1. Exact match on active node
        if self._active_selected_node_id:
            node = self.graph.get_node(self._active_selected_node_id)
            if node and self._node_matches_prim_path(node, prim_path):
                return node

        # 2. Exact match on any node (never match ancestor node to child prim)
        for node in self.graph.nodes.values():
            if self._node_matches_prim_path(node, prim_path):
                return node

        return None

    def _ensure_transform_node_for_prim(self, prim_path: str) -> Optional[BaseNode]:
        """Ensures an editable transform node exists for prim_path, auto-creating a TransformNode downstream of the view flag if needed."""
        if not prim_path or prim_path == "/":
            return None

        # 1. Check if the display node is already a TransformNode targeting this prim, or has empty prim_path
        display_node = self.graph.get_display_node()
        if display_node and getattr(display_node, "supports_transform_gizmo", False) and getattr(display_node, "node_type", "") == "transform":
            p = display_node.get_param_value("prim_path") or display_node.get_param_value("prim_paths") or ""
            p_list = [x.strip() for x in p.split()] if isinstance(p, str) else []
            if prim_path in p_list:
                return display_node
            elif not p.strip() or p == "$LASTPRIM":
                if "prim_path" in display_node.parameters:
                    display_node.set_param_value("prim_path", prim_path)
                if "prim_paths" in display_node.parameters:
                    display_node.set_param_value("prim_paths", prim_path)
                return display_node

        # 2. Check if display_node defines this exact prim and has built-in transform parameters (Cube, SphereLight, etc.)
        if display_node and ("position" in display_node.parameters or "translate" in display_node.parameters):
            p = display_node.get_param_value("prim_path") or ""
            if p == prim_path:
                return display_node

        # 3. Otherwise: auto-create a TransformNode downstream of the viewflag node
        base_name = "transform"
        idx = 1
        existing_names = [n.name for n in self.graph.nodes.values()]
        name = f"{base_name}{idx}"
        while name in existing_names:
            idx += 1
            name = f"{base_name}{idx}"

        from usd_composer.core.graph import NodeConnection
        from usd_composer.core.undo import AddNodeCommand, ConnectCommand, SetDisplayFlagCommand

        xf_node = NodeRegistry.create("transform", name=name)
        if not xf_node:
            return None

        # Position below the view node
        if display_node:
            xf_node.pos_x = display_node.pos_x
            xf_node.pos_y = display_node.pos_y + 80.0
        else:
            xf_node.pos_x = 0.0
            xf_node.pos_y = 0.0

        if "prim_path" in xf_node.parameters:
            xf_node.set_param_value("prim_path", prim_path)
        if "prim_paths" in xf_node.parameters:
            xf_node.set_param_value("prim_paths", prim_path)

        if self.undo_stack:
            self.undo_stack.beginMacro(f"Auto-create Transform for {prim_path}")
            self.undo_stack.push(AddNodeCommand(self.graph, xf_node, f"Add {name}"))
            if display_node:
                src_out = display_node.outputs[0].name if display_node.outputs else "output"
                dst_in = xf_node.inputs[0].name if xf_node.inputs else "input"
                self.undo_stack.push(ConnectCommand(self.graph, display_node.id, src_out, xf_node.id, dst_in))
            self.undo_stack.push(SetDisplayFlagCommand(self.graph, display_node.id if display_node else None, xf_node.id))
            self.undo_stack.endMacro()
        else:
            self.graph.add_node(xf_node)
            if display_node:
                src_out = display_node.outputs[0].name if display_node.outputs else "output"
                dst_in = xf_node.inputs[0].name if xf_node.inputs else "input"
                self.graph.connect(display_node.id, src_out, xf_node.id, dst_in)
            self.graph.set_display_node(xf_node.id)

        # Select the new node in Node Editor and Parameter Panel
        self._active_selected_node_id = xf_node.id
        for inst in self.workspace.get_instances_by_type("node_editor"):
            view = getattr(inst.widget, "stage_view", inst.widget)
            if view and hasattr(view, "node_scene"):
                view.node_scene.clearSelection()
                if xf_node.id in view.node_scene.node_items:
                    view.node_scene.node_items[xf_node.id].setSelected(True)
                view._selection_order = [xf_node.id]
                view.node_selected.emit(xf_node.id)

        for inst in self.workspace.get_instances_by_type("parameters"):
            panel: ParameterPanel = inst.widget
            panel.set_node(xf_node)

        # Recook graph so stage has the new transform node
        self._cook_graph()

        # Resync viewport gizmo from new stage
        for inst in self.workspace.get_instances_by_type("viewport"):
            vp = inst.widget
            if vp:
                vp._init_prim_transform_state()
                vp.update()

        return xf_node

    def _on_viewport_prim_transform_interactive(self, prim_path: str, pos, rot, scale):
        node = self._find_node_for_prim_path(prim_path)
        if node:
            t_val = (float(pos[0]), float(pos[1]), float(pos[2]))
            r_val = (float(rot[0]), float(rot[1]), float(rot[2]))
            s_val = (float(scale[0]), float(scale[1]), float(scale[2]))

            if "position" in node.parameters:
                node.set_param_value("position", t_val, mark_dirty=False)
            elif "translate" in node.parameters:
                node.set_param_value("translate", t_val, mark_dirty=False)

            if "rotation" in node.parameters:
                node.set_param_value("rotation", r_val, mark_dirty=False)
            elif "rotate" in node.parameters:
                node.set_param_value("rotate", r_val, mark_dirty=False)

            if "scale" in node.parameters:
                node.set_param_value("scale", s_val, mark_dirty=False)

            for inst in self.workspace.get_instances_by_type("parameters"):
                panel: ParameterPanel = inst.widget
                if panel.current_node and panel.current_node.id == node.id:
                    for p_name, p_val in [
                        ("position", t_val), ("translate", t_val),
                        ("rotation", r_val), ("rotate", r_val),
                        ("scale", s_val),
                    ]:
                        w = panel.param_widgets.get(p_name)
                        if w is not None:
                            sync_widget_value(w, p_val)

        # Real-time multi-viewport broadcast: update all other viewports while gizmo is being dragged
        sender_vp = self.sender()
        for inst in self.workspace.get_instances_by_type("viewport"):
            vp = inst.widget
            if vp and vp != sender_vp and getattr(vp, "stage", None):
                vp._propagate_world_transforms_to_renderer(prim_path)
                if vp.selected_prim_path == prim_path:
                    try:
                        prim = vp.stage.GetPrimAtPath(Sdf.Path(prim_path))
                        if prim.IsValid() and prim.IsA(UsdGeom.Xformable):
                            xf = UsdGeom.Xformable(prim)
                            tc = Usd.TimeCode(vp.current_time)
                            world_mat = xf.ComputeLocalToWorldTransform(tc)
                            p_world = vp._compute_prim_pivot_world_position(prim, world_mat)
                            vp.gizmo.world_position = p_world if p_world is not None else world_mat.ExtractTranslation()
                            vp.gizmo.set_transform(np.array(world_mat, dtype=np.float32), pivot_world_pos=p_world)
                    except Exception as _exc:
                        _LOGGER.debug("Multi-viewport gizmo sync failed on %s: %s", prim_path, _exc)
                vp.update()

    def _on_viewport_prim_transform_committed(self, prim_path: str, *args):
        if len(args) == 6:
            old_pos, old_rot, old_scale, new_pos, new_rot, new_scale = args
        elif len(args) == 3:
            new_pos, new_rot, new_scale = args
            old_pos = getattr(self.viewport_3d, "_gizmo_drag_start_pos", new_pos)
            old_rot = getattr(self.viewport_3d, "_gizmo_drag_start_rot", new_rot)
            old_scale = getattr(self.viewport_3d, "_gizmo_drag_start_scale", new_scale)
        else:
            return

        node = self._find_node_for_prim_path(prim_path)
        if node and self.undo_stack:
            from usd_composer.core.undo import TransformNodeCommand
            old_xf = (old_pos, old_rot, old_scale)
            new_xf = (new_pos, new_rot, new_scale)
            self.undo_stack.push(TransformNodeCommand(node, old_xf, new_xf, main_window=self))
        elif node:
            t_val = (float(new_pos[0]), float(new_pos[1]), float(new_pos[2]))
            r_val = (float(new_rot[0]), float(new_rot[1]), float(new_rot[2]))
            s_val = (float(new_scale[0]), float(new_scale[1]), float(new_scale[2]))

            if "position" in node.parameters:
                node.set_param_value("position", t_val, mark_dirty=True)
            elif "translate" in node.parameters:
                node.set_param_value("translate", t_val, mark_dirty=True)
            if "rotation" in node.parameters:
                node.set_param_value("rotation", r_val, mark_dirty=True)
            elif "rotate" in node.parameters:
                node.set_param_value("rotate", r_val, mark_dirty=True)
            if "scale" in node.parameters:
                node.set_param_value("scale", s_val, mark_dirty=True)

            self.graph._mark_node_and_downstream_dirty(node.id)
            self._cook_graph()

    def _refresh_ui_after_undo(self, target_node: Optional[BaseNode] = None, skip_param_panel: bool = False):
        """Called by undo/redo commands to synchronize all UI views after state change."""
        if not skip_param_panel:
            for inst in self.workspace.get_instances_by_type("parameters"):
                panel: ParameterPanel = inst.widget
                if panel is None or not shiboken6.isValid(panel):
                    continue
                if panel.current_node and (not target_node or getattr(panel.current_node, "id", None) == target_node.id):
                    panel.sync_from_node()
        for inst in self.workspace.get_instances_by_type("viewport"):
            vp: HydraViewport = inst.widget
            if vp is None or not shiboken6.isValid(vp):
                continue
            if vp.selected_prim_path:
                vp._sync_gizmo_from_stage()
            vp.update()

    def _open_ocio_editor(self):
        from usd_composer.ui.color_management import OCIOEditorDialog
        dlg = OCIOEditorDialog(self)
        dlg.rules_applied.connect(self._on_ocio_rules_applied)
        dlg.exec()

    def _on_ocio_rules_applied(self):
        for inst in self.workspace.get_instances_by_type("viewport"):
            vp: HydraViewport = inst.widget
            vp._on_ocio_rules_applied()

    def _cook_viewport_fast(self, changed_node_id: Optional[str] = None, material_only: bool = False):
        if not self.graph.display_node_id:
            return
        if changed_node_id:
            self.graph._mark_node_and_downstream_dirty(changed_node_id)
        stage = self.evaluator.evaluate_to_node(
            target_node_id=self.graph.display_node_id,
            time_code=self.transport_bar.current_frame,
        )
        for inst in self.workspace.get_instances_by_type("viewport"):
            vp: HydraViewport = inst.widget
            if material_only:
                vp.set_stage(stage, material_only=True)
            else:
                vp.set_stage(stage)

    def _on_undo_stack_changed(self, idx: int):
        """Called whenever an undo or redo step executes, syncing graph and viewport."""
        if getattr(self, "_undo_cmd_handled_cook", False):
            self._undo_cmd_handled_cook = False
            return
        # If any ParameterPanel is inspecting a ShaderNodeInstance/MaterialBuilder, dirty its MaterialLibraryNode
        from usd_composer.core.material_network import MaterialBuilder, ShaderNodeInstance
        for p_inst in self.workspace.get_instances_by_type("parameters"):
            pw = p_inst.widget
            cur = getattr(pw, "current_node", None) if pw else None
            if isinstance(cur, (MaterialBuilder, ShaderNodeInstance)):
                if hasattr(pw, "refresh_driven_inputs"):
                    pw.refresh_driven_inputs()
                for m_inst in self.workspace.get_instances_by_type("node_editor"):
                    ne = m_inst.widget
                    mnet = getattr(ne, "material_panel", None) if ne else None
                    lib = getattr(mnet, "current_library_node", None) if mnet else None
                    if lib is not None:
                        lib.mark_dirty()
                        self.graph._mark_node_and_downstream_dirty(lib.id)
                        ne.refresh_from_library()
        if any(getattr(n, "is_dirty", False) for n in self.graph.nodes.values()):
            self._cook_graph()
        self._refresh_ui_after_undo()

    def _schedule_displacement_interactive_cook(self, gnode_id: str):
        """Coalesces rapid interactive displacement slider drags into ~60 Hz mesh+BVH updates."""
        self._disp_scrub_pending_gid = gnode_id
        timer = getattr(self, "_disp_scrub_timer", None)
        if timer is None:
            from PySide6.QtCore import QObject, QTimer
            parent = self if isinstance(self, QObject) else None
            timer = QTimer(parent)
            timer.setSingleShot(True)
            timer.setInterval(16)
            timer.timeout.connect(self._flush_displacement_interactive_cook)
            self._disp_scrub_timer = timer
        if not timer.isActive():
            timer.start()

    def _flush_displacement_interactive_cook(self):
        gid = getattr(self, "_disp_scrub_pending_gid", None)
        self._disp_scrub_pending_gid = None
        if gid:
            self._cook_viewport_fast(gid, material_only=False)

    def _on_parameter_interactive_changed(self, node_id: str, param_name: str, value: object):
        node = self.graph.get_node(node_id)
        if not node:
            from usd_composer.core.material_network import builder_is_displacement_driven
            # Handle interactive slider/color scrubbing on MaterialBuilder / ShaderNodeInstance
            for gnode in self.graph.nodes.values():
                if getattr(gnode, "node_type", "") != "material_library":
                    continue
                mnet = getattr(gnode, "material_network", None)
                if mnet is None:
                    continue
                owning_builder = mnet.builders.get(node_id)
                target_obj = owning_builder
                if target_obj is None:
                    for b in mnet.builders.values():
                        if node_id in b.nodes:
                            owning_builder = b
                            target_obj = b.nodes[node_id]
                            break
                if target_obj is not None:
                    try:
                        target_obj.set_param_value(param_name, value, mark_dirty=False)
                        gnode.mark_dirty()
                        self.graph._mark_node_and_downstream_dirty(gnode.id)
                        if builder_is_displacement_driven(owning_builder, target_obj):
                            self._schedule_displacement_interactive_cook(gnode.id)
                        else:
                            self._cook_viewport_fast(gnode.id, material_only=True)
                    except Exception as _exc:
                        _LOGGER.warning("MaterialNetwork interactive param sync failed for '%s': %s", param_name, _exc)
                    return
            return
        node.set_param_value(param_name, value, mark_dirty=False)

        # Sync any coupled parameters (e.g. Camera focal_length / fov) silently in ParameterPanel
        updates = node.sync_coupled_parameters(param_name, value)
        if updates:
            for inst in self.workspace.get_instances_by_type("parameters"):
                panel = inst.widget
                if panel.current_node and panel.current_node.id == node.id:
                    for u_name, u_val in updates.items():
                        w = panel.param_widgets.get(u_name)
                        if w is not None:
                            sync_widget_value(w, u_val)

        target_paths = node.get_target_prim_paths()
        prim_path = target_paths[0] if target_paths else None
        if not prim_path:
            raw_path = (
                node.get_evaluated_param_value("prim_path")
                or node.get_evaluated_param_value("prim_paths")
                or node.get_param_value("prim_path")
                or node.get_param_value("prim_paths")
            )
            prim_path = str(raw_path).split()[0] if raw_path else None

        viewports = [inst.widget for inst in self.workspace.get_instances_by_type("viewport")]
        param_panels = [inst.widget for inst in self.workspace.get_instances_by_type("parameters")]
        if node.apply_interactive_viewport_sync(param_name, value, viewports, param_panels):
            return

        is_xform = param_name in ("position", "rotation", "scale", "translate", "rotate", "rotation_y")
        if prim_path and is_xform:
            p_val, r_val, s_val = node.get_transform_values()
            p_val = p_val or (0, 0, 0)
            r_val = r_val or (0, 0, 0)
            s_val = s_val or (1, 1, 1)

            if param_name in ("position", "translate") and isinstance(value, (list, tuple)) and len(value) >= 3:
                p_val = value
            elif param_name == "rotation_y":
                r_val = (r_val[0], float(value), r_val[2])
            elif param_name in ("rotation", "rotate") and isinstance(value, (list, tuple)) and len(value) >= 3:
                r_val = value
            elif param_name == "scale" and isinstance(value, (list, tuple)) and len(value) >= 3:
                s_val = value

            pos = Gf.Vec3d(float(p_val[0]), float(p_val[1]), float(p_val[2]))
            rot = Gf.Vec3d(float(r_val[0]), float(r_val[1]), float(r_val[2]))
            scale = Gf.Vec3d(float(s_val[0]), float(s_val[1]), float(s_val[2]))

            for inst in self.workspace.get_instances_by_type("viewport"):
                vp: HydraViewport = inst.widget
                if vp.stage:
                    vp._apply_interactive_transform(pos, rot, scale, target_prim_path=prim_path)
                vp.update()
            return

        # Fast-path viewport update for other parameters without rebuilding ASCII/Tree/Layers/Details inspectors
        self._cook_viewport_fast(changed_node_id=node.id)
