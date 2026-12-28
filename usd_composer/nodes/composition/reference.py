"""
Houdini Solaris Reference LOP node for USD Composer.
Features dual inputs (single primary stage input + multi-input for upstream stages),
File and Internal References multiparm list, Created Primitives settings, and Composition controls.
"""

import copy
import fnmatch
import glob
import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

_LOGGER = logging.getLogger(__name__)
from pxr import Usd, Sdf, Kind, Tf
from usd_composer.core.expressions import ExpressionEngine
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, NodeAction, SocketDef, register_node


def default_reference_entry() -> Dict[str, Any]:
    return {
        "enable": True,
        "paramorder": "File Pattern Evaluated Before Primitive Path",
        "action": "Create New Primitives",
        "primpath": "/$OS",
        "primcount": 1,
        "reftype": "Reference File",
        "instanceable": False,
        "filepath": "",
        "refprim": "Reference Automatically Chosen Primitive",
        "refprimpath": "",
        "timeoffset": 0.0,
        "timescale": 1.0,
    }


@register_node
class ReferenceNode(BaseNode):
    node_type = "reference"
    nice_name = "Reference"
    category = "Composition"
    description = "Authors USD References, Payloads, Inherits, or Specializes from files or upstream inputs."

    _LEGACY_ENTRY0_KEYS = {"prim_path", "asset_path", "arc_type", "target_prim_path"}

    def _init_sockets(self):
        self.inputs.append(SocketDef(name="input", socket_type="stage", multi_input=False))
        self.inputs.append(SocketDef(name="multi_inputs", socket_type="stage", multi_input=True))
        self.outputs.append(SocketDef(name="output", socket_type="stage"))

    def _init_parameters(self):
        # --- Tab: References -> Multi-input ---
        self.add_parameter(
            Parameter(
                name="multiinput_enable",
                label="Enable",
                param_type=ParamType.BOOL,
                default=True,
                category="References",
                tab="References",
                section="Multi-input",
                inline=True,
                help_text="Enable referencing stages wired into the second (multi-input) socket.",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_primpath",
                label="Primitive Path",
                param_type=ParamType.PRIM_PATH,
                default="/@sourcename",
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
                help_text="Destination primitive path for each multi-input branch. Supports @sourcename and $OS.",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_action",
                label="Action",
                param_type=ParamType.CHOICE,
                default="Create New Primitives",
                options=["Edit Existing Primitives", "Create New Primitives"],
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_primcount",
                label="Primitive Count",
                param_type=ParamType.INT,
                default=1,
                min_value=1,
                max_value=100,
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_reftype",
                label="Reference Type",
                param_type=ParamType.CHOICE,
                default="Reference Inputs",
                options=["Reference Inputs", "Payload Inputs"],
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_instanceable",
                label="Make Instanceable",
                param_type=ParamType.BOOL,
                default=False,
                category="References",
                tab="References",
                section="Multi-input",
                inline=True,
                enabled_when_param="multiinput_enable",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_refprim",
                label="Reference Primitive",
                param_type=ParamType.CHOICE,
                default="Reference Automatically Chosen Primitive",
                options=[
                    "Reference Automatically Chosen Primitive",
                    "Reference Default Primitive",
                    "Reference Specific Primitive",
                ],
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
            )
        )
        self.add_parameter(
            Parameter(
                name="multiinput_refprimpath",
                label="Reference Primitive Path",
                param_type=ParamType.STRING,
                default="",
                category="References",
                tab="References",
                section="Multi-input",
                enabled_when_param="multiinput_enable",
                enabled_when_equals=("multiinput_refprim", "Reference Specific Primitive"),
                placeholder="automaticPrim",
            )
        )

        # --- Tab: References -> File and Internal References (Multiparm) ---
        self.add_parameter(
            Parameter(
                name="references",
                label="Number of References",
                param_type=ParamType.MULTIPARM,
                default=[default_reference_entry()],
                category="References",
                tab="References",
                section="File and Internal References",
                widget_hint="reference_entries",
                multiparm_item_label="Reference",
                help_text="List of external file or first-input internal references.",
            )
        )
        self.add_parameter(
            Parameter(
                name="reload_files",
                label="Reload Files",
                param_type=ParamType.BUTTON,
                default="",
                category="References",
                tab="References",
                section="File and Internal References",
            )
        )
        self.add_parameter(
            Parameter(
                name="input_overrides",
                label="Multi-Input Overrides",
                param_type=ParamType.STRING,
                default={},
                category="References",
                tab="References",
                widget_hint="multi_input_overrides",
                help_text="Per-input overrides for multi-input connections.",
            )
        )

        # --- Tab: Created Primitives ---
        self.add_parameter(
            Parameter(
                name="prim_kind",
                label="Primitive Kind",
                param_type=ParamType.CHOICE,
                default="Automatic",
                options=["None", "Automatic", "Assembly", "Group", "Component", "Subcomponent"],
                category="Created Primitives",
                tab="Created Primitives",
                help_text="Sets the USD Kind metadata on newly created referenced primitives.",
            )
        )
        self.add_parameter(
            Parameter(
                name="parent_prim_type",
                label="Parent Primitive Type",
                param_type=ParamType.CHOICE,
                default="Xform",
                options=["None", "Xform", "Scope"],
                category="Created Primitives",
                tab="Created Primitives",
                help_text="Type assigned to newly created ancestor primitives.",
            )
        )

        # --- Tab: Composition ---
        self.add_parameter(
            Parameter(
                name="handle_missing_files",
                label="Handle Missing Files",
                param_type=ParamType.CHOICE,
                default="Error for Missing Files",
                options=[
                    "Error for Missing Files",
                    "Warn for Missing Files",
                    "Ignore Missing Files",
                    "Allow Missing Files on the Stage",
                ],
                category="Composition",
                tab="Composition",
            )
        )
        self.add_parameter(
            Parameter(
                name="preop",
                label="Pre-Operation",
                param_type=ParamType.CHOICE,
                default="No Pre-operation",
                options=[
                    "No Pre-operation",
                    "Clear Reference Edits in Active Layer",
                    "Clear All References",
                ],
                category="Composition",
                tab="Composition",
            )
        )
        self.add_parameter(
            Parameter(
                name="refop",
                label="Reference Operation",
                param_type=ParamType.CHOICE,
                default="Add as Strongest References in Prepend List",
                options=[
                    "Add as Strongest References in Prepend List",
                    "Add as Weakest References in Prepend List",
                    "Add as Strongest References in Append List",
                    "Add as Weakest References in Append List",
                    "Remove References",
                ],
                category="Composition",
                tab="Composition",
            )
        )

    def get_actions(self) -> List[NodeAction]:
        return [NodeAction(name="reload_files", label="Reload Files")]

    def get_source_asset_path(self, evaluate: bool = True) -> str:
        entries = super().get_param_value("references", [], evaluate=False) or []
        for entry in entries:
            if isinstance(entry, dict) and entry.get("enable", True):
                fp = str(entry.get("filepath", "") or "").strip()
                if fp:
                    return fp
        return ""

    def execute_action(self, action_name: str, context: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        if action_name == "reload_files":
            entries = self.get_param_value("references", []) or []
            reloaded = 0
            for entry in entries:
                fp = str(entry.get("filepath", "") or "").strip()
                if fp:
                    lyr = Sdf.Layer.Find(fp.replace("\\", "/"))
                    if lyr:
                        lyr.Reload()
                        reloaded += 1
            self.mark_dirty()
            return True, f"Reloaded {reloaded} layer(s)."
        return super().execute_action(action_name, context or {})

    # ------------------------------------------------------------------
    # Legacy parameter mapping (prim_path, asset_path, arc_type, target_prim_path)
    # ------------------------------------------------------------------
    def _ensure_first_entry(self) -> List[Dict[str, Any]]:
        entries = self.get_param_value("references", None)
        if not isinstance(entries, list) or len(entries) == 0:
            entries = [default_reference_entry()]
        else:
            entries = copy.deepcopy(entries)
        return entries

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        if name in self._LEGACY_ENTRY0_KEYS:
            entries = self._ensure_first_entry()
            entry0 = entries[0]
            if name == "prim_path":
                entry0["primpath"] = value
            elif name == "asset_path":
                entry0["filepath"] = value
            elif name == "arc_type":
                entry0["reftype"] = "Payload File" if str(value) == "Payload" else "Reference File"
            elif name == "target_prim_path":
                entry0["refprimpath"] = value
                if str(value or "").strip():
                    entry0["refprim"] = "Reference Specific Primitive"
                else:
                    entry0["refprim"] = "Reference Automatically Chosen Primitive"
            super().set_param_value("references", entries, mark_dirty=mark_dirty)
            return
        super().set_param_value(name, value, mark_dirty=mark_dirty)

    def get_param_value(self, name: str, default: Any = None, evaluate: bool = True) -> Any:
        if name in self._LEGACY_ENTRY0_KEYS:
            entries = super().get_param_value("references", [], evaluate=False)
            entry0 = entries[0] if isinstance(entries, list) and entries else {}
            if name == "prim_path":
                raw = str(entry0.get("primpath", "/$OS") or "/$OS")
                if evaluate and "$" in raw:
                    from usd_composer.core.expressions import ExpressionEngine
                    return ExpressionEngine.resolve(raw, self, getattr(self, "graph", None))
                return raw
            if name == "asset_path":
                raw = str(entry0.get("filepath", "") or "")
                if evaluate and "$" in raw:
                    from usd_composer.core.expressions import ExpressionEngine
                    return ExpressionEngine.resolve(raw, self, getattr(self, "graph", None))
                return raw
            if name == "arc_type":
                rt = entry0.get("reftype", "Reference File")
                return "Payload" if "Payload" in rt else "Reference"
            if name == "target_prim_path":
                return entry0.get("refprimpath", "")
        return super().get_param_value(name, default, evaluate=evaluate)

    def _compute_multi_input_specs(self) -> List[Tuple[str, str, str, int, str, str, bool]]:
        """
        Compute normalized `(src_id, src_name, raw_tpl, cnt, ref_mode, ref_p, group_under_container)`
        for incoming `multi_inputs` connections without touching USD stages.
        """
        mi_primpath_tpl = str(self.get_param_value("multiinput_primpath", "/@sourcename") or "")
        mi_count_default = max(1, int(self.get_param_value("multiinput_primcount", 1) or 1))
        mi_refprim = self.get_param_value("multiinput_refprim", "Reference Automatically Chosen Primitive")
        mi_refprimpath_default = str(self.get_param_value("multiinput_refprimpath", "") or "")
        overrides = self.get_param_value("input_overrides", {}) or {}
        if not isinstance(overrides, dict):
            overrides = {}

        meta = getattr(self, "_multi_input_meta", {}).get("multi_inputs", [])
        graph = getattr(self, "graph", None)
        if not meta and graph is not None:
            meta = []
            for conn in graph.get_incoming_connections(self.id):
                if conn.target_input == "multi_inputs":
                    src_node = graph.get_node(conn.source_node_id)
                    meta.append(
                        (conn.source_node_id, src_node.name if src_node else conn.source_node_id)
                    )

        total_inputs = len(meta)
        specs: List[Tuple[str, str, str, int, str, str, bool]] = []
        for m_idx, (src_id, src_name) in enumerate(meta):
            ov = overrides.get(src_id, {}) if isinstance(overrides.get(src_id), dict) else {}
            tpl = str(ov.get("primpath") or mi_primpath_tpl or "")
            cnt = max(1, int(ov.get("primcount") or mi_count_default))
            ref_p = str(ov.get("refprimpath") or mi_refprimpath_default or "")
            ref_mode = "Reference Specific Primitive" if ov.get("refprimpath") else mi_refprim
            has_source_tok = "@sourcename" in tpl
            group_under_container = total_inputs > 1 and not has_source_tok
            specs.append((src_id, src_name or f"input{m_idx + 1}", tpl, cnt, ref_mode, ref_p, group_under_container))
        return specs

    @staticmethod
    def _sanitize_child_name(name: str, fallback: str = "input") -> str:
        ident = Tf.MakeValidIdentifier(str(name or fallback))
        return ident or fallback

    def get_target_prim_paths(self, evaluate: bool = True) -> List[str]:
        out: List[str] = []
        if bool(self.get_param_value("multiinput_enable", True)):
            cached_multi = getattr(self, "_last_multi_target_paths", None)
            if cached_multi and not self.is_dirty and evaluate:
                for p in cached_multi:
                    if p and p not in out:
                        out.append(p)
            else:
                specs = self._compute_multi_input_specs()
                used_subpaths: Set[str] = set()
                for m_idx, (_sid, src_name, tpl, cnt, _rm, _rp, group_under_container) in enumerate(specs):
                    for c_idx in range(cnt):
                        base = self._expand_path_tokens(tpl, sourcename=src_name, idx=c_idx, count=cnt)
                        if not base:
                            continue
                        if group_under_container:
                            slug = self._sanitize_child_name(src_name, f"input{m_idx + 1}")
                            dest = f"{base}/{slug}"
                            if dest in used_subpaths:
                                dest = f"{base}/{slug}_{m_idx + 1}"
                        else:
                            dest = base
                        used_subpaths.add(dest)
                        if dest not in out:
                            out.append(dest)

        entries = super().get_param_value("references", [], evaluate=False)
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict) or not entry.get("enable", True):
                    continue
                reftype = entry.get("reftype", "Reference File")
                fp = str(entry.get("filepath", "") or "").strip()
                if reftype in ("Reference File", "Payload File") and not fp:
                    continue
                raw = str(entry.get("primpath", "/$OS") or "/$OS").strip()
                if evaluate and "$" in raw:
                    from usd_composer.core.expressions import ExpressionEngine
                    raw = ExpressionEngine.resolve(raw, self, getattr(self, "graph", None))
                if raw and raw not in out:
                    out.append(raw)
        if not out:
            entries_raw = super().get_param_value("references", [], evaluate=False) or []
            has_legacy_asset = bool(
                entries_raw
                and isinstance(entries_raw[0], dict)
                and str(entries_raw[0].get("filepath", "") or "").strip()
            )
            if has_legacy_asset:
                p = self.get_param_value("prim_path", "/$OS", evaluate=evaluate)
                if p:
                    out.append(str(p).strip())
        return out

    def from_dict(self, data: dict):
        super().from_dict(data)
        saved_params = data.get("parameters", {})
        for k in ("prim_path", "asset_path", "arc_type", "target_prim_path"):
            if k in saved_params and isinstance(saved_params[k], dict) and "value" in saved_params[k]:
                self.set_param_value(k, saved_params[k]["value"])

    # ------------------------------------------------------------------
    # Path & USD Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_target_prim_path(
        layer_or_path: Any,
        ref_mode: str,
        explicit_target: str,
    ) -> Sdf.Path:
        if ref_mode == "Reference Specific Primitive":
            t_str = (explicit_target or "").strip()
            if t_str:
                if not t_str.startswith("/"):
                    t_str = "/" + t_str
                try:
                    if Sdf.Path.IsValidPathString(t_str):
                        return Sdf.Path(t_str)
                except Exception as _exc:
                    _LOGGER.debug("Invalid reference target path '%s': %s", t_str, _exc)
            return Sdf.Path.emptyPath

        try:
            ref_layer = (
                layer_or_path
                if isinstance(layer_or_path, Sdf.Layer)
                else Sdf.Layer.FindOrOpen(str(layer_or_path))
            )
            if ref_layer:
                if ref_layer.HasDefaultPrim() and ref_layer.defaultPrim:
                    return Sdf.Path.emptyPath
                if ref_mode == "Reference Automatically Chosen Primitive":
                    root_prims = ref_layer.rootPrims
                    if root_prims:
                        return root_prims[0].path
        except Exception as _exc:
            _LOGGER.warning("Reference layer resolution failed for %s: %s", layer_or_path, _exc)
        return Sdf.Path.emptyPath

    @staticmethod
    def _resolve_stage_target_paths(
        src_stage: Optional[Usd.Stage],
        ref_mode: str,
        explicit_target: str,
    ) -> List[Sdf.Path]:
        """Resolve one or more valid target prim paths on `src_stage` without returning empty unresolved paths."""
        if ref_mode == "Reference Specific Primitive":
            rp = (explicit_target or "").strip()
            if rp:
                if not rp.startswith("/"):
                    rp = "/" + rp
                try:
                    if Sdf.Path.IsValidPathString(rp):
                        return [Sdf.Path(rp)]
                except Exception as _exc:
                    _LOGGER.debug("Invalid stage target path '%s': %s", rp, _exc)
            return []

        if src_stage is None:
            return []

        stage_children = [c for c in src_stage.GetPseudoRoot().GetChildren() if c.IsValid()]
        src_root = src_stage.GetRootLayer()
        has_root_dp = bool(src_root.defaultPrim) and src_stage.GetDefaultPrim().IsValid()

        if ref_mode == "Reference Default Primitive":
            if has_root_dp:
                return [Sdf.Path.emptyPath]
            return [c.GetPath() for c in stage_children]

        # "Reference Automatically Chosen Primitive"
        if len(stage_children) > 1:
            return [c.GetPath() for c in stage_children]
        if has_root_dp:
            return [Sdf.Path.emptyPath]
        if stage_children:
            return [stage_children[0].GetPath()]
        return []

    @staticmethod
    def _resolve_stage_target_path(
        src_stage: Optional[Usd.Stage],
        ref_mode: str,
        explicit_target: str,
    ) -> Sdf.Path:
        """Resolves target Sdf.Path on an open composed Usd.Stage (1st input or multi-input)."""
        paths = ReferenceNode._resolve_stage_target_paths(src_stage, ref_mode, explicit_target)
        return paths[0] if paths else Sdf.Path.emptyPath

    def _expand_path_tokens(
        self,
        raw_path: str,
        sourcename: str = "",
        filename: str = "",
        idx: int = 0,
        count: int = 1,
        asset_path: str = "",
    ) -> str:
        res = str(raw_path or "").strip()
        res = res.replace("`@sourcename`", sourcename).replace("@sourcename", sourcename)
        res = res.replace("`@filename`", filename).replace("@filename", filename)
        res = res.replace("/$OS", f"/{self.name}").replace("$OS", self.name)
        if "$DEFAULTPRIMITIVE" in res and asset_path:
            dp_name = ""
            try:
                lyr = Sdf.Layer.FindOrOpen(asset_path)
                if lyr and lyr.defaultPrim:
                    dp_name = str(lyr.defaultPrim)
            except Exception as _exc:
                _LOGGER.debug("Failed reading defaultPrim from %s: %s", asset_path, _exc)
            if dp_name:
                res = res.replace("$DEFAULTPRIMITIVE", dp_name)
        if "$" in res:
            from usd_composer.core.expressions import ExpressionEngine
            res = str(ExpressionEngine.resolve(res, self, getattr(self, "graph", None)) or "")
        while "//" in res:
            res = res.replace("//", "/")
        if not res:
            return ""
        if not res.startswith("/"):
            res = "/" + res
        if count > 1:
            res = f"{res}{idx + 1}"
        return res

    @staticmethod
    def _list_position_from_refop(refop: str) -> Optional[Usd.ListPosition]:
        mapping = {
            "Add as Strongest References in Prepend List": Usd.ListPositionFrontOfPrependList,
            "Add as Weakest References in Prepend List": Usd.ListPositionBackOfPrependList,
            "Add as Strongest References in Append List": Usd.ListPositionFrontOfAppendList,
            "Add as Weakest References in Append List": Usd.ListPositionBackOfAppendList,
        }
        return mapping.get(refop)

    def _resolve_existing_prims_by_pattern(self, stage: Usd.Stage, pattern_str: str) -> List[Usd.Prim]:
        """Expands space-separated paths or wildcard patterns against existing stage prims."""
        tokens = [t.strip() for t in str(pattern_str or "").split() if t.strip()]
        if not tokens:
            return []
        matched: List[Usd.Prim] = []
        seen: Set[str] = set()
        has_wildcards = any(any(ch in tok for ch in ("*", "?", "[")) for tok in tokens)
        if not has_wildcards:
            for tok in tokens:
                p_str = tok if tok.startswith("/") else "/" + tok
                prim = stage.GetPrimAtPath(p_str)
                if prim.IsValid() and not prim.IsInstanceProxy() and p_str not in seen:
                    seen.add(p_str)
                    matched.append(prim)
            return matched

        norm_tokens = [t if t.startswith("/") else "/" + t for t in tokens]
        for prim in stage.Traverse():
            if prim.IsInstanceProxy():
                continue
            p_str = prim.GetPath().pathString
            if p_str not in seen and any(fnmatch.fnmatch(p_str, pat) for pat in norm_tokens):
                seen.add(p_str)
                matched.append(prim)
        return matched

    def _prepare_target_prims(
        self,
        stage: Usd.Stage,
        in_stage: Optional[Usd.Stage],
        prim_path_str: str,
        action: str,
        parent_type: str,
        kind_token: str,
    ) -> List[Usd.Prim]:
        if not prim_path_str or prim_path_str == "/":
            return []
        if action == "Edit Existing Primitives":
            return self._resolve_existing_prims_by_pattern(stage, prim_path_str)

        try:
            valid_res = Sdf.Path.IsValidPathString(prim_path_str)
            is_valid = valid_res if isinstance(valid_res, bool) else valid_res[0]
            if not is_valid:
                return []
            sdf_prim_path = Sdf.Path(prim_path_str)
            if not sdf_prim_path.IsAbsolutePath() or not sdf_prim_path.IsPrimPath():
                return []
        except Exception:
            return []

        # Create ancestor primitives
        ancestors: List[Sdf.Path] = []
        if sdf_prim_path.IsAbsolutePath():
            anc = sdf_prim_path.GetParentPath()
            while anc and anc.IsAbsolutePath() and anc != Sdf.Path.absoluteRootPath and not anc.isEmpty:
                ancestors.append(anc)
                anc = anc.GetParentPath()
            ancestors.reverse()

        for anc_path in ancestors:
            already_existed = in_stage is not None and in_stage.GetPrimAtPath(anc_path).IsValid()
            if not already_existed:
                anc_prim = stage.DefinePrim(anc_path)
                if parent_type and parent_type != "None":
                    anc_prim.SetTypeName(parent_type)

        prim = stage.DefinePrim(sdf_prim_path)
        if kind_token and prim.IsValid():
            Usd.ModelAPI(prim).SetKind(kind_token)
        return [prim] if prim.IsValid() else []

    def _apply_preop(self, stage: Usd.Stage, prim: Usd.Prim, preop: str, cleared_prims: Set[str]):
        p_key = prim.GetPath().pathString
        if p_key in cleared_prims:
            return
        cleared_prims.add(p_key)
        if preop == "Clear Reference Edits in Active Layer":
            prim_spec = stage.GetEditTarget().GetPrimSpecForScenePath(prim.GetPath())
            if prim_spec:
                prim_spec.referenceList.ClearEdits()
                prim_spec.payloadList.ClearEdits()
        elif preop == "Clear All References":
            prim.GetReferences().ClearReferences()
            prim.GetPayloads().ClearPayloads()

    def _apply_arc(
        self,
        prim: Usd.Prim,
        arc_kind: str,
        asset_identifier: str,
        target_sdf_path: Sdf.Path,
        layer_offset: Optional[Sdf.LayerOffset],
        refop: str,
        instanceable: bool,
    ):
        if refop == "Remove References":
            if arc_kind == "payload":
                p = Sdf.Payload(asset_identifier, target_sdf_path, layer_offset) if layer_offset else Sdf.Payload(asset_identifier, target_sdf_path)
                prim.GetPayloads().RemovePayload(p)
            elif arc_kind == "inherit":
                if not target_sdf_path.isEmpty:
                    prim.GetInherits().RemoveInherit(target_sdf_path)
            elif arc_kind == "specialize":
                if not target_sdf_path.isEmpty:
                    prim.GetSpecializes().RemoveSpecialize(target_sdf_path)
            else:
                r = Sdf.Reference(asset_identifier, target_sdf_path, layer_offset) if layer_offset else Sdf.Reference(asset_identifier, target_sdf_path)
                prim.GetReferences().RemoveReference(r)
            return

        pos = self._list_position_from_refop(refop) or Usd.ListPositionFrontOfPrependList
        if arc_kind == "payload":
            p = Sdf.Payload(asset_identifier, target_sdf_path, layer_offset) if layer_offset else Sdf.Payload(asset_identifier, target_sdf_path)
            prim.GetPayloads().AddPayload(p, position=pos)
        elif arc_kind == "inherit":
            if not target_sdf_path.isEmpty:
                prim.GetInherits().AddInherit(target_sdf_path, position=pos)
        elif arc_kind == "specialize":
            if not target_sdf_path.isEmpty:
                prim.GetSpecializes().AddSpecialize(target_sdf_path, position=pos)
        else:
            r = Sdf.Reference(asset_identifier, target_sdf_path, layer_offset) if layer_offset else Sdf.Reference(asset_identifier, target_sdf_path)
            prim.GetReferences().AddReference(r, position=pos)

        if instanceable and prim.IsValid():
            prim.SetInstanceable(True)

    @staticmethod
    def _apply_hierarchy_kinds(
        in_stage: Optional[Usd.Stage],
        prim: Usd.Prim,
        prim_kind_choice: str,
    ):
        """Authors leaf kind (if explicit) and valid bottom-up parent kinds on newly created ancestors."""
        if not prim or not prim.IsValid() or prim_kind_choice == "None":
            return

        kind_token_map = {
            "Assembly": "assembly",
            "Group": "group",
            "Component": "component",
            "Subcomponent": "subcomponent",
        }
        explicit_kind = kind_token_map.get(prim_kind_choice, "")
        if explicit_kind:
            Usd.ModelAPI(prim).SetKind(explicit_kind)
            leaf_kind = explicit_kind
        else:
            leaf_kind = Usd.ModelAPI(prim).GetKind() or ""

        if not leaf_kind or not Kind.Registry.HasKind(leaf_kind):
            return

        new_ancestors: List[Usd.Prim] = []
        has_component_above = False
        curr = prim.GetParent()
        while curr and curr.IsValid() and not curr.IsPseudoRoot():
            existed_before = in_stage is not None and in_stage.GetPrimAtPath(curr.GetPath()).IsValid()
            if existed_before:
                anc_k = Usd.ModelAPI(curr).GetKind() or ""
                if anc_k and Kind.Registry.HasKind(anc_k) and Kind.Registry.IsA(anc_k, Kind.Tokens.component):
                    has_component_above = True
            else:
                new_ancestors.append(curr)
            curr = curr.GetParent()

        if not new_ancestors:
            return

        if Kind.Registry.IsA(leaf_kind, Kind.Tokens.subcomponent):
            for i, anc_prim in enumerate(new_ancestors):
                if i == 0 and not has_component_above:
                    Usd.ModelAPI(anc_prim).SetKind("component")
                else:
                    Usd.ModelAPI(anc_prim).SetKind("group")
        elif Kind.Registry.IsA(leaf_kind, Kind.Tokens.model):
            for anc_prim in new_ancestors:
                Usd.ModelAPI(anc_prim).SetKind("group")

    # ------------------------------------------------------------------
    # Cook / Execute
    # ------------------------------------------------------------------
    def execute(
        self,
        inputs: Dict[str, Any],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        in_stage, in_layer = inputs.get("input", (None, None))
        if self.bypass_flag:
            return in_stage, in_layer

        stage, layer = self.create_layer_and_stage(in_stage)

        parent_type = self.get_param_value("parent_prim_type", "Xform")
        prim_kind_choice = self.get_param_value("prim_kind", "Automatic")
        kind_token_map = {
            "None": "",
            "Automatic": "",
            "Assembly": "assembly",
            "Group": "group",
            "Component": "component",
            "Subcomponent": "subcomponent",
        }
        kind_token = kind_token_map.get(prim_kind_choice, "")
        missing_policy = self.get_param_value("handle_missing_files", "Error for Missing Files")
        preop = self.get_param_value("preop", "No Pre-operation")
        refop = self.get_param_value("refop", "Add as Strongest References in Prepend List")
        cleared_prims: Set[str] = set()

        # 1. Multi-input branch (2nd socket)
        multi_stages = inputs.get("multi_inputs", []) or []
        multi_meta = getattr(self, "_multi_input_meta", {}).get("multi_inputs", [])
        self._last_multi_target_paths: List[str] = []
        if self.get_param_value("multiinput_enable", True) and multi_stages:
            mi_primpath_tpl = str(self.get_param_value("multiinput_primpath", "/@sourcename") or "")
            mi_action = self.get_param_value("multiinput_action", "Create New Primitives")
            mi_count_default = max(1, int(self.get_param_value("multiinput_primcount", 1) or 1))
            mi_reftype = self.get_param_value("multiinput_reftype", "Reference Inputs")
            mi_inst = bool(self.get_param_value("multiinput_instanceable", False))
            mi_refprim = self.get_param_value("multiinput_refprim", "Reference Automatically Chosen Primitive")
            mi_refprimpath_default = str(self.get_param_value("multiinput_refprimpath", "") or "")
            overrides = self.get_param_value("input_overrides", {}) or {}
            if not isinstance(overrides, dict):
                overrides = {}

            arc_kind = "payload" if "Payload" in mi_reftype else "reference"
            valid_multi_count = sum(1 for st, _ in multi_stages if st is not None)
            used_dest_paths: Set[str] = set()

            for m_idx, (src_stage, _src_layer) in enumerate(multi_stages):
                if src_stage is None:
                    continue
                src_id, src_name = (
                    multi_meta[m_idx] if m_idx < len(multi_meta) else (f"input_{m_idx}", f"input{m_idx + 1}")
                )
                ov = overrides.get(src_id, {}) if isinstance(overrides.get(src_id), dict) else {}
                tpl = str(ov.get("primpath") or mi_primpath_tpl or "")
                cnt = max(1, int(ov.get("primcount") or mi_count_default))
                ref_p = str(ov.get("refprimpath") or mi_refprimpath_default or "")
                ref_mode = "Reference Specific Primitive" if ov.get("refprimpath") else mi_refprim

                src_root = src_stage.GetRootLayer()
                target_sdf_paths = self._resolve_stage_target_paths(src_stage, ref_mode, ref_p)
                if not target_sdf_paths:
                    continue

                has_source_tok = "@sourcename" in tpl
                group_under_container = valid_multi_count > 1 and not has_source_tok

                for c_idx in range(cnt):
                    base_dest = self._expand_path_tokens(tpl, sourcename=src_name, idx=c_idx, count=cnt)
                    if not base_dest or base_dest == "/":
                        continue

                    if group_under_container:
                        container_type = parent_type if parent_type != "None" else "Xform"
                        container_prim = stage.DefinePrim(base_dest)
                        if container_prim.IsValid() and not container_prim.GetTypeName():
                            container_prim.SetTypeName(container_type)
                        slug = self._sanitize_child_name(src_name, f"input{m_idx + 1}")
                        input_dest = f"{base_dest}/{slug}"
                        if input_dest in used_dest_paths:
                            input_dest = f"{base_dest}/{slug}_{m_idx + 1}"
                    else:
                        input_dest = base_dest
                    used_dest_paths.add(input_dest)

                    if len(target_sdf_paths) > 1:
                        # Preserve all root sibling prims under an Xform wrapper container
                        wrap_type = parent_type if parent_type != "None" else "Xform"
                        wrap_prim = stage.DefinePrim(input_dest)
                        if wrap_prim.IsValid() and not wrap_prim.GetTypeName():
                            wrap_prim.SetTypeName(wrap_type)
                        for s_idx, t_path in enumerate(target_sdf_paths):
                            child_name = self._sanitize_child_name(t_path.name, f"prim_{s_idx + 1}")
                            child_dest = f"{input_dest}/{child_name}"
                            if child_dest in used_dest_paths:
                                child_dest = f"{input_dest}/{child_name}_{s_idx + 1}"
                            used_dest_paths.add(child_dest)
                            prims = self._prepare_target_prims(stage, in_stage, child_dest, mi_action, parent_type, kind_token)
                            for prim in prims:
                                self._apply_preop(stage, prim, preop, cleared_prims)
                                self._apply_arc(prim, arc_kind, src_root.identifier, t_path, None, refop, mi_inst)
                                if mi_action == "Create New Primitives":
                                    self._apply_hierarchy_kinds(in_stage, prim, prim_kind_choice)
                                p_str = prim.GetPath().pathString
                                if p_str not in self._last_multi_target_paths:
                                    self._last_multi_target_paths.append(p_str)
                    else:
                        t_path = target_sdf_paths[0]
                        prims = self._prepare_target_prims(stage, in_stage, input_dest, mi_action, parent_type, kind_token)
                        for prim in prims:
                            self._apply_preop(stage, prim, preop, cleared_prims)
                            self._apply_arc(prim, arc_kind, src_root.identifier, t_path, None, refop, mi_inst)
                            if mi_action == "Create New Primitives":
                                self._apply_hierarchy_kinds(in_stage, prim, prim_kind_choice)
                            p_str = prim.GetPath().pathString
                            if p_str not in self._last_multi_target_paths:
                                self._last_multi_target_paths.append(p_str)

        # 2. File and Internal References (Multiparm entries)
        entries = self.get_param_value("references", []) or []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("enable", True):
                continue

            raw_primpath = str(entry.get("primpath", "/$OS") or "")
            action = entry.get("action", "Create New Primitives")
            count = max(1, int(entry.get("primcount", 1) or 1))
            reftype = entry.get("reftype", "Reference File")
            instanceable = bool(entry.get("instanceable", False))
            filepath = str(entry.get("filepath", "") or "").strip()
            if filepath and "$" in filepath:
                filepath = ExpressionEngine.resolve(filepath, self, getattr(self, "graph", None)).strip()
            refprim_mode = entry.get("refprim", "Reference Automatically Chosen Primitive")
            refprimpath = str(entry.get("refprimpath", "") or "").strip()
            raw_to = entry.get("timeoffset")
            raw_ts = entry.get("timescale")
            t_offset = 0.0 if raw_to is None else float(raw_to)
            t_scale = 1.0 if raw_ts is None else float(raw_ts)
            layer_offset = Sdf.LayerOffset(t_offset, t_scale) if (t_offset != 0.0 or t_scale != 1.0) else None

            is_file_arc = reftype in ("Reference File", "Payload File")
            if is_file_arc:
                if not filepath:
                    continue

                norm_pat = filepath.replace("\\", "/")
                has_glob = any(ch in norm_pat for ch in ("*", "?"))
                matched_files = sorted(p.replace("\\", "/") for p in glob.glob(norm_pat)) if has_glob else [norm_pat]
                if has_glob and not matched_files:
                    matched_files = [norm_pat]

                arc_kind = "payload" if reftype == "Payload File" else "reference"
                for norm_path in matched_files:
                    if not os.path.exists(norm_path) and not Sdf.Layer.Find(norm_path):
                        if missing_policy == "Error for Missing Files":
                            raise FileNotFoundError(f"Missing referenced USD file: {norm_path}")
                        elif missing_policy == "Warn for Missing Files":
                            print(f"[Reference Warning] Missing file: {norm_path}")
                            continue
                        elif missing_policy == "Ignore Missing Files":
                            continue

                    target_sdf_path = self._resolve_target_prim_path(norm_path, refprim_mode, refprimpath)
                    stem = os.path.splitext(os.path.basename(norm_path))[0]
                    for c_idx in range(count):
                        dest_path = self._expand_path_tokens(raw_primpath, filename=stem, idx=c_idx, count=count, asset_path=norm_path)
                        prims = self._prepare_target_prims(stage, in_stage, dest_path, action, parent_type, kind_token)
                        for prim in prims:
                            self._apply_preop(stage, prim, preop, cleared_prims)
                            self._apply_arc(prim, arc_kind, norm_path, target_sdf_path, layer_offset, refop, instanceable)
                            if action == "Create New Primitives":
                                self._apply_hierarchy_kinds(in_stage, prim, prim_kind_choice)
            else:
                # Internal arc from First Input: Reference / Inherit / Specialize
                if reftype == "Inherit From First Input":
                    arc_kind = "inherit"
                elif reftype == "Specialize From First Input":
                    arc_kind = "specialize"
                else:
                    arc_kind = "reference"
                target_sdf_path = self._resolve_stage_target_path(in_stage, refprim_mode, refprimpath)
                if target_sdf_path.isEmpty and in_stage is not None and in_stage.GetDefaultPrim().IsValid():
                    target_sdf_path = in_stage.GetDefaultPrim().GetPath()
                for c_idx in range(count):
                    dest_path = self._expand_path_tokens(raw_primpath, idx=c_idx, count=count)
                    prims = self._prepare_target_prims(stage, in_stage, dest_path, action, parent_type, kind_token)
                    for prim in prims:
                        self._apply_preop(stage, prim, preop, cleared_prims)
                        self._apply_arc(prim, arc_kind, "", target_sdf_path, layer_offset, refop, instanceable)
                        if action == "Create New Primitives":
                            self._apply_hierarchy_kinds(in_stage, prim, prim_kind_choice)

        self.ensure_default_prim(stage)
        return stage, layer
