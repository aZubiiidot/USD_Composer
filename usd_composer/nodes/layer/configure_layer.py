"""
Houdini Solaris Configure Layer LOP node for USD Composer.
Configures layer metadata (Save Path, Default Primitive, Comment, Time range, Up Axis,
Meters per Unit, Color Management, Render Settings, Custom Data, Stage Variables),
root-layer mirroring, flattening, and Start New Layer / Explicit Save Control.
"""

from typing import Any, Optional, Tuple
from pxr import Usd, Sdf, UsdGeom, Vt
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, register_node


def _parse_typed_value(type_name: str, raw_val: Any) -> Any:
    s = str(raw_val if raw_val is not None else "").strip()
    if type_name == "Float":
        try:
            return float(s or 0.0)
        except ValueError:
            return 0.0
    if type_name == "Integer":
        try:
            return int(float(s or 0))
        except ValueError:
            return 0
    if type_name == "Boolean":
        return s.lower() in ("1", "true", "yes", "on")
    if type_name == "Asset Path":
        return Sdf.AssetPath(s)
    if type_name == "Asset Path Array":
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return [Sdf.AssetPath(p) for p in parts]
    if type_name in ("String Array", "Token Array", "Path Expression Array"):
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return Vt.StringArray(parts) if type_name == "String Array" else Vt.TokenArray(parts)
    return s


@register_node
class ConfigureLayerNode(BaseNode):
    node_type = "configure_layer"
    nice_name = "Configure Layer"
    category = "Layer"
    description = "Configures USD layer metadata, Save Path, customData, stage variables, and layer stack behavior."

    _ENABLE_FOR_PARAM = {
        "save_path": "enable_save_path",
        "default_prim": "enable_default_prim",
        "comment": "enable_comment",
        "start_time": "enable_start_time",
        "end_time": "enable_end_time",
        "time_codes_per_second": "enable_time_codes_per_second",
        "frames_per_second": "enable_frames_per_second",
        "up_axis": "enable_up_axis",
        "meters_per_unit": "enable_meters_per_unit",
    }

    def _init_parameters(self):
        # Toggle + value pairs (all disabled by default, matching Houdini Solaris)
        self.add_parameter(Parameter("enable_save_path", "Enable Save Path", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("save_path", "Save Path", ParamType.FILE_SAVE, "", enable_param="enable_save_path"))

        self.add_parameter(Parameter("enable_default_prim", "Enable Default Primitive", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("default_prim", "Default Primitive", ParamType.PRIM_PATH, "", enable_param="enable_default_prim"))

        self.add_parameter(Parameter("enable_comment", "Enable Comment", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("comment", "Comment", ParamType.STRING, "", enable_param="enable_comment"))

        self.add_parameter(Parameter("enable_start_time", "Enable Start Time", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("start_time", "Start Time", ParamType.FLOAT, 1.0, enable_param="enable_start_time"))

        self.add_parameter(Parameter("enable_end_time", "Enable End Time", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("end_time", "End Time", ParamType.FLOAT, 240.0, enable_param="enable_end_time"))

        self.add_parameter(Parameter("enable_time_codes_per_second", "Enable Time Codes per Second", ParamType.BOOL, False, hidden=True))
        self.add_parameter(Parameter("time_codes_per_second", "Time Codes per Second", ParamType.FLOAT, 24.0, enable_param="enable_time_codes_per_second"))

        self.add_parameter(Parameter("enable_frames_per_second", "Enable Frames per Second", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "frames_per_second", "Frames per Second", ParamType.FLOAT, 24.0,
                enable_param="enable_frames_per_second", separator_after=True,
            )
        )

        self.add_parameter(Parameter("enable_up_axis", "Enable Up Axis", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter("up_axis", "Up Axis", ParamType.CHOICE, "Z Axis", options=["Y Axis", "Z Axis"], enable_param="enable_up_axis")
        )

        self.add_parameter(Parameter("enable_meters_per_unit", "Enable Meters per Unit", ParamType.BOOL, False, hidden=True))
        self.add_parameter(
            Parameter(
                "meters_per_unit", "Meters per Unit", ParamType.FLOAT, 0.01,
                min_value=0.0001, step=0.01, enable_param="enable_meters_per_unit", separator_after=True,
            )
        )

        # Multiparms
        self.add_parameter(
            Parameter("custom_data", "Custom Data Count", ParamType.MULTIPARM, [], widget_hint="typed_kv", multiparm_item_label="Custom Data")
        )
        self.add_parameter(
            Parameter("stage_variables", "Stage Variable Count", ParamType.MULTIPARM, [], widget_hint="typed_kv", multiparm_item_label="Stage Variable")
        )

        # Layer stack / Flatten options
        self.add_parameter(
            Parameter("also_set_on_root", "Also Set Metadata on Stage Root Layer", ParamType.BOOL, True, inline=True)
        )
        self.add_parameter(
            Parameter(
                "flatten_input",
                "Flatten Input",
                ParamType.CHOICE,
                "Do not Flatten",
                options=["Do not Flatten", "Flatten Input Layer", "Flatten All Layers"],
            )
        )
        self.add_parameter(Parameter("start_new_layer", "Start New Layer", ParamType.BOOL, False, inline=True))
        self.add_parameter(
            Parameter(
                "set_input_explicit", "Set Input Active Layer to Explicit", ParamType.BOOL, True,
                inline=True, enabled_when_param="start_new_layer",
            )
        )

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        if name == "up_axis":
            if str(value) == "Y":
                value = "Y Axis"
            elif str(value) == "Z":
                value = "Z Axis"
        super().set_param_value(name, value, mark_dirty=mark_dirty)
        en_key = self._ENABLE_FOR_PARAM.get(name)
        if en_key and en_key in self.parameters and not getattr(self, "_ui_updating", False):
            self.parameters[en_key].set_value_silent(True)

    def _prepare_output_stage(
        self,
        in_stage: Optional[Usd.Stage],
    ) -> Tuple[Usd.Stage, Sdf.Layer]:
        flatten_mode = self.get_param_value("flatten_input", "Do not Flatten")
        start_new = bool(self.get_param_value("start_new_layer", False))
        set_input_explicit = bool(self.get_param_value("set_input_explicit", True))

        if in_stage is not None and flatten_mode == "Flatten All Layers":
            flat_layer = in_stage.Flatten()
            root_layer = Sdf.Layer.CreateAnonymous(f"Root_layer_{self.name}")
            if start_new:
                new_layer = Sdf.Layer.CreateAnonymous(f"/stage/{self.name}")
                root_layer.subLayerPaths.append(new_layer.identifier)
                root_layer.subLayerPaths.append(flat_layer.identifier)
                stage = Usd.Stage.Open(root_layer)
                self.copy_stage_metadata(in_stage, stage)
                self.copy_stage_session_state(in_stage, stage)
                stage.SetEditTarget(Usd.EditTarget(new_layer))
                return stage, new_layer
            root_layer.subLayerPaths.append(flat_layer.identifier)
            stage = Usd.Stage.Open(root_layer)
            self.copy_stage_metadata(in_stage, stage)
            self.copy_stage_session_state(in_stage, stage)
            stage.SetEditTarget(Usd.EditTarget(flat_layer))
            return stage, flat_layer

        if in_stage is not None and flatten_mode == "Flatten Input Layer":
            in_root = in_stage.GetRootLayer()
            flat_layer = Sdf.Layer.CreateAnonymous(f"/stage/{self.name}_flat")
            flat_layer.TransferContent(in_stage.GetEditTarget().GetLayer())
            root_layer = Sdf.Layer.CreateAnonymous(f"Root_layer_{self.name}")
            for sub in in_root.subLayerPaths:
                if sub != in_stage.GetEditTarget().GetLayer().identifier:
                    root_layer.subLayerPaths.append(sub)
            root_layer.subLayerPaths.insert(0, flat_layer.identifier)
            stage = Usd.Stage.Open(root_layer)
            self.copy_stage_metadata(in_stage, stage)
            self.copy_stage_session_state(in_stage, stage)
            stage.SetEditTarget(Usd.EditTarget(flat_layer))
            return stage, flat_layer

        if in_stage is not None and not start_new:
            # Clone incoming active layer via create_layer_and_stage for DAG immutability
            return self.create_layer_and_stage(in_stage, start_new_layer=False)

        # Start New Layer = True (or no in_stage)
        stage, layer = self.create_layer_and_stage(in_stage, start_new_layer=bool(in_stage is not None and start_new))
        if in_stage is not None and start_new and set_input_explicit:
            cd = dict(layer.customLayerData or {})
            cd["saveControl"] = "Explicit"
            cd["HoudiniSaveControl"] = "Explicit"
            layer.customLayerData = cd
        return stage, layer

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer = self._prepare_output_stage(in_stage)

        root_layer = stage.GetRootLayer()
        also_root = bool(self.get_param_value("also_set_on_root", True))
        target_layers = [layer]
        if also_root and root_layer != layer:
            target_layers.append(root_layer)

        # 1. Save Path (authored on active layer)
        if self.get_param_value("enable_save_path", False):
            sp = str(self.get_param_value("save_path", "") or "").strip().replace("\\", "/")
            if sp:
                cd = dict(layer.customLayerData or {})
                cd["saveControl"] = "Explicit"
                cd["savePath"] = sp
                cd["HoudiniSaveControl"] = "Explicit"
                cd["HoudiniSavePath"] = sp
                layer.customLayerData = cd

        # 2. Default Primitive
        if self.get_param_value("enable_default_prim", False):
            dp_str = str(self.get_param_value("default_prim", "") or "").strip()
            if dp_str:
                p_norm = dp_str if dp_str.startswith("/") else "/" + dp_str
                prim = stage.GetPrimAtPath(Sdf.Path(p_norm)) if Sdf.Path.IsValidPathString(p_norm) else None
                if prim and prim.IsValid():
                    stage.SetDefaultPrim(prim)
                    dp_val = root_layer.defaultPrim
                    if dp_val:
                        layer.defaultPrim = dp_val
                else:
                    dp_name = dp_str.strip("/").split("/")[0]
                    if dp_name:
                        for lyr in target_layers:
                            lyr.defaultPrim = dp_name

        # 3. Comment
        if self.get_param_value("enable_comment", False):
            cmt = str(self.get_param_value("comment", "") or "")
            for lyr in target_layers:
                lyr.comment = cmt

        # 4. Time Range & FPS
        if self.get_param_value("enable_start_time", False):
            st_val = self.get_param_value("start_time", 1.0)
            st = float(1.0 if st_val is None else st_val)
            for lyr in target_layers:
                lyr.startTimeCode = st

        if self.get_param_value("enable_end_time", False):
            et_val = self.get_param_value("end_time", 240.0)
            et = float(240.0 if et_val is None else et_val)
            for lyr in target_layers:
                lyr.endTimeCode = et

        if self.get_param_value("enable_time_codes_per_second", False):
            tcps_val = self.get_param_value("time_codes_per_second", 24.0)
            tcps = float(24.0 if tcps_val is None else tcps_val)
            for lyr in target_layers:
                lyr.timeCodesPerSecond = tcps

        if self.get_param_value("enable_frames_per_second", False):
            fps_val = self.get_param_value("frames_per_second", 24.0)
            fps = float(24.0 if fps_val is None else fps_val)
            for lyr in target_layers:
                lyr.framesPerSecond = fps

        # 5. Up Axis & Meters Per Unit
        if self.get_param_value("enable_up_axis", False):
            ua = str(self.get_param_value("up_axis", "Z Axis"))
            tok = UsdGeom.Tokens.y if ua.startswith("Y") else UsdGeom.Tokens.z
            for lyr in target_layers:
                lyr.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, tok)

        if self.get_param_value("enable_meters_per_unit", False):
            mpu_val = self.get_param_value("meters_per_unit", 0.01)
            mpu = float(0.01 if mpu_val is None else mpu_val)
            for lyr in target_layers:
                lyr.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, mpu)

        # 6. Custom Data multiparm
        custom_entries = self.get_param_value("custom_data", []) or []
        if custom_entries:
            for lyr in target_layers:
                cd = dict(lyr.customLayerData or {})
                for entry in custom_entries:
                    if isinstance(entry, dict):
                        cname = str(entry.get("name", "") or "").strip()
                        if cname:
                            cd[cname] = _parse_typed_value(entry.get("type", "String"), entry.get("value", ""))
                lyr.customLayerData = cd

        # 8. Stage Variables (expressionVariables) multiparm
        var_entries = self.get_param_value("stage_variables", []) or []
        if var_entries:
            for lyr in target_layers:
                evars = dict(getattr(lyr, "expressionVariables", {}) or {})
                for entry in var_entries:
                    if isinstance(entry, dict):
                        vname = str(entry.get("name", "") or "").strip()
                        if vname:
                            evars[vname] = _parse_typed_value(entry.get("type", "String"), entry.get("value", ""))
                if hasattr(lyr, "expressionVariables"):
                    lyr.expressionVariables = evars

        return stage, layer
