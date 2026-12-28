"""
ROP USD output / export node for USD Composer.
Flattens or exports the incoming USD stage to disk.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.usd_exporter import (
    ExportOptions,
    ExportResult,
    export_usd_stage,
    normalize_save_style,
)
from usd_composer.nodes.base import BaseNode, NodeAction, register_node


@register_node
class RopUsdNode(BaseNode):
    node_type = "rop_usd"
    nice_name = "USD ROP"
    category = "Export"
    description = "Solaris-style USD export node supporting flattened stages, layer-stack flatten, Separate Layers, and frame ranges."

    def __init__(self, name: Optional[str] = None, node_id: Optional[str] = None):
        self.last_export_result: Optional[ExportResult] = None
        super().__init__(name=name, node_id=node_id)

    def get_actions(self) -> List[NodeAction]:
        return [
            NodeAction(
                name="export_to_disk",
                label="Save to Disk (ROP USD)",
                style="background-color: #e57e25; color: #161616; font-weight: bold; padding: 8px;",
            )
        ]

    def execute_action(self, action_name: str, context: Dict[str, Any]) -> Tuple[bool, str]:
        if action_name == "export_to_disk":
            ctx = context or {}
            mw = ctx.get("main_window")
            evaluator = ctx.get("evaluator") or (getattr(mw, "evaluator", None) if mw is not None else None)
            cur_frame = ctx.get("current_frame")
            if cur_frame is None and mw is not None and getattr(mw, "transport_bar", None) is not None:
                cur_frame = getattr(mw.transport_bar, "current_frame", 0.0)
            proj_path = ctx.get("project_file_path")
            if proj_path is None and mw is not None and getattr(mw, "project", None) is not None:
                proj_path = getattr(mw.project, "file_path", None)
            return self.export_to_disk(
                ctx.get("stage"),
                evaluator=evaluator,
                current_frame=0.0 if cur_frame is None else float(cur_frame),
                project_file_path=proj_path,
                event_pump=ctx.get("event_pump"),
            )
        return super().execute_action(action_name, context)

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="output_file",
                label="Output File",
                param_type=ParamType.FILE_SAVE,
                default="./output_scene.usda",
                section="Output",
                section_style="plain",
                help_text="Target USD path (.usd, .usda, .usdc). Supports $HIP, $OS, $F, and $F4 tokens.",
            )
        )
        self.add_parameter(
            Parameter(
                name="save_style",
                label="Save Style",
                param_type=ParamType.CHOICE,
                default="Flatten Stage",
                options=[
                    "Flatten Stage",
                    "Flatten Input Layer Stack",
                    "Separate Layers",
                ],
                section="Output",
                section_style="plain",
                help_text="How LOP layers, sublayers, and external references are written to disk.",
            )
        )
        self.add_parameter(
            Parameter(
                name="valid_frame_range",
                label="Valid Frame Range",
                param_type=ParamType.CHOICE,
                default="Current Frame",
                options=["Current Frame", "Frame Range"],
                section="Frame Range",
                help_text="Export single current frame or evaluate/write across a frame range.",
            )
        )
        self.add_parameter(
            Parameter(
                name="start_frame",
                label="Start Frame",
                param_type=ParamType.FLOAT,
                default=1.0,
                enabled_when_param="valid_frame_range",
                enabled_when_equals=("valid_frame_range", "Frame Range"),
                section="Frame Range",
            )
        )
        self.add_parameter(
            Parameter(
                name="end_frame",
                label="End Frame",
                param_type=ParamType.FLOAT,
                default=10.0,
                enabled_when_param="valid_frame_range",
                enabled_when_equals=("valid_frame_range", "Frame Range"),
                section="Frame Range",
            )
        )
        self.add_parameter(
            Parameter(
                name="frame_inc",
                label="Increment",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.001,
                enabled_when_param="valid_frame_range",
                enabled_when_equals=("valid_frame_range", "Frame Range"),
                section="Frame Range",
            )
        )
        self.add_parameter(
            Parameter(
                name="default_prim",
                label="Default Primitive",
                param_type=ParamType.PRIM_PATH,
                default="",
                placeholder="(Preserve or Auto)",
                section="USD Options",
                help_text="Optional root defaultPrim name/path override in exported files.",
            )
        )
        self.add_parameter(
            Parameter(
                name="relativize_paths",
                label="Relativize Asset Paths",
                param_type=ParamType.BOOL,
                default=True,
                inline=True,
                section="USD Options",
                help_text="Convert sublayer and asset paths relative to the exported USD file when possible.",
            )
        )
        self.add_parameter(
            Parameter(
                name="strip_layer_breaks",
                label="Strip Layer Breaks",
                param_type=ParamType.BOOL,
                default=True,
                inline=True,
                section="USD Options",
                help_text="Drop upstream sublayers weaker than an authored layerBreak marker.",
            )
        )
        self.add_parameter(
            Parameter(
                name="run_validation",
                label="Validate Output USD",
                param_type=ParamType.BOOL,
                default=False,
                inline=True,
                section="USD Options",
                help_text="Validate exported USD stage after write using OpenUSD UsdValidation + dependency checks.",
            )
        )
        # Hidden legacy export mode preserved for .aZusd project & API compatibility
        self.add_parameter(
            Parameter(
                name="mode",
                label="Legacy Export Mode",
                param_type=ParamType.CHOICE,
                default="Flattened Stage",
                options=[
                    "Flattened Stage",
                    "Root Layer Only",
                    "Flatten Stage",
                    "Flatten Input Layer Stack",
                    "Separate Layers",
                ],
                hidden=True,
            )
        )

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        if name == "mode":
            norm = normalize_save_style(str(value or ""))
            super().set_param_value("mode", value, mark_dirty=mark_dirty)
            if "save_style" in self.parameters:
                self.parameters["save_style"].set_value_silent(norm)
            return
        if name == "save_style":
            norm = normalize_save_style(str(value or ""))
            super().set_param_value("save_style", norm, mark_dirty=mark_dirty)
            if "mode" in self.parameters:
                self.parameters["mode"].set_value_silent(norm)
            return
        super().set_param_value(name, value, mark_dirty=mark_dirty)

    def get_param_value(self, name: str, default: Any = None, evaluate: bool = True) -> Any:
        if name == "mode":
            return super().get_param_value("save_style", default or "Flatten Stage", evaluate=evaluate)
        return super().get_param_value(name, default, evaluate=evaluate)

    def from_dict(self, data: dict):
        super().from_dict(data)
        saved_params = data.get("parameters", {})
        if "save_style" not in saved_params and "mode" in saved_params and isinstance(saved_params["mode"], dict):
            legacy_val = saved_params["mode"].get("value")
            if legacy_val is not None:
                self.parameters["save_style"].set_value_silent(normalize_save_style(str(legacy_val)))

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        # ROP node acts as a passthrough in the cooking graph
        return in_stage, in_layer

    def export_to_disk(
        self,
        in_stage: Optional[Usd.Stage],
        evaluator: Optional[Any] = None,
        current_frame: float = 0.0,
        project_file_path: Optional[str] = None,
        event_pump: Optional[Callable[[], None]] = None,
    ) -> Tuple[bool, str]:
        """Execute Solaris-style USD export without mutating cached upstream stages."""
        raw_out = self.get_param_value("output_file", "./output_scene.usda", evaluate=False)
        style_raw = self.get_param_value("save_style", "Flatten Stage")
        frame_mode = str(self.get_param_value("valid_frame_range", "Current Frame") or "Current Frame")
        sf = self.get_param_value("start_frame", 1.0)
        ef = self.get_param_value("end_frame", 10.0)
        fi = self.get_param_value("frame_inc", 1.0)
        dp = str(self.get_param_value("default_prim", "") or "")
        rel = bool(self.get_param_value("relativize_paths", True))
        strip_lb = bool(self.get_param_value("strip_layer_breaks", True))
        do_val = bool(self.get_param_value("run_validation", False))

        options = ExportOptions(
            output_file=str(raw_out or ""),
            save_style=normalize_save_style(str(style_raw or "")),
            valid_frame_range=frame_mode,
            start_frame=1.0 if sf is None else float(sf),
            end_frame=10.0 if ef is None else float(ef),
            frame_inc=1.0 if fi is None else float(fi),
            current_frame=float(current_frame),
            default_prim=dp,
            relativize_paths=rel,
            strip_layer_breaks=strip_lb,
            run_validation=do_val,
            project_file_path=project_file_path,
        )

        res = export_usd_stage(
            in_stage,
            options,
            node=self,
            evaluator=evaluator,
            event_pump=event_pump,
        )
        self.last_export_result = res
        self.last_error = None if res.success else res.message
        if not res.success:
            logging.getLogger(__name__).warning("RopUsdNode '%s' export status: %s", self.name, res.message)
        return res.success, res.message
