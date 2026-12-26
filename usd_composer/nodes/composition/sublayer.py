"""
Sublayer node for USD Composer.
Adds an external or referenced USD layer into the sublayer stack.
"""

import os
from typing import Any, Dict, List, Optional, Tuple
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, register_node


def default_sublayer_entry() -> Dict[str, Any]:
    return {
        "enable": True,
        "file_path": "",
        "position": "Top (Strongest)",
        "mute": False,
    }


@register_node
class SublayerNode(BaseNode):
    node_type = "sublayer"
    nice_name = "Sublayer"
    category = "Layer"
    description = "Sublayers external USD files into the stage root layer stack."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="sublayers",
                label="Number of Sublayers",
                param_type=ParamType.MULTIPARM,
                default=[default_sublayer_entry()],
                section="Sublayers",
                widget_hint="sublayers",
                multiparm_item_label="Sublayer",
                help_text="List of external .usd/.usda/.usdc layer files to sublayer.",
            )
        )
        # Hidden legacy single-entry parameters preserved for backward compatibility
        self.add_parameter(
            Parameter(
                name="file_path",
                label="USD File",
                param_type=ParamType.FILE_LOAD,
                default="",
                hidden=True,
                help_text="Path to external .usd/.usda/.usdc layer file.",
            )
        )
        self.add_parameter(
            Parameter(
                name="position",
                label="Position",
                param_type=ParamType.CHOICE,
                default="Top (Strongest)",
                options=["Top (Strongest)", "Bottom (Weakest)"],
                hidden=True,
            )
        )
        self.add_parameter(
            Parameter(
                name="mute",
                label="Mute Layer",
                param_type=ParamType.BOOL,
                default=False,
                hidden=True,
            )
        )

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if in_stage is None:
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            stage = Usd.Stage.Open(root_layer)
            self.apply_default_stage_metrics(stage)
        else:
            in_root = in_stage.GetRootLayer()
            in_edit_layer = in_stage.GetEditTarget().GetLayer()
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            root_layer.TransferContent(in_root)
            stage = Usd.Stage.Open(root_layer)
            self.copy_stage_session_state(in_stage, stage)
            if in_edit_layer is not None and in_edit_layer != in_root and in_edit_layer.identifier in root_layer.subLayerPaths:
                stage.SetEditTarget(Usd.EditTarget(in_edit_layer))

        entries: List[Dict[str, Any]] = []
        raw_list = self.get_param_value("sublayers", []) or []
        if isinstance(raw_list, list):
            for entry in raw_list:
                if isinstance(entry, dict):
                    entries.append(entry)

        legacy_fp = str(self.get_param_value("file_path", "") or "").strip()
        if legacy_fp:
            entries.append(
                {
                    "enable": True,
                    "file_path": legacy_fp,
                    "position": self.get_param_value("position", "Top (Strongest)"),
                    "mute": bool(self.get_param_value("mute", False)),
                }
            )

        top_insert_idx = 0
        for entry in entries:
            if not entry.get("enable", True):
                continue
            fp = str(entry.get("file_path", "") or "").strip()
            if not fp or not os.path.exists(fp):
                continue
            pos = str(entry.get("position", "Top (Strongest)") or "Top (Strongest)")
            mute = bool(entry.get("mute", False))
            if pos == "Top (Strongest)":
                root_layer.subLayerPaths.insert(top_insert_idx, fp)
                top_insert_idx += 1
            else:
                root_layer.subLayerPaths.append(fp)
            if mute:
                stage.MuteLayer(fp)

        return stage, root_layer
