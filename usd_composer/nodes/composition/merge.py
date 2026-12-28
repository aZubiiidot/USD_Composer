"""
Merge node for USD Composer.
Combines multiple incoming USD branches into a single layer stack.
"""

from typing import Dict, Optional, Tuple
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, SocketDef, register_node


@register_node
class MergeNode(BaseNode):
    node_type = "merge"
    nice_name = "Merge"
    category = "Workflow"
    description = "Merges multiple upstream USD stages into a single composed layer stack."

    def _init_sockets(self):
        self.inputs.append(SocketDef(name="inputs", socket_type="stage", multi_input=True))
        self.outputs.append(SocketDef(name="output", socket_type="stage"))

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="order",
                label="Layer Order",
                param_type=ParamType.CHOICE,
                default="Inputs Order (First = Strongest)",
                options=[
                    "Inputs Order (First = Strongest)",
                    "Inputs Order (Last = Strongest)",
                ],
            )
        )

    def execute(
        self,
        inputs: Dict[str, any],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if self.bypass_flag:
            # If bypassed, return first available input
            in_list = inputs.get("inputs", [])
            if in_list and isinstance(in_list, list) and len(in_list) > 0:
                return in_list[0]
            return None, None

        in_list = inputs.get("inputs", [])
        if not in_list:
            return None, None

        # Create root layer for merged stage
        root_layer = Sdf.Layer.CreateAnonymous(f"root_{self.name}")
        merge_layer = Sdf.Layer.CreateAnonymous(f"{self.name}_merge")
        root_layer.subLayerPaths.append(merge_layer.identifier)

        order = self.get_param_value("order", "Inputs Order (First = Strongest)")

        # Collect root layers of incoming stages
        valid_stages = [stage for (stage, _) in in_list if stage is not None]

        if order == "Inputs Order (Last = Strongest)":
            valid_stages = list(reversed(valid_stages))

        for stg in valid_stages:
            stg_root = stg.GetRootLayer()
            if stg_root.identifier not in root_layer.subLayerPaths:
                root_layer.subLayerPaths.append(stg_root.identifier)

        out_stage = Usd.Stage.Open(root_layer)
        if valid_stages:
            self.copy_stage_metadata(valid_stages[0], out_stage)
            self.copy_stage_session_state(valid_stages[0], out_stage)
            for extra_stg in valid_stages[1:]:
                for ml in extra_stg.GetMutedLayers():
                    out_stage.MuteLayer(ml)
        out_stage.SetEditTarget(Usd.EditTarget(merge_layer))
        self.ensure_default_prim(out_stage)
        return out_stage, merge_layer
