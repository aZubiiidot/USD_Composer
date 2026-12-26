"""Payload Manager node for USD Composer: controls USD Payload loading/unloading."""

from typing import Optional, Tuple
from pxr import Sdf, Usd
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.nodes.base import BaseNode, register_node


@register_node
class PayloadManagerNode(BaseNode):
    node_type = "payload_manager"
    nice_name = "Payload Manager"
    category = "Composition"
    description = "Loads or unloads USD payloads on matching primitives or across the stage."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="action",
                label="Action",
                param_type=ParamType.CHOICE,
                default="Load Matching",
                options=["Load Matching", "Unload Matching", "Load All", "Unload All"],
            )
        )
        self.add_parameter(
            Parameter(
                name="prim_pattern",
                label="Primitive Pattern",
                param_type=ParamType.STRING,
                default="/World/*",
                help_text="Target prim paths or patterns for Load/Unload Matching.",
            )
        )

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if not in_stage:
            return None, None
        stage, layer = self.create_layer_and_stage(in_stage)
        action = self.get_param_value("action", "Load Matching")
        if action == "Load All":
            stage.Load()
            return stage, layer
        if action == "Unload All":
            stage.Unload()
            return stage, layer

        pattern = str(self.get_param_value("prim_pattern", "") or "").strip()
        if not pattern:
            return stage, layer
        targets = resolve_prim_patterns(stage, pattern)
        for prim in targets:
            if not prim.IsValid() or prim.IsPseudoRoot() or prim.IsInstanceProxy():
                continue
            if action == "Unload Matching":
                prim.Unload()
            else:
                prim.Load()

        return stage, layer
