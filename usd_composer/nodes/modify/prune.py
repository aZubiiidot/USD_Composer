"""Prune LOP node for USD Composer: deactivates or hides prims matching wildcard/type patterns."""

from typing import Optional, Tuple
from pxr import Sdf, Usd, UsdGeom
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.nodes.base import BaseNode, register_node


@register_node
class PruneNode(BaseNode):
    node_type = "prune"
    nice_name = "Prune"
    category = "Modify"
    description = "Deactivates or hides USD primitives matching exact paths or wildcard patterns (*, **, %type:Mesh)."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="prim_pattern",
                label="Primitive Pattern",
                param_type=ParamType.STRING,
                default="/World/*",
                help_text="Target prim paths or patterns (*, **, %type:Mesh).",
            )
        )
        self.add_parameter(
            Parameter(
                name="method",
                label="Method",
                param_type=ParamType.CHOICE,
                default="Deactivate",
                options=["Deactivate", "Make Invisible"],
                help_text="Deactivate sets active=false; Make Invisible sets visibility=invisible.",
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
        pattern = str(self.get_param_value("prim_pattern", "") or "").strip()
        if not pattern:
            return stage, layer

        method = self.get_param_value("method", "Deactivate")
        targets = resolve_prim_patterns(stage, pattern)
        for prim in targets:
            if not prim.IsValid() or prim.IsPseudoRoot() or prim.IsInstanceProxy():
                continue
            if method == "Make Invisible":
                img = UsdGeom.Imageable(prim)
                if img:
                    img.MakeInvisible()
            else:
                prim.SetActive(False)

        return stage, layer
