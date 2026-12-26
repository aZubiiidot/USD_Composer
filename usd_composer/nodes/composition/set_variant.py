"""Set Variant LOP node for USD Composer: multiparm batch variant selection with incoming stage inspection."""

from typing import Optional, Tuple
from pxr import Sdf, Usd
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, register_node, validate_prim_path


@register_node
class SetVariantNode(BaseNode):
    node_type = "set_variant"
    nice_name = "Set Variant"
    category = "Composition"
    description = "Sets one or more USD Variant selections on primitives from the incoming stage."

    def __init__(self, name: Optional[str] = None, node_id: Optional[str] = None):
        self._last_in_stage: Optional[Usd.Stage] = None
        super().__init__(name=name, node_id=node_id)

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="variants",
                label="Variants",
                param_type=ParamType.MULTIPARM,
                default=[{"prim_path": "", "variant_set": "", "variant_name": ""}],
                widget_hint="variants",
                help_text="List of {prim_path, variant_set, variant_name} entries to apply.",
            )
        )

    def get_incoming_stage(self) -> Optional[Usd.Stage]:
        return self._last_in_stage

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        self._last_in_stage = in_stage
        if not in_stage:
            return None, None

        stage, layer = self.create_layer_and_stage(in_stage)
        entries = self.get_param_value("variants", [])
        if not isinstance(entries, list):
            return stage, layer

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_path = str(entry.get("prim_path", "") or "").strip()
            vset_name = str(entry.get("variant_set", "") or "").strip()
            var_name = str(entry.get("variant_name", "") or "").strip()
            if not raw_path or not vset_name:
                continue

            sdf_p = validate_prim_path(raw_path)
            if sdf_p is None:
                continue
            prim = stage.GetPrimAtPath(sdf_p)
            if not prim or not prim.IsValid():
                continue

            vsets = prim.GetVariantSets()
            if not vsets.HasVariantSet(vset_name):
                continue
            vset = vsets.GetVariantSet(vset_name)
            if not vset.IsValid():
                continue

            valid_names = vset.GetVariantNames()
            if var_name and var_name in valid_names:
                vset.SetVariantSelection(var_name)
            # If var_name is invalid/empty, fall back to existing/default selection (no-op)

        return stage, layer
