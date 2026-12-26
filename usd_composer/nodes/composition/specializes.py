"""Specializes Composition node for USD Composer."""

from pxr import Sdf, Usd
from usd_composer.nodes.base import register_node
from usd_composer.nodes.composition._arc_node import _BaseTargetArcNode


@register_node
class SpecializesNode(_BaseTargetArcNode):
    node_type = "specializes"
    nice_name = "Specializes"
    category = "Composition"
    description = "Adds a USD Specializes composition arc from a base prim onto target prims."

    _arc_param_name = "specialize_path"
    _arc_param_label = "Specialize Base Path"
    _arc_default_source = "/_base_prop"
    _arc_help_text = "Base prim path to specialize from."

    def _apply_arc_to_prim(self, prim: Usd.Prim, source_sdf: Sdf.Path) -> None:
        prim.GetSpecializes().AddSpecialize(source_sdf)
