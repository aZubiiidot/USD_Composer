"""Inherits Composition node for USD Composer."""

from pxr import Sdf, Usd
from usd_composer.nodes.base import register_node
from usd_composer.nodes.composition._arc_node import _BaseTargetArcNode


@register_node
class InheritsNode(_BaseTargetArcNode):
    node_type = "inherits"
    nice_name = "Inherits"
    category = "Composition"
    description = "Adds a USD Inherits composition arc from a class/source prim onto target prims."

    _arc_param_name = "inherit_path"
    _arc_param_label = "Inherit Class Path"
    _arc_default_source = "/_class_prop"
    _arc_help_text = "Source class/prim path to inherit from."

    def _apply_arc_to_prim(self, prim: Usd.Prim, source_sdf: Sdf.Path) -> None:
        prim.GetInherits().AddInherit(source_sdf)
