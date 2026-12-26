"""Shared base for simple prim-level USD composition arc nodes (Inherits, Specializes)."""

from typing import Optional, Tuple
from pxr import Sdf, Usd
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.prim_pattern import is_prim_pattern, resolve_prim_patterns
from usd_composer.nodes.base import BaseNode, ensure_parent_hierarchy, validate_prim_path


class _BaseTargetArcNode(BaseNode):
    """Shared target-prim resolution and composition-arc application helper."""

    _arc_param_name: str = ""
    _arc_param_label: str = ""
    _arc_default_source: str = ""
    _arc_help_text: str = ""

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="prim_path",
                label="Target Prim(s)",
                param_type=ParamType.PRIM_PATH,
                default="/World/geo/prop1",
                help_text="Target prim path or wildcard pattern.",
            )
        )
        self.add_parameter(
            Parameter(
                name=self._arc_param_name,
                label=self._arc_param_label,
                param_type=ParamType.PRIM_PATH,
                default=self._arc_default_source,
                help_text=self._arc_help_text,
            )
        )

    def _apply_arc_to_prim(self, prim: Usd.Prim, source_sdf: Sdf.Path) -> None:
        raise NotImplementedError

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if not in_stage:
            return None, None
        stage, layer = self.create_layer_and_stage(in_stage)
        target_str = str(self.get_param_value("prim_path", "") or "").strip()
        src_str = str(self.get_param_value(self._arc_param_name, "") or "").strip()
        src_sdf = validate_prim_path(src_str)
        if not target_str or src_sdf is None:
            return stage, layer

        if is_prim_pattern(target_str):
            targets = resolve_prim_patterns(stage, target_str)
        else:
            sdf_p = validate_prim_path(target_str)
            if sdf_p is None:
                return stage, layer
            ensure_parent_hierarchy(stage, sdf_p)
            p = stage.GetPrimAtPath(sdf_p)
            if not p.IsValid():
                p = stage.OverridePrim(sdf_p)
            targets = [p]

        for prim in targets:
            if prim.IsValid() and not prim.IsPseudoRoot() and not prim.IsInstanceProxy():
                self._apply_arc_to_prim(prim, src_sdf)

        return stage, layer
