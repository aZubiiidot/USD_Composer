"""Collection LOP node for USD Composer matching Houdini Solaris Collection LOP."""

import logging
from typing import List, Optional, Tuple
from pxr import Sdf, Usd
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.nodes.base import BaseNode, ensure_parent_hierarchy, register_node, validate_prim_path

_LOGGER = logging.getLogger(__name__)


def _default_collections() -> List[dict]:
    return [
        {
            "enabled": True,
            "collection_name": "Hello",
            "primitives": "",
            "expansion_rule": "explicitOnly",
            "use_path_expression": False,
            "add_exclusions": False,
            "exclude_primitives": "",
        }
    ]


def _resolve_collection_targets(stage: Usd.Stage, raw_text: str) -> List[Sdf.Path]:
    """Resolves explicit Sdf.Paths directly and evaluates Solaris compound/wildcard prim patterns intact."""
    if not raw_text or not raw_text.strip():
        return []
    stripped = raw_text.strip()
    if any(ch in stripped for ch in ("*", "?", "%", "{", "}", "(", ")", "&", "-", "^", "!")):
        out: List[Sdf.Path] = []
        seen = set()
        for prim in resolve_prim_patterns(stage, stripped):
            p = prim.GetPath()
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    tokens = [t.strip() for t in stripped.replace(",", " ").split() if t.strip()]
    out = []
    seen = set()
    for tok in tokens:
        norm = tok if tok.startswith("/") else "/" + tok
        try:
            if Sdf.Path.IsValidPathString(norm):
                sdf_p = Sdf.Path(norm)
                if sdf_p.IsPrimPath() and sdf_p not in seen:
                    seen.add(sdf_p)
                    out.append(sdf_p)
        except Exception as exc:
            _LOGGER.warning("Ignoring invalid collection prim token %r: %s", tok, exc)
            continue
    return out


@register_node
class CollectionNode(BaseNode):
    node_type = "collection"
    nice_name = "Collection"
    category = "Utility"
    description = "Authors one or more Usd.CollectionAPI schemas matching Houdini Solaris Collection LOP."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="create_prim_if_required",
                label="Create Primitive if Required",
                param_type=ParamType.BOOL,
                default=True,
                inline=True,
            )
        )
        self.add_parameter(
            Parameter(
                name="prim_path",
                label="Default Primitive Path",
                param_type=ParamType.PRIM_PATH,
                default="/collections",
            )
        )
        self.add_parameter(
            Parameter(
                name="collections",
                label="Collections",
                param_type=ParamType.MULTIPARM,
                widget_hint="collections",
                default=_default_collections(),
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
        prim_path_str = str(self.get_param_value("prim_path", "/collections") or "/collections")
        sdf_path = validate_prim_path(prim_path_str)
        if sdf_path is None:
            return stage, layer

        prim = stage.GetPrimAtPath(sdf_path)
        if not prim.IsValid():
            if self.get_param_value("create_prim_if_required", True):
                ensure_parent_hierarchy(stage, sdf_path)
                prim = stage.DefinePrim(sdf_path, "Scope")
            else:
                return stage, layer
        elif not prim.GetTypeName():
            prim.SetTypeName("Scope")

        entries = self.get_param_value("collections", [])
        if not isinstance(entries, list):
            return stage, layer

        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            col_name = str(entry.get("collection_name", "") or "").strip()
            if not col_name:
                continue

            exp_rule = str(entry.get("expansion_rule", "explicitOnly") or "explicitOnly")
            col = Usd.CollectionAPI.Apply(prim, col_name)
            col.CreateExpansionRuleAttr().Set(exp_rule)

            raw_prims = str(entry.get("primitives", "") or "").strip()
            use_expr = bool(entry.get("use_path_expression", False))
            if use_expr:
                if raw_prims:
                    try:
                        col.CreateMembershipExpressionAttr().Set(Sdf.PathExpression(raw_prims))
                    except Exception as exc:
                        _LOGGER.warning("Invalid PathExpression %r on Collection %s: %s", raw_prims, col_name, exc)
            else:
                inc_paths = _resolve_collection_targets(stage, raw_prims)
                if inc_paths:
                    col.CreateIncludesRel().SetTargets(inc_paths)
                else:
                    col.CreateIncludesRel().ClearTargets(False)

            if entry.get("add_exclusions", False):
                raw_exc = str(entry.get("exclude_primitives", "") or "").strip()
                exc_paths = _resolve_collection_targets(stage, raw_exc)
                if exc_paths:
                    col.CreateExcludesRel().SetTargets(exc_paths)
                else:
                    col.CreateExcludesRel().ClearTargets(False)

        return stage, layer
