"""
Houdini Solaris Primitive LOP node implementation for USD Composer.
Matches Houdini Solaris Primitive LOP parameter interface and behavior exactly:
- Asset Name: string or expression (e.g. "primitive")
- Primitive Paths: multi-line text field containing one or more target prim paths (e.g. /World/geo, /World/mtl, etc.)
- Primitive Kind: None, Assembly, Group, Component, Subcomponent
- Parent Primitive Type: None, Xform, Scope (alters missing ancestor types e.g. /World)
- Primitive Type: Dynamic list from schema_catalog starting with None (alters target prims type e.g. geo, mtl, render, proxy)
- Primitive Specifier: Define, Over, Class (applies to ALL authored hierarchy specs on this node)
"""

from typing import Optional, Tuple, List, Set, Any
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.schema_catalog import get_available_primitive_types
from usd_composer.nodes.base import BaseNode, register_node, validate_prim_path


@register_node
class PrimitiveNode(BaseNode):
    node_type = "primitive"
    nice_name = "Primitive"
    category = "Primitives"
    description = "Procedurally authors USD primitives and hierarchy matching Houdini Solaris Primitive LOP."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="prim_paths",
                label="Primitive Paths",
                param_type=ParamType.TEXT,
                default="/$OS",
                help_text="One or more primitive paths separated by whitespace or newlines.",
            )
        )
        self.add_parameter(
            Parameter(
                name="prim_kind",
                label="Primitive Kind",
                param_type=ParamType.CHOICE,
                default="None",
                options=["None", "Assembly", "Group", "Component", "Subcomponent"],
                help_text="Sets the Kind metadata on all authored primitives.",
            )
        )
        self.add_parameter(
            Parameter(
                name="parent_prim_type",
                label="Parent Primitive Type",
                param_type=ParamType.CHOICE,
                default="Xform",
                options=["None", "Xform", "Scope"],
                help_text="Type of automatically generated parent hierarchy primitives (e.g. /World).",
            )
        )
        self.add_parameter(
            Parameter(
                name="prim_type",
                label="Primitive Type",
                param_type=ParamType.CHOICE,
                default="Xform",
                options=get_available_primitive_types(),
                help_text="The USD type schema assigned to the target primitive(s).",
            )
        )
        self.add_parameter(
            Parameter(
                name="prim_specifier",
                label="Primitive Specifier",
                param_type=ParamType.CHOICE,
                default="Define",
                options=["Define", "Over", "Class"],
                help_text="USD Specifier: Define, Over (override), or Class. Applied across all authored prims.",
            )
        )

    # Backward-compatible property / getter / setter for prim_path
    def get_first_prim_path(self, evaluate: bool = True) -> str:
        paths_str = str(super().get_param_value("prim_paths", "/$OS", evaluate=evaluate) or "")
        paths = [p.strip() for p in paths_str.split() if p.strip()]
        return paths[0] if paths else "/$OS"

    def get_param_value(self, name: str, default=None, evaluate: bool = True):
        if name == "prim_path":
            return self.get_first_prim_path(evaluate=evaluate)
        return super().get_param_value(name, default, evaluate=evaluate)

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True, **kwargs):
        if name == "prim_path":
            super().set_param_value("prim_paths", str(value), mark_dirty=mark_dirty, **kwargs)
            return
        super().set_param_value(name, value, mark_dirty=mark_dirty, **kwargs)

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer = self.create_layer_and_stage(in_stage)

        paths_str = str(self.get_param_value("prim_paths", "/World/geo/Box") or "")
        raw_paths = [p.strip() for p in paths_str.split() if p.strip()]

        prim_kind_choice = self.get_param_value("prim_kind", "None")
        # Convert Nice names (Assembly, Group, Component, Subcomponent) to USD lowercase tokens
        kind_token_map = {
            "None": "",
            "Assembly": "assembly",
            "Group": "group",
            "Component": "component",
            "Subcomponent": "subcomponent",
        }
        kind_token = kind_token_map.get(prim_kind_choice, "")

        parent_type = self.get_param_value("parent_prim_type", "Xform")
        prim_type = self.get_param_value("prim_type", "Cube")
        spec_str = self.get_param_value("prim_specifier", "Define")

        spec_map = {
            "Define": Sdf.SpecifierDef,
            "Over": Sdf.SpecifierOver,
            "Class": Sdf.SpecifierClass,
        }
        specifier = spec_map.get(spec_str, Sdf.SpecifierDef)

        # Validate and sanitize all target paths
        target_sdf_paths: List[Sdf.Path] = []
        for p_str in raw_paths:
            sdf_p = validate_prim_path(p_str)
            if sdf_p is not None:
                target_sdf_paths.append(sdf_p)

        if not target_sdf_paths:
            return stage, layer

        # 1. Identify pure ancestor paths that are NOT in target_sdf_paths
        target_set: Set[Sdf.Path] = set(target_sdf_paths)
        parent_paths_set: Set[Sdf.Path] = set()

        for tp in target_sdf_paths:
            if not tp.IsAbsolutePath():
                continue
            anc = tp.GetParentPath()
            while anc and anc.IsAbsolutePath() and anc != Sdf.Path.absoluteRootPath and not anc.isEmpty:
                if anc not in target_set:
                    parent_paths_set.add(anc)
                anc = anc.GetParentPath()

        # Sort parent paths top-down (by path element count)
        sorted_parent_paths = sorted(parent_paths_set, key=lambda p: len(p.pathString.split("/")))
        # Sort target paths top-down
        sorted_target_paths = sorted(target_sdf_paths, key=lambda p: len(p.pathString.split("/")))

        def _author_prim_spec(path: Sdf.Path, type_name: str, apply_specifier: Sdf.Specifier) -> Usd.Prim:
            """Authors a prim with given specifier and typeName in the current edit target."""
            # Use stage.OverridePrim / DefinePrim / CreateClassPrim according to specifier
            if apply_specifier == Sdf.SpecifierOver:
                p = stage.OverridePrim(path)
            elif apply_specifier == Sdf.SpecifierClass:
                p = stage.CreateClassPrim(path)
            else:
                p = stage.DefinePrim(path)

            p.SetSpecifier(apply_specifier)
            if type_name and type_name != "None":
                p.SetTypeName(type_name)
            return p

        # 2. Author parent hierarchy paths using parent_prim_type and prim_specifier
        # ONLY if the parent prim was NOT already authored in the incoming stage!
        for p_path in sorted_parent_paths:
            already_existed = in_stage is not None and in_stage.GetPrimAtPath(p_path).IsValid()
            if not already_existed:
                p_prim = _author_prim_spec(p_path, parent_type if parent_type != "None" else "", specifier)
                if kind_token and p_prim.IsValid():
                    Usd.ModelAPI(p_prim).SetKind(kind_token)

        # 3. Author target paths using prim_type and prim_specifier
        for t_path in sorted_target_paths:
            already_existed = in_stage is not None and in_stage.GetPrimAtPath(t_path).IsValid()
            if already_existed:
                # If target already existed in incoming stage:
                # User rule: ONLY override the primitive Type; leave Kind and Specifier unchanged!
                t_prim = stage.GetPrimAtPath(t_path)
                if t_prim.IsValid() and prim_type and prim_type != "None":
                    t_prim.SetTypeName(prim_type)
            else:
                # Freshly authored primitive: apply type, specifier, and kind
                t_prim = _author_prim_spec(t_path, prim_type if prim_type != "None" else "", specifier)
                if kind_token and t_prim.IsValid():
                    Usd.ModelAPI(t_prim).SetKind(kind_token)

        return stage, layer
