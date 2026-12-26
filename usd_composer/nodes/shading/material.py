"""
Material creation and assignment nodes for USD Composer (MaterialNetwork + UsdShade).
"""

from typing import Any, Dict, List, Optional, Tuple
from pxr import Usd, Sdf, UsdShade, Gf

from usd_composer.core.material_network import MaterialNetworkGraph, sync_material_network_diagnostics
from usd_composer.core.material_usd_author import author_material_network
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, register_node, validate_prim_path, ensure_parent_hierarchy


@register_node
class MaterialLibraryNode(BaseNode):
    node_type = "material_library"
    nice_name = "Material Library"
    category = "Shading"
    description = "Contains PreviewSurface, MaterialX/OpenPBR, and MDL Material Builders authored as UsdShade Materials."

    def __init__(self, name: Optional[str] = None, node_id: Optional[str] = None):
        self.material_network: MaterialNetworkGraph = MaterialNetworkGraph()
        super().__init__(name=name, node_id=node_id)

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="mat_prefix",
                label="Material Path Prefix",
                param_type=ParamType.PRIM_PATH,
                default="/World/materials",
                help_text="Base USD scope where Material Builders inside this library are authored.",
            )
        )
        # Fallback parameters when no MaterialBuilder exists inside the Material Network
        self.add_parameter(
            Parameter(
                name="mat_path",
                label="Fallback Material Path",
                param_type=ParamType.PRIM_PATH,
                default="/World/materials/preview_mat",
                section="Fallback UsdPreviewSurface",
                section_style="collapsible",
            )
        )
        self.add_parameter(
            Parameter(
                name="diffuse_color",
                label="Diffuse Color",
                param_type=ParamType.COLOR3,
                default=[0.8, 0.2, 0.2],
                section="Fallback UsdPreviewSurface",
            )
        )
        self.add_parameter(
            Parameter(
                name="roughness",
                label="Roughness",
                param_type=ParamType.FLOAT,
                default=0.4,
                min_value=0.0,
                max_value=1.0,
                section="Fallback UsdPreviewSurface",
            )
        )
        self.add_parameter(
            Parameter(
                name="metallic",
                label="Metallic",
                param_type=ParamType.FLOAT,
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                section="Fallback UsdPreviewSurface",
            )
        )
        self.add_parameter(
            Parameter(
                name="opacity",
                label="Opacity",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.0,
                max_value=1.0,
                section="Fallback UsdPreviewSurface",
            )
        )

    def get_target_prim_paths(self, evaluate: bool = True) -> List[str]:
        if self.material_network.builders:
            prefix = self.get_param_value("mat_prefix", "/World/materials", evaluate=evaluate)
            paths = []
            for b in self.material_network.builders.values():
                if bool(b.get_param_value("enabled", True)):
                    paths.append(b.get_material_prim_path(prefix))
            if paths:
                return paths
        return super().get_target_prim_paths(evaluate=evaluate)

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.material_network.builders:
            data["material_network"] = self.material_network.to_dict()
        return data

    def from_dict(self, data: Dict[str, Any]):
        super().from_dict(data)
        net_data = data.get("material_network")
        self.material_network = MaterialNetworkGraph.from_dict(net_data) if net_data else MaterialNetworkGraph()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer = self.create_layer_and_stage(in_stage)

        if self.material_network.builders:
            prefix = self.get_param_value("mat_prefix", "/World/materials")
            eff_prefix = str(prefix or "/World/materials")
            author_material_network(stage, eff_prefix, self.material_network)
            sync_material_network_diagnostics(stage, eff_prefix, self.material_network)
            return stage, layer

        mat_path_str = self.get_param_value("mat_path", "/World/materials/preview_mat")
        mat_path = validate_prim_path(mat_path_str)
        if mat_path is None:
            return stage, layer
        ensure_parent_hierarchy(stage, mat_path)

        material = UsdShade.Material.Define(stage, mat_path)

        # Fallback UsdPreviewSurface shader inside material
        shader_path = mat_path.AppendChild("PBRShader")
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")

        diffuse = self.get_param_value("diffuse_color", [0.8, 0.2, 0.2])
        roughness = float(self.get_param_value("roughness", 0.4))
        metallic = float(self.get_param_value("metallic", 0.0))
        opacity = float(self.get_param_value("opacity", 1.0))

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(diffuse[0]), float(diffuse[1]), float(diffuse[2]))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        return stage, layer


@register_node
class AssignMaterialNode(BaseNode):
    node_type = "assign_material"
    nice_name = "Assign Material"
    category = "Shading"
    description = "Binds a UsdShade Material to a target primitive or collection."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="prim_path",
                label="Target Prim Path",
                param_type=ParamType.PRIM_PATH,
                default="/World/geo/primitive1",
            )
        )
        self.add_parameter(
            Parameter(
                name="material_path",
                label="Material Path",
                param_type=ParamType.PRIM_PATH,
                default="/World/materials/preview_mat",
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

        prim_path_str = self.get_param_value("prim_path", "/World/geo/primitive1")
        mat_path_str = self.get_param_value("material_path", "/World/materials/preview_mat")

        mat_path = validate_prim_path(mat_path_str)
        if mat_path is None:
            return stage, layer

        mat_prim = stage.GetPrimAtPath(mat_path)
        if not mat_prim.IsValid():
            return stage, layer

        from usd_composer.core.prim_pattern import resolve_prim_patterns
        target_prims = resolve_prim_patterns(stage, str(prim_path_str or ""))
        if not target_prims:
            prim_path = validate_prim_path(prim_path_str)
            if prim_path is not None:
                p = stage.GetPrimAtPath(prim_path)
                if p.IsValid():
                    target_prims = [p]

        material = UsdShade.Material(mat_prim)
        for prim in target_prims:
            if prim.IsValid() and not prim.IsInstanceProxy():
                binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
                binding_api.Bind(material)

        return stage, layer
