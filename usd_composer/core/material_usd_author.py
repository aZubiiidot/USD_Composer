"""
UsdShade Authoring Compiler for MaterialNetworkGraph.

Converts PreviewSurface, MaterialX/OpenPBR, and NVIDIA MDL MaterialBuilder graphs
into standard OpenUSD `UsdShade.Material` + `UsdShade.Shader` prims and connections.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

_LOGGER = logging.getLogger(__name__)

from pxr import Gf, Sdf, Sdr, Usd, UsdShade

from usd_composer.core.material_network import (
    MaterialBuilder,
    MaterialNetworkGraph,
    ShaderNodeInstance,
    sanitize_usd_identifier,
)
from usd_composer.core.parameters import ParamType


def _param_type_to_sdf(param_type: ParamType) -> Sdf.ValueTypeName:
    mapping = {
        ParamType.FLOAT: Sdf.ValueTypeNames.Float,
        ParamType.INT: Sdf.ValueTypeNames.Int,
        ParamType.BOOL: Sdf.ValueTypeNames.Bool,
        ParamType.STRING: Sdf.ValueTypeNames.String,
        ParamType.CHOICE: Sdf.ValueTypeNames.String,
        ParamType.PRIM_PATH: Sdf.ValueTypeNames.String,
        ParamType.FILE_LOAD: Sdf.ValueTypeNames.Asset,
        ParamType.FILE_SAVE: Sdf.ValueTypeNames.Asset,
        ParamType.COLOR3: Sdf.ValueTypeNames.Color3f,
        ParamType.COLOR4: Sdf.ValueTypeNames.Color4f,
        ParamType.VEC2: Sdf.ValueTypeNames.Float2,
        ParamType.VEC3: Sdf.ValueTypeNames.Float3,
        ParamType.VEC4: Sdf.ValueTypeNames.Float4,
        ParamType.INT2: Sdf.ValueTypeNames.Int2,
        ParamType.INT3: Sdf.ValueTypeNames.Int3,
        ParamType.INT4: Sdf.ValueTypeNames.Int4,
    }
    return mapping.get(param_type, Sdf.ValueTypeNames.String)


def _port_type_to_sdf(data_type: str) -> Sdf.ValueTypeName:
    dt = (data_type or "").lower()
    mapping = {
        "float": Sdf.ValueTypeNames.Float,
        "int": Sdf.ValueTypeNames.Int,
        "integer": Sdf.ValueTypeNames.Int,
        "bool": Sdf.ValueTypeNames.Bool,
        "boolean": Sdf.ValueTypeNames.Bool,
        "color3": Sdf.ValueTypeNames.Color3f,
        "color4": Sdf.ValueTypeNames.Color4f,
        "vector2": Sdf.ValueTypeNames.Float2,
        "vector3": Sdf.ValueTypeNames.Float3,
        "normal3": Sdf.ValueTypeNames.Normal3f,
        "vector4": Sdf.ValueTypeNames.Float4,
        "matrix33": Sdf.ValueTypeNames.Matrix3d,
        "matrix44": Sdf.ValueTypeNames.Matrix4d,
        "matrix": Sdf.ValueTypeNames.Matrix4d,
        "filename": Sdf.ValueTypeNames.Asset,
        "string": Sdf.ValueTypeNames.String,
        "surfaceshader": Sdf.ValueTypeNames.Token,
        "displacementshader": Sdf.ValueTypeNames.Token,
        "volumeshader": Sdf.ValueTypeNames.Token,
        "lightshader": Sdf.ValueTypeNames.Token,
        "bsdf": Sdf.ValueTypeNames.Token,
        "edf": Sdf.ValueTypeNames.Token,
        "vdf": Sdf.ValueTypeNames.Token,
    }
    return mapping.get(dt, Sdf.ValueTypeNames.Token)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _to_usd_value(val: Any, sdf_type: Sdf.ValueTypeName) -> Any:
    tname = str(sdf_type)
    if sdf_type == Sdf.ValueTypeNames.Asset or tname == "asset":
        return Sdf.AssetPath(str(val or ""))
    if tname in ("color3f", "float3", "vector3f", "normal3f", "point3f"):
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return Gf.Vec3f(_safe_float(val[0]), _safe_float(val[1]), _safe_float(val[2]))
        if isinstance(val, (int, float)):
            f = _safe_float(val)
            return Gf.Vec3f(f, f, f)
        return Gf.Vec3f(0.0, 0.0, 0.0)
    if tname in ("color3d", "double3", "vector3d", "normal3d", "point3d"):
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return Gf.Vec3d(_safe_float(val[0]), _safe_float(val[1]), _safe_float(val[2]))
        return Gf.Vec3d(0.0, 0.0, 0.0)
    if tname in ("color4f", "float4", "vector4f"):
        if isinstance(val, (list, tuple)) and len(val) >= 4:
            return Gf.Vec4f(_safe_float(val[0]), _safe_float(val[1]), _safe_float(val[2]), _safe_float(val[3], 1.0))
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return Gf.Vec4f(_safe_float(val[0]), _safe_float(val[1]), _safe_float(val[2]), 1.0)
        return Gf.Vec4f(0.0, 0.0, 0.0, 1.0)
    if tname in ("float2", "texCoord2f", "vector2f"):
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            return Gf.Vec2f(_safe_float(val[0]), _safe_float(val[1]))
        if isinstance(val, (int, float)):
            f = _safe_float(val)
            return Gf.Vec2f(f, f)
        return Gf.Vec2f(0.0, 0.0)
    if tname in ("int2",):
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            return Gf.Vec2i(_safe_int(val[0]), _safe_int(val[1]))
        return Gf.Vec2i(0, 0)
    if tname in ("int3",):
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return Gf.Vec3i(_safe_int(val[0]), _safe_int(val[1]), _safe_int(val[2]))
        return Gf.Vec3i(0, 0, 0)
    if tname in ("int4",):
        if isinstance(val, (list, tuple)) and len(val) >= 4:
            return Gf.Vec4i(_safe_int(val[0]), _safe_int(val[1]), _safe_int(val[2]), _safe_int(val[3]))
        return Gf.Vec4i(0, 0, 0, 0)
    if tname in ("float", "double", "half"):
        return _safe_float(val if val not in (None, "") else 0.0)
    if tname in ("int", "int64", "uint", "uint64"):
        return _safe_int(val if val not in (None, "") else 0)
    if tname == "bool":
        return bool(val)
    if tname in ("matrix3d",):
        return Gf.Matrix3d(1.0)
    if tname in ("matrix4d",):
        return Gf.Matrix4d(1.0)
    return str(val if val is not None else "")


_CRITICAL_WEIGHT_INPUTS = frozenset({
    "emission_luminance", "emission", "emission_weight",
    "base_weight", "base",
    "coat_weight", "coat",
    "transmission_weight", "transmission",
    "subsurface_weight", "subsurface",
    "specular_weight", "specular",
})


def _author_shader_inputs(
    shader: UsdShade.Shader,
    sh_node: ShaderNodeInstance,
    connected_inputs: set[str],
    sdr_node: Optional[Any] = None,
) -> None:
    for pname, param in sh_node.parameters.items():
        if sh_node.kit == "mdl" and pname in ("mdl_file", "mdl_subidentifier"):
            continue
        if pname in connected_inputs:
            continue
        # Only author non-default or primary inputs to keep USD clean & compact,
        # but always author critical layer-weight inputs and displacement scale
        # so UI defaults (e.g. 0.05 vs Sdr 1.0) and explicit 0.0 values are preserved.
        is_critical_input = (
            pname in _CRITICAL_WEIGHT_INPUTS
            or (sh_node.sdr_id.startswith("ND_displacement_") and pname == "scale")
        )
        if (
            not is_critical_input
            and param.value == param.default
            and param.param_type != ParamType.FILE_LOAD
        ):
            continue
        if param.param_type == ParamType.FILE_LOAD and not str(param.value or "").strip():
            continue

        sdf_type = None
        if sdr_node is not None:
            prop = sdr_node.GetShaderInput(pname)
            if prop is not None:
                sdf_type = prop.GetTypeAsSdfType().GetSdfType()
        if sdf_type is None:
            sdf_type = _param_type_to_sdf(param.param_type)

        inp = shader.CreateInput(pname, sdf_type)
        raw_val = param.value
        # MaterialX Sdr CHOICE enums (e.g. unifiednoise3d.type = 'Perlin'|'Cell'|'Worley'|'Fractal',
        # worleynoise3d.style = 'Distance'|'Solid', triplanarprojection.upaxis = 'X'|'Y'|'Z')
        # may declare an Int SdfType with string option labels. Map option label -> index cleanly!
        if param.param_type == ParamType.CHOICE and str(sdf_type) in ("int", "int64", "uint", "uint64"):
            if isinstance(raw_val, str) and getattr(param, "options", None):
                try:
                    raw_val = param.options.index(raw_val)
                except ValueError:
                    raw_val = _safe_int(raw_val, 0)
        try:
            inp.Set(_to_usd_value(raw_val, sdf_type))
        except Exception as _exc:
            # Fallback if Sdr declared an exotic array/struct type not directly convertible
            _LOGGER.debug("Failed authoring UsdShade input %s (%s): %s", inp.GetFullName(), sdf_type, _exc)


_MTLX_CONV_ALIAS = {
    "int": "integer",
    "bool": "boolean",
    "normal3": "vector3",
    "matrix": "matrix44",
}

_NON_CONVERTIBLE_PORT_TYPES = frozenset({
    "surfaceshader", "displacementshader", "volumeshader", "lightshader",
    "bsdf", "edf", "vdf", "material", "string", "filename", "token",
})


def _resolve_mtlx_conversion(
    sdr_reg: Any,
    src_dt: str,
    dst_dt: str,
    allow_two_hop: bool = True,
) -> Optional[List[Tuple[str, Sdf.ValueTypeName, Sdf.ValueTypeName, Dict[str, Tuple[Any, Sdf.ValueTypeName]]]]]:
    """Returns ordered Sdr-validated MaterialX conversion steps [(id, in_sdf, out_sdf, extra_inputs)], or None."""
    s_raw = (src_dt or "").strip().lower()
    d_raw = (dst_dt or "").strip().lower()
    s = _MTLX_CONV_ALIAS.get(s_raw, s_raw)
    d = _MTLX_CONV_ALIAS.get(d_raw, d_raw)
    if not s or not d or s == d:
        return None
    if s in _NON_CONVERTIBLE_PORT_TYPES or d in _NON_CONVERTIBLE_PORT_TYPES:
        return None

    in_sdf = _port_type_to_sdf(s)
    out_sdf = _port_type_to_sdf(d)

    # 1. Direct ND_convert_<src>_<dst> in MaterialX stdlib Sdr registry (note integer/boolean names!)
    cand_conv = f"ND_convert_{s}_{d}"
    if sdr_reg.GetShaderNodeByIdentifier(cand_conv) is not None:
        return [(cand_conv, in_sdf, out_sdf, {})]

    # 2. Color/Vector -> float: ND_luminance_color* outputs color3/color4 per stdlib; chain with ND_extract_color*(index=0) -> float
    if d == "float":
        if s in ("color3", "color4"):
            cand_lum = f"ND_luminance_{s}"
            cand_ext = f"ND_extract_{s}"
            has_lum = sdr_reg.GetShaderNodeByIdentifier(cand_lum) is not None
            has_ext = sdr_reg.GetShaderNodeByIdentifier(cand_ext) is not None
            if has_lum and has_ext:
                return [
                    (cand_lum, in_sdf, in_sdf, {}),
                    (cand_ext, in_sdf, Sdf.ValueTypeNames.Float, {"index": (0, Sdf.ValueTypeNames.Int)}),
                ]
            if has_ext:
                return [(cand_ext, in_sdf, Sdf.ValueTypeNames.Float, {"index": (0, Sdf.ValueTypeNames.Int)})]
        if s in ("vector2", "vector3", "vector4"):
            cand_ext = f"ND_extract_{s}"
            if sdr_reg.GetShaderNodeByIdentifier(cand_ext) is not None:
                return [(cand_ext, in_sdf, Sdf.ValueTypeNames.Float, {"index": (0, Sdf.ValueTypeNames.Int)})]

    # 3. 2-hop bridge via float (e.g. vector2 -> float -> color3) when no direct ND_convert exists
    if allow_two_hop and s != "float" and d != "float":
        to_float = _resolve_mtlx_conversion(sdr_reg, s, "float", allow_two_hop=False)
        from_float = _resolve_mtlx_conversion(sdr_reg, "float", d, allow_two_hop=False)
        if to_float and from_float:
            return to_float + from_float

    return None


def _render_context_for_kit(kit: str) -> str:
    if kit == "materialx":
        return "mtlx"
    if kit == "mdl":
        return "mdl"
    return UsdShade.Tokens.universalRenderContext


def author_builder(
    stage: Usd.Stage,
    prefix_path: str,
    builder: MaterialBuilder,
) -> Optional[str]:
    """Author a single MaterialBuilder as a UsdShade.Material prim on `stage`."""
    if not bool(builder.get_param_value("enabled", True)):
        return None

    from usd_composer.nodes.base import ensure_parent_hierarchy, validate_prim_path

    raw_mat_path = builder.get_material_prim_path(prefix_path)
    mat_path = validate_prim_path(raw_mat_path)
    if mat_path is None:
        return None

    ensure_parent_hierarchy(stage, mat_path)
    material = UsdShade.Material.Define(stage, mat_path)

    sdr_reg = Sdr.Registry()
    usd_shaders: Dict[str, UsdShade.Shader] = {}
    used_sh_names: set[str] = set()
    output_node: Optional[ShaderNodeInstance] = None

    # 1. Create UsdShade.Shader prims for all non-output shader nodes
    for nid, sh_node in builder.nodes.items():
        if sh_node.is_output_node:
            output_node = sh_node
            continue

        from usd_composer.core.material_network import _unique_name_in
        sh_name = _unique_name_in(used_sh_names, sh_node.name or "shader")
        used_sh_names.add(sh_name)
        sh_path = mat_path.AppendChild(sh_name)
        shader = UsdShade.Shader.Define(stage, sh_path)

        sdr_node = None
        if sh_node.kit == "mdl":
            mdl_asset = sh_node.mdl_asset or str(sh_node.get_param_value("mdl_file", "") or "")
            mdl_sub = sh_node.mdl_subid or str(sh_node.get_param_value("mdl_subidentifier", "") or "")
            if mdl_asset:
                shader.SetSourceAsset(Sdf.AssetPath(mdl_asset), "mdl")
            if mdl_sub:
                shader.SetSourceAssetSubIdentifier(mdl_sub, "mdl")
        else:
            shader.CreateIdAttr(sh_node.sdr_id)
            sdr_node = sdr_reg.GetShaderNodeByIdentifier(sh_node.sdr_id)

        connected_inputs = {
            c.target_port for c in builder.connections if c.target_node_id == nid
        }
        _author_shader_inputs(shader, sh_node, connected_inputs, sdr_node=sdr_node)
        usd_shaders[nid] = shader

    # 2. Wire shader-to-shader and shader-to-material-output connections
    render_ctx = _render_context_for_kit(builder.builder_type)
    conv_idx = 0

    # Collect PreviewSurface normal-map UsdUVTexture sources so usdchecker --strict passes cleanly
    preview_normal_tex_ids: set[str] = set()
    for conn in builder.connections:
        dst_inst = builder.nodes.get(conn.target_node_id)
        src_inst = builder.nodes.get(conn.source_node_id)
        if (
            dst_inst is not None
            and src_inst is not None
            and str(getattr(dst_inst, "sdr_id", "")).lower() == "usdpreviewsurface"
            and conn.target_port == "normal"
            and str(getattr(src_inst, "sdr_id", "")).lower() == "usduvtexture"
        ):
            preview_normal_tex_ids.add(src_inst.id)

    for tid in preview_normal_tex_ids:
        t_node = builder.nodes.get(tid)
        t_shader = usd_shaders.get(tid)
        if t_node is None or t_shader is None:
            continue
        scs_p = t_node.parameters.get("sourceColorSpace")
        if scs_p is None or str(scs_p.value or "").lower() != "raw":
            t_shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        sc_p = t_node.parameters.get("scale")
        if sc_p is None or sc_p.value == sc_p.default:
            t_shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        bi_p = t_node.parameters.get("bias")
        if bi_p is None or bi_p.value == bi_p.default:
            t_shader.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))

    for conn in builder.connections:
        src_inst = builder.nodes.get(conn.source_node_id)
        dst_inst = builder.nodes.get(conn.target_node_id)
        src_shader = usd_shaders.get(conn.source_node_id)
        if not src_inst or not dst_inst or src_shader is None:
            continue

        out_ports = {p.name: p for p in src_inst.get_output_ports()}
        out_def = out_ports.get(conn.source_port)
        src_dt = out_def.data_type if out_def else "surfaceshader"
        out_sdf = _port_type_to_sdf(src_dt)
        if src_inst.kit == "materialx" and src_inst.sdr_id:
            s_sdr = sdr_reg.GetShaderNodeByIdentifier(src_inst.sdr_id)
            s_out = s_sdr.GetShaderOutput(conn.source_port) if s_sdr is not None else None
            if s_out is not None:
                out_sdf = s_out.GetTypeAsSdfType().GetSdfType()
        src_shader.CreateOutput(conn.source_port, out_sdf)

        if dst_inst.is_output_node:
            if conn.target_port == "surface":
                mat_out = material.CreateSurfaceOutput(render_ctx)
                mat_out.ConnectToSource(src_shader.ConnectableAPI(), conn.source_port)
            elif conn.target_port == "displacement":
                mat_out = material.CreateDisplacementOutput(render_ctx)
                mat_out.ConnectToSource(src_shader.ConnectableAPI(), conn.source_port)
            elif conn.target_port == "volume":
                mat_out = material.CreateVolumeOutput(render_ctx)
                mat_out.ConnectToSource(src_shader.ConnectableAPI(), conn.source_port)
        else:
            dst_shader = usd_shaders.get(conn.target_node_id)
            if dst_shader is None:
                continue
            in_ports = {p.name: p for p in dst_inst.get_input_ports()}
            in_def = in_ports.get(conn.target_port)
            dst_dt = in_def.data_type if in_def else src_dt
            in_sdf = _port_type_to_sdf(dst_dt)
            if dst_inst.kit == "materialx" and dst_inst.sdr_id:
                d_sdr = sdr_reg.GetShaderNodeByIdentifier(dst_inst.sdr_id)
                d_in = d_sdr.GetShaderInput(conn.target_port) if d_sdr is not None else None
                if d_in is not None:
                    in_sdf = d_in.GetTypeAsSdfType().GetSdfType()
            dst_inp = dst_shader.CreateInput(conn.target_port, in_sdf)

            conv_steps = (
                _resolve_mtlx_conversion(sdr_reg, src_dt, dst_dt)
                if builder.builder_type == "materialx"
                else None
            )
            if conv_steps:
                cur_shader = src_shader
                cur_port = conn.source_port
                for conv_id, step_in_sdf, step_out_sdf, extra_inputs in conv_steps:
                    conv_idx += 1
                    conv_name = sanitize_usd_identifier(
                        f"mtlx_conv_{conv_idx}_{src_inst.name}_{conn.target_port}", "conv"
                    )
                    conv_sh = UsdShade.Shader.Define(stage, mat_path.AppendChild(conv_name))
                    conv_sh.CreateIdAttr(conv_id)
                    conv_in = conv_sh.CreateInput("in", step_in_sdf)
                    conv_in.ConnectToSource(cur_shader.ConnectableAPI(), cur_port)
                    for ex_name, (ex_val, ex_sdf) in extra_inputs.items():
                        conv_sh.CreateInput(ex_name, ex_sdf).Set(ex_val)
                    conv_sh.CreateOutput("out", step_out_sdf)
                    cur_shader = conv_sh
                    cur_port = "out"
                dst_inp.ConnectToSource(cur_shader.ConnectableAPI(), cur_port)
            else:
                dst_inp.ConnectToSource(src_shader.ConnectableAPI(), conn.source_port)

    return str(mat_path)


def author_material_network(
    stage: Usd.Stage,
    prefix_path: str,
    network: MaterialNetworkGraph,
) -> List[str]:
    """Author all enabled MaterialBuilders in `network` onto `stage`."""
    authored: List[str] = []
    for builder in network.builders.values():
        p = author_builder(stage, prefix_path, builder)
        if p:
            authored.append(p)
    return authored
