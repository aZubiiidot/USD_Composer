"""
UsdShade -> MaterialX XML (.mtlx) Serializer for Native ShaderGen (MDL & GLSL).

Translates a bound UsdShade.Material's `mtlx:surface` network into a
MaterialX 1.39 XML document containing:
  - A `<nodegraph name="NG_<mat>">` encapsulating all upstream procedural,
    texture, math, channel-swizzle (`separate3`/`separate4`/`extract`), and
    conversion (`convert`/`luminance`) nodes.
  - Top-level `<input name="<Node>__<param>" .../>` interface bindings on
    `<nodegraph>` (`interfacename="<Node>__<param>"`) so interactive slider
    changes update MDL argument blocks and GLSL uniforms in < 0.1 ms with
    zero shader recompile and an invariant topology hash.
  - A root surface shader (`<open_pbr_surface>` / `<standard_surface>` / etc.)
    wired to `NG_<mat>` outputs plus `<surfacematerial>`.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from pxr import Gf, Sdf, Sdr, Usd, UsdShade

from usd_composer.core.material_network import sanitize_usd_identifier

_LOGGER = logging.getLogger(__name__)

_SDF_TO_MTLX_TYPE: Dict[str, str] = {
    "float": "float",
    "double": "float",
    "half": "float",
    "int": "integer",
    "int64": "integer",
    "uint": "integer",
    "uint64": "integer",
    "bool": "boolean",
    "color3f": "color3",
    "color3d": "color3",
    "color3h": "color3",
    "color4f": "color4",
    "color4d": "color4",
    "color4h": "color4",
    "float2": "vector2",
    "double2": "vector2",
    "half2": "vector2",
    "texcoord2f": "vector2",
    "texcoord2d": "vector2",
    "texcoord2h": "vector2",
    "vector2f": "vector2",
    "float3": "vector3",
    "double3": "vector3",
    "half3": "vector3",
    "vector3f": "vector3",
    "vector3d": "vector3",
    "normal3f": "vector3",
    "point3f": "vector3",
    "texcoord3f": "vector3",
    "float4": "vector4",
    "double4": "vector4",
    "half4": "vector4",
    "vector4f": "vector4",
    "vector4d": "vector4",
    "asset": "filename",
    "string": "string",
    "token": "string",
    "matrix3d": "matrix33",
    "matrix4d": "matrix44",
}

_SDR_TOKEN_TO_MTLX: Dict[str, str] = {
    "bsdf": "BSDF",
    "edf": "EDF",
    "vdf": "VDF",
    "surfaceshader": "surfaceshader",
    "displacementshader": "displacementshader",
    "volumeshader": "volumeshader",
    "lightshader": "lightshader",
    "material": "material",
}

_CLOSURE_MTLX_TYPES = frozenset(_SDR_TOKEN_TO_MTLX.values())

# Geomprop and uniform-enum inputs that should NOT be exposed as scalar slider interface inputs.
_GEOMPROP_NAMES = frozenset({
    "position", "normal", "tangent", "bitangent", "texcoord",
    "geomprop", "geomcolor", "geometry_normal", "geometry_coat_normal",
    "geometry_tangent", "geometry_coat_tangent", "coat_normal",
})

_DIRECT_UNIFORM_ENUM_INPUTS = frozenset({
    "type", "style", "upaxis", "uaddressmode", "vaddressmode",
    "filtertype", "framerange", "frameendaction", "channels",
    "space", "index", "geomprop", "varname", "inner_angle", "outer_angle",
})


@dataclass
class SerializedMtlxGraph:
    xml: str
    topology_hash: str
    material_name: str
    nodegraph_name: str
    shader_node_name: str
    shader_id: str
    shader_category: str
    wired_surface_outputs: Dict[str, Tuple[str, str]] = field(default_factory=dict)  # surf_in -> (ng_out_name, mx_type)
    param_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # key -> {"node": prim_path, "param": pname, "type": mx_type, "value": str}
    texture_paths: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # node.input -> {"raw": ..., "path": ..., "udim_tiles": ..., "colorspace": ...}


def _sdf_to_mtlx_type(sdf_type_name: Any) -> str:
    low = str(sdf_type_name or "").strip().lower()
    return _SDF_TO_MTLX_TYPE.get(low, "string")


def _sdr_port_to_mtlx_type(sdr_port: Any) -> str:
    if sdr_port is None:
        return "float"
    try:
        meta = sdr_port.GetMetadata() or {}
        if "mtlxType" in meta:
            mt = str(meta["mtlxType"]).strip()
            return _SDR_TOKEN_TO_MTLX.get(mt.lower(), mt.lower())
    except Exception as _exc:
        _LOGGER.debug("Sdr port metadata mtlxType lookup skipped: %s", _exc)
    try:
        sdf_t = str(sdr_port.GetTypeAsSdfType().GetSdfType()).strip().lower()
        sdr_t = str(sdr_port.GetType() or "").strip().lower()
        if sdr_t in _SDR_TOKEN_TO_MTLX:
            return _SDR_TOKEN_TO_MTLX[sdr_t]
        if sdf_t == "token" and sdr_t == "terminal":
            p_nm = str(sdr_port.GetName() or "").lower()
            if "displacement" in p_nm:
                return "displacementshader"
            if "volume" in p_nm:
                return "volumeshader"
            if "light" in p_nm:
                return "lightshader"
            if "material" in p_nm:
                return "material"
            return "surfaceshader"
        mapped = _SDF_TO_MTLX_TYPE.get(sdf_t)
        if mapped:
            if sdr_t == "color" and mapped == "vector3":
                return "color3"
            return mapped
    except Exception as _exc:
        _LOGGER.debug("Sdr port type lookup failed: %s", _exc)
    return "float"


def _format_mtlx_value(val: Any, mx_type: str) -> str:
    def _f(x: Any, default: float = 0.0) -> str:
        try:
            fv = float(x)
            if not math.isfinite(fv):
                fv = default
        except (TypeError, ValueError):
            fv = default
        # Keep concise decimal representation accepted by MaterialX XML parsers
        s = f"{fv:.6g}"
        return "0" if s == "-0" else s

    if mx_type == "boolean":
        return "true" if bool(val) else "false"
    if mx_type == "integer":
        try:
            return str(int(float(val)))
        except (TypeError, ValueError):
            return "0"
    if mx_type == "float":
        if isinstance(val, (Gf.Vec2f, Gf.Vec3f, Gf.Vec4f, tuple, list)) and len(val) > 0:
            return _f(val[0], 0.0)
        return _f(val, 0.0)
    if mx_type == "vector2":
        if isinstance(val, (Gf.Vec2f, Gf.Vec2d, Gf.Vec3f, tuple, list)) and len(val) >= 2:
            return f"{_f(val[0])}, {_f(val[1])}"
        fv = _f(val, 0.0)
        return f"{fv}, {fv}"
    if mx_type in ("color3", "vector3"):
        if isinstance(val, (Gf.Vec3f, Gf.Vec3d, Gf.Vec4f, tuple, list)) and len(val) >= 3:
            return f"{_f(val[0])}, {_f(val[1])}, {_f(val[2])}"
        fv = _f(val, 0.0)
        return f"{fv}, {fv}, {fv}"
    if mx_type in ("color4", "vector4"):
        if isinstance(val, (Gf.Vec4f, Gf.Vec4d, tuple, list)) and len(val) >= 4:
            return f"{_f(val[0])}, {_f(val[1])}, {_f(val[2])}, {_f(val[3], 1.0)}"
        if isinstance(val, (Gf.Vec3f, Gf.Vec3d, tuple, list)) and len(val) == 3:
            return f"{_f(val[0])}, {_f(val[1])}, {_f(val[2])}, 1"
        fv = _f(val, 0.0)
        return f"{fv}, {fv}, {fv}, 1"
    if mx_type in ("matrix33", "matrix44"):
        dim = 3 if mx_type == "matrix33" else 4
        m_vals: List[str] = []
        if isinstance(val, (Gf.Matrix3d, Gf.Matrix3f, Gf.Matrix4d, Gf.Matrix4f)):
            for r in range(dim):
                for c in range(dim):
                    m_vals.append(_f(val[r, c], 1.0 if r == c else 0.0))
        elif isinstance(val, (tuple, list)):
            flat: List[Any] = []
            for row in val:
                if isinstance(row, (tuple, list)):
                    flat.extend(row)
                else:
                    flat.append(row)
            if len(flat) >= dim * dim:
                m_vals = [_f(flat[i]) for i in range(dim * dim)]
        elif isinstance(val, str):
            parts = [p.strip() for p in val.replace("(", "").replace(")", "").split(",") if p.strip()]
            if len(parts) >= dim * dim:
                m_vals = [_f(parts[i]) for i in range(dim * dim)]
        if len(m_vals) != dim * dim:
            m_vals = ["1" if r == c else "0" for r in range(dim) for c in range(dim)]
        return ", ".join(m_vals)
    if mx_type == "filename":
        if isinstance(val, Sdf.AssetPath):
            return str(val.resolvedPath or val.path or "")
        return str(val or "")
    return str(val if val is not None else "")


def _infer_mtlx_category(sh_id: str, sdr_node: Any) -> str:
    if sdr_node is not None:
        try:
            fam = str(sdr_node.GetFamily() or "").strip()
            if fam:
                return fam
        except Exception as _exc:
            _LOGGER.debug("SdrNode.GetFamily lookup failed: %s", _exc)
    low = (sh_id or "").strip()
    if low.startswith("ND_") or low.startswith("NG_"):
        body = low[3:]
        parts = body.split("_")
        if len(parts) >= 2:
            return "_".join(parts[:-1])
        return body
    return sanitize_usd_identifier(low, "node").lower()


def _resolve_connected_shader_source(
    inp: UsdShade.Input,
    visited: Optional[Set[str]] = None,
) -> Optional[Tuple[UsdShade.Shader, str]]:
    """Follows a UsdShade.Input through any NodeGraph boundaries to (source_shader, source_output_name)."""
    if not inp or not inp.HasConnectedSource():
        return None
    conns = inp.GetConnectedSources()
    if not conns or not conns[0]:
        return None
    if visited is None:
        visited = set()
    src = conns[0][0]
    prim = src.source.GetPrim()
    sname = str(getattr(src, "sourceName", "") or "out")
    key = f"{prim.GetPath().pathString}:{sname}"
    if key in visited:
        return None
    visited.add(key)

    if prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(prim)
        out_p = ng.GetOutput(sname) if sname else None
        if not out_p:
            outs = ng.GetOutputs()
            out_p = outs[0] if outs else None
        return _resolve_connected_shader_source(out_p, visited) if out_p else None
    if prim.IsA(UsdShade.Shader):
        return UsdShade.Shader(prim), (sname or "out")
    return None


def _normalize_mtlx_colorspace(cs_val: str) -> str:
    low = (cs_val or "").strip().lower()
    if not low:
        return ""
    if low in ("srgb", "srgb_texture", "srgb - texture"):
        return "srgb_texture"
    if low in ("raw", "linear", "lin_rec709", "lin_srgb", "none", "data"):
        return "lin_rec709"
    return cs_val.strip()


def usdshade_to_mtlx_xml(
    mat_or_prim: Any,
    tc: Usd.TimeCode = Usd.TimeCode.Default(),
    resolver: Any = None,
) -> Optional[SerializedMtlxGraph]:
    """
    Serializes a UsdShade.Material's `mtlx:surface` graph into a self-contained MaterialX 1.39 XML document.
    Returns None if the material has no MaterialX surface shader connection (e.g. UsdPreviewSurface or empty).
    """
    if mat_or_prim is None:
        return None
    if isinstance(mat_or_prim, UsdShade.Material):
        mat = mat_or_prim
    else:
        prim = mat_or_prim if isinstance(mat_or_prim, Usd.Prim) else None
        if prim is None or not prim.IsValid():
            return None
        mat = UsdShade.Material(prim)

    mat_prim = mat.GetPrim()
    if not mat_prim or not mat_prim.IsValid():
        return None

    surf_out = mat.GetSurfaceOutput("mtlx") or mat.GetOutput("mtlx:surface")
    if not surf_out or not surf_out.HasConnectedSource():
        # Check universal surface output only if it resolves to a MaterialX nodedef shader
        univ_out = mat.GetSurfaceOutput() or mat.GetOutput("surface")
        src_probe = _resolve_connected_shader_source(univ_out) if univ_out else None
        if src_probe is None:
            return None
        sid_probe = str(src_probe[0].GetIdAttr().Get() or "")
        if not (sid_probe.startswith("ND_") or "open_pbr" in sid_probe.lower() or "standard_surface" in sid_probe.lower()):
            return None
        surf_src = src_probe
    else:
        surf_src = _resolve_connected_shader_source(surf_out)

    if surf_src is None:
        return None
    surf_sh, _ = surf_src
    surf_id = str(surf_sh.GetIdAttr().Get() or "")
    if surf_id.lower() == "usdpreviewsurface":
        return None

    sdr_reg = Sdr.Registry()
    surf_sdr = sdr_reg.GetShaderNodeByIdentifier(surf_id) if surf_id else None
    surf_cat = _infer_mtlx_category(surf_id, surf_sdr)

    # Topologically collect all upstream shaders reachable from surf_sh
    ordered_upstream: List[UsdShade.Shader] = []
    seen_paths: Set[str] = set()
    active_stack: Set[str] = set()
    surf_path = surf_sh.GetPrim().GetPath().pathString

    def _visit(sh: UsdShade.Shader) -> None:
        pp = sh.GetPrim().GetPath().pathString
        if pp in seen_paths or pp in active_stack or pp == surf_path:
            return
        active_stack.add(pp)
        for inp in sorted(sh.GetInputs(), key=lambda x: x.GetBaseName()):
            resolved = _resolve_connected_shader_source(inp)
            if resolved is not None:
                _visit(resolved[0])
        active_stack.remove(pp)
        seen_paths.add(pp)
        ordered_upstream.append(sh)

    for s_inp in sorted(surf_sh.GetInputs(), key=lambda x: x.GetBaseName()):
        resolved = _resolve_connected_shader_source(s_inp)
        if resolved is not None:
            _visit(resolved[0])

    # Assign unique XML-safe node names
    used_names: Set[str] = set()
    path_to_mxname: Dict[str, str] = {}
    for sh in ordered_upstream:
        base_n = sanitize_usd_identifier(sh.GetPrim().GetName(), "node")
        cand = base_n
        suffix = 1
        while cand in used_names:
            suffix += 1
            cand = f"{base_n}_{suffix}"
        used_names.add(cand)
        path_to_mxname[sh.GetPrim().GetPath().pathString] = cand

    mat_name = sanitize_usd_identifier(mat_prim.GetName(), "Material")
    ng_name = f"NG_{mat_name}"
    surf_mx_name = sanitize_usd_identifier(surf_sh.GetPrim().GetName(), f"SR_{mat_name}")
    if surf_mx_name == mat_name or surf_mx_name == ng_name:
        surf_mx_name = f"SR_{mat_name}"

    root = ET.Element("materialx", {"version": "1.39", "colorspace": "lin_rec709"})
    ng_elem: Optional[ET.Element] = None
    if ordered_upstream:
        ng_elem = ET.SubElement(root, "nodegraph", {"name": ng_name})

    param_map: Dict[str, Dict[str, Any]] = {}
    texture_paths: Dict[str, Dict[str, Any]] = {}
    topo_parts: List[str] = [f"surf={surf_id}:{surf_cat}"]
    stage = mat_prim.GetStage()

    ng_interface_inputs: List[Tuple[str, str, str, Optional[str]]] = []

    # Build each upstream node inside <nodegraph>
    for sh in ordered_upstream:
        pp = sh.GetPrim().GetPath().pathString
        mx_name = path_to_mxname[pp]
        sid = str(sh.GetIdAttr().Get() or "")
        if sid == "ND_normalmap":
            scale_in = sh.GetInput("scale")
            scale_dt = str(scale_in.GetTypeName() or "").lower() if scale_in else ""
            sid = "ND_normalmap_vector2" if scale_dt in ("float2", "texcoord2f", "half2", "double2") else "ND_normalmap_float"
        sdr_n = sdr_reg.GetShaderNodeByIdentifier(sid) if sid else None
        cat = _infer_mtlx_category(sid, sdr_n)

        out_names = list(sdr_n.GetShaderOutputNames()) if sdr_n is not None else ["out"]
        is_multiout = len(out_names) > 1
        if is_multiout:
            node_mx_type = "multioutput"
        elif sdr_n is not None and out_names:
            node_mx_type = _sdr_port_to_mtlx_type(sdr_n.GetShaderOutput(out_names[0]))
        else:
            node_mx_type = _sdr_port_to_mtlx_type(None)
            # Infer from ND_* suffix if Sdr unavailable
            if sid.startswith("ND_normalmap"):
                node_mx_type = "vector3"
            elif "_" in sid:
                suf = sid.rsplit("_", 1)[-1].lower()
                if suf in ("float", "color3", "color4", "vector2", "vector3", "vector4", "integer", "boolean"):
                    node_mx_type = suf

        node_attrs: Dict[str, str] = {"name": mx_name, "type": node_mx_type}
        if sid.startswith("ND_") or sid.startswith("NG_"):
            node_attrs["nodedef"] = sid
        node_el = ET.SubElement(ng_elem, cat, node_attrs)  # type: ignore[arg-type]

        if is_multiout and sdr_n is not None:
            for on in out_names:
                out_t = _sdr_port_to_mtlx_type(sdr_n.GetShaderOutput(on))
                ET.SubElement(node_el, "output", {"name": on, "type": out_t})

        # Map USD inputs by base name
        usd_inputs: Dict[str, UsdShade.Input] = {
            inp.GetBaseName(): inp for inp in sh.GetInputs()
        }
        all_input_names: List[str] = []
        seen_in: Set[str] = set()
        if sdr_n is not None:
            for in_nm in sdr_n.GetShaderInputNames():
                if in_nm not in seen_in:
                    seen_in.add(in_nm)
                    all_input_names.append(in_nm)
        for in_nm in sorted(usd_inputs.keys()):
            if in_nm not in seen_in:
                seen_in.add(in_nm)
                all_input_names.append(in_nm)

        node_topo_edges: List[str] = []
        for in_nm in all_input_names:
            u_inp = usd_inputs.get(in_nm)
            sdr_in = sdr_n.GetShaderInput(in_nm) if sdr_n is not None else None
            mx_type = (
                _sdr_port_to_mtlx_type(sdr_in)
                if sdr_in is not None
                else (_sdf_to_mtlx_type(u_inp.GetTypeName()) if u_inp is not None else "float")
            )

            # 1. Connected input
            resolved_src = _resolve_connected_shader_source(u_inp) if u_inp is not None else None
            if resolved_src is not None:
                src_sh, src_port = resolved_src
                src_pp = src_sh.GetPrim().GetPath().pathString
                src_mx = path_to_mxname.get(src_pp)
                if src_mx:
                    conn_attrs: Dict[str, str] = {
                        "name": in_nm,
                        "type": mx_type,
                        "nodename": src_mx,
                    }
                    src_sid = str(src_sh.GetIdAttr().Get() or "")
                    src_sdr = sdr_reg.GetShaderNodeByIdentifier(src_sid) if src_sid else None
                    src_outs = list(src_sdr.GetShaderOutputNames()) if src_sdr is not None else ["out"]
                    if len(src_outs) > 1 and src_port:
                        conn_attrs["output"] = src_port
                    ET.SubElement(node_el, "input", conn_attrs)
                    node_topo_edges.append(f"{in_nm}<-{src_mx}.{src_port}")
                    continue

            # 2. Unconnected leaf input
            if mx_type in _CLOSURE_MTLX_TYPES:
                continue
            authored_val = u_inp.Get(tc) if u_inp is not None else None
            if authored_val is None and u_inp is not None:
                authored_val = u_inp.Get(Usd.TimeCode.Default())
            sdr_def = sdr_in.GetDefaultValue() if sdr_in is not None else None

            if (
                in_nm in ("geomprop", "varname")
                and (cat in ("geompropvalue", "UsdPrimvarReader") or sid.startswith(("ND_geompropvalue", "ND_UsdPrimvarReader")))
                and not str(authored_val if authored_val is not None else (sdr_def or "")).strip()
            ):
                authored_val = "st"

            # Skip unauthored geomprops (e.g. position, texcoord) so MaterialX uses defaultgeomprop
            if authored_val is None and (sdr_def is None or in_nm in _GEOMPROP_NAMES):
                continue

            raw_val = authored_val if authored_val is not None else sdr_def
            val_str = _format_mtlx_value(raw_val, mx_type)

            # ColorSpace metadata if present on input attribute (or shader sourceColorSpace input)
            cs_str: Optional[str] = None
            if u_inp is not None:
                attr = u_inp.GetAttr()
                if attr and attr.HasColorSpace():
                    cs_norm = _normalize_mtlx_colorspace(str(attr.GetColorSpace() or ""))
                    if cs_norm:
                        cs_str = cs_norm
            if not cs_str and mx_type == "filename":
                scs_in = sh.GetInput("sourceColorSpace")
                if scs_in is not None:
                    scs_v = scs_in.Get(tc)
                    if scs_v:
                        cs_norm = _normalize_mtlx_colorspace(str(scs_v))
                        if cs_norm:
                            cs_str = cs_norm

            if mx_type == "filename":
                resolved_path = val_str
                udim_tiles: Dict[int, str] = {}
                if val_str and resolver is not None:
                    try:
                        attr = u_inp.GetAttr() if u_inp is not None else None
                        p_res, udim_tiles = resolver.resolve_udim_tiles(stage, val_str, attr=attr, tc=tc)
                        # Preserve <UDIM> pattern path cleanly when multiple tiles exist
                        if "<udim>" in val_str.lower() and p_res:
                            import re as _re
                            base_dir = os.path.dirname(p_res)
                            fname_pat = os.path.basename(_re.sub(r"<udim>", "<UDIM>", val_str.replace("\\", "/"), flags=_re.IGNORECASE))
                            resolved_path = os.path.normpath(os.path.join(base_dir, fname_pat)).replace("\\", "/")
                        elif p_res:
                            resolved_path = p_res.replace("\\", "/")
                    except Exception as _exc:
                        _LOGGER.debug("MaterialX UDIM path resolution failed for '%s': %s", val_str, _exc)
                if (
                    not cs_str
                    and resolved_path
                    and node_mx_type in ("color3", "color4")
                    and cat != "triplanarprojection"
                ):
                    try:
                        from usd_composer.core.color_manager import ColorManager
                        cm = ColorManager.get_instance()
                        if not cm.is_linear_colorspace(cm.resolve_file_colorspace(resolved_path)):
                            cs_str = "srgb_texture"
                    except Exception as _exc:
                        _LOGGER.debug("ColorManager colorspace lookup skipped for '%s': %s", resolved_path, _exc)
                f_attrs: Dict[str, str] = {"name": in_nm, "type": "filename", "value": resolved_path}
                if cs_str and cat != "triplanarprojection":
                    f_attrs["colorspace"] = cs_str
                ET.SubElement(node_el, "input", f_attrs)
                tex_key = f"{mx_name}.{in_nm}"
                texture_paths[tex_key] = {
                    "raw": val_str,
                    "path": resolved_path,
                    "udim_tiles": dict(udim_tiles),
                    "colorspace": cs_str or "",
                }
                node_topo_edges.append(f"{in_nm}=file:{resolved_path}:cs={cs_str or ''}")
            elif mx_type in ("string", "matrix33", "matrix44") or in_nm in _DIRECT_UNIFORM_ENUM_INPUTS:
                # Structural enum/string/matrix stays direct on node & enters topology hash when non-default
                s_attrs: Dict[str, str] = {"name": in_nm, "type": mx_type, "value": val_str}
                ET.SubElement(node_el, "input", s_attrs)
                node_topo_edges.append(f"{in_nm}=enum:{val_str}")
            else:
                # Scalar / color / vector / bool / int leaf -> expose via NG interface for 0ms uniform/arg_block updates!
                iface_name = f"{mx_name}__{in_nm}"
                in_attrs: Dict[str, str] = {
                    "name": in_nm,
                    "type": mx_type,
                    "interfacename": iface_name,
                }
                ET.SubElement(node_el, "input", in_attrs)
                ng_interface_inputs.append((iface_name, mx_type, val_str, cs_str))
                param_map[iface_name] = {
                    "node": pp,
                    "node_name": mx_name,
                    "param": in_nm,
                    "type": mx_type,
                    "value": val_str,
                }

        topo_parts.append(f"node={mx_name}:{sid}:" + ",".join(node_topo_edges))

    # Populate <nodegraph> interface inputs at top of <nodegraph> (valid MaterialX element ordering)
    if ng_elem is not None and ng_interface_inputs:
        for idx, (iface_name, mx_type, val_str, cs_str) in enumerate(ng_interface_inputs):
            i_attrs: Dict[str, str] = {"name": iface_name, "type": mx_type, "value": val_str}
            if cs_str:
                i_attrs["colorspace"] = cs_str
            ng_elem.insert(idx, ET.Element("input", i_attrs))

    # Build root surface shader & wire connected inputs through <nodegraph> outputs
    surf_attrs: Dict[str, str] = {"name": surf_mx_name, "type": "surfaceshader"}
    if surf_id.startswith("ND_") or surf_id.startswith("NG_"):
        surf_attrs["nodedef"] = surf_id
    surf_el = ET.SubElement(root, surf_cat, surf_attrs)
    wired_surface_outputs: Dict[str, Tuple[str, str]] = {}

    usd_surf_inputs: Dict[str, UsdShade.Input] = {
        inp.GetBaseName(): inp for inp in surf_sh.GetInputs()
    }
    surf_in_names: List[str] = []
    seen_surf_in: Set[str] = set()
    if surf_sdr is not None:
        for in_nm in surf_sdr.GetShaderInputNames():
            if in_nm not in seen_surf_in:
                seen_surf_in.add(in_nm)
                surf_in_names.append(in_nm)
    for in_nm in sorted(usd_surf_inputs.keys()):
        if in_nm not in seen_surf_in:
            seen_surf_in.add(in_nm)
            surf_in_names.append(in_nm)

    surf_topo_edges: List[str] = []
    for in_nm in surf_in_names:
        u_inp = usd_surf_inputs.get(in_nm)
        sdr_in = surf_sdr.GetShaderInput(in_nm) if surf_sdr is not None else None
        mx_type = (
            _sdr_port_to_mtlx_type(sdr_in)
            if sdr_in is not None
            else (_sdf_to_mtlx_type(u_inp.GetTypeName()) if u_inp is not None else "float")
        )
        resolved_src = _resolve_connected_shader_source(u_inp) if u_inp is not None else None
        if resolved_src is not None and ng_elem is not None:
            src_sh, src_port = resolved_src
            src_pp = src_sh.GetPrim().GetPath().pathString
            src_mx = path_to_mxname.get(src_pp)
            if src_mx:
                out_name = f"out_{in_nm}"
                ng_out_attrs: Dict[str, str] = {
                    "name": out_name,
                    "type": mx_type,
                    "nodename": src_mx,
                }
                src_sid = str(src_sh.GetIdAttr().Get() or "")
                src_sdr = sdr_reg.GetShaderNodeByIdentifier(src_sid) if src_sid else None
                src_outs = list(src_sdr.GetShaderOutputNames()) if src_sdr is not None else ["out"]
                if len(src_outs) > 1 and src_port:
                    ng_out_attrs["output"] = src_port
                ET.SubElement(ng_elem, "output", ng_out_attrs)
                ET.SubElement(
                    surf_el,
                    "input",
                    {"name": in_nm, "type": mx_type, "nodegraph": ng_name, "output": out_name},
                )
                wired_surface_outputs[in_nm] = (out_name, mx_type)
                surf_topo_edges.append(f"{in_nm}<-{src_mx}.{src_port}")
                continue

        authored_val = u_inp.Get(tc) if u_inp is not None else None
        if authored_val is None and u_inp is not None:
            authored_val = u_inp.Get(Usd.TimeCode.Default())
        sdr_def = sdr_in.GetDefaultValue() if sdr_in is not None else None
        if authored_val is None and (sdr_def is None or in_nm in _GEOMPROP_NAMES):
            continue
        raw_val = authored_val if authored_val is not None else sdr_def
        val_str = _format_mtlx_value(raw_val, mx_type)
        ET.SubElement(surf_el, "input", {"name": in_nm, "type": mx_type, "value": val_str})
        param_map[f"{surf_mx_name}.{in_nm}"] = {
            "node": surf_path,
            "node_name": surf_mx_name,
            "param": in_nm,
            "type": mx_type,
            "value": val_str,
        }

    topo_parts.append(f"root={surf_mx_name}")
    topo_parts.append("wires=" + ",".join(surf_topo_edges))

    # Root <surfacematerial>
    sm_el = ET.SubElement(root, "surfacematerial", {"name": mat_name, "type": "material"})
    ET.SubElement(sm_el, "input", {"name": "surfaceshader", "type": "surfaceshader", "nodename": surf_mx_name})

    ET.indent(root, space="  ")
    xml_str = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")
    topo_hash = hashlib.sha256("|".join(topo_parts).encode("utf-8")).hexdigest()[:24]

    return SerializedMtlxGraph(
        xml=xml_str,
        topology_hash=topo_hash,
        material_name=mat_name,
        nodegraph_name=ng_name,
        shader_node_name=surf_mx_name,
        shader_id=surf_id,
        shader_category=surf_cat,
        wired_surface_outputs=wired_surface_outputs,
        param_map=param_map,
        texture_paths=texture_paths,
    )
