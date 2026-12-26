"""
Material Network Data Model & Dynamic Shader Kit Registry (PreviewSurface, MaterialX/OpenPBR, MDL).

Provides:
- `MaterialKitRegistry`: Dynamically discovers shader definitions from OpenUSD's `pxr.Sdr.Registry`
  (806 MaterialX nodes, `UsdPreviewSurface`/`UsdUVTexture`/`UsdTransform2d`/`UsdPrimvarReader`,
  and NVIDIA MDL via `query_sdr_mdl_node`) and converts `SdrShaderProperty` metadata into
  `Parameter` and `ShaderPortDef` definitions.
- `ShaderNodeInstance`, `ShaderConnection`, `MaterialBuilder`, `MaterialNetworkGraph`:
  Serializable two-level (Builder <-> Dive-in Shader Graph) model compatible with `ParameterPanel`.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from pxr import Gf, Sdf, Sdr

from usd_composer.core.parameters import Parameter, ParamType

_LOGGER = logging.getLogger(__name__)


BUILDER_TYPE_META: Dict[str, Tuple[str, str]] = {
    "materialx": ("MaterialX Builder", "#e57e25"),
    "preview": ("PreviewSurface Builder", "#4ea1d3"),
    "mdl": ("MDL Builder", "#76b900"),
}

_MTLX_STARTER_PRIMARY_INPUTS: Dict[str, Tuple[str, ...]] = {
    "open_pbr_surface": (
        "base_color",
        "base_weight",
        "base_metalness",
        "specular_roughness",
        "emission_color",
        "geometry_normal",
        "geometry_opacity",
    ),
    "standard_surface": (
        "base_color",
        "base",
        "metalness",
        "specular_roughness",
        "emission_color",
        "normal",
        "opacity",
    ),
    "UsdPreviewSurface": (
        "diffuseColor",
        "roughness",
        "metallic",
        "emissiveColor",
        "normal",
        "opacity",
    ),
}

_BUILTIN_MDL_SHADERS: List[Tuple[str, str, str, str]] = [
    ("mdl:OmniPBR", "OmniPBR", "OmniPBR.mdl", "OmniPBR"),
    ("mdl:OmniPBR_ClearCoat", "OmniPBR ClearCoat", "OmniPBR_ClearCoat.mdl", "OmniPBR_ClearCoat"),
    ("mdl:OmniPBR_Opacity", "OmniPBR Opacity", "OmniPBR_Opacity.mdl", "OmniPBR_Opacity"),
    ("mdl:OmniGlass", "OmniGlass", "OmniGlass.mdl", "OmniGlass"),
    ("mdl:OmniSurface", "OmniSurface", "OmniSurface.mdl", "OmniSurface"),
    ("mdl:OmniSurfaceLite", "OmniSurface Lite", "OmniSurfaceLite.mdl", "OmniSurfaceLite"),
    ("mdl:OmniEmissive", "OmniEmissive", "OmniEmissive.mdl", "OmniEmissive"),
    ("mdl:SimPBR", "SimPBR", "SimPBR.mdl", "SimPBR"),
]


def sanitize_usd_identifier(raw: str, fallback: str = "node") -> str:
    """Convert any user string into a valid USD prim/shader identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (raw or "").strip()).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


_DIGIT_ENDING_FAMILY_CACHE: Optional[Set[str]] = None


def _get_digit_ending_families() -> Set[str]:
    """Returns sanitized shader families that intrinsically end in a digit (e.g. separate3, combine4)."""
    global _DIGIT_ENDING_FAMILY_CACHE
    if _DIGIT_ENDING_FAMILY_CACHE is not None:
        return _DIGIT_ENDING_FAMILY_CACHE
    out: Set[str] = {
        "separate2", "separate3", "separate4",
        "combine2", "combine3", "combine4",
    }
    try:
        reg = MaterialKitRegistry.get_instance()
        for spec in reg._specs.values():
            fam = sanitize_usd_identifier(spec.family, "")
            if fam and fam[-1].isdigit():
                out.add(fam)
    except Exception as _exc:
        _LOGGER.debug("Digit-ending shader family cache preload skipped: %s", _exc)
    _DIGIT_ENDING_FAMILY_CACHE = out
    return out


def next_default_identifier(existing: Set[str], type_stem: str) -> str:
    """LOP-parity auto-increment naming for newly created Material Network nodes/builders:
    - open_pbr_surface -> open_pbr_surface1 -> open_pbr_surface2
    - separate3        -> separate3_1       -> separate3_2 (never strips trailing type digit!)
    """
    clean = sanitize_usd_identifier(type_stem, "node")
    stem = f"{clean}_" if clean[-1].isdigit() else clean
    idx = 1
    cand = f"{stem}{idx}"
    while cand in existing:
        idx += 1
        cand = f"{stem}{idx}"
    return cand


def _unique_name_in(
    existing: Set[str],
    base: str,
    preserve_digit_stem: bool = False,
) -> str:
    """Sanitizes `base` and returns a collision-free identifier with LOP-parity incrementing."""
    base_clean = sanitize_usd_identifier(base, "node")
    if base_clean not in existing:
        return base_clean

    m_under = re.match(r"^(.*_)(\d+)$", base_clean)
    if m_under:
        stem = m_under.group(1)
        idx = int(m_under.group(2)) + 1
        width = len(m_under.group(2))
        cand = f"{stem}{idx:0{width}d}" if width > 1 and m_under.group(2).startswith("0") else f"{stem}{idx}"
        while cand in existing:
            idx += 1
            cand = f"{stem}{idx:0{width}d}" if width > 1 and m_under.group(2).startswith("0") else f"{stem}{idx}"
        return cand

    if preserve_digit_stem or base_clean in _get_digit_ending_families():
        stem = f"{base_clean}_"
        idx = 1
        cand = f"{stem}{idx}"
        while cand in existing:
            idx += 1
            cand = f"{stem}{idx}"
        return cand

    m = re.match(r"^(.*?)(\d+)$", base_clean)
    if m:
        stem = m.group(1) or base_clean
        num_str = m.group(2)
        idx = int(num_str) + 1
        width = len(num_str)
        cand = f"{stem}{idx:0{width}d}"
    else:
        stem = f"{base_clean}_"
        idx = 1
        cand = f"{stem}{idx}"
        width = 1
    while cand in existing:
        idx += 1
        cand = f"{stem}{idx:0{width}d}" if m else f"{stem}{idx}"
    return cand


def _pretty_label(name: str) -> str:
    if not name:
        return "Param"
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.replace("_", " "))
    return " ".join(w.capitalize() for w in s.split())


def _clean_float_default(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if f != f or abs(f) > 1e12:  # Reject NaN, Inf, or uninitialized FLT_MAX sentinels
        return 0.0
    return round(f, 6)


def _normalize_port_data_type(
    sdf_type_str: str,
    sdr_type_str: str = "",
    prop_name: str = "",
    shader_id: str = "",
) -> str:
    st = (sdf_type_str or "").lower()
    rt = (sdr_type_str or "").lower()
    if rt in ("surfaceshader", "displacementshader", "volumeshader", "lightshader", "bsdf", "edf", "vdf"):
        return rt
    # OpenUSD Sdr reports MaterialX / UsdPreviewSurface shader outputs as sdrType="terminal" with sdfType="token".
    # Check terminal/struct BEFORE string/token so surface/displacement/volume outputs keep their true shader type!
    if rt in ("terminal", "struct"):
        hint = f"{prop_name} {shader_id}".lower()
        if "displacement" in hint:
            return "displacementshader"
        if "volume" in hint:
            return "volumeshader"
        if "light" in hint:
            return "lightshader"
        return "surfaceshader"
    if "color4" in st:
        return "color4"
    if "color3" in st or rt == "color":
        return "color3"
    if "float4" in st or "double4" in st:
        return "vector4"
    if "normal3" in st:
        return "normal3"
    if "float3" in st or "vector3" in st or "point3" in st:
        return "vector3"
    if "float2" in st or "double2" in st:
        return "vector2"
    if st in ("float", "double", "half"):
        return "float"
    if st in ("int", "int64", "uint", "integer"):
        return "integer"
    if st in ("bool", "boolean"):
        return "boolean"
    if st == "asset":
        return "filename"
    if st in ("string", "token"):
        return "string"
    if "matrix3" in st:
        return "matrix33"
    if "matrix" in st:
        return "matrix44"
    return rt or st or "float"


def _coerce_default(val: Any, param_type: ParamType) -> Any:
    if val is None:
        if param_type == ParamType.FLOAT:
            return 0.0
        if param_type == ParamType.INT:
            return 0
        if param_type == ParamType.BOOL:
            return False
        if param_type in (ParamType.COLOR3, ParamType.VEC3):
            return [0.0, 0.0, 0.0]
        if param_type in (ParamType.COLOR4, ParamType.VEC4):
            return [0.0, 0.0, 0.0, 1.0]
        if param_type == ParamType.VEC2:
            return [0.0, 0.0]
        return ""
    if isinstance(val, Sdf.AssetPath):
        return str(val.path or val.resolvedPath or "")
    if isinstance(val, (Gf.Vec2f, Gf.Vec2d, Gf.Vec2i)):
        return [int(val[0]), int(val[1])] if param_type == ParamType.INT2 else [_clean_float_default(val[0]), _clean_float_default(val[1])]
    if isinstance(val, (Gf.Vec3f, Gf.Vec3d, Gf.Vec3i)):
        return [_clean_float_default(val[0]), _clean_float_default(val[1]), _clean_float_default(val[2])]
    if isinstance(val, (Gf.Vec4f, Gf.Vec4d, Gf.Vec4i)):
        return [_clean_float_default(val[0]), _clean_float_default(val[1]), _clean_float_default(val[2]), _clean_float_default(val[3])]
    if param_type == ParamType.FLOAT:
        return _clean_float_default(val)
    if param_type == ParamType.INT:
        try:
            iv = int(val)
            return iv if abs(iv) < 1_000_000_000 else 0
        except (TypeError, ValueError):
            return 0
    if param_type == ParamType.BOOL:
        return bool(val)
    if param_type in (ParamType.STRING, ParamType.FILE_LOAD, ParamType.CHOICE):
        return str(val)
    if isinstance(val, (tuple, list)):
        return [_clean_float_default(x) if isinstance(x, (int, float)) else x for x in val]
    return val


def _sdr_prop_to_param_type(sdf_type_str: str, sdr_type_str: str, options: List[Any]) -> ParamType:
    if options:
        return ParamType.CHOICE
    st = (sdf_type_str or "").lower()
    rt = (sdr_type_str or "").lower()
    if "asset" in st or rt == "filename":
        return ParamType.FILE_LOAD
    if "color4" in st:
        return ParamType.COLOR4
    if "color3" in st or rt == "color":
        return ParamType.COLOR3
    if "float4" in st:
        return ParamType.VEC4
    if "float3" in st or "vector3" in st or "normal3" in st or "point3" in st:
        return ParamType.VEC3
    if "float2" in st:
        return ParamType.VEC2
    if st == "bool":
        return ParamType.BOOL
    if st in ("int", "int64", "uint"):
        return ParamType.INT
    if st in ("float", "double", "half"):
        return ParamType.FLOAT
    return ParamType.STRING


_MTLX_XML_META: Optional[Dict[Tuple[str, str], Dict[str, str]]] = None


def _get_official_mtlx_xml_meta() -> Dict[Tuple[str, str], Dict[str, str]]:
    """
    Loads official ASWF MaterialX XML metadata (`uimin`, `uimax`, `uisoftmin`, `uisoftmax`,
    `uistep`, `uiname`, `uifolder`, `enum`, `enumvalues`, `doc`) from bundled OpenUSD
    `libraries/**/*.mtlx` files so every MaterialX node uses exact specification bounds & UI hints.
    """
    global _MTLX_XML_META
    if _MTLX_XML_META is not None:
        return _MTLX_XML_META
    table: Dict[Tuple[str, str], Dict[str, str]] = {}
    root_dir = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "OpenUSD-SDK", "libraries")
    )
    if os.path.isdir(root_dir):
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for fn in filenames:
                if not fn.endswith(".mtlx") or fn.endswith("_ng.mtlx") or fn.endswith("_impl.mtlx"):
                    continue
                fpath = os.path.join(dirpath, fn)
                try:
                    tree = ET.parse(fpath)
                    xml_root = tree.getroot()
                    for nd in xml_root.findall("nodedef"):
                        nd_name = nd.attrib.get("name", "")
                        if not nd_name:
                            continue
                        for inp in nd.findall("input"):
                            iname = inp.attrib.get("name", "")
                            if not iname:
                                continue
                            rec = {}
                            for k in (
                                "uimin", "uimax", "uisoftmin", "uisoftmax", "uistep",
                                "uiname", "uifolder", "enum", "enumvalues", "doc",
                            ):
                                if k in inp.attrib:
                                    rec[k] = inp.attrib[k]
                            if rec:
                                table[(nd_name, iname)] = rec
                except Exception:
                    continue
    _MTLX_XML_META = table
    return table


def _parse_meta_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if "," in s:
        s = s.split(",", 1)[0].strip()
    try:
        return float(s)
    except ValueError:
        return None


def _infer_shader_param_bounds(
    pname: str,
    param_type: ParamType,
    meta_min: Optional[float] = None,
    meta_max: Optional[float] = None,
    meta_step: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if param_type not in (ParamType.FLOAT, ParamType.INT):
        return None, None, None
    n = (pname or "").lower()
    is_int = param_type == ParamType.INT

    mn = meta_min
    mx = meta_max
    st = meta_step

    if mn is None or mx is None or (mx <= mn):
        if "ior" in n:
            d_min, d_max = 1.0, 3.0
        elif "luminance" in n:
            d_min, d_max = 0.0, 100.0
        elif "temp" in n:
            d_min, d_max = 1000.0, 15000.0
        elif "octaves" in n:
            d_min, d_max = 1.0, 10.0
        elif "lacunarity" in n:
            d_min, d_max = 1.0, 5.0
        elif any(k in n for k in ("pivot", "offset", "bias", "lift", "hue")):
            d_min, d_max = -1.0, 1.0
        elif any(
            k in n
            for k in (
                "weight", "rough", "metal", "opacity", "blend", "clearcoat",
                "sheen", "anisotropy", "transmission", "subsurface", "influence",
                "desaturation", "diminish", "jitter", "fuzz", "ao_to_diffuse",
                "coat", "specular", "thin_film", "dispersion", "threshold",
            )
        ):
            d_min, d_max = 0.0, 1.0
        elif is_int and any(k in n for k in ("axis", "type", "style", "mode")):
            d_min, d_max = 0.0, 4.0
        elif is_int:
            d_min, d_max = 0.0, 100.0
        else:
            d_min, d_max = 0.0, 10.0

        if mn is None:
            mn = d_min
        if mx is None or mx <= mn:
            mx = max(d_max, mn + (4.0 if is_int else 1.0))

    if st is None:
        if is_int:
            st = 1.0
        elif (mx - mn) <= 2.0:
            st = 0.01
        elif (mx - mn) <= 20.0:
            st = 0.1
        else:
            st = 1.0

    return float(mn), float(mx), float(st)


def _classify_mtlx_category(family: str, category: str, sdr_id: str) -> str:
    fam = (family or "").lower()
    cat = (category or "").lower()
    sid = (sdr_id or "").lower()
    if cat in ("surfaceshader", "displacementshader", "volumeshader", "material", "lightshader"):
        return "Surface & Material"
    if cat in ("bsdf", "edf", "vdf") or fam.startswith("lama"):
        return "BSDF & Lama"
    if any(k in fam for k in ("image", "tiledimage", "triplanar")):
        return "Texture & Image"
    if any(k in fam for k in ("noise", "fractal", "worley", "cellnoise", "ramp", "checkerboard", "split")):
        return "Procedural"
    if any(k in fam for k in ("colorcorrect", "hsv", "remap", "range", "contrast", "luminance", "saturate", "mix", "over", "burn", "dodge", "screen")):
        return "Color"
    if any(k in fam for k in ("texcoord", "position", "normal", "tangent", "bitangent", "geomprop", "place2d", "normalmap", "bump", "heighttonormal")):
        return "Geometry & UV"
    if any(k in fam for k in ("add", "subtract", "multiply", "divide", "power", "clamp", "invert", "abs", "sin", "cos", "tan", "dot", "cross", "normalize", "magnitude", "distance", "floor", "ceil", "round", "min", "max", "smoothstep", "modulo")):
        return "Math"
    if any(k in fam for k in ("separate", "combine", "convert", "swizzle", "extract", "constant", "switch")):
        return "Channel & Convert"
    if "shader" in sid:
        return "Surface & Material"
    return "Utility"


@dataclass(frozen=True)
class ShaderPortDef:
    name: str
    label: str
    data_type: str
    direction: str  # "input" | "output"
    default: Any = None
    page: str = ""
    is_primary: bool = False


@dataclass
class ShaderNodeSpec:
    spec_id: str
    kit: str  # "preview" | "materialx" | "mdl"
    label: str
    category: str
    family: str
    signatures: Dict[str, str] = field(default_factory=dict)  # sig_name -> sdr_id
    default_signature: str = ""
    is_output_node: bool = False
    mdl_asset: str = ""
    mdl_subid: str = ""


class MaterialKitRegistry:
    """Singleton registry discovering PreviewSurface, MaterialX/OpenPBR, and MDL shader specs."""

    _instance: Optional["MaterialKitRegistry"] = None

    def __init__(self) -> None:
        self._specs: Dict[str, ShaderNodeSpec] = {}
        self._kit_loaded: Set[str] = set()
        self._ports_cache: Dict[Tuple[str, str], Tuple[List[ShaderPortDef], List[ShaderPortDef]]] = {}

    @classmethod
    def get_instance(cls) -> "MaterialKitRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def ensure_kit(self, kit: str) -> None:
        if kit in self._kit_loaded:
            return
        self._kit_loaded.add(kit)
        if kit == "preview":
            self._load_preview_kit()
        elif kit == "materialx":
            self._load_materialx_kit()
        elif kit == "mdl":
            self._load_mdl_kit()

    def get_specs_for_kit(self, kit: str) -> List[ShaderNodeSpec]:
        self.ensure_kit(kit)
        return [s for s in self._specs.values() if s.kit == kit]

    def get_spec(self, spec_id: str) -> Optional[ShaderNodeSpec]:
        if ":" in spec_id:
            prefix = spec_id.split(":", 1)[0]
            kit = "materialx" if prefix == "mtlx" else prefix
            if kit in ("preview", "materialx", "mdl"):
                self.ensure_kit(kit)
        return self._specs.get(spec_id)

    def _register_spec(self, spec: ShaderNodeSpec) -> None:
        self._specs[spec.spec_id] = spec

    def _load_preview_kit(self) -> None:
        self._register_spec(
            ShaderNodeSpec(
                spec_id="preview:__output__",
                kit="preview",
                label="Material Output",
                category="Output",
                family="__output__",
                signatures={"default": "preview:__output__"},
                default_signature="default",
                is_output_node=True,
            )
        )
        reg = Sdr.Registry()
        for sdr_id, label, cat in (
            ("UsdPreviewSurface", "UsdPreviewSurface", "Surface"),
            ("UsdUVTexture", "UsdUVTexture", "Texture"),
            ("UsdTransform2d", "UsdTransform2d", "UV / Transform"),
        ):
            n = reg.GetShaderNodeByIdentifier(sdr_id)
            if n:
                self._register_spec(
                    ShaderNodeSpec(
                        spec_id=f"preview:{sdr_id}",
                        kit="preview",
                        label=label,
                        category=cat,
                        family=sdr_id,
                        signatures={"default": sdr_id},
                        default_signature="default",
                    )
                )

        # Group UsdPrimvarReader_* under one polymorphic spec
        pr_sigs: Dict[str, str] = {}
        for n in reg.GetShaderNodesByFamily():
            ident = str(n.GetIdentifier())
            if ident.startswith("UsdPrimvarReader_"):
                sig = ident[len("UsdPrimvarReader_"):]
                pr_sigs[sig] = ident
        if pr_sigs:
            def_sig = "float2" if "float2" in pr_sigs else sorted(pr_sigs.keys())[0]
            self._register_spec(
                ShaderNodeSpec(
                    spec_id="preview:UsdPrimvarReader",
                    kit="preview",
                    label="UsdPrimvarReader",
                    category="Geometry / Primvar",
                    family="UsdPrimvarReader",
                    signatures=dict(sorted(pr_sigs.items())),
                    default_signature=def_sig,
                )
            )

    def _load_materialx_kit(self) -> None:
        self._register_spec(
            ShaderNodeSpec(
                spec_id="mtlx:__output__",
                kit="materialx",
                label="Material Output",
                category="Output",
                family="__output__",
                signatures={"default": "mtlx:__output__"},
                default_signature="default",
                is_output_node=True,
            )
        )
        _mtlx_excluded_families = frozenset({
            "surfacematerial",
            "volumematerial",
            "LamaSurface",
            "light",
            "directional_light",
            "point_light",
            "spot_light",
            "osl_set_ci",
        })
        reg = Sdr.Registry()
        grouped: Dict[str, List[Any]] = {}
        for n in reg.GetShaderNodesByFamily():
            if n.GetSourceType() != "mtlx":
                continue
            fam = str(n.GetFamily() or n.GetIdentifier())
            if fam in _mtlx_excluded_families:
                continue
            grouped.setdefault(fam, []).append(n)

        for fam, nodes_list in sorted(grouped.items()):
            sigs: Dict[str, str] = {}
            cat_hint = ""
            for n in nodes_list:
                ident = str(n.GetIdentifier())
                if not cat_hint:
                    cat_hint = str(n.GetCategory() or "")
                sig_name = self._extract_mtlx_signature(ident, fam)
                if sig_name in sigs:
                    sig_name = ident
                sigs[sig_name] = ident

            if not sigs:
                continue
            preferred_order = ("surfaceshader", "color3", "float", "vector3", "vector2", "color4", "bsdf")
            def_sig = next((p for p in preferred_order if p in sigs), sorted(sigs.keys())[0])
            nice_lbl = f"MtlX {_pretty_label(fam)}"
            if fam == "open_pbr_surface":
                nice_lbl = "OpenPBR Surface"
            elif fam == "standard_surface":
                nice_lbl = "Standard Surface"
            category = _classify_mtlx_category(fam, cat_hint, sigs[def_sig])
            self._register_spec(
                ShaderNodeSpec(
                    spec_id=f"mtlx:{fam}",
                    kit="materialx",
                    label=nice_lbl,
                    category=category,
                    family=fam,
                    signatures=dict(sorted(sigs.items())),
                    default_signature=def_sig,
                )
            )

    @staticmethod
    def _extract_mtlx_signature(ident: str, family: str) -> str:
        prefix = f"ND_{family}_"
        if ident.startswith(prefix):
            return ident[len(prefix):] or "default"
        if ident == f"ND_{family}":
            return "default"
        parts = ident.split("_")
        return parts[-1] if len(parts) > 1 else "default"

    def _load_mdl_kit(self) -> None:
        self._register_spec(
            ShaderNodeSpec(
                spec_id="mdl:__output__",
                kit="mdl",
                label="MDL Material Output",
                category="Output",
                family="__output__",
                signatures={"default": "mdl:__output__"},
                default_signature="default",
                is_output_node=True,
            )
        )
        for spec_id, label, mdl_asset, subid in _BUILTIN_MDL_SHADERS:
            self._register_spec(
                ShaderNodeSpec(
                    spec_id=spec_id,
                    kit="mdl",
                    label=label,
                    category="NVIDIA Core Surface",
                    family=subid,
                    signatures={"default": subid},
                    default_signature="default",
                    mdl_asset=mdl_asset,
                    mdl_subid=subid,
                )
            )
        self._register_spec(
            ShaderNodeSpec(
                spec_id="mdl:CustomMDL",
                kit="mdl",
                label="Custom MDL File",
                category="Custom",
                family="CustomMDL",
                signatures={"default": "CustomMDL"},
                default_signature="default",
            )
        )

    def get_ports_for_shader(
        self,
        kit: str,
        sdr_id: str,
        spec_id: str = "",
        mdl_asset: str = "",
        mdl_subid: str = "",
    ) -> Tuple[List[ShaderPortDef], List[ShaderPortDef]]:
        if spec_id.endswith(":__output__"):
            if kit == "preview":
                return (
                    [
                        ShaderPortDef("surface", "Surface", "surfaceshader", "input", is_primary=True),
                        ShaderPortDef("displacement", "Displacement", "displacementshader", "input", is_primary=True),
                    ],
                    [],
                )
            return (
                [
                    ShaderPortDef("surface", "Surface", "surfaceshader", "input", is_primary=True),
                    ShaderPortDef("displacement", "Displacement", "displacementshader", "input", is_primary=True),
                    ShaderPortDef("volume", "Volume", "volumeshader", "input", is_primary=True),
                ],
                [],
            )

        if kit == "mdl":
            # MDL shaders output a single mdl surface terminal; inputs are queried lazily via Sdr
            cache_key = (kit, f"{mdl_asset}::{mdl_subid}")
            if cache_key in self._ports_cache:
                return self._ports_cache[cache_key]
            inputs: List[ShaderPortDef] = []
            if mdl_asset:
                from usd_composer.renderer.mdl_parser import query_sdr_mdl_node
                meta = query_sdr_mdl_node(raw_asset=mdl_asset, sub_id=mdl_subid)
                if meta:
                    for idx, item in enumerate(meta.get("inputs", [])):
                        dt = _normalize_port_data_type(item.get("type", ""), item.get("type", ""))
                        inputs.append(
                            ShaderPortDef(
                                name=item["name"],
                                label=_pretty_label(item["name"]),
                                data_type=dt,
                                direction="input",
                                default=item.get("default"),
                                is_primary=(idx < 5),
                            )
                        )
            outputs = [ShaderPortDef("out", "Surface Out", "surfaceshader", "output", is_primary=True)]
            if mdl_asset:
                self._ports_cache[cache_key] = (inputs, outputs)
            return inputs, outputs

        cache_key = (kit, sdr_id)
        if cache_key in self._ports_cache:
            return self._ports_cache[cache_key]

        reg = Sdr.Registry()
        node = reg.GetShaderNodeByIdentifier(sdr_id)
        if not node:
            return [], []

        fam = str(node.GetFamily() or "")
        primary_set = set(_MTLX_STARTER_PRIMARY_INPUTS.get(fam, ()))
        in_names = list(node.GetShaderInputNames())
        inputs = []
        for idx, in_name in enumerate(in_names):
            prop = node.GetShaderInput(in_name)
            if not prop:
                continue
            sdf_str = str(prop.GetTypeAsSdfType().GetSdfType())
            dt = _normalize_port_data_type(sdf_str, str(prop.GetType()), prop_name=str(in_name), shader_id=sdr_id)
            lbl = str(prop.GetLabel() or "") or _pretty_label(in_name)
            page = str(prop.GetPage() or "")
            is_prim = (in_name in primary_set) if primary_set else (idx < 4)
            inputs.append(
                ShaderPortDef(
                    name=str(in_name),
                    label=lbl,
                    data_type=dt,
                    direction="input",
                    default=prop.GetDefaultValue(),
                    page=page,
                    is_primary=is_prim,
                )
            )

        outputs = []
        for out_name in node.GetShaderOutputNames():
            prop = node.GetShaderOutput(out_name)
            if not prop:
                continue
            sdf_str = str(prop.GetTypeAsSdfType().GetSdfType())
            dt = _normalize_port_data_type(sdf_str, str(prop.GetType()), prop_name=str(out_name), shader_id=sdr_id)
            outputs.append(
                ShaderPortDef(
                    name=str(out_name),
                    label=str(prop.GetLabel() or "") or _pretty_label(out_name),
                    data_type=dt,
                    direction="output",
                    is_primary=True,
                )
            )

        self._ports_cache[cache_key] = (inputs, outputs)
        return inputs, outputs

    def build_parameters_for_shader(
        self,
        kit: str,
        sdr_id: str,
        spec_id: str = "",
        mdl_asset: str = "",
        mdl_subid: str = "",
    ) -> Dict[str, Parameter]:
        params: Dict[str, Parameter] = {}
        if spec_id.endswith(":__output__"):
            return params

        if kit == "mdl":
            if spec_id == "mdl:CustomMDL":
                params["mdl_file"] = Parameter(
                    name="mdl_file",
                    label="MDL File",
                    param_type=ParamType.FILE_LOAD,
                    default=mdl_asset or "",
                    file_filter="MDL Files (*.mdl);;All Files (*.*)",
                )
                params["mdl_subidentifier"] = Parameter(
                    name="mdl_subidentifier",
                    label="Subidentifier",
                    param_type=ParamType.STRING,
                    default=mdl_subid or "",
                    placeholder="Material function name (optional)",
                )
            if mdl_asset:
                from usd_composer.renderer.mdl_parser import query_sdr_mdl_node
                meta = query_sdr_mdl_node(raw_asset=mdl_asset, sub_id=mdl_subid)
                if meta:
                    for item in meta.get("inputs", []):
                        pname = str(item["name"])
                        tstr = str(item.get("type", "float"))
                        pt = _sdr_prop_to_param_type(tstr, tstr, [])
                        dval = _coerce_default(item.get("default"), pt)
                        mn, mx, st_v = _infer_shader_param_bounds(pname, pt)
                        params[pname] = Parameter(
                            name=pname,
                            label=_pretty_label(pname),
                            param_type=pt,
                            default=dval,
                            min_value=mn,
                            max_value=mx,
                            step=st_v,
                        )
            return params

        reg = Sdr.Registry()
        node = reg.GetShaderNodeByIdentifier(sdr_id)
        if not node:
            return params

        for in_name in node.GetShaderInputNames():
            prop = node.GetShaderInput(in_name)
            if not prop:
                continue
            sdf_str = str(prop.GetTypeAsSdfType().GetSdfType())
            sdr_t = str(prop.GetType())
            # Non-parameter terminal shader ports (e.g. bsdf/edf/surfaceshader inputs) don't need value editors
            if sdr_t.lower() in ("bsdf", "edf", "vdf", "surfaceshader", "displacementshader", "volumeshader"):
                continue
            raw_opts = prop.GetOptions() or []
            opts = [str(o[0]) for o in raw_opts if o and o[0] is not None]
            pt = _sdr_prop_to_param_type(sdf_str, sdr_t, opts)
            dval = _coerce_default(prop.GetDefaultValue(), pt)
            if pt == ParamType.CHOICE and opts and dval not in opts:
                dval = opts[0]
            xml_meta = _get_official_mtlx_xml_meta().get((sdr_id, str(in_name)), {}) if kit == "materialx" else {}
            lbl = str(xml_meta.get("uiname") or prop.GetLabel() or "") or _pretty_label(in_name)
            page = str(xml_meta.get("uifolder") or prop.GetPage() or "")
            help_txt = str(xml_meta.get("doc") or prop.GetHelp() or "")
            meta = dict(prop.GetMetadata() or {})
            for mk, mv in xml_meta.items():
                meta.setdefault(mk, mv)
            # MaterialX UI spec: prefer softmin/softmax for interactive slider range, falling back to uimin/uimax
            m_min = _parse_meta_float(
                xml_meta.get("uisoftmin")
                or xml_meta.get("uimin")
                or meta.get("uisoftmin")
                or meta.get("uimin")
            )
            m_max = _parse_meta_float(
                xml_meta.get("uisoftmax")
                or xml_meta.get("uimax")
                or meta.get("uisoftmax")
                or meta.get("uimax")
            )
            m_step = _parse_meta_float(xml_meta.get("uistep") or meta.get("uistep"))
            if kit == "materialx" and sdr_id.startswith("ND_displacement_") and str(in_name) == "scale":
                # Standard MaterialX Sdr default 1.0 causes 1m sphere bloat on default metersPerUnit=1 stages.
                dval = 0.05
                mn, mx, st_v = 0.0, 0.5, 0.01
            else:
                if (
                    kit == "materialx"
                    and str(in_name) in ("geomprop", "varname")
                    and not str(dval or "").strip()
                    and ("geompropvalue" in sdr_id.lower() or "primvarreader" in sdr_id.lower())
                ):
                    dval = "st"
                mn, mx, st_v = _infer_shader_param_bounds(str(in_name), pt, m_min, m_max, m_step)
            p_kwargs: Dict[str, Any] = {
                "name": str(in_name),
                "label": lbl,
                "param_type": pt,
                "default": dval,
                "options": opts,
                "min_value": mn,
                "max_value": mx,
                "step": st_v,
                "help_text": help_txt,
            }
            if page:
                p_kwargs["section"] = page
                p_kwargs["section_style"] = "collapsible"
            if pt == ParamType.FILE_LOAD:
                p_kwargs["file_filter"] = (
                    "Image & Texture Files (*.exr *.hdr *.png *.jpg *.jpeg *.tif *.tiff *.tga *.tx);;"
                    "All Files (*.*)"
                )
            params[str(in_name)] = Parameter(**p_kwargs)
        return params


# =====================================================================
# SHADER NODE, CONNECTION, BUILDER & GRAPH MODEL
# =====================================================================

class ShaderNodeInstance:
    """Single shader node inside a MaterialBuilder (ParameterPanel-compatible)."""

    def __init__(
        self,
        name: str,
        spec_id: str,
        kit: str,
        signature: str,
        sdr_id: str,
        position: Tuple[float, float] = (0.0, 0.0),
        node_id: Optional[str] = None,
        expanded_ports: bool = False,
        mdl_asset: str = "",
        mdl_subid: str = "",
    ) -> None:
        self.id: str = node_id or str(uuid.uuid4())
        self.name: str = name
        self.spec_id: str = spec_id
        self.kit: str = kit
        self.signature: str = signature
        self.sdr_id: str = sdr_id
        self.position: Tuple[float, float] = (float(position[0]), float(position[1]))
        self.expanded_ports: bool = bool(expanded_ports)
        self.mdl_asset: str = mdl_asset
        self.mdl_subid: str = mdl_subid
        self.last_error: Optional[str] = None
        self.gl_fallback_reason: Optional[str] = None

        spec = MaterialKitRegistry.get_instance().get_spec(spec_id)
        self.nice_name: str = spec.label if spec else name
        self.node_type: str = spec_id
        self.is_output_node: bool = bool(spec.is_output_node) if spec else spec_id.endswith(":__output__")
        self.parameters: Dict[str, Parameter] = MaterialKitRegistry.get_instance().build_parameters_for_shader(
            kit, sdr_id, spec_id=spec_id, mdl_asset=mdl_asset, mdl_subid=mdl_subid
        )

    def get_available_signatures(self) -> List[str]:
        spec = MaterialKitRegistry.get_instance().get_spec(self.spec_id)
        return list(spec.signatures.keys()) if spec and len(spec.signatures) > 1 else []

    def set_signature(self, new_sig: str) -> bool:
        spec = MaterialKitRegistry.get_instance().get_spec(self.spec_id)
        if not spec or new_sig not in spec.signatures or new_sig == self.signature:
            return False
        old_vals = {
            k: (p.param_type, copy.deepcopy(p.value))
            for k, p in self.parameters.items()
            if p.value != p.default
        }
        self.signature = new_sig
        self.sdr_id = spec.signatures[new_sig]
        self.parameters = MaterialKitRegistry.get_instance().build_parameters_for_shader(
            self.kit, self.sdr_id, spec_id=self.spec_id, mdl_asset=self.mdl_asset, mdl_subid=self.mdl_subid
        )
        for k, (old_pt, v) in old_vals.items():
            if k in self.parameters and self.parameters[k].param_type == old_pt:
                self.parameters[k].set_value_silent(v)
        return True

    def get_input_ports(self) -> List[ShaderPortDef]:
        ins, _ = MaterialKitRegistry.get_instance().get_ports_for_shader(
            self.kit, self.sdr_id, spec_id=self.spec_id, mdl_asset=self.mdl_asset, mdl_subid=self.mdl_subid
        )
        return ins

    def get_output_ports(self) -> List[ShaderPortDef]:
        _, outs = MaterialKitRegistry.get_instance().get_ports_for_shader(
            self.kit, self.sdr_id, spec_id=self.spec_id, mdl_asset=self.mdl_asset, mdl_subid=self.mdl_subid
        )
        return outs

    def get_driven_inputs(self) -> Dict[str, str]:
        """Returns {input_port_name: 'source_node.source_port'} for all inputs driven by incoming wires."""
        builder = getattr(self, "_builder", None)
        if builder is None:
            return {}
        driven: Dict[str, str] = {}
        for c in builder.connections:
            if c.target_node_id == self.id:
                src = builder.nodes.get(c.source_node_id)
                src_label = f"{src.name}.{c.source_port}" if src else c.source_port
                driven[c.target_port] = src_label
        return driven

    def get_param_value(self, name: str, default: Any = None, evaluate: bool = True) -> Any:
        p = self.parameters.get(name)
        return p.value if p is not None else default

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True) -> None:
        p = self.parameters.get(name)
        if p is not None:
            p.set_value_silent(value)
        if self.spec_id == "mdl:CustomMDL" and name in ("mdl_file", "mdl_subidentifier"):
            self.mdl_asset = str(self.get_param_value("mdl_file", "") or "")
            self.mdl_subid = str(self.get_param_value("mdl_subidentifier", "") or "")
            if not self.mdl_subid and self.mdl_asset:
                self.mdl_subid = os.path.splitext(os.path.basename(self.mdl_asset))[0]
                if "mdl_subidentifier" in self.parameters:
                    self.parameters["mdl_subidentifier"].set_value_silent(self.mdl_subid)
            old_vals = {k: copy.deepcopy(pr.value) for k, pr in self.parameters.items()}
            self.parameters = MaterialKitRegistry.get_instance().build_parameters_for_shader(
                self.kit, self.sdr_id, spec_id=self.spec_id, mdl_asset=self.mdl_asset, mdl_subid=self.mdl_subid
            )
            for k, v in old_vals.items():
                if k in self.parameters:
                    self.parameters[k].set_value_silent(v)

    def get_actions(self) -> list:
        return []

    def to_dict(self) -> Dict[str, Any]:
        authored_params = {}
        for pname, p in self.parameters.items():
            if p.value != p.default:
                authored_params[pname] = copy.deepcopy(p.value)
        return {
            "id": self.id,
            "name": self.name,
            "spec_id": self.spec_id,
            "kit": self.kit,
            "signature": self.signature,
            "sdr_id": self.sdr_id,
            "position": [self.position[0], self.position[1]],
            "expanded_ports": self.expanded_ports,
            "mdl_asset": self.mdl_asset,
            "mdl_subid": self.mdl_subid,
            "params": authored_params,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShaderNodeInstance":
        pos = data.get("position", [0.0, 0.0])
        inst = cls(
            name=str(data.get("name", "shader1")),
            spec_id=str(data.get("spec_id", "")),
            kit=str(data.get("kit", "materialx")),
            signature=str(data.get("signature", "default")),
            sdr_id=str(data.get("sdr_id", "")),
            position=(float(pos[0]), float(pos[1])),
            node_id=data.get("id"),
            expanded_ports=bool(data.get("expanded_ports", False)),
            mdl_asset=str(data.get("mdl_asset", "")),
            mdl_subid=str(data.get("mdl_subid", "")),
        )
        for k, v in (data.get("params") or {}).items():
            if k in inst.parameters:
                inst.parameters[k].set_value_silent(copy.deepcopy(v))
        return inst


@dataclass
class ShaderConnection:
    source_node_id: str
    source_port: str
    target_node_id: str
    target_port: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_node_id": self.source_node_id,
            "source_port": self.source_port,
            "target_node_id": self.target_node_id,
            "target_port": self.target_port,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShaderConnection":
        return cls(
            id=str(data.get("id") or uuid.uuid4()),
            source_node_id=str(data["source_node_id"]),
            source_port=str(data["source_port"]),
            target_node_id=str(data["target_node_id"]),
            target_port=str(data["target_port"]),
        )


class MaterialBuilder:
    """Top-level Material Builder container (PreviewSurface / MaterialX / MDL)."""

    def __init__(
        self,
        name: str,
        builder_type: str,
        position: Tuple[float, float] = (0.0, 0.0),
        builder_id: Optional[str] = None,
    ) -> None:
        self.id: str = builder_id or str(uuid.uuid4())
        self.name: str = sanitize_usd_identifier(name, "material1")
        self.builder_type: str = builder_type if builder_type in BUILDER_TYPE_META else "materialx"
        self.position: Tuple[float, float] = (float(position[0]), float(position[1]))
        self.nice_name: str = BUILDER_TYPE_META[self.builder_type][0]
        self.node_type: str = f"builder_{self.builder_type}"

        self.parameters: Dict[str, Parameter] = {
            "enabled": Parameter(
                name="enabled",
                label="Enabled",
                param_type=ParamType.BOOL,
                default=True,
                inline=True,
            ),
            "custom_path": Parameter(
                name="custom_path",
                label="Custom Material Path",
                param_type=ParamType.STRING,
                default="",
                placeholder="(Auto: <Prefix>/<BuilderName>)",
            ),
        }
        self.nodes: Dict[str, ShaderNodeInstance] = {}
        self.connections: List[ShaderConnection] = []
        self.last_error: Optional[str] = None
        self.gl_fallback_reason: Optional[str] = None

    def get_param_value(self, name: str, default: Any = None, evaluate: bool = True) -> Any:
        p = self.parameters.get(name)
        return p.value if p is not None else default

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True) -> None:
        p = self.parameters.get(name)
        if p is not None:
            p.set_value_silent(value)

    def get_actions(self) -> list:
        return []

    def get_material_prim_path(self, prefix: str = "/World/materials") -> str:
        custom = str(self.get_param_value("custom_path", "") or "").strip()
        if custom.startswith("/"):
            return custom
        clean_prefix = "/" + "/".join(seg for seg in str(prefix or "/World/materials").split("/") if seg)
        if clean_prefix == "/":
            return f"/{self.name}"
        return f"{clean_prefix}/{self.name}"

    def add_node(
        self,
        spec_id: str,
        name: Optional[str] = None,
        position: Tuple[float, float] = (0.0, 0.0),
        signature: Optional[str] = None,
    ) -> Optional[ShaderNodeInstance]:
        spec = MaterialKitRegistry.get_instance().get_spec(spec_id)
        if spec is None or spec.kit != self.builder_type:
            return None
        sig = signature if (signature and signature in spec.signatures) else spec.default_signature
        sdr_id = spec.signatures.get(sig, spec.spec_id)
        existing_names = {n.name for n in self.nodes.values()}
        base_stem = "material_output" if spec.is_output_node else sanitize_usd_identifier(spec.family, "shader")
        req_name = (name or "").strip() if name else ""
        if req_name:
            req_clean = sanitize_usd_identifier(req_name, base_stem)
            preserve_digit = bool(req_clean == base_stem and base_stem[-1].isdigit())
            final_name = _unique_name_in(existing_names, req_clean, preserve_digit_stem=preserve_digit)
        elif spec.is_output_node:
            final_name = _unique_name_in(existing_names, "material_output")
        else:
            final_name = next_default_identifier(existing_names, base_stem)
        inst = ShaderNodeInstance(
            name=final_name,
            spec_id=spec.spec_id,
            kit=spec.kit,
            signature=sig,
            sdr_id=sdr_id,
            position=position,
            mdl_asset=spec.mdl_asset,
            mdl_subid=spec.mdl_subid,
        )
        inst._builder = self
        self.nodes[inst.id] = inst
        return inst

    def remove_node(self, node_id: str) -> None:
        if node_id in self.nodes:
            del self.nodes[node_id]
        self.connections = [
            c for c in self.connections if c.source_node_id != node_id and c.target_node_id != node_id
        ]

    def rename_node(self, node_id: str, new_name: str) -> str:
        node = self.nodes.get(node_id)
        if not node:
            return ""
        others = {n.name for nid, n in self.nodes.items() if nid != node_id}
        clean = sanitize_usd_identifier(new_name, node.name)
        if clean in others:
            clean = _unique_name_in(others, clean)
        node.name = clean
        return clean

    def _creates_cycle(self, src_id: str, dst_id: str) -> bool:
        if src_id == dst_id:
            return True
        adj: Dict[str, List[str]] = {}
        for c in self.connections:
            adj.setdefault(c.source_node_id, []).append(c.target_node_id)
        stack = [dst_id]
        visited = set()
        while stack:
            cur = stack.pop()
            if cur == src_id:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj.get(cur, []))
        return False

    def connect(
        self,
        source_node_id: str,
        source_port: str,
        target_node_id: str,
        target_port: str,
    ) -> Optional[ShaderConnection]:
        if source_node_id not in self.nodes or target_node_id not in self.nodes:
            return None
        if self._creates_cycle(source_node_id, target_node_id):
            return None
        # Replace existing connection into the same target port
        self.connections = [
            c for c in self.connections
            if not (c.target_node_id == target_node_id and c.target_port == target_port)
        ]
        conn = ShaderConnection(
            source_node_id=source_node_id,
            source_port=source_port,
            target_node_id=target_node_id,
            target_port=target_port,
        )
        self.connections.append(conn)
        return conn

    def disconnect(self, conn_id: str) -> None:
        self.connections = [c for c in self.connections if c.id != conn_id]

    def disconnect_target_port(self, target_node_id: str, target_port: str) -> None:
        self.connections = [
            c for c in self.connections
            if not (c.target_node_id == target_node_id and c.target_port == target_port)
        ]

    def prune_invalid_connections(self) -> None:
        valid: List[ShaderConnection] = []
        for c in self.connections:
            src = self.nodes.get(c.source_node_id)
            dst = self.nodes.get(c.target_node_id)
            if not src or not dst:
                continue
            src_names = {p.name for p in src.get_output_ports()}
            dst_names = {p.name for p in dst.get_input_ports()}
            if c.source_port in src_names and c.target_port in dst_names:
                valid.append(c)
        self.connections = valid

    def is_node_driving_displacement(self, node_id: str) -> bool:
        """Returns True if `node_id` feeds any MaterialOutput `displacement` port in this builder."""
        if not node_id or node_id not in self.nodes:
            return False
        out_ids = {nid for nid, n in self.nodes.items() if n.is_output_node}
        if not out_ids:
            return False
        rev_adj: Dict[str, List[str]] = {}
        frontier: List[str] = []
        for c in self.connections:
            if c.target_node_id in out_ids:
                if str(c.target_port or "").lower() == "displacement":
                    frontier.append(c.source_node_id)
            else:
                rev_adj.setdefault(c.target_node_id, []).append(c.source_node_id)
        visited: Set[str] = set()
        while frontier:
            cur = frontier.pop()
            if cur == node_id:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            frontier.extend(rev_adj.get(cur, ()))
        return False

    def auto_layout(self) -> None:
        """Left-to-right topological layout of internal shader nodes."""
        if not self.nodes:
            return
        depths: Dict[str, int] = {nid: 0 for nid in self.nodes}
        for _ in range(len(self.nodes)):
            changed = False
            for c in self.connections:
                if c.source_node_id in depths and c.target_node_id in depths:
                    nd = depths[c.source_node_id] + 1
                    if nd > depths[c.target_node_id]:
                        depths[c.target_node_id] = nd
                        changed = True
            if not changed:
                break
        columns: Dict[int, List[ShaderNodeInstance]] = {}
        for nid, d in depths.items():
            columns.setdefault(d, []).append(self.nodes[nid])
        for col_idx, col_nodes in sorted(columns.items()):
            col_nodes.sort(key=lambda n: n.position[1])
            x = col_idx * 280.0
            for row_idx, n in enumerate(col_nodes):
                n.position = (x, row_idx * 190.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "builder_type": self.builder_type,
            "position": [self.position[0], self.position[1]],
            "params": {k: copy.deepcopy(p.value) for k, p in self.parameters.items() if p.value != p.default},
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "connections": [c.to_dict() for c in self.connections],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MaterialBuilder":
        pos = data.get("position", [0.0, 0.0])
        b = cls(
            name=sanitize_usd_identifier(str(data.get("name", "material1") or "material1"), "material1"),
            builder_type=str(data.get("builder_type", "materialx")),
            position=(float(pos[0]), float(pos[1])),
            builder_id=data.get("id"),
        )
        for k, v in (data.get("params") or {}).items():
            if k in b.parameters:
                b.parameters[k].set_value_silent(copy.deepcopy(v))
        seen_names: Set[str] = set()
        for nd in data.get("nodes", []):
            inst = ShaderNodeInstance.from_dict(nd)
            inst.name = _unique_name_in(seen_names, inst.name or "shader")
            seen_names.add(inst.name)
            inst._builder = b
            b.nodes[inst.id] = inst
        for cd in data.get("connections", []):
            b.connections.append(ShaderConnection.from_dict(cd))
        return b


class MaterialNetworkGraph:
    """Collection of MaterialBuilder containers owned by a MaterialLibraryNode."""

    def __init__(self) -> None:
        self.builders: Dict[str, MaterialBuilder] = {}

    def _unique_builder_name(self, base: str) -> str:
        """Returns a sanitized, collision-free MaterialBuilder name within this library."""
        existing = {b.name for b in self.builders.values()}
        return _unique_name_in(existing, base or "material1")

    def create_builder(
        self,
        builder_type: str,
        name: Optional[str] = None,
        position: Tuple[float, float] = (0.0, 0.0),
        with_starter_nodes: bool = True,
    ) -> MaterialBuilder:
        btype = builder_type if builder_type in BUILDER_TYPE_META else "materialx"
        existing = {b.name for b in self.builders.values()}
        req_name = (name or "").strip() if name else ""
        if req_name:
            final_name = _unique_name_in(existing, req_name)
        else:
            default_stem = {
                "materialx": "mtlx_material",
                "preview": "preview_material",
                "mdl": "mdl_material",
            }[btype]
            final_name = next_default_identifier(existing, default_stem)
        builder = MaterialBuilder(name=final_name, builder_type=btype, position=position)
        if with_starter_nodes:
            self._populate_starter_network(builder)
        self.builders[builder.id] = builder
        return builder

    @staticmethod
    def _populate_starter_network(builder: MaterialBuilder) -> None:
        if builder.builder_type == "materialx":
            surf = builder.add_node("mtlx:open_pbr_surface", name="openpbr_surface1", position=(0.0, 0.0))
            out = builder.add_node("mtlx:__output__", name="material_output", position=(320.0, 20.0))
            if surf and out:
                builder.connect(surf.id, "out", out.id, "surface")
        elif builder.builder_type == "preview":
            surf = builder.add_node("preview:UsdPreviewSurface", name="preview_surface1", position=(0.0, 0.0))
            out = builder.add_node("preview:__output__", name="material_output", position=(320.0, 20.0))
            if surf and out:
                builder.connect(surf.id, "surface", out.id, "surface")
        elif builder.builder_type == "mdl":
            surf = builder.add_node("mdl:OmniPBR", name="omnipbr1", position=(0.0, 0.0))
            out = builder.add_node("mdl:__output__", name="mdl_output", position=(320.0, 20.0))
            if surf and out:
                builder.connect(surf.id, "out", out.id, "surface")

    def remove_builder(self, builder_id: str) -> None:
        self.builders.pop(builder_id, None)

    def rename_builder(self, builder_id: str, new_name: str) -> str:
        b = self.builders.get(builder_id)
        if not b:
            return ""
        others = {bid: ob.name for bid, ob in self.builders.items() if bid != builder_id}
        clean = sanitize_usd_identifier(new_name, b.name)
        if clean in set(others.values()):
            clean = _unique_name_in(set(others.values()), clean)
        b.name = clean
        return clean

    def duplicate_builder(self, builder_id: str, offset: Tuple[float, float] = (40.0, 40.0)) -> Optional[MaterialBuilder]:
        src = self.builders.get(builder_id)
        if not src:
            return None
        clone_data = src.to_dict()
        clone_data["id"] = str(uuid.uuid4())
        existing = {b.name for b in self.builders.values()}
        clone_data["name"] = _unique_name_in(existing, src.name)
        clone_data["position"] = [src.position[0] + offset[0], src.position[1] + offset[1]]
        id_map: Dict[str, str] = {}
        for nd in clone_data["nodes"]:
            old_id = nd["id"]
            new_id = str(uuid.uuid4())
            id_map[old_id] = new_id
            nd["id"] = new_id
        for cd in clone_data["connections"]:
            cd["id"] = str(uuid.uuid4())
            cd["source_node_id"] = id_map.get(cd["source_node_id"], cd["source_node_id"])
            cd["target_node_id"] = id_map.get(cd["target_node_id"], cd["target_node_id"])
        clone = MaterialBuilder.from_dict(clone_data)
        self.builders[clone.id] = clone
        return clone

    def to_dict(self) -> Dict[str, Any]:
        return {"builders": [b.to_dict() for b in self.builders.values()]}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MaterialNetworkGraph":
        graph = cls()
        if not data:
            return graph
        seen_names: Set[str] = set()
        for bd in data.get("builders", []):
            b = MaterialBuilder.from_dict(bd)
            b.name = _unique_name_in(seen_names, b.name or "material1")
            seen_names.add(b.name)
            graph.builders[b.id] = b
        return graph


def builder_is_displacement_driven(builder: Optional[MaterialBuilder], target_obj: Any) -> bool:
    """Returns True when `target_obj` is a ShaderNodeInstance driving displacement in `builder`."""
    if builder is None or target_obj is None or target_obj is builder:
        return False
    nid = getattr(target_obj, "id", None)
    if not nid:
        return False
    return bool(builder.is_node_driving_displacement(nid))


def sync_material_network_diagnostics(stage, mat_prefix: str, network: MaterialNetworkGraph) -> None:
    """Validates MaterialX/MDL builders statically on cook and merges any compiler diagnostics."""
    if network is None or stage is None:
        return
    try:
        from pxr import UsdShade
        from usd_composer.renderer.material_compiler import MaterialCompiler
    except Exception as exc:
        _LOGGER.debug("Skipping material network diagnostic imports: %s", exc)
        return

    try:
        from usd_composer.renderer import usd_composer_native as _NATIVE
    except Exception:
        _NATIVE = None

    for builder in network.builders.values():
        builder.last_error = None
        builder.gl_fallback_reason = None
        for sn in builder.nodes.values():
            sn.last_error = None
            sn.gl_fallback_reason = None

        if not bool(builder.get_param_value("enabled", True)):
            continue

        mat_path = builder.get_material_prim_path(mat_prefix)
        has_output_node = any(n.is_output_node for n in builder.nodes.values())
        has_surface_conn = any(
            (n := builder.nodes.get(c.target_node_id)) is not None and n.is_output_node
            for c in builder.connections
        )

        # Structural check for broken explicit MDL asset paths
        if builder.builder_type == "mdl":
            for sn in builder.nodes.values():
                if sn.is_output_node:
                    continue
                asset = str(sn.mdl_asset or sn.get_param_value("mdl_asset", "") or "").strip()
                if asset and os.path.isabs(asset) and not os.path.isfile(asset):
                    err = f"Missing MDL source file: {asset}"
                    sn.last_error = err
                    builder.last_error = err
            if _NATIVE is not None and not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
                builder.gl_fallback_reason = "NVIDIA MDL SDK unavailable; using OpenGL heuristic fallback"

        # MaterialX USD serialization + lightweight XML validation + static GL fallback hints
        elif builder.builder_type == "materialx":
            if has_output_node and not has_surface_conn and builder.nodes:
                # Output node unconnected is not always fatal, only validate if material exists
                pass
            mat_prim = stage.GetPrimAtPath(mat_path)
            if mat_prim and mat_prim.IsValid():
                mat = UsdShade.Material(mat_prim)
                try:
                    from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
                    ser = usdshade_to_mtlx_xml(mat)
                except Exception as exc:
                    err = f"MaterialX serialization error: {exc}"
                    builder.last_error = err
                    ser = None
                if ser is not None and _NATIVE is not None and hasattr(_NATIVE, "mtlx_validate"):
                    try:
                        ok_val, err_val = _NATIVE.mtlx_validate(ser.xml)
                        if not ok_val:
                            err_msg = f"MaterialX validation error: {err_val}"
                            builder.last_error = err_msg
                            low_err = str(err_val).lower()
                            matched = False
                            for sn in builder.nodes.values():
                                if sn.name.lower() in low_err:
                                    sn.last_error = err_msg
                                    matched = True
                            if not matched:
                                for sn in builder.nodes.values():
                                    if sn.is_output_node:
                                        sn.last_error = err_msg
                                        break
                    except Exception as exc:
                        _LOGGER.debug("mtlx_validate failed on builder %s: %s", builder.name, exc)

                # Detect known OpenGL ShaderGen fallback patterns statically
                if ser is not None and ser.texture_paths:
                    for _tk, tinfo in ser.texture_paths.items():
                        raw_s = str((tinfo or {}).get("raw") or "")
                        path_s = str((tinfo or {}).get("path") or "")
                        if "<udim>" in raw_s.lower() or "<udim>" in path_s.lower() or (tinfo or {}).get("udim_tiles"):
                            builder.gl_fallback_reason = "UDIM MaterialX textures use Deferred PBR GL fallback"
                            break

        # Merge live renderer/compiler diagnostics if recorded for this material path
        diag = MaterialCompiler.get_material_diagnostic(mat_path)
        if diag:
            d_err = diag.get("error")
            d_fb = diag.get("gl_fallback_reason")
            d_sh = diag.get("error_shader_name")
            if d_err and not builder.last_error:
                builder.last_error = d_err
            if d_fb and not builder.gl_fallback_reason:
                builder.gl_fallback_reason = d_fb
            if d_sh:
                for sn in builder.nodes.values():
                    if sn.name == d_sh or sn.name.lower() == str(d_sh).lower():
                        if d_err and not sn.last_error:
                            sn.last_error = d_err
                        if d_fb and not sn.gl_fallback_reason:
                            sn.gl_fallback_reason = d_fb

