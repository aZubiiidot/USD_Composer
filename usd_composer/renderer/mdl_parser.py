"""Layer-1 Native NVIDIA MDL Parser & Schema Evaluator (OmniPBR / OmniGlass / OmniSurface)."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from pxr import Sdf, Usd, UsdShade

_LOGGER = logging.getLogger(__name__)


_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[fFdD]?$")


@dataclass
class MdlParsedMaterial:
    """Intermediate parsed MDL module + USD UsdShade.Shader override representation."""

    base_model: str = "OmniPBR"  # "OmniPBR" | "OmniGlass" | "OmniSurface" | "OmniEmissive" | "SimPBR" | "custom"
    mdl_file_path: Optional[str] = None
    subidentifier: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    tex_gamma_hints: Dict[str, str] = field(default_factory=dict)  # param_name -> "srgb" | "linear" | "default"
    tex_attr_map: Dict[str, Any] = field(default_factory=dict)     # param_name -> Usd.Attribute (if USD-authored)
    is_supported_builtin: bool = True


def _strip_mdl_comments(src: str) -> str:
    """Strips /* ... */ and // ... comments from MDL source while preserving double-quoted strings."""
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "/":
                end = src.find("\n", i + 2)
                i = n if end == -1 else end
                continue
            if nxt == "*":
                end = src.find("*/", i + 2)
                out.append(" ")
                i = n if end == -1 else end + 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    """Splits text by top-level separator outside (), [], {} and quotes."""
    parts: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_c = 0
    in_str = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(text):
                cur.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch == "(":
            depth_p += 1
            cur.append(ch)
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
            cur.append(ch)
        elif ch == "[":
            depth_b += 1
            cur.append(ch)
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
            cur.append(ch)
        elif ch == "{":
            depth_c += 1
            cur.append(ch)
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
            cur.append(ch)
        elif ch == sep and depth_p == 0 and depth_b == 0 and depth_c == 0:
            s = "".join(cur).strip()
            if s:
                parts.append(s)
            cur.clear()
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    i = open_idx
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _strip_annotations(text: str) -> str:
    """Removes MDL [[ ... ]] annotation blocks safely outside strings."""
    out: List[str] = []
    i = 0
    in_str = False
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < len(text):
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if text.startswith("[[", i):
            end = text.find("]]", i + 2)
            if end != -1:
                i = end + 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_mdl_expr(expr: str) -> Tuple[Any, Optional[str]]:
    """Evaluates a static MDL literal expression, returning (value, gamma_hint_if_texture)."""
    s = expr.strip()
    if not s:
        return None, None
    low = s.lower()
    if low == "true":
        return True, None
    if low == "false":
        return False, None
    if _NUM_RE.match(s):
        num_s = s.rstrip("fFdD")
        try:
            if "." in num_s or "e" in num_s.lower():
                return float(num_s), None
            return int(num_s), None
        except Exception:
            return None, None
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        return s[1:-1], None

    # Handle constructor forms: color(...), float(...), float2(...), float3(...), texture_2d(...)
    m_call = re.match(r"^([:\w]+)\s*\((.*)\)$", s, re.DOTALL)
    if m_call:
        fn = m_call.group(1).split("::")[-1]
        inner = m_call.group(2).strip()
        args = _split_top_level(inner) if inner else []
        if fn in ("float", "int") and len(args) == 1:
            return _eval_mdl_expr(args[0])
        if fn in ("color", "float3"):
            vals = []
            for a in args:
                av, _ = _eval_mdl_expr(a)
                if not isinstance(av, (int, float)) or isinstance(av, bool):
                    return None, None
                vals.append(float(av))
            if len(vals) == 1:
                return (vals[0], vals[0], vals[0]), None
            if len(vals) >= 3:
                return (vals[0], vals[1], vals[2]), None
            return (0.0, 0.0, 0.0), None
        if fn == "float2":
            vals = []
            for a in args:
                av, _ = _eval_mdl_expr(a)
                if not isinstance(av, (int, float)) or isinstance(av, bool):
                    return None, None
                vals.append(float(av))
            if len(vals) == 1:
                return (vals[0], vals[0]), None
            if len(vals) >= 2:
                return (vals[0], vals[1]), None
            return (0.0, 0.0), None
        if fn == "texture_2d":
            if not args:
                return "", None
            tex_p, _ = _eval_mdl_expr(args[0])
            gamma_hint = None
            if len(args) >= 2:
                gs = args[1].lower()
                if "gamma_srgb" in gs:
                    gamma_hint = "srgb"
                elif "gamma_linear" in gs:
                    gamma_hint = "linear"
                elif "gamma_default" in gs:
                    gamma_hint = "default"
            return (str(tex_p) if tex_p else ""), gamma_hint

    # Enum / identifier like base::mono_average or ::base::mono_mode
    if "::" in s:
        return s.strip(), None
    return s, None


_MDL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MDL_IMPORT_RE = re.compile(r"\b(?:import|using)\s+([.\w:]+)")
_MDL_PKG_ROOTS_CACHE: Dict[Tuple[str, int, int], List[str]] = {}
_MDL_STDLIB_PREFIXES = frozenset({
    "std", "df", "base", "tex", "state", "math", "anno", "limits",
    "debug", "scene", "nvidia", "omnipbr", "omniglass", "omnisurface", "simpbr",
})


def _infer_mdl_package_roots(mdl_path: str, raw_src: Optional[str] = None) -> List[str]:
    """Detects valid local MDL package root directory so relative '..::' and package imports resolve."""
    if not mdl_path:
        return []
    norm_p = os.path.normpath(os.path.abspath(mdl_path))
    if not os.path.isfile(norm_p):
        d = os.path.dirname(norm_p)
        return [d] if d and os.path.isdir(d) else []
    try:
        st = os.stat(norm_p)
        ck = (norm_p, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        ck = (norm_p, 0, 0)
    cached = _MDL_PKG_ROOTS_CACHE.get(ck)
    if cached is not None:
        return list(cached)

    if raw_src is None:
        try:
            with open(norm_p, "r", encoding="utf-8", errors="ignore") as f:
                raw_src = f.read(32768)
        except OSError:
            raw_src = ""
    stripped = _strip_mdl_comments(raw_src)
    imports = _MDL_IMPORT_RE.findall(stripped)
    max_up = 0
    local_pkgs: List[str] = []
    rel_targets: List[Tuple[int, List[str]]] = []
    for imp in imports:
        if imp.startswith("..::"):
            rest = imp
            up = 0
            while rest.startswith("..::"):
                up += 1
                rest = rest[4:]
            parts = [p for p in rest.split("::") if p and p != "*"]
            if up > max_up:
                max_up = up
            if len(parts) >= 2:
                rel_targets.append((up, parts[:-1]))
        elif not imp.startswith("::") and "::" in imp:
            parts = [p for p in imp.split("::") if p and p != "*"]
            if parts and parts[0].lower() not in _MDL_STDLIB_PREFIXES:
                local_pkgs.append(parts[0])

    parent_dir = os.path.dirname(norm_p)
    roots: List[str] = []
    from pathlib import PurePath
    cur = parent_dir
    for level in range(1, 5):
        nxt = os.path.dirname(cur)
        if not nxt or nxt == cur:
            break
        cur = nxt
        if len(PurePath(cur).parts) <= 2:
            break
        rel_sub = os.path.relpath(parent_dir, cur)
        segs = [s for s in PurePath(rel_sub).parts if s not in (".", "")]
        if not segs or not all(_MDL_IDENT_RE.match(s) for s in segs):
            break
        base_low = os.path.basename(cur).lower()
        matches_rel = False
        if max_up > 0 and level >= max_up:
            matches_rel = True
            for up, tparts in rel_targets:
                up_base = parent_dir
                for _ in range(up):
                    up_base = os.path.dirname(up_base)
                cand_mod = os.path.join(up_base, *tparts[:-1], f"{tparts[-1]}.mdl") if len(tparts) >= 1 else ""
                if cand_mod and os.path.isfile(cand_mod) and level >= up:
                    matches_rel = True
        matches_pkg = any(os.path.isdir(os.path.join(cur, pk)) or os.path.isfile(os.path.join(cur, f"{pk}.mdl")) for pk in local_pkgs)
        if matches_pkg or matches_rel or base_low in ("mdl", "mdl_library"):
            roots.append(cur)
            if base_low in ("mdl", "mdl_library") or matches_pkg:
                break
        if level == max_up and max_up > 0 and not roots:
            roots.append(cur)

    if not roots and parent_dir and os.path.isdir(parent_dir):
        roots = [parent_dir]
    if len(_MDL_PKG_ROOTS_CACHE) >= 2048:
        _MDL_PKG_ROOTS_CACHE.clear()
    _MDL_PKG_ROOTS_CACHE[ck] = list(roots)
    return list(roots)


def _classify_base_model(ident: str) -> str:
    """Maps MDL target or shader subidentifier onto canonical Omni* base models."""
    low = (ident or "").lower()
    if "omniglass" in low or "m_glass" in low:
        return "OmniGlass"
    if "omnisurface" in low:
        return "OmniSurface"
    if "omniemissive" in low:
        return "OmniEmissive"
    if "simpbr" in low:
        return "SimPBR"
    if "omnipbr" in low:
        return "OmniPBR"
    return ""


_MDL_SEARCH_PATHS_CACHE: Dict[Tuple[Any, ...], List[str]] = {}


def get_default_mdl_search_paths() -> List[str]:
    """Returns configured & built-in standalone MDL library search paths."""
    use_system_mdl = False
    pref_paths_raw: Tuple[str, ...] = ()
    try:
        from usd_composer.core.preferences import PreferencesManager
        prefs = PreferencesManager.get_instance()
        use_system_mdl = bool(prefs.get("usd.use_system_mdl_paths", False))
        pref_paths = prefs.get("usd.mdl_search_paths", []) or []
        pref_paths_raw = tuple(str(raw_p).strip() for raw_p in pref_paths if str(raw_p).strip())
    except Exception as _exc:
        _LOGGER.debug("Optional MDL preference lookup skipped: %s", _exc)

    cache_k = (
        use_system_mdl,
        pref_paths_raw,
        os.environ.get("MDL_SYSTEM_PATH", "") if use_system_mdl else "",
        os.environ.get("MDL_USER_PATH", "") if use_system_mdl else "",
    )
    cached = _MDL_SEARCH_PATHS_CACHE.get(cache_k)
    if cached is not None:
        return list(cached)

    paths: List[str] = []
    for sp in pref_paths_raw:
        if sp and os.path.isdir(sp):
            norm = os.path.normpath(os.path.abspath(sp))
            if norm not in paths:
                paths.append(norm)
    if use_system_mdl:
        for env_var in ("MDL_SYSTEM_PATH", "MDL_USER_PATH"):
            raw = os.environ.get(env_var, "")
            for part in raw.split(os.pathsep):
                p = part.strip()
                if p and os.path.isdir(p):
                    norm = os.path.normpath(os.path.abspath(p))
                    if norm not in paths:
                        paths.append(norm)

    repo_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.path.join(repo_root, "third_party", "OpenUSD-SDK", "libraries", "mdl"),
        os.path.join(repo_root, "third_party", "mdl", "core", "Base"),
        os.path.join(repo_root, "third_party", "mdl", "core", "mdl"),
        os.path.join(repo_root, "third_party", "mdl"),
        os.path.join(repo_root, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "share", "mdl"),
        os.path.join(repo_root, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            norm_c = os.path.normpath(os.path.abspath(c))
            if norm_c not in paths:
                paths.append(norm_c)
    _MDL_SEARCH_PATHS_CACHE[cache_k] = list(paths)
    return paths


class MdlMaterialParser:
    """Parses UsdShade MDL surface shaders and local .mdl wrappers into CompiledMaterialIR."""

    _PARSE_MDL_FILE_CACHE: Dict[Tuple[str, int, int, str], MdlParsedMaterial] = {}

    _BUILTIN_DEFAULTS: Dict[str, Dict[str, Any]] = {
        "OmniPBR": {
            "diffuse_color_constant": (0.2, 0.2, 0.2),
            "diffuse_texture": "",
            "albedo_desaturation": 0.0,
            "albedo_add": 0.0,
            "albedo_brightness": 1.0,
            "diffuse_tint": (1.0, 1.0, 1.0),
            "reflection_roughness_constant": 0.5,
            "reflection_roughness_texture_influence": 0.0,
            "reflectionroughness_texture": "",
            "metallic_constant": 0.0,
            "metallic_texture_influence": 0.0,
            "metallic_texture": "",
            "specular_level": 0.5,
            "enable_ORM_texture": False,
            "ORM_texture": "",
            "ao_to_diffuse": 0.0,
            "ao_texture": "",
            "enable_emission": False,
            "emissive_color": (1.0, 0.1, 0.1),
            "emissive_color_texture": "",
            "emissive_mask_texture": "",
            "emissive_intensity": 40.0,
            "enable_opacity": False,
            "enable_opacity_texture": False,
            "opacity_constant": 1.0,
            "opacity_texture": "",
            "opacity_threshold": 0.0,
            "bump_factor": 1.0,
            "normalmap_texture": "",
            "detail_bump_factor": 0.3,
            "detail_normalmap_texture": "",
            "flip_tangent_u": False,
            "flip_tangent_v": True,  # OmniPBR default in NVIDIA Kit/Core Base MDL
            "texture_translate": (0.0, 0.0),
            "texture_rotate": 0.0,
            "texture_scale": (1.0, 1.0),
            "detail_texture_translate": (0.0, 0.0),
            "detail_texture_rotate": 0.0,
            "detail_texture_scale": (1.0, 1.0),
            "clearcoat_weight": 0.0,
            "clearcoat_roughness": 0.0,
            "clearcoat_ior": 1.56,
            "clearcoat_tint": (1.0, 1.0, 1.0),
        },
        "OmniGlass": {
            "glass_color": (1.0, 1.0, 1.0),
            "glass_color_texture": "",
            "frosting_roughness": 0.0,
            "glass_ior": 1.491,
            "thin_walled": False,
            "depth": 0.001,
            "roughness_texture_influence": 1.0,
            "roughness_texture": "",
            "reflection_color": (1.0, 1.0, 1.0),
            "reflection_color_texture": "",
            "normal_map_texture": "",
            "normal_map_strength": 1.0,
            "flip_tangent_u": False,
            "flip_tangent_v": True,  # OmniGlass default in NVIDIA Kit/Core Base MDL
            "enable_opacity": False,
            "cutout_opacity": 1.0,
            "cutout_opacity_texture": "",
            "opacity_threshold": 0.0,
            "texture_translate": (0.0, 0.0),
            "texture_rotate": 0.0,
            "texture_scale": (1.0, 1.0),
        },
        "OmniSurface": {
            "diffuse_reflection_weight": 0.8,
            "diffuse_reflection_color": (1.0, 1.0, 1.0),
            "diffuse_reflection_color_image": "",
            "metalness": 0.0,
            "metalness_image": "",
            "specular_reflection_weight": 1.0,
            "specular_reflection_color": (1.0, 1.0, 1.0),
            "specular_reflection_roughness": 0.2,
            "specular_reflection_roughness_image": "",
            "specular_reflection_ior": 1.5,
            "coat_weight": 0.0,
            "coat_color": (1.0, 1.0, 1.0),
            "coat_roughness": 0.1,
            "coat_ior": 1.5,
            "subsurface_weight": 0.0,
            "subsurface_scattering_color": (1.0, 1.0, 1.0),
            "subsurface_radius": (1.0, 1.0, 1.0),
            "subsurface_scale": 1.0,
            "subsurface_anisotropy": 0.0,
            "specular_transmission_weight": 0.0,
            "specular_transmission_color": (1.0, 1.0, 1.0),
            "emission_weight": 0.0,
            "emission_color": (1.0, 1.0, 1.0),
            "emission_color_image": "",
            "geometry_opacity": 1.0,
            "geometry_opacity_image": "",
            "geometry_normal_image": "",
            "geometry_normal_strength": 1.0,
            "geometry_thin_walled": False,
        },
    }

    @classmethod
    def parse_mdl_file(cls, mdl_path: str, target_material: str = "") -> MdlParsedMaterial:
        """Parses a local .mdl file (e.g. wrapper around OmniPBR / OmniGlass)."""
        parsed = MdlParsedMaterial(mdl_file_path=mdl_path, subidentifier=target_material)
        if not mdl_path or not os.path.isfile(mdl_path):
            parsed.base_model = _classify_base_model(target_material) or "OmniPBR"
            return parsed

        norm_p = os.path.normpath(os.path.abspath(mdl_path))
        try:
            st = os.stat(norm_p)
            pcache_k = (norm_p, int(st.st_mtime_ns), int(st.st_size), str(target_material or ""))
        except OSError:
            pcache_k = None
        if pcache_k is not None:
            cached_p = cls._PARSE_MDL_FILE_CACHE.get(pcache_k)
            if cached_p is not None:
                return MdlParsedMaterial(
                    base_model=cached_p.base_model,
                    mdl_file_path=mdl_path,
                    subidentifier=cached_p.subidentifier,
                    params=dict(cached_p.params),
                    tex_gamma_hints=dict(cached_p.tex_gamma_hints),
                    tex_attr_map={},
                    is_supported_builtin=cached_p.is_supported_builtin,
                )

        with open(norm_p, "r", encoding="utf-8", errors="ignore") as f:
            raw_src = f.read()
        src = _strip_annotations(_strip_mdl_comments(raw_src))

        # Populate package-root cache cleanly using already-read raw source
        _infer_mdl_package_roots(norm_p, raw_src=raw_src)

        # Locate export material <Name>(...) = <Target>(...)
        m_mat = re.search(r"\bexport\s+material\s+([A-Za-z_]\w*)\s*\(", src)
        if not m_mat:
            parsed.base_model = _classify_base_model(target_material) or "custom"
            parsed.is_supported_builtin = parsed.base_model in cls._BUILTIN_DEFAULTS
            if pcache_k is not None:
                if len(cls._PARSE_MDL_FILE_CACHE) >= 2048:
                    cls._PARSE_MDL_FILE_CACHE.clear()
                cls._PARSE_MDL_FILE_CACHE[pcache_k] = parsed
                return MdlParsedMaterial(
                    base_model=parsed.base_model,
                    mdl_file_path=mdl_path,
                    subidentifier=parsed.subidentifier,
                    params=dict(parsed.params),
                    tex_gamma_hints=dict(parsed.tex_gamma_hints),
                    tex_attr_map={},
                    is_supported_builtin=parsed.is_supported_builtin,
                )
            return parsed

        parsed.subidentifier = parsed.subidentifier or m_mat.group(1)
        param_open = m_mat.end() - 1
        param_close = _find_matching_paren(src, param_open)
        if param_close == -1:
            if pcache_k is not None:
                if len(cls._PARSE_MDL_FILE_CACHE) >= 2048:
                    cls._PARSE_MDL_FILE_CACHE.clear()
                cls._PARSE_MDL_FILE_CACHE[pcache_k] = parsed
            return parsed

        # 1. Parameter defaults declared on exported material itself
        param_block = src[param_open + 1:param_close].strip()
        if param_block and param_block != "*":
            for decl in _split_top_level(param_block):
                if "=" in decl:
                    lhs, rhs = decl.split("=", 1)
                    pname = lhs.strip().split()[-1]
                    val, g_hint = _eval_mdl_expr(rhs)
                    if val is not None:
                        parsed.params[pname] = val
                    if g_hint:
                        parsed.tex_gamma_hints[pname] = g_hint

        # 2. Instantiated target material: '= OmniPBR::OmniPBR(...)' or 'let { material X = ... }'
        tail = src[param_close + 1:]
        m_eq = re.search(r"=\s*([A-Za-z_][\w:]*)\s*\(", tail)
        if m_eq:
            callee = m_eq.group(1)
            base_cls = _classify_base_model(callee) or _classify_base_model(m_mat.group(1))
            if base_cls:
                parsed.base_model = base_cls
                merged = dict(cls._BUILTIN_DEFAULTS.get(base_cls, {}))
                merged.update(parsed.params)
                parsed.params = merged
                parsed.is_supported_builtin = base_cls in cls._BUILTIN_DEFAULTS
            else:
                parsed.base_model = "custom"
                parsed.is_supported_builtin = False

            call_open = tail.find("(", m_eq.start(1))
            call_close = _find_matching_paren(tail, call_open) if call_open != -1 else -1
            if call_close != -1:
                call_args = tail[call_open + 1:call_close]
                for item in _split_top_level(call_args):
                    if ":" not in item:
                        continue
                    k, v = item.split(":", 1)
                    pname = k.strip()
                    val, g_hint = _eval_mdl_expr(v)
                    if val is not None and not (isinstance(val, str) and val == pname):
                        parsed.params[pname] = val
                    if g_hint:
                        parsed.tex_gamma_hints[pname] = g_hint
        else:
            base_cls = _classify_base_model(parsed.subidentifier) or _classify_base_model(src)
            if base_cls:
                parsed.base_model = base_cls
                merged = dict(cls._BUILTIN_DEFAULTS.get(base_cls, {}))
                merged.update(parsed.params)
                parsed.params = merged
            else:
                parsed.base_model = "custom"
                parsed.is_supported_builtin = False

        if pcache_k is not None:
            if len(cls._PARSE_MDL_FILE_CACHE) >= 2048:
                cls._PARSE_MDL_FILE_CACHE.clear()
            cls._PARSE_MDL_FILE_CACHE[pcache_k] = MdlParsedMaterial(
                base_model=parsed.base_model,
                mdl_file_path=mdl_path,
                subidentifier=parsed.subidentifier,
                params=dict(parsed.params),
                tex_gamma_hints=dict(parsed.tex_gamma_hints),
                tex_attr_map={},
                is_supported_builtin=parsed.is_supported_builtin,
            )
        return parsed

    @classmethod
    def resolve_and_parse_shader(
        cls,
        resolver: Any,
        shader: UsdShade.Shader,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
    ) -> MdlParsedMaterial:
        """Resolves MDL sourceAsset + parses .mdl file + overlays USD Shader input overrides."""
        prim = shader.GetPrim()
        src_attr = prim.GetAttribute("info:mdl:sourceAsset") or prim.GetAttribute("info:sourceAsset")
        src_asset = shader.GetSourceAsset("mdl")
        sub_id = str(shader.GetSourceAssetSubIdentifier("mdl") or "")
        raw_asset = ""
        if src_asset:
            raw_asset = str(src_asset.resolvedPath or src_asset.path or "")
        elif src_attr and src_attr.HasValue():
            av = src_attr.Get(tc)
            if isinstance(av, Sdf.AssetPath):
                raw_asset = str(av.resolvedPath or av.path or "")
            elif av:
                raw_asset = str(av)

        extra_dirs = get_default_mdl_search_paths()
        mdl_file = ""
        if raw_asset:
            raw_clean = raw_asset.lstrip("@").rstrip("@")
            bname = os.path.basename(raw_clean.replace("\\", "/"))
            if bname.lower() in ("omnipbr.mdl", "omniglass.mdl", "omnisurface.mdl", "omnipbr_opacity.mdl"):
                for d in extra_dirs:
                    p2 = os.path.join(d, bname)
                    if os.path.isfile(p2):
                        mdl_file = os.path.normpath(p2)
                        break
            if not mdl_file:
                cand = resolver._resolve_asset_path(
                    stage, raw_clean, attr=src_attr, tc=tc, extra_dirs=extra_dirs
                )
                if cand and os.path.isfile(cand):
                    mdl_file = cand
                else:
                    # Search pure basename inside MDL search paths for @OmniPBR.mdl@ style refs
                    for d in extra_dirs:
                        p2 = os.path.join(d, bname)
                        if os.path.isfile(p2):
                            mdl_file = os.path.normpath(p2)
                            break

        # Direct @OmniPBR.mdl@ / @OmniGlass.mdl@ without needing external kit files uses built-in schema if local file wraps/misses
        direct_builtin = _classify_base_model(raw_asset) or _classify_base_model(sub_id)
        if mdl_file and os.path.basename(mdl_file).lower() not in ("omnipbr.mdl", "omniglass.mdl", "omnisurface.mdl"):
            parsed = cls.parse_mdl_file(mdl_file, sub_id)
        else:
            base_cls = direct_builtin or "OmniPBR"
            parsed = MdlParsedMaterial(
                base_model=base_cls,
                mdl_file_path=mdl_file or None,
                subidentifier=sub_id or base_cls,
                params=dict(cls._BUILTIN_DEFAULTS.get(base_cls, cls._BUILTIN_DEFAULTS["OmniPBR"])),
                is_supported_builtin=base_cls in cls._BUILTIN_DEFAULTS,
            )

        # Resolve any texture string authored inside the .mdl file relative to mdl_file's folder FIRST
        mdl_dir = os.path.dirname(mdl_file) if mdl_file else None
        if mdl_dir:
            for k, v in list(parsed.params.items()):
                if isinstance(v, str) and (k.endswith("_texture") or k.endswith("_image") or "texture" in k.lower()) and v:
                    primary, tiles = resolver.resolve_udim_tiles(stage, v, extra_dirs=[mdl_dir])
                    if primary and (os.path.exists(primary) or tiles):
                        parsed.params[k] = primary

        # Overlay authored UsdShade.Shader inputs (highest precedence!)
        for inp in shader.GetInputs():
            bname = inp.GetBaseName()
            attr = inp.GetAttr()
            if not attr or not attr.HasAuthoredValue():
                continue
            val = inp.Get(tc)
            if val is None:
                continue
            parsed.tex_attr_map[bname] = attr
            if isinstance(val, Sdf.AssetPath):
                raw_tex = str(val.resolvedPath or val.path or "")
                if raw_tex:
                    ex_dirs = [mdl_dir] if mdl_dir else []
                    primary, tiles = resolver.resolve_udim_tiles(
                        stage, raw_tex, attr=attr, tc=tc, extra_dirs=ex_dirs
                    )
                    parsed.params[bname] = primary if (os.path.exists(primary) or tiles) else raw_tex
                else:
                    parsed.params[bname] = ""
                if attr.HasColorSpace():
                    cs = str(attr.GetColorSpace() or "").strip()
                    if cs:
                        parsed.tex_gamma_hints[bname] = cs
            elif hasattr(val, "__len__") and not isinstance(val, str):
                parsed.params[bname] = tuple(float(x) for x in val)
            elif isinstance(val, bool):
                parsed.params[bname] = bool(val)
            elif isinstance(val, (int, float)):
                parsed.params[bname] = float(val) if isinstance(val, float) else int(val)
            else:
                parsed.params[bname] = val

        return parsed

    @classmethod
    def compile_to_ir(
        cls,
        resolver: Any,
        shader: UsdShade.Shader,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        ir: Any,
    ) -> Any:
        """Evaluates an MDL UsdShade.Shader into CompiledMaterialIR fields."""
        parsed = cls.resolve_and_parse_shader(resolver, shader, tc, stage)
        p = parsed.params
        ir.mdl_source_path = parsed.mdl_file_path
        ir.mdl_subidentifier = parsed.subidentifier
        ir.mdl_shader_path = shader.GetPath().pathString if shader else None
        ir.shader_model = f"mdl_{parsed.base_model.lower()}"

        def _valid_tex(key: str, default_cs: str = "linear") -> Optional[str]:
            tp = p.get(key)
            if not isinstance(tp, str) or not tp:
                return None
            if os.path.exists(tp) or tp in getattr(resolver, "_tex_udim_tiles", {}):
                hint = parsed.tex_gamma_hints.get(key, default_cs)
                if hint and tp not in resolver._tex_authored_cs:
                    resolver._tex_authored_cs[tp] = "srgb" if "srgb" in hint.lower() else ("raw" if "linear" in hint.lower() else default_cs)
                return tp
            return None

        # Common tangent & UV transform controls
        ir.flip_tangent_u = bool(p.get("flip_tangent_u", False))
        ir.flip_tangent_v = bool(p.get("flip_tangent_v", True))
        uv_t = p.get("texture_translate", (0.0, 0.0))
        uv_s = p.get("texture_scale", (1.0, 1.0))
        ir.uv_translate = (float(uv_t[0]), float(uv_t[1])) if hasattr(uv_t, "__len__") and len(uv_t) >= 2 else (0.0, 0.0)
        ir.uv_rotate = float(p.get("texture_rotate", 0.0) or 0.0)
        ir.uv_scale = (float(uv_s[0]), float(uv_s[1])) if hasattr(uv_s, "__len__") and len(uv_s) >= 2 else (1.0, 1.0)

        if parsed.base_model == "custom" or not parsed.is_supported_builtin:
            distilled_ir = MdlSdkDistiller.distill_to_ir(
                resolver, parsed, tc, stage, ir, bake_resolution=64
            )
            if distilled_ir is not None:
                return distilled_ir
            mat_path = ""
            if shader is not None and shader.GetPrim() and shader.GetPrim().GetParent():
                mat_path = shader.GetPrim().GetParent().GetPath().pathString
            mdl_err = getattr(MdlSdkDistiller, "_last_error", None)
            if mdl_err:
                ir.compile_error = mdl_err
            fb_reason = mdl_err or "NVIDIA MDL SDK fallback heuristic active"
            ir.gl_fallback_reason = fb_reason
            if mat_path:
                try:
                    from usd_composer.renderer.material_compiler import MaterialCompiler
                    MaterialCompiler.record_diagnostic(
                        mat_path,
                        error=mdl_err,
                        gl_fallback_reason=fb_reason,
                        error_shader_name=shader.GetPrim().GetName() if shader is not None and shader.GetPrim() else None,
                    )
                except Exception as exc:
                    _LOGGER.debug("Failed to record MDL diagnostic: %s", exc)

        if parsed.base_model == "OmniGlass":
            gc = p.get("glass_color", (1.0, 1.0, 1.0))
            gc3 = tuple(max(0.001, min(1.0, float(x))) for x in gc[:3]) if hasattr(gc, "__len__") and len(gc) >= 3 else (1.0, 1.0, 1.0)
            rc = p.get("reflection_color", (1.0, 1.0, 1.0))
            rc3 = tuple(max(0.0, min(1.0, float(x))) for x in rc[:3]) if hasattr(rc, "__len__") and len(rc) >= 3 else (1.0, 1.0, 1.0)

            ir.base_color = gc3
            ir.base_weight = 1.0
            ir.transmission = 1.0
            ir.transmission_color = gc3
            raw_depth = max(0.0, float(p.get("depth", 0.001) or 0.0))
            abs_c = p.get("absorption_coeff", (0.0, 0.0, 0.0))
            ac3 = (
                tuple(max(0.0, float(x)) for x in abs_c[:3])
                if hasattr(abs_c, "__len__") and len(abs_c) >= 3
                else (0.0, 0.0, 0.0)
            )
            if max(ac3) > 1e-5:
                import math
                # Explicit absorption_coeff (1/m): Beer-Lambert T(d) = exp(-sigma * d)
                d_ref = max(raw_depth, 0.01) if raw_depth > 0.01 else 1.0
                sigma_eff = (
                    ac3[0] - math.log(max(gc3[0], 1e-4)) / d_ref,
                    ac3[1] - math.log(max(gc3[1], 1e-4)) / d_ref,
                    ac3[2] - math.log(max(gc3[2], 1e-4)) / d_ref,
                )
                ir.transmission_depth = 1.0
                ir.transmission_color = tuple(max(0.001, min(1.0, math.exp(-s))) for s in sigma_eff)
            elif raw_depth > 0.01:
                import math
                # OmniGlass depth > 0.01 acts as uniform volume absorption coefficient (1/m)
                ir.transmission_depth = 1.0
                atten_1m = math.exp(-raw_depth)
                ir.transmission_color = tuple(max(0.001, min(1.0, c * atten_1m)) for c in gc3)
            else:
                # Preserve authored depth (e.g. 0.001 default); shaders guard t_depth <= 0.01 against 1/depth collapse
                ir.transmission_depth = raw_depth
            ir.ior = max(1.0, min(4.0, float(p.get("glass_ior", 1.491) or 1.491)))
            ir.thin_walled = bool(p.get("thin_walled", False))
            ir.specular_color = rc3
            ir.specular_weight = 1.0
            ir.metallic = 0.0
            ir.double_sided = True

            # Roughness blending: mix(frosting_roughness, tex, influence) via rough_remap
            r_const = max(0.0, min(1.0, float(p.get("frosting_roughness", 0.0) or 0.0)))
            r_inf = max(0.0, min(1.0, float(p.get("roughness_texture_influence", 1.0) or 0.0)))
            r_tex = _valid_tex("roughness_texture", "linear")
            if r_tex and r_inf > 1e-4:
                ir.roughness_tex_path = r_tex
                ir.roughness = 1.0
                out_lo = r_const * (1.0 - r_inf)
                out_hi = out_lo + r_inf
                ir.rough_remap = (0.0, 1.0, out_lo, out_hi)
            else:
                ir.roughness_tex_path = None
                ir.roughness = r_const

            ir.normal_tex_path = _valid_tex("normal_map_texture", "linear")
            ir.normal_scale = float(p.get("normal_map_strength", 1.0) or 0.0)

            if bool(p.get("enable_opacity", False)):
                op_tex = _valid_tex("cutout_opacity_texture", "linear")
                if op_tex:
                    ir.opacity_tex_path = op_tex
                op_raw = p.get("cutout_opacity", 1.0)
                ir.opacity = max(0.0, min(1.0, float(1.0 if op_raw is None else op_raw)))
                op_thr = float(p.get("opacity_threshold", 0.0) or 0.0)
                ir.alpha_cutout = bool(op_thr > 1e-4 and ir.transmission <= 0.01)
            else:
                ir.opacity = 1.0
                ir.alpha_cutout = False

            ir.emission_weight = 0.0
            return ir

        if parsed.base_model == "OmniSurface":
            dw = max(0.0, float(p.get("diffuse_reflection_weight", 0.8) or 0.0))
            dc = p.get("diffuse_reflection_color", (1.0, 1.0, 1.0))
            dc3 = tuple(float(x) for x in dc[:3]) if hasattr(dc, "__len__") and len(dc) >= 3 else (1.0, 1.0, 1.0)
            ir.base_weight = dw
            diff_tex = _valid_tex("diffuse_reflection_color_image", "srgb")
            if diff_tex:
                ir.diffuse_tex_path = diff_tex
                ir.base_color = dc3
            else:
                ir.base_color = dc3

            ir.metallic = max(0.0, min(1.0, float(p.get("metalness", 0.0) or 0.0)))
            m_tex = _valid_tex("metalness_image", "linear")
            if m_tex:
                ir.metallic_tex_path = m_tex
                ir.metallic = 1.0

            ir.roughness = max(0.04, min(1.0, float(p.get("specular_reflection_roughness", 0.2) or 0.2)))
            r_tex = _valid_tex("specular_reflection_roughness_image", "linear")
            if r_tex:
                ir.roughness_tex_path = r_tex
                ir.roughness = 1.0

            ir.specular_weight = max(0.0, float(p.get("specular_reflection_weight", 1.0) or 0.0))
            sc = p.get("specular_reflection_color", (1.0, 1.0, 1.0))
            if hasattr(sc, "__len__") and len(sc) >= 3:
                ir.specular_color = (float(sc[0]), float(sc[1]), float(sc[2]))
            ir.ior = max(1.0, min(4.0, float(p.get("specular_reflection_ior", 1.5) or 1.5)))
            ir.coat_weight = max(0.0, min(1.0, float(p.get("coat_weight", 0.0) or 0.0)))
            ir.coat_roughness = max(0.0, min(1.0, float(p.get("coat_roughness", 0.1) or 0.1)))
            ir.coat_ior = max(1.0, min(3.0, float(p.get("coat_ior", 1.5) or 1.5)))
            cc = p.get("coat_color", (1.0, 1.0, 1.0))
            if hasattr(cc, "__len__") and len(cc) >= 3:
                ir.coat_color = (float(cc[0]), float(cc[1]), float(cc[2]))
            ir.transmission = max(0.0, min(1.0, float(p.get("specular_transmission_weight", 0.0) or 0.0)))
            tc_v = p.get("specular_transmission_color", (1.0, 1.0, 1.0))
            if hasattr(tc_v, "__len__") and len(tc_v) >= 3:
                ir.transmission_color = (max(0.001, float(tc_v[0])), max(0.001, float(tc_v[1])), max(0.001, float(tc_v[2])))
            ir.subsurface = max(0.0, min(1.0, float(p.get("subsurface_weight", 0.0) or 0.0)))
            ir.emission_weight = max(0.0, float(p.get("emission_weight", 0.0) or 0.0))
            ec_v = p.get("emission_color", (1.0, 1.0, 1.0))
            if hasattr(ec_v, "__len__") and len(ec_v) >= 3:
                ir.emission_color = (float(ec_v[0]), float(ec_v[1]), float(ec_v[2]))
            ir.emission_tex_path = _valid_tex("emission_color_image", "srgb") if ir.emission_weight > 0.0 else None
            ir.normal_tex_path = _valid_tex("geometry_normal_image", "linear")
            ir.normal_scale = float(p.get("geometry_normal_strength", 1.0) or 1.0)
            ir.thin_walled = bool(p.get("geometry_thin_walled", False))
            op_tex = _valid_tex("geometry_opacity_image", "linear")
            if op_tex:
                ir.opacity_tex_path = op_tex
            op_thr = float(p.get("opacity_threshold", 0.0) or 0.0)
            ir.alpha_cutout = bool(op_thr > 1e-4 and ir.transmission <= 0.01)
            op_raw = p.get("geometry_opacity", 1.0)
            ir.opacity = max(0.0, min(1.0, float(1.0 if op_raw is None else op_raw)))
            return ir

        # Default: OmniPBR / OmniPBR_Opacity / OmniPBR_ClearCoat / SimPBR
        tint = p.get("diffuse_tint", (1.0, 1.0, 1.0))
        tint3 = (float(tint[0]), float(tint[1]), float(tint[2])) if hasattr(tint, "__len__") and len(tint) >= 3 else (1.0, 1.0, 1.0)
        bright = max(0.0, float(p.get("albedo_brightness", 1.0) or 0.0))
        desat = max(0.0, min(1.0, float(p.get("albedo_desaturation", 0.0) or 0.0)))
        add_v = float(p.get("albedo_add", 0.0) or 0.0)
        ir.diffuse_tint = tint3
        ir.albedo_brightness = bright
        ir.albedo_desaturation = desat
        ir.albedo_add = add_v

        diff_tex = _valid_tex("diffuse_texture", "srgb")
        if diff_tex:
            ir.diffuse_tex_path = diff_tex
            ir.base_color = (tint3[0] * bright, tint3[1] * bright, tint3[2] * bright)
        else:
            dc = p.get("diffuse_color_constant", (0.2, 0.2, 0.2))
            dc3 = (float(dc[0]), float(dc[1]), float(dc[2])) if hasattr(dc, "__len__") and len(dc) >= 3 else (0.2, 0.2, 0.2)
            # Apply desaturation/add/brightness statically for constant color
            if desat > 1e-4:
                lum = 0.2126 * dc3[0] + 0.7152 * dc3[1] + 0.0722 * dc3[2]
                dc3 = tuple(c + (lum - c) * desat for c in dc3)
            dc3 = tuple(max(0.0, c + add_v) * bright for c in dc3)
            ir.base_color = (dc3[0] * tint3[0], dc3[1] * tint3[1], dc3[2] * tint3[2])
        ir.base_weight = 1.0

        # ORM support (R=AO, G=Roughness, B=Metallic)
        enable_orm = bool(p.get("enable_ORM_texture", False))
        orm_tex = _valid_tex("ORM_texture", "linear") if enable_orm else None
        ir.enable_orm_texture = bool(enable_orm and orm_tex)
        ir.orm_tex_path = orm_tex

        # Roughness: mix(reflection_roughness_constant, tex, reflection_roughness_texture_influence)
        r_const = max(0.0, min(1.0, float(p.get("reflection_roughness_constant", 0.5) or 0.0)))
        r_inf = max(0.0, min(1.0, float(p.get("reflection_roughness_texture_influence", 0.0) or 0.0)))
        r_tex = _valid_tex("reflectionroughness_texture", "linear") or orm_tex
        ir.roughness_influence = r_inf
        if r_tex and r_inf > 1e-4:
            ir.roughness_tex_path = r_tex
            ir.roughness = 1.0
            out_lo = r_const * (1.0 - r_inf)
            out_hi = out_lo + r_inf
            ir.rough_remap = (0.0, 1.0, out_lo, out_hi)
        else:
            ir.roughness_tex_path = None
            ir.roughness = max(0.04, r_const)

        # Metallic: mix(metallic_constant, tex, metallic_texture_influence)
        m_const = max(0.0, min(1.0, float(p.get("metallic_constant", 0.0) or 0.0)))
        m_inf = max(0.0, min(1.0, float(p.get("metallic_texture_influence", 0.0) or 0.0)))
        m_tex = _valid_tex("metallic_texture", "linear") or orm_tex
        ir.metallic_influence = m_inf
        if m_tex and m_inf > 1e-4:
            ir.metallic_tex_path = m_tex
            ir.metallic = 1.0
            # Note: if m_inf < 1.0 and no dedicated metallic remap slot, fold scale gently
            if m_inf < 0.999 and m_const <= 1e-4:
                ir.metallic = m_inf
        else:
            ir.metallic_tex_path = None
            ir.metallic = m_const

        ir.specular_weight = max(0.0, float(p.get("specular_level", 0.5) or 0.0)) * 2.0  # OmniPBR 0.5 == dielectric default 1.0

        # AO map
        ir.ao_to_diffuse = max(0.0, min(1.0, float(p.get("ao_to_diffuse", 0.0) or 0.0)))
        ir.ao_tex_path = _valid_tex("ao_texture", "linear")

        # Normal & detail normal
        ir.normal_tex_path = _valid_tex("normalmap_texture", "linear")
        ir.normal_scale = float(p.get("bump_factor", 1.0) or 0.0)
        ir.detail_normal_tex_path = _valid_tex("detail_normalmap_texture", "linear")
        ir.detail_bump_factor = float(p.get("detail_bump_factor", 0.3) or 0.0)

        # Boolean-gated Emission (CRITICAL: never leak emissive_intensity=40/250 when enable_emission=false!)
        if bool(p.get("enable_emission", False)):
            ec = p.get("emissive_color", (1.0, 0.1, 0.1))
            ir.emission_color = (float(ec[0]), float(ec[1]), float(ec[2])) if hasattr(ec, "__len__") and len(ec) >= 3 else (1.0, 1.0, 1.0)
            em_tex = _valid_tex("emissive_color_texture", "srgb")
            if em_tex:
                ir.emission_tex_path = em_tex
                ir.emission_color = (1.0, 1.0, 1.0)
            ir.emission_weight = max(0.0, float(p.get("emissive_intensity", 1.0) or 0.0))
        else:
            ir.emission_color = (0.0, 0.0, 0.0)
            ir.emission_weight = 0.0
            ir.emission_tex_path = None

        # Boolean-gated Opacity & Cutout
        if bool(p.get("enable_opacity", False)):
            op_tex = _valid_tex("opacity_texture", "linear") if bool(p.get("enable_opacity_texture", False)) else None
            if op_tex:
                ir.opacity_tex_path = op_tex
            op_raw = p.get("opacity_constant", 1.0)
            ir.opacity = max(0.0, min(1.0, float(1.0 if op_raw is None else op_raw)))
            op_thr = float(p.get("opacity_threshold", 0.0) or 0.0)
            ir.alpha_cutout = bool(op_thr > 1e-4 and ir.transmission <= 0.01)
        else:
            ir.opacity = 1.0
            ir.alpha_cutout = False

        # Optional ClearCoat (OmniPBR_ClearCoat)
        ir.coat_weight = max(0.0, min(1.0, float(p.get("clearcoat_weight", 0.0) or 0.0)))
        ir.coat_roughness = max(0.0, min(1.0, float(p.get("clearcoat_roughness", 0.0) or 0.0)))
        ir.coat_ior = max(1.0, min(3.0, float(p.get("clearcoat_ior", 1.56) or 1.56)))
        cc = p.get("clearcoat_tint", (1.0, 1.0, 1.0))
        if hasattr(cc, "__len__") and len(cc) >= 3:
            ir.coat_color = (float(cc[0]), float(cc[1]), float(cc[2]))

        return ir


class MdlSdkDistiller:
    """Layer-2 NVIDIA MDL SDK compiler & distiller bridge for arbitrary/custom MDL shaders."""

    _sdk_ready: bool = False
    _bake_cache_dir: Optional[str] = None
    _last_error: Optional[str] = None
    _session_distill_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    _failed_distill_cache: Dict[Tuple[Any, ...], str] = {}
    _live_class_entries: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    _registered_search_paths: set = set()

    @classmethod
    def ensure_initialized(cls, extra_paths: Optional[List[str]] = None) -> bool:
        try:
            from usd_composer.renderer import usd_composer_native as _NATIVE
        except ImportError:
            return False
        if cls._sdk_ready and _NATIVE.mdl_is_initialized():
            if not extra_paths:
                return True
            unseen = [
                os.path.normpath(os.path.abspath(ep))
                for ep in extra_paths
                if ep and os.path.isdir(ep)
            ]
            new_dirs = [d for d in unseen if d not in cls._registered_search_paths]
            if not new_dirs:
                return True
            for p in new_dirs:
                _NATIVE.mdl_add_search_path(p)
                cls._registered_search_paths.add(p)
            return True

        try:
            from usd_composer.schemas import ensure_plugins_registered
            ensure_plugins_registered()
        except Exception as _exc:
            _LOGGER.debug("ensure_plugins_registered failed in MDL init: %s", _exc)
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            return False
        paths = get_default_mdl_search_paths()
        if extra_paths:
            for ep in extra_paths:
                if ep:
                    nep = os.path.normpath(os.path.abspath(ep))
                    if os.path.isdir(nep) and nep not in paths:
                        paths.append(nep)
        use_system_mdl = False
        try:
            from usd_composer.core.preferences import PreferencesManager
            use_system_mdl = bool(PreferencesManager.get_instance().get("usd.use_system_mdl_paths", False))
        except Exception as _exc:
            _LOGGER.debug("Optional use_system_mdl_paths pref skipped: %s", _exc)
        # Keep USD_MDL_SEARCH_PATHS aligned before UsdMdlInitialize(hostNeuray) snapshots it
        merged_env: List[str] = []
        if use_system_mdl:
            merged_env = [p.strip() for p in os.environ.get("USD_MDL_SEARCH_PATHS", "").split(os.pathsep) if p.strip()]
        for p in paths:
            if p and p not in merged_env:
                merged_env.append(p)
        if merged_env:
            os.environ["USD_MDL_SEARCH_PATHS"] = os.pathsep.join(merged_env)
        if not _NATIVE.mdl_is_initialized():
            _NATIVE.mdl_init("", paths, use_system_mdl)
        else:
            for p in paths:
                if p not in cls._registered_search_paths:
                    _NATIVE.mdl_add_search_path(p)
        cls._registered_search_paths.update(paths)
        if not getattr(cls, "_atexit_registered", False) and hasattr(_NATIVE, "mdl_shutdown"):
            import atexit
            cls._atexit_registered = True

            def _shutdown_mdl():
                cls._live_class_entries.clear()
                cls._registered_search_paths.clear()
                cls._sdk_ready = False
                try:
                    _NATIVE.mdl_shutdown()
                except Exception as _exc:
                    _LOGGER.debug("mdl_shutdown atexit error: %s", _exc)
                try:
                    if getattr(_NATIVE, "has_usd_mdl_plugin", lambda: False)():
                        _NATIVE.usd_mdl_shutdown()
                except Exception as _exc:
                    _LOGGER.debug("usd_mdl_shutdown atexit error: %s", _exc)

            atexit.register(_shutdown_mdl)
        cls._sdk_ready = True
        return True

    @classmethod
    def _get_bake_dir(cls) -> str:
        if cls._bake_cache_dir is None:
            repo_root = os.path.normpath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            d = os.path.join(repo_root, "shader_cache", "mdl")
            os.makedirs(d, exist_ok=True)
            cls._bake_cache_dir = d
        return cls._bake_cache_dir

    @classmethod
    def _save_baked_map(cls, hash_str: str, chan: str, arr: Any) -> Optional[str]:
        if arr is None:
            return None
        try:
            import numpy as np
            from PIL import Image
            a = np.asarray(arr, dtype=np.uint8)
            if a.size == 0:
                return None
            # MDL canvas row 0 is bottom (v=0); TextureManager flips PNG vertically on load -> flipud once on save
            a_img = np.flipud(a)
            out_path = os.path.join(cls._get_bake_dir(), f"{hash_str}_{chan}.png")
            if not os.path.exists(out_path):
                mode = "L" if a_img.ndim == 2 else "RGBA"
                Image.fromarray(a_img, mode=mode).save(out_path)
            return out_path
        except Exception:
            return None

    @staticmethod
    def _apply_scalar_overrides_to_res(
        res: Dict[str, Any],
        scalar_overrides: Dict[str, Any],
    ) -> None:
        """Applies direct scalar/color overrides cleanly to cached OpenGL preview fields when unbaked."""
        has_base_bake = bool(res.get("_baked_paths", {}).get("base") or res.get("base_color_bake") is not None)
        has_rough_bake = bool(res.get("_baked_paths", {}).get("rough") or res.get("roughness_bake") is not None)
        has_metal_bake = bool(res.get("_baked_paths", {}).get("metal") or res.get("metallic_bake") is not None)
        has_op_bake = bool(res.get("_baked_paths", {}).get("opacity") or res.get("opacity_bake") is not None)
        for k, v in scalar_overrides.items():
            kl = k.lower()
            if isinstance(v, tuple) and len(v) >= 3:
                c3 = (float(v[0]), float(v[1]), float(v[2]))
                if not has_base_bake and kl in (
                    "base_color", "diffuse_color", "diffuse_color_constant", "diffuse_tint",
                    "albedo_color", "tint", "color", "base_albedo", "diffuse_reflection_color",
                ):
                    res["base_color"] = c3
                elif kl in ("emissive_color", "emission_color"):
                    res["emission_color"] = c3
                elif kl in ("transmission_color", "glass_color"):
                    res["transmission_color"] = c3
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if not has_rough_bake and ("roughness" in kl and "coat" not in kl and "influence" not in kl):
                    res["roughness"] = max(0.04, min(1.0, fv))
                elif not has_metal_bake and ("metallic" in kl or "metalness" in kl) and "influence" not in kl:
                    res["metallic"] = max(0.0, min(1.0, fv))
                elif not has_op_bake and kl in ("opacity", "opacity_constant", "cutout_opacity"):
                    res["opacity"] = max(0.0, min(1.0, fv))
                elif kl in ("ior", "glass_ior"):
                    res["ior"] = max(1.0, min(4.0, fv))

    @classmethod
    def distill_to_ir(
        cls,
        resolver: Any,
        parsed: MdlParsedMaterial,
        tc: Any,
        stage: Optional[Usd.Stage],
        ir: Any,
        bake_resolution: int = 64,
        target_model: str = "transmissive_pbr",
    ) -> Optional[Any]:
        """Compiles & distills parsed MDL material via native libmdl_sdk.dll and returns updated CompiledMaterialIR."""
        mdl_ref = parsed.mdl_file_path or parsed.subidentifier
        if not mdl_ref:
            return None
        extra_dirs = _infer_mdl_package_roots(parsed.mdl_file_path) if parsed.mdl_file_path else []
        if not cls.ensure_initialized(extra_dirs):
            return None

        from usd_composer.renderer import usd_composer_native as _NATIVE
        mpu = 1.0
        if stage is not None:
            try:
                from pxr import UsdGeom
                if UsdGeom.StageHasAuthoredMetersPerUnit(stage):
                    mpu = max(1e-4, float(UsdGeom.GetStageMetersPerUnit(stage)))
            except Exception:
                mpu = 1.0

        overrides: Dict[str, Any] = {}
        scalar_overrides: Dict[str, Any] = {}
        struct_items: List[Tuple[str, Any]] = []
        ov_disk_items: List[Tuple[str, Any]] = []
        for k, v in (parsed.params or {}).items():
            if isinstance(v, str) and (os.path.exists(v) or k in parsed.tex_gamma_hints):
                hint = parsed.tex_gamma_hints.get(k, "default").lower()
                g = 2.2 if "srgb" in hint else (1.0 if "linear" in hint else 0.0)
                if os.path.exists(v):
                    norm_v = os.path.normpath(os.path.abspath(v))
                    ov = {"kind": "texture", "path": norm_v, "gamma": g}
                    overrides[k] = ov
                    struct_items.append((k, (norm_v, g)))
                    try:
                        tst = os.stat(norm_v)
                        ov_disk_items.append((k, ("tex", norm_v, int(tst.st_mtime_ns), int(tst.st_size), g)))
                    except OSError:
                        ov_disk_items.append((k, ("tex", norm_v, 0, 0, g)))
                else:
                    ov = {"kind": "string", "value": v}
                    overrides[k] = ov
                    struct_items.append((k, ("string", v)))
                    ov_disk_items.append((k, ("string", v)))
            elif isinstance(v, (bool, int, float, tuple, list)):
                nv = tuple(float(x) for x in v) if isinstance(v, (tuple, list)) else v
                overrides[k] = nv
                scalar_overrides[k] = nv
                ov_disk_items.append((k, nv))

        ov_sig = tuple(
            (k, (v.get("path"), v.get("gamma")) if isinstance(v, dict) else v)
            for k, v in sorted(overrides.items())
        )
        norm_mdl_ref = os.path.normpath(os.path.abspath(mdl_ref)) if parsed.mdl_file_path and os.path.isfile(mdl_ref) else str(mdl_ref)
        mdl_mtime = 0
        mdl_size = 0
        try:
            if parsed.mdl_file_path and os.path.isfile(parsed.mdl_file_path):
                mst = os.stat(parsed.mdl_file_path)
                mdl_mtime = int(mst.st_mtime_ns)
                mdl_size = int(mst.st_size)
        except Exception as _exc:
            _LOGGER.debug("stat mtime failed for MDL %s: %s", parsed.mdl_file_path, _exc)

        mod_fail_key = (
            norm_mdl_ref,
            parsed.subidentifier or "",
            mdl_mtime,
            mdl_size,
            tuple(extra_dirs),
            str(target_model or "transmissive_pbr"),
        )
        cached_mod_err = cls._failed_distill_cache.get(mod_fail_key)
        if cached_mod_err:
            cls._last_error = cached_mod_err
            return None

        shader_key = str(getattr(ir, "mdl_shader_path", "") or "")
        # Omit shader_key from struct_key so distinct /Looks materials with the same .mdl share ICompiled_material
        struct_key = (
            norm_mdl_ref,
            parsed.subidentifier or "",
            tuple(sorted(struct_items)),
            round(float(mpu), 6),
            int(bake_resolution),
            str(target_model or "transmissive_pbr"),
            mdl_mtime,
            mdl_size,
        )
        cache_key = (
            norm_mdl_ref,
            parsed.subidentifier or "",
            ov_sig,
            round(float(mpu), 6),
            int(bake_resolution),
            str(target_model or "transmissive_pbr"),
            mdl_mtime,
            mdl_size,
        )
        full_fail_key = cache_key + (tuple(extra_dirs),)
        cached_full_err = cls._failed_distill_cache.get(full_fail_key)
        if cached_full_err:
            cls._last_error = cached_full_err
            return None

        res = cls._session_distill_cache.get(cache_key)
        if res is not None and not _NATIVE.mdl_has_compiled_handle(str(res.get("compiled_handle") or "")):
            res = None

        reused_live_class = False
        if res is None and struct_key in cls._live_class_entries:
            prev_entry = cls._live_class_entries[struct_key]
            prev_res = prev_entry.get("res")
            prev_scalar = prev_entry.get("scalar_overrides", {})
            prev_shader_key = str(prev_entry.get("shader_key") or "")
            prev_handle = str((prev_res or {}).get("compiled_handle") or "")
            removed_keys = [k for k in prev_scalar if k not in scalar_overrides]
            changed_keys = [k for k, v in scalar_overrides.items() if prev_scalar.get(k) != v]
            if prev_res and prev_handle and _NATIVE.mdl_has_compiled_handle(prev_handle) and not removed_keys:
                same_shader = bool(shader_key and prev_shader_key == shader_key)
                if not changed_keys:
                    res = prev_res
                    reused_live_class = True
                elif same_shader and (
                    hasattr(_NATIVE, "mdl_supports_arg_block_params")
                    and _NATIVE.mdl_supports_arg_block_params(prev_handle, changed_keys)
                ):
                    res = dict(prev_res)
                    cls._apply_scalar_overrides_to_res(res, scalar_overrides)
                    prev_entry["scalar_overrides"] = dict(scalar_overrides)
                    reused_live_class = True
                elif not same_shader and hasattr(_NATIVE, "mdl_clone_compiled_handle"):
                    has_switch_change = any(
                        isinstance(scalar_overrides[k], (bool, int)) or isinstance(prev_scalar.get(k), (bool, int))
                        for k in changed_keys
                    )
                    if not has_switch_change:
                        cloned_h = _NATIVE.mdl_clone_compiled_handle(prev_handle, scalar_overrides)
                        if cloned_h:
                            res = dict(prev_res)
                            res["compiled_handle"] = cloned_h
                            cls._apply_scalar_overrides_to_res(res, scalar_overrides)
                            cls._session_distill_cache[cache_key] = res
                            reused_live_class = True

        import hashlib
        import json
        disk_key = (
            2,
            norm_mdl_ref,
            mdl_mtime,
            mdl_size,
            parsed.subidentifier or "",
            tuple(sorted(ov_disk_items)),
            round(float(mpu), 6),
            int(bake_resolution),
            str(target_model or "transmissive_pbr"),
        )
        in_hash = hashlib.sha1(repr(disk_key).encode("utf-8")).hexdigest()[:24]
        disk_cache_path = os.path.join(cls._get_bake_dir(), f"distill_{in_hash}.json")

        if res is None and int(bake_resolution) > 0 and os.path.isfile(disk_cache_path):
            try:
                with open(disk_cache_path, "r", encoding="utf-8") as mf:
                    manifest = json.load(mf)
                baked_paths = manifest.get("baked_paths") or {}
                bakes_ok = all(isinstance(bp, str) and os.path.isfile(bp) for bp in baked_paths.values() if bp)
                if (
                    isinstance(manifest, dict)
                    and int(manifest.get("cache_version", 0)) == 2
                    and int(manifest.get("mdl_mtime", -1)) == mdl_mtime
                    and int(manifest.get("mdl_size", -1)) == mdl_size
                    and int(manifest.get("bake_resolution", -1)) == int(bake_resolution)
                    and bakes_ok
                ):
                    comp_res = _NATIVE.mdl_distill_material(
                        mdl_ref,
                        parsed.subidentifier or "",
                        overrides,
                        float(mpu),
                        0,
                        str(target_model or "transmissive_pbr"),
                    )
                    if comp_res and comp_res.get("ok"):
                        res = {
                            "ok": True,
                            "compiled_handle": comp_res.get("compiled_handle"),
                            "compiled_hash": manifest.get("compiled_hash") or comp_res.get("compiled_hash"),
                            "distilled_target": manifest.get("distilled_target", "transmissive_pbr"),
                            "base_color": tuple(manifest.get("base_color", (0.8, 0.8, 0.8))),
                            "roughness": float(manifest.get("roughness", 0.5)),
                            "metallic": float(manifest.get("metallic", 0.0)),
                            "ior": float(manifest.get("ior", 1.5)),
                            "specular_weight": float(manifest.get("specular_weight", 1.0)),
                            "opacity": float(manifest.get("opacity", 1.0)),
                            "transmission": float(manifest.get("transmission", 0.0)),
                            "transmission_color": tuple(manifest.get("transmission_color", (1.0, 1.0, 1.0))),
                            "coat_weight": float(manifest.get("coat_weight", 0.0)),
                            "coat_roughness": float(manifest.get("coat_roughness", 0.1)),
                            "coat_ior": float(manifest.get("coat_ior", 1.5)),
                            "emission_color": tuple(manifest.get("emission_color", (0.0, 0.0, 0.0))),
                            "emission_weight": float(manifest.get("emission_weight", 0.0)),
                            "thin_walled": bool(manifest.get("thin_walled", False)),
                            "resource_files": list(manifest.get("resource_files") or comp_res.get("resource_files") or ()),
                            "base_color_tex": manifest.get("base_color_tex", ""),
                            "roughness_tex": manifest.get("roughness_tex", ""),
                            "metallic_tex": manifest.get("metallic_tex", ""),
                            "normal_tex": manifest.get("normal_tex", ""),
                            "opacity_tex": manifest.get("opacity_tex", ""),
                            "emission_tex": manifest.get("emission_tex", ""),
                            "_baked_paths": dict(baked_paths),
                        }
                        cls._session_distill_cache[cache_key] = res
            except Exception as _exc:
                _LOGGER.debug("MDL disk manifest read skipped (%s): %s", disk_cache_path, _exc)
                res = None

        if res is None:
            cls._last_error = None
            from usd_composer.core.busy_progress import busy_scope
            mdl_label = os.path.basename(str(mdl_ref)) or str(parsed.subidentifier or "MDL")
            with busy_scope(f"Distilling MDL: {mdl_label}"):
                try:
                    res = _NATIVE.mdl_distill_material(
                        mdl_ref,
                        parsed.subidentifier or "",
                        overrides,
                        float(mpu),
                        int(bake_resolution),
                        str(target_model or "transmissive_pbr"),
                    )
                except Exception as _exc:
                    res = {"ok": False, "error": str(_exc)}
            if not res or not res.get("ok"):
                err_txt = str((res or {}).get("error") or f"MDL distill failed for {mdl_label}")
                cls._last_error = err_txt
                _LOGGER.warning("mdl_distill_material failed for %s: %s", mdl_label, err_txt)
                if len(cls._failed_distill_cache) >= 2048:
                    cls._failed_distill_cache.clear()
                if (
                    "load_module(" in err_txt
                    or "Material definition '" in err_txt
                    or "Module DB element missing" in err_txt
                ):
                    cls._failed_distill_cache[mod_fail_key] = err_txt
                else:
                    cls._failed_distill_cache[full_fail_key] = err_txt
                return None

            h_str = str(res.get("compiled_hash") or in_hash)
            baked_paths = {
                "base": cls._save_baked_map(h_str, "base", res.get("base_color_bake")) or "",
                "rough": cls._save_baked_map(h_str, "rough", res.get("roughness_bake")) or "",
                "metal": cls._save_baked_map(h_str, "metal", res.get("metallic_bake")) or "",
                "norm": cls._save_baked_map(h_str, "norm", res.get("normal_bake")) or "",
                "opacity": cls._save_baked_map(h_str, "opacity", res.get("opacity_bake")) or "",
                "em": cls._save_baked_map(h_str, "em", res.get("emission_bake")) or "",
            }
            res["_baked_paths"] = baked_paths
            cls._session_distill_cache[cache_key] = res
            if struct_key not in cls._live_class_entries:
                cls._live_class_entries[struct_key] = {
                    "shader_key": shader_key,
                    "res": res,
                    "scalar_overrides": dict(scalar_overrides),
                }
            # Persist reusable disk manifest in shader_cache/mdl/ alongside baked PNGs
            if int(bake_resolution) > 0:
                try:
                    manifest = {
                        "cache_version": 2,
                        "mdl_ref": norm_mdl_ref,
                        "mdl_mtime": mdl_mtime,
                        "mdl_size": mdl_size,
                        "subidentifier": parsed.subidentifier or "",
                        "bake_resolution": int(bake_resolution),
                        "distilled_target": res.get("distilled_target"),
                        "compiled_hash": res.get("compiled_hash"),
                        "base_color": list(res.get("base_color", (0.8, 0.8, 0.8))),
                        "roughness": float(res.get("roughness", 0.5)),
                        "metallic": float(res.get("metallic", 0.0)),
                        "ior": float(res.get("ior", 1.5)),
                        "specular_weight": float(res.get("specular_weight", 1.0)),
                        "opacity": float(res.get("opacity", 1.0)),
                        "transmission": float(res.get("transmission", 0.0)),
                        "transmission_color": list(res.get("transmission_color", (1.0, 1.0, 1.0))),
                        "coat_weight": float(res.get("coat_weight", 0.0)),
                        "coat_roughness": float(res.get("coat_roughness", 0.1)),
                        "coat_ior": float(res.get("coat_ior", 1.5)),
                        "emission_color": list(res.get("emission_color", (0.0, 0.0, 0.0))),
                        "emission_weight": float(res.get("emission_weight", 0.0)),
                        "thin_walled": bool(res.get("thin_walled", False)),
                        "resource_files": list(res.get("resource_files") or ()),
                        "base_color_tex": str(res.get("base_color_tex") or ""),
                        "roughness_tex": str(res.get("roughness_tex") or ""),
                        "metallic_tex": str(res.get("metallic_tex") or ""),
                        "normal_tex": str(res.get("normal_tex") or ""),
                        "opacity_tex": str(res.get("opacity_tex") or ""),
                        "emission_tex": str(res.get("emission_tex") or ""),
                        "baked_paths": baked_paths,
                    }
                    tmp_mf = f"{disk_cache_path}.{os.getpid()}.tmp"
                    with open(tmp_mf, "w", encoding="utf-8") as mf:
                        json.dump(manifest, mf, indent=2)
                    os.replace(tmp_mf, disk_cache_path)
                except Exception as _exc:
                    _LOGGER.debug("Failed writing MDL manifest cache %s: %s", mdl_ref, _exc)
        elif not reused_live_class and struct_key not in cls._live_class_entries:
            cls._live_class_entries[struct_key] = {
                "shader_key": shader_key,
                "res": res,
                "scalar_overrides": dict(scalar_overrides),
            }

        h = str(res.get("compiled_hash") or "mdl")
        ir.shader_model = f"mdl_distilled_{res.get('distilled_target', 'pbr')}"
        ir.mdl_compiled_handle = res.get("compiled_handle")
        ir.mdl_distilled_target = res.get("distilled_target")
        ir.mdl_resource_files = tuple(res.get("resource_files") or ())
        ir.mdl_live_params = dict(scalar_overrides)
        ir.flip_tangent_u = False
        ir.flip_tangent_v = False  # MDL distiller bakes/evaluates standard OpenGL tangent orientation

        bc = res.get("base_color", (0.8, 0.8, 0.8))
        ir.base_color = (float(bc[0]), float(bc[1]), float(bc[2]))
        ir.base_weight = 1.0
        ir.roughness = max(0.04, min(1.0, float(res.get("roughness", 0.5))))
        ir.metallic = max(0.0, min(1.0, float(res.get("metallic", 0.0))))
        ir.ior = max(1.0, min(4.0, float(res.get("ior", 1.5))))
        ir.specular_weight = max(0.0, float(res.get("specular_weight", 1.0)))
        ir.opacity = max(0.0, min(1.0, float(res.get("opacity", 1.0))))
        ir.transmission = max(0.0, min(1.0, float(res.get("transmission", 0.0))))
        tc3 = res.get("transmission_color", (1.0, 1.0, 1.0))
        ir.transmission_color = (max(0.001, float(tc3[0])), max(0.001, float(tc3[1])), max(0.001, float(tc3[2])))
        ir.coat_weight = max(0.0, min(1.0, float(res.get("coat_weight", 0.0))))
        ir.coat_roughness = max(0.0, min(1.0, float(res.get("coat_roughness", 0.1))))
        ir.coat_ior = max(1.0, min(3.0, float(res.get("coat_ior", 1.5))))
        ec = res.get("emission_color", (0.0, 0.0, 0.0))
        ir.emission_color = (float(ec[0]), float(ec[1]), float(ec[2]))
        ir.emission_weight = max(0.0, float(res.get("emission_weight", 0.0)))
        ir.thin_walled = bool(res.get("thin_walled", False))
        if ir.transmission > 0.5 or ir.opacity < 0.99:
            ir.double_sided = True

        # Baked procedural textures or direct resolved texture paths
        baked_p = res.get("_baked_paths") or {}
        b_base = baked_p.get("base") or cls._save_baked_map(h, "base", res.get("base_color_bake"))
        t_base = res.get("base_color_tex") or ""
        if b_base or (t_base and os.path.exists(t_base)):
            ir.diffuse_tex_path = b_base or t_base
            ir.base_color = (1.0, 1.0, 1.0)

        b_rough = baked_p.get("rough") or cls._save_baked_map(h, "rough", res.get("roughness_bake"))
        t_rough = res.get("roughness_tex") or ""
        if b_rough or (t_rough and os.path.exists(t_rough)):
            ir.roughness_tex_path = b_rough or t_rough
            ir.roughness = 1.0

        b_met = baked_p.get("metal") or cls._save_baked_map(h, "metal", res.get("metallic_bake"))
        t_met = res.get("metallic_tex") or ""
        if b_met or (t_met and os.path.exists(t_met)):
            ir.metallic_tex_path = b_met or t_met
            ir.metallic = 1.0

        b_norm = baked_p.get("norm") or cls._save_baked_map(h, "norm", res.get("normal_bake"))
        t_norm = res.get("normal_tex") or ""
        if b_norm or (t_norm and os.path.exists(t_norm)):
            ir.normal_tex_path = b_norm or t_norm

        b_op = baked_p.get("opacity") or cls._save_baked_map(h, "opacity", res.get("opacity_bake"))
        t_op = res.get("opacity_tex") or ""
        if b_op or (t_op and os.path.exists(t_op)):
            ir.opacity_tex_path = b_op or t_op
            op_thr = float(res.get("opacity_threshold", 0.0) or 0.0)
            ir.alpha_cutout = bool(op_thr > 1e-4 and ir.transmission <= 0.01)

        b_em = baked_p.get("em") or cls._save_baked_map(h, "em", res.get("emission_bake"))
        t_em = res.get("emission_tex") or ""
        if b_em or (t_em and os.path.exists(t_em)):
            ir.emission_tex_path = b_em or t_em
            if ir.emission_weight <= 1e-4:
                ir.emission_weight = 1.0
            ir.emission_color = (1.0, 1.0, 1.0)

        # Ensure source PNG/image resources referenced inside distilled custom .mdl materials
        # (including UsdShade parameter overrides) receive sidecar .dds caches in background.
        try:
            from usd_composer.renderer.textures import TextureManager
            if bool(getattr(TextureManager, "AUTO_GENERATE_DDS_SIDECARS", True)):
                norm_n = os.path.normpath(os.path.abspath(t_norm)) if t_norm else ""
                scalar_cands = {
                    os.path.normpath(os.path.abspath(sp))
                    for sp in (t_rough, t_met, t_op)
                    if sp
                }
                cand_files: List[str] = list(ir.mdl_resource_files or ())
                for pk, pv in (parsed.params or {}).items():
                    if isinstance(pv, str) and pv:
                        ext_l = os.path.splitext(pv)[1].lower()
                        if ext_l in (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".exr", ".hdr"):
                            cand_files.append(pv)
                            if "normal" in pk.lower() and not norm_n and os.path.isfile(pv):
                                norm_n = os.path.normpath(os.path.abspath(pv))
                prewarm_entries: List[Tuple[str, str, bool]] = []
                seen_nrf = set()
                for rf in cand_files:
                    if not rf or not os.path.isfile(rf):
                        continue
                    nrf = os.path.normpath(os.path.abspath(rf))
                    if nrf in seen_nrf:
                        continue
                    seen_nrf.add(nrf)
                    if nrf == norm_n:
                        prewarm_entries.append((nrf, "normal", False))
                    elif nrf in scalar_cands:
                        prewarm_entries.append((nrf, "auto", False))
                    else:
                        prewarm_entries.append((nrf, "auto", False))
                if prewarm_entries:
                    TextureManager.prewarm_sidecar_dds_async(
                        prewarm_entries,
                        exclude_dir=cls._get_bake_dir(),
                    )
        except Exception as _exc:
            _LOGGER.debug("MDL resource sidecar DDS prewarm skipped: %s", _exc)

        return ir


def query_sdr_mdl_node(
    raw_asset: str = "",
    resolved_mdl: str = "",
    sub_id: str = "",
    shader_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Queries OpenUSD's native Sdr.Registry (backed by usdMdl.dll) for typed MDL shader metadata."""
    try:
        from pxr import Sdr
        from usd_composer.schemas import ensure_plugins_registered

        ensure_plugins_registered()
        reg = Sdr.Registry()
        node = None
        asset_path = resolved_mdl or raw_asset
        if asset_path:
            ap = Sdf.AssetPath(raw_asset or asset_path, resolved_mdl) if resolved_mdl else Sdf.AssetPath(asset_path)
            node = reg.GetShaderNodeFromAsset(ap, {}, sub_id or "", "mdl")
        if (not node or not node.IsValid()) and shader_id:
            node = reg.GetShaderNodeByIdentifierAndType(shader_id, "mdl") or reg.GetShaderNodeByIdentifier(shader_id)
        if not node or not node.IsValid():
            return None

        inputs: List[Dict[str, Any]] = []
        for in_name in node.GetShaderInputNames():
            prop = node.GetShaderInput(in_name)
            if not prop:
                continue
            inputs.append({
                "name": str(in_name),
                "type": str(prop.GetType()),
                "default": prop.GetDefaultValue(),
                "is_array": bool(prop.IsArray()),
            })
        return {
            "identifier": str(node.GetIdentifier()),
            "name": str(node.GetName()),
            "source_type": str(node.GetSourceType()),
            "definition_uri": str(node.GetResolvedDefinitionURI() or ""),
            "implementation_uri": str(node.GetResolvedImplementationURI() or ""),
            "inputs": inputs,
        }
    except Exception:
        return None


def inspect_mdl_shader_metadata(
    shader_prim: Usd.Prim,
    stage: Optional[Usd.Stage] = None,
) -> Optional[Dict[str, Any]]:
    """Extracts Python Sdr-style MDL metadata (source, subIdentifier, classification, UDIM tiles) for Inspector UI."""
    if not shader_prim or not shader_prim.IsValid():
        return None
    shader = UsdShade.Shader(shader_prim)
    if not shader:
        return None
    tc = Usd.TimeCode.Default()
    src_attr = shader_prim.GetAttribute("info:mdl:sourceAsset") or shader_prim.GetAttribute("info:sourceAsset")
    src_asset = shader.GetSourceAsset("mdl")
    sub_attr = shader_prim.GetAttribute("info:mdl:sourceAsset:subIdentifier") or shader_prim.GetAttribute("info:sourceAsset:subIdentifier")
    sub_id = str(shader.GetSourceAssetSubIdentifier("mdl") or (sub_attr.Get(tc) if sub_attr else "") or "")
    raw_asset = ""
    resolved_mdl = ""
    if src_asset:
        raw_asset = str(src_asset.path or src_asset.resolvedPath or "")
        resolved_mdl = str(src_asset.resolvedPath or "")
    elif src_attr and src_attr.HasValue():
        av = src_attr.Get(tc)
        if isinstance(av, Sdf.AssetPath):
            raw_asset = str(av.path or av.resolvedPath or "")
            resolved_mdl = str(av.resolvedPath or "")
        elif av:
            raw_asset = str(av)

    if not raw_asset and not resolved_mdl and ".mdl" not in raw_asset.lower() and not _classify_base_model(sub_id):
        # Not an MDL shader prim (e.g. UsdPreviewSurface or MtlX)
        id_val = str(shader.GetIdAttr().Get(tc) or "")
        if "mdl" not in id_val.lower() and not shader_prim.HasAttribute("info:mdl:sourceAsset"):
            return None

    cls_name = _classify_base_model(raw_asset) or _classify_base_model(sub_id) or "Custom MDL"

    if not resolved_mdl and raw_asset:
        clean_raw = raw_asset.lstrip("@").rstrip("@").replace("\\", "/")
        if src_attr:
            for spec in src_attr.GetPropertyStack(tc):
                if spec and spec.layer and spec.layer.realPath:
                    cand = os.path.normpath(os.path.join(os.path.dirname(spec.layer.realPath), clean_raw))
                    if os.path.isfile(cand):
                        resolved_mdl = cand
                        break
        if not resolved_mdl:
            bname = os.path.basename(clean_raw)
            for d in get_default_mdl_search_paths():
                for cand in (os.path.join(d, clean_raw), os.path.join(d, bname)):
                    if os.path.isfile(cand):
                        resolved_mdl = os.path.normpath(cand)
                        break
                if resolved_mdl:
                    break

    try:
        from usd_composer.renderer import usd_composer_native as _ox
        has_sdk = bool(getattr(_ox, "has_mdl_sdk", lambda: False)())
    except Exception:
        has_sdk = False

    if cls_name in ("OmniPBR", "SimPBR"):
        gpu_mode = "Analytical OmniPBR (OpenGL Deferred + OptiX)"
    elif cls_name == "OmniGlass":
        gpu_mode = "Analytical OmniGlass (OpenGL Translucent + OptiX Beer-Lambert)"
    elif has_sdk:
        gpu_mode = "Distilled Deferred (OpenGL) + CUDA PTX Direct Callable (OptiX)"
    else:
        gpu_mode = "Fallback Heuristic (libmdl_sdk.dll unavailable)"

    # Scan shader asset inputs for <UDIM> tile patterns using PropertyStack layer anchoring
    import glob
    udim_summary: Dict[str, str] = {}
    textures_dict: Dict[str, str] = {}
    for inp in shader.GetInputs():
        val = inp.Get(tc)
        if not isinstance(val, Sdf.AssetPath):
            continue
        p_raw = str(val.resolvedPath or val.path or "").strip()
        if not p_raw:
            continue
        pname = inp.GetBaseName()
        textures_dict[pname] = p_raw
        if "<UDIM>" in p_raw.upper():
            clean_p = p_raw.lstrip("@").rstrip("@")
            base_dir = ""
            for spec in inp.GetAttr().GetPropertyStack(tc):
                if spec and spec.layer and spec.layer.realPath:
                    cand_glob = os.path.normpath(
                        os.path.join(os.path.dirname(spec.layer.realPath), re.sub(r"<UDIM>", "[0-9][0-9][0-9][0-9]", clean_p, flags=re.IGNORECASE))
                    )
                    hits = sorted(glob.glob(cand_glob))
                    if hits:
                        tile_ids = []
                        for hp in hits:
                            m = re.search(r"(\d{4})(?=\.[^.]+$)", hp)
                            if m:
                                tile_ids.append(int(m.group(1)))
                        if tile_ids:
                            tile_ids = sorted(set(tile_ids))
                            rng = f"{tile_ids[0]}..{tile_ids[-1]}" if len(tile_ids) > 1 else f"{tile_ids[0]}"
                            udim_summary[pname] = f"{rng} ({len(tile_ids)} tiles)"
                        break

    sdr_info = query_sdr_mdl_node(
        raw_asset=raw_asset,
        resolved_mdl=resolved_mdl,
        sub_id=sub_id,
        shader_id=str(shader.GetIdAttr().Get(tc) or ""),
    )
    if sdr_info and not resolved_mdl:
        resolved_mdl = sdr_info.get("definition_uri") or sdr_info.get("implementation_uri") or ""

    return {
        "mdl_source": raw_asset or resolved_mdl,
        "resolved_mdl_path": resolved_mdl,
        "subidentifier": sub_id,
        "classification": cls_name,
        "gpu_mode": gpu_mode,
        "udim_summary": udim_summary,
        "textures": textures_dict,
        "sdr_native": bool(sdr_info),
        "sdr_identifier": sdr_info.get("identifier", "") if sdr_info else "",
        "sdr_inputs": sdr_info.get("inputs", []) if sdr_info else [],
    }


def upgrade_usdc_file(src_path: str, dst_path: Optional[str] = None) -> Tuple[bool, str]:
    """Losslessly re-exports a legacy Crate (.usdc/.usd) file to current OpenUSD format."""
    if not src_path or not os.path.isfile(src_path):
        return False, f"File not found: {src_path}"
    try:
        from pxr import Sdf
        layer = Sdf.Layer.FindOrOpen(src_path)
        if not layer:
            return False, f"Failed to open USD layer: {src_path}"
        out_p = dst_path or src_path
        if os.path.abspath(out_p) == os.path.abspath(src_path):
            tmp_p = src_path + ".upgraded.tmp"
            if not layer.Export(tmp_p):
                return False, f"Sdf.Layer.Export failed for {src_path}"
            os.replace(tmp_p, src_path)
        else:
            if not layer.Export(out_p):
                return False, f"Sdf.Layer.Export failed for {out_p}"
        return True, f"Upgraded USD layer cleanly: {out_p}"
    except Exception as exc:
        return False, f"Upgrade failed: {exc}"


