"""
Official OpenUSD Schema Plugin loader and dynamic SchemaRegistry discovery for USD Composer.
Supports:
- Recursive discovery of `plugInfo.json` under `usd_composer/schemas/plugins/` and user preference paths.
- Automatic codeless schema bootstrapping when a bare `.usda` schema file is dropped into `schemas/plugins/`.
- Hot-reload discovery of newly added schema directories at runtime.
- Authoring schema fallback attributes onto prims when `apply_api_schema()` is called.
- Dynamic discovery of both Applied API Schemas and Concrete Typed Primitive Schemas.
"""

from __future__ import annotations
import json
import logging
import os
import re
from typing import Dict, List, Optional, Set
from pxr import Plug, Usd

_LOGGER = logging.getLogger(__name__)


_PLUGINS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugins")
_REPO_ROOT = os.path.normpath(os.path.join(_PLUGINS_ROOT, "..", "..", ".."))
_USD_MDL_PLUGIN_DIR = os.path.normpath(
    os.path.join(_REPO_ROOT, "third_party", "usd-mdl", "plugin", "usd")
)
_RENDERER_BIN_DIR = os.path.normpath(os.path.join(_REPO_ROOT, "usd_composer", "renderer"))
_MDL_SDK_BIN_DIR = os.path.normpath(
    os.path.join(_REPO_ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "bin")
)
_OPENUSD_LIB_DIR = os.path.normpath(os.path.join(_REPO_ROOT, "third_party", "OpenUSD-SDK", "lib"))
_OPENUSD_BIN_DIR = os.path.normpath(os.path.join(_REPO_ROOT, "third_party", "OpenUSD-SDK", "bin"))
_REGISTERED_DIRS: Set[str] = set()
_DLL_DIR_HANDLES: List[object] = []
_USD_MDL_ATEXIT_REGISTERED = False
_PLUGINS_SCAN_DONE_ROOTS: Optional[tuple] = None

# External DCC plugin names and schema prefixes to exclude
_EXCLUDED_PLUGIN_NAMES = frozenset({
    "usdHoudini",
    "usdHusk",
    "usdKarma",
    "usdRi",
    "usdRiPxrImaging",
    "usdFbx",
    "usdGltf",
    "usdHDA",
    "usdHGeo",
    "usdNc",
    "usdSbsar",
})
_EXCLUDED_SCHEMA_PREFIXES = ("Houdini", "Husk", "Karma", "Pxr")
_VERSIONED_SUFFIX_RE = re.compile(r"^.+_[0-9]+$")


def _bootstrap_bare_usda_folder(folder_path: str) -> Optional[str]:
    """
    If `folder_path` contains a `.usda` file defining `class "..."` schemas without a `plugInfo.json`,
    automatically generates `plugInfo.json` and `generatedSchema.usda` so OpenUSD `Plug.Registry` can load it.
    Falls back to a writable shadow cache folder if `folder_path` is read-only.
    """
    try:
        entries = os.listdir(folder_path)
    except Exception:
        return None
    if "plugInfo.json" in entries:
        return folder_path
    res_sub = os.path.join(folder_path, "resources")
    if os.path.isdir(res_sub) and os.path.isfile(os.path.join(res_sub, "plugInfo.json")):
        return None

    usda_files = [
        f for f in entries
        if f.lower().endswith(".usda") and f.lower() != "generatedschema.usda"
    ]
    if not usda_files:
        return

    src_usda = os.path.join(folder_path, usda_files[0])
    try:
        with open(src_usda, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return

    # Find `class "SchemaName"` or `class SomeType "SchemaName"` blocks
    class_matches = list(re.finditer(r'\bclass\s+(?:([A-Za-z0-9_]+)\s+)?"([A-Za-z0-9_]+)"', text))
    if not class_matches:
        return

    plugin_name = os.path.basename(os.path.normpath(folder_path))
    types_dict: Dict[str, dict] = {}
    for m in class_matches:
        typed_cls = m.group(1)
        schema_name = m.group(2)
        tf_type_name = f"UsdComposer_{plugin_name}_{schema_name}"
        # Inspect metadata inside the class header (...)
        start_pos = m.end()
        header_slice = text[start_pos : start_pos + 400]
        is_multi = "multipleApply" in header_slice
        is_api = ("APISchemaBase" in header_slice) or schema_name.endswith("API") and not typed_cls
        if is_api:
            types_dict[tf_type_name] = {
                "alias": {"UsdSchemaBase": schema_name},
                "bases": ["UsdAPISchemaBase"],
                "schemaIdentifier": schema_name,
                "schemaKind": "multipleApplyAPI" if is_multi else "singleApplyAPI",
            }
        else:
            types_dict[tf_type_name] = {
                "alias": {"UsdSchemaBase": schema_name},
                "bases": ["UsdTyped"],
                "schemaIdentifier": schema_name,
                "schemaKind": "concreteTyped",
            }

    if not types_dict:
        return None

    # Generate clean generatedSchema.usda (stripping subLayers/GLOBAL blocks if present)
    cleaned_lines = ["#usda 1.0\n"]
    skip_block = False
    brace_depth = 0
    for line in text.splitlines(True):
        stripped = line.strip()
        if not skip_block and (
            stripped.startswith("subLayers")
            or stripped.startswith('over "GLOBAL"')
            or stripped.startswith("over 'GLOBAL'")
        ):
            skip_block = True
            brace_depth = line.count("{") - line.count("}")
            if stripped.startswith("subLayers") and "]" in stripped:
                skip_block = False
            continue
        if skip_block:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0 and ("}" in stripped or "]" in stripped):
                skip_block = False
            continue
        if stripped.startswith("#usda"):
            continue
        cleaned_lines.append(line)

    plug_info = {
        "Plugins": [
            {
                "Info": {"Types": types_dict},
                "Name": plugin_name,
                "ResourcePath": ".",
                "Root": ".",
                "Type": "resource",
            }
        ]
    }

    target_dir = folder_path
    try:
        gen_path = os.path.join(target_dir, "generatedSchema.usda")
        if not os.path.isfile(gen_path):
            with open(gen_path, "w", encoding="utf-8") as gf:
                gf.writelines(cleaned_lines)
        with open(os.path.join(target_dir, "plugInfo.json"), "w", encoding="utf-8") as pf:
            json.dump(plug_info, pf, indent=4)
        return target_dir
    except Exception:
        import hashlib
        import tempfile
        digest = hashlib.sha1(os.path.abspath(folder_path).encode("utf-8")).hexdigest()[:12]
        shadow_dir = os.path.join(tempfile.gettempdir(), "usd_composer_schema_cache", f"{plugin_name}_{digest}")
        try:
            os.makedirs(shadow_dir, exist_ok=True)
            with open(os.path.join(shadow_dir, "generatedSchema.usda"), "w", encoding="utf-8") as gf:
                gf.writelines(cleaned_lines)
            with open(os.path.join(shadow_dir, "plugInfo.json"), "w", encoding="utf-8") as pf:
                json.dump(plug_info, pf, indent=4)
            return shadow_dir
        except Exception:
            return None


def _get_search_roots() -> List[str]:
    roots = [_PLUGINS_ROOT]
    try:
        from usd_composer.core.preferences import PreferencesManager
        extra = PreferencesManager.get_instance().get("usd.custom_schema_dirs", [])
        if isinstance(extra, list):
            for d in extra:
                if isinstance(d, str) and d.strip() and os.path.isdir(d.strip()):
                    norm = os.path.abspath(d.strip())
                    if norm not in roots:
                        roots.append(norm)
    except Exception as _exc:
        _LOGGER.debug("Optional custom_schema_dirs preference lookup skipped: %s", _exc)
    return roots


def _add_windows_dll_dir(path: str) -> None:
    if not path or not os.path.isdir(path):
        return
    norm = os.path.normpath(os.path.abspath(path))
    cur_path = os.environ.get("PATH", "")
    path_parts = [os.path.normpath(p).lower() for p in cur_path.split(os.pathsep) if p]
    if norm.lower() not in path_parts:
        os.environ["PATH"] = norm + (os.pathsep + cur_path if cur_path else "")
    if hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(norm))
        except Exception as _exc:
            _LOGGER.debug("add_dll_directory skipped for %s: %s", norm, _exc)


def _sync_usd_mdl_env() -> None:
    """Propagates bundled/configured (and optionally OS env) MDL search paths to USD_MDL_SEARCH_PATHS & PXR_PLUGINPATH_NAME."""
    search_items: List[str] = []
    use_system_mdl = False
    try:
        from usd_composer.core.preferences import PreferencesManager
        prefs = PreferencesManager.get_instance()
        use_system_mdl = bool(prefs.get("usd.use_system_mdl_paths", False))
        for raw_p in (prefs.get("usd.mdl_search_paths", []) or []):
            p = str(raw_p).strip()
            if p and os.path.isdir(p):
                np_dir = os.path.normpath(os.path.abspath(p))
                if np_dir not in search_items:
                    search_items.append(np_dir)
    except Exception as _exc:
        _LOGGER.debug("Optional MDL search path preference lookup skipped: %s", _exc)

    if use_system_mdl:
        for var in ("USD_MDL_SEARCH_PATHS", "MDL_SYSTEM_PATH", "MDL_USER_PATH"):
            raw = os.environ.get(var, "")
            for part in raw.split(os.pathsep):
                p = part.strip()
                if p and os.path.isdir(p):
                    np_dir = os.path.normpath(os.path.abspath(p))
                    if np_dir not in search_items:
                        search_items.append(np_dir)

    for cand in (
        os.path.join(_REPO_ROOT, "third_party", "OpenUSD-SDK", "libraries", "mdl"),
        os.path.join(_REPO_ROOT, "third_party", "mdl", "core", "Base"),
        os.path.join(_REPO_ROOT, "third_party", "mdl", "core", "mdl"),
        os.path.join(_REPO_ROOT, "third_party", "mdl"),
        os.path.join(_REPO_ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "share", "mdl"),
        os.path.join(_REPO_ROOT, "third_party", "MDL-SDK-2026.0.2-391700.2276-nt-x86-64", "examples", "mdl"),
    ):
        if os.path.isdir(cand):
            np_cand = os.path.normpath(os.path.abspath(cand))
            if np_cand not in search_items:
                search_items.append(np_cand)
    if search_items:
        os.environ["USD_MDL_SEARCH_PATHS"] = os.pathsep.join(search_items)
    else:
        os.environ.pop("USD_MDL_SEARCH_PATHS", None)

    if os.path.isdir(_USD_MDL_PLUGIN_DIR):
        cur_pxr = os.environ.get("PXR_PLUGINPATH_NAME", "")
        parts = [p for p in cur_pxr.split(os.pathsep) if p]
        if _USD_MDL_PLUGIN_DIR not in parts:
            parts.append(_USD_MDL_PLUGIN_DIR)
            os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(parts)


def _shutdown_usd_mdl_atexit() -> None:
    import sys
    mod = sys.modules.get("usd_composer.renderer.usd_composer_native")
    if mod is not None:
        try:
            if getattr(mod, "mdl_is_initialized", lambda: False)():
                mod.mdl_shutdown()
        except Exception as _exc:
            _LOGGER.debug("mdl_shutdown during atexit failed: %s", _exc)
        try:
            if getattr(mod, "has_usd_mdl_plugin", lambda: False)():
                mod.usd_mdl_shutdown()
        except Exception as _exc:
            _LOGGER.debug("usd_mdl_shutdown during atexit failed: %s", _exc)
        return

    # Pure Sdr.Registry() usage (usd_composer_native never imported): shut down usdMdl
    # via the lightweight UsdMdl binding before ExitProcess / DLL_PROCESS_DETACH
    # to avoid Windows loader-lock 0xC0000409 crashes.
    try:
        plug = Plug.Registry().GetPluginWithName("usdMdl")
        if plug is None or not plug.isLoaded:
            return
        usdmdl_py = os.path.normpath(os.path.join(_REPO_ROOT, "third_party", "usd-mdl", "lib", "python"))
        if os.path.isdir(usdmdl_py) and usdmdl_py not in sys.path:
            sys.path.insert(0, usdmdl_py)
        import UsdMdl
        UsdMdl.Shutdown()
    except Exception as _exc:
        _LOGGER.debug("UsdMdl atexit shutdown skipped: %s", _exc)


def get_usd_mdl_plugin_dir() -> str:
    return _USD_MDL_PLUGIN_DIR if os.path.isdir(_USD_MDL_PLUGIN_DIR) else ""


def _ensure_usd_mdl_registered(plug_reg: Plug.Registry) -> None:
    global _USD_MDL_ATEXIT_REGISTERED
    _add_windows_dll_dir(_OPENUSD_LIB_DIR)
    _add_windows_dll_dir(_OPENUSD_BIN_DIR)
    _add_windows_dll_dir(_RENDERER_BIN_DIR)
    _add_windows_dll_dir(_MDL_SDK_BIN_DIR)
    if not os.path.isdir(_USD_MDL_PLUGIN_DIR):
        return
    _add_windows_dll_dir(_USD_MDL_PLUGIN_DIR)
    _sync_usd_mdl_env()

    norm_dir = os.path.normpath(os.path.abspath(_USD_MDL_PLUGIN_DIR))
    if norm_dir not in _REGISTERED_DIRS:
        _REGISTERED_DIRS.add(norm_dir)
        # Check whether PXR_PLUGINPATH_NAME already loaded usdMdl to avoid duplicate work
        try:
            existing = plug_reg.GetPluginWithName("usdMdl")
        except Exception:
            existing = None
        if not existing:
            try:
                plug_reg.RegisterPlugins(norm_dir)
            except Exception as _exc:
                _LOGGER.warning("Failed to register usdMdl plugin from %s: %s", norm_dir, _exc)
    if not _USD_MDL_ATEXIT_REGISTERED:
        import atexit
        _USD_MDL_ATEXIT_REGISTERED = True
        atexit.register(_shutdown_usd_mdl_atexit)


def ensure_plugins_registered(force: bool = False) -> str:
    """
    Recursively scans `usd_composer/schemas/plugins/` (and user-configured schema directories),
    bootstraps any bare `.usda` schema folders, and registers any new `plugInfo.json` directories.
    Also registers the C++ `usdMdl` Sdr plugin if present under `third_party/usd-mdl/plugin/usd`.
    """
    global _PLUGINS_SCAN_DONE_ROOTS
    roots = tuple(_get_search_roots())
    if (not force) and _PLUGINS_SCAN_DONE_ROOTS == roots:
        return _PLUGINS_ROOT
    plug_reg = Plug.Registry()
    _ensure_usd_mdl_registered(plug_reg)
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            reg_dir = dirpath
            if any(f.lower().endswith(".usda") for f in filenames) and "plugInfo.json" not in filenames:
                boot_dir = _bootstrap_bare_usda_folder(dirpath)
                if boot_dir:
                    reg_dir = boot_dir
                try:
                    filenames = os.listdir(reg_dir)
                except Exception as _exc:
                    _LOGGER.warning("Failed listing schema plugin dir %s: %s", reg_dir, _exc)
            if "plugInfo.json" in filenames:
                norm_dir = os.path.normpath(os.path.abspath(reg_dir))
                if norm_dir not in _REGISTERED_DIRS:
                    _REGISTERED_DIRS.add(norm_dir)
                    try:
                        plug_reg.RegisterPlugins(norm_dir)
                    except Exception as _exc:
                        _LOGGER.warning("Failed registering schema plugin in %s: %s", norm_dir, _exc)
    _PLUGINS_SCAN_DONE_ROOTS = roots
    return _PLUGINS_ROOT


def _is_standard_or_local_plugin(plugin: Plug.Plugin, schema_name: str) -> bool:
    if not plugin:
        return not any(schema_name.startswith(p) for p in _EXCLUDED_SCHEMA_PREFIXES)
    p_res = os.path.normpath(plugin.resourcePath or "").lower()
    for root in _get_search_roots():
        if p_res.startswith(os.path.normpath(root).lower()):
            return True
    p_name = plugin.name or ""
    if p_name in _EXCLUDED_PLUGIN_NAMES:
        return False
    if any(schema_name.startswith(p) for p in _EXCLUDED_SCHEMA_PREFIXES):
        return False
    return p_name.startswith("usd")


def get_applied_api_schemas() -> List[str]:
    """
    Dynamically discovers all Applied API Schemas from OpenUSD's Plug.Registry and SchemaRegistry
    (including USD Composer's codeless .usda schema plugins and hot-reloaded plugins, excluding external DCC schemas).
    """
    ensure_plugins_registered()
    plug = Plug.Registry()
    reg = Usd.SchemaRegistry()
    types = plug.GetAllDerivedTypes(Usd.APISchemaBase)
    names = set()
    for t in types:
        if not reg.IsAppliedAPISchema(t):
            continue
        sname = reg.GetSchemaTypeName(t)
        if not sname or _VERSIONED_SUFFIX_RE.match(sname):
            continue
        plugin = plug.GetPluginForType(t)
        if _is_standard_or_local_plugin(plugin, sname):
            names.add(sname)

    # Also include any hot-reloaded codeless plugins registered after Usd.SchemaRegistry singleton init
    try:
        for p in plug.GetAllPlugins():
            metadata = p.metadata or {}
            p_types = metadata.get("Types", {})
            for t_name, t_info in p_types.items():
                if not isinstance(t_info, dict):
                    continue
                if t_info.get("schemaKind") in ("singleApplyAPI", "multipleApplyAPI"):
                    alias = t_info.get("alias", {}).get("UsdSchemaBase")
                    schema_id = t_info.get("schemaIdentifier")
                    sname = alias or schema_id or t_name
                    if sname and not _VERSIONED_SUFFIX_RE.match(sname) and _is_standard_or_local_plugin(p, sname):
                        names.add(sname)
    except Exception as _exc:
        _LOGGER.warning("Hot-reloaded applied API schema enumeration failed: %s", _exc)
    return sorted(names)


def get_available_primitive_types() -> List[str]:
    """
    Dynamically discovers all concrete typed USD primitive schemas from OpenUSD and local plugins,
    excluding external DCC schemas (Houdini*, Karma*, Husk*) and internal versioned aliases (*_1),
    prefixed with 'None'.
    """
    ensure_plugins_registered()
    plug = Plug.Registry()
    types_set: Set[str] = set()
    try:
        for p in plug.GetAllPlugins():
            metadata = p.metadata or {}
            types = metadata.get("Types", {})
            for t_name, t_info in types.items():
                if not isinstance(t_info, dict) or t_info.get("schemaKind") != "concreteTyped":
                    continue
                alias = t_info.get("alias", {}).get("UsdSchemaBase")
                schema_id = t_info.get("schemaIdentifier")
                name = alias or schema_id or t_name
                if not name or _VERSIONED_SUFFIX_RE.match(name):
                    continue
                if _is_standard_or_local_plugin(p, name):
                    types_set.add(name)
    except Exception as _exc:
        _LOGGER.warning("Dynamic primitive schema enumeration failed: %s", _exc)

    fallback_defaults = [
        "Xform",
        "Scope",
        "Cube",
        "Sphere",
        "Cylinder",
        "Cone",
        "Capsule",
        "Plane",
        "Mesh",
        "Points",
        "BasisCurves",
        "Camera",
        "DomeLight",
        "DistantLight",
        "RectLight",
        "DiskLight",
        "CylinderLight",
        "SphereLight",
        "Material",
        "Shader",
    ]
    types_set.update(fallback_defaults)
    return ["None"] + sorted(types_set, key=lambda s: s.lower())


def _author_schema_fallback_attributes(prim: Usd.Prim, base_schema_name: str, instance_name: str = "") -> None:
    """
    Authors fallback attributes defined by an Applied API Schema onto `prim` so they are
    immediately visible in the active layer (ASCII Inspector) and editable.
    """
    try:
        from pxr import Sdf
        sreg = Usd.SchemaRegistry()
        pdef = sreg.FindAppliedAPIPrimDefinition(base_schema_name)
        if pdef:
            for prop_name in pdef.GetPropertyNames():
                attr_def = pdef.GetAttributeDefinition(prop_name)
                if not attr_def:
                    continue
                final_name = prop_name
                if instance_name and "__INSTANCE_NAME__" in final_name:
                    final_name = final_name.replace("__INSTANCE_NAME__", instance_name)
                elif instance_name and ":" in final_name:
                    prefix, rest = final_name.split(":", 1)
                    final_name = f"{prefix}:{instance_name}:{rest}"
                existing = prim.GetAttribute(final_name)
                if existing and existing.HasAuthoredValue():
                    continue
                type_name = attr_def.GetTypeName()
                if not type_name:
                    continue
                fallback = attr_def.GetFallbackValue()
                attr = prim.CreateAttribute(final_name, type_name, custom=False)
                if fallback is not None and attr:
                    attr.Set(fallback)
            return

        # Fallback for runtime hot-reloaded codeless schema plugins (inspect generatedSchema.usda directly)
        for reg_dir in list(_REGISTERED_DIRS):
            gen_usda = os.path.join(reg_dir, "generatedSchema.usda")
            if not os.path.isfile(gen_usda):
                continue
            lyr = Sdf.Layer.FindOrOpen(gen_usda)
            if not lyr:
                continue
            p_spec = lyr.GetPrimAtPath(f"/{base_schema_name}")
            if not p_spec:
                continue
            for prop_spec in p_spec.properties:
                final_name = prop_spec.name
                if instance_name and ":" in final_name:
                    prefix, rest = final_name.split(":", 1)
                    final_name = f"{prefix}:{instance_name}:{rest}"
                existing = prim.GetAttribute(final_name)
                if existing and existing.HasAuthoredValue():
                    continue
                attr = prim.CreateAttribute(final_name, prop_spec.typeName, custom=False)
                if prop_spec.default is not None and attr:
                    attr.Set(prop_spec.default)
            return
    except Exception as _exc:
        _LOGGER.warning("Failed authoring fallback attributes for schema %s: %s", base_schema_name, _exc)


def apply_api_schema(prim: Usd.Prim, schema_token: str, author_defaults: bool = True) -> bool:
    """Applies a single-apply or multiple-apply (Schema:instance) API schema onto a prim."""
    if not prim or not prim.IsValid() or not schema_token:
        return False
    ensure_plugins_registered()
    sreg = Usd.SchemaRegistry()
    if ":" in schema_token:
        base_name, inst_name = schema_token.split(":", 1)
        st = sreg.GetTypeFromSchemaTypeName(base_name)
        if st and not st.isUnknown:
            ok = bool(prim.ApplyAPI(st, inst_name))
        else:
            ok = bool(prim.AddAppliedSchema(schema_token))
        if ok and author_defaults:
            _author_schema_fallback_attributes(prim, base_name, inst_name)
        return ok

    st = sreg.GetTypeFromSchemaTypeName(schema_token)
    if st and not st.isUnknown:
        if sreg.IsMultipleApplyAPISchema(st):
            ok = bool(prim.ApplyAPI(st, "default"))
            if ok and author_defaults:
                _author_schema_fallback_attributes(prim, schema_token, "default")
            return ok
        ok = bool(prim.ApplyAPI(st))
        if ok and author_defaults:
            _author_schema_fallback_attributes(prim, schema_token)
        return ok
    ok = bool(prim.AddAppliedSchema(schema_token))
    if ok and author_defaults:
        _author_schema_fallback_attributes(prim, schema_token)
    return ok
