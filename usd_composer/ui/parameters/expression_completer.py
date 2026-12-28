"""
Unified Houdini Solaris-matching Expression, Pattern, Attribute & Prim Path Autocomplete.

All `$`, `@`, `%`, and `/prim` token catalogs, completion popup UI (`ExpressionPopup`),
stage path/pattern resolution helpers, and `ExpressionLineEdit` live in this module.
"""

from __future__ import annotations

import logging
import re
import weakref
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from pxr import Sdf, Tf, Usd
from PySide6.QtCore import QEvent, QModelIndex, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QFontMetrics, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from usd_composer.core.expressions import ExpressionEngine

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from usd_composer.core.parameters import Parameter
    from usd_composer.nodes.base import BaseNode


# =====================================================================
# CENTRALIZED EXPRESSION & PATTERN TOKEN CATALOGS ($, @, %, /prim)
# Note: `$` variables are pulled dynamically from
# `ExpressionEngine.get_registered_variables()`.
# =====================================================================

AT_TOKEN_CATALOG: List[Tuple[str, str]] = [
    ("@sourcename", "@sourcename — Source input node name"),
    ("@filename", "@filename — Referenced file stem"),
    ("@primname", "@primname — Current primitive name"),
    ("@primpath", "@primpath — Current primitive path"),
]

PERCENT_PATTERN_CATALOG: List[Tuple[str, str]] = [
    ("%type:", "%type:<UsdType>  - match by prim type"),
    ("%kind:", "%kind:<component|group|assembly|...>  - match by Kind"),
    ("%purpose:", "%purpose:<default|render|proxy|guide>  - match by Purpose"),
    ("%collection:", "%collection:<name>  - match stage collection"),
    ("%variant(", "%variant(set=val)  - match active variant selection"),
    ("%applies(", "%applies(SchemaAPI)  - match applied API schema"),
    ("%descendants(", "%descendants(pattern)  - all descendants"),
    ("%ancestors(", "%ancestors(pattern)  - all ancestors"),
    ("%children(", "%children(pattern)  - direct children"),
    ("%visible", "%visible  - visible prims"),
    ("%hidden", "%hidden  - invisible prims"),
    ("%active", "%active  - active prims"),
    ("%inactive", "%inactive  - inactive prims"),
    ("%instance", "%instance  - native USD instances"),
]

AUTOCOMPLETE_TRIGGER_CHARS: Tuple[str, ...] = ("$", "@", "%", "/", "(", ".", "{")

DEFAULT_COMPLETION_LIMIT: int = 80
MAX_METADATA_SCAN_PRIMS: int = 2000
HEAVY_AUTOCOMPLETE_DEBOUNCE_MS: int = 90
LARGE_STAGE_CHILD_THRESHOLD: int = 64

_DEFAULT_TYPES: List[str] = [
    "Mesh", "Xform", "Cube", "Sphere", "Cone", "Cylinder", "Capsule",
    "Light", "DistantLight", "RectLight", "SphereLight", "DiskLight",
    "CylinderLight", "DomeLight", "Camera", "Curves", "Points",
    "PointInstancer", "Skeleton", "Material", "Scope",
]
_DEFAULT_KINDS: List[str] = ["component", "group", "assembly", "subcomponent", "model"]
_DEFAULT_PURPOSES: List[str] = ["default", "render", "proxy", "guide"]
_DEFAULT_SCHEMAS: List[str] = ["SkelBindingAPI", "MaterialBindingAPI", "LightAPI", "CollectionAPI"]


# =====================================================================
# PER-STAGE METADATA CACHE (BOUNDED TO AVOID 30K+ TRAVERSEALL)
# =====================================================================

_STAGE_METADATA_CACHE: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
_STAGE_EPOCHS: Dict[int, int] = {}
_STAGE_NOTICE_CLEANUPS: Dict[int, Any] = {}
_MAX_CACHED_STAGES: int = 8


def _evict_stage_cache_entry(stage_id: int) -> None:
    """Remove cached metadata, epoch counter, and USD notice listener for a stage id."""
    for key in [k for k in _STAGE_METADATA_CACHE if k[0] == stage_id]:
        _STAGE_METADATA_CACHE.pop(key, None)
    _STAGE_EPOCHS.pop(stage_id, None)
    cleanup = _STAGE_NOTICE_CLEANUPS.pop(stage_id, None)
    if cleanup is not None:
        listener = cleanup[0] if isinstance(cleanup, tuple) else cleanup
        try:
            listener.Revoke()
        except Exception:
            pass


def _ensure_stage_notice_registered(stage: Usd.Stage) -> int:
    """Ensure a weakref-backed ObjectsChanged epoch counter exists for `stage`."""
    stage_id = id(stage)
    if stage_id not in _STAGE_EPOCHS:
        _STAGE_EPOCHS[stage_id] = 0

        def _on_objects_changed(_notice, sender):
            if sender == stage:
                _STAGE_EPOCHS[stage_id] = _STAGE_EPOCHS.get(stage_id, 0) + 1
                for key in [k for k in _STAGE_METADATA_CACHE if k[0] == stage_id]:
                    _STAGE_METADATA_CACHE.pop(key, None)

        try:
            listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, _on_objects_changed, stage)
            fin = weakref.finalize(stage, _evict_stage_cache_entry, stage_id)
            _STAGE_NOTICE_CLEANUPS[stage_id] = (listener, fin)
        except Exception as exc:
            _LOGGER.debug("Could not register ObjectsChanged cache invalidator: %s", exc)
    return _STAGE_EPOCHS.get(stage_id, 0)


def _get_stage_metadata(
    stage: Optional[Usd.Stage],
    eval_version: Optional[int] = None,
    max_prims: int = MAX_METADATA_SCAN_PRIMS,
) -> Dict[str, Any]:
    """Return capped, cached types/collections/schemas/variants for `stage`."""
    if not stage:
        return {
            "types": list(_DEFAULT_TYPES),
            "kinds": list(_DEFAULT_KINDS),
            "collections": [],
            "schemas": list(_DEFAULT_SCHEMAS),
            "variants": [],
        }

    stage_id = id(stage)
    epoch = _ensure_stage_notice_registered(stage)
    cache_key = (stage_id, int(eval_version or 0), epoch)
    cached = _STAGE_METADATA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    types_list = list(_DEFAULT_TYPES)
    types_seen = set(types_list)
    kinds_list = list(_DEFAULT_KINDS)
    kinds_seen = set(kinds_list)
    collections: List[str] = []
    col_seen: Set[str] = set()
    schemas_list = list(_DEFAULT_SCHEMAS)
    schemas_seen = set(schemas_list)
    variants: List[str] = []
    variants_seen: Set[str] = set()

    try:
        pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
        for idx, prim in enumerate(Usd.PrimRange.Stage(stage, pred)):
            if idx >= max_prims:
                break
            if not prim.IsValid() or prim.IsPseudoRoot():
                continue
            tn = prim.GetTypeName()
            if tn and tn not in types_seen:
                types_seen.add(tn)
                types_list.append(tn)
            try:
                k = Usd.ModelAPI(prim).GetKind()
                if k and k not in kinds_seen:
                    kinds_seen.add(k)
                    kinds_list.append(k)
            except Exception:
                pass
            for schema in prim.GetAppliedSchemas():
                if schema.startswith("CollectionAPI:"):
                    cname = schema[len("CollectionAPI:"):]
                    if cname and cname not in col_seen:
                        col_seen.add(cname)
                        collections.append(cname)
                base = schema.split(":", 1)[0]
                if base and base not in schemas_seen:
                    schemas_seen.add(base)
                    schemas_list.append(base)
            if prim.HasVariantSets():
                vsets = prim.GetVariantSets()
                for vs_name in vsets.GetNames():
                    for v_name in vsets.GetVariantSet(vs_name).GetVariantNames():
                        key = f"{vs_name}={v_name}"
                        if key not in variants_seen:
                            variants_seen.add(key)
                            variants.append(key)
    except Exception as exc:
        _LOGGER.debug("Stage metadata scan failed cleanly: %s", exc)

    collections.sort()
    result = {
        "types": types_list,
        "kinds": kinds_list,
        "collections": collections,
        "schemas": schemas_list,
        "variants": variants,
    }
    if len(_STAGE_METADATA_CACHE) >= _MAX_CACHED_STAGES:
        oldest_key = next(iter(_STAGE_METADATA_CACHE))
        _STAGE_METADATA_CACHE.pop(oldest_key, None)
    _STAGE_METADATA_CACHE[cache_key] = result
    return result


# =====================================================================
# STAGE RESOLUTION & COMPLETION HELPERS
# =====================================================================

def resolve_stage_and_version(widget, node=None) -> Tuple[Optional[Usd.Stage], Optional[int]]:
    """Resolve the active USD Stage and evaluator version from window/viewport/node."""
    eval_ver: Optional[int] = None
    win = None
    if widget is not None:
        try:
            win = widget.window()
            ev = getattr(win, "evaluator", None)
            if ev is not None and hasattr(ev, "eval_version"):
                eval_ver = int(ev.eval_version)
        except Exception:
            win = None

    if node is not None and hasattr(node, "get_incoming_stage"):
        st = node.get_incoming_stage()
        if st is not None:
            return st, eval_ver
    if win is not None:
        try:
            if hasattr(win, "_get_current_inspection_stage"):
                st = win._get_current_inspection_stage()
                if st is not None:
                    return st, eval_ver
            if hasattr(win, "workspace"):
                for inst in win.workspace.get_instances_by_type("viewport"):
                    if inst.widget and getattr(inst.widget, "stage", None):
                        return inst.widget.stage, eval_ver
        except Exception:
            pass
    if node is not None:
        st = getattr(node, "_last_stage", None)
        if st is not None:
            return st, eval_ver
        if hasattr(node, "get_stage"):
            return node.get_stage(), eval_ver
    return None, eval_ver


def resolve_stage_for_widget(widget, node=None) -> Optional[Usd.Stage]:
    """Resolve the active USD Stage from the main window/viewport inspector or node cache."""
    stage, _ = resolve_stage_and_version(widget, node)
    return stage


def _split_prim_prefix(path_token: str) -> Tuple[str, str]:
    """Split a partial prim path token into `(parent_path, child_name_filter)`."""
    if not path_token or path_token == "/":
        return "/", ""
    parent_part, child_part = path_token.rsplit("/", 1)
    return (parent_part or "/"), child_part


def get_child_prim_completions(
    stage: Optional[Usd.Stage],
    token_before_cursor: str,
    limit: int = DEFAULT_COMPLETION_LIMIT,
) -> Optional[Tuple[int, List[Tuple[str, str, bool]], int]]:
    """
    Compute O(direct children) hierarchical prim path completions for `token_before_cursor`.

    Never calls `stage.TraverseAll()`. Only inspects the direct children of the resolved parent
    prefix via `GetFilteredChildren(...)`.

    Returns `(replace_len, [(insert_path, display_label, has_children), ...], overflow_count)`
    or `None` when `stage` is missing or no direct children match.
    """
    if not stage or not token_before_cursor or not token_before_cursor.startswith("/"):
        return None

    parent_path_str, child_filter = _split_prim_prefix(token_before_cursor)
    if parent_path_str == "/":
        parent_prim = stage.GetPseudoRoot()
    else:
        if not Sdf.Path.IsValidPathString(parent_path_str):
            return None
        parent_prim = stage.GetPrimAtPath(Sdf.Path(parent_path_str))

    if not parent_prim or not parent_prim.IsValid():
        return None

    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    filter_low = child_filter.lower()
    starts: List[Tuple[Usd.Prim, str]] = []
    contains: List[Tuple[Usd.Prim, str]] = []

    try:
        for child in parent_prim.GetFilteredChildren(pred):
            if not child or not child.IsValid() or child.IsPseudoRoot():
                continue
            cname = child.GetName()
            cpath = child.GetPath().pathString
            if not filter_low:
                starts.append((child, cpath))
            else:
                cname_low = cname.lower()
                if cname_low.startswith(filter_low):
                    starts.append((child, cpath))
                elif filter_low in cname_low:
                    contains.append((child, cpath))
    except Exception as exc:
        _LOGGER.debug("Direct child prim enumeration failed for %r: %s", parent_path_str, exc)
        return None

    starts.sort(key=lambda item: item[1].lower())
    contains.sort(key=lambda item: item[1].lower())
    ordered = starts + contains
    if not ordered:
        return None

    total = len(ordered)
    cap = max(1, int(limit))
    overflow = max(0, total - cap)
    items: List[Tuple[str, str, bool]] = []
    for child_prim, cpath in ordered[:cap]:
        has_children = False
        try:
            has_children = next(iter(child_prim.GetFilteredChildren(pred)), None) is not None
        except Exception:
            has_children = False
        display_lbl = f"{cpath}/" if has_children else cpath
        items.append((cpath, display_lbl, has_children))

    return len(token_before_cursor), items, overflow


def get_stage_prim_paths(
    stage: Optional[Usd.Stage],
    prefix: str = "/",
    limit: int = DEFAULT_COMPLETION_LIMIT,
) -> List[str]:
    """Return bounded hierarchical direct-child prim paths for `prefix` without TraverseAll."""
    res = get_child_prim_completions(stage, prefix or "/", limit=limit)
    if res is None:
        return []
    return [insert_path for insert_path, _, _ in res[1]]


def compute_token_replacement(text_before: str, token: str) -> Optional[Tuple[int, str]]:
    """Return `(replace_len, replacement_text)` for a selected `/prim`, `$VAR`, or `${VAR}` token."""
    if token.startswith("/"):
        match = re.search(r"(/[A-Za-z0-9_/\-]*)$", text_before)
        if match:
            return len(match.group(1)), token
        return None
    m_brace = re.search(r"(\$\{[A-Za-z0-9_]*)$", text_before)
    if m_brace:
        return len(m_brace.group(1)), f"${{{token}}}"
    match = re.search(r"(\$[A-Za-z0-9_]*)$", text_before)
    if match:
        return len(match.group(1)), f"${token}"
    return None


def _stage_collections(
    stage: Optional[Usd.Stage],
    prim: Optional[Usd.Prim] = None,
    eval_version: Optional[int] = None,
) -> List[str]:
    if not stage and not prim:
        return []
    if prim is not None:
        if not prim.IsValid() or prim.IsPseudoRoot():
            return []
        names: List[str] = []
        seen: Set[str] = set()
        for schema in prim.GetAppliedSchemas():
            if schema.startswith("CollectionAPI:"):
                cname = schema[len("CollectionAPI:"):]
                if cname and cname not in seen:
                    seen.add(cname)
                    names.append(cname)
        return sorted(names)
    return list(_get_stage_metadata(stage, eval_version=eval_version)["collections"])


def resolve_at_context_prim(
    stage: Optional[Usd.Stage],
    node: Optional["BaseNode"],
    text_before: str,
) -> Optional[Usd.Prim]:
    """Resolve a target prim for `@` property completions from text, node params, or stage."""
    if not stage:
        return None

    m_path = re.search(r"(/[A-Za-z0-9_/\-]+)\s+@[A-Za-z0-9_:]*$", text_before)
    if m_path and Sdf.Path.IsValidPathString(m_path.group(1)):
        p = stage.GetPrimAtPath(Sdf.Path(m_path.group(1)))
        if p and p.IsValid() and not p.IsPseudoRoot():
            return p

    if node is not None:
        for param_name in ("prim_path", "prim_pattern", "prim_paths", "target_prim", "destination_path"):
            if hasattr(node, "get_param_value"):
                try:
                    raw = node.get_param_value(param_name)
                except Exception:
                    raw = None
                if isinstance(raw, str) and raw.strip():
                    for tok in re.split(r"[\s,]+", raw.strip()):
                        if tok.startswith("/") and Sdf.Path.IsValidPathString(tok):
                            p = stage.GetPrimAtPath(Sdf.Path(tok))
                            if p and p.IsValid() and not p.IsPseudoRoot():
                                return p
                    try:
                        from usd_composer.core.prim_pattern import resolve_prim_patterns

                        matched = resolve_prim_patterns(stage, raw)
                        for p in matched:
                            if p and p.IsValid() and not p.IsPseudoRoot():
                                return p
                    except Exception:
                        pass

    try:
        dp = stage.GetDefaultPrim()
        if dp and dp.IsValid() and not dp.IsPseudoRoot():
            return dp
    except Exception:
        pass
    return None


def compute_at_completions(
    text_before: str,
    stage: Optional[Usd.Stage],
    node: Optional["BaseNode"] = None,
    limit: int = DEFAULT_COMPLETION_LIMIT,
) -> Optional[Tuple[int, List[Tuple[str, str]]]]:
    """Compute `@` token and context USD property completions up to `limit`."""
    m_at = re.search(r"(@[A-Za-z0-9_:]*)$", text_before)
    if not m_at:
        return None
    full_tok = m_at.group(1)
    pref = full_tok[1:].lower()

    items: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for ins, lbl in AT_TOKEN_CATALOG:
        if ins.lower().startswith(full_tok.lower()) or (pref and pref in ins.lower()):
            items.append((ins, lbl))
            seen.add(ins)

    ctx_prim = resolve_at_context_prim(stage, node, text_before)
    if ctx_prim is not None:
        try:
            prop_starts: List[str] = []
            prop_contains: List[str] = []
            for pname in ctx_prim.GetPropertyNames():
                p_low = pname.lower()
                if not pref or p_low.startswith(pref):
                    prop_starts.append(pname)
                elif pref in p_low:
                    prop_contains.append(pname)
            for pname in sorted(prop_starts) + sorted(prop_contains):
                tok = f"@{pname}"
                if tok in seen:
                    continue
                seen.add(tok)
                items.append((tok, f"{tok} — Property on {ctx_prim.GetPath().pathString}"))
                if len(items) >= limit:
                    break
        except Exception as exc:
            _LOGGER.debug("Property name lookup failed for @ completion: %s", exc)

    if not items:
        return None
    return len(full_tok), items[:limit]


def compute_pattern_completions(
    text_before: str,
    stage: Optional[Usd.Stage],
    eval_version: Optional[int] = None,
) -> Optional[Tuple[int, List[Tuple[str, str]]]]:
    """
    Returns (replace_len, [(insert_text, display_label), ...]) for the token before cursor,
    or None if no pattern completion applies.
    """
    if not text_before:
        return None

    # 1. Prim path followed by '.' (e.g. /collections. or /collections.collection:He)
    m_dot = re.search(r"(/[A-Za-z0-9_/\-]+)\.([A-Za-z0-9_:]*)$", text_before)
    if m_dot:
        prim_path, after_dot = m_dot.group(1), m_dot.group(2)
        prim = None
        if stage and Sdf.Path.IsValidPathString(prim_path):
            p = stage.GetPrimAtPath(Sdf.Path(prim_path))
            if p and p.IsValid():
                prim = p
        cols = _stage_collections(stage, prim=prim, eval_version=eval_version)
        if after_dot.startswith("collection:"):
            c_pref = after_dot[len("collection:"):].lower()
            items = [(c, c) for c in cols if c.lower().startswith(c_pref)]
            return (len(after_dot) - len("collection:"), items) if items else None
        all_opts: List[Tuple[str, str]] = [(".collection:", ".collection:<name>")]
        for c in cols:
            all_opts.append((f".collection:{c}", f".collection:{c}"))
        low = after_dot.lower()
        items = [(ins, lbl) for ins, lbl in all_opts if ins[1:].lower().startswith(low) or low in ins.lower()]
        return (len(after_dot) + 1, items) if items else None

    # 2. %kind:<prefix>
    m_kind = re.search(r"(%kind:)([A-Za-z0-9_]*)$", text_before)
    if m_kind:
        pref = m_kind.group(2).lower()
        kinds_list = (
            _get_stage_metadata(stage, eval_version=eval_version)["kinds"]
            if stage
            else _DEFAULT_KINDS
        )
        items = [(k, k) for k in kinds_list if k.lower().startswith(pref)]
        return (len(m_kind.group(2)), items) if items else None

    # 3. %type:<prefix>
    m_type = re.search(r"(%type:)([A-Za-z0-9_]*)$", text_before)
    if m_type:
        pref = m_type.group(2).lower()
        types_list = (
            _get_stage_metadata(stage, eval_version=eval_version)["types"]
            if stage
            else _DEFAULT_TYPES
        )
        items = [(t, t) for t in types_list if t.lower().startswith(pref)]
        return (len(m_type.group(2)), items) if items else None

    # 4. %purpose:<prefix>
    m_purp = re.search(r"(%purpose:)([A-Za-z0-9_]*)$", text_before)
    if m_purp:
        pref = m_purp.group(2).lower()
        items = [(p, p) for p in _DEFAULT_PURPOSES if p.startswith(pref)]
        return (len(m_purp.group(2)), items) if items else None

    # 5. %collection:<prefix>
    m_col = re.search(r"(%collection:)([A-Za-z0-9_]*)$", text_before)
    if m_col:
        pref = m_col.group(2).lower()
        cols = _stage_collections(stage, prim=None, eval_version=eval_version)
        items = [(c, c) for c in cols if c.lower().startswith(pref)]
        return (len(m_col.group(2)), items) if items else None

    # 6. %applies(<prefix>
    m_app = re.search(r"(%applies\()([A-Za-z0-9_]*)$", text_before)
    if m_app:
        pref = m_app.group(2).lower()
        schemas = (
            _get_stage_metadata(stage, eval_version=eval_version)["schemas"]
            if stage
            else _DEFAULT_SCHEMAS
        )
        items = [(f"{s})", s) for s in schemas if s.lower().startswith(pref)]
        return (len(m_app.group(2)), items) if items else None

    # 7. %variant(<prefix> -> suggest available variantSet=variant pairs from stage
    m_var = re.search(r"(%variant\()([^()]*)$", text_before)
    if m_var:
        pref = m_var.group(2).lower()
        raw_pairs = (
            _get_stage_metadata(stage, eval_version=eval_version)["variants"]
            if stage
            else []
        )
        pairs = [(f"{k})", k) for k in raw_pairs] or [("set=val)", "set=val  (variantSet=variantName)")]
        items = [(ins, lbl) for ins, lbl in pairs if pref in lbl.lower()]
        return (len(m_var.group(2)), items) if items else None

    # 8a. %descendants(/... | %ancestors(/... | %children(/... hierarchical browsing
    m_hier_slash = re.search(r"(%(?:descendants|ancestors|children)\()(/[A-Za-z0-9_/\-]*)$", text_before)
    if m_hier_slash:
        sub_path = m_hier_slash.group(2)
        child_res = get_child_prim_completions(stage, sub_path, limit=DEFAULT_COMPLETION_LIMIT)
        if child_res is not None:
            rep_len, child_items, _overflow = child_res
            items_hier = [(ins, lbl) for ins, lbl, _has_ch in child_items]
            return (rep_len, items_hier) if items_hier else None
        return None

    # 8b. %descendants( / %ancestors( / %children( without '/' yet -> O(direct root children)
    m_hier = re.search(r"(%(?:descendants|ancestors|children)\()([^()/]*)$", text_before)
    if m_hier:
        pref = m_hier.group(2).lower()
        items_hier: List[Tuple[str, str]] = []
        child_res = get_child_prim_completions(stage, "/", limit=DEFAULT_COMPLETION_LIMIT)
        if child_res is not None:
            for ins, lbl, has_ch in child_res[1]:
                if not pref or pref in ins.lower():
                    suffix = f"{ins}/" if has_ch else f"{ins})"
                    items_hier.append((suffix, f"{lbl}  (close with ')')"))
                    if len(items_hier) >= 30:
                        break
        if not items_hier and not pref:
            items_hier = [("/World)", "/World)  - enter prim pattern")]
        return (len(m_hier.group(2)), items_hier) if items_hier else None

    # 9. Bare % or %<prefix>
    m_pct = re.search(r"(%[A-Za-z0-9_]*)$", text_before)
    if m_pct:
        pref = m_pct.group(1).lower()
        items = [
            (ins, lbl)
            for ins, lbl in PERCENT_PATTERN_CATALOG
            if ins.lower().startswith(pref) or pref[1:] in ins.lower()
        ]
        return (len(m_pct.group(1)), items) if items else None

    return None


def is_heavy_metadata_query(text_before: str) -> bool:
    """Return True if `text_before` ends in a stage metadata pattern requiring capped scanning."""
    return bool(
        re.search(r"(?:%type:|%collection:|%kind:[A-Za-z0-9_]*|%variant\(|%applies\()[^)]*$", text_before)
    )


def has_cached_stage_metadata(stage: Optional[Usd.Stage], eval_version: Optional[int] = None) -> bool:
    """Return True if metadata for `(stage, eval_version)` is already cached."""
    if not stage:
        return True
    epoch = _STAGE_EPOCHS.get(id(stage))
    if epoch is None:
        return False
    return (id(stage), int(eval_version or 0), epoch) in _STAGE_METADATA_CACHE


def is_large_stage_quick_check(stage: Optional[Usd.Stage]) -> bool:
    """O(1)-bounded check whether `stage` is likely large enough to warrant typing debounce."""
    if not stage:
        return False
    try:
        pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
        root_children = 0
        for child in stage.GetPseudoRoot().GetFilteredChildren(pred):
            root_children += 1
            if root_children >= LARGE_STAGE_CHILD_THRESHOLD:
                return True
            gc_count = 0
            for _gc in child.GetFilteredChildren(pred):
                gc_count += 1
                if gc_count >= 16:
                    return True
    except Exception:
        return False
    return False


def populate_autocomplete_popup(
    popup,
    text_before: str,
    stage: Optional[Usd.Stage],
    *,
    allow_prim_paths: bool = True,
    allow_patterns: bool = True,
    node: Optional["BaseNode"] = None,
    eval_version: Optional[int] = None,
) -> bool:
    """Populate `popup` for $, ${}, @, % patterns, or hierarchical /prim paths."""
    m_var = re.search(r"(\$\{?[A-Za-z0-9_]*)$", text_before)
    if m_var and popup.filter_token(m_var.group(1)):
        return True

    if allow_patterns:
        at_res = compute_at_completions(text_before, stage, node=node, limit=DEFAULT_COMPLETION_LIMIT)
        if at_res is not None:
            rep_len, at_items = at_res
            if popup.filter_patterns(rep_len, at_items, max_items=DEFAULT_COMPLETION_LIMIT):
                return True

        # Skip /prim.collection: when prim paths are suppressed (e.g. file paths).
        is_dot_prim_pattern = bool(re.search(r"/[A-Za-z0-9_/\-]+\.[A-Za-z0-9_:]*$", text_before))
        if allow_prim_paths or not is_dot_prim_pattern:
            pat_res = compute_pattern_completions(text_before, stage, eval_version=eval_version)
            if pat_res is not None:
                rep_len, pat_items = pat_res
                if popup.filter_patterns(rep_len, pat_items, max_items=DEFAULT_COMPLETION_LIMIT):
                    return True

    if allow_prim_paths:
        m_path = re.search(r"(/[A-Za-z0-9_/\-]*)$", text_before)
        if m_path:
            comp = get_child_prim_completions(stage, m_path.group(1), limit=DEFAULT_COMPLETION_LIMIT)
            if comp is not None:
                rep_len, child_items, overflow = comp
                if popup.filter_child_prim_completions(m_path.group(1), rep_len, child_items, overflow=overflow):
                    return True

    return False


def handle_autocomplete_keypress(popup: Optional["ExpressionPopup"], event) -> bool:
    """Shared Up/Down/Enter/Tab/Escape/Right-drilldown handler for autocomplete popups."""
    if popup is None or not popup.isVisible():
        return False
    key = event.key()
    if key == Qt.Key_Down:
        popup.select_next()
        event.accept()
        return True
    if key == Qt.Key_Up:
        popup.select_prev()
        event.accept()
        return True
    if key == Qt.Key_Tab and bool(event.modifiers() & Qt.ShiftModifier):
        return False
    if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Tab):
        popup.confirm_current()
        event.accept()
        return True
    if key == Qt.Key_Right:
        if popup.drill_down_current():
            event.accept()
            return True
        return False
    if key == Qt.Key_Escape:
        popup.hide()
        event.accept()
        return True
    return False


# =====================================================================
# AUTOCOMPLETE POPUP WIDGET
# =====================================================================

class ExpressionItemDelegate(QStyledItemDelegate):
    """
    Renders list items matching Houdini's expression completion style:
    - Normal text in light grey #cccccc
    - Matching characters highlighted in orange #e57e25
    - Selected item outlined with an orange rectangle (border: 1px solid #e57e25)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.search_filter = ""

    def set_search_filter(self, filter_text: str):
        self.search_filter = filter_text.strip().lower()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)

        rect = option.rect
        is_selected = bool(option.state & QStyle.State_Selected)

        if is_selected:
            painter.fillRect(rect, QColor("#3a3a3a"))
            pen = QPen(QColor("#e57e25"), 1.0)
            painter.setPen(pen)
            border_rect = QRect(rect.x() + 1, rect.y() + 1, rect.width() - 2, rect.height() - 2)
            painter.drawRect(border_rect)
        elif option.state & QStyle.State_MouseOver:
            painter.fillRect(rect, QColor("#383838"))

        text = index.data(Qt.DisplayRole) or ""
        is_info_row = not bool(index.flags() & Qt.ItemIsSelectable)
        font = option.font
        font.setFamily("Segoe UI")
        font.setPointSize(9)
        if is_info_row:
            font.setItalic(True)
        painter.setFont(font)
        fm = QFontMetrics(font)

        x = rect.x() + 8
        y = rect.y() + int((rect.height() + fm.ascent() - fm.descent()) / 2)

        if is_info_row:
            painter.setPen(QColor("#8c8c8c"))
            painter.drawText(x, y, text)
            painter.restore()
            return

        match_indices: Set[int] = set()
        if self.search_filter:
            sub = self.search_filter
            text_lower = text.lower()
            pos = text_lower.find(sub)
            if pos != -1:
                match_indices.update(range(pos, pos + len(sub)))
            else:
                cur_pos = 0
                for char in sub:
                    idx = text_lower.find(char, cur_pos)
                    if idx != -1:
                        match_indices.add(idx)
                        cur_pos = idx + 1

        for i, char in enumerate(text):
            char_w = fm.horizontalAdvance(char)
            if i in match_indices:
                painter.setPen(QColor("#e57e25"))
            else:
                painter.setPen(QColor("#cccccc"))
            painter.drawText(x, y, char)
            x += char_w

        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(220, 20)


class ExpressionPopup(QListWidget):
    """
    Floating autocomplete popup matching Houdini Solaris:
    - Dark #323232 background with 1px #555555 border
    - Compact 20px rows
    - No horizontal scrollbar
    - Resize grip stripes in bottom-right corner
    """

    expression_selected = Signal(str)
    pattern_selected = Signal(str, int)

    _ROLE_TOKEN = Qt.UserRole
    _ROLE_REPLACE_LEN = Qt.UserRole + 1
    _ROLE_HAS_CHILDREN = Qt.UserRole + 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.viewport().setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._app_filter_installed = False

        self.setStyleSheet("""
            QListWidget {
                background-color: #323232;
                color: #cccccc;
                border: 1px solid #555555;
                outline: none;
                padding: 1px;
            }
            QScrollBar:vertical {
                width: 12px;
                background: #282828;
                border: none;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #4a4a4a;
                min-height: 20px;
                border: 1px solid #333333;
            }
            QScrollBar::handle:vertical:hover {
                background: #5a5a5a;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
                background: none;
            }
        """)

        self.delegate = ExpressionItemDelegate(self)
        self.setItemDelegate(self.delegate)
        self.itemClicked.connect(self._on_item_clicked)

        self._all_tokens: List[str] = [
            tok.lstrip("$") for tok, _ in ExpressionEngine.get_registered_variables()
        ]

    def show_near_rect(self, host_widget, anchor_global: Optional[QPoint] = None) -> None:
        """Position the popup near `host_widget`, clamped inside the active screen bounds."""
        if anchor_global is None:
            anchor_global = host_widget.mapToGlobal(QPoint(0, host_widget.height()))
        screen = QGuiApplication.screenAt(anchor_global) or QApplication.primaryScreen()
        pos = QPoint(anchor_global)
        if screen is not None:
            avail = screen.availableGeometry()
            if pos.x() + self.width() > avail.right() + 1:
                pos.setX(max(avail.left(), avail.right() - self.width() + 1))
            if pos.x() < avail.left():
                pos.setX(avail.left())
            if pos.y() + self.height() > avail.bottom() + 1:
                above_y = host_widget.mapToGlobal(QPoint(0, 0)).y() - self.height()
                if above_y >= avail.top():
                    pos.setY(above_y)
                else:
                    pos.setY(max(avail.top(), avail.bottom() - self.height() + 1))
            if pos.y() < avail.top():
                pos.setY(avail.top())
        self.move(pos)
        self.show()

    def is_pointer_inside(self) -> bool:
        """Return True if the global pointer currently hovers this visible popup."""
        if not self.isVisible():
            return False
        return self.rect().contains(self.mapFromGlobal(QCursor.pos()))

    def _host_contains_global(self, global_pos: QPoint) -> bool:
        parent = self.parentWidget()
        if parent is None:
            return False
        return parent.rect().contains(parent.mapFromGlobal(global_pos))

    def showEvent(self, event):
        super().showEvent(event)
        app = QApplication.instance()
        if app is not None and not self._app_filter_installed:
            app.installEventFilter(self)
            self._app_filter_installed = True

    def hideEvent(self, event):
        app = QApplication.instance()
        if app is not None and self._app_filter_installed:
            try:
                app.removeEventFilter(self)
            except Exception:
                pass
            self._app_filter_installed = False
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        etype = event.type()
        if etype in (QEvent.WindowDeactivate, QEvent.ApplicationDeactivate):
            self.hide()
        elif etype == QEvent.MouseButtonPress and self.isVisible():
            try:
                gpos = event.globalPosition().toPoint()
            except Exception:
                gpos = QCursor.pos()
            local_in_popup = self.rect().contains(self.mapFromGlobal(gpos))
            if not local_in_popup and not self._host_contains_global(gpos):
                self.hide()
        return super().eventFilter(watched, event)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(QPen(QColor("#4f4f4f"), 1.0))
        w = self.viewport().width()
        h = self.viewport().height()
        for offset in (4, 7, 10):
            painter.drawLine(w - offset, h - 1, w - 1, h - offset)

    def _emit_item(self, item: QListWidgetItem, token_override: Optional[str] = None) -> None:
        if item is None or not (item.flags() & Qt.ItemIsSelectable):
            return
        token = token_override if token_override is not None else item.data(self._ROLE_TOKEN)
        if token is None:
            return
        rep_len = item.data(self._ROLE_REPLACE_LEN)
        self.hide()
        if rep_len is not None:
            self.pattern_selected.emit(str(token), int(rep_len))
        else:
            self.expression_selected.emit(str(token))

    def _on_item_clicked(self, item: QListWidgetItem):
        self._emit_item(item)

    def _add_overflow_row(self, overflow: int) -> None:
        if overflow <= 0:
            return
        info = QListWidgetItem(f"... (+{overflow} more — type to narrow)")
        info.setFlags(Qt.ItemIsEnabled)
        self.addItem(info)

    def _select_first_selectable(self) -> None:
        for row in range(self.count()):
            it = self.item(row)
            if it is not None and (it.flags() & Qt.ItemIsSelectable):
                self.setCurrentRow(row)
                return

    def filter_patterns(
        self,
        replace_len: int,
        items: List[tuple],
        max_items: int = DEFAULT_COMPLETION_LIMIT,
    ) -> bool:
        self.delegate.set_search_filter("")
        self.clear()
        if not items:
            self.hide()
            return False
        cap = max(1, int(max_items))
        shown = items[:cap]
        for insert_text, display_label in shown:
            item = QListWidgetItem(str(display_label))
            item.setData(self._ROLE_TOKEN, str(insert_text))
            item.setData(self._ROLE_REPLACE_LEN, int(replace_len))
            self.addItem(item)
        overflow = max(0, len(items) - cap)
        self._add_overflow_row(overflow)
        self._select_first_selectable()
        visible_rows = min(self.count(), 8)
        self.setFixedSize(330, visible_rows * 20 + 4)
        return True

    def filter_token(self, prefix: str) -> bool:
        clean = prefix.lstrip("${").lower()
        self.delegate.set_search_filter(clean)

        self.clear()
        if not clean:
            matches = list(self._all_tokens)
        else:
            starts = [t for t in self._all_tokens if t.lower().startswith(clean)]
            contains = [t for t in self._all_tokens if clean in t.lower() and t not in starts]

            def is_subseq(sub: str, text: str) -> bool:
                sub_i = 0
                for c in text:
                    if c == sub[sub_i]:
                        sub_i += 1
                        if sub_i == len(sub):
                            return True
                return False

            subseq = [
                t for t in self._all_tokens
                if is_subseq(clean, t.lower()) and t not in starts and t not in contains
            ]
            matches = starts + contains + subseq

        if not matches:
            self.hide()
            return False

        for token in matches:
            item = QListWidgetItem(token)
            item.setData(self._ROLE_TOKEN, token)
            self.addItem(item)

        self._select_first_selectable()

        visible_rows = min(len(matches), 8)
        self.setFixedSize(220, visible_rows * 20 + 4)
        return True

    def filter_child_prim_completions(
        self,
        prefix: str,
        replace_len: int,
        child_items: List[Tuple[str, str, bool]],
        overflow: int = 0,
    ) -> bool:
        """Populate hierarchical direct-child prim items with optional overflow notice row."""
        clean = prefix.lower()
        self.delegate.set_search_filter(clean)
        self.clear()
        if not child_items:
            self.hide()
            return False

        for insert_path, display_label, has_children in child_items:
            item = QListWidgetItem(display_label)
            item.setData(self._ROLE_TOKEN, insert_path)
            item.setData(self._ROLE_REPLACE_LEN, int(replace_len))
            item.setData(self._ROLE_HAS_CHILDREN, bool(has_children))
            self.addItem(item)

        self._add_overflow_row(overflow)
        self._select_first_selectable()
        visible_rows = min(self.count(), 8)
        self.setFixedSize(310, visible_rows * 20 + 4)
        return True

    def filter_prim_paths(
        self,
        prefix: str,
        paths: List[str],
        limit: int = DEFAULT_COMPLETION_LIMIT,
        overflow: int = 0,
    ) -> bool:
        clean = prefix.lower()
        self.delegate.set_search_filter(clean)
        self.clear()

        if not paths:
            self.hide()
            return False

        starts = [p for p in paths if p.lower().startswith(clean)]
        contains = [p for p in paths if clean in p.lower() and p not in starts]
        matches = starts + contains
        if not matches and prefix == "/":
            matches = list(paths)

        if not matches:
            self.hide()
            return False

        cap = max(1, int(limit))
        extra = overflow + max(0, len(matches) - cap)
        for path in matches[:cap]:
            item = QListWidgetItem(path)
            item.setData(self._ROLE_TOKEN, path)
            self.addItem(item)

        self._add_overflow_row(extra)
        self._select_first_selectable()
        visible_rows = min(self.count(), 8)
        self.setFixedSize(280, visible_rows * 20 + 4)
        return True

    def select_next(self):
        cur = self.currentRow()
        for row in range(cur + 1, self.count()):
            it = self.item(row)
            if it is not None and (it.flags() & Qt.ItemIsSelectable):
                self.setCurrentRow(row)
                return

    def select_prev(self):
        cur = self.currentRow()
        for row in range(cur - 1, -1, -1):
            it = self.item(row)
            if it is not None and (it.flags() & Qt.ItemIsSelectable):
                self.setCurrentRow(row)
                return

    def drill_down_current(self) -> bool:
        """If the selected prim has children, insert `<path>/` and chain child completions."""
        cur_item = self.currentItem()
        if cur_item is None or not (cur_item.flags() & Qt.ItemIsSelectable):
            return False
        if not cur_item.data(self._ROLE_HAS_CHILDREN):
            return False
        token = cur_item.data(self._ROLE_TOKEN)
        if not token:
            return False
        self._emit_item(cur_item, token_override=f"{str(token).rstrip('/')}/")
        return True

    def confirm_current(self):
        cur_item = self.currentItem()
        if cur_item:
            self._emit_item(cur_item)


# =====================================================================
# SINGLE-LINE EXPRESSION INPUT WIDGET
# =====================================================================

class ExpressionLineEdit(QLineEdit):
    """
    QLineEdit with Houdini-style expression autocomplete and resolved view toggle.
    """

    expressionChanged = Signal(object)

    STYLE_RAW = """
        QLineEdit {
            background-color: #1a1a1a;
            color: #e0e0e0;
            border: 1px solid #333333;
            border-radius: 2px;
            min-height: 16px;
            max-height: 16px;
            padding: 1px 5px;
            font-size: 8pt;
            font-style: normal;
        }
        QLineEdit:focus {
            border: 1px solid #e57e25;
            background-color: #161616;
        }
    """

    STYLE_RESOLVED = """
        QLineEdit {
            background-color: #141b22;
            color: #7ec7f8;
            border: 1px solid #1f3a52;
            border-radius: 2px;
            min-height: 16px;
            max-height: 16px;
            padding: 1px 5px;
            font-size: 8pt;
            font-style: italic;
        }
        QLineEdit:focus {
            border: 1px solid #e57e25;
            background-color: #161616;
            color: #e0e0e0;
            font-style: normal;
        }
    """

    def __init__(
        self,
        default_val="",
        node: Optional["BaseNode"] = None,
        param: Optional["Parameter"] = None,
        is_numeric: bool = False,
        allow_prim_paths: bool = True,
        allow_patterns: bool = True,
        parent=None,
    ):
        super().__init__(str(default_val if default_val is not None else ""), parent)
        self.node = node
        self.param = param
        self.is_numeric = is_numeric
        self.allow_prim_paths = bool(allow_prim_paths)
        self.allow_patterns = bool(allow_patterns)

        self._raw_value = str(default_val if default_val is not None else "")
        self._is_resolved_view = False
        self._checked_in_text_edited = False

        self.setStyleSheet(self.STYLE_RAW)
        self._popup: Optional[ExpressionPopup] = None
        self._ac_debounce_timer = QTimer(self)
        self._ac_debounce_timer.setSingleShot(True)
        self._ac_debounce_timer.setInterval(HEAVY_AUTOCOMPLETE_DEBOUNCE_MS)
        self._ac_debounce_timer.timeout.connect(self._perform_autocomplete)
        self.textEdited.connect(self._on_text_edited)

    @property
    def popup(self) -> ExpressionPopup:
        if self._popup is None:
            self._popup = ExpressionPopup(self)
            self._popup.expression_selected.connect(self._insert_completion)
            self._popup.pattern_selected.connect(self._insert_pattern_completion)
        return self._popup

    def set_node_context(self, node: Optional["BaseNode"], param: Optional["Parameter"]):
        self.node = node
        self.param = param

    def get_raw_value(self) -> str:
        return self._raw_value

    def set_raw_value(self, val: Any):
        self._raw_value = str(val if val is not None else "")
        if not self._is_resolved_view:
            self.blockSignals(True)
            self.setText(self._raw_value)
            self.blockSignals(False)
        else:
            self._update_resolved_display()

    def set_value(self, val: Any):
        self.set_raw_value(val)

    def is_resolved_view(self) -> bool:
        return self._is_resolved_view

    def toggle_resolved_view(self):
        self.set_resolved_view(not self._is_resolved_view)

    def set_resolved_view(self, resolved: bool):
        self._is_resolved_view = resolved
        if self._is_resolved_view:
            self._update_resolved_display()
            self.setStyleSheet(self.STYLE_RESOLVED)
            self.setReadOnly(True)
        else:
            self.blockSignals(True)
            self.setText(self._raw_value)
            self.blockSignals(False)
            self.setStyleSheet(self.STYLE_RAW)
            self.setReadOnly(False)

    def _update_resolved_display(self):
        graph = getattr(self.node, "graph", None) if self.node else None
        resolved = ExpressionEngine.resolve(self._raw_value, self.node, graph)
        self.blockSignals(True)
        self.setText(resolved)
        self.blockSignals(False)

    def mousePressEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        super().mousePressEvent(event)

    def focusInEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        if hasattr(self, "_ac_debounce_timer") and self._ac_debounce_timer.isActive():
            self._ac_debounce_timer.stop()
        super().focusOutEvent(event)
        if self._popup and self._popup.isVisible():
            if not self._popup.is_pointer_inside():
                self._popup.hide()

    def hideEvent(self, event):
        if hasattr(self, "_ac_debounce_timer") and self._ac_debounce_timer.isActive():
            self._ac_debounce_timer.stop()
        if self._popup and self._popup.isVisible():
            self._popup.hide()
        super().hideEvent(event)

    def dropEvent(self, event):
        if self._is_resolved_view:
            self.set_resolved_view(False)
        if event.mimeData() and event.mimeData().hasText():
            new_text = event.mimeData().text().strip()
            self.setText(new_text)
            self._raw_value = new_text
            self.expressionChanged.emit(self._raw_value)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
            self._raw_value = self.text()
            self.expressionChanged.emit(self._raw_value)

    def _get_stage(self):
        return resolve_stage_for_widget(self, self.node)

    def _on_text_edited(self, text: str):
        self._raw_value = text
        self._checked_in_text_edited = True
        self._check_autocomplete(allow_debounce=True)

    def _perform_autocomplete(self):
        cursor_pos = self.cursorPosition()
        text_before = self.text()[:cursor_pos]
        stage, eval_ver = resolve_stage_and_version(self, self.node)
        if populate_autocomplete_popup(
            self.popup,
            text_before,
            stage,
            allow_prim_paths=self.allow_prim_paths,
            allow_patterns=self.allow_patterns,
            node=self.node,
            eval_version=eval_ver,
        ):
            self.popup.show_near_rect(self)
            return
        if self._popup and self._popup.isVisible():
            self._popup.hide()

    def _check_autocomplete(self, allow_debounce: bool = False):
        cursor_pos = self.cursorPosition()
        text_before = self.text()[:cursor_pos]
        if allow_debounce and is_heavy_metadata_query(text_before):
            stage, eval_ver = resolve_stage_and_version(self, self.node)
            if not has_cached_stage_metadata(stage, eval_ver) and is_large_stage_quick_check(stage):
                self._ac_debounce_timer.start()
                return
        if self._ac_debounce_timer.isActive():
            self._ac_debounce_timer.stop()
        self._perform_autocomplete()

    def _insert_pattern_completion(self, insert_text: str, replace_len: int):
        cursor_pos = self.cursorPosition()
        text = self.text()
        start_idx = max(0, cursor_pos - replace_len)
        new_text = text[:start_idx] + insert_text + text[cursor_pos:]
        self._raw_value = new_text
        self.setText(new_text)
        self.setCursorPosition(start_idx + len(insert_text))
        self.expressionChanged.emit(new_text)
        if insert_text.endswith((":", "(", "/")):
            self._check_autocomplete(allow_debounce=False)

    def _insert_completion(self, token: str):
        cursor_pos = self.cursorPosition()
        text = self.text()
        rep = compute_token_replacement(text[:cursor_pos], token)
        if rep is None:
            return
        rep_len, insert_text = rep
        start_idx = max(0, cursor_pos - rep_len)
        new_text = text[:start_idx] + insert_text + text[cursor_pos:]
        self._raw_value = new_text
        self.setText(new_text)
        self.setCursorPosition(start_idx + len(insert_text))
        self.expressionChanged.emit(new_text)

    def event(self, event):
        if (
            event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Tab
            and not (event.modifiers() & Qt.ShiftModifier)
            and self._popup is not None
            and self._popup.isVisible()
        ):
            if handle_autocomplete_keypress(self._popup, event):
                return True
        return super().event(event)

    def keyPressEvent(self, event):
        if handle_autocomplete_keypress(self._popup, event):
            return
        self._checked_in_text_edited = False
        super().keyPressEvent(event)
        if not self._checked_in_text_edited and self._popup is not None and self._popup.isVisible():
            self._check_autocomplete(allow_debounce=False)
