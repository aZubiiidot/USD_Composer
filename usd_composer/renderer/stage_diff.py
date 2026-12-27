"""Strict non-light equivalence checker for Light-Only stage updates (zero false positives)."""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

_LOGGER = logging.getLogger(__name__)

_SHELL_META_KEYS = (
    "references",
    "payload",
    "inheritPaths",
    "specializes",
    "variantSetNames",
    "variantSelection",
    "apiSchemas",
    "active",
    "instanceable",
    "hidden",
    "relocates",
    "kind",
)


def _is_light_prim(prim: Optional[Usd.Prim]) -> bool:
    if prim is None or not prim.IsValid():
        return False
    return bool(
        prim.IsA(UsdLux.DomeLight)
        or prim.IsA(UsdLux.PortalLight)
        or prim.HasAPI(UsdLux.LightAPI)
    )


def _subtree_contains_only_lights(prim: Optional[Usd.Prim]) -> bool:
    """Returns True iff every active/authored descendant under prim (including prim itself) is a light or empty Scope/Xform."""
    if prim is None or not prim.IsValid():
        return True
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if _is_light_prim(p):
            # Even under a light prim, verify no nested geometry/shader/camera snuck in
            for desc in Usd.PrimRange(p, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
                if desc == p:
                    continue
                if not (_is_light_prim(desc) or desc.GetTypeName() in ("", "Scope", "Xform")):
                    return False
            continue
        tname = p.GetTypeName()
        if tname not in ("", "Scope", "Xform"):
            return False
        if p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.Camera) or p.IsA(UsdShade.Material) or p.IsA(UsdShade.Shader):
            return False
        if p.HasAPI(UsdShade.MaterialBindingAPI) or p.HasAPI(UsdGeom.ModelAPI):
            return False
    return True


def _is_empty_container_spec(spec: Optional[Sdf.PrimSpec]) -> bool:
    """True if spec only declares hierarchy (Def/Over Scope/Xform) without attributes, variants, or arcs."""
    if spec is None:
        return True
    if spec.typeName not in ("", "Xform", "Scope"):
        return False
    if len(spec.properties) > 0:
        return False
    for mk in _SHELL_META_KEYS:
        if spec.HasInfo(mk):
            return False
    return True


def _composed_nonlight_shell_equal(
    prev_prim: Optional[Usd.Prim],
    new_prim: Optional[Usd.Prim],
    tc: Usd.TimeCode,
) -> bool:
    """Verifies composed transform, visibility, purpose, active, typeName, kind, and material binding match."""
    if prev_prim is None or not prev_prim.IsValid() or new_prim is None or not new_prim.IsValid():
        return False
    if prev_prim.IsActive() != new_prim.IsActive():
        return False
    if prev_prim.GetTypeName() != new_prim.GetTypeName():
        return False
    if prev_prim.IsInstanceable() != new_prim.IsInstanceable():
        return False
    try:
        if Usd.ModelAPI(prev_prim).GetKind() != Usd.ModelAPI(new_prim).GetKind():
            return False
    except Exception:
        return False
    if prev_prim.IsA(UsdGeom.Imageable) or new_prim.IsA(UsdGeom.Imageable):
        try:
            ip = UsdGeom.Imageable(prev_prim)
            in_p = UsdGeom.Imageable(new_prim)
            if ip.ComputeVisibility(tc) != in_p.ComputeVisibility(tc):
                return False
            if ip.ComputePurpose() != in_p.ComputePurpose():
                return False
            xf_p = ip.ComputeLocalToWorldTransform(tc)
            xf_n = in_p.ComputeLocalToWorldTransform(tc)
            if xf_p != xf_n:
                return False
        except Exception:
            return False
    try:
        mp, _ = UsdShade.MaterialBindingAPI(prev_prim).ComputeBoundMaterial()
        mn, _ = UsdShade.MaterialBindingAPI(new_prim).ComputeBoundMaterial()
        mp_str = mp.GetPath().pathString if (mp and mp.GetPrim().IsValid()) else ""
        mn_str = mn.GetPath().pathString if (mn and mn.GetPrim().IsValid()) else ""
        if mp_str != mn_str:
            return False
    except Exception:
        return False
    return True


def _prop_specs_equal(p1: Sdf.PropertySpec, p2: Sdf.PropertySpec) -> bool:
    if type(p1) is not type(p2):
        return False
    if p1.typeName != p2.typeName or p1.variability != p2.variability:
        return False
    if isinstance(p1, Sdf.AttributeSpec):
        if p1.HasDefaultValue() != p2.HasDefaultValue():
            return False
        if p1.HasDefaultValue() and p1.default != p2.default:
            return False
        if p1.HasConnectionPaths() != p2.HasConnectionPaths():
            return False
        if p1.HasConnectionPaths() and list(p1.connectionPathList.GetAddedOrExplicitItems()) != list(p2.connectionPathList.GetAddedOrExplicitItems()):
            return False
        if p1.layer.ListTimeSamplesForPath(p1.path) != p2.layer.ListTimeSamplesForPath(p2.path):
            return False
        for t in p1.layer.ListTimeSamplesForPath(p1.path):
            if p1.layer.QueryTimeSample(p1.path, t) != p2.layer.QueryTimeSample(p2.path, t):
                return False
        for mk in ("colorSpace", "interpolation", "hidden", "customData"):
            if p1.HasInfo(mk) != p2.HasInfo(mk):
                return False
            if p1.HasInfo(mk) and p1.GetInfo(mk) != p2.GetInfo(mk):
                return False
    elif isinstance(p1, Sdf.RelationshipSpec):
        if list(p1.targetPathList.GetAddedOrExplicitItems()) != list(p2.targetPathList.GetAddedOrExplicitItems()):
            return False
    return True


def _nonchildren_spec_equal(ps1: Optional[Sdf.PrimSpec], ps2: Optional[Sdf.PrimSpec]) -> bool:
    if ps1 is None or ps2 is None:
        return ps1 is ps2
    if ps1.specifier != ps2.specifier or ps1.typeName != ps2.typeName:
        return False
    for mk in _SHELL_META_KEYS:
        if ps1.HasInfo(mk) != ps2.HasInfo(mk):
            return False
        if ps1.HasInfo(mk) and ps1.GetInfo(mk) != ps2.GetInfo(mk):
            return False
    props1 = ps1.properties
    props2 = ps2.properties
    if props1.keys() != props2.keys():
        return False
    for pname in props1.keys():
        if not _prop_specs_equal(props1[pname], props2[pname]):
            return False
    return True


def _diff_prim_specs(
    ps1: Optional[Sdf.PrimSpec],
    ps2: Optional[Sdf.PrimSpec],
    prev_stage: Usd.Stage,
    new_stage: Usd.Stage,
    tc: Usd.TimeCode,
) -> bool:
    """Recursively verifies that ps1 and ps2 differ ONLY on pure UsdLux light prims / pure light containers."""
    if ps1 is not None and ps2 is not None and ps1.path != Sdf.Path.absoluteRootPath:
        # Both exist in layers; fast check if identical non-children + check children recursively
        if not _nonchildren_spec_equal(ps1, ps2):
            p_prev = prev_stage.GetPrimAtPath(ps1.path)
            p_new = new_stage.GetPrimAtPath(ps2.path)
            if _is_light_prim(p_new) and _subtree_contains_only_lights(p_new) and (not p_prev.IsValid() or _subtree_contains_only_lights(p_prev)):
                return True
            if _is_empty_container_spec(ps1) and _is_empty_container_spec(ps2) and _composed_nonlight_shell_equal(p_prev, p_new, tc):
                pass
            else:
                return False
    elif ps1 is not ps2:
        # One side missing a spec at this path
        path = ps1.path if ps1 is not None else ps2.path
        if path != Sdf.Path.absoluteRootPath:
            p_prev = prev_stage.GetPrimAtPath(path)
            p_new = new_stage.GetPrimAtPath(path)
            # Case 1: pure light prim added/removed/overridden
            if _subtree_contains_only_lights(p_prev) and _subtree_contains_only_lights(p_new):
                if _is_light_prim(p_prev) or _is_light_prim(p_new):
                    return True
                # Both could be pure light-only containers (e.g. /World/lights)
                if (p_prev.IsValid() and _subtree_contains_only_lights(p_prev)) or (p_new.IsValid() and _subtree_contains_only_lights(p_new)):
                    return True
            # Case 2: existing structural parent (/World) got defined as an empty shell for child /World/lights
            only_spec = ps1 if ps1 is not None else ps2
            if not _is_empty_container_spec(only_spec):
                return False
            if not _composed_nonlight_shell_equal(p_prev, p_new, tc):
                return False

    c1 = ps1.nameChildren if ps1 is not None else {}
    c2 = ps2.nameChildren if ps2 is not None else {}
    all_names = set(c1.keys()) | set(c2.keys())
    for name in all_names:
        ch1 = c1.get(name)
        ch2 = c2.get(name)
        if not _diff_prim_specs(ch1, ch2, prev_stage, new_stage, tc):
            return False
    return True


def _match_layer_stacks(
    prev_stage: Usd.Stage,
    new_stage: Usd.Stage,
) -> Optional[Tuple[Optional[Sdf.Layer], Optional[Sdf.Layer], bool]]:
    """Matches stage layer stacks, returning (prev_changed_layer, new_changed_layer, check_root) or None if incompatible."""
    prev_stack = list(prev_stage.GetLayerStack(includeSessionLayers=False))
    new_stack = list(new_stage.GetLayerStack(includeSessionLayers=False))
    if not prev_stack or not new_stack:
        return None

    prev_sess = prev_stage.GetSessionLayer()
    new_sess = new_stage.GetSessionLayer()
    if prev_sess is not new_sess:
        if not prev_sess.empty or not new_sess.empty:
            return None

    prev_root = prev_stack[0]
    new_root = new_stack[0]
    prev_tail = prev_stack[1:]
    new_tail = new_stack[1:]

    # Root sublayer offsets check for shared tail
    if len(prev_tail) == len(new_tail):
        if len(prev_tail) == 0:
            # Single-layer stage (no sublayers): compare root layers directly
            return prev_root, new_root, False
        if prev_tail[1:] != new_tail[1:]:
            return None
        # Also verify root layer offsets didn't change
        if list(prev_root.subLayerOffsets)[1:] != list(new_root.subLayerOffsets)[1:]:
            return None
        return prev_tail[0], new_tail[0], True

    # Handle case where first LOP active layer was prepended (Sublayer -> DomeLight)
    if len(new_tail) == len(prev_tail) + 1:
        if new_tail[1:] == prev_tail and list(new_root.subLayerOffsets)[1:] == list(prev_root.subLayerOffsets):
            return None, new_tail[0], True
        return None

    # Handle case where a top light LOP layer was bypassed/removed
    if len(prev_tail) == len(new_tail) + 1:
        if prev_tail[1:] == new_tail and list(prev_root.subLayerOffsets)[1:] == list(new_root.subLayerOffsets):
            return prev_tail[0], None, True
        return None

    return None


def _collect_spec_diff_paths(
    ps1: Optional[Sdf.PrimSpec],
    ps2: Optional[Sdf.PrimSpec],
    prev_stage: Usd.Stage,
    new_stage: Usd.Stage,
    removed: set,
    added: set,
    refresh: set,
) -> None:
    if ps1 is not None and ps2 is not None and ps1.path != Sdf.Path.absoluteRootPath:
        if not _nonchildren_spec_equal(ps1, ps2):
            p_prev = prev_stage.GetPrimAtPath(ps1.path)
            p_new = new_stage.GetPrimAtPath(ps2.path)
            p_str = ps1.path.pathString
            if _is_light_prim(p_new) and _subtree_contains_only_lights(p_new) and (not p_prev.IsValid() or _subtree_contains_only_lights(p_prev)):
                removed.add(p_str)
                added.add(p_str)
                return
            refresh.add(p_str)
    elif ps1 is not ps2:
        path = ps1.path if ps1 is not None else ps2.path
        if path != Sdf.Path.absoluteRootPath:
            p_str = path.pathString
            p_prev = prev_stage.GetPrimAtPath(path)
            p_new = new_stage.GetPrimAtPath(path)
            if _subtree_contains_only_lights(p_prev) and _subtree_contains_only_lights(p_new):
                if ps1 is not None:
                    removed.add(p_str)
                if ps2 is not None and p_new.IsValid():
                    added.add(p_str)
                return
            refresh.add(p_str)

    c1 = ps1.nameChildren if ps1 is not None else {}
    c2 = ps2.nameChildren if ps2 is not None else {}
    for name in set(c1.keys()) | set(c2.keys()):
        _collect_spec_diff_paths(
            c1.get(name),
            c2.get(name),
            prev_stage,
            new_stage,
            removed,
            added,
            refresh,
        )


def collect_light_diff_paths(
    prev_stage: Optional[Usd.Stage],
    new_stage: Optional[Usd.Stage],
    time_code: float = 0.0,
    last_time_code: float = 0.0,
) -> Optional[Tuple[set, set, set]]:
    """Returns (removed_paths, added_paths, refresh_paths) if prev_stage -> new_stage differs only in lights."""
    if not stages_differ_only_in_lights(prev_stage, new_stage, time_code, last_time_code):
        return None
    matched = _match_layer_stacks(prev_stage, new_stage)
    if matched is None:
        return None
    prev_act, new_act, check_root = matched
    removed: set = set()
    added: set = set()
    refresh: set = set()
    try:
        if check_root:
            pr = prev_stage.GetRootLayer().pseudoRoot
            nr = new_stage.GetRootLayer().pseudoRoot
            if pr.nameChildren or nr.nameChildren:
                _collect_spec_diff_paths(pr, nr, prev_stage, new_stage, removed, added, refresh)
        p_ps = prev_act.pseudoRoot if prev_act is not None else None
        n_ps = new_act.pseudoRoot if new_act is not None else None
        _collect_spec_diff_paths(p_ps, n_ps, prev_stage, new_stage, removed, added, refresh)
        return removed, added, refresh
    except Exception as _exc:
        _LOGGER.debug("collect_light_diff_paths failed: %s", _exc)
        return None


def stages_differ_only_in_lights(
    prev_stage: Optional[Usd.Stage],
    new_stage: Optional[Usd.Stage],
    time_code: float = 0.0,
    last_time_code: float = 0.0,
) -> bool:
    """Strict checker returning True ONLY when prev_stage and new_stage are equivalent for all non-light geometry, materials, xforms, visibility, and metadata."""
    if prev_stage is None or new_stage is None:
        return False
    if prev_stage is new_stage:
        return False
    if abs(float(time_code) - float(last_time_code)) > 1e-6:
        return False
    try:
        if UsdGeom.GetStageUpAxis(prev_stage) != UsdGeom.GetStageUpAxis(new_stage):
            return False
        mpu_p = float(UsdGeom.GetStageMetersPerUnit(prev_stage) or 1.0)
        mpu_n = float(UsdGeom.GetStageMetersPerUnit(new_stage) or 1.0)
        if abs(mpu_p - mpu_n) > 1e-6:
            return False
        if list(prev_stage.GetMutedLayers()) != list(new_stage.GetMutedLayers()):
            return False
        if prev_stage.GetLoadRules() != new_stage.GetLoadRules():
            return False
        if prev_stage.HasAuthoredTimeCodeRange() != new_stage.HasAuthoredTimeCodeRange():
            return False
        if prev_stage.HasAuthoredTimeCodeRange():
            if (
                prev_stage.GetStartTimeCode() != new_stage.GetStartTimeCode()
                or prev_stage.GetEndTimeCode() != new_stage.GetEndTimeCode()
            ):
                return False
        if abs(float(prev_stage.GetTimeCodesPerSecond()) - float(new_stage.GetTimeCodesPerSecond())) > 1e-6:
            return False
        if abs(float(prev_stage.GetFramesPerSecond()) - float(new_stage.GetFramesPerSecond())) > 1e-6:
            return False
    except Exception as _exc:
        _LOGGER.debug("Light-only stage metadata comparison failed: %s", _exc)
        return False

    matched = _match_layer_stacks(prev_stage, new_stage)
    if matched is None:
        return False
    prev_act, new_act, check_root = matched

    tc = Usd.TimeCode(float(time_code))
    try:
        if check_root:
            pr = prev_stage.GetRootLayer().pseudoRoot
            nr = new_stage.GetRootLayer().pseudoRoot
            if pr.nameChildren or nr.nameChildren:
                if not _diff_prim_specs(pr, nr, prev_stage, new_stage, tc):
                    return False

        p_ps = prev_act.pseudoRoot if prev_act is not None else None
        n_ps = new_act.pseudoRoot if new_act is not None else None
        return _diff_prim_specs(p_ps, n_ps, prev_stage, new_stage, tc)
    except Exception as _exc:
        _LOGGER.debug("Light-only layer spec diff failed safely: %s", _exc)
        return False
