"""
Solaris-parity USD export engine (`usd_exporter.py`) for USD Composer.

Supports:
- Token & relative path resolution (`$HIP`, `$OS`, `$F`, `$F4`, project dir fallback).
- Three Save Styles with legacy alias compatibility:
  1. `"Flatten Stage"` (alias `"Flattened Stage"`): Full `stage.Flatten()` export.
  2. `"Flatten Input Layer Stack"`: `UsdUtils.FlattenLayerStack` keeping external references/payloads intact.
  3. `"Separate Layers"` (alias `"Root Layer Only"`): Recursive sublayer export honoring `ConfigureLayer`
     `savePath`/`HoudiniSavePath` and `saveControl`/`HoudiniSaveControl`, anonymous-layer merging,
     optional `layerBreak` stripping, and zero `@anon:` references on disk.
- Single-frame or multi-frame export (`$F` per-frame files OR single-file `timeSamples` merging).
- Optional asset-path relativization (`UsdUtils.ModifyAssetPaths`) and post-export
  OpenUSD `pxr.UsdValidation` + dependency compliance checking.

All operations avoid mutating cached upstream `Usd.Stage` / `Sdf.Layer` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from pxr import Sdf, Tf, Usd, UsdGeom, UsdUtils

from usd_composer.core.busy_progress import busy_scope, update_busy
from usd_composer.core.expressions import ExpressionEngine

if TYPE_CHECKING:
    from usd_composer.core.evaluator import Evaluator
    from usd_composer.nodes.base import BaseNode

_LOGGER = logging.getLogger(__name__)

SAVE_STYLES: Tuple[str, ...] = (
    "Flatten Stage",
    "Flatten Input Layer Stack",
    "Separate Layers",
)

LEGACY_SAVE_STYLE_MAP: Dict[str, str] = {
    "Flattened Stage": "Flatten Stage",
    "Flatten Stage": "Flatten Stage",
    "Flatten Input Layer Stack": "Flatten Input Layer Stack",
    "Root Layer Only": "Separate Layers",
    "Separate Layers": "Separate Layers",
}

_FRAME_TOKEN_RE = re.compile(r"\$(?:\{?F(\d*)\}?\b)")


@dataclass
class ExportOptions:
    output_file: str
    save_style: str = "Flatten Stage"
    valid_frame_range: str = "Current Frame"
    start_frame: float = 1.0
    end_frame: float = 10.0
    frame_inc: float = 1.0
    current_frame: float = 0.0
    default_prim: str = ""
    relativize_paths: bool = True
    strip_layer_breaks: bool = True
    run_validation: bool = False
    project_file_path: Optional[str] = None


@dataclass
class ExportResult:
    success: bool
    message: str
    exported_files: List[str] = field(default_factory=list)
    validation_passed: Optional[bool] = None
    validation_errors: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)
    cancelled: bool = False


def normalize_save_style(style: str) -> str:
    return LEGACY_SAVE_STYLE_MAP.get(str(style or "").strip(), "Flatten Stage")


def resolve_hip_dir(project_file_path: Optional[str] = None, fallback_dir: Optional[str] = None) -> str:
    """Return `$HIP` directory from `project_file_path` or fall back to `fallback_dir`/CWD."""
    if project_file_path and str(project_file_path).strip():
        return os.path.dirname(os.path.abspath(str(project_file_path).strip()))
    if fallback_dir and str(fallback_dir).strip():
        return os.path.abspath(str(fallback_dir).strip())
    return os.getcwd()


def has_frame_token(raw_path: str) -> bool:
    """Return True if `raw_path` contains `$F`, `$F4`, `${F}`, or `${F4}`."""
    return bool(_FRAME_TOKEN_RE.search(str(raw_path or "")))


def expand_export_tokens(
    raw_path: str,
    *,
    frame: float = 0.0,
    node: Optional["BaseNode"] = None,
    hip_dir: Optional[str] = None,
) -> str:
    """Expand `$F`, `$F<n>`, `$HIP`, `$OS`, `$LASTPRIM`, `$DEFAULTPRIMITIVE` tokens."""
    s = str(raw_path or "").strip()
    if not s:
        return ""

    frame_int = int(round(float(frame)))

    def _repl_frame(m: re.Match) -> str:
        digits = m.group(1) or ""
        if digits:
            return f"{frame_int:0{int(digits)}d}"
        return str(frame_int)

    s = re.sub(r"\$\{F(\d*)\}", _repl_frame, s)
    s = re.sub(r"\$F(\d*)\b", _repl_frame, s)

    eff_hip = (hip_dir or os.getcwd()).replace("\\", "/")
    s = s.replace("${HIP}", eff_hip).replace("$HIP", eff_hip)

    if "$" in s:
        graph = getattr(node, "graph", None) if node is not None else None
        s = ExpressionEngine.resolve(s, node=node, graph=graph)

    return s


def resolve_export_path(
    raw_path: str,
    *,
    frame: float = 0.0,
    node: Optional["BaseNode"] = None,
    project_file_path: Optional[str] = None,
    fallback_dir: Optional[str] = None,
) -> str:
    """Resolve an export file path (expanding tokens and anchoring relative paths to `$HIP`/fallback)."""
    hip_dir = resolve_hip_dir(project_file_path=project_file_path, fallback_dir=fallback_dir)
    expanded = expand_export_tokens(raw_path, frame=frame, node=node, hip_dir=hip_dir)
    if not expanded:
        return ""
    if not os.path.isabs(expanded):
        expanded = os.path.join(hip_dir, expanded)
    return os.path.abspath(expanded)


def _is_anon_identifier(ident: Any) -> bool:
    s = str(ident or "").strip()
    return s.startswith("anon:") or s.startswith("@anon:")


def _make_relative_for_layer(target_abs: str, owner_file_abs: str) -> str:
    """Convert `target_abs` to a forward-slash relative path from `owner_file_abs`'s directory if possible."""
    if not target_abs or _is_anon_identifier(target_abs):
        return str(target_abs or "")
    target_norm = os.path.abspath(target_abs)
    owner_dir = os.path.dirname(os.path.abspath(owner_file_abs))
    try:
        t_drv, _ = os.path.splitdrive(target_norm)
        o_drv, _ = os.path.splitdrive(owner_dir)
        if t_drv.lower() == o_drv.lower():
            return os.path.relpath(target_norm, owner_dir).replace("\\", "/")
    except ValueError:
        pass
    return target_norm.replace("\\", "/")


def _relativize_layer_asset_paths(layer: Sdf.Layer, dest_abs_path: str, source_anchor_dir: Optional[str] = None) -> None:
    """Relativize local filesystem asset references in `layer` against `dest_abs_path`'s directory."""
    dest_dir = os.path.dirname(os.path.abspath(dest_abs_path))
    dest_drv = os.path.splitdrive(dest_dir)[0].lower()

    def _rewrite(asset_path: str) -> str:
        s = str(asset_path or "").strip()
        if not s or _is_anon_identifier(s) or "://" in s:
            return s
        cand = s.replace("\\", "/")
        if os.path.isabs(cand):
            abs_p = os.path.abspath(cand)
        elif source_anchor_dir:
            abs_p = os.path.abspath(os.path.join(source_anchor_dir, cand))
        else:
            return cand
        p_drv = os.path.splitdrive(abs_p)[0].lower()
        if dest_drv != p_drv:
            return abs_p.replace("\\", "/")
        try:
            rel = os.path.relpath(abs_p, dest_dir).replace("\\", "/")
            return rel
        except ValueError:
            return abs_p.replace("\\", "/")

    try:
        UsdUtils.ModifyAssetPaths(layer, _rewrite)
    except Exception as exc:
        _LOGGER.debug("ModifyAssetPaths failed safely for %s: %s", dest_abs_path, exc)


def _pick_default_prim_name(stage: Usd.Stage, override_prim: str = "") -> str:
    """Determine a valid root defaultPrim name without mutating `stage`."""
    ov = str(override_prim or "").strip()
    if ov:
        p_norm = ov if ov.startswith("/") else "/" + ov
        if Sdf.Path.IsValidPathString(p_norm):
            prim = stage.GetPrimAtPath(Sdf.Path(p_norm))
            if prim and prim.IsValid() and not prim.IsPseudoRoot():
                return prim.GetPath().pathString.strip("/").split("/")[0]
        tok = ov.strip("/").split("/")[0]
        if tok and Tf.IsValidIdentifier(tok):
            return tok

    root_dp = stage.GetRootLayer().defaultPrim
    if root_dp:
        p = stage.GetPrimAtPath(f"/{root_dp}")
        if p and p.IsValid():
            return str(root_dp)

    dp = stage.GetDefaultPrim()
    if dp and dp.IsValid() and not dp.IsPseudoRoot():
        return dp.GetName()

    world = stage.GetPrimAtPath("/World")
    if world and world.IsValid():
        return "World"

    for child in stage.GetPseudoRoot().GetChildren():
        if child.IsValid():
            return child.GetName()
    return ""


def _copy_layer_stage_metadata(
    src_stage: Usd.Stage,
    dst_layer: Sdf.Layer,
    *,
    default_prim_override: str = "",
) -> None:
    """Copy non-destructive root metadata from `src_stage` onto `dst_layer`."""
    src_root = src_stage.GetRootLayer()
    dp_name = _pick_default_prim_name(src_stage, default_prim_override)
    if dp_name:
        dst_layer.defaultPrim = dp_name

    try:
        ua = UsdGeom.GetStageUpAxis(src_stage)
        if ua:
            dst_layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, ua)
    except Exception as exc:
        _LOGGER.debug("Metadata upAxis copy skipped: %s", exc)

    try:
        mpu = UsdGeom.GetStageMetersPerUnit(src_stage)
        if mpu and mpu > 0:
            dst_layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, float(mpu))
    except Exception as exc:
        _LOGGER.debug("Metadata metersPerUnit copy skipped: %s", exc)

    try:
        if src_root.comment:
            dst_layer.comment = src_root.comment
        if src_stage.HasAuthoredTimeCodeRange():
            dst_layer.startTimeCode = float(src_stage.GetStartTimeCode())
            dst_layer.endTimeCode = float(src_stage.GetEndTimeCode())
        if src_root.HasTimeCodesPerSecond() or src_stage.GetTimeCodesPerSecond() != 24.0:
            dst_layer.timeCodesPerSecond = float(src_stage.GetTimeCodesPerSecond())
        if src_root.HasFramesPerSecond() or src_stage.GetFramesPerSecond() != 24.0:
            dst_layer.framesPerSecond = float(src_stage.GetFramesPerSecond())
    except Exception as exc:
        _LOGGER.debug("Metadata timing copy skipped: %s", exc)


def _atomic_export_layer(layer: Sdf.Layer, abs_path: str) -> None:
    """Atomically write `layer` to `abs_path` via a sibling temp file."""
    parent_dir = os.path.dirname(abs_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    stem, ext = os.path.splitext(abs_path)
    tmp_path = f"{stem}.__uc_tmp_{os.getpid()}{ext or '.usda'}"
    try:
        if not layer.Export(tmp_path):
            raise RuntimeError(f"Sdf.Layer.Export failed for '{abs_path}'")
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _collect_frame_list(options: ExportOptions) -> List[float]:
    if options.valid_frame_range != "Frame Range":
        return [float(options.current_frame)]
    start = float(options.start_frame)
    end = float(options.end_frame)
    inc = max(0.001, float(options.frame_inc or 1.0))
    if end < start:
        start, end = end, start
    frames: List[float] = []
    cur = start
    max_steps = 100_000
    while cur <= end + 1e-6 and len(frames) < max_steps:
        frames.append(round(cur, 6))
        cur += inc
    return frames or [start]


def _get_layer_save_info(layer: Sdf.Layer) -> Tuple[str, str, bool]:
    cd = dict(layer.customLayerData or {})
    save_path = str(cd.get("savePath") or cd.get("HoudiniSavePath") or "").strip()
    save_ctrl = str(cd.get("saveControl") or cd.get("HoudiniSaveControl") or "").strip()
    is_break = bool(cd.get("layerBreak") or cd.get("HoudiniLayerBreak"))
    return save_path, save_ctrl, is_break


def _is_layer_structurally_empty(layer: Sdf.Layer) -> bool:
    return (
        len(layer.rootPrims) == 0
        and not list(layer.subLayerPaths or ())
        and not layer.defaultPrim
    )


def _materialize_anon_external_refs(
    layer: Sdf.Layer,
    host_abs_path: str,
    used_layers_map: Dict[str, Sdf.Layer],
    materialized_layers: Dict[str, str],
    extra_writes: List[Tuple[Sdf.Layer, str]],
    relativize_paths: bool,
) -> None:
    """Replace any lingering `anon:` prim reference/payload targets by writing sidecar files."""
    ext_refs = [r for r in (layer.externalReferences or ()) if _is_anon_identifier(r)]
    if not ext_refs:
        return

    host_dir = os.path.dirname(os.path.abspath(host_abs_path))
    host_stem = os.path.splitext(os.path.basename(host_abs_path))[0]
    sidecar_dir = os.path.join(host_dir, f"{host_stem}_layers")

    remap: Dict[str, str] = {}
    for ref_id in ext_refs:
        clean_id = ref_id[1:-1] if ref_id.startswith("@") and ref_id.endswith("@") else ref_id
        if clean_id in materialized_layers:
            target_abs = materialized_layers[clean_id]
        else:
            ref_lyr = used_layers_map.get(clean_id) or Sdf.Layer.Find(clean_id)
            if ref_lyr is None:
                continue
            disp = ref_lyr.GetDisplayName() or clean_id
            slug = Tf.MakeValidIdentifier(disp.strip("/").replace("/", "_")) or f"anon_{len(materialized_layers) + 1}"
            target_abs = os.path.join(sidecar_dir, f"{slug}.usda")
            idx = 2
            while target_abs in materialized_layers.values():
                target_abs = os.path.join(sidecar_dir, f"{slug}_{idx}.usda")
                idx += 1
            cloned = Sdf.Layer.CreateAnonymous(os.path.basename(target_abs))
            cloned.TransferContent(ref_lyr)
            materialized_layers[clean_id] = target_abs
            _materialize_anon_external_refs(
                cloned,
                target_abs,
                used_layers_map,
                materialized_layers,
                extra_writes,
                relativize_paths,
            )
            if relativize_paths:
                _relativize_layer_asset_paths(cloned, target_abs)
            extra_writes.append((cloned, target_abs))

        remap[ref_id] = (
            _make_relative_for_layer(target_abs, host_abs_path)
            if relativize_paths
            else target_abs.replace("\\", "/")
        )

    if remap:
        def _rewriter(p: str) -> str:
            return remap.get(p, p)

        UsdUtils.ModifyAssetPaths(layer, _rewriter)


def _compose_anon_layer_list(anon_layers: List[Sdf.Layer], host_specs_layer: Optional[Sdf.Layer] = None) -> Sdf.Layer:
    """Flatten `host_specs_layer` (optional, strongest) + ordered `anon_layers` preserving references/payloads."""
    stack_root = Sdf.Layer.CreateAnonymous("__anon_stack_root__.usda")
    sub_ids: List[str] = []

    if host_specs_layer is not None:
        host_copy = Sdf.Layer.CreateAnonymous("__anon_host_copy__.usda")
        host_copy.TransferContent(host_specs_layer)
        host_copy.subLayerPaths.clear()
        if host_copy.rootPrims or host_copy.defaultPrim:
            sub_ids.append(host_copy.identifier)

    for al in anon_layers:
        sub_ids.append(al.identifier)

    if not sub_ids:
        empty_res = Sdf.Layer.CreateAnonymous("__empty__.usda")
        if host_specs_layer is not None and host_specs_layer.defaultPrim:
            empty_res.defaultPrim = host_specs_layer.defaultPrim
        return empty_res

    stack_root.subLayerPaths = sub_ids
    temp_stage = Usd.Stage.Open(stack_root)
    return UsdUtils.FlattenLayerStack(temp_stage)


def _build_separate_layer_outputs(
    in_stage: Usd.Stage,
    abs_main_path: str,
    options: ExportOptions,
    node: Optional["BaseNode"] = None,
    frame: float = 0.0,
) -> List[Tuple[Sdf.Layer, str]]:
    """
    Build all `(output_Sdf_Layer, target_abs_path)` pairs for Solaris `"Separate Layers"` mode.
    Returns child layers first and the primary root layer last so references exist before root validation.
    """
    main_dir = os.path.dirname(abs_main_path)
    used_layers_map: Dict[str, Sdf.Layer] = {lyr.identifier: lyr for lyr in in_stage.GetUsedLayers()}
    root_layer = in_stage.GetRootLayer()
    used_layers_map[root_layer.identifier] = root_layer

    written_targets: Dict[str, Sdf.Layer] = {}
    ordered_outputs: List[Tuple[Sdf.Layer, str]] = []
    materialized_anon_refs: Dict[str, str] = {}
    visiting: Set[str] = set()

    def _collect_sublayer_plan(
        layer: Sdf.Layer,
        target_abs: str,
    ) -> Tuple[List[Tuple[str, Sdf.LayerOffset]], List[Sdf.Layer]]:
        """
        Walk `layer.subLayerPaths`, producing `(export_sublayer_ref_entries, unnamed_anon_layers)`
        respecting `strip_layer_breaks` and nested anonymous containers (e.g. MergeNode).
        """
        named_subs: List[Tuple[str, Sdf.LayerOffset]] = []
        unnamed_anons: List[Sdf.Layer] = []

        sub_paths = list(layer.subLayerPaths or ())
        sub_offsets = list(layer.subLayerOffsets or ())

        for idx, sub_id in enumerate(sub_paths):
            offset = sub_offsets[idx] if idx < len(sub_offsets) else Sdf.LayerOffset()
            sub_lyr = used_layers_map.get(sub_id) or Sdf.Layer.Find(sub_id) or Sdf.Layer.FindOrOpen(sub_id)

            if sub_lyr is None:
                if not _is_anon_identifier(sub_id):
                    ref_str = (
                        _make_relative_for_layer(sub_id, target_abs)
                        if (options.relativize_paths and os.path.isabs(sub_id))
                        else str(sub_id).replace("\\", "/")
                    )
                    named_subs.append((ref_str, offset))
                continue

            save_path, save_ctrl, is_break = _get_layer_save_info(sub_lyr)
            if options.strip_layer_breaks and is_break:
                if not _is_layer_structurally_empty(sub_lyr):
                    if save_path:
                        sub_abs = _export_named_layer(sub_lyr, save_path, target_abs)
                        if sub_abs:
                            sub_ref = (
                                _make_relative_for_layer(sub_abs, target_abs)
                                if options.relativize_paths
                                else sub_abs.replace("\\", "/")
                            )
                            named_subs.append((sub_ref, offset))
                    else:
                        unnamed_anons.append(sub_lyr)
                # Stop processing weaker layers below a layer break
                break

            if save_ctrl.lower() in ("do not save", "placeholder"):
                continue

            if save_path:
                sub_abs = _export_named_layer(sub_lyr, save_path, target_abs)
                if sub_abs:
                    sub_ref = (
                        _make_relative_for_layer(sub_abs, target_abs)
                        if options.relativize_paths
                        else sub_abs.replace("\\", "/")
                    )
                    named_subs.append((sub_ref, offset))
                continue

            if not sub_lyr.anonymous and sub_lyr.realPath:
                real_p = sub_lyr.realPath
                sub_ref = (
                    _make_relative_for_layer(real_p, target_abs)
                    if options.relativize_paths
                    else real_p.replace("\\", "/")
                )
                named_subs.append((sub_ref, offset))
                continue

            # Anonymous sublayer without savePath:
            # Recurse into nested sublayers (e.g., Merge wrappers) so explicit sublayers inside are preserved,
            # while flattening pure unnamed anonymous layers into the host layer.
            if sub_lyr.subLayerPaths:
                nested_named, nested_anons = _collect_sublayer_plan(sub_lyr, target_abs)
                named_subs.extend(nested_named)
                if sub_lyr.rootPrims or sub_lyr.defaultPrim:
                    own_copy = Sdf.Layer.CreateAnonymous("__wrapper_own__.usda")
                    own_copy.TransferContent(sub_lyr)
                    own_copy.subLayerPaths.clear()
                    unnamed_anons.append(own_copy)
                unnamed_anons.extend(nested_anons)
            else:
                unnamed_anons.append(sub_lyr)

        return named_subs, unnamed_anons

    def _export_named_layer(sub_lyr: Sdf.Layer, save_path_raw: str, parent_abs: str) -> Optional[str]:
        dest_abs = resolve_export_path(
            save_path_raw,
            frame=frame,
            node=node,
            project_file_path=options.project_file_path,
            fallback_dir=main_dir,
        )
        if not dest_abs or dest_abs == abs_main_path:
            return None
        if sub_lyr.identifier in visiting or dest_abs in written_targets:
            return dest_abs

        visiting.add(sub_lyr.identifier)
        try:
            named_subs, unnamed_anons = _collect_sublayer_plan(sub_lyr, dest_abs)
            if unnamed_anons:
                out_lyr = _compose_anon_layer_list(unnamed_anons, host_specs_layer=sub_lyr)
            else:
                out_lyr = Sdf.Layer.CreateAnonymous(os.path.basename(dest_abs))
                out_lyr.TransferContent(sub_lyr)
                out_lyr.subLayerPaths.clear()

            if named_subs:
                out_lyr.subLayerPaths = [sp for sp, _ in named_subs]
                for i, (_, off) in enumerate(named_subs):
                    if off != Sdf.LayerOffset():
                        out_lyr.subLayerOffsets[i] = off

            extra_sidecars: List[Tuple[Sdf.Layer, str]] = []
            _materialize_anon_external_refs(
                out_lyr,
                dest_abs,
                used_layers_map,
                materialized_anon_refs,
                extra_sidecars,
                options.relativize_paths,
            )
            for sc_lyr, sc_abs in extra_sidecars:
                if sc_abs not in written_targets:
                    written_targets[sc_abs] = sc_lyr
                    ordered_outputs.append((sc_lyr, sc_abs))

            if options.relativize_paths:
                _relativize_layer_asset_paths(
                    out_lyr,
                    dest_abs,
                    source_anchor_dir=os.path.dirname(sub_lyr.realPath) if sub_lyr.realPath else None,
                )

            written_targets[dest_abs] = out_lyr
            ordered_outputs.append((out_lyr, dest_abs))
            return dest_abs
        finally:
            visiting.discard(sub_lyr.identifier)

    named_subs, unnamed_anons = _collect_sublayer_plan(root_layer, abs_main_path)
    if unnamed_anons:
        main_out_layer = _compose_anon_layer_list(unnamed_anons, host_specs_layer=root_layer)
    else:
        main_out_layer = Sdf.Layer.CreateAnonymous(os.path.basename(abs_main_path))
        main_out_layer.TransferContent(root_layer)
        main_out_layer.subLayerPaths.clear()

    if named_subs:
        main_out_layer.subLayerPaths = [sp for sp, _ in named_subs]
        for i, (_, off) in enumerate(named_subs):
            if off != Sdf.LayerOffset():
                main_out_layer.subLayerOffsets[i] = off

    extra_sidecars: List[Tuple[Sdf.Layer, str]] = []
    _materialize_anon_external_refs(
        main_out_layer,
        abs_main_path,
        used_layers_map,
        materialized_anon_refs,
        extra_sidecars,
        options.relativize_paths,
    )
    for sc_lyr, sc_abs in extra_sidecars:
        if sc_abs not in written_targets:
            written_targets[sc_abs] = sc_lyr
            ordered_outputs.append((sc_lyr, sc_abs))

    _copy_layer_stage_metadata(
        in_stage,
        main_out_layer,
        default_prim_override=options.default_prim,
    )
    if options.relativize_paths:
        _relativize_layer_asset_paths(
            main_out_layer,
            abs_main_path,
            source_anchor_dir=os.path.dirname(root_layer.realPath) if root_layer.realPath else None,
        )

    ordered_outputs.append((main_out_layer, abs_main_path))
    return ordered_outputs


def _build_single_stage_layer(
    in_stage: Usd.Stage,
    abs_out_path: str,
    save_style: str,
    options: ExportOptions,
    *,
    apply_relativize: bool = True,
) -> Tuple[Sdf.Layer, List[Tuple[Sdf.Layer, str]]]:
    """Build output layer (non-mutating) for `Flatten Stage` or `Flatten Input Layer Stack`."""
    extra_outputs: List[Tuple[Sdf.Layer, str]] = []
    if save_style == "Flatten Input Layer Stack":
        out_layer = UsdUtils.FlattenLayerStack(in_stage)
        used_map = {lyr.identifier: lyr for lyr in in_stage.GetUsedLayers()}
        materialized: Dict[str, str] = {}
        _materialize_anon_external_refs(
            out_layer,
            abs_out_path,
            used_map,
            materialized,
            extra_outputs,
            apply_relativize and options.relativize_paths,
        )
    else:
        out_layer = in_stage.Flatten()

    _copy_layer_stage_metadata(
        in_stage,
        out_layer,
        default_prim_override=options.default_prim,
    )
    if apply_relativize and options.relativize_paths:
        src_dir = os.path.dirname(in_stage.GetRootLayer().realPath) if in_stage.GetRootLayer().realPath else None
        _relativize_layer_asset_paths(out_layer, abs_out_path, source_anchor_dir=src_dir)
    return out_layer, extra_outputs


def _snapshot_attribute_baselines(stage: Usd.Stage) -> Dict[Tuple[str, str], Any]:
    baselines: Dict[Tuple[str, str], Any] = {}
    for prim in stage.Traverse():
        if not prim.IsValid() or prim.IsPseudoRoot():
            continue
        ppath = prim.GetPath().pathString
        for attr in prim.GetAttributes():
            if attr.HasAuthoredValue():
                baselines[(ppath, attr.GetName())] = attr.Get(Usd.TimeCode.Default())
    return baselines


def _merge_frame_samples_into_stage(
    dst_stage: Usd.Stage,
    sample_stage: Usd.Stage,
    frame_val: float,
    prior_frames: List[float],
    baselines: Dict[Tuple[str, str], Any],
    promoted_attrs: Set[Tuple[str, str]],
) -> None:
    """Record frame `frame_val` timeSamples onto `dst_stage` for time-varying attributes."""
    tc = Usd.TimeCode(float(frame_val))
    for src_prim in sample_stage.Traverse():
        if not src_prim.IsValid() or src_prim.IsPseudoRoot() or src_prim.IsInstanceProxy():
            continue
        ppath = src_prim.GetPath().pathString
        dst_prim = dst_stage.GetPrimAtPath(ppath)
        if not dst_prim.IsValid():
            dst_prim = dst_stage.DefinePrim(ppath, src_prim.GetTypeName() or "")
        for src_attr in src_prim.GetAttributes():
            if not src_attr.HasAuthoredValue():
                continue
            key = (ppath, src_attr.GetName())
            dst_attr = dst_prim.GetAttribute(src_attr.GetName())
            if not dst_attr or not dst_attr.IsValid():
                dst_attr = dst_prim.CreateAttribute(
                    src_attr.GetName(),
                    src_attr.GetTypeName(),
                    src_attr.IsCustom(),
                )

            has_ts = src_attr.GetNumTimeSamples() > 0
            cur_val = src_attr.Get(tc)
            if key not in baselines:
                baselines[key] = cur_val
                if has_ts:
                    promoted_attrs.add(key)
                    dst_attr.ClearAtTime(Usd.TimeCode.Default())
                    for pf in prior_frames:
                        pv = src_attr.Get(Usd.TimeCode(pf))
                        if pv is not None:
                            dst_attr.Set(pv, Usd.TimeCode(pf))
                    if cur_val is not None:
                        dst_attr.Set(cur_val, tc)
                continue

            if key in promoted_attrs or has_ts or cur_val != baselines[key]:
                if key not in promoted_attrs:
                    promoted_attrs.add(key)
                    base_val = baselines[key]
                    dst_attr.ClearAtTime(Usd.TimeCode.Default())
                    for pf in prior_frames:
                        dst_attr.Set(base_val, Usd.TimeCode(pf))
                if cur_val is not None:
                    dst_attr.Set(cur_val, tc)


def validate_usd_file(usd_path: str) -> Tuple[bool, List[str], List[str]]:
    """
    Validate an exported USD file in-process using OpenUSD `pxr.UsdValidation` + dependency checks.
    Zero external subprocess calls. Returns `(passed, errors, warnings)`.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not usd_path or not os.path.isfile(usd_path):
        return False, [f"Exported USD file does not exist: {usd_path}"], warnings

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        return False, [f"Failed opening exported USD file: {usd_path}"], warnings

    # 1. Anonymous layer / unresolvable reference check (excluding the stage's own session layer)
    session_layer = stage.GetSessionLayer()
    for lyr in stage.GetUsedLayers():
        if lyr.anonymous and lyr != session_layer:
            errors.append(f"Anonymous layer leaked into export: {lyr.identifier}")
    for comp_err in stage.GetCompositionErrors() or ():
        errors.append(f"Composition error: {comp_err}")

    try:
        _lyrs, _assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(usd_path))
        for bad in unresolved or ():
            warnings.append(f"Unresolved asset dependency: {bad}")
    except Exception as exc:
        _LOGGER.debug("ComputeAllDependencies check failed for %s: %s", usd_path, exc)

    if not stage.HasDefaultPrim() or not stage.GetDefaultPrim().IsValid():
        warnings.append("Stage has no valid defaultPrim metadata.")

    # 2. Native OpenUSD 26.11 UsdValidation validators (Core + Geom + any loadable plugins)
    try:
        from pxr import UsdValidation

        reg = UsdValidation.ValidationRegistry()
        validators = []
        for meta in reg.GetAllValidatorMetadata():
            if "UsdzValidators" in meta.GetKeywords():
                continue
            try:
                v = reg.GetOrLoadValidatorByName(meta.name)
                if v is not None:
                    validators.append(v)
            except Exception:
                continue
        if validators:
            ctx = UsdValidation.ValidationContext(validators)
            for err in ctx.Validate(stage) or ():
                err_type = str(err.GetType())
                msg = f"[{err.GetName()}] {err.GetMessage()}"
                if "Error" in err_type:
                    errors.append(msg)
                elif "Warn" in err_type:
                    warnings.append(msg)
    except Exception as exc:
        _LOGGER.debug("UsdValidation pass skipped: %s", exc)

    return len(errors) == 0, errors, warnings


def _mark_rop_ancestors_dirty(evaluator: "Evaluator", rop_node: "BaseNode") -> None:
    """Mark `rop_node` and upstream nodes dirty so multi-frame cook evaluates fresh per frame."""
    graph = getattr(evaluator, "graph", None)
    if graph is None:
        return
    stack = [rop_node.id]
    visited: Set[str] = set()
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        n = graph.nodes.get(nid)
        if n is not None:
            n.is_dirty = True
            if getattr(evaluator, "stage_cache", None) is not None:
                evaluator.stage_cache.invalidate(nid)
        for conn in graph.get_incoming_connections(nid):
            if conn.source_node_id not in visited:
                stack.append(conn.source_node_id)


def export_usd_stage(
    in_stage: Optional[Usd.Stage],
    options: ExportOptions,
    *,
    node: Optional["BaseNode"] = None,
    evaluator: Optional["Evaluator"] = None,
    event_pump: Optional[Callable[[], None]] = None,
) -> ExportResult:
    """
    Execute a full Solaris-style USD export without mutating cached stages.
    Supports per-frame `$F` writes, single-file multi-frame `timeSamples`, Separate Layers, and validation.
    """
    raw_out = str(options.output_file or "").strip()
    if not raw_out:
        return ExportResult(success=False, message="No output path specified.")

    save_style = normalize_save_style(options.save_style)
    frames = _collect_frame_list(options)
    per_frame_files = options.valid_frame_range == "Frame Range" and has_frame_token(raw_out)

    if in_stage is None and (evaluator is None or node is None):
        return ExportResult(success=False, message="No valid incoming stage to export.")

    exported_files: List[str] = []
    primary_file_for_validation: Optional[str] = None

    with busy_scope(f"Exporting USD ({save_style})...", maximum=len(frames) if len(frames) > 1 else 0):
        try:
            if per_frame_files:
                for f_idx, f_val in enumerate(frames):
                    if evaluator is not None and getattr(evaluator, "_cancel_requested", False):
                        return ExportResult(
                            success=False,
                            message="USD export cancelled by user.",
                            exported_files=exported_files,
                            cancelled=True,
                        )
                    update_busy(f_idx, f"Exporting frame {f_val:g} ({f_idx + 1}/{len(frames)})...", maximum=len(frames))
                    if event_pump is not None:
                        event_pump()

                    frame_stage = in_stage
                    if evaluator is not None and node is not None:
                        if f_idx > 0 or frame_stage is None:
                            _mark_rop_ancestors_dirty(evaluator, node)
                            frame_stage = evaluator.evaluate_to_node(node.id, time_code=f_val)
                    if frame_stage is None:
                        if evaluator is not None and getattr(evaluator, "_cancel_requested", False):
                            return ExportResult(
                                success=False,
                                message="USD export cancelled by user.",
                                exported_files=exported_files,
                                cancelled=True,
                            )
                        return ExportResult(success=False, message=f"Stage evaluation failed at frame {f_val:g}.")

                    abs_frame_path = resolve_export_path(
                        raw_out,
                        frame=f_val,
                        node=node,
                        project_file_path=options.project_file_path,
                    )
                    if not abs_frame_path:
                        return ExportResult(success=False, message="Resolved output path is empty.")

                    if save_style == "Separate Layers":
                        outputs = _build_separate_layer_outputs(
                            frame_stage,
                            abs_frame_path,
                            options,
                            node=node,
                            frame=f_val,
                        )
                        for lyr, fpath in outputs:
                            _atomic_export_layer(lyr, fpath)
                            if fpath not in exported_files:
                                exported_files.append(fpath)
                        primary_file_for_validation = abs_frame_path
                    else:
                        out_lyr, extras = _build_single_stage_layer(frame_stage, abs_frame_path, save_style, options)
                        for sc_lyr, sc_abs in extras:
                            _atomic_export_layer(sc_lyr, sc_abs)
                            if sc_abs not in exported_files:
                                exported_files.append(sc_abs)
                        _atomic_export_layer(out_lyr, abs_frame_path)
                        if abs_frame_path not in exported_files:
                            exported_files.append(abs_frame_path)
                        primary_file_for_validation = abs_frame_path

                update_busy(len(frames), "Export complete", maximum=len(frames))

            else:
                abs_main_path = resolve_export_path(
                    raw_out,
                    frame=frames[0],
                    node=node,
                    project_file_path=options.project_file_path,
                )
                if not abs_main_path:
                    return ExportResult(success=False, message="No output path specified.")

                if in_stage is None and evaluator is not None and node is not None:
                    in_stage = evaluator.evaluate_to_node(node.id, time_code=frames[0])
                if in_stage is None:
                    return ExportResult(success=False, message="No valid incoming stage to export.")

                if len(frames) == 1:
                    if save_style == "Separate Layers":
                        outputs = _build_separate_layer_outputs(
                            in_stage,
                            abs_main_path,
                            options,
                            node=node,
                            frame=frames[0],
                        )
                        for lyr, fpath in outputs:
                            _atomic_export_layer(lyr, fpath)
                            exported_files.append(fpath)
                    else:
                        out_lyr, extras = _build_single_stage_layer(in_stage, abs_main_path, save_style, options)
                        for sc_lyr, sc_abs in extras:
                            _atomic_export_layer(sc_lyr, sc_abs)
                            exported_files.append(sc_abs)
                        _atomic_export_layer(out_lyr, abs_main_path)
                        exported_files.append(abs_main_path)
                    primary_file_for_validation = abs_main_path
                else:
                    # Single-file multi-frame export: compose timeSamples across frames
                    first_stage = in_stage
                    if evaluator is not None and node is not None:
                        _mark_rop_ancestors_dirty(evaluator, node)
                        first_stage = evaluator.evaluate_to_node(node.id, time_code=frames[0])
                    if first_stage is None:
                        return ExportResult(success=False, message=f"Stage evaluation failed at frame {frames[0]:g}.")

                    if save_style == "Separate Layers":
                        # Export separate sublayer structure from frame 0, then accumulate sampled deltas onto root layer
                        outputs = _build_separate_layer_outputs(
                            first_stage,
                            abs_main_path,
                            options,
                            node=node,
                            frame=frames[0],
                        )
                        main_out_lyr, _ = outputs[-1]
                        extra_pairs = outputs[:-1]
                    else:
                        main_out_lyr, extra_pairs = _build_single_stage_layer(
                            first_stage,
                            abs_main_path,
                            save_style,
                            options,
                            apply_relativize=False,
                        )

                    # Write companion/child layers first so temp Usd.Stage composes them cleanly during sampling
                    for sc_lyr, sc_abs in extra_pairs:
                        _atomic_export_layer(sc_lyr, sc_abs)
                        exported_files.append(sc_abs)

                    sample_layers_base = (
                        UsdUtils.FlattenLayerStack(first_stage)
                        if save_style == "Flatten Input Layer Stack"
                        else first_stage.Flatten()
                    )
                    base_stage = Usd.Stage.Open(sample_layers_base)
                    baselines = _snapshot_attribute_baselines(base_stage)
                    promoted_attrs: Set[Tuple[str, str]] = set()
                    # Seed any already time-sampled attrs at frame 0
                    dst_sampling_layer = Sdf.Layer.CreateAnonymous("__multiframe_target__.usda")
                    dst_sampling_layer.TransferContent(main_out_lyr)
                    dst_stage = Usd.Stage.Open(dst_sampling_layer)
                    _merge_frame_samples_into_stage(dst_stage, base_stage, frames[0], [], baselines, promoted_attrs)

                    prior_frames = [frames[0]]
                    for f_idx, f_val in enumerate(frames[1:], start=1):
                        if evaluator is not None and getattr(evaluator, "_cancel_requested", False):
                            return ExportResult(
                                success=False,
                                message="USD export cancelled by user.",
                                exported_files=exported_files,
                                cancelled=True,
                            )
                        update_busy(f_idx, f"Sampling frame {f_val:g} ({f_idx + 1}/{len(frames)})...", maximum=len(frames))
                        if event_pump is not None:
                            event_pump()

                        if evaluator is not None and node is not None:
                            _mark_rop_ancestors_dirty(evaluator, node)
                            f_stage = evaluator.evaluate_to_node(node.id, time_code=f_val)
                        else:
                            f_stage = first_stage
                        if f_stage is None:
                            continue
                        f_sample_lyr = (
                            UsdUtils.FlattenLayerStack(f_stage)
                            if save_style == "Flatten Input Layer Stack"
                            else f_stage.Flatten()
                        )
                        f_sample_stage = Usd.Stage.Open(f_sample_lyr)
                        _merge_frame_samples_into_stage(dst_stage, f_sample_stage, f_val, prior_frames, baselines, promoted_attrs)
                        prior_frames.append(f_val)

                    dst_sampling_layer.startTimeCode = float(frames[0])
                    dst_sampling_layer.endTimeCode = float(frames[-1])
                    if not dst_sampling_layer.HasFramesPerSecond():
                        dst_sampling_layer.framesPerSecond = float(first_stage.GetFramesPerSecond() or 24.0)
                    if not dst_sampling_layer.HasTimeCodesPerSecond():
                        dst_sampling_layer.timeCodesPerSecond = float(first_stage.GetTimeCodesPerSecond() or 24.0)

                    if options.relativize_paths and save_style != "Separate Layers":
                        src_dir = os.path.dirname(first_stage.GetRootLayer().realPath) if first_stage.GetRootLayer().realPath else None
                        _relativize_layer_asset_paths(dst_sampling_layer, abs_main_path, source_anchor_dir=src_dir)

                    _atomic_export_layer(dst_sampling_layer, abs_main_path)
                    exported_files.append(abs_main_path)
                    primary_file_for_validation = abs_main_path
                    update_busy(len(frames), "Export complete", maximum=len(frames))

        except Exception as exc:
            _LOGGER.error("USD export failed: %s", exc, exc_info=True)
            return ExportResult(
                success=False,
                message=f"Export error: {exc}",
                exported_files=exported_files,
            )

    val_passed: Optional[bool] = None
    val_errors: List[str] = []
    val_warnings: List[str] = []
    if options.run_validation and primary_file_for_validation:
        val_passed, val_errors, val_warnings = validate_usd_file(primary_file_for_validation)

    summary_paths = "\n  - ".join(exported_files)
    msg = f"Exported {len(exported_files)} file(s) ({save_style}):\n  - {summary_paths}"
    if val_passed is not None:
        if val_passed:
            msg += f"\n\nValidation: PASSED (0 errors, {len(val_warnings)} warning(s))"
        else:
            msg += f"\n\nValidation: FAILED ({len(val_errors)} error(s)):\n  - " + "\n  - ".join(val_errors[:5])

    return ExportResult(
        success=(val_passed is not False),
        message=msg,
        exported_files=exported_files,
        validation_passed=val_passed,
        validation_errors=val_errors,
        validation_warnings=val_warnings,
    )
