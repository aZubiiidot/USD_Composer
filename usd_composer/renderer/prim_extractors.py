"""Material resolution and USD prim geometry extraction for the OpenGL renderer."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace as _dc_replace
import glob
import hashlib
import logging
import math
import os
from typing import Optional, Dict, Set, Tuple, Protocol, Callable, Any, List
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf

_LOGGER = logging.getLogger(__name__)

from usd_composer.core.color_manager import ColorManager
from usd_composer.renderer.geometry import RenderPrimBatch, ProceduralMeshGenerator
from usd_composer.renderer.math_culling import compute_normal_matrix
from usd_composer.renderer.curves_points import BasisCurvesExtractor, PointsExtractor
from usd_composer.renderer.skel import SkelEvaluator
from usd_composer.renderer.material_compiler import CompiledMaterialIR, MaterialCompiler

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None


def cpp_has_openusd() -> bool:
    """Returns True if usd_composer_native was compiled with OpenUSD C++ SDK support."""
    return bool(_NATIVE is not None and getattr(_NATIVE, "has_openusd_support", lambda: False)())


def compute_prim_purpose(prim: Usd.Prim) -> str:
    """Return effective USD Imageable purpose ('default', 'render', 'proxy', 'guide')."""
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
        return "default"
    try:
        return str(UsdGeom.Imageable(prim).ComputePurpose() or "default")
    except Exception as _exc:
        _LOGGER.debug("ComputePurpose failed on %s: %s", prim.GetPath(), _exc)
        return "default"


def resolve_inherited_purpose(outer_purpose: str, inner_purpose: str) -> str:
    """Apply OpenUSD ancestor purpose precedence: non-default ancestor overrides inner purpose."""
    return outer_purpose if (outer_purpose and outer_purpose != "default") else (inner_purpose or "default")


def is_purpose_visible(prim: Usd.Prim, purpose: str, tc: Usd.TimeCode) -> bool:
    """Evaluate UsdGeom.VisibilityAPI purpose-specific visibility along `prim` and its ancestors."""
    if purpose not in ("guide", "proxy", "render") or not hasattr(UsdGeom, "VisibilityAPI"):
        return True
    try:
        curr_p = prim
        while curr_p and curr_p.IsValid() and not curr_p.IsPseudoRoot():
            if curr_p.HasAPI(UsdGeom.VisibilityAPI):
                v_api = UsdGeom.VisibilityAPI(curr_p)
                p_attr = v_api.GetPurposeVisibilityAttr(purpose)
                if p_attr and p_attr.Get(tc) == UsdGeom.Tokens.invisible:
                    return False
            curr_p = curr_p.GetParent()
    except Exception as _exc:
        _LOGGER.debug("is_purpose_visible check failed on %s: %s", prim.GetPath() if prim else "<null>", _exc)
    return True


def collect_hidden_purposes(prim: Usd.Prim, tc: Usd.TimeCode) -> frozenset[str]:
    """Return the set of purposes explicitly hidden via UsdGeom.VisibilityAPI on `prim`/ancestors."""
    return frozenset(p for p in ("guide", "proxy", "render") if not is_purpose_visible(prim, p, tc))


@contextmanager
def openusd_stage_cache_id(stage: Usd.Stage):
    """Yields a UsdUtils.StageCache long integer ID for `stage`, cleaning up transient inserts."""
    from pxr import Usd, UsdUtils

    cache = UsdUtils.StageCache.Get()
    existing_id = cache.GetId(stage)
    inserted = False
    if existing_id.IsValid():
        sid = existing_id
    else:
        matched = cache.FindOneMatching(
            stage.GetRootLayer(),
            stage.GetSessionLayer(),
            stage.GetPathResolverContext(),
        )
        if matched:
            sid = cache.GetId(matched)
        else:
            with Usd.StageCacheContext(cache):
                st_cached = Usd.Stage.Open(
                    stage.GetRootLayer(),
                    stage.GetSessionLayer(),
                    stage.GetPathResolverContext(),
                )
            sid = cache.GetId(st_cached)
            inserted = True
    try:
        yield sid.ToLongInt()
    finally:
        if inserted:
            try:
                cache.Erase(sid)
            except Exception as _exc:
                _LOGGER.debug("StageCache erase failed: %s", _exc)


class PrimExtractor(Protocol):
    """Protocol for extensible USD prim-type geometry extractors (Mesh, Curves, Points, Instancer)."""

    def can_extract(self, prim: Usd.Prim) -> bool: ...

    def extract(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
    ) -> Optional[RenderPrimBatch]: ...


class PrimExtractorRegistry:
    """Registry for USD prim-type extractors."""

    def __init__(self):
        self._extractors: list[tuple[str, PrimExtractor]] = []

    def register(self, name: str, extractor: PrimExtractor) -> None:
        self._extractors.append((name, extractor))

    def get_extractor(self, prim: Usd.Prim) -> Optional[PrimExtractor]:
        for _name, ext in self._extractors:
            if ext.can_extract(prim):
                return ext
        return None


class MaterialResolver:
    """Resolves MaterialX / UsdPreviewSurface parameters and texture paths from USD prims."""

    _disp_image_cache: Dict[str, Optional[np.ndarray]] = {}

    def __init__(self, material_cache: Optional[Dict] = None):
        self._material_resolve_cache = material_cache
        self._tex_authored_cs: Dict[str, str] = {}
        self._tex_udim_tiles: Dict[str, Dict[int, str]] = {}
        self._stage_layer_dirs_cache: Dict[Tuple[int, int], List[str]] = {}
        self._udim_resolve_cache: Dict[Tuple, Tuple[str, Dict[int, str]]] = {}
        self._path_exists_cache: Dict[str, bool] = {}

    @staticmethod
    def _expand_udim_pattern(pattern: str) -> Dict[int, str]:
        """Expands a <UDIM> or <udim> file pattern into a sorted {tile_id: normalized_path} map."""
        tiles: Dict[int, str] = {}
        if not pattern:
            return tiles
        import re
        norm_pat = re.sub(r"<udim>", "<UDIM>", pattern, flags=re.IGNORECASE)
        if "<UDIM>" not in norm_pat:
            return tiles
        glob_pat = norm_pat.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")
        rx_pat = re.escape(norm_pat).replace(re.escape("<UDIM>"), r"(\d{4})")
        rx = re.compile(f"^{rx_pat}$", re.IGNORECASE)
        for cand in sorted(glob.glob(glob_pat)):
            norm_c = os.path.normpath(cand)
            if not os.path.exists(norm_c):
                continue
            m = rx.match(cand.replace("\\", "/")) or rx.match(norm_c.replace("\\", "/"))
            if m:
                tid = int(m.group(1))
                if 1001 <= tid <= 1999:
                    tiles[tid] = norm_c
                    continue
            # Fallback regex on filename stem
            m_tail = re.search(r"[._](\d{4})(?=\.[^.]+$)", os.path.basename(norm_c))
            if m_tail:
                tid = int(m_tail.group(1))
                if 1001 <= tid <= 1999:
                    tiles[tid] = norm_c
        return dict(sorted(tiles.items()))

    def _get_cached_stage_layer_dirs(self, stage: Optional[Usd.Stage]) -> List[str]:
        if stage is None:
            return []
        try:
            used_layers = stage.GetUsedLayers()
            ck = (id(stage), len(used_layers))
        except Exception:
            used_layers = ()
            ck = (id(stage), 0)
        cached = self._stage_layer_dirs_cache.get(ck)
        if cached is not None:
            return cached
        dirs: List[str] = []
        seen: Set[str] = set()
        def _add_ld(layer: Any):
            try:
                rp = getattr(layer, "realPath", "") if layer else ""
                if rp:
                    d = os.path.normpath(os.path.dirname(rp))
                    if d and d not in seen:
                        seen.add(d)
                        dirs.append(d)
            except Exception as _exc:
                _LOGGER.debug("Layer directory extraction failed: %s", _exc)
        try:
            for layer in stage.GetLayerStack():
                _add_ld(layer)
        except Exception as _exc:
            _LOGGER.debug("Stage GetLayerStack failed: %s", _exc)
        for layer in used_layers:
            _add_ld(layer)
        try:
            _add_ld(stage.GetRootLayer())
        except Exception as _exc:
            _LOGGER.debug("Stage GetRootLayer failed: %s", _exc)
        self._stage_layer_dirs_cache[ck] = dirs
        return dirs

    @staticmethod
    def _collect_search_base_dirs(
        stage: Optional[Usd.Stage],
        attr: Optional[Any] = None,
        tc: Optional[Usd.TimeCode] = None,
        extra_dirs: Optional[List[str]] = None,
    ) -> List[str]:
        """Collects candidate filesystem directories in USD strength order (PropertyStack first)."""
        dirs: List[str] = []
        seen: Set[str] = set()

        def _add_layer_dir(layer: Any):
            try:
                rp = getattr(layer, "realPath", "") if layer else ""
                if rp:
                    d = os.path.normpath(os.path.dirname(rp))
                    if d and d not in seen:
                        seen.add(d)
                        dirs.append(d)
            except Exception as _exc:
                _LOGGER.debug("_collect_search_base_dirs layer skipped: %s", _exc)

        if attr is not None:
            try:
                eff_tc = tc if tc is not None else Usd.TimeCode.Default()
                for spec in attr.GetPropertyStack(eff_tc):
                    _add_layer_dir(getattr(spec, "layer", None))
            except Exception as _exc:
                _LOGGER.debug("PropertyStack directory inspection failed: %s", _exc)

        if stage is not None:
            try:
                for layer in stage.GetLayerStack():
                    _add_layer_dir(layer)
            except Exception as _exc:
                _LOGGER.debug("LayerStack inspection failed: %s", _exc)
            try:
                for layer in stage.GetUsedLayers():
                    _add_layer_dir(layer)
            except Exception as _exc:
                _LOGGER.debug("UsedLayers inspection failed: %s", _exc)
            try:
                _add_layer_dir(stage.GetRootLayer())
            except Exception as _exc:
                _LOGGER.debug("RootLayer inspection failed: %s", _exc)

        if extra_dirs:
            for ed in extra_dirs:
                if ed:
                    nd = os.path.normpath(ed)
                    if nd not in seen:
                        seen.add(nd)
                        dirs.append(nd)
        return dirs

    def resolve_udim_tiles(
        self,
        stage: Optional[Usd.Stage],
        asset_path_str: str,
        attr: Optional[Any] = None,
        tc: Optional[Usd.TimeCode] = None,
        extra_dirs: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[int, str]]:
        """Resolves an asset path relative to PropertyStack/stage layers, returning (primary_path, udim_tiles)."""
        if not asset_path_str:
            return "", {}
        clean_path = asset_path_str.replace("\\", "/")

        prop_dirs: List[str] = []
        if attr is not None:
            try:
                eff_tc = tc if tc is not None else Usd.TimeCode.Default()
                for spec in attr.GetPropertyStack(eff_tc):
                    lyr = getattr(spec, "layer", None)
                    rp = getattr(lyr, "realPath", "") if lyr else ""
                    if rp:
                        d = os.path.normpath(os.path.dirname(rp))
                        if d and d not in prop_dirs:
                            prop_dirs.append(d)
            except Exception as _exc:
                _LOGGER.debug("resolve_udim_tiles PropertyStack lookup failed: %s", _exc)

        extra_t = tuple(os.path.normpath(ed) for ed in extra_dirs if ed) if extra_dirs else ()
        res_key = (clean_path, tuple(prop_dirs), extra_t, id(stage) if stage is not None else 0)
        cached_res = self._udim_resolve_cache.get(res_key)
        if cached_res is not None:
            hit_c, tiles_c = cached_res
            if tiles_c:
                self._tex_udim_tiles[hit_c] = dict(tiles_c)
            return hit_c, dict(tiles_c)

        exists_cache = self._path_exists_cache
        def _fast_exists(p_s: str) -> bool:
            ex = exists_cache.get(p_s)
            if ex is None:
                ex = os.path.exists(p_s)
                exists_cache[p_s] = ex
            return ex

        def _check_path(p: str) -> Tuple[Optional[str], Dict[int, str]]:
            import re
            p_fwd = p.replace("\\", "/")
            if "<udim>" in p_fwd.lower():
                p_norm_udim = re.sub(r"<udim>", "<UDIM>", p_fwd, flags=re.IGNORECASE)
                tiles = self._expand_udim_pattern(p_norm_udim)
                if tiles:
                    primary = tiles.get(1001) or next(iter(tiles.values()))
                    return primary, tiles
                p1001 = os.path.normpath(p_norm_udim.replace("<UDIM>", "1001"))
                if _fast_exists(p1001):
                    return p1001, {1001: p1001}
                return None, {}
            np_p = os.path.normpath(p)
            if _fast_exists(np_p):
                return np_p, {}
            return None, {}

        if os.path.isabs(clean_path):
            hit, tiles = _check_path(clean_path)
            if hit:
                if tiles:
                    self._tex_udim_tiles[hit] = tiles
                self._udim_resolve_cache[res_key] = (hit, dict(tiles))
                return hit, tiles

        # Fast-path search order: PropertyStack dirs -> extra_dirs -> cached stage layers
        seen_dirs: Set[str] = set()
        for base_dir in prop_dirs:
            if base_dir not in seen_dirs:
                seen_dirs.add(base_dir)
                hit, tiles = _check_path(os.path.join(base_dir, clean_path))
                if hit:
                    if tiles:
                        self._tex_udim_tiles[hit] = tiles
                    self._udim_resolve_cache[res_key] = (hit, dict(tiles))
                    return hit, tiles

        for base_dir in extra_t:
            if base_dir not in seen_dirs:
                seen_dirs.add(base_dir)
                hit, tiles = _check_path(os.path.join(base_dir, clean_path))
                if hit:
                    if tiles:
                        self._tex_udim_tiles[hit] = tiles
                    self._udim_resolve_cache[res_key] = (hit, dict(tiles))
                    return hit, tiles

        for base_dir in self._get_cached_stage_layer_dirs(stage):
            if base_dir not in seen_dirs:
                seen_dirs.add(base_dir)
                hit, tiles = _check_path(os.path.join(base_dir, clean_path))
                if hit:
                    if tiles:
                        self._tex_udim_tiles[hit] = tiles
                    self._udim_resolve_cache[res_key] = (hit, dict(tiles))
                    return hit, tiles

        hit, tiles = _check_path(clean_path)
        if hit:
            abs_hit = os.path.abspath(hit)
            if tiles:
                self._tex_udim_tiles[abs_hit] = tiles
            self._udim_resolve_cache[res_key] = (abs_hit, dict(tiles))
            return abs_hit, tiles
        self._udim_resolve_cache[res_key] = (clean_path, {})
        return clean_path, {}

    def _resolve_asset_path(
        self,
        stage: Optional[Usd.Stage],
        asset_path_str: str,
        attr: Optional[Any] = None,
        tc: Optional[Usd.TimeCode] = None,
        extra_dirs: Optional[List[str]] = None,
    ) -> str:
        primary, _ = self.resolve_udim_tiles(stage, asset_path_str, attr=attr, tc=tc, extra_dirs=extra_dirs)
        return primary

    def _find_texture_file_with_channel(
        self,
        shader_in: Optional[UsdShade.Input],
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        visited: Optional[Set[str]] = None,
    ) -> Tuple[Optional[str], int]:
        """Recursively traverses upstream MaterialX / UsdShade connections to find an image file and selected channel (0..3 or -1)."""
        if not shader_in:
            return None, -1
        if visited is None:
            visited = set()

        conns = shader_in.GetConnectedSources()
        if not conns or not conns[0]:
            return None, -1

        _PORT_CH = {
            "outr": 0, "outx": 0, "r": 0, "x": 0,
            "outg": 1, "outy": 1, "g": 1, "y": 1,
            "outb": 2, "outz": 2, "b": 2, "z": 2,
            "outa": 3, "outw": 3, "a": 3, "w": 3,
        }

        for src_info in conns[0]:
            src_prim = src_info.source.GetPrim()
            src_name = str(getattr(src_info, "sourceName", "") or "")
            src_low = src_name.lower()
            prim_path_str = f"{src_prim.GetPath().pathString}:{src_name}"
            if prim_path_str in visited:
                continue
            visited.add(prim_path_str)

            if src_prim.IsA(UsdShade.NodeGraph):
                ng = UsdShade.NodeGraph(src_prim)
                out_port = ng.GetOutput(src_name) if src_name else None
                if not out_port:
                    outs = ng.GetOutputs()
                    out_port = outs[0] if outs else None
                if out_port:
                    found, ch = self._find_texture_file_with_channel(out_port, tc, stage, visited)
                    if found:
                        return found, ch

            s = UsdShade.Shader(src_prim)
            id_attr = s.GetIdAttr()
            iid = str(id_attr.Get() or "").lower() if id_attr else ""
            local_ch = -1
            if "separate" in iid:
                local_ch = _PORT_CH.get(src_low, -1)
            elif "extract" in iid:
                idx_in = s.GetInput("index")
                if idx_in:
                    try:
                        local_ch = max(0, min(3, int(float(idx_in.Get(tc) or 0))))
                    except Exception:
                        local_ch = 0
            elif "usduvtexture" in iid or "usd_uv_texture" in iid:
                local_ch = _PORT_CH.get(src_low, -1)

            for file_port in ("file", "filey", "filex", "filez"):
                file_in = s.GetInput(file_port)
                if file_in:
                    val = file_in.Get(tc)
                    if val is not None:
                        if isinstance(val, Sdf.AssetPath):
                            raw_resolved = val.resolvedPath or val.path
                        else:
                            raw_resolved = str(val)
                        if raw_resolved:
                            full_path, udim_tiles = self.resolve_udim_tiles(
                                stage, raw_resolved, attr=file_in.GetAttr(), tc=tc
                            )
                            if full_path and (os.path.exists(full_path) or bool(udim_tiles)):
                                cs_str = self._read_input_colorspace(s, file_in, tc)
                                if cs_str:
                                    self._tex_authored_cs[full_path] = cs_str
                                return full_path, local_ch

            # If not directly an image node, recursively traverse incoming shader inputs
            for in_name in ("in", "in1", "input", "tex", "image", "file", "displacement", "value1", "in2", "fg", "bg"):
                sub_in = s.GetInput(in_name)
                if sub_in:
                    found, sub_ch = self._find_texture_file_with_channel(sub_in, tc, stage, visited)
                    if found:
                        return found, (local_ch if local_ch >= 0 else sub_ch)

        return None, -1

    def _find_texture_file(
        self,
        shader_in: Optional[UsdShade.Input],
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        visited: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Recursively traverses upstream MaterialX / UsdShade shader connections to find an image file."""
        found, _ = self._find_texture_file_with_channel(shader_in, tc, stage, visited)
        return found

    def _get_bound_material(self, prim: Usd.Prim) -> Optional[UsdShade.Material]:
        """Resolves direct/collection material binding on prim, falling back to GeomSubset children."""
        try:
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if mat:
                return mat
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Subset):
                    sub_mat, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
                    if sub_mat:
                        return sub_mat
        except Exception as _exc:
            _LOGGER.debug("_get_bound_material failed on %s: %s", prim.GetPath(), _exc)
        return None

    @staticmethod
    def _resolve_disp_root_shader(
        disp_out: UsdShade.Output,
    ) -> Tuple[Optional[UsdShade.Shader], str]:
        """Resolves root displacement source prim (unwrapping NodeGraphs) -> (Shader, sourceName)."""
        conns = disp_out.GetConnectedSources() if disp_out else None
        if not conns or not conns[0]:
            return None, ""
        cur_prim = conns[0][0].source.GetPrim()
        cur_name = str(getattr(conns[0][0], "sourceName", "") or "")
        visited: Set[str] = set()
        for _ in range(16):
            if not cur_prim or not cur_prim.IsValid():
                return None, ""
            key = f"{cur_prim.GetPath().pathString}:{cur_name}"
            if key in visited:
                return None, ""
            visited.add(key)
            if cur_prim.IsA(UsdShade.NodeGraph):
                ng = UsdShade.NodeGraph(cur_prim)
                out_p = ng.GetOutput(cur_name) if cur_name else None
                if not out_p:
                    outs = ng.GetOutputs()
                    out_p = outs[0] if outs else None
                if not out_p:
                    return None, ""
                ng_conns = out_p.GetConnectedSources()
                if not ng_conns or not ng_conns[0]:
                    return None, ""
                cur_prim = ng_conns[0][0].source.GetPrim()
                cur_name = str(getattr(ng_conns[0][0], "sourceName", "") or "")
                continue
            return UsdShade.Shader(cur_prim), cur_name
        return None, ""

    @staticmethod
    def _format_sig_val(val: Any) -> str:
        if val is None:
            return "None"
        if isinstance(val, bool):
            return "1" if val else "0"
        if isinstance(val, int):
            return str(val)
        if isinstance(val, float):
            return f"{val:.7g}"
        if hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
            try:
                return "(" + ",".join(MaterialResolver._format_sig_val(v) for v in val) + ")"
            except Exception as _exc:
                _LOGGER.debug("_format_sig_val sequence fallback: %s", _exc)
        return str(val)

    @staticmethod
    def _file_stat_token(path: str) -> str:
        if not path:
            return ""
        try:
            st = os.stat(path)
            return f"{os.path.normpath(path)}@{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            return os.path.normpath(path)

    def _hash_displacement_port(
        self,
        port: Any,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        visited: Optional[Set[str]] = None,
        depth: int = 0,
    ) -> str:
        """Builds a deterministic signature for an entire upstream displacement subgraph."""
        if port is None or depth > 16:
            return ""
        if visited is None:
            visited = set()
        conns = port.GetConnectedSources() if hasattr(port, "GetConnectedSources") else None
        if not conns or not conns[0]:
            if hasattr(port, "Get"):
                v = port.Get(tc)
                if v is None:
                    v = port.Get(Usd.TimeCode.Default())
                return f"v:{self._format_sig_val(v)}"
            return ""

        src_info = conns[0][0]
        src_prim = src_info.source.GetPrim()
        src_name = str(getattr(src_info, "sourceName", "") or "")
        key = f"{src_prim.GetPath().pathString}:{src_name}"
        if key in visited:
            return f"cyc:{key}"
        next_visited = visited | {key}

        if src_prim.IsA(UsdShade.NodeGraph):
            ng = UsdShade.NodeGraph(src_prim)
            out_p = ng.GetOutput(src_name) if src_name else None
            if not out_p:
                outs = ng.GetOutputs()
                out_p = outs[0] if outs else None
            if out_p:
                return f"ng({key}):{self._hash_displacement_port(out_p, tc, stage, next_visited, depth + 1)}"
            return f"ng:{key}"

        sh = UsdShade.Shader(src_prim)
        id_attr = sh.GetIdAttr()
        sh_id = str(id_attr.Get() or "") if id_attr else ""
        parts = [f"id={sh_id}", f"out={src_name}"]
        for inp in sorted(sh.GetInputs(), key=lambda i: i.GetBaseName()):
            bname = str(inp.GetBaseName() or "")
            if inp.HasConnectedSource():
                sub = self._hash_displacement_port(inp, tc, stage, next_visited, depth + 1)
                parts.append(f"{bname}=[{sub}]")
            else:
                val = inp.Get(tc)
                if val is None:
                    val = inp.Get(Usd.TimeCode.Default())
                if val is None and bname not in ("file", "filex", "filey", "filez"):
                    continue
                if bname in ("file", "filex", "filey", "filez") and val is not None:
                    raw = (val.resolvedPath or val.path) if isinstance(val, Sdf.AssetPath) else str(val)
                    cs_str = self._read_input_colorspace(sh, inp, tc)
                    if raw:
                        full_path, tiles = self.resolve_udim_tiles(stage, raw, attr=inp.GetAttr(), tc=tc)
                        if tiles:
                            tile_sig = ",".join(
                                f"{tid}:{self._file_stat_token(tp)}" for tid, tp in sorted(tiles.items())
                            )
                            parts.append(f"{bname}=udim({tile_sig})@cs={cs_str}")
                        else:
                            parts.append(f"{bname}=file({self._file_stat_token(full_path)})@cs={cs_str}")
                    else:
                        parts.append(f"{bname}=empty@cs={cs_str}")
                else:
                    parts.append(f"{bname}={self._format_sig_val(val)}")
        return "|".join(parts)

    def has_displacement(self, prim: Usd.Prim, tc: Usd.TimeCode, stage: Optional[Usd.Stage]) -> Tuple[bool, str]:
        """Returns (True, signature_str) if prim's bound material has active non-zero displacement."""
        try:
            mat = self._get_bound_material(prim)
            if not mat:
                return False, ""
            disp_out = (
                mat.GetDisplacementOutput("mtlx")
                or mat.GetDisplacementOutput()
                or mat.GetOutput("mtlx:displacement")
                or mat.GetOutput("displacement")
            )
            if not disp_out:
                return False, ""
            conns = disp_out.GetConnectedSources()
            if not conns or not conns[0]:
                return False, ""

            root_sh, _ = self._resolve_disp_root_shader(disp_out)
            if root_sh is not None:
                id_attr = root_sh.GetIdAttr()
                iid = str(id_attr.Get() or "").lower() if id_attr else ""
                if "displacement" in iid:
                    # Early-out when displacement `scale == 0.0` (unconnected static zero)
                    s_in = root_sh.GetInput("scale")
                    if s_in and not s_in.HasConnectedSource():
                        sv = s_in.Get(tc)
                        if sv is None:
                            sv = s_in.Get(Usd.TimeCode.Default())
                        if sv is not None:
                            try:
                                smag = max(abs(float(x)) for x in sv) if hasattr(sv, "__len__") else abs(float(sv))
                                if smag <= 1e-7:
                                    return False, ""
                            except Exception as _exc:
                                _LOGGER.debug("Displacement scale check failed: %s", _exc)
                    # Early-out when displacement input is neither connected nor non-zero
                    d_in = root_sh.GetInput("displacement") or root_sh.GetInput("in")
                    if d_in is None:
                        return False, ""
                    if not d_in.HasConnectedSource():
                        dv = d_in.Get(tc)
                        if dv is None:
                            dv = d_in.Get(Usd.TimeCode.Default())
                        if dv is None:
                            return False, ""
                        try:
                            dmag = max(abs(float(x)) for x in dv) if hasattr(dv, "__len__") else abs(float(dv))
                            if dmag <= 1e-7:
                                return False, ""
                        except Exception as _exc:
                            _LOGGER.debug("Displacement magnitude check failed: %s", _exc)

            raw_sig = self._hash_displacement_port(disp_out, tc, stage)
            if not raw_sig:
                return False, ""
            digest = hashlib.blake2b(raw_sig.encode("utf-8"), digest_size=16).hexdigest()
            return True, f"{mat.GetPath().pathString}:{digest}"
        except Exception as _exc:
            _LOGGER.warning("get_displacement_signature failed on %s: %s", prim.GetPath(), _exc)
        return False, ""

    @staticmethod
    def _read_input_colorspace(shader: UsdShade.Shader, file_in: Optional[UsdShade.Input], tc: Usd.TimeCode) -> str:
        """Reads authored colorSpace or sourceColorSpace metadata from a shader file input."""
        try:
            if file_in:
                attr = file_in.GetAttr()
                if attr and attr.HasColorSpace():
                    cs_str = str(attr.GetColorSpace() or "").strip()
                    if cs_str:
                        return cs_str
            scs = shader.GetInput("sourceColorSpace")
            if scs:
                scs_v = scs.Get(tc)
                if scs_v:
                    return str(scs_v).strip()
        except Exception as _exc:
            _LOGGER.debug("Failed reading sourceColorSpace: %s", _exc)
        return ""

    @staticmethod
    def _resolve_scalar_tex_decode_srgb(info_id: str, cs_str: str, path: str) -> bool:
        """Determines whether sRGB->linear decoding applies to an image node per MaterialX/OCIO rules."""
        cm = ColorManager.get_instance()
        if cs_str:
            return not cm.is_linear_colorspace(cs_str)
        # Scalar float/vector data images default to linear unless explicit colorSpace is authored
        if "image_float" in info_id or "image_vector" in info_id:
            return False
        resolved = cm.resolve_file_colorspace(path)
        return not cm.is_linear_colorspace(resolved)

    @classmethod
    def _load_displacement_array(
        cls, path: str, channel: int = 0, decode_srgb: bool = False
    ) -> Optional[np.ndarray]:
        """Loads a displacement texture channel at native resolution (up to 8K) as float32."""
        try:
            st = os.stat(path)
            mtime_ns, fsize = int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            mtime_ns, fsize = 0, 0
        cache_key = f"{path}::{mtime_ns}::{fsize}::ch{int(channel)}::srgb{int(bool(decode_srgb))}"
        if cache_key in cls._disp_image_cache:
            return cls._disp_image_cache[cache_key]
        arr: Optional[np.ndarray] = None
        try:
            import OpenImageIO as oiio
            inp = oiio.ImageInput.open(path)
            if inp:
                spec = inp.spec()
                w, h, nch = int(spec.width), int(spec.height), int(spec.nchannels)
                px = inp.read_image("float")
                inp.close()
                if px is not None and w > 0 and h > 0:
                    if nch == 1:
                        arr = np.asarray(px, dtype=np.float32).reshape(h, w)
                    else:
                        ch_idx = max(0, min(int(channel), nch - 1))
                        arr = np.ascontiguousarray(px[:, :, ch_idx], dtype=np.float32)
        except Exception:
            arr = None

        if arr is None:
            try:
                from PIL import Image
                with Image.open(path) as im:
                    mode = str(getattr(im, "mode", "") or "")
                    if mode.startswith("I;16"):
                        arr = np.asarray(im, dtype=np.float32) / 65535.0
                    elif mode == "I":
                        raw_i = np.asarray(im, dtype=np.float32)
                        max_v = float(np.max(raw_i)) if raw_i.size > 0 else 0.0
                        denom = 65535.0 if max_v > 255.0 else (255.0 if max_v <= 255.0 else max(max_v, 1.0))
                        arr = raw_i / denom
                    elif mode == "F":
                        arr = np.asarray(im, dtype=np.float32)
                    elif int(channel) == 0:
                        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
                    else:
                        ch_idx = max(0, min(int(channel), 3))
                        arr = np.asarray(im.convert("RGBA"), dtype=np.float32)[:, :, ch_idx] / 255.0
            except Exception:
                arr = None

        if arr is not None:
            h, w = arr.shape
            if max(h, w) > 8192:
                try:
                    from PIL import Image
                    scale = 8192.0 / float(max(h, w))
                    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    resample = getattr(Image, "Resampling", Image).LANCZOS
                    arr = np.asarray(Image.fromarray(arr, mode="F").resize((tw, th), resample), dtype=np.float32)
                except Exception as _exc:
                    _LOGGER.warning("Displacement resize failed for %s: %s", path, _exc)
            if decode_srgb:
                c = np.maximum(arr, 0.0)
                arr = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)
            arr = np.ascontiguousarray(arr, dtype=np.float32)

        cls._disp_image_cache[cache_key] = arr
        return arr

    @staticmethod
    def _apply_uv_address_mode(coord: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        """Applies MaterialX uaddressmode/vaddressmode ('periodic'|'clamp'|'mirror'|'constant')."""
        m = str(mode or "periodic").lower()
        oob = np.zeros(len(coord), dtype=bool)
        if m == "clamp":
            return np.clip(coord, 0.0, 1.0), oob
        if m == "mirror":
            period = coord - 2.0 * np.floor(coord * 0.5)
            return np.where(period > 1.0, 2.0 - period, period), oob
        if m == "constant":
            oob = (coord < 0.0) | (coord > 1.0)
            return np.clip(coord, 0.0, 1.0), oob
        # 'periodic' (wrap cleanly; map exact upper integer boundary nicely inside [0, 1])
        return np.mod(coord, 1.0), oob

    @classmethod
    def _sample_2d_image(
        cls,
        img: np.ndarray,
        uvs: np.ndarray,
        u_mode: str = "periodic",
        v_mode: str = "periodic",
        default_val: float = 0.0,
    ) -> np.ndarray:
        """Bilinearly samples a 2D top-down float32 image with MaterialX address modes."""
        h, w = img.shape
        u_w, u_oob = cls._apply_uv_address_mode(uvs[:, 0], u_mode)
        v_w, v_oob = cls._apply_uv_address_mode(uvs[:, 1], v_mode)
        x = u_w * (w - 1)
        y = (1.0 - v_w) * (h - 1)
        x0 = np.clip(np.floor(x).astype(np.int32), 0, w - 1)
        y0 = np.clip(np.floor(y).astype(np.int32), 0, h - 1)
        x1 = (x0 + 1) % w if str(u_mode or "periodic").lower() == "periodic" else np.clip(x0 + 1, 0, w - 1)
        y1 = (y0 + 1) % h if str(v_mode or "periodic").lower() == "periodic" else np.clip(y0 + 1, 0, h - 1)
        fx = (x - x0).astype(np.float32)
        fy = (y - y0).astype(np.float32)
        s00 = img[y0, x0]
        s10 = img[y0, x1]
        s01 = img[y1, x0]
        s11 = img[y1, x1]
        res = (s00 * (1.0 - fx) + s10 * fx) * (1.0 - fy) + (s01 * (1.0 - fx) + s11 * fx) * fy
        if str(u_mode or "").lower() == "constant" or str(v_mode or "").lower() == "constant":
            oob = u_oob | v_oob
            if np.any(oob):
                res = np.where(oob, float(default_val), res).astype(np.float32)
        return res.astype(np.float32)

    @staticmethod
    def _channel_from_source_name(source_name: str, default_ch: int = 0) -> int:
        low = str(source_name or "").lower()
        if low.endswith(("g", "y")) or low in ("g", "y", "outg", "outy"):
            return 1
        if low.endswith(("b", "z")) or low in ("b", "z", "outb", "outz"):
            return 2
        if low.endswith(("a", "w")) or low in ("a", "w", "outa", "outw"):
            return 3
        if low.endswith(("r", "x")) or low in ("r", "x", "outr", "outx"):
            return 0
        return default_ch

    def _eval_mtlx_uv_input(
        self,
        shader_in: Optional[UsdShade.Input],
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        depth: int = 0,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Evaluates upstream texcoord / Place2D UV transforms into (N, 2) float32 UVs."""
        if not shader_in or depth > 16 or not shader_in.HasConnectedSource():
            return uvs
        conns = shader_in.GetConnectedSources()
        if not conns or not conns[0]:
            return uvs
        src_info = conns[0][0]
        src_prim = src_info.source.GetPrim()
        src_name = str(getattr(src_info, "sourceName", "") or "")
        if src_prim.IsA(UsdShade.NodeGraph):
            ng = UsdShade.NodeGraph(src_prim)
            out_p = ng.GetOutput(src_name) if src_name else (ng.GetOutputs()[0] if ng.GetOutputs() else None)
            return self._eval_mtlx_uv_input(out_p, tc, stage, uvs, depth + 1, positions=positions)
        sh = UsdShade.Shader(src_prim)
        id_attr = sh.GetIdAttr()
        iid = str(id_attr.Get() or "").lower() if id_attr else ""
        if "place2d" in iid:
            base_uv = self._eval_mtlx_uv_input(sh.GetInput("texcoord"), tc, stage, uvs, depth + 1, positions=positions)

            def _v2(name: str, default_xy: Tuple[float, float]) -> Tuple[float, float]:
                inp = sh.GetInput(name)
                if not inp:
                    return default_xy
                if inp.HasConnectedSource():
                    vx = float(np.mean(self._eval_mtlx_float_input(inp, tc, stage, uvs, default_xy[0], depth + 1, channel_hint=0, positions=positions)))
                    vy = float(np.mean(self._eval_mtlx_float_input(inp, tc, stage, uvs, default_xy[1], depth + 1, channel_hint=1, positions=positions)))
                    return vx, vy
                v = inp.Get(tc)
                if v is None:
                    v = inp.Get(Usd.TimeCode.Default())
                if v is None:
                    return default_xy
                try:
                    return (float(v[0]), float(v[1])) if hasattr(v, "__len__") else (float(v), float(v))
                except Exception:
                    return default_xy

            piv = _v2("pivot", (0.0, 0.0))
            sc = _v2("scale", (1.0, 1.0))
            off = _v2("offset", (0.0, 0.0))
            rot_arr = self._eval_mtlx_float_input(sh.GetInput("rotate"), tc, stage, uvs, 0.0, depth + 1, positions=positions)
            rot_rad = math.radians(float(np.mean(rot_arr)))
            op_order_in = sh.GetInput("operationorder")
            op_order = 0
            if op_order_in:
                ov = op_order_in.Get(tc)
                if ov is None:
                    ov = op_order_in.Get(Usd.TimeCode.Default())
                try:
                    op_order = 1 if (isinstance(ov, str) and "trs" in ov.lower()) or int(ov or 0) == 1 else 0
                except Exception:
                    op_order = 0
            sx = sc[0] if abs(sc[0]) > 1e-6 else 1.0
            sy = sc[1] if abs(sc[1]) > 1e-6 else 1.0
            ca, sa = math.cos(rot_rad), math.sin(rot_rad)
            dx = base_uv[:, 0] - piv[0]
            dy = base_uv[:, 1] - piv[1]
            if op_order == 0:
                dx = dx / sx
                dy = dy / sy
                rx = dx * ca - dy * sa - off[0] + piv[0]
                ry = dx * sa + dy * ca - off[1] + piv[1]
            else:
                dx = dx - off[0]
                dy = dy - off[1]
                rx = (dx * ca - dy * sa) / sx + piv[0]
                ry = (dx * sa + dy * ca) / sy + piv[1]
            return np.column_stack([rx, ry]).astype(np.float32)
        if "multiply" in iid or "add" in iid or "subtract" in iid:
            u1 = self._eval_mtlx_uv_input(sh.GetInput("in1"), tc, stage, uvs, depth + 1, positions=positions)
            in2 = sh.GetInput("in2")
            def2 = (1.0, 1.0) if "multiply" in iid else (0.0, 0.0)
            v2x = self._eval_mtlx_float_input(in2, tc, stage, uvs, def2[0], depth + 1, channel_hint=0, positions=positions)
            v2y = self._eval_mtlx_float_input(in2, tc, stage, uvs, def2[1], depth + 1, channel_hint=1, positions=positions)
            if "multiply" in iid:
                return np.column_stack([u1[:, 0] * v2x, u1[:, 1] * v2y]).astype(np.float32)
            if "add" in iid:
                return np.column_stack([u1[:, 0] + v2x, u1[:, 1] + v2y]).astype(np.float32)
            return np.column_stack([u1[:, 0] - v2x, u1[:, 1] - v2y]).astype(np.float32)
        return uvs

    def _eval_image_shader_channel(
        self,
        sh: UsdShade.Shader,
        info_id: str,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        channel: int,
        depth: int,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Evaluates ND_image_* or ND_tiledimage_* (including Place2D and <UDIM> tiles) for one channel."""
        file_in = sh.GetInput("file")
        val = file_in.Get(tc) if file_in else None
        if val is None and file_in:
            val = file_in.Get(Usd.TimeCode.Default())
        raw = (val.resolvedPath or val.path) if isinstance(val, Sdf.AssetPath) else (str(val) if val else "")
        full_path, udim_tiles = (
            self.resolve_udim_tiles(stage, raw, attr=file_in.GetAttr(), tc=tc)
            if (raw and file_in)
            else ("", {})
        )
        cs_str = self._read_input_colorspace(sh, file_in, tc) if file_in else ""
        cs_probe = full_path or (next(iter(udim_tiles.values())) if udim_tiles else "")
        decode_srgb = self._resolve_scalar_tex_decode_srgb(info_id, cs_str, cs_probe) if cs_probe else False
        def_val = 0.0
        def_in = sh.GetInput("default")
        if def_in:
            dv = def_in.Get(tc)
            if dv is None:
                dv = def_in.Get(Usd.TimeCode.Default())
            if dv is not None:
                try:
                    def_val = float(dv[max(0, min(int(channel), len(dv) - 1))]) if hasattr(dv, "__len__") else float(dv)
                except Exception as _exc:
                    _LOGGER.debug("Displacement image default value conversion failed: %s", _exc)
        eff_uvs = self._eval_mtlx_uv_input(
            sh.GetInput("texcoord") or sh.GetInput("st"), tc, stage, uvs, depth + 1, positions=positions
        )
        if "tiledimage" in info_id:
            tile_x = self._eval_mtlx_float_input(sh.GetInput("uvtiling"), tc, stage, uvs, 1.0, depth, channel_hint=0, positions=positions)
            tile_y = self._eval_mtlx_float_input(sh.GetInput("uvtiling"), tc, stage, uvs, 1.0, depth, channel_hint=1, positions=positions)
            off_x = self._eval_mtlx_float_input(sh.GetInput("uvoffset"), tc, stage, uvs, 0.0, depth, channel_hint=0, positions=positions)
            off_y = self._eval_mtlx_float_input(sh.GetInput("uvoffset"), tc, stage, uvs, 0.0, depth, channel_hint=1, positions=positions)
            eff_uvs = np.column_stack([eff_uvs[:, 0] * tile_x + off_x, eff_uvs[:, 1] * tile_y + off_y]).astype(np.float32)

        if udim_tiles:
            u_arr = eff_uvs[:, 0]
            v_arr = eff_uvs[:, 1]
            u_t = np.floor(u_arr).astype(np.int32)
            v_t = np.floor(v_arr).astype(np.int32)
            tile_ids = 1001 + u_t + 10 * v_t
            on_u_edge = (u_arr > 0.0) & (np.abs(u_arr - np.round(u_arr)) < 1e-6)
            if np.any(on_u_edge):
                for idx in np.flatnonzero(on_u_edge):
                    tid = int(tile_ids[idx])
                    ru = int(round(float(u_arr[idx])))
                    alt = 1001 + (ru - 1) + 10 * int(v_t[idx])
                    if tid not in udim_tiles and alt in udim_tiles:
                        u_t[idx] = ru - 1
                        tile_ids[idx] = alt
            on_v_edge = (v_arr > 0.0) & (np.abs(v_arr - np.round(v_arr)) < 1e-6)
            if np.any(on_v_edge):
                for idx in np.flatnonzero(on_v_edge):
                    tid = int(tile_ids[idx])
                    rv = int(round(float(v_arr[idx])))
                    alt = 1001 + int(u_t[idx]) + 10 * (rv - 1)
                    if tid not in udim_tiles and alt in udim_tiles:
                        v_t[idx] = rv - 1
                        tile_ids[idx] = alt
            out = np.full((len(eff_uvs),), def_val, dtype=np.float32)
            for tid in np.unique(tile_ids):
                tpath = udim_tiles.get(int(tid))
                if not tpath or not os.path.exists(tpath):
                    continue
                mask = (tile_ids == tid)
                img = self._load_displacement_array(tpath, channel=channel, decode_srgb=decode_srgb)
                if img is None:
                    continue
                local_uv = np.column_stack([eff_uvs[mask, 0] - u_t[mask], eff_uvs[mask, 1] - v_t[mask]]).astype(np.float32)
                out[mask] = self._sample_2d_image(img, local_uv, u_mode="clamp", v_mode="clamp", default_val=def_val)
            return out

        u_mode = str((sh.GetInput("uaddressmode").Get(tc) if sh.GetInput("uaddressmode") else None) or "periodic")
        v_mode = str((sh.GetInput("vaddressmode").Get(tc) if sh.GetInput("vaddressmode") else None) or "periodic")
        img = (
            self._load_displacement_array(full_path, channel=channel, decode_srgb=decode_srgb)
            if (full_path and os.path.exists(full_path))
            else None
        )
        if img is None:
            return np.full((len(eff_uvs),), def_val, dtype=np.float32)
        return self._sample_2d_image(img, eff_uvs, u_mode=u_mode, v_mode=v_mode, default_val=def_val)

    def _eval_mtlx_float_input(
        self,
        shader_in: Optional[UsdShade.Input],
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        default_val: float = 0.0,
        depth: int = 0,
        channel_hint: int = 0,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not shader_in or depth > 16:
            return np.full((len(uvs),), float(default_val), dtype=np.float32)
        conns = shader_in.GetConnectedSources()
        if conns and conns[0]:
            src_info = conns[0][0]
            src_prim = src_info.source.GetPrim()
            src_name = str(getattr(src_info, "sourceName", "") or "")
            return self._eval_mtlx_float_prim(
                src_prim,
                tc,
                stage,
                uvs,
                depth + 1,
                source_name=src_name,
                channel_hint=channel_hint,
                positions=positions,
            )
        val = shader_in.Get(tc)
        if val is None:
            val = shader_in.Get(Usd.TimeCode.Default())
        if val is not None:
            try:
                if hasattr(val, "__len__"):
                    ci = max(0, min(int(channel_hint), len(val) - 1))
                    return np.full((len(uvs),), float(val[ci]), dtype=np.float32)
                return np.full((len(uvs),), float(val), dtype=np.float32)
            except Exception as _exc:
                _LOGGER.debug("MaterialX float constant conversion failed: %s", _exc)
        return np.full((len(uvs),), float(default_val), dtype=np.float32)

    def _eval_mtlx_float_prim(
        self,
        shader_prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        depth: int = 0,
        source_name: str = "",
        channel_hint: int = 0,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if depth > 16 or not shader_prim or not shader_prim.IsValid():
            return np.zeros((len(uvs),), dtype=np.float32)

        # Unwrap NodeGraph boundary output connections cleanly
        if shader_prim.IsA(UsdShade.NodeGraph):
            ng = UsdShade.NodeGraph(shader_prim)
            out_port = ng.GetOutput(source_name) if source_name else None
            if not out_port:
                outs = ng.GetOutputs()
                out_port = outs[0] if outs else None
            if out_port:
                ng_conns = out_port.GetConnectedSources()
                if ng_conns and ng_conns[0]:
                    inner = ng_conns[0][0]
                    return self._eval_mtlx_float_prim(
                        inner.source.GetPrim(),
                        tc,
                        stage,
                        uvs,
                        depth + 1,
                        source_name=str(getattr(inner, "sourceName", "") or ""),
                        channel_hint=channel_hint,
                        positions=positions,
                    )

        sh = UsdShade.Shader(shader_prim)
        info_id = ""
        try:
            id_attr = sh.GetIdAttr()
            if id_attr:
                info_id = str(id_attr.Get() or "").lower()
        except Exception as _exc:
            _LOGGER.debug("Shader GetIdAttr failed on %s: %s", shader_prim.GetPath(), _exc)

        eff_ch = self._channel_from_source_name(source_name, channel_hint)

        file_in = sh.GetInput("file")
        if file_in:
            return self._eval_image_shader_channel(
                sh, info_id, tc, stage, uvs, eff_ch, depth, positions=positions
            )

        if any(k in info_id for k in ("unifiednoise3d", "noise3d", "fractal3d", "worleynoise3d", "cellnoise3d")):
            from usd_composer.renderer.procedural_mtlx import evaluate_3d_noise_points
            if positions is not None and len(positions) == len(uvs):
                px, py, pz = positions[:, 0], positions[:, 1], positions[:, 2]
            else:
                px = uvs[:, 0] * 4.0
                py = uvs[:, 1] * 4.0
                pz = (np.sin(uvs[:, 0] * np.pi * 2.0) * 0.5 + 0.5) * 2.0
            rgb = evaluate_3d_noise_points(sh, tc, stage, self, px, py, pz, min_abs_freq=0.0, clamp_nonneg=False)
            return np.ascontiguousarray(rgb[:, max(0, min(int(eff_ch), 2))], dtype=np.float32)

        if any(k in info_id for k in ("unifiednoise2d", "noise2d", "fractal2d", "worleynoise2d", "cellnoise2d")):
            from usd_composer.renderer.procedural_mtlx import evaluate_3d_noise_points
            eff_uvs = self._eval_mtlx_uv_input(sh.GetInput("texcoord"), tc, stage, uvs, depth + 1, positions=positions)
            rgb = evaluate_3d_noise_points(
                sh, tc, stage, self, eff_uvs[:, 0], eff_uvs[:, 1], np.zeros((len(eff_uvs),), dtype=np.float32),
                min_abs_freq=0.0, clamp_nonneg=False,
            )
            return np.ascontiguousarray(rgb[:, max(0, min(int(eff_ch), 2))], dtype=np.float32)

        if "checkerboard" in info_id:
            eff_uvs = self._eval_mtlx_uv_input(sh.GetInput("texcoord"), tc, stage, uvs, depth + 1, positions=positions)
            c1 = self._eval_mtlx_float_input(sh.GetInput("color1"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            c2 = self._eval_mtlx_float_input(sh.GetInput("color2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            rx = self._eval_mtlx_float_input(sh.GetInput("uvtiling"), tc, stage, uvs, 1.0, depth, channel_hint=0, positions=positions)
            ry = self._eval_mtlx_float_input(sh.GetInput("uvtiling"), tc, stage, uvs, 1.0, depth, channel_hint=1, positions=positions)
            ox = self._eval_mtlx_float_input(sh.GetInput("uvoffset"), tc, stage, uvs, 0.0, depth, channel_hint=0, positions=positions)
            oy = self._eval_mtlx_float_input(sh.GetInput("uvoffset"), tc, stage, uvs, 0.0, depth, channel_hint=1, positions=positions)
            cx = np.floor(eff_uvs[:, 0] * np.maximum(1.0, np.abs(rx)) + ox).astype(np.int64)
            cy = np.floor(eff_uvs[:, 1] * np.maximum(1.0, np.abs(ry)) + oy).astype(np.int64)
            return np.where((cx + cy) % 2 == 0, c1, c2).astype(np.float32)

        if "ramplr" in info_id or "ramptb" in info_id:
            eff_uvs = self._eval_mtlx_uv_input(sh.GetInput("texcoord"), tc, stage, uvs, depth + 1, positions=positions)
            if "ramplr" in info_id:
                vl = self._eval_mtlx_float_input(sh.GetInput("valuel"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
                vr = self._eval_mtlx_float_input(sh.GetInput("valuer"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
                t = np.clip(eff_uvs[:, 0], 0.0, 1.0)
                return (vl * (1.0 - t) + vr * t).astype(np.float32)
            vt = self._eval_mtlx_float_input(sh.GetInput("valuet"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            vb = self._eval_mtlx_float_input(sh.GetInput("valueb"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            t = np.clip(eff_uvs[:, 1], 0.0, 1.0)
            return (vb * (1.0 - t) + vt * t).astype(np.float32)

        if "separate" in info_id or "swizzle" in info_id or "convert" in info_id:
            return self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
        if "extract" in info_id:
            idx_v = 0
            idx_in = sh.GetInput("index")
            if idx_in:
                try:
                    iv = idx_in.Get(tc)
                    idx_v = max(0, min(3, int(float(iv if iv is not None else 0))))
                except Exception:
                    idx_v = 0
            return self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=idx_v, positions=positions)
        if "combine" in info_id:
            port_map = {0: "in1", 1: "in2", 2: "in3", 3: "in4"}
            return self._eval_mtlx_float_input(
                sh.GetInput(port_map.get(int(eff_ch), "in1")), tc, stage, uvs, 0.0, depth, channel_hint=0, positions=positions
            )
        if "luminance" in info_id:
            in_p = sh.GetInput("in")
            r = self._eval_mtlx_float_input(in_p, tc, stage, uvs, 0.0, depth, channel_hint=0, positions=positions)
            g = self._eval_mtlx_float_input(in_p, tc, stage, uvs, 0.0, depth, channel_hint=1, positions=positions)
            b = self._eval_mtlx_float_input(in_p, tc, stage, uvs, 0.0, depth, channel_hint=2, positions=positions)
            return (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
        if "constant" in info_id:
            return self._eval_mtlx_float_input(sh.GetInput("value"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
        if "displacement" in info_id:
            d_in = sh.GetInput("displacement") or sh.GetInput("in")
            d_val = self._eval_mtlx_float_input(d_in, tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            s_val = self._eval_mtlx_float_input(sh.GetInput("scale"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return d_val * s_val
        if "divide" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return a / np.where(np.abs(b) < 1e-7, 1.0, b)
        if "multiply" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return a * b
        if "add" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return a + b
        if "subtract" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return a - b
        if "_min_" in info_id or info_id == "min":
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return np.minimum(a, b)
        if "_max_" in info_id or info_id == "max":
            a = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return np.maximum(a, b)
        if "absval" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return np.abs(a)
        if "invert" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            amt = self._eval_mtlx_float_input(sh.GetInput("amount"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return amt - a
        if "contrast" in info_id:
            a = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            amt = self._eval_mtlx_float_input(sh.GetInput("amount"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            piv = self._eval_mtlx_float_input(sh.GetInput("pivot"), tc, stage, uvs, 0.5, depth, channel_hint=eff_ch, positions=positions)
            return (a - piv) * amt + piv
        if "mix" in info_id:
            fg = self._eval_mtlx_float_input(sh.GetInput("fg"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            bg = self._eval_mtlx_float_input(sh.GetInput("bg"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            m = self._eval_mtlx_float_input(sh.GetInput("mix"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return fg * m + bg * (1.0 - m)
        if "power" in info_id:
            p_in1 = sh.GetInput("in1") or sh.GetInput("in")
            a = self._eval_mtlx_float_input(p_in1, tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            b = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return np.power(np.maximum(a, 0.0), b)
        if "range" in info_id:
            x = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            inlow = self._eval_mtlx_float_input(sh.GetInput("inlow"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            inhigh = self._eval_mtlx_float_input(sh.GetInput("inhigh"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            gamma = self._eval_mtlx_float_input(sh.GetInput("gamma"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            outlow = self._eval_mtlx_float_input(sh.GetInput("outlow"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            outhigh = self._eval_mtlx_float_input(sh.GetInput("outhigh"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            denom = np.where(np.abs(inhigh - inlow) < 1e-7, 1.0, inhigh - inlow)
            t = (x - inlow) / denom
            doclamp = False
            dc_in = sh.GetInput("doclamp")
            if dc_in:
                dcv = dc_in.Get(tc)
                if dcv is not None:
                    doclamp = bool(dcv)
            if doclamp:
                t = np.clip(t, 0.0, 1.0)
            inv_gamma = 1.0 / np.maximum(gamma, 1e-4)
            t = np.sign(t) * np.power(np.abs(t), inv_gamma) if not doclamp else np.power(np.maximum(t, 0.0), inv_gamma)
            return outlow + t * (outhigh - outlow)
        if "remap" in info_id:
            x = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            inlow = self._eval_mtlx_float_input(sh.GetInput("inlow"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            inhigh = self._eval_mtlx_float_input(sh.GetInput("inhigh"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            outlow = self._eval_mtlx_float_input(sh.GetInput("outlow"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            outhigh = self._eval_mtlx_float_input(sh.GetInput("outhigh"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            denom = inhigh - inlow
            denom = np.where(np.abs(denom) < 1e-7, 1.0, denom)
            return outlow + (x - inlow) * (outhigh - outlow) / denom
        if "clamp" in info_id:
            x = self._eval_mtlx_float_input(sh.GetInput("in"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            low = self._eval_mtlx_float_input(sh.GetInput("low"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            high = self._eval_mtlx_float_input(sh.GetInput("high"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            return np.clip(x, low, high)
        if "ifgreater" in info_id:
            v1 = self._eval_mtlx_float_input(sh.GetInput("value1"), tc, stage, uvs, 1.0, depth, channel_hint=eff_ch, positions=positions)
            v2 = self._eval_mtlx_float_input(sh.GetInput("value2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            in1 = self._eval_mtlx_float_input(sh.GetInput("in1"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            in2 = self._eval_mtlx_float_input(sh.GetInput("in2"), tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
            return np.where(v1 > v2, in1, in2)

        for fallback_in in ("in", "in1", "input", "displacement"):
            sub = sh.GetInput(fallback_in)
            if sub:
                return self._eval_mtlx_float_input(sub, tc, stage, uvs, 0.0, depth, channel_hint=eff_ch, positions=positions)
        return np.zeros((len(uvs),), dtype=np.float32)

    def _get_displacement_source(
        self, prim: Usd.Prim
    ) -> Optional[Tuple[Usd.Prim, str]]:
        mat = self._get_bound_material(prim)
        if not mat:
            return None
        disp_out = (
            mat.GetDisplacementOutput("mtlx")
            or mat.GetDisplacementOutput()
            or mat.GetOutput("mtlx:displacement")
            or mat.GetOutput("displacement")
        )
        if not disp_out:
            return None
        conns = disp_out.GetConnectedSources()
        if not conns or not conns[0]:
            return None
        src_info = conns[0][0]
        return src_info.source.GetPrim(), str(getattr(src_info, "sourceName", "") or "")

    def is_vector_displacement(self, prim: Usd.Prim) -> bool:
        """Returns True if prim's bound material uses ND_displacement_vector3 (tangent-space XYZ displacement)."""
        try:
            src = self._get_displacement_source(prim)
            if not src:
                return False
            src_prim, src_name = src
            mat = self._get_bound_material(prim)
            disp_out = (
                mat.GetDisplacementOutput("mtlx")
                or mat.GetDisplacementOutput()
                or mat.GetOutput("mtlx:displacement")
                or mat.GetOutput("displacement")
            ) if mat else None
            root_sh, _ = self._resolve_disp_root_shader(disp_out) if disp_out else (None, "")
            sh = root_sh or UsdShade.Shader(src_prim)
            id_attr = sh.GetIdAttr()
            iid = str(id_attr.Get() or "").lower() if id_attr else ""
            if "displacement_vector3" in iid:
                return True
            if "displacement" in iid:
                d_in = sh.GetInput("displacement") or sh.GetInput("in")
                if d_in:
                    tname = str(d_in.GetTypeName() or "").lower()
                    if "3" in tname:
                        return True
        except Exception:
            pass
        return False

    def evaluate_displacement(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        positions: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Evaluates bound MaterialX / UsdPreviewSurface scalar displacement (N,) at UVs/positions."""
        try:
            src = self._get_displacement_source(prim)
            if not src:
                return None
            src_prim, src_name = src
            return self._eval_mtlx_float_prim(
                src_prim, tc, stage, uvs, 0, source_name=src_name, positions=positions
            )
        except Exception:
            return None

    def evaluate_displacement_vector(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        uvs: np.ndarray,
        positions: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Evaluates bound ND_displacement_vector3 (N, 3) in (dPdu, dPdv, N) tangent space."""
        try:
            src = self._get_displacement_source(prim)
            if not src:
                return None
            src_prim, src_name = src
            x = self._eval_mtlx_float_prim(src_prim, tc, stage, uvs, 0, source_name=src_name, channel_hint=0, positions=positions)
            y = self._eval_mtlx_float_prim(src_prim, tc, stage, uvs, 0, source_name=src_name, channel_hint=1, positions=positions)
            z = self._eval_mtlx_float_prim(src_prim, tc, stage, uvs, 0, source_name=src_name, channel_hint=2, positions=positions)
            return np.column_stack([x, y, z]).astype(np.float32)
        except Exception:
            return None

    def compile_material(
        self, prim: Usd.Prim, tc: Usd.TimeCode, stage: Optional[Usd.Stage] = None
    ) -> CompiledMaterialIR:
        """Compiles MaterialX / OpenPBR / UsdPreviewSurface into unified CompiledMaterialIR in 1 pass."""
        return MaterialCompiler.compile_prim(self, prim, tc, stage)

    def resolve_materialx_adjustments(
        self, prim: Usd.Prim, tc: Usd.TimeCode
    ) -> Tuple[float, Tuple[float, float, float, float], float, Tuple[float, float, float, float], float, bool]:
        """Extracts MaterialX chain modifiers via MaterialCompiler IR."""
        ir = MaterialCompiler.compile_prim(self, prim, tc, prim.GetStage() if prim else None)
        return (
            ir.normal_scale,
            ir.base_remap,
            ir.base_gamma,
            ir.rough_remap,
            ir.rough_gamma,
            ir.rough_gamma_encode,
        )

    def resolve_physical_surface_params(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage] = None,
        base_color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
    ) -> Dict[str, Any]:
        """Extracts dielectric refraction, transmission, opacity, cutout, and SSS via MaterialCompiler IR."""
        ir = MaterialCompiler.compile_prim(self, prim, tc, stage)
        sss_col = ir.subsurface_color
        if ir.subsurface <= 0.0 and ir.shader_model == "display_color":
            sss_col = (float(base_color[0]), float(base_color[1]), float(base_color[2]))
        return {
            "opacity": float(ir.opacity),
            "opacity_tex_path": ir.opacity_tex_path,
            "alpha_cutout": bool(ir.alpha_cutout),
            "ior": float(ir.ior),
            "transmission": float(ir.transmission),
            "transmission_color": tuple(ir.transmission_color),
            "transmission_depth": float(ir.transmission_depth),
            "thin_walled": bool(ir.thin_walled),
            "subsurface": float(ir.subsurface),
            "subsurface_color": tuple(sss_col),
            "subsurface_radius": tuple(ir.subsurface_radius),
            "subsurface_anisotropy": float(ir.subsurface_anisotropy),
        }

    def _resolve_material_and_textures(
        self, prim: Usd.Prim, tc: Usd.TimeCode, stage: Optional[Usd.Stage]
    ) -> Tuple[Tuple[float, float, float], float, float, Optional[str], Optional[str], Optional[str], Optional[str]]:
        """Parses bound MaterialX / UsdPreviewSurface via MaterialCompiler IR."""
        ir = MaterialCompiler.compile_prim(self, prim, tc, stage)
        eff_bc = (
            float(ir.base_color[0]) * float(ir.base_weight),
            float(ir.base_color[1]) * float(ir.base_weight),
            float(ir.base_color[2]) * float(ir.base_weight),
        )
        return (
            eff_bc,
            float(ir.roughness),
            float(ir.metallic),
            ir.diffuse_tex_path,
            ir.normal_tex_path,
            ir.roughness_tex_path,
            ir.metallic_tex_path,
        )


def compute_world_aabb_static(l_min: np.ndarray, l_max: np.ndarray, mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Transforms a local AABB (min, max) by a 4x4 row-major transform matrix into a world AABB."""
    corners = np.array([
        [l_min[0], l_min[1], l_min[2], 1.0],
        [l_max[0], l_min[1], l_min[2], 1.0],
        [l_min[0], l_max[1], l_min[2], 1.0],
        [l_max[0], l_max[1], l_min[2], 1.0],
        [l_min[0], l_min[1], l_max[2], 1.0],
        [l_max[0], l_min[1], l_max[2], 1.0],
        [l_min[0], l_max[1], l_max[2], 1.0],
        [l_max[0], l_max[1], l_max[2], 1.0],
    ], dtype=np.float64)
    world_corners = corners @ mat
    pts = world_corners[:, :3]
    return np.min(pts, axis=0), np.max(pts, axis=0)


class GprimBatchExtractor:
    """Extracts RenderPrimBatch for UsdGeom.Gprim (Mesh & procedural primitives)."""

    default_subdiv_level: int = 0  # 0 = Off in OpenGL; -1 = Auto (2 in RTX on subD meshes, 0 in OpenGL)
    default_auto_subdiv_active: bool = False
    default_auto_subdiv_budget_ok: bool = True
    default_enable_displacement: bool = True
    default_displacement_scale: float = 1.0
    default_adaptive_displacement: bool = True
    default_stage_meters_per_unit: float = 1.0

    def __init__(
        self,
        material_resolver: MaterialResolver,
        mesh_cache: Dict,
        compute_world_aabb_fn=None,
        skel_evaluator: Optional[SkelEvaluator] = None,
        subdiv_level: Optional[int] = None,
        enable_displacement: Optional[bool] = None,
        displacement_scale: Optional[float] = None,
        adaptive_displacement: Optional[bool] = None,
        cpp_meshes: Optional[Dict[str, Dict[str, Any]]] = None,
        stage_meters_per_unit: Optional[float] = None,
    ):
        self._material_resolver = material_resolver
        self.mesh_cache = mesh_cache
        self._compute_world_aabb = compute_world_aabb_fn or compute_world_aabb_static
        self._skel_evaluator = skel_evaluator
        self.subdiv_level = self.default_subdiv_level if subdiv_level is None else int(subdiv_level)
        self.enable_displacement = self.default_enable_displacement if enable_displacement is None else bool(enable_displacement)
        self.displacement_scale = self.default_displacement_scale if displacement_scale is None else float(displacement_scale)
        self.adaptive_displacement = self.default_adaptive_displacement if adaptive_displacement is None else bool(adaptive_displacement)
        self._cpp_meshes = cpp_meshes
        self.stage_meters_per_unit = (
            self.default_stage_meters_per_unit
            if stage_meters_per_unit is None
            else max(1e-4, min(100.0, float(stage_meters_per_unit)))
        )
        self._cpp_proto_fp_cache: Dict[int, Tuple[Any, ...]] = {}
        self._has_auto_subdiv_candidates: bool = False

    def _resolve_material_and_textures(self, prim: Usd.Prim, tc: Usd.TimeCode, stage: Optional[Usd.Stage]):
        return self._material_resolver._resolve_material_and_textures(prim, tc, stage)

    def compute_world_aabb(self, l_min: np.ndarray, l_max: np.ndarray, mat: np.ndarray):
        return self._compute_world_aabb(l_min, l_max, mat)

    @staticmethod
    def _read_uv_primvar(
        primvars_api: "UsdGeom.PrimvarsAPI",
        names: Tuple[str, ...],
        tc: Usd.TimeCode,
    ) -> Tuple[Optional[np.ndarray], bool]:
        for name in names:
            pv = primvars_api.GetPrimvar(name)
            if pv and pv.HasValue():
                vals = pv.ComputeFlattened(tc)
                if vals and len(vals) > 0:
                    is_fv = False
                    try:
                        is_fv = (str(pv.GetInterpolation() or "") == UsdGeom.Tokens.faceVarying)
                    except Exception:
                        is_fv = False
                    return np.asarray(vals, dtype=np.float32), is_fv
        return None, False

    @staticmethod
    def _uv_array_sig(arr: Optional[np.ndarray], is_fv: bool) -> Optional[Tuple]:
        if arr is None or len(arr) == 0:
            return None
        n = int(len(arr))
        mid = n // 2
        return (
            n,
            bool(is_fv),
            round(float(arr[0][0]), 4),
            round(float(arr[0][1]), 4),
            round(float(arr[mid][0]), 4),
            round(float(arr[mid][1]), 4),
            round(float(arr[-1][0]), 4),
            round(float(arr[-1][1]), 4),
        )

    @staticmethod
    def _map_uv_array(
        raw_uv_np: Optional[np.ndarray],
        is_fv: bool,
        n_pts: int,
        n_indices: int,
        tri_idx_np: np.ndarray,
        fv_map_idx: np.ndarray,
    ) -> Optional[np.ndarray]:
        if raw_uv_np is None or len(raw_uv_np) == 0:
            return None
        if is_fv and len(raw_uv_np) == n_indices:
            return raw_uv_np[fv_map_idx]
        if (not is_fv) and len(raw_uv_np) == n_pts:
            return raw_uv_np[tri_idx_np]
        if len(raw_uv_np) == n_indices:
            return raw_uv_np[fv_map_idx]
        if len(raw_uv_np) == n_pts:
            return raw_uv_np[tri_idx_np]
        return None

    @staticmethod
    def _apply_boundary_vertex_rules(
        pts_np: np.ndarray,
        v_sm: np.ndarray,
        bnd_u: np.ndarray,
        bnd_v: np.ndarray,
        edge_valence: np.ndarray,
        interpolate_boundary: str = "edgeAndCorner",
    ) -> np.ndarray:
        """Applies OpenSubdiv interpolateBoundary 1D spline & corner pinning on boundary vertices."""
        if len(bnd_u) == 0:
            return v_sm
        n_v = len(pts_np)
        mode = str(interpolate_boundary or "edgeAndCorner").lower()
        bnd_deg = np.bincount(bnd_u, minlength=n_v) + np.bincount(bnd_v, minlength=n_v)
        bnd_mask = bnd_deg > 0
        if not np.any(bnd_mask):
            return v_sm
        if mode == "none":
            v_sm[bnd_mask] = pts_np[bnd_mask]
            return v_sm
        bnd_sum = np.zeros_like(pts_np)
        for c_idx in range(3):
            bnd_sum[:, c_idx] = (
                np.bincount(bnd_u, weights=pts_np[bnd_v, c_idx], minlength=n_v)
                + np.bincount(bnd_v, weights=pts_np[bnd_u, c_idx], minlength=n_v)
            )
        smooth_mask = (bnd_deg == 2)
        if mode == "edgeandcorner":
            smooth_mask &= (edge_valence >= 3)
        if np.any(smooth_mask):
            v_sm[smooth_mask] = 0.75 * pts_np[smooth_mask] + 0.125 * bnd_sum[smooth_mask]
        pin_mask = bnd_mask & (~smooth_mask)
        if np.any(pin_mask):
            v_sm[pin_mask] = pts_np[pin_mask]
        return v_sm

    @staticmethod
    def _triangulate_mesh_arrays(
        counts_np: np.ndarray, indices_np: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Triangulates pure tri/quad, mixed [3,4], or arbitrary n-gon meshes cleanly.

        Returns (tri_idx_np, wire_idx_np, fv_map_idx) where fv_map_idx maps each output
        triangle corner back to its index in indices_np.
        """
        counts_len = len(counts_np)
        if counts_len == 0:
            return None
        if _NATIVE is not None and counts_len >= 64:
            t_idx, w_idx, fv_m = _NATIVE.triangulate_mesh_arrays(
                np.ascontiguousarray(counts_np, dtype=np.int32),
                np.ascontiguousarray(indices_np, dtype=np.int32),
            )
            if len(t_idx) == 0:
                return None
            return t_idx, w_idx, fv_m
        is_pure_tris = bool(np.all(counts_np == 3)) and (len(indices_np) == counts_len * 3)
        is_pure_quads = bool(np.all(counts_np == 4)) and (len(indices_np) == counts_len * 4)
        if is_pure_tris:
            tris = indices_np.reshape(-1, 3)
            wire_idx = np.column_stack([tris[:, 0], tris[:, 1], tris[:, 1], tris[:, 2], tris[:, 2], tris[:, 0]]).ravel()
            fv_map = np.arange(len(indices_np), dtype=np.int32)
            return indices_np, wire_idx, fv_map
        if is_pure_quads:
            quads = indices_np.reshape(-1, 4)
            tri_idx = np.column_stack([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 0], quads[:, 2], quads[:, 3]]).ravel()
            wire_idx = np.column_stack([
                quads[:, 0], quads[:, 1], quads[:, 1], quads[:, 2],
                quads[:, 2], quads[:, 3], quads[:, 3], quads[:, 0],
            ]).ravel()
            fv_q = np.arange(len(indices_np), dtype=np.int32).reshape(-1, 4)
            fv_map = np.column_stack([fv_q[:, 0], fv_q[:, 1], fv_q[:, 2], fv_q[:, 0], fv_q[:, 2], fv_q[:, 3]]).ravel()
            return tri_idx, wire_idx, fv_map
        if bool(np.all((counts_np == 3) | (counts_np == 4))) and int(np.sum(counts_np)) == len(indices_np):
            offsets = np.empty(counts_len, dtype=np.int32)
            offsets[0] = 0
            if counts_len > 1:
                np.cumsum(counts_np[:-1], out=offsets[1:])
            tri_off = offsets[counts_np == 3]
            q_off = offsets[counts_np == 4]
            tri_parts, wire_parts, fv_parts = [], [], []
            if len(tri_off) > 0:
                t0, t1, t2 = indices_np[tri_off], indices_np[tri_off + 1], indices_np[tri_off + 2]
                tri_parts.append(np.column_stack([t0, t1, t2]).ravel())
                wire_parts.append(np.column_stack([t0, t1, t1, t2, t2, t0]).ravel())
                fv_parts.append(np.column_stack([tri_off, tri_off + 1, tri_off + 2]).ravel())
            if len(q_off) > 0:
                q0, q1, q2, q3 = indices_np[q_off], indices_np[q_off + 1], indices_np[q_off + 2], indices_np[q_off + 3]
                tri_parts.append(np.column_stack([q0, q1, q2, q0, q2, q3]).ravel())
                wire_parts.append(np.column_stack([q0, q1, q1, q2, q2, q3, q3, q0]).ravel())
                fv_parts.append(np.column_stack([q_off, q_off + 1, q_off + 2, q_off, q_off + 2, q_off + 3]).ravel())
            tri_idx = np.concatenate(tri_parts) if len(tri_parts) > 1 else tri_parts[0]
            wire_idx = np.concatenate(wire_parts) if len(wire_parts) > 1 else wire_parts[0]
            fv_map = np.concatenate(fv_parts) if len(fv_parts) > 1 else fv_parts[0]
            return tri_idx, wire_idx, fv_map

        tri_idx_l, wire_idx_l, fv_map_l = [], [], []
        offset = 0
        for c in counts_np:
            c_int = int(c)
            if c_int >= 3:
                face_inds = indices_np[offset:offset + c_int]
                v0 = int(face_inds[0])
                for k in range(1, c_int - 1):
                    tri_idx_l.extend([v0, int(face_inds[k]), int(face_inds[k + 1])])
                    fv_map_l.extend([offset, offset + k, offset + k + 1])
                for k in range(c_int):
                    wire_idx_l.extend([int(face_inds[k]), int(face_inds[(k + 1) % c_int])])
            offset += c_int
        if not tri_idx_l:
            return None
        return (
            np.array(tri_idx_l, dtype=np.int32),
            np.array(wire_idx_l, dtype=np.int32),
            np.array(fv_map_l, dtype=np.int32),
        )

    @staticmethod
    def _compute_tri_and_angle_normals(
        pts_np: np.ndarray, tri_idx_np: np.ndarray, is_left_handed: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes unit triangle normals, per-face-vertex flat normals, and angle-weighted welded vertex normals."""
        if _NATIVE is not None and len(tri_idx_np) >= 3 and len(pts_np) > 0:
            return _NATIVE.compute_tri_and_angle_normals(
                np.ascontiguousarray(pts_np, dtype=np.float32),
                np.ascontiguousarray(tri_idx_np, dtype=np.int32),
                bool(is_left_handed),
            )
        tris = tri_idx_np.reshape(-1, 3)
        v0 = pts_np[tris[:, 0]]
        v1 = pts_np[tris[:, 1]]
        v2 = pts_np[tris[:, 2]]
        e01 = v1 - v0
        e02 = v2 - v0
        e12 = v2 - v1

        fn_raw = np.cross(e01, e02)
        if is_left_handed:
            fn_raw = -fn_raw
        fn_len = np.sqrt(fn_raw[:, 0] ** 2 + fn_raw[:, 1] ** 2 + fn_raw[:, 2] ** 2)[:, None]
        safe_fn_len = np.where(fn_len < 1e-12, 1.0, fn_len)
        fn = (fn_raw / safe_fn_len).astype(np.float32)
        flat_norms = np.repeat(fn, 3, axis=0).astype(np.float32)

        def _norm_vecs(vec: np.ndarray) -> np.ndarray:
            ln = np.sqrt(vec[:, 0] ** 2 + vec[:, 1] ** 2 + vec[:, 2] ** 2)[:, None]
            return vec / np.where(ln < 1e-12, 1.0, ln)

        u01 = _norm_vecs(e01)
        u02 = _norm_vecs(e02)
        u12 = _norm_vecs(e12)
        ang0 = np.arccos(np.clip(np.sum(u01 * u02, axis=1), -1.0, 1.0))
        ang1 = np.arccos(np.clip(np.sum((-u01) * u12, axis=1), -1.0, 1.0))
        ang2 = np.maximum(np.pi - ang0 - ang1, 0.0)
        weights = np.column_stack([ang0, ang1, ang2]).ravel().astype(np.float64)

        n_pts = len(pts_np)
        w_norms = flat_norms.astype(np.float64) * weights[:, None]
        v_norms = np.column_stack([
            np.bincount(tri_idx_np, weights=w_norms[:, 0], minlength=n_pts),
            np.bincount(tri_idx_np, weights=w_norms[:, 1], minlength=n_pts),
            np.bincount(tri_idx_np, weights=w_norms[:, 2], minlength=n_pts),
        ]).astype(np.float32)
        v_len = np.sqrt(v_norms[:, 0] ** 2 + v_norms[:, 1] ** 2 + v_norms[:, 2] ** 2)[:, None]
        bad = v_len[:, 0] < 1e-8
        if np.any(bad):
            fb = np.column_stack([
                np.bincount(tri_idx_np, weights=flat_norms[:, 0], minlength=n_pts),
                np.bincount(tri_idx_np, weights=flat_norms[:, 1], minlength=n_pts),
                np.bincount(tri_idx_np, weights=flat_norms[:, 2], minlength=n_pts),
            ]).astype(np.float32)
            v_norms[bad] = fb[bad]
            v_len = np.sqrt(v_norms[:, 0] ** 2 + v_norms[:, 1] ** 2 + v_norms[:, 2] ** 2)[:, None]
        v_len[v_len < 1e-8] = 1.0
        v_norms_unit = (v_norms / v_len).astype(np.float32)
        return fn, flat_norms, v_norms_unit

    @staticmethod
    def _subdivide_tris_step(
        pts_np: np.ndarray,
        tris: np.ndarray,
        fv_uvs: Optional[np.ndarray],
        smooth_loop: bool = True,
        interpolate_boundary: str = "edgeAndCorner",
        topo_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Vectorized 1-level 4-to-1 triangle subdivision (Loop / midpoint with boundary preservation)."""
        n_v = len(pts_np)
        n_f = len(tris)
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]

        u_a = np.concatenate([i0, i1, i2])
        u_b = np.concatenate([i1, i2, i0])
        opp_c = np.concatenate([i2, i0, i1])

        e_min = np.minimum(u_a, u_b).astype(np.int64)
        e_max = np.maximum(u_a, u_b).astype(np.int64)
        e_keys = (e_min << 32) | e_max
        uniq_keys, inv_edge = np.unique(e_keys, return_inverse=True)
        n_e = len(uniq_keys)

        e_mid = 0.5 * (pts_np[u_a] + pts_np[u_b])
        if smooth_loop:
            e_cnt = np.bincount(inv_edge, minlength=n_e).astype(np.float32)
            ab_sum = np.column_stack([
                np.bincount(inv_edge, weights=pts_np[u_a, 0] + pts_np[u_b, 0], minlength=n_e),
                np.bincount(inv_edge, weights=pts_np[u_a, 1] + pts_np[u_b, 1], minlength=n_e),
                np.bincount(inv_edge, weights=pts_np[u_a, 2] + pts_np[u_b, 2], minlength=n_e),
            ]).astype(np.float32) / np.maximum(e_cnt[:, None], 1.0)
            opp_sum = np.column_stack([
                np.bincount(inv_edge, weights=pts_np[opp_c, 0], minlength=n_e),
                np.bincount(inv_edge, weights=pts_np[opp_c, 1], minlength=n_e),
                np.bincount(inv_edge, weights=pts_np[opp_c, 2], minlength=n_e),
            ]).astype(np.float32)
            e_pts = np.where(
                (e_cnt[:, None] > 1.5) & (e_cnt[:, None] < 2.5),
                0.375 * ab_sum + 0.125 * opp_sum,
                0.5 * ab_sum,
            ).astype(np.float32)

            eu = (uniq_keys >> 32).astype(np.int32)
            ev = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
            val = (np.bincount(eu, minlength=n_v) + np.bincount(ev, minlength=n_v)).astype(np.int32)
            nbr_sum = np.zeros_like(pts_np)
            for c_idx in range(3):
                nbr_sum[:, c_idx] = (
                    np.bincount(eu, weights=pts_np[ev, c_idx], minlength=n_v)
                    + np.bincount(ev, weights=pts_np[eu, c_idx], minlength=n_v)
                )
            v_sm = pts_np.copy()
            mask = val >= 3
            if np.any(mask):
                n_val = val[mask].astype(np.float32)
                beta = np.where(n_val == 3.0, 3.0 / 16.0, 3.0 / (8.0 * n_val))[:, None]
                v_sm[mask] = (1.0 - n_val[:, None] * beta) * pts_np[mask] + beta * nbr_sum[mask]
            is_bnd = e_cnt < 1.5
            v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
                pts_np, v_sm, eu[is_bnd], ev[is_bnd], val, interpolate_boundary=interpolate_boundary
            )
            if topo_out is not None:
                topo_out.append({
                    "kind": "tri", "smooth": True, "u_a": u_a, "u_b": u_b, "opp_c": opp_c,
                    "inv_edge": inv_edge, "n_e": n_e, "e_cnt": e_cnt, "eu": eu, "ev": ev,
                    "val": val, "mask": mask, "is_bnd": is_bnd, "ib": interpolate_boundary,
                })
        else:
            first_occ = np.zeros(n_e, dtype=np.int32)
            first_occ[inv_edge] = np.arange(len(inv_edge), dtype=np.int32)
            e_pts = e_mid[first_occ].astype(np.float32)
            v_sm = pts_np
            if topo_out is not None:
                topo_out.append({
                    "kind": "tri", "smooth": False, "u_a": u_a, "u_b": u_b, "first_occ": first_occ,
                })

        new_pts = np.vstack([v_sm, e_pts]).astype(np.float32)
        m01 = n_v + inv_edge[0:n_f].astype(np.int32)
        m12 = n_v + inv_edge[n_f:2 * n_f].astype(np.int32)
        m20 = n_v + inv_edge[2 * n_f:3 * n_f].astype(np.int32)

        t0 = np.column_stack([i0, m01, m20])
        t1 = np.column_stack([m01, i1, m12])
        t2 = np.column_stack([m20, m12, i2])
        t3 = np.column_stack([m01, m12, m20])
        new_tris = np.vstack([t0, t1, t2, t3]).astype(np.int32)

        new_fv_uvs = None
        if fv_uvs is not None and len(fv_uvs) == n_f * 3:
            uv_t = fv_uvs.reshape(n_f, 3, 2)
            u0, u1, u2 = uv_t[:, 0], uv_t[:, 1], uv_t[:, 2]
            um01 = 0.5 * (u0 + u1)
            um12 = 0.5 * (u1 + u2)
            um20 = 0.5 * (u2 + u0)
            uv0 = np.stack([u0, um01, um20], axis=1)
            uv1 = np.stack([um01, u1, um12], axis=1)
            uv2 = np.stack([um20, um12, u2], axis=1)
            uv3 = np.stack([um01, um12, um20], axis=1)
            new_fv_uvs = np.vstack([uv0, uv1, uv2, uv3]).reshape(-1, 2).astype(np.float32)

        return new_pts, new_tris, new_fv_uvs

    @staticmethod
    def _subdivide_fvar_uvs_catmull_clark(
        fv_uvs: Optional[np.ndarray],
        indices_np: np.ndarray,
        face_ids: np.ndarray,
        counts_np: np.ndarray,
        next_c: np.ndarray,
        prev_c: np.ndarray,
        inv_cnt: np.ndarray,
        catmull_clark: bool = True,
        fvar_linear_mode: str = "cornersPlus1",
    ) -> Optional[np.ndarray]:
        """OpenSubdiv-parity Catmull-Clark face-varying UV subdivision (zero affine distortion on flat areas)."""
        m_corners = len(indices_np)
        n_f = len(counts_np)
        if fv_uvs is None or len(fv_uvs) != m_corners or m_corners == 0:
            return None
        if _NATIVE is not None and m_corners >= 64:
            return _NATIVE.subdivide_fvar_uvs_cc(
                np.ascontiguousarray(fv_uvs, dtype=np.float32),
                np.ascontiguousarray(indices_np, dtype=np.int32),
                np.ascontiguousarray(face_ids, dtype=np.int32),
                np.ascontiguousarray(counts_np, dtype=np.int32),
                np.ascontiguousarray(next_c, dtype=np.int32),
                np.ascontiguousarray(prev_c, dtype=np.int32),
                bool(catmull_clark),
                str(fvar_linear_mode or "cornersPlus1"),
            )

        u_f = (
            np.column_stack([
                np.bincount(face_ids, weights=fv_uvs[:, 0], minlength=n_f),
                np.bincount(face_ids, weights=fv_uvs[:, 1], minlength=n_f),
            ]).astype(np.float32) * inv_cnt
        )

        mode = str(fvar_linear_mode or "cornersPlus1").lower()
        if (not catmull_clark) or mode == "all":
            u_next = 0.5 * (fv_uvs + fv_uvs[next_c])
            u_prev = 0.5 * (fv_uvs + fv_uvs[prev_c])
            return np.stack([fv_uvs, u_next, u_f[face_ids], u_prev], axis=1).reshape(-1, 2).astype(np.float32)

        # Weld corners sharing BOTH 3D vertex ID and UV coordinate (preserves UV seams cleanly)
        uv_q = np.round(fv_uvs * 10000.0).astype(np.int64)
        weld_keys = np.empty(m_corners, dtype=np.dtype([("v", np.int64), ("ux", np.int64), ("uy", np.int64)]))
        weld_keys["v"] = indices_np.astype(np.int64)
        weld_keys["ux"] = uv_q[:, 0]
        weld_keys["uy"] = uv_q[:, 1]
        _, first_c, uv_v_idx = np.unique(weld_keys, return_index=True, return_inverse=True)
        n_uv = len(first_c)
        uv_pts = fv_uvs[first_c].astype(np.float32)
        uv_v_idx = uv_v_idx.astype(np.int32)

        uv_a = uv_v_idx
        uv_b = uv_v_idx[next_c]
        eu_min = np.minimum(uv_a, uv_b).astype(np.int64)
        eu_max = np.maximum(uv_a, uv_b).astype(np.int64)
        uv_e_keys = (eu_min << 32) | eu_max
        uniq_uv_e, inv_uv_e = np.unique(uv_e_keys, return_inverse=True)
        n_uv_e = len(uniq_uv_e)
        uv_eu = (uniq_uv_e >> 32).astype(np.int32)
        uv_ev = (uniq_uv_e & 0xFFFFFFFF).astype(np.int32)

        uv_e_mids_all = 0.5 * (uv_pts[uv_a] + uv_pts[uv_b])
        uv_e_contrib = 0.5 * (uv_e_mids_all + u_f[face_ids])
        uv_e_cnt = np.bincount(inv_uv_e, minlength=n_uv_e).astype(np.float32)
        uv_e_pts = (
            np.column_stack([
                np.bincount(inv_uv_e, weights=uv_e_contrib[:, 0], minlength=n_uv_e),
                np.bincount(inv_uv_e, weights=uv_e_contrib[:, 1], minlength=n_uv_e),
            ]).astype(np.float32) / np.maximum(uv_e_cnt[:, None], 1.0)
        )
        non_int_e = (uv_e_cnt < 1.5) | (uv_e_cnt > 2.5)
        if np.any(non_int_e):
            first_e = np.zeros(n_uv_e, dtype=np.int32)
            first_e[inv_uv_e] = np.arange(m_corners, dtype=np.int32)
            uv_e_pts[non_int_e] = uv_e_mids_all[first_e[non_int_e]]

        uv_sm = uv_pts.copy()
        uv_val_f = np.bincount(uv_v_idx, minlength=n_uv).astype(np.float32)
        uv_edge_val = (np.bincount(uv_eu, minlength=n_uv) + np.bincount(uv_ev, minlength=n_uv)).astype(np.int32)
        uv_e_mid_unique = 0.5 * (uv_pts[uv_eu] + uv_pts[uv_ev])

        f_for_uv = u_f[face_ids]
        F_sum = np.column_stack([
            np.bincount(uv_v_idx, weights=f_for_uv[:, 0], minlength=n_uv),
            np.bincount(uv_v_idx, weights=f_for_uv[:, 1], minlength=n_uv),
        ]).astype(np.float32)
        R_sum = np.column_stack([
            np.bincount(uv_eu, weights=uv_e_mid_unique[:, 0], minlength=n_uv) + np.bincount(uv_ev, weights=uv_e_mid_unique[:, 0], minlength=n_uv),
            np.bincount(uv_eu, weights=uv_e_mid_unique[:, 1], minlength=n_uv) + np.bincount(uv_ev, weights=uv_e_mid_unique[:, 1], minlength=n_uv),
        ]).astype(np.float32)

        uv_non_man = np.zeros(n_uv, dtype=bool)
        if np.any(non_int_e):
            uv_non_man[uv_eu[non_int_e]] = True
            uv_non_man[uv_ev[non_int_e]] = True

        int_mask = (uv_edge_val >= 3) & (np.abs(uv_val_f - uv_edge_val.astype(np.float32)) < 0.5) & (~uv_non_man)
        if np.any(int_mask):
            n_col = uv_edge_val[int_mask].astype(np.float32)[:, None]
            uv_sm[int_mask] = (F_sum[int_mask] / n_col + 2.0 * (R_sum[int_mask] / n_col) + (n_col - 3.0) * uv_pts[int_mask]) / n_col

        bnd = uv_e_cnt < 1.5
        if np.any(bnd) and mode != "boundaries":
            bu, bv = uv_eu[bnd], uv_ev[bnd]
            bnd_deg = np.bincount(bu, minlength=n_uv) + np.bincount(bv, minlength=n_uv)
            smooth_b = (bnd_deg == 2)
            if mode in ("cornersplus1", "cornersonly"):
                smooth_b &= (uv_edge_val >= 3)
            if mode == "cornersplus1" and np.any(smooth_b):
                d_vec = uv_pts[bv] - uv_pts[bu]
                d_len = np.sqrt(d_vec[:, 0] ** 2 + d_vec[:, 1] ** 2)[:, None]
                d_unit = d_vec / np.maximum(d_len, 1e-8)
                dir_sum = np.column_stack([
                    np.bincount(bu, weights=d_unit[:, 0], minlength=n_uv) - np.bincount(bv, weights=d_unit[:, 0], minlength=n_uv),
                    np.bincount(bu, weights=d_unit[:, 1], minlength=n_uv) - np.bincount(bv, weights=d_unit[:, 1], minlength=n_uv),
                ])
                # Two boundary segments form >120 deg (smooth collinear seam/border) vs sharp <=90 deg corner
                smooth_b &= ((dir_sum[:, 0] ** 2 + dir_sum[:, 1] ** 2) < 1.0)
            if np.any(smooth_b):
                nbr_sum = np.column_stack([
                    np.bincount(bu, weights=uv_pts[bv, 0], minlength=n_uv) + np.bincount(bv, weights=uv_pts[bu, 0], minlength=n_uv),
                    np.bincount(bu, weights=uv_pts[bv, 1], minlength=n_uv) + np.bincount(bv, weights=uv_pts[bu, 1], minlength=n_uv),
                ]).astype(np.float32)
                uv_sm[smooth_b] = 0.75 * uv_pts[smooth_b] + 0.125 * nbr_sum[smooth_b]

        u_next = uv_e_pts[inv_uv_e]
        u_prev = uv_e_pts[inv_uv_e[prev_c]]
        return np.stack([uv_sm[uv_v_idx], u_next, u_f[face_ids], u_prev], axis=1).reshape(-1, 2).astype(np.float32)

    @staticmethod
    def _subdivide_quads_step(
        pts_np: np.ndarray,
        quads: np.ndarray,
        fv_uvs: Optional[np.ndarray],
        catmull_clark: bool = True,
        interpolate_boundary: str = "edgeAndCorner",
        fvar_linear_mode: str = "cornersPlus1",
        topo_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Vectorized 1-level quad subdivision (Catmull-Clark or Bilinear with boundary preservation)."""
        n_v = len(pts_np)
        n_f = len(quads)
        if _NATIVE is not None and n_f >= 32:
            new_pts, new_quads, n_e, inv_edge, e_cnt_i, bnd_u8, first_occ, eu, ev = _NATIVE.subdivide_quads_cc(
                np.ascontiguousarray(pts_np, dtype=np.float32),
                np.ascontiguousarray(quads, dtype=np.int32),
                bool(catmull_clark),
                str(interpolate_boundary or "edgeAndCorner"),
            )
            if topo_out is not None:
                q0, q1, q2, q3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
                if catmull_clark:
                    flat_q = quads.ravel()
                    val = np.bincount(flat_q, minlength=n_v).astype(np.float32)
                    bnd = bnd_u8.astype(bool)
                    edge_val = (np.bincount(eu, minlength=n_v) + np.bincount(ev, minlength=n_v)).astype(np.int32)
                    topo_out.append({
                        "kind": "quad", "cc": True, "q0": q0, "q1": q1, "q2": q2, "q3": q3,
                        "flat_q": flat_q, "val": val, "mask": val >= 3.0, "inv_edge": inv_edge,
                        "n_e": int(n_e), "e_cnt": e_cnt_i.astype(np.float32)[:, None], "bnd": bnd,
                        "first_occ": first_occ if np.any(bnd) else None,
                        "eu": eu, "ev": ev, "edge_val": edge_val, "ib": interpolate_boundary,
                    })
                else:
                    topo_out.append({
                        "kind": "quad", "cc": False, "q0": q0, "q1": q1, "q2": q2, "q3": q3,
                        "first_occ": first_occ,
                    })
        else:
            q0, q1, q2, q3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
            p0, p1, p2, p3 = pts_np[q0], pts_np[q1], pts_np[q2], pts_np[q3]

            f_pts = 0.25 * (p0 + p1 + p2 + p3)
            e01 = 0.5 * (p0 + p1)
            e12 = 0.5 * (p1 + p2)
            e23 = 0.5 * (p2 + p3)
            e30 = 0.5 * (p3 + p0)

            u_a = np.concatenate([q0, q1, q2, q3])
            u_b = np.concatenate([q1, q2, q3, q0])
            e_min = np.minimum(u_a, u_b).astype(np.int64)
            e_max = np.maximum(u_a, u_b).astype(np.int64)
            e_keys = (e_min << 32) | e_max
            uniq_keys, inv_edge = np.unique(e_keys, return_inverse=True)
            n_e = len(uniq_keys)

            e_mids_all = np.vstack([e01, e12, e23, e30])
            if catmull_clark:
                v_sm = pts_np.copy()
                flat_q = quads.ravel()
                val = np.bincount(flat_q, minlength=n_v).astype(np.float32)
                mask = val >= 3.0
                if np.any(mask):
                    f_rep = np.repeat(f_pts, 4, axis=0)
                    e_mid_sum = np.vstack([0.5 * (e30 + e01), 0.5 * (e01 + e12), 0.5 * (e12 + e23), 0.5 * (e23 + e30)])
                    e_idx = np.concatenate([q0, q1, q2, q3])
                    F_avg = np.column_stack([
                        np.bincount(flat_q, weights=f_rep[:, 0], minlength=n_v),
                        np.bincount(flat_q, weights=f_rep[:, 1], minlength=n_v),
                        np.bincount(flat_q, weights=f_rep[:, 2], minlength=n_v),
                    ]) / np.maximum(val[:, None], 1.0)
                    R_avg = np.column_stack([
                        np.bincount(e_idx, weights=e_mid_sum[:, 0], minlength=n_v),
                        np.bincount(e_idx, weights=e_mid_sum[:, 1], minlength=n_v),
                        np.bincount(e_idx, weights=e_mid_sum[:, 2], minlength=n_v),
                    ]) / np.maximum(val[:, None], 1.0)
                    n_col = val[mask, None]
                    v_sm[mask] = (F_avg[mask] + 2.0 * R_avg[mask] + (n_col - 3.0) * pts_np[mask]) / n_col

                f_for_e = np.tile(f_pts, (4, 1))
                e_contrib = 0.5 * (e_mids_all + f_for_e)
                e_cnt = np.bincount(inv_edge, minlength=n_e).astype(np.float32)[:, None]
                e_pts = np.column_stack([
                    np.bincount(inv_edge, weights=e_contrib[:, 0], minlength=n_e),
                    np.bincount(inv_edge, weights=e_contrib[:, 1], minlength=n_e),
                    np.bincount(inv_edge, weights=e_contrib[:, 2], minlength=n_e),
                ]).astype(np.float32) / np.maximum(e_cnt, 1.0)
                bnd = (e_cnt[:, 0] < 1.5)
                if np.any(bnd):
                    first_occ = np.zeros(n_e, dtype=np.int32)
                    first_occ[inv_edge] = np.arange(len(inv_edge), dtype=np.int32)
                    e_pts[bnd] = e_mids_all[first_occ[bnd]]

                eu = (uniq_keys >> 32).astype(np.int32)
                ev = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
                edge_val = (np.bincount(eu, minlength=n_v) + np.bincount(ev, minlength=n_v)).astype(np.int32)
                v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
                    pts_np, v_sm, eu[bnd], ev[bnd], edge_val, interpolate_boundary=interpolate_boundary
                )
                if topo_out is not None:
                    topo_out.append({
                        "kind": "quad", "cc": True, "q0": q0, "q1": q1, "q2": q2, "q3": q3,
                        "flat_q": flat_q, "val": val, "mask": mask, "inv_edge": inv_edge, "n_e": n_e,
                        "e_cnt": e_cnt, "bnd": bnd, "first_occ": None,
                        "eu": eu, "ev": ev, "edge_val": edge_val, "ib": interpolate_boundary,
                    })
                    if np.any(bnd):
                        topo_out[-1]["first_occ"] = first_occ
            else:
                v_sm = pts_np
                first_occ = np.zeros(n_e, dtype=np.int32)
                first_occ[inv_edge] = np.arange(len(inv_edge), dtype=np.int32)
                e_pts = e_mids_all[first_occ]
                if topo_out is not None:
                    topo_out.append({
                        "kind": "quad", "cc": False, "q0": q0, "q1": q1, "q2": q2, "q3": q3,
                        "first_occ": first_occ,
                    })

            new_pts = np.vstack([v_sm, f_pts, e_pts]).astype(np.float32)
            f_idx = np.arange(n_v, n_v + n_f, dtype=np.int32)
            e_idx_base = n_v + n_f
            ei01 = e_idx_base + inv_edge[0:n_f].astype(np.int32)
            ei12 = e_idx_base + inv_edge[n_f:2 * n_f].astype(np.int32)
            ei23 = e_idx_base + inv_edge[2 * n_f:3 * n_f].astype(np.int32)
            ei30 = e_idx_base + inv_edge[3 * n_f:4 * n_f].astype(np.int32)

            sub_q0 = np.column_stack([q0, ei01, f_idx, ei30])
            sub_q1 = np.column_stack([ei01, q1, ei12, f_idx])
            sub_q2 = np.column_stack([f_idx, ei12, q2, ei23])
            sub_q3 = np.column_stack([ei30, f_idx, ei23, q3])
            new_quads = np.vstack([sub_q0, sub_q1, sub_q2, sub_q3]).astype(np.int32)

        new_fv_uvs = None
        if fv_uvs is not None and len(fv_uvs) == n_f * 4:
            flat_q_uv = quads.ravel()
            m_q = len(flat_q_uv)
            f_ids_q = np.repeat(np.arange(n_f, dtype=np.int32), 4)
            c_idx = np.arange(m_q, dtype=np.int32)
            local_c = c_idx & 3
            next_cq = c_idx - local_c + ((local_c + 1) & 3)
            prev_cq = c_idx - local_c + ((local_c - 1) & 3)
            inv_cnt_q = np.full((n_f, 1), 0.25, dtype=np.float32)
            # Reorder corners by face (0..3 per quad -> 4*n_f quads in interleaved per-face order, matching sub_q0..sub_q3!)
            uv_cc = GprimBatchExtractor._subdivide_fvar_uvs_catmull_clark(
                fv_uvs,
                flat_q_uv,
                f_ids_q,
                np.full((n_f,), 4, dtype=np.int32),
                next_cq,
                prev_cq,
                inv_cnt_q,
                catmull_clark=catmull_clark,
                fvar_linear_mode=fvar_linear_mode,
            )
            if uv_cc is not None:
                uv_4 = uv_cc.reshape(n_f, 4, 4, 2)
                s0 = uv_4[:, 0]
                s1 = np.roll(uv_4[:, 1], 1, axis=1)  # [ei01, q1, ei12, f_idx]
                s2 = np.roll(uv_4[:, 2], 2, axis=1)  # [f_idx, ei12, q2, ei23]
                s3 = np.roll(uv_4[:, 3], 3, axis=1)  # [ei30, f_idx, ei23, q3]
                new_fv_uvs = np.vstack([s0, s1, s2, s3]).reshape(-1, 2).astype(np.float32)

        return new_pts, new_quads, new_fv_uvs

    @staticmethod
    def _subdivide_poly_catmull_clark_step(
        pts_np: np.ndarray,
        counts_np: np.ndarray,
        indices_np: np.ndarray,
        fv_uvs: Optional[np.ndarray],
        interpolate_boundary: str = "edgeAndCorner",
        fvar_linear_mode: str = "cornersPlus1",
        topo_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Vectorized 1-level OpenSubdiv-style Catmull-Clark for general tri/quad/n-gon meshes (outputs pure quads)."""
        n_v = len(pts_np)
        n_f = len(counts_np)
        m_corners = len(indices_np)
        if n_f == 0 or m_corners == 0:
            return pts_np, np.zeros((0, 4), dtype=np.int32), fv_uvs

        starts = np.empty(n_f, dtype=np.int32)
        starts[0] = 0
        if n_f > 1:
            np.cumsum(counts_np[:-1], out=starts[1:])
        ends = starts + counts_np - 1
        next_c = np.arange(m_corners, dtype=np.int32) + 1
        next_c[ends] = starts
        prev_c = np.arange(m_corners, dtype=np.int32) - 1
        prev_c[starts] = ends

        face_ids = np.repeat(np.arange(n_f, dtype=np.int32), counts_np)
        inv_cnt = (1.0 / np.maximum(counts_np, 1)).astype(np.float32)[:, None]

        # 1. Face points F_f = (1 / k) * sum(V_c)
        c_pts = pts_np[indices_np]
        f_pts = (
            np.column_stack([
                np.bincount(face_ids, weights=c_pts[:, 0], minlength=n_f),
                np.bincount(face_ids, weights=c_pts[:, 1], minlength=n_f),
                np.bincount(face_ids, weights=c_pts[:, 2], minlength=n_f),
            ]).astype(np.float32) * inv_cnt
        )

        # 2. Canonical edges across all directed polygon half-edges
        u_a = indices_np
        u_b = indices_np[next_c]
        e_min = np.minimum(u_a, u_b).astype(np.int64)
        e_max = np.maximum(u_a, u_b).astype(np.int64)
        e_keys = (e_min << 32) | e_max
        uniq_keys, inv_edge = np.unique(e_keys, return_inverse=True)
        n_e = len(uniq_keys)
        eu = (uniq_keys >> 32).astype(np.int32)
        ev = (uniq_keys & 0xFFFFFFFF).astype(np.int32)

        # 3. Edge points E_e: interior (deg==2) -> 0.5*(edge_mid + avg_face); boundary/non-manifold -> edge_mid
        e_mids_all = 0.5 * (pts_np[u_a] + pts_np[u_b])
        e_contrib = 0.5 * (e_mids_all + f_pts[face_ids])
        e_cnt = np.bincount(inv_edge, minlength=n_e).astype(np.float32)
        e_pts = (
            np.column_stack([
                np.bincount(inv_edge, weights=e_contrib[:, 0], minlength=n_e),
                np.bincount(inv_edge, weights=e_contrib[:, 1], minlength=n_e),
                np.bincount(inv_edge, weights=e_contrib[:, 2], minlength=n_e),
            ]).astype(np.float32) / np.maximum(e_cnt[:, None], 1.0)
        )
        non_manifold_or_bnd = (e_cnt < 1.5) | (e_cnt > 2.5)
        if np.any(non_manifold_or_bnd):
            first_occ = np.zeros(n_e, dtype=np.int32)
            first_occ[inv_edge] = np.arange(m_corners, dtype=np.int32)
            e_pts[non_manifold_or_bnd] = e_mids_all[first_occ[non_manifold_or_bnd]]

        # 4. Smoothed vertex points V'_v = (F_avg + 2*R_avg + (n - 3)*V) / n + boundary rules
        v_sm = pts_np.copy()
        val_f = np.bincount(indices_np, minlength=n_v).astype(np.float32)
        edge_val = (np.bincount(eu, minlength=n_v) + np.bincount(ev, minlength=n_v)).astype(np.int32)
        e_mid_unique = 0.5 * (pts_np[eu] + pts_np[ev])

        f_for_v = f_pts[face_ids]
        F_sum = np.column_stack([
            np.bincount(indices_np, weights=f_for_v[:, 0], minlength=n_v),
            np.bincount(indices_np, weights=f_for_v[:, 1], minlength=n_v),
            np.bincount(indices_np, weights=f_for_v[:, 2], minlength=n_v),
        ]).astype(np.float32)
        R_sum = np.column_stack([
            np.bincount(eu, weights=e_mid_unique[:, 0], minlength=n_v) + np.bincount(ev, weights=e_mid_unique[:, 0], minlength=n_v),
            np.bincount(eu, weights=e_mid_unique[:, 1], minlength=n_v) + np.bincount(ev, weights=e_mid_unique[:, 1], minlength=n_v),
            np.bincount(eu, weights=e_mid_unique[:, 2], minlength=n_v) + np.bincount(ev, weights=e_mid_unique[:, 2], minlength=n_v),
        ]).astype(np.float32)

        bnd = e_cnt < 1.5
        non_man_v = np.zeros(n_v, dtype=bool)
        if np.any(non_manifold_or_bnd):
            nm_edges = non_manifold_or_bnd
            non_man_v[eu[nm_edges]] = True
            non_man_v[ev[nm_edges]] = True

        int_mask = (edge_val >= 3) & (np.abs(val_f - edge_val.astype(np.float32)) < 0.5) & (~non_man_v)
        if np.any(int_mask):
            n_col = edge_val[int_mask].astype(np.float32)[:, None]
            F_avg = F_sum[int_mask] / n_col
            R_avg = R_sum[int_mask] / n_col
            v_sm[int_mask] = (F_avg + 2.0 * R_avg + (n_col - 3.0) * pts_np[int_mask]) / n_col

        v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
            pts_np, v_sm, eu[bnd], ev[bnd], edge_val, interpolate_boundary=interpolate_boundary
        )
        if topo_out is not None:
            topo_out.append({
                "kind": "poly_cc", "indices_np": indices_np, "face_ids": face_ids, "n_f": n_f,
                "inv_cnt": inv_cnt, "u_a": u_a, "u_b": u_b, "inv_edge": inv_edge, "n_e": n_e,
                "e_cnt": e_cnt, "non_man_e": non_manifold_or_bnd,
                "first_occ": first_occ if np.any(non_manifold_or_bnd) else None,
                "eu": eu, "ev": ev, "edge_val": edge_val, "int_mask": int_mask,
                "bnd": bnd, "ib": interpolate_boundary,
            })

        # 5. Quadrangulate: every polygon corner c emits pure quad [v_c, e_next, F_f, e_prev]
        new_pts = np.vstack([v_sm, f_pts, e_pts]).astype(np.float32)
        f_verts = n_v + face_ids
        e_next = n_v + n_f + inv_edge
        e_prev = n_v + n_f + inv_edge[prev_c]
        new_quads = np.column_stack([indices_np, e_next, f_verts, e_prev]).astype(np.int32)

        # 6. Face-varying UVs (OpenSubdiv-parity Catmull-Clark UV smoothing)
        new_fv_uvs = GprimBatchExtractor._subdivide_fvar_uvs_catmull_clark(
            fv_uvs,
            indices_np,
            face_ids,
            counts_np,
            next_c,
            prev_c,
            inv_cnt,
            catmull_clark=True,
            fvar_linear_mode=fvar_linear_mode,
        )

        return new_pts, new_quads, new_fv_uvs

    @staticmethod
    def apply_subdiv_topo_positions(pts_np: np.ndarray, topo_steps: List[Dict[str, Any]]) -> np.ndarray:
        """Evaluates precomputed subdiv topology steps on new vertex positions (zero np.unique/UV/tri overhead)."""
        cur = np.asarray(pts_np, dtype=np.float32)
        for st in topo_steps:
            n_v = len(cur)
            kind = st["kind"]
            if kind == "quad":
                p0, p1, p2, p3 = cur[st["q0"]], cur[st["q1"]], cur[st["q2"]], cur[st["q3"]]
                f_pts = 0.25 * (p0 + p1 + p2 + p3)
                e01 = 0.5 * (p0 + p1)
                e12 = 0.5 * (p1 + p2)
                e23 = 0.5 * (p2 + p3)
                e30 = 0.5 * (p3 + p0)
                e_mids = np.vstack([e01, e12, e23, e30])
                if st["cc"]:
                    v_sm = cur.copy()
                    mask = st["mask"]
                    flat_q = st["flat_q"]
                    val = st["val"]
                    if np.any(mask):
                        f_rep = np.repeat(f_pts, 4, axis=0)
                        e_ms = np.vstack([0.5 * (e30 + e01), 0.5 * (e01 + e12), 0.5 * (e12 + e23), 0.5 * (e23 + e30)])
                        e_idx = np.concatenate([st["q0"], st["q1"], st["q2"], st["q3"]])
                        F_avg = np.column_stack([
                            np.bincount(flat_q, weights=f_rep[:, 0], minlength=n_v),
                            np.bincount(flat_q, weights=f_rep[:, 1], minlength=n_v),
                            np.bincount(flat_q, weights=f_rep[:, 2], minlength=n_v),
                        ]) / np.maximum(val[:, None], 1.0)
                        R_avg = np.column_stack([
                            np.bincount(e_idx, weights=e_ms[:, 0], minlength=n_v),
                            np.bincount(e_idx, weights=e_ms[:, 1], minlength=n_v),
                            np.bincount(e_idx, weights=e_ms[:, 2], minlength=n_v),
                        ]) / np.maximum(val[:, None], 1.0)
                        n_col = val[mask, None]
                        v_sm[mask] = (F_avg[mask] + 2.0 * R_avg[mask] + (n_col - 3.0) * cur[mask]) / n_col
                    inv_e, n_e, e_cnt, bnd = st["inv_edge"], st["n_e"], st["e_cnt"], st["bnd"]
                    e_c = 0.5 * (e_mids + np.tile(f_pts, (4, 1)))
                    e_pts = np.column_stack([
                        np.bincount(inv_e, weights=e_c[:, 0], minlength=n_e),
                        np.bincount(inv_e, weights=e_c[:, 1], minlength=n_e),
                        np.bincount(inv_e, weights=e_c[:, 2], minlength=n_e),
                    ]).astype(np.float32) / np.maximum(e_cnt, 1.0)
                    if np.any(bnd):
                        e_pts[bnd] = e_mids[st["first_occ"][bnd]]
                    eu, ev = st["eu"], st["ev"]
                    v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
                        cur, v_sm, eu[bnd], ev[bnd], st["edge_val"], interpolate_boundary=st["ib"]
                    )
                else:
                    v_sm = cur
                    e_pts = e_mids[st["first_occ"]]
                cur = np.vstack([v_sm, f_pts, e_pts]).astype(np.float32)
            elif kind == "poly_cc":
                idx_np, f_ids, n_f, inv_cnt = st["indices_np"], st["face_ids"], st["n_f"], st["inv_cnt"]
                c_pts = cur[idx_np]
                f_pts = np.column_stack([
                    np.bincount(f_ids, weights=c_pts[:, 0], minlength=n_f),
                    np.bincount(f_ids, weights=c_pts[:, 1], minlength=n_f),
                    np.bincount(f_ids, weights=c_pts[:, 2], minlength=n_f),
                ]).astype(np.float32) * inv_cnt
                inv_e, n_e, e_cnt = st["inv_edge"], st["n_e"], st["e_cnt"]
                e_mids = 0.5 * (cur[st["u_a"]] + cur[st["u_b"]])
                e_c = 0.5 * (e_mids + f_pts[f_ids])
                e_pts = np.column_stack([
                    np.bincount(inv_e, weights=e_c[:, 0], minlength=n_e),
                    np.bincount(inv_e, weights=e_c[:, 1], minlength=n_e),
                    np.bincount(inv_e, weights=e_c[:, 2], minlength=n_e),
                ]).astype(np.float32) / np.maximum(e_cnt[:, None], 1.0)
                nm_e = st["non_man_e"]
                if np.any(nm_e):
                    e_pts[nm_e] = e_mids[st["first_occ"][nm_e]]
                v_sm = cur.copy()
                eu, ev, int_mask = st["eu"], st["ev"], st["int_mask"]
                if np.any(int_mask):
                    f_fv = f_pts[f_ids]
                    e_mu = 0.5 * (cur[eu] + cur[ev])
                    F_s = np.column_stack([
                        np.bincount(idx_np, weights=f_fv[:, 0], minlength=n_v),
                        np.bincount(idx_np, weights=f_fv[:, 1], minlength=n_v),
                        np.bincount(idx_np, weights=f_fv[:, 2], minlength=n_v),
                    ]).astype(np.float32)
                    R_s = np.column_stack([
                        np.bincount(eu, weights=e_mu[:, 0], minlength=n_v) + np.bincount(ev, weights=e_mu[:, 0], minlength=n_v),
                        np.bincount(eu, weights=e_mu[:, 1], minlength=n_v) + np.bincount(ev, weights=e_mu[:, 1], minlength=n_v),
                        np.bincount(eu, weights=e_mu[:, 2], minlength=n_v) + np.bincount(ev, weights=e_mu[:, 2], minlength=n_v),
                    ]).astype(np.float32)
                    n_col = st["edge_val"][int_mask].astype(np.float32)[:, None]
                    v_sm[int_mask] = (F_s[int_mask] / n_col + 2.0 * (R_s[int_mask] / n_col) + (n_col - 3.0) * cur[int_mask]) / n_col
                bnd = st["bnd"]
                v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
                    cur, v_sm, eu[bnd], ev[bnd], st["edge_val"], interpolate_boundary=st["ib"]
                )
                cur = np.vstack([v_sm, f_pts, e_pts]).astype(np.float32)
            elif kind == "tri":
                u_a, u_b = st["u_a"], st["u_b"]
                e_mid = 0.5 * (cur[u_a] + cur[u_b])
                if st["smooth"]:
                    inv_e, n_e, e_cnt = st["inv_edge"], st["n_e"], st["e_cnt"]
                    ab_sum = np.column_stack([
                        np.bincount(inv_e, weights=cur[u_a, 0] + cur[u_b, 0], minlength=n_e),
                        np.bincount(inv_e, weights=cur[u_a, 1] + cur[u_b, 1], minlength=n_e),
                        np.bincount(inv_e, weights=cur[u_a, 2] + cur[u_b, 2], minlength=n_e),
                    ]).astype(np.float32) / np.maximum(e_cnt[:, None], 1.0)
                    opp_c = st["opp_c"]
                    opp_sum = np.column_stack([
                        np.bincount(inv_e, weights=cur[opp_c, 0], minlength=n_e),
                        np.bincount(inv_e, weights=cur[opp_c, 1], minlength=n_e),
                        np.bincount(inv_e, weights=cur[opp_c, 2], minlength=n_e),
                    ]).astype(np.float32)
                    e_pts = np.where((e_cnt[:, None] > 1.5) & (e_cnt[:, None] < 2.5), 0.375 * ab_sum + 0.125 * opp_sum, 0.5 * ab_sum).astype(np.float32)
                    eu, ev, val, mask = st["eu"], st["ev"], st["val"], st["mask"]
                    nbr_sum = np.column_stack([
                        np.bincount(eu, weights=cur[ev, 0], minlength=n_v) + np.bincount(ev, weights=cur[eu, 0], minlength=n_v),
                        np.bincount(eu, weights=cur[ev, 1], minlength=n_v) + np.bincount(ev, weights=cur[eu, 1], minlength=n_v),
                        np.bincount(eu, weights=cur[ev, 2], minlength=n_v) + np.bincount(ev, weights=cur[eu, 2], minlength=n_v),
                    ])
                    v_sm = cur.copy()
                    if np.any(mask):
                        n_val = val[mask].astype(np.float32)
                        beta = np.where(n_val == 3.0, 3.0 / 16.0, 3.0 / (8.0 * n_val))[:, None]
                        v_sm[mask] = (1.0 - n_val[:, None] * beta) * cur[mask] + beta * nbr_sum[mask]
                    is_bnd = st["is_bnd"]
                    v_sm = GprimBatchExtractor._apply_boundary_vertex_rules(
                        cur, v_sm, eu[is_bnd], ev[is_bnd], val, interpolate_boundary=st["ib"]
                    )
                else:
                    v_sm = cur
                    e_pts = e_mid[st["first_occ"]].astype(np.float32)
                cur = np.vstack([v_sm, e_pts]).astype(np.float32)
        return cur

    @staticmethod
    def _split_tris_watertight_by_edges(
        pts_np: np.ndarray,
        tris: np.ndarray,
        fv_uvs: Optional[np.ndarray],
        split_edge_mask: np.ndarray,
        uniq_keys: np.ndarray,
        inv_edge: np.ndarray,
        e_pts_all: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Watertight 1-to-1/2/3/4 Red-Green triangle split along marked unique edges (zero T-junctions)."""
        n_v = len(pts_np)
        n_f = len(tris)
        if not np.any(split_edge_mask):
            return pts_np, tris, fv_uvs

        split_ids = np.flatnonzero(split_edge_mask)
        edge_to_new_v = np.full(len(uniq_keys), -1, dtype=np.int32)
        edge_to_new_v[split_ids] = np.arange(n_v, n_v + len(split_ids), dtype=np.int32)
        new_pts = np.vstack([pts_np, e_pts_all[split_ids]]).astype(np.float32)

        e01 = inv_edge[0:n_f]
        e12 = inv_edge[n_f:2 * n_f]
        e20 = inv_edge[2 * n_f:3 * n_f]
        s0 = split_edge_mask[e01]
        s1 = split_edge_mask[e12]
        s2 = split_edge_mask[e20]
        mask = s0.astype(np.int32) | (s1.astype(np.int32) << 1) | (s2.astype(np.int32) << 2)

        m0 = edge_to_new_v[e01]
        m1 = edge_to_new_v[e12]
        m2 = edge_to_new_v[e20]
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        has_uv = (fv_uvs is not None and len(fv_uvs) == n_f * 3)
        uv_t = fv_uvs.reshape(n_f, 3, 2) if has_uv else None

        tri_out = []
        uv_out = []

        def _append_tris(t_arr, u_arr=None):
            tri_out.append(t_arr)
            if has_uv and u_arr is not None:
                uv_out.append(u_arr.reshape(-1, 2))

        # Case 0: keep untouched
        m_c0 = (mask == 0)
        if np.any(m_c0):
            _append_tris(tris[m_c0], uv_t[m_c0] if has_uv else None)

        # Cases 1, 2, 4: single split edge -> rotate so split edge is ALWAYS slot a->b
        for rot, target_mask in ((0, 1), (1, 2), (2, 4)):
            sel = (mask == target_mask)
            if not np.any(sel):
                continue
            cols = [i0[sel], i1[sel], i2[sel]]
            mids = [m0[sel], m1[sel], m2[sel]]
            va, vb, vc = cols[rot], cols[(rot + 1) % 3], cols[(rot + 2) % 3]
            mab = mids[rot]
            tri_out.append(np.vstack([np.column_stack([va, mab, vc]), np.column_stack([mab, vb, vc])]))
            if has_uv:
                us = uv_t[sel]
                ua, ub, uc = us[:, rot], us[:, (rot + 1) % 3], us[:, (rot + 2) % 3]
                uma = 0.5 * (ua + ub)
                uv_out.append(np.vstack([
                    np.stack([ua, uma, uc], axis=1),
                    np.stack([uma, ub, uc], axis=1),
                ]).reshape(-1, 2))

        # Cases 3, 5, 6: two split edges -> rotate so UNSPLIT edge is ALWAYS slot c->a (splits at a->b and b->c)
        for rot, target_mask in ((0, 3), (2, 5), (1, 6)):
            sel = (mask == target_mask)
            if not np.any(sel):
                continue
            cols = [i0[sel], i1[sel], i2[sel]]
            mids = [m0[sel], m1[sel], m2[sel]]
            va, vb, vc = cols[rot], cols[(rot + 1) % 3], cols[(rot + 2) % 3]
            mab, mbc = mids[rot], mids[(rot + 1) % 3]
            tri_out.append(np.vstack([
                np.column_stack([mab, vb, mbc]),
                np.column_stack([va, mab, vc]),
                np.column_stack([mab, mbc, vc]),
            ]))
            if has_uv:
                us = uv_t[sel]
                ua, ub, uc = us[:, rot], us[:, (rot + 1) % 3], us[:, (rot + 2) % 3]
                uma, umb = 0.5 * (ua + ub), 0.5 * (ub + uc)
                uv_out.append(np.vstack([
                    np.stack([uma, ub, umb], axis=1),
                    np.stack([ua, uma, uc], axis=1),
                    np.stack([uma, umb, uc], axis=1),
                ]).reshape(-1, 2))

        # Case 7: all 3 edges split -> classic 1-to-4
        sel7 = (mask == 7)
        if np.any(sel7):
            va, vb, vc = i0[sel7], i1[sel7], i2[sel7]
            ma, mb, mc = m0[sel7], m1[sel7], m2[sel7]
            tri_out.append(np.vstack([
                np.column_stack([va, ma, mc]),
                np.column_stack([ma, vb, mb]),
                np.column_stack([mc, mb, vc]),
                np.column_stack([ma, mb, mc]),
            ]))
            if has_uv:
                us = uv_t[sel7]
                ua, ub, uc = us[:, 0], us[:, 1], us[:, 2]
                uma, umb, umc = 0.5 * (ua + ub), 0.5 * (ub + uc), 0.5 * (uc + ua)
                uv_out.append(np.vstack([
                    np.stack([ua, uma, umc], axis=1),
                    np.stack([uma, ub, umb], axis=1),
                    np.stack([umc, umb, uc], axis=1),
                    np.stack([uma, umb, umc], axis=1),
                ]).reshape(-1, 2))

        # Keep clean matching arrays (filter out empty placeholders from 1-edge UV block)
        non_empty_tris = [t for t in tri_out if len(t) > 0]
        new_tris = np.vstack(non_empty_tris).astype(np.int32)
        new_uvs = np.vstack(uv_out).astype(np.float32) if has_uv and uv_out else None
        return new_pts, new_tris, new_uvs

    @staticmethod
    def _compute_welded_tangents(
        n_pts: int,
        tri_idx_np: np.ndarray,
        verts: np.ndarray,
        uvs: np.ndarray,
        fn: np.ndarray,
        v_norms_unit: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Computes welded MikkT-compatible per-face-vertex tangents & handedness (+ optional vertex T/B basis)."""
        edge1 = verts[1::3] - verts[0::3]
        edge2 = verts[2::3] - verts[0::3]
        duv1 = uvs[1::3] - uvs[0::3]
        duv2 = uvs[2::3] - uvs[0::3]
        det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
        safe_det = np.where(np.abs(det) < 1e-8, 1.0, det)[:, np.newaxis]
        r = 1.0 / safe_det
        tan_tri = (edge1 * duv2[:, 1:2] - edge2 * duv1[:, 1:2]) * r
        bitan_tri = (edge2 * duv1[:, 0:1] - edge1 * duv2[:, 0:1]) * r
        tan_len = np.sqrt(tan_tri[:, 0] ** 2 + tan_tri[:, 1] ** 2 + tan_tri[:, 2] ** 2)[:, None]
        tan_tri = np.where(
            tan_len < 1e-8,
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            tan_tri / np.where(tan_len < 1e-8, 1.0, tan_len),
        )
        h_tri = np.where(np.sum(np.cross(fn, tan_tri) * bitan_tri, axis=1) < 0.0, -1.0, 1.0).astype(np.float32)

        tan_fv = np.repeat(tan_tri, 3, axis=0).astype(np.float32)
        h_fv = np.repeat(h_tri, 3).astype(np.float32)
        w_sign = np.where(h_fv > 0.0, 1.0, -1.0)[:, None]
        w_pos_tan = tan_fv * w_sign
        v_tan = np.column_stack([
            np.bincount(tri_idx_np, weights=w_pos_tan[:, 0], minlength=n_pts),
            np.bincount(tri_idx_np, weights=w_pos_tan[:, 1], minlength=n_pts),
            np.bincount(tri_idx_np, weights=w_pos_tan[:, 2], minlength=n_pts),
        ]).astype(np.float32)
        vt_len = np.sqrt(v_tan[:, 0] ** 2 + v_tan[:, 1] ** 2 + v_tan[:, 2] ** 2)[:, None]
        v_tan_unit_raw = np.where(
            vt_len < 1e-8,
            0.0,
            v_tan / np.where(vt_len < 1e-8, 1.0, vt_len),
        ).astype(np.float32)
        cand_tan = v_tan_unit_raw[tri_idx_np] * w_sign
        same_hemi = np.sum(cand_tan * tan_fv, axis=1) > 0.25
        tangents = np.where(same_hemi[:, None], cand_tan, tan_fv).astype(np.float32)
        tangent_signs = h_fv

        if v_norms_unit is None:
            return tangents, tangent_signs, None, None

        v_tan_unit = np.where(
            vt_len < 1e-8,
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            v_tan_unit_raw,
        ).astype(np.float32)

        bitan_len = np.sqrt(bitan_tri[:, 0] ** 2 + bitan_tri[:, 1] ** 2 + bitan_tri[:, 2] ** 2)[:, None]
        bitan_tri_unit = np.where(
            bitan_len < 1e-8,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            bitan_tri / np.where(bitan_len < 1e-8, 1.0, bitan_len),
        )
        bitan_fv = np.repeat(bitan_tri_unit, 3, axis=0).astype(np.float32)
        v_bitan = np.column_stack([
            np.bincount(tri_idx_np, weights=bitan_fv[:, 0], minlength=n_pts),
            np.bincount(tri_idx_np, weights=bitan_fv[:, 1], minlength=n_pts),
            np.bincount(tri_idx_np, weights=bitan_fv[:, 2], minlength=n_pts),
        ]).astype(np.float32)
        vb_len = np.sqrt(v_bitan[:, 0] ** 2 + v_bitan[:, 1] ** 2 + v_bitan[:, 2] ** 2)[:, None]
        v_bitan_unit = np.where(
            vb_len < 1e-8,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            v_bitan / np.where(vb_len < 1e-8, 1.0, vb_len),
        ).astype(np.float32)
        # Orthonormalize T wrt N per vertex cleanly
        t_ortho = v_tan_unit - v_norms_unit * np.sum(v_tan_unit * v_norms_unit, axis=1, keepdims=True)
        to_len = np.sqrt(np.sum(t_ortho * t_ortho, axis=1, keepdims=True))
        v_tan_unit = np.where(to_len < 1e-8, v_tan_unit, t_ortho / np.where(to_len < 1e-8, 1.0, to_len)).astype(np.float32)
        return tangents, tangent_signs, v_tan_unit, v_bitan_unit

    def _apply_displacement_to_welded_mesh(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        pts_np: np.ndarray,
        tri_idx_np: np.ndarray,
        verts: np.ndarray,
        uvs: np.ndarray,
        fn: np.ndarray,
        flat_norms: np.ndarray,
        v_norms_unit: np.ndarray,
        world_scale: float,
        is_left_handed: bool = False,
        wire_lines: Optional[np.ndarray] = None,
        wire_idx_np: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
        """Applies scalar or vector3 displacement in local coordinates and rebuilds normals."""
        n_pts = len(pts_np)
        displaced_applied = False
        if len(uvs) != len(tri_idx_np):
            return pts_np, verts, fn, flat_norms, v_norms_unit, wire_lines, displaced_applied

        disp_stage_scale = float(self.displacement_scale) / max(float(self.stage_meters_per_unit), 1e-4)
        local_scale = disp_stage_scale / max(float(world_scale), 1e-5)

        if self._material_resolver.is_vector_displacement(prim):
            fv_disp_v = self._material_resolver.evaluate_displacement_vector(
                prim, tc, stage, uvs, positions=verts
            )
            if fv_disp_v is not None and len(fv_disp_v) == len(tri_idx_np):
                _pt, _ps, v_tan_u, v_bitan_u = self._compute_welded_tangents(
                    n_pts, tri_idx_np, verts, uvs, fn, v_norms_unit=v_norms_unit
                )
                v_cnt = np.bincount(tri_idx_np, minlength=n_pts).astype(np.float64)
                v_cnt[v_cnt < 1.0] = 1.0
                vx = (np.bincount(tri_idx_np, weights=fv_disp_v[:, 0].astype(np.float64), minlength=n_pts) / v_cnt).astype(np.float32)
                vy = (np.bincount(tri_idx_np, weights=fv_disp_v[:, 1].astype(np.float64), minlength=n_pts) / v_cnt).astype(np.float32)
                vz = (np.bincount(tri_idx_np, weights=fv_disp_v[:, 2].astype(np.float64), minlength=n_pts) / v_cnt).astype(np.float32)
                delta_pts = (
                    v_tan_u * vx[:, None]
                    + v_bitan_u * vy[:, None]
                    + v_norms_unit * vz[:, None]
                ) * local_scale
                pts_np = pts_np + delta_pts
                verts = pts_np[tri_idx_np]
                if wire_idx_np is not None:
                    wire_lines = pts_np[wire_idx_np]
                fn, flat_norms, v_norms_unit = self._compute_tri_and_angle_normals(
                    pts_np, tri_idx_np, is_left_handed
                )
                displaced_applied = True
        else:
            fv_disp = self._material_resolver.evaluate_displacement(
                prim, tc, stage, uvs, positions=verts
            )
            if fv_disp is not None and len(fv_disp) == len(tri_idx_np):
                v_cnt = np.bincount(tri_idx_np, minlength=n_pts).astype(np.float64)
                v_cnt[v_cnt < 1.0] = 1.0
                disp_vals = (
                    np.bincount(tri_idx_np, weights=fv_disp.astype(np.float64), minlength=n_pts) / v_cnt
                ).astype(np.float32)
                local_disp = disp_vals * local_scale
                pts_np = pts_np + v_norms_unit * local_disp[:, None]
                verts = pts_np[tri_idx_np]
                if wire_idx_np is not None:
                    wire_lines = pts_np[wire_idx_np]
                fn, flat_norms, v_norms_unit = self._compute_tri_and_angle_normals(
                    pts_np, tri_idx_np, is_left_handed
                )
                displaced_applied = True

        return pts_np, verts, fn, flat_norms, v_norms_unit, wire_lines, displaced_applied

    def _adaptive_refine_tris_for_displacement(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        pts_np: np.ndarray,
        tris: np.ndarray,
        fv_uvs: Optional[np.ndarray],
        world_scale: float,
        smooth_surface: bool = True,
        max_tris: int = 450000,
        max_passes: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Adaptively refines triangles with high displacement gradient/variance in watertight passes."""
        if fv_uvs is None or len(fv_uvs) != len(tris) * 3 or len(tris) == 0:
            return pts_np, tris, fv_uvs

        bbox_span = np.maximum(pts_np.max(axis=0) - pts_np.min(axis=0), 1e-4)
        diag_meters = (
            float(np.linalg.norm(bbox_span))
            * float(world_scale)
            * max(float(self.stage_meters_per_unit), 1e-4)
        )
        # Error threshold in physical world meters: 0.4 mm or 0.025% of object diagonal
        height_thresh_meters = max(0.0004, diag_meters * 0.00025)
        local_to_meters = max(float(self.displacement_scale), 1e-5) * max(float(self.stage_meters_per_unit), 1e-4) * max(float(world_scale), 1e-5)
        height_thresh_local = height_thresh_meters / local_to_meters
        min_edge_local = max(float(np.linalg.norm(bbox_span)) * 0.0012, 1e-4)
        is_vec_disp = self._material_resolver.is_vector_displacement(prim)

        for _pass in range(max_passes):
            if len(tris) >= max_tris:
                break
            n_f = len(tris)
            i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
            u_a = np.concatenate([i0, i1, i2])
            u_b = np.concatenate([i1, i2, i0])
            opp_c = np.concatenate([i2, i0, i1])

            e_min = np.minimum(u_a, u_b).astype(np.int64)
            e_max = np.maximum(u_a, u_b).astype(np.int64)
            e_keys = (e_min << 32) | e_max
            uniq_keys, inv_edge = np.unique(e_keys, return_inverse=True)
            n_e = len(uniq_keys)

            # Edge lengths (per unique edge)
            eu = (uniq_keys >> 32).astype(np.int32)
            ev = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
            edge_len_ok = np.linalg.norm(pts_np[eu] - pts_np[ev], axis=1) > min_edge_local

            # Evaluate corner, edge-midpoint, and centroid displacement heights (+ 3D positions for Noise3D)
            uv_t = fv_uvs.reshape(n_f, 3, 2)
            u0, u1, u2 = uv_t[:, 0], uv_t[:, 1], uv_t[:, 2]
            um01 = 0.5 * (u0 + u1)
            um12 = 0.5 * (u1 + u2)
            um20 = 0.5 * (u2 + u0)
            uc = (u0 + u1 + u2) / 3.0

            p0, p1, p2 = pts_np[i0], pts_np[i1], pts_np[i2]
            all_pts = np.vstack([
                pts_np[tris.ravel()],
                0.5 * (p0 + p1),
                0.5 * (p1 + p2),
                0.5 * (p2 + p0),
                (p0 + p1 + p2) / 3.0,
            ]).astype(np.float32)
            all_uvs = np.vstack([
                uv_t.reshape(-1, 2),
                um01, um12, um20, uc,
            ]).astype(np.float32)
            if is_vec_disp:
                all_v = self._material_resolver.evaluate_displacement_vector(prim, tc, stage, all_uvs, positions=all_pts)
                all_d = np.linalg.norm(all_v, axis=1).astype(np.float32) if all_v is not None else None
            else:
                all_d = self._material_resolver.evaluate_displacement(prim, tc, stage, all_uvs, positions=all_pts)
            if all_d is None or len(all_d) != len(all_uvs):
                break

            d_corners = all_d[:n_f * 3].reshape(n_f, 3)
            off = n_f * 3
            dm01 = all_d[off:off + n_f]
            dm12 = all_d[off + n_f:off + 2 * n_f]
            dm20 = all_d[off + 2 * n_f:off + 3 * n_f]
            dc = all_d[off + 3 * n_f:off + 4 * n_f]

            err01 = np.abs(dm01 - 0.5 * (d_corners[:, 0] + d_corners[:, 1]))
            err12 = np.abs(dm12 - 0.5 * (d_corners[:, 1] + d_corners[:, 2]))
            err20 = np.abs(dm20 - 0.5 * (d_corners[:, 2] + d_corners[:, 0]))
            err_c = np.abs(dc - np.mean(d_corners, axis=1))
            # Include local slope difference across triangle corners (captures sharp ramps)
            tri_range = np.max(d_corners, axis=1) - np.min(d_corners, axis=1)
            # Flag half-edges where edge error, centroid curvature, or triangle slope spike exceeds threshold
            c_flag = (err_c > height_thresh_local) | (tri_range > height_thresh_local * 3.0)
            he_flag = np.concatenate([
                (err01 > height_thresh_local) | c_flag,
                (err12 > height_thresh_local) | c_flag,
                (err20 > height_thresh_local) | c_flag,
            ])

            # Scatter-max half-edge flags to unique edges so adjacent faces always agree
            edge_flag = np.bincount(inv_edge, weights=he_flag.astype(np.int32), minlength=n_e) > 0
            split_edge_mask = edge_flag & edge_len_ok
            if not np.any(split_edge_mask):
                break

            # Cap split count to keep total tris <= max_tris safely
            est_extra = int(np.sum(split_edge_mask)) * 2
            if n_f + est_extra > max_tris:
                # Prioritize edges with largest combined error
                edge_err_score = np.bincount(
                    inv_edge,
                    weights=np.concatenate([
                        np.maximum(err01, err_c),
                        np.maximum(err12, err_c),
                        np.maximum(err20, err_c),
                    ]).astype(np.float64),
                    minlength=n_e,
                ) * edge_len_ok
                budget_edges = max(1, (max_tris - n_f) // 2)
                if budget_edges >= int(np.sum(split_edge_mask)):
                    pass
                else:
                    cand_idx = np.flatnonzero(split_edge_mask)
                    top_k = cand_idx[np.argpartition(edge_err_score[cand_idx], -budget_edges)[-budget_edges:]]
                    split_edge_mask = np.zeros(n_e, dtype=bool)
                    split_edge_mask[top_k] = True

            # Compute smooth Loop edge points for split edges (preserving sharp boundary midpoints)
            e_cnt = np.bincount(inv_edge, minlength=n_e).astype(np.float32)
            if smooth_surface:
                ab_sum = np.column_stack([
                    np.bincount(inv_edge, weights=pts_np[u_a, 0] + pts_np[u_b, 0], minlength=n_e),
                    np.bincount(inv_edge, weights=pts_np[u_a, 1] + pts_np[u_b, 1], minlength=n_e),
                    np.bincount(inv_edge, weights=pts_np[u_a, 2] + pts_np[u_b, 2], minlength=n_e),
                ]).astype(np.float32) / np.maximum(e_cnt[:, None], 1.0)
                opp_sum = np.column_stack([
                    np.bincount(inv_edge, weights=pts_np[opp_c, 0], minlength=n_e),
                    np.bincount(inv_edge, weights=pts_np[opp_c, 1], minlength=n_e),
                    np.bincount(inv_edge, weights=pts_np[opp_c, 2], minlength=n_e),
                ]).astype(np.float32)
                e_pts_all = np.where(
                    (e_cnt[:, None] > 1.5) & (e_cnt[:, None] < 2.5),
                    0.375 * ab_sum + 0.125 * opp_sum,
                    0.5 * ab_sum,
                ).astype(np.float32)
            else:
                first_occ = np.zeros(n_e, dtype=np.int32)
                first_occ[inv_edge] = np.arange(len(inv_edge), dtype=np.int32)
                e_pts_all = (0.5 * (pts_np[u_a] + pts_np[u_b]))[first_occ].astype(np.float32)

            pts_np, tris, fv_uvs = self._split_tris_watertight_by_edges(
                pts_np, tris, fv_uvs, split_edge_mask, uniq_keys, inv_edge, e_pts_all
            )

        return pts_np, tris, fv_uvs

    def _extract_gprim_batch(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
        cpp_prim_path: Optional[str] = None,
    ) -> Optional[RenderPrimBatch]:
        p_path = cpp_prim_path or prim.GetPath().pathString
        inst_cd = self._cpp_meshes.get(p_path) if self._cpp_meshes else None
        cd = inst_cd.get("proto") if (isinstance(inst_cd, dict) and "proto" in inst_cd) else inst_cd
        if inst_cd is not None:
            mat_np = inst_cd["world_mat"]
        else:
            mat_np = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)

        mat_ir = self._material_resolver.compile_material(prim, tc, stage)
        base_color = (
            float(mat_ir.base_color[0]) * float(mat_ir.base_weight),
            float(mat_ir.base_color[1]) * float(mat_ir.base_weight),
            float(mat_ir.base_color[2]) * float(mat_ir.base_weight),
        )
        roughness = float(mat_ir.roughness)
        metallic = float(mat_ir.metallic)
        diff_tex = mat_ir.diffuse_tex_path
        norm_tex = mat_ir.normal_tex_path
        rough_tex = mat_ir.roughness_tex_path
        metal_tex = mat_ir.metallic_tex_path

        verts, smooth_norms, flat_norms, uvs, tangents, wire_lines = None, None, None, None, None, None
        uvs1: Optional[np.ndarray] = None
        tangent_signs: Optional[np.ndarray] = None
        l_min, l_max, colors = None, None, None
        v_count, f_count = 0, 0
        geom_key: Optional[str] = None
        skel_path: Optional[str] = None
        tri_idx_np: Optional[np.ndarray] = None
        wire_idx_np: Optional[np.ndarray] = None

        deform_topo_steps: Optional[List[Dict[str, Any]]] = None
        is_lh_mesh = False
        has_disp_mesh = False
        cpp_proto_key: Optional[str] = None
        cpp_lod_applied = False
        if prim.IsA(UsdGeom.Mesh):
            if cd is not None:
                if "proto_id" in inst_cd:
                    cpp_proto_key = f"cpp_proto:{int(inst_cd['proto_id'])}"
                cpp_lod_applied = bool(cd.get("lod_applied", False))
                pid_cache_key = id(cd)
                cached_meta = self._cpp_proto_fp_cache.get(pid_cache_key)
                if cached_meta is not None:
                    (
                        pts_len, counts_len, indices_len, p0, pm, p1, i_sig,
                        subdiv_scheme, is_left_handed, raw_uvs_np, uv_is_facevarying,
                        raw_uvs1_np, uv1_is_facevarying, uv0_sig, uv1_sig
                    ) = cached_meta
                else:
                    pts_np_in = cd["pts"]
                    counts_np_in = cd["counts"]
                    indices_np_in = cd["indices"]
                    pts_len = int(pts_np_in.shape[0])
                    counts_len = int(counts_np_in.shape[0])
                    indices_len = int(indices_np_in.shape[0])
                    if pts_len == 0 or counts_len == 0 or indices_len == 0:
                        return None
                    p0 = (round(float(pts_np_in[0, 0]), 4), round(float(pts_np_in[0, 1]), 4), round(float(pts_np_in[0, 2]), 4))
                    pm_idx = pts_len // 2
                    pm = (round(float(pts_np_in[pm_idx, 0]), 4), round(float(pts_np_in[pm_idx, 1]), 4), round(float(pts_np_in[pm_idx, 2]), 4))
                    p1 = (round(float(pts_np_in[-1, 0]), 4), round(float(pts_np_in[-1, 1]), 4), round(float(pts_np_in[-1, 2]), 4))
                    i_sig = (int(indices_np_in[0]), int(indices_np_in[indices_len // 2]), int(indices_np_in[-1]))
                    subdiv_scheme = str(cd["subdiv_scheme"] or "none").strip()
                    is_left_handed = bool(cd["is_left_handed"])
                    raw_uvs_np = cd.get("raw_uvs")
                    uv_is_facevarying = bool(cd.get("uv_is_fv", False))
                    raw_uvs1_np = cd.get("raw_uvs1")
                    uv1_is_facevarying = bool(cd.get("uv1_is_fv", False))
                    uv0_sig = self._uv_array_sig(raw_uvs_np, uv_is_facevarying)
                    uv1_sig = self._uv_array_sig(raw_uvs1_np, uv1_is_facevarying)
                    self._cpp_proto_fp_cache[pid_cache_key] = (
                        pts_len, counts_len, indices_len, p0, pm, p1, i_sig,
                        subdiv_scheme, is_left_handed, raw_uvs_np, uv_is_facevarying,
                        raw_uvs1_np, uv1_is_facevarying, uv0_sig, uv1_sig
                    )
                is_skinned = bool(inst_cd.get("is_skinned", False))
                skel_path = inst_cd.get("skel_path")
                has_pts_samples = bool(inst_cd.get("has_points_time_samples", False))
                uv0_sig = self._uv_array_sig(raw_uvs_np, uv_is_facevarying) if cached_meta is None else uv0_sig
                uv1_sig = self._uv_array_sig(raw_uvs1_np, uv1_is_facevarying) if cached_meta is None else uv1_sig
            else:
                mesh = UsdGeom.Mesh(prim)
                pts = mesh.GetPointsAttr().Get(tc)
                counts = mesh.GetFaceVertexCountsAttr().Get(tc)
                indices = mesh.GetFaceVertexIndicesAttr().Get(tc)
                if not pts or not counts or not indices:
                    return None

                is_skinned = False
                if self._skel_evaluator is not None:
                    skinned_pts = self._skel_evaluator.compute_skinned_points(prim, tc, pts)
                    if skinned_pts is not None:
                        pts = skinned_pts
                        is_skinned = True
                        skel_prim = self._skel_evaluator.get_inherited_skeleton_prim(prim)
                        if skel_prim:
                            mat_np = np.array(xform_cache.GetLocalToWorldTransform(skel_prim), dtype=np.float64)
                            skel_path = skel_prim.GetPath().pathString

                pts_len = len(pts)
                counts_len = len(counts)
                indices_len = len(indices)
                p0 = (round(float(pts[0][0]), 4), round(float(pts[0][1]), 4), round(float(pts[0][2]), 4)) if pts_len > 0 else (0, 0, 0)
                pm = (round(float(pts[pts_len // 2][0]), 4), round(float(pts[pts_len // 2][1]), 4), round(float(pts[pts_len // 2][2]), 4)) if pts_len > 0 else (0, 0, 0)
                p1 = (round(float(pts[-1][0]), 4), round(float(pts[-1][1]), 4), round(float(pts[-1][2]), 4)) if pts_len > 0 else (0, 0, 0)
                i_sig = (int(indices[0]), int(indices[indices_len // 2]), int(indices[-1])) if indices_len > 0 else (0, 0, 0)

                subdiv_scheme = "none"
                try:
                    sc_val = mesh.GetSubdivisionSchemeAttr().Get(tc)
                    if sc_val:
                        subdiv_scheme = str(sc_val).strip()
                except Exception:
                    subdiv_scheme = "none"

                is_left_handed = False
                try:
                    ori_val = mesh.GetOrientationAttr().Get(tc)
                    is_left_handed = (str(ori_val) == "leftHanded")
                except Exception:
                    is_left_handed = False
                has_pts_samples = mesh.GetPointsAttr().GetNumTimeSamples() > 1
                primvars_api = UsdGeom.PrimvarsAPI(prim)
                raw_uvs_np, uv_is_facevarying = self._read_uv_primvar(primvars_api, ("st", "uv"), tc)
                raw_uvs1_np, uv1_is_facevarying = self._read_uv_primvar(primvars_api, ("st1", "uv1"), tc)

            uv0_sig = self._uv_array_sig(raw_uvs_np, uv_is_facevarying)
            uv1_sig = self._uv_array_sig(raw_uvs1_np, uv1_is_facevarying)

            is_proxy = (str(prim_purpose or "").lower() == "proxy")
            has_disp, disp_sig = (
                self._material_resolver.has_displacement(prim, tc, stage)
                if (not is_proxy and self.enable_displacement and abs(self.displacement_scale) > 1e-5)
                else (False, "")
            )
            has_disp_mesh = bool(has_disp)
            world_scale = float(
                (np.linalg.norm(mat_np[0, :3]) + np.linalg.norm(mat_np[1, :3]) + np.linalg.norm(mat_np[2, :3])) / 3.0
            )
            world_scale = max(world_scale, 1e-5)
            eff_subdiv = 0
            if not is_proxy and ((subdiv_scheme and subdiv_scheme.lower() in ("catmullclark", "loop", "bilinear") and counts_len <= 100000) or has_disp_mesh):
                self._has_auto_subdiv_candidates = True
            if not is_proxy and subdiv_scheme and subdiv_scheme.lower() in ("catmullclark", "loop", "bilinear"):
                req_lvl = int(self.subdiv_level)
                if req_lvl < 0:
                    allow_auto = self.default_auto_subdiv_active and (self.default_auto_subdiv_budget_ok or has_disp)
                    req_lvl = 2 if (allow_auto and counts_len <= 100000) else 0
                if req_lvl > 0 and counts_len <= 100000:
                    eff_subdiv = min(req_lvl, 2)
            has_bound_mat = bool(self._material_resolver._get_bound_material(prim) is not None or diff_tex)

            is_time_sampled = is_skinned or has_pts_samples
            est_base_tris = (int(counts_len) * 2) if (indices_len == counts_len * 4) else int(counts_len)
            use_adaptive_disp = bool(
                has_disp
                and self.adaptive_displacement
                and (not cpp_lod_applied)
                and est_base_tris <= 150000
            )
            fp = (
                pts_len,
                counts_len,
                indices_len,
                p0,
                pm,
                p1,
                i_sig,
                eff_subdiv,
                subdiv_scheme,
                disp_sig if has_disp else "",
                round(float(self.displacement_scale), 4) if has_disp else 0.0,
                round(float(self.stage_meters_per_unit), 6) if has_disp else 1.0,
                round(world_scale, 5) if has_disp else 1.0,
                use_adaptive_disp,
                has_bound_mat,
                is_left_handed,
                uv0_sig,
                uv1_sig,
                bool(cpp_lod_applied),
            )
            cache_key = None if is_time_sampled else fp
            geom_key = f"mesh:{hash(fp)}:{tc.GetValue()}" if is_time_sampled else f"mesh:{hash(fp)}"

            if cache_key is not None and cache_key in self.mesh_cache:
                cached_payload = self.mesh_cache[cache_key][1]
                if len(cached_payload) == 13:
                    verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count, l_min, l_max, colors, tangent_signs, uvs1 = cached_payload
                elif len(cached_payload) == 12:
                    verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count, l_min, l_max, colors, tangent_signs = cached_payload
                elif len(cached_payload) == 11:
                    verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count, l_min, l_max, colors = cached_payload
                else:
                    verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count = cached_payload
            elif cd is not None and eff_subdiv == 0 and not has_disp and cd.get("triangulated", False):
                tri_idx_np = cd["tri_idx"]
                wire_idx_np = cd["wire_idx"]
                verts = cd["verts"]
                if len(tri_idx_np) == 0 or len(verts) == 0:
                    return None
                wire_lines = cd["wire_lines"]
                uvs = cd["uvs"]
                uvs1 = cd.get("uvs1")
                flat_norms = cd["flat_norms"]
                smooth_norms = cd["smooth_norms"]
                tangents = cd["tangents"]
                tangent_signs = cd["tangent_signs"]
                l_min = Gf.Vec3d(*cd["l_min"])
                l_max = Gf.Vec3d(*cd["l_max"])
                v_count, f_count = pts_len, counts_len
                colors = np.ones_like(verts)
                if not has_bound_mat:
                    dc_np = cd.get("raw_display_color")
                    if dc_np is not None and len(dc_np) > 1:
                        if len(dc_np) == len(verts):
                            colors = dc_np
                        elif tri_idx_np is not None and len(dc_np) > int(np.max(tri_idx_np)):
                            colors = dc_np[tri_idx_np]
                if cache_key is not None:
                    self.mesh_cache[cache_key] = (
                        fp,
                        (verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count, l_min, l_max, colors, tangent_signs, uvs1),
                    )
            else:
                if cd is not None:
                    pts_np = cd["pts"]
                    counts_np = cd["counts"]
                    indices_np = cd["indices"]
                    uv_len = len(raw_uvs_np) if raw_uvs_np is not None else 0
                    interp_boundary = str(cd["interp_boundary"] or "edgeAndCorner").strip()
                    fvar_linear_mode = str(cd["fvar_linear_mode"] or "cornersPlus1").strip()
                    mesh = UsdGeom.Mesh(prim)
                else:
                    mesh = UsdGeom.Mesh(prim)
                    uv_len = len(raw_uvs_np) if raw_uvs_np is not None else 0
                    pts_np = np.asarray(pts, dtype=np.float32)
                    counts_np = np.asarray(counts, dtype=np.int32)
                    indices_np = np.asarray(indices, dtype=np.int32)

                    interp_boundary = "edgeAndCorner"
                    fvar_linear_mode = "cornersPlus1"
                    try:
                        ib_val = mesh.GetInterpolateBoundaryAttr().Get(tc)
                        if ib_val:
                            interp_boundary = str(ib_val).strip()
                    except Exception:
                        interp_boundary = "edgeAndCorner"
                    try:
                        fv_val = mesh.GetFaceVaryingLinearInterpolationAttr().Get(tc)
                        if fv_val:
                            fvar_linear_mode = str(fv_val).strip()
                    except Exception:
                        fvar_linear_mode = "cornersPlus1"

                deform_topo_steps: Optional[List[Dict[str, Any]]] = ([] if (is_time_sampled and eff_subdiv > 0 and not use_adaptive_disp and not has_disp) else None)
                is_pure_tris_raw = bool(counts_len > 0 and np.all(counts_np == 3))
                is_pure_quads = bool(counts_len > 0 and np.all(counts_np == 4))
                scheme_l = subdiv_scheme.lower()
                if eff_subdiv > 0 and counts_len > 0 and scheme_l == "catmullclark":
                    fv_uvs_cur = None
                    if raw_uvs_np is not None:
                        if uv_is_facevarying and len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np
                        elif (not uv_is_facevarying) and len(raw_uvs_np) == len(pts_np):
                            fv_uvs_cur = raw_uvs_np[indices_np]
                        elif len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np
                    if is_pure_quads and len(indices_np) == counts_len * 4:
                        quads_cur = indices_np.reshape(-1, 4)
                    else:
                        # Pass 1 converts arbitrary tri / mixed / n-gon cages into pure Catmull-Clark quads
                        pts_np, quads_cur, fv_uvs_cur = self._subdivide_poly_catmull_clark_step(
                            pts_np, counts_np, indices_np, fv_uvs_cur,
                            interpolate_boundary=interp_boundary,
                            fvar_linear_mode=fvar_linear_mode,
                            topo_out=deform_topo_steps,
                        )
                    rem_steps = eff_subdiv if (is_pure_quads and len(indices_np) == counts_len * 4) else (eff_subdiv - 1)
                    for _s in range(rem_steps):
                        if len(quads_cur) > 120000:
                            break
                        pts_np, quads_cur, fv_uvs_cur = self._subdivide_quads_step(
                            pts_np, quads_cur, fv_uvs_cur,
                            catmull_clark=True,
                            interpolate_boundary=interp_boundary,
                            fvar_linear_mode=fvar_linear_mode,
                            topo_out=deform_topo_steps,
                        )
                    counts_len = len(quads_cur)
                    counts_np = np.full((counts_len,), 4, dtype=np.int32)
                    indices_np = quads_cur.ravel()
                    if fv_uvs_cur is not None:
                        raw_uvs_np = fv_uvs_cur
                        uv_len = len(raw_uvs_np)
                        uv_is_facevarying = True
                    if use_adaptive_disp and len(quads_cur) * 2 <= 150000:
                        tri_res_ad = self._triangulate_mesh_arrays(counts_np, indices_np)
                        if tri_res_ad is not None:
                            tri_ad, _w_ad, fv_map_ad = tri_res_ad
                            tris_ad = tri_ad.reshape(-1, 3)
                            uv_ad = raw_uvs_np[fv_map_ad] if (raw_uvs_np is not None and len(raw_uvs_np) == len(indices_np)) else None
                            pts_np, tris_ad, uv_ad = self._adaptive_refine_tris_for_displacement(
                                prim, tc, stage, pts_np, tris_ad, uv_ad, world_scale, smooth_surface=True
                            )
                            counts_len = len(tris_ad)
                            counts_np = np.full((counts_len,), 3, dtype=np.int32)
                            indices_np = tris_ad.ravel()
                            if uv_ad is not None:
                                raw_uvs_np = uv_ad
                                uv_len = len(raw_uvs_np)
                elif eff_subdiv > 0 and is_pure_quads and len(indices_np) == counts_len * 4:
                    quads_cur = indices_np.reshape(-1, 4)
                    fv_uvs_cur = None
                    if raw_uvs_np is not None:
                        if len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np
                        elif len(raw_uvs_np) == len(pts_np):
                            fv_uvs_cur = raw_uvs_np[indices_np]
                    use_cc = (scheme_l != "bilinear")
                    for _s in range(eff_subdiv):
                        if len(quads_cur) > 120000:
                            break
                        pts_np, quads_cur, fv_uvs_cur = self._subdivide_quads_step(
                            pts_np, quads_cur, fv_uvs_cur, catmull_clark=use_cc, interpolate_boundary=interp_boundary,
                            topo_out=deform_topo_steps,
                        )
                    counts_len = len(quads_cur)
                    counts_np = np.full((counts_len,), 4, dtype=np.int32)
                    indices_np = quads_cur.ravel()
                    if fv_uvs_cur is not None:
                        raw_uvs_np = fv_uvs_cur
                        uv_len = len(raw_uvs_np)
                    if use_adaptive_disp and len(quads_cur) * 2 <= 150000:
                        tri_res_ad = self._triangulate_mesh_arrays(counts_np, indices_np)
                        if tri_res_ad is not None:
                            tri_ad, _w_ad, fv_map_ad = tri_res_ad
                            tris_ad = tri_ad.reshape(-1, 3)
                            uv_ad = raw_uvs_np[fv_map_ad] if (raw_uvs_np is not None and len(raw_uvs_np) == len(indices_np)) else None
                            pts_np, tris_ad, uv_ad = self._adaptive_refine_tris_for_displacement(
                                prim, tc, stage, pts_np, tris_ad, uv_ad, world_scale, smooth_surface=use_cc
                            )
                            counts_len = len(tris_ad)
                            counts_np = np.full((counts_len,), 3, dtype=np.int32)
                            indices_np = tris_ad.ravel()
                            if uv_ad is not None:
                                raw_uvs_np = uv_ad
                                uv_len = len(raw_uvs_np)
                elif eff_subdiv > 0 and counts_len > 0:
                    if is_pure_tris_raw and len(indices_np) == counts_len * 3:
                        tris_cur = indices_np.reshape(-1, 3)
                        fv_map_pre = None
                    else:
                        tri_res_pre = self._triangulate_mesh_arrays(counts_np, indices_np)
                        if tri_res_pre is None:
                            return None
                        tri_pre, _wire_pre, fv_map_pre = tri_res_pre
                        tris_cur = tri_pre.reshape(-1, 3)
                    fv_uvs_cur = None
                    if raw_uvs_np is not None:
                        if len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np[fv_map_pre] if fv_map_pre is not None else raw_uvs_np
                        elif len(raw_uvs_np) == len(pts_np):
                            fv_uvs_cur = raw_uvs_np[tris_cur.ravel()]
                    use_loop = (scheme_l != "bilinear")
                    for _s in range(eff_subdiv):
                        if len(tris_cur) > 120000:
                            break
                        pts_np, tris_cur, fv_uvs_cur = self._subdivide_tris_step(
                            pts_np, tris_cur, fv_uvs_cur, smooth_loop=use_loop, interpolate_boundary=interp_boundary,
                            topo_out=deform_topo_steps,
                        )
                    if use_adaptive_disp and len(tris_cur) <= 150000:
                        pts_np, tris_cur, fv_uvs_cur = self._adaptive_refine_tris_for_displacement(
                            prim, tc, stage, pts_np, tris_cur, fv_uvs_cur, world_scale, smooth_surface=use_loop
                        )
                    counts_len = len(tris_cur)
                    counts_np = np.full((counts_len,), 3, dtype=np.int32)
                    indices_np = tris_cur.ravel()
                    if fv_uvs_cur is not None:
                        raw_uvs_np = fv_uvs_cur
                        uv_len = len(raw_uvs_np)
                        uv_is_facevarying = True
                elif use_adaptive_disp and counts_len > 0:
                    tri_res_pre = self._triangulate_mesh_arrays(counts_np, indices_np)
                    if tri_res_pre is None:
                        return None
                    tri_pre, _wire_pre, fv_map_pre = tri_res_pre
                    tris_cur = tri_pre.reshape(-1, 3)
                    fv_uvs_cur = None
                    if raw_uvs_np is not None:
                        if uv_is_facevarying and len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np[fv_map_pre]
                        elif len(raw_uvs_np) == len(pts_np):
                            fv_uvs_cur = raw_uvs_np[tris_cur.ravel()]
                        elif len(raw_uvs_np) == len(indices_np):
                            fv_uvs_cur = raw_uvs_np[fv_map_pre]
                    if fv_uvs_cur is None or len(fv_uvs_cur) != len(tris_cur) * 3:
                        tmp_v = pts_np[tris_cur.ravel()]
                        fv_uvs_cur = np.column_stack([tmp_v[:, 0] * 0.5, tmp_v[:, 1] * 0.5]).astype(np.float32)
                    smooth_adapt = (scheme_l in ("catmullclark", "loop"))
                    # Pre-subdivide low-poly primitives (< 4k tris, e.g. Cube/low-poly Sphere) so adaptive pass catches ridges
                    while len(tris_cur) < 4000:
                        pts_np, tris_cur, fv_uvs_cur = self._subdivide_tris_step(
                            pts_np, tris_cur, fv_uvs_cur, smooth_loop=smooth_adapt, interpolate_boundary=interp_boundary
                        )
                    pts_np, tris_cur, fv_uvs_cur = self._adaptive_refine_tris_for_displacement(
                        prim, tc, stage, pts_np, tris_cur, fv_uvs_cur, world_scale, smooth_surface=smooth_adapt
                    )
                    counts_len = len(tris_cur)
                    counts_np = np.full((counts_len,), 3, dtype=np.int32)
                    indices_np = tris_cur.ravel()
                    if fv_uvs_cur is not None:
                        raw_uvs_np = fv_uvs_cur
                        uv_len = len(raw_uvs_np)
                        uv_is_facevarying = True

                v_count, f_count = len(pts_np), len(counts_np)

                tri_res = self._triangulate_mesh_arrays(counts_np, indices_np)
                if tri_res is None:
                    return None
                tri_idx_np, wire_idx_np, fv_map_idx = tri_res
                if len(tri_idx_np) == 0:
                    return None
                verts = pts_np[tri_idx_np]
                wire_lines = pts_np[wire_idx_np]

                # Read UVs if present
                uvs = self._map_uv_array(
                    raw_uvs_np if (raw_uvs_np is not None and uv_len > 0) else None,
                    uv_is_facevarying,
                    len(pts_np),
                    len(indices_np),
                    tri_idx_np,
                    fv_map_idx,
                )
                if eff_subdiv == 0 and not use_adaptive_disp and raw_uvs1_np is not None:
                    uvs1 = self._map_uv_array(
                        raw_uvs1_np,
                        uv1_is_facevarying,
                        len(pts_np),
                        len(indices_np),
                        tri_idx_np,
                        fv_map_idx,
                    )

                if uvs is None or len(uvs) != len(verts):
                    # Planar fallback UVs based on XZ or XY
                    uvs = np.zeros((len(verts), 2), dtype=np.float32)
                    uvs[:, 0] = verts[:, 0] * 0.5
                    uvs[:, 1] = verts[:, 1] * 0.5

                # Compute flat & angle-weighted smooth normals
                n_pts = len(pts_np)
                fn, flat_norms, v_norms_unit = self._compute_tri_and_angle_normals(
                    pts_np, tri_idx_np, is_left_handed
                )

                # Evaluate displacement per face-vertex UV first (avoids UV seam averaging), then scatter-average to welded vertices
                displaced_applied = False
                if has_disp and len(uvs) == len(tri_idx_np):
                    pts_np, verts, fn, flat_norms, v_norms_unit, wire_lines, displaced_applied = (
                        self._apply_displacement_to_welded_mesh(
                            prim, tc, stage, pts_np, tri_idx_np, verts, uvs,
                            fn, flat_norms, v_norms_unit, world_scale,
                            is_left_handed=is_left_handed, wire_lines=wire_lines, wire_idx_np=wire_idx_np,
                        )
                    )

                smooth_norms = v_norms_unit[tri_idx_np].astype(np.float32)
                if eff_subdiv == 0 and not displaced_applied and not is_skinned:
                    try:
                        n_attr = mesh.GetNormalsAttr()
                        raw_norms = n_attr.Get(tc) if (n_attr and n_attr.HasValue()) else None
                        if raw_norms and len(raw_norms) > 0:
                            rn_np = np.asarray(raw_norms, dtype=np.float32)
                            n_interp = str(mesh.GetNormalsInterpolation() or "")
                            mapped_n = None
                            if n_interp == UsdGeom.Tokens.faceVarying and len(rn_np) == len(indices_np):
                                mapped_n = rn_np[fv_map_idx]
                            elif len(rn_np) == len(pts_np):
                                mapped_n = rn_np[tri_idx_np]
                            elif len(rn_np) == len(verts):
                                mapped_n = rn_np
                            if mapped_n is not None and len(mapped_n) == len(verts):
                                mn_len = np.sqrt(
                                    mapped_n[:, 0] ** 2 + mapped_n[:, 1] ** 2 + mapped_n[:, 2] ** 2
                                )[:, None]
                                good_n = mn_len[:, 0] > 1e-8
                                if np.all(good_n):
                                    smooth_norms = (mapped_n / mn_len).astype(np.float32)
                                elif np.any(good_n):
                                    normed = np.where(good_n[:, None], mapped_n / np.where(good_n[:, None], mn_len, 1.0), smooth_norms)
                                    smooth_norms = normed.astype(np.float32)
                    except Exception as _exc:
                        _LOGGER.debug("Skinned normals evaluation failed on %s: %s", prim.GetPath(), _exc)

                # Calculate smooth welded tangents & exact per-vertex bitangent handedness
                # (Handles both UV reflections det<0 and leftHanded USD mesh orientation)
                tangents, tangent_signs, _vt, _vb = self._compute_welded_tangents(
                    n_pts, tri_idx_np, verts, uvs, fn, v_norms_unit=None
                )

                p_min = np.min(pts_np, axis=0)
                p_max = np.max(pts_np, axis=0)
                l_min = Gf.Vec3d(float(p_min[0]), float(p_min[1]), float(p_min[2]))
                l_max = Gf.Vec3d(float(p_max[0]), float(p_max[1]), float(p_max[2]))
                colors = np.ones_like(verts)

                # Only use per-vertex / faceVarying displayColor when no material is bound
                if not has_bound_mat:
                    try:
                        dc_pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
                        if dc_pv and dc_pv.HasValue():
                            dc_vals = dc_pv.ComputeFlattened(tc)
                            if dc_vals and len(dc_vals) > 1:
                                dc_np = np.asarray(dc_vals, dtype=np.float32)
                                if len(dc_np) == len(verts):
                                    colors = dc_np
                                elif tri_idx_np is not None and len(dc_np) > int(np.max(tri_idx_np)):
                                    colors = dc_np[tri_idx_np]
                    except Exception as _exc:
                        _LOGGER.debug("Per-vertex displayColor read failed on %s: %s", prim.GetPath(), _exc)

                if cache_key is not None:
                    self.mesh_cache[cache_key] = (
                        fp,
                        (verts, smooth_norms, flat_norms, uvs, tangents, wire_lines, v_count, f_count, l_min, l_max, colors, tangent_signs, uvs1),
                    )

        elif prim.IsA(UsdGeom.Cube):
            sz = UsdGeom.Cube(prim).GetSizeAttr().Get(tc) or 2.0
            geom_key = f"proc:cube:{float(sz):.4f}"
            verts, flat_norms, uvs, tangents, wire_lines, v_count, f_count = ProceduralMeshGenerator.make_cube(sz)
            smooth_norms = flat_norms
        elif prim.IsA(UsdGeom.Sphere):
            rad = UsdGeom.Sphere(prim).GetRadiusAttr().Get(tc) or 1.0
            geom_key = f"proc:sphere:{float(rad):.4f}"
            verts, smooth_norms, uvs, tangents, wire_lines, v_count, f_count = ProceduralMeshGenerator.make_sphere(rad)
            flat_norms = smooth_norms
        elif prim.IsA(UsdGeom.Cylinder):
            cyl = UsdGeom.Cylinder(prim)
            rad = cyl.GetRadiusAttr().Get(tc) or 1.0
            h = cyl.GetHeightAttr().Get(tc) or 2.0
            ax = str(cyl.GetAxisAttr().Get(tc) or "Z")
            geom_key = f"proc:cyl:{float(rad):.4f}:{float(h):.4f}:{ax}"
            verts, smooth_norms, uvs, tangents, wire_lines, v_count, f_count = ProceduralMeshGenerator.make_cylinder_or_cone(rad, rad, h, ax)
            flat_norms = smooth_norms
        elif prim.IsA(UsdGeom.Cone):
            cone = UsdGeom.Cone(prim)
            rad = cone.GetRadiusAttr().Get(tc) or 1.0
            h = cone.GetHeightAttr().Get(tc) or 2.0
            ax = str(cone.GetAxisAttr().Get(tc) or "Z")
            geom_key = f"proc:cone:{float(rad):.4f}:{float(h):.4f}:{ax}"
            verts, smooth_norms, uvs, tangents, wire_lines, v_count, f_count = ProceduralMeshGenerator.make_cylinder_or_cone(rad, 0.0, h, ax)
            flat_norms = smooth_norms
        elif prim.IsA(UsdGeom.Capsule):
            cap = UsdGeom.Capsule(prim)
            rad = cap.GetRadiusAttr().Get(tc) or 0.5
            h = cap.GetHeightAttr().Get(tc) or 2.0
            ax = str(cap.GetAxisAttr().Get(tc) or "Z")
            geom_key = f"proc:cap:{float(rad):.4f}:{float(h):.4f}:{ax}"
            verts, smooth_norms, uvs, tangents, wire_lines, v_count, f_count = ProceduralMeshGenerator.make_capsule(rad, h, ax)
            flat_norms = smooth_norms
        elif prim.IsA(UsdGeom.Curves):
            return BasisCurvesExtractor(self._material_resolver, self.compute_world_aabb).extract(
                prim, tc, xform_cache, bbox_cache, stage, prim_purpose
            )
        elif prim.IsA(UsdGeom.Points):
            return PointsExtractor(self._material_resolver, self.compute_world_aabb).extract(
                prim, tc, xform_cache, bbox_cache, stage, prim_purpose
            )

        if verts is None or len(verts) == 0:
            return None

        # Support MaterialX displacement & adaptive tessellation on procedural UsdGeom Gprims
        if not prim.IsA(UsdGeom.Mesh) and str(prim_purpose or "").lower() != "proxy":
            if self.enable_displacement and abs(self.displacement_scale) > 1e-5 and uvs is not None and len(uvs) == len(verts):
                has_p_disp, p_disp_sig = self._material_resolver.has_displacement(prim, tc, stage)
                if has_p_disp:
                    w_scale = max(float(
                        (np.linalg.norm(mat_np[0, :3]) + np.linalg.norm(mat_np[1, :3]) + np.linalg.norm(mat_np[2, :3])) / 3.0
                    ), 1e-5)
                    q_verts = np.round(verts.astype(np.float64), 5)
                    _u, first_idx, inv_idx = np.unique(q_verts, axis=0, return_index=True, return_inverse=True)
                    pts_p = verts[first_idx].astype(np.float32)
                    tris_p = inv_idx.astype(np.int32).reshape(-1, 3)
                    valid_tri = (tris_p[:, 0] != tris_p[:, 1]) & (tris_p[:, 1] != tris_p[:, 2]) & (tris_p[:, 2] != tris_p[:, 0])
                    if not np.all(valid_tri):
                        tris_p = tris_p[valid_tri]
                        uvs_p = uvs.reshape(-1, 3, 2)[valid_tri].reshape(-1, 2).astype(np.float32)
                    else:
                        uvs_p = uvs.astype(np.float32)
                    if len(tris_p) > 0:
                        smooth_p = bool(prim.IsA(UsdGeom.Sphere) or prim.IsA(UsdGeom.Capsule))
                        if self.adaptive_displacement and len(tris_p) <= 150000:
                            while len(tris_p) < 4000:
                                pts_p, tris_p, uvs_p = self._subdivide_tris_step(
                                    pts_p, tris_p, uvs_p, smooth_loop=smooth_p, interpolate_boundary="edgeAndCorner"
                                )
                            pts_p, tris_p, uvs_p = self._adaptive_refine_tris_for_displacement(
                                prim, tc, stage, pts_p, tris_p, uvs_p, w_scale, smooth_surface=smooth_p
                            )
                        tri_idx_p = tris_p.ravel()
                        verts_p = pts_p[tri_idx_p]
                        fn_p, flat_p, vn_u_p = self._compute_tri_and_angle_normals(pts_p, tri_idx_p, False)
                        wire_idx_p = np.column_stack([
                            tris_p[:, 0], tris_p[:, 1], tris_p[:, 1], tris_p[:, 2], tris_p[:, 2], tris_p[:, 0]
                        ]).ravel()
                        pts_p, verts, fn_p, flat_norms, vn_u_p, wire_lines, disp_ok = (
                            self._apply_displacement_to_welded_mesh(
                                prim, tc, stage, pts_p, tri_idx_p, verts_p, uvs_p,
                                fn_p, flat_p, vn_u_p, w_scale,
                                is_left_handed=False, wire_lines=None, wire_idx_np=wire_idx_p,
                            )
                        )
                        if disp_ok:
                            uvs = uvs_p
                            smooth_norms = vn_u_p[tri_idx_p].astype(np.float32)
                            tangents, tangent_signs, _vt, _vb = self._compute_welded_tangents(
                                len(pts_p), tri_idx_p, verts, uvs, fn_p, v_norms_unit=None
                            )
                            v_count = len(pts_p)
                            f_count = len(tris_p)
                            has_disp_mesh = True
                            geom_key = (
                                f"{geom_key}:disp={p_disp_sig}:{round(float(self.displacement_scale), 4)}"
                                f":{round(float(self.stage_meters_per_unit), 6)}:{round(w_scale, 5)}:{int(bool(self.adaptive_displacement))}"
                            )

        # Compute tight local and world bounds (reusing cached l_min/l_max/colors for static meshes)
        if l_min is None or l_max is None:
            p_min = np.min(verts, axis=0)
            p_max = np.max(verts, axis=0)
            l_min = Gf.Vec3d(float(p_min[0]), float(p_min[1]), float(p_min[2]))
            l_max = Gf.Vec3d(float(p_max[0]), float(p_max[1]), float(p_max[2]))
        w_min, w_max = self.compute_world_aabb(l_min, l_max, mat_np)

        if colors is None:
            colors = np.ones_like(verts)

        cm = ColorManager.get_instance()
        authored_cs_map = dict(getattr(self._material_resolver, "_tex_authored_cs", {}) or {})
        ir_authored_cs = getattr(mat_ir, "tex_authored_cs", None)
        if ir_authored_cs:
            authored_cs_map.update(ir_authored_cs)

        diffuse_is_srgb = True
        diffuse_colorspace = 0
        if diff_tex:
            resolved_cs = (authored_cs_map.get(diff_tex) or cm.resolve_file_colorspace(diff_tex)).lower()
            diffuse_is_srgb = not cm.is_linear_colorspace(resolved_cs)
            if "linear" in resolved_cs or "lin_" in resolved_cs or "raw" in resolved_cs:
                diffuse_colorspace = 1
            elif "acescg" in resolved_cs:
                diffuse_colorspace = 2
            elif "aces2065" in resolved_cs:
                diffuse_colorspace = 3
            else:
                diffuse_colorspace = 0

        rough_is_srgb = False
        if rough_tex:
            resolved_rough_cs = (authored_cs_map.get(rough_tex) or cm.resolve_file_colorspace(rough_tex)).lower()
            rough_is_srgb = not cm.is_linear_colorspace(resolved_rough_cs)

        norm_mat = compute_normal_matrix(mat_np)
        double_sided = False
        is_cw = False
        if prim.IsA(UsdGeom.Mesh):
            if cd is not None:
                double_sided = bool(cd["double_sided"])
                is_lh = bool(cd["is_left_handed"])
            else:
                mesh_api = UsdGeom.Mesh(prim)
                try:
                    ds_val = mesh_api.GetDoubleSidedAttr().Get(tc)
                    double_sided = bool(ds_val) if ds_val is not None else False
                except Exception:
                    double_sided = False
                try:
                    ori_val = mesh_api.GetOrientationAttr().Get(tc)
                    is_lh = (str(ori_val) == "leftHanded")
                except Exception:
                    is_lh = False
            neg_det = float(np.linalg.det(mat_np[:3, :3])) < 0.0
            is_cw = bool(is_lh ^ neg_det)
        mat_ir = _dc_replace(mat_ir)
        mat_ir.double_sided = bool(getattr(mat_ir, "double_sided", False) or double_sided)
        mat_ir.rough_is_srgb = rough_is_srgb
        opacity = float(mat_ir.opacity)
        if cd is not None and inst_cd is not None:
            if inst_cd.get("has_display_opacity", False):
                opacity *= float(inst_cd["display_opacity"])
        else:
            try:
                do_attr = UsdGeom.Gprim(prim).GetDisplayOpacityAttr()
                if do_attr and do_attr.HasValue():
                    do_vals = do_attr.Get(tc)
                    if do_vals and len(do_vals) > 0:
                        opacity *= float(max(0.0, min(1.0, float(do_vals[0]))))
            except Exception as _exc:
                _LOGGER.debug("displayOpacity read failed on %s: %s", prim.GetPath(), _exc)
        mat_ir.opacity = opacity
        batch_udims: Dict[str, Dict[int, str]] = {}
        udim_reg: Dict[str, Dict[int, str]] = dict(getattr(self._material_resolver, "_tex_udim_tiles", {}) or {})
        ir_udims = getattr(mat_ir, "udim_tiles", None)
        if ir_udims:
            udim_reg.update(ir_udims)
        if udim_reg:
            for ch_path in (
                diff_tex,
                norm_tex,
                rough_tex,
                metal_tex,
                mat_ir.opacity_tex_path,
                mat_ir.emission_tex_path,
                getattr(mat_ir, "orm_tex_path", None),
            ):
                if ch_path:
                    np_p = os.path.normpath(os.path.abspath(ch_path))
                    tmap = udim_reg.get(ch_path) or udim_reg.get(np_p)
                    if tmap and len(tmap) >= 1:
                        batch_udims[np_p] = dict(tmap)
        return RenderPrimBatch(
            prim_path=prim.GetPath().pathString,
            transform_matrix=mat_np,
            world_bbox_min=w_min,
            world_bbox_max=w_max,
            local_bbox_min=l_min,
            local_bbox_max=l_max,
            vertices=verts,
            smooth_normals=smooth_norms,
            flat_normals=flat_norms,
            uvs=uvs,
            tangents=tangents,
            colors=colors,
            wire_vertices=wire_lines if wire_lines is not None and len(wire_lines) > 0 else verts,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            diffuse_tex_path=diff_tex,
            normal_tex_path=norm_tex,
            roughness_tex_path=rough_tex,
            metallic_tex_path=metal_tex,
            opacity_tex_path=mat_ir.opacity_tex_path,
            vertex_count=v_count,
            face_count=f_count,
            purpose=prim_purpose,
            diffuse_is_srgb=diffuse_is_srgb,
            diffuse_colorspace=diffuse_colorspace,
            normal_matrix=norm_mat,
            geom_key=geom_key or prim.GetPath().pathString,
            double_sided=double_sided,
            is_cw=is_cw,
            _model_f32=np.ascontiguousarray(mat_np, dtype=np.float32).ravel(),
            _norm_f32=np.ascontiguousarray(norm_mat, dtype=np.float32).ravel(),
            skel_path=skel_path,
            _tri_idx=tri_idx_np,
            _wire_idx=wire_idx_np,
            alpha_cutout=bool(mat_ir.alpha_cutout),
            normal_scale=float(mat_ir.normal_scale),
            base_remap=mat_ir.base_remap,
            base_gamma=float(mat_ir.base_gamma),
            rough_remap=mat_ir.rough_remap,
            rough_gamma=float(mat_ir.rough_gamma),
            rough_gamma_encode=bool(mat_ir.rough_gamma_encode),
            rough_is_srgb=rough_is_srgb,
            opacity=opacity,
            ior=float(mat_ir.ior),
            transmission=float(mat_ir.transmission),
            transmission_color=tuple(mat_ir.transmission_color),
            transmission_depth=float(mat_ir.transmission_depth),
            thin_walled=bool(mat_ir.thin_walled),
            subsurface=float(mat_ir.subsurface),
            subsurface_color=tuple(mat_ir.subsurface_color),
            subsurface_radius=tuple(mat_ir.subsurface_radius),
            subsurface_anisotropy=float(mat_ir.subsurface_anisotropy),
            coat_weight=float(mat_ir.coat_weight),
            coat_roughness=float(mat_ir.coat_roughness),
            coat_ior=float(mat_ir.coat_ior),
            coat_color=tuple(mat_ir.coat_color),
            specular_weight=float(mat_ir.specular_weight),
            specular_color=tuple(mat_ir.specular_color),
            emission_color=tuple(mat_ir.emission_color),
            emission_weight=float(mat_ir.emission_weight),
            emission_tex_path=mat_ir.emission_tex_path,
            flip_tangent_u=bool(getattr(mat_ir, "flip_tangent_u", False)),
            flip_tangent_v=bool(getattr(mat_ir, "flip_tangent_v", False)),
            uv_translate=tuple(getattr(mat_ir, "uv_translate", (0.0, 0.0))),
            uv_rotate=float(getattr(mat_ir, "uv_rotate", 0.0)),
            uv_scale=tuple(getattr(mat_ir, "uv_scale", (1.0, 1.0))),
            enable_orm_texture=bool(getattr(mat_ir, "enable_orm_texture", False)),
            orm_tex_path=getattr(mat_ir, "orm_tex_path", None),
            udim_tiles=batch_udims or None,
            material_ir=mat_ir,
            tangent_signs=tangent_signs,
            _deform_topo_steps=deform_topo_steps,
            _deform_is_lh=bool(is_left_handed) if prim.IsA(UsdGeom.Mesh) else False,
            _deform_has_disp=bool(has_disp_mesh) if prim.IsA(UsdGeom.Mesh) else False,
            uvs1=uvs1,
            proto_key=cpp_proto_key if prim.IsA(UsdGeom.Mesh) else None,
            lod_applied=bool(cpp_lod_applied) if prim.IsA(UsdGeom.Mesh) else False,
        )


class PointInstancerExtractor:
    """Extracts GPU-instanced RenderPrimBatch entries for a UsdGeom.PointInstancer."""

    def __init__(self, gprim_extractor: GprimBatchExtractor, stage_id: Optional[int] = None):
        self._gprim_extractor = gprim_extractor
        self._stage_id = stage_id

    @staticmethod
    def _has_own_invisible(prim: Usd.Prim, tc: Usd.TimeCode) -> bool:
        """Checks authored visibility on `prim` itself (ignoring invisible ancestor prototype scopes)."""
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
            return False
        va = UsdGeom.Imageable(prim).GetVisibilityAttr()
        if not va or not va.HasAuthoredValueOpinion():
            return False
        return va.Get(tc) == UsdGeom.Tokens.invisible

    def _extract_prototype_templates(
        self,
        proto_prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Usd.Stage,
    ) -> list[Tuple[RenderPrimBatch, np.ndarray]]:
        """Extract all active, visible Gprim templates under `proto_prim` with relative transforms."""
        proto_world = np.array(xform_cache.GetLocalToWorldTransform(proto_prim), dtype=np.float64)
        try:
            proto_world_inv = np.linalg.inv(proto_world)
        except Exception:
            proto_world_inv = np.eye(4, dtype=np.float64)

        templates: list[Tuple[RenderPrimBatch, np.ndarray]] = []
        proto_range = iter(Usd.PrimRange(proto_prim, Usd.TraverseInstanceProxies()))
        for sub_prim in proto_range:
            if not sub_prim.IsActive():
                continue
            if self._has_own_invisible(sub_prim, tc):
                proto_range.PruneChildren()
                continue
            if not sub_prim.IsA(UsdGeom.Gprim):
                continue
            sub_purpose = compute_prim_purpose(sub_prim)
            if not is_purpose_visible(sub_prim, sub_purpose, tc):
                continue
            tmpl = self._gprim_extractor._extract_gprim_batch(
                sub_prim, tc, xform_cache, bbox_cache, stage, sub_purpose
            )
            if tmpl is None or len(tmpl.vertices) == 0:
                continue
            sub_world = np.array(xform_cache.GetLocalToWorldTransform(sub_prim), dtype=np.float64)
            templates.append((tmpl, sub_world @ proto_world_inv))
        return templates

    @staticmethod
    def _emit_instancer_group_batches(
        instancer_prim: Usd.Prim,
        instancer_path: str,
        tc: Usd.TimeCode,
        prim_purpose: str,
        templates: list[Tuple[RenderPrimBatch, np.ndarray]],
        p_mats: np.ndarray,
    ) -> list[RenderPrimBatch]:
        from usd_composer.renderer.scene_index import clone_batch_as_instance_group

        out_batches: list[RenderPrimBatch] = []
        for tmpl, rel_mat in templates:
            eff_purpose = resolve_inherited_purpose(prim_purpose, getattr(tmpl, "purpose", "default"))
            if not is_purpose_visible(instancer_prim, eff_purpose, tc):
                continue
            rel_f32 = np.asarray(rel_mat, dtype=np.float32).reshape(4, 4)
            world_mats = np.matmul(rel_f32[None, :, :], p_mats)
            out_batches.append(
                clone_batch_as_instance_group(
                    tmpl=tmpl,
                    prim_path=instancer_path,
                    matrices=world_mats,
                    purpose=eff_purpose,
                    instancer_path=instancer_path,
                    prototype_path=tmpl.prim_path,
                )
            )
        return out_batches

    def extract_batches(
        self,
        instancer_prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
    ) -> list[RenderPrimBatch]:
        instancer_path = instancer_prim.GetPath().pathString
        if (
            self._stage_id is not None
            and _NATIVE is not None
            and hasattr(_NATIVE, "usd_extract_point_instancer")
            and stage is not None
        ):
            try:
                tc_cpp = float("nan") if tc.IsDefault() else float(tc.GetValue())
                res = _NATIVE.usd_extract_point_instancer(int(self._stage_id), instancer_path, tc_cpp)
                if res.get("ok"):
                    out_batches: list[RenderPrimBatch] = []
                    for _p_idx, proto_target_str, p_mats in res.get("groups", []):
                        proto_prim = stage.GetPrimAtPath(Sdf.Path(proto_target_str))
                        if not proto_prim or not proto_prim.IsValid() or not proto_prim.IsActive():
                            continue
                        if self._has_own_invisible(proto_prim, tc):
                            continue
                        templates = self._extract_prototype_templates(proto_prim, tc, xform_cache, bbox_cache, stage)
                        if templates:
                            out_batches.extend(
                                self._emit_instancer_group_batches(
                                    instancer_prim, instancer_path, tc, prim_purpose, templates, p_mats
                                )
                            )
                    return out_batches
            except Exception as _exc:
                _LOGGER.warning("Native C++ PointInstancer extraction fallback to Python on %s: %s", instancer_path, _exc)
        instancer = UsdGeom.PointInstancer(instancer_prim)
        proto_rel = instancer.GetPrototypesRel()
        proto_targets = proto_rel.GetTargets() if proto_rel else []
        proto_indices = instancer.GetProtoIndicesAttr().Get(tc)
        if not proto_targets or not proto_indices:
            return []

        try:
            inst_local_mats = instancer.ComputeInstanceTransformsAtTime(tc, tc)
        except Exception:
            return []
        if not inst_local_mats:
            return []

        # Map visible instance indices (respecting invisibleIds mask) to protoIndices
        mask = None
        try:
            mask = instancer.ComputeMaskAtTime(tc)
        except Exception:
            mask = None
        if mask and len(mask) == len(proto_indices):
            vis_proto_indices = [int(proto_indices[i]) for i, m in enumerate(mask) if m]
        else:
            vis_proto_indices = [int(p) for p in proto_indices]

        if len(vis_proto_indices) != len(inst_local_mats):
            n = min(len(vis_proto_indices), len(inst_local_mats))
            vis_proto_indices = vis_proto_indices[:n]
            inst_local_mats = inst_local_mats[:n]

        instancer_world_mat = np.array(xform_cache.GetLocalToWorldTransform(instancer_prim), dtype=np.float64)

        # Extract each prototype's Gprims ONCE (with relative transform to prototype root)
        proto_templates: Dict[int, list[Tuple[RenderPrimBatch, np.ndarray]]] = {}
        for p_idx in set(vis_proto_indices):
            if p_idx < 0 or p_idx >= len(proto_targets):
                continue
            proto_prim = stage.GetPrimAtPath(proto_targets[p_idx]) if stage else None
            if not proto_prim or not proto_prim.IsValid() or not proto_prim.IsActive():
                continue
            if self._has_own_invisible(proto_prim, tc):
                continue
            proto_templates[p_idx] = self._extract_prototype_templates(
                proto_prim, tc, xform_cache, bbox_cache, stage
            )

        if not proto_templates:
            return []

        vis_p = np.asarray(vis_proto_indices, dtype=np.int32)
        vis_l = np.asarray(inst_local_mats, dtype=np.float32).reshape(-1, 4, 4)
        iw_f32 = np.asarray(instancer_world_mat, dtype=np.float32).reshape(4, 4)
        all_inst_worlds = np.matmul(vis_l, iw_f32[None, :, :])

        out_batches = []
        for p_idx, templates in proto_templates.items():
            if not templates:
                continue
            p_mask = vis_p == int(p_idx)
            if not np.any(p_mask):
                continue
            out_batches.extend(
                self._emit_instancer_group_batches(
                    instancer_prim, instancer_path, tc, prim_purpose, templates, all_inst_worlds[p_mask]
                )
            )
        return out_batches
