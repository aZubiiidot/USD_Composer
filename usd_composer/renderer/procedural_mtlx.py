"""
Procedural MaterialX / UsdShade Subgraph Evaluator & Texture Baker.

Evaluates 3D/2D procedural nodes (UnifiedNoise3D, Noise3D, Fractal3D, WorleyNoise3D,
CellNoise3D, Checkerboard, Ramp4, RampLR/TB, SplitLR/TB), TriplanarProjection,
TiledImage/Place2D/UsdTransform2d, Normal/Bump, Channel/Convert, and Math/Color chains
into cached tileable PNG textures so both OpenGL and RTX/OptiX viewports render them live.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdShade


_CACHE_DIR = os.path.join(tempfile.gettempdir(), "usd_composer_proc_mtlx")
_MEM_CACHE: Dict[str, Optional[str]] = {}
_TEX_SIZE = 512

_PROCEDURAL_TOKENS = (
    # Procedural 2D/3D generators
    "unifiednoise", "noise3d", "noise2d", "fractal", "worley", "cellnoise",
    "checkerboard", "ramp4", "ramplr", "ramptb", "splitlr", "splittb",
    "triplanar", "tiledimage", "constant", "blackbody",
    # Math ops (NOTE: `remap`, `power`, `normalmap`, `convert`, `place2d`, `usdtransform2d`
    # are handled natively on GPU for full-res / UDIM textures and are intentionally excluded here!)
    "multiply", "add", "subtract", "divide", "clamp", "absval",
    "sin", "cos", "tan", "min", "max", "smoothstep", "floor", "ceil",
    "round", "modulo", "exp", "ln", "sqrt", "sign", "invert", "mix",
    "dotproduct", "normalize", "magnitude",
    # Color & Compositing
    "colorcorrect", "hsvadjust", "contrast", "saturate", "luminance",
    "range", "over", "overlay", "burn", "dodge", "screen",
    "hsvtorgb", "rgbtohsv", "premult", "unpremult",
    # Bump & Channel ops
    "bump", "heighttonormal",
    "combine", "separate", "extract", "swizzle", "switch",
)


def _read_attr_val(inp: Optional[UsdShade.Input], tc: Usd.TimeCode) -> Any:
    if not inp:
        return None
    val = inp.Get(tc)
    if val is None:
        val = inp.Get(Usd.TimeCode.Default())
    return val


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (Gf.Vec2f, Gf.Vec2d, Gf.Vec3f, Gf.Vec3d, Gf.Vec4f, Gf.Vec4d, tuple, list)):
        val = val[0] if len(val) > 0 else default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _to_vec2(val: Any, default: Tuple[float, float] = (1.0, 1.0)) -> Tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        f = _to_float(val, default[0])
        return (f, f)
    if isinstance(val, (Gf.Vec2f, Gf.Vec2d, Gf.Vec3f, Gf.Vec3d, Gf.Vec4f, Gf.Vec4d, tuple, list)) and len(val) >= 2:
        return (_to_float(val[0], default[0]), _to_float(val[1], default[1]))
    return default


def _to_vec3(val: Any, default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        v = _to_float(val, default[0])
        return (v, v, v)
    if isinstance(val, (Gf.Vec3f, Gf.Vec3d, Gf.Vec4f, Gf.Vec4d, tuple, list)) and len(val) >= 3:
        return (
            _to_float(val[0], default[0]),
            _to_float(val[1], default[1]),
            _to_float(val[2], default[2]),
        )
    if isinstance(val, (Gf.Vec2f, Gf.Vec2d, tuple, list)) and len(val) >= 2:
        return (_to_float(val[0], default[0]), _to_float(val[1], default[1]), 0.0)
    return default


def _matches_op(iid: str, op: str) -> bool:
    """Matches MaterialX `ND_<op>_...` or exact/token shader IDs without false positives."""
    low = iid.lower()
    return (
        low == op
        or low.startswith(f"nd_{op}_")
        or low.startswith(f"nd_{op}")
        and (len(low) == len(f"nd_{op}") or low[len(f"nd_{op}")] in ("_", "2", "3", "4"))
        or f"_{op}_" in low
    )


def _hash_subgraph(shader_in: UsdShade.Input, tc: Usd.TimeCode, visited: Optional[Set[str]] = None) -> str:
    if visited is None:
        visited = set()
    conns = shader_in.GetConnectedSources()
    if not conns or not conns[0]:
        return f"val:{repr(_read_attr_val(shader_in, tc))}"

    src = conns[0][0]
    prim = src.source.GetPrim()
    src_name = str(getattr(src, "sourceName", "") or "")
    key = f"{prim.GetPath().pathString}:{src_name}"
    if key in visited:
        return f"cycle:{key}"
    visited.add(key)

    if prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(prim)
        op = ng.GetOutput(src_name) if src_name else (ng.GetOutputs()[0] if ng.GetOutputs() else None)
        return _hash_subgraph(op, tc, visited) if op else key

    sh = UsdShade.Shader(prim)
    id_attr = sh.GetIdAttr()
    sh_id = str(id_attr.Get() or "") if id_attr else ""
    parts = [f"id={sh_id}", f"out={src_name}"]
    for inp in sorted(sh.GetInputs(), key=lambda i: i.GetBaseName()):
        bname = inp.GetBaseName()
        if inp.HasConnectedSource():
            parts.append(f"{bname}=({_hash_subgraph(inp, tc, set(visited))})")
        else:
            v = _read_attr_val(inp, tc)
            if v is not None:
                parts.append(f"{bname}={repr(v)}")
    return "|".join(parts)


def _subgraph_has_generator(shader_in: Optional[UsdShade.Input], visited: Optional[Set[str]] = None) -> bool:
    if not shader_in or not shader_in.HasConnectedSource():
        return False
    if visited is None:
        visited = set()
    conns = shader_in.GetConnectedSources()
    if not conns or not conns[0]:
        return False
    src_prim = conns[0][0].source.GetPrim()
    pstr = src_prim.GetPath().pathString
    if pstr in visited:
        return False
    visited.add(pstr)
    if src_prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(src_prim)
        for o in ng.GetOutputs():
            if _subgraph_has_generator(o, visited):
                return True
        return False
    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""
    # Plain ND_image or UsdUVTexture without upstream UV transforms does NOT require procedural baking
    if any(tok in iid for tok in _PROCEDURAL_TOKENS):
        # Avoid false-positive on "image" containing "in" or "min" etc.; check carefully for short tokens
        for tok in _PROCEDURAL_TOKENS:
            if len(tok) <= 4:
                if _matches_op(iid, tok):
                    return True
            elif tok in iid:
                return True
    for inp in sh.GetInputs():
        if inp.HasConnectedSource() and _subgraph_has_generator(inp, visited):
            return True
    return False


def _value_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fast deterministic periodic 3D value noise in [0, 1]."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = x - ix
    fy = y - iy
    fz = z - iz

    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def _h(px, py, pz):
        n = (px * 73856093) ^ (py * 19349663) ^ (pz * 83492791) ^ (seed * 2654435761)
        n = (n ^ (n >> 13)) * 1274126177
        n = n ^ (n >> 16)
        return (n & 0xFFFF).astype(np.float32) / 65535.0

    c000 = _h(ix, iy, iz)
    c100 = _h(ix + 1, iy, iz)
    c010 = _h(ix, iy + 1, iz)
    c110 = _h(ix + 1, iy + 1, iz)
    c001 = _h(ix, iy, iz + 1)
    c101 = _h(ix + 1, iy, iz + 1)
    c011 = _h(ix, iy + 1, iz + 1)
    c111 = _h(ix + 1, iy + 1, iz + 1)

    nx00 = c000 + (c100 - c000) * ux
    nx10 = c010 + (c110 - c010) * ux
    nx01 = c001 + (c101 - c001) * ux
    nx11 = c011 + (c111 - c011) * ux
    nxy0 = nx00 + (nx10 - nx00) * uy
    nxy1 = nx01 + (nx11 - nx01) * uy
    return nxy0 + (nxy1 - nxy0) * uz


def _parse_noise_type(val: Any) -> int:
    """Maps MaterialX unifiednoise3d `type` (int 0..3 OR string 'Perlin'|'Cell'|'Worley'|'Fractal') -> 0..3."""
    if val is None:
        return 0
    if isinstance(val, str):
        s = val.strip().lower()
        if "cell" in s:
            return 1
        if "worley" in s:
            return 2
        if "fractal" in s:
            return 3
        if "perlin" in s:
            return 0
    return max(0, min(3, int(_to_float(val, 0.0))))


def _parse_worley_solid(val: Any) -> bool:
    """Maps MaterialX worley `style` (int 0/1 OR string 'Distance'|'Solid') -> bool."""
    if val is None:
        return False
    if isinstance(val, str):
        return "solid" in val.strip().lower()
    return int(_to_float(val, 0.0)) == 1


def _parse_upaxis(val: Any) -> int:
    """Maps MaterialX triplanar `upaxis` ('X'|'Y'|'Z' or 0..2) -> 0..2."""
    if val is None:
        return 1
    if isinstance(val, str):
        s = val.strip().upper()
        if s == "X":
            return 0
        if s == "Z":
            return 2
        return 1
    return max(0, min(2, int(_to_float(val, 1.0))))


def _worley_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, jitter: float = 1.0, solid: bool = False) -> np.ndarray:
    """Deterministic Worley (cellular) distance or flat Solid cell value in [0, 1]."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = x - ix
    fy = y - iy
    fz = z - iz

    def _cell_pt(px, py, pz, ch):
        n = (px * 73856093) ^ (py * 19349663) ^ (pz * 83492791) ^ (ch * 1597334677)
        n = (n ^ (n >> 13)) * 1274126177
        return 0.5 + jitter * (((n & 0xFFFF).astype(np.float32) / 65535.0) - 0.5)

    min_d2 = np.full_like(x, 10.0, dtype=np.float32)
    best_x = ix.copy()
    best_y = iy.copy()
    best_z = iz.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cx = dx + _cell_pt(ix + dx, iy + dy, iz + dz, 1) - fx
                cy = dy + _cell_pt(ix + dx, iy + dy, iz + dz, 2) - fy
                cz = dz + _cell_pt(ix + dx, iy + dy, iz + dz, 3) - fz
                d2 = cx * cx + cy * cy + cz * cz
                if solid:
                    better = d2 < min_d2
                    best_x = np.where(better, ix + dx, best_x)
                    best_y = np.where(better, iy + dy, best_y)
                    best_z = np.where(better, iz + dz, best_z)
                min_d2 = np.minimum(min_d2, d2)
    if solid:
        n = (best_x * 73856093) ^ (best_y * 19349663) ^ (best_z * 83492791) ^ (19 * 2654435761)
        n = (n ^ (n >> 13)) * 1274126177
        return ((n >> 8) & 0xFFFF).astype(np.float32) / 65535.0
    return np.clip(np.sqrt(min_d2), 0.0, 1.0)


def _cell_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 0) -> np.ndarray:
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    n = (n ^ (n >> 13)) * 1274126177
    return ((n >> 8) & 0xFFFF).astype(np.float32) / 65535.0


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    h = np.zeros_like(maxc)
    mask = delta > 1e-6
    rm = mask & (maxc == r)
    gm = mask & (maxc == g) & (~rm)
    bm = mask & (~rm) & (~gm)
    h[rm] = (((g[rm] - b[rm]) / delta[rm]) % 6.0) / 6.0
    h[gm] = (((b[gm] - r[gm]) / delta[gm]) + 2.0) / 6.0
    h[bm] = (((r[bm] - g[bm]) / delta[bm]) + 4.0) / 6.0
    s = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)
    return np.stack([h % 1.0, s, maxc], axis=-1).astype(np.float32)


def _hsv_to_rgb_np(hsv: np.ndarray) -> np.ndarray:
    h = (hsv[..., 0] % 1.0) * 6.0
    s = np.clip(hsv[..., 1], 0.0, 1.0)
    v = hsv[..., 2]
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v], v)
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p], v)
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q], v)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _blackbody_rgb(temp_k: float) -> Tuple[float, float, float]:
    """Tanner Helland approximation of Planckian locus RGB in [0, 1]."""
    t = max(1000.0, min(40000.0, float(temp_k))) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661) / 255.0))
        b = 0.0 if t <= 19.0 else max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, (329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0))
        g = max(0.0, min(1.0, (288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0))
        b = 1.0
    return (r, g, b)


def _is_pure_image_swizzle_chain(shader_in: Optional[UsdShade.Input], visited: Optional[Set[str]] = None) -> bool:
    """
    Returns True if `shader_in` is a pure Image -> Separate/Extract/Convert/Place2D/NormalMap/Remap/scalar-Power
    (or Quixel `*Encoding*` `ifgreater`) chain that MaterialCompiler + GPU shaders evaluate natively at full res.
    """
    if not shader_in or not shader_in.HasConnectedSource():
        return False
    if visited is None:
        visited = set()
    conns = shader_in.GetConnectedSources()
    if not conns or not conns[0]:
        return False
    src_prim = conns[0][0].source.GetPrim()
    pstr = src_prim.GetPath().pathString
    if pstr in visited:
        return False
    branch_visited = visited | {pstr}
    if src_prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(src_prim)
        return any(_is_pure_image_swizzle_chain(o, branch_visited) for o in ng.GetOutputs())
    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""
    if _matches_op(iid, "image") or "usduvtexture" in iid or "usd_uv_texture" in iid:
        return True
    if any(_matches_op(iid, op) for op in ("separate", "extract", "convert", "place2d", "usdtransform2d", "normalmap")):
        in_p = sh.GetInput("in") or sh.GetInput("texcoord") or sh.GetInput("st")
        if not in_p:
            return False
        in_name = in_p.GetFullName()
        for extra in sh.GetInputs():
            if extra.GetFullName() != in_name and extra.HasConnectedSource():
                return False
        return _is_pure_image_swizzle_chain(in_p, branch_visited)
    if _matches_op(iid, "remap"):
        in_p = sh.GetInput("in")
        for pnm in ("inlow", "inhigh", "outlow", "outhigh"):
            extra = sh.GetInput(pnm)
            if extra and extra.HasConnectedSource():
                return False
        return bool(in_p and _is_pure_image_swizzle_chain(in_p, branch_visited))
    if _matches_op(iid, "power"):
        in_p = sh.GetInput("in1") or sh.GetInput("in")
        in2_p = sh.GetInput("in2")
        if in2_p and in2_p.HasConnectedSource():
            return False
        return bool(in_p and _is_pure_image_swizzle_chain(in_p, branch_visited))
    if _matches_op(iid, "ifgreater") and "encoding" in src_prim.GetName().lower():
        v1_p = sh.GetInput("value1")
        v2_p = sh.GetInput("value2")
        if v2_p and v2_p.HasConnectedSource():
            return False
        if not v1_p or not _is_pure_image_swizzle_chain(v1_p, branch_visited):
            return False

        def _is_scalar_encoding_branch(sub_in: Optional[UsdShade.Input], bvis: Set[str]) -> bool:
            if not sub_in or not sub_in.HasConnectedSource():
                return True
            if _is_pure_image_swizzle_chain(sub_in, bvis):
                return True
            bconns = sub_in.GetConnectedSources()
            if not bconns or not bconns[0]:
                return False
            bp = bconns[0][0].source.GetPrim()
            bp_str = bp.GetPath().pathString
            if bp_str in bvis:
                return False
            next_vis = bvis | {bp_str}
            if bp.IsA(UsdShade.NodeGraph):
                ng = UsdShade.NodeGraph(bp)
                return any(_is_scalar_encoding_branch(o, next_vis) for o in ng.GetOutputs())
            bsh = UsdShade.Shader(bp)
            biid = str((bsh.GetIdAttr().Get() if bsh.GetIdAttr() else "") or "").lower()
            if any(_matches_op(biid, op) for op in ("subtract", "multiply", "power")):
                b_in1 = bsh.GetInput("in1") or bsh.GetInput("in")
                b_in2 = bsh.GetInput("in2")
                if b_in2 and b_in2.HasConnectedSource():
                    return False
                return bool(b_in1 and _is_scalar_encoding_branch(b_in1, next_vis))
            return False

        return _is_scalar_encoding_branch(sh.GetInput("in1"), branch_visited) and _is_scalar_encoding_branch(
            sh.GetInput("in2"), branch_visited
        )
    return False


def _load_image_grid(path: str, size: int, want_rgba: bool = False) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path):
        return None
    try:
        mode = "RGBA" if want_rgba else "RGB"
        img = Image.open(path).convert(mode).resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0
    except Exception:
        return None


def _sample_image_uv(img_grid: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinearly samples `img_grid` (H, W, 3) at wrapped UV coordinates `u, v`."""
    h, w, _ = img_grid.shape
    uu = np.mod(u, 1.0) * (w - 1)
    vv = np.mod(v, 1.0) * (h - 1)
    x0 = np.floor(uu).astype(np.int32)
    y0 = np.floor(vv).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (uu - x0)[..., None]
    fy = (vv - y0)[..., None]
    c00 = img_grid[y0, x0]
    c10 = img_grid[y0, x1]
    c01 = img_grid[y1, x0]
    c11 = img_grid[y1, x1]
    return ((c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy).astype(np.float32)


def _resolve_asset_grid(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any,
    size: int,
    want_rgba: bool = False,
) -> Optional[np.ndarray]:
    if not inp:
        return None
    fv = _read_attr_val(inp, tc)
    raw = fv.resolvedPath or fv.path if isinstance(fv, Sdf.AssetPath) else str(fv or "")
    if not raw:
        return None
    if resolver is not None:
        try:
            full_p, _ = resolver.resolve_udim_tiles(stage, raw, attr=inp.GetAttr(), tc=tc)
            grid = _load_image_grid(full_p or raw, size, want_rgba=want_rgba)
            if grid is not None:
                return grid
        except Exception:
            pass
    return _load_image_grid(raw, size, want_rgba=want_rgba)


def _eval_uv(
    uv_inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    u: np.ndarray,
    v: np.ndarray,
    visited: Optional[Set[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates upstream Place2D or UsdTransform2d nodes connected to a `texcoord` / `st` input."""
    if not uv_inp or not uv_inp.HasConnectedSource():
        return u, v
    if visited is None:
        visited = set()
    conns = uv_inp.GetConnectedSources()
    if not conns or not conns[0]:
        return u, v
    src_prim = conns[0][0].source.GetPrim()
    pstr = src_prim.GetPath().pathString
    if pstr in visited:
        return u, v
    visited = set(visited) | {pstr}
    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""

    if "place2d" in iid or "usdtransform2d" in iid:
        sub_uv = sh.GetInput("texcoord") or sh.GetInput("in")
        uu, vv = _eval_uv(sub_uv, tc, u, v, visited)
        scale = _to_vec2(_read_attr_val(sh.GetInput("scale"), tc), (1.0, 1.0))
        offset = _to_vec2(
            _read_attr_val(sh.GetInput("offset") or sh.GetInput("translation"), tc),
            (0.0, 0.0),
        )
        rot_deg = _to_float(_read_attr_val(sh.GetInput("rotate") or sh.GetInput("rotation"), tc), 0.0)
        pivot = _to_vec2(_read_attr_val(sh.GetInput("pivot"), tc), (0.0, 0.0))
        rad = math.radians(rot_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        du = (uu - pivot[0]) * (scale[0] if abs(scale[0]) > 1e-6 else 1.0)
        dv = (vv - pivot[1]) * (scale[1] if abs(scale[1]) > 1e-6 else 1.0)
        ru = du * ca - dv * sa + pivot[0] + offset[0]
        rv = du * sa + dv * ca + pivot[1] + offset[1]
        return ru.astype(np.float32), rv.astype(np.float32)

    return u, v


def evaluate_3d_noise_points(
    sh: UsdShade.Shader,
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    min_abs_freq: float = 0.0,
    clamp_nonneg: bool = False,
) -> np.ndarray:
    """Evaluates MaterialX 3D procedural noise nodes (unified/noise3d/fractal3d/worley/cellnoise) on 3D coords."""
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""
    freq = eval_input_vec3(sh.GetInput("freq"), tc, stage, resolver, (1.0, 1.0, 1.0))
    offset = eval_input_vec3(sh.GetInput("offset"), tc, stage, resolver, (0.0, 0.0, 0.0))
    fx = max(min_abs_freq, abs(freq[0])) if min_abs_freq > 0.0 else freq[0]
    fy = max(min_abs_freq, abs(freq[1])) if min_abs_freq > 0.0 else freq[1]
    fz = max(min_abs_freq, abs(freq[2])) if min_abs_freq > 0.0 else freq[2]
    px = np.asarray(x, dtype=np.float32) * fx + offset[0]
    py = np.asarray(y, dtype=np.float32) * fy + offset[1]
    pz = np.asarray(z, dtype=np.float32) * fz + offset[2]

    octaves = max(1, min(8, int(eval_input_float(sh.GetInput("octaves"), tc, stage, resolver, 3.0))))
    lac = max(1.0, eval_input_float(sh.GetInput("lacunarity"), tc, stage, resolver, 2.0))
    dim = max(0.0, min(1.0, eval_input_float(sh.GetInput("diminish"), tc, stage, resolver, 0.5)))
    jitter = max(0.0, min(1.0, eval_input_float(sh.GetInput("jitter"), tc, stage, resolver, 1.0)))
    ntype = _parse_noise_type(_read_attr_val(sh.GetInput("type"), tc))
    worley_solid = _parse_worley_solid(_read_attr_val(sh.GetInput("style"), tc))
    clamp_raw = _read_attr_val(sh.GetInput("clampoutput"), tc)
    do_clamp = True if clamp_raw is None else bool(clamp_raw)

    def _fbm(fn):
        total = np.zeros_like(px, dtype=np.float32)
        amp = 1.0
        energy = 0.0
        f = 1.0
        for o in range(octaves):
            s = fn(px * f, py * f, pz * f, o * 17) * 2.0 - 1.0
            total += amp * s
            energy += amp * amp
            amp *= dim
            f *= lac
        return np.clip(0.5 + 0.5 * (total / math.sqrt(max(1e-6, energy))), 0.0, 1.0)

    if "worley" in iid or ("unifiednoise" in iid and ntype == 2):
        val = _worley_3d(px, py, pz, jitter=jitter, solid=worley_solid)
    elif "cellnoise" in iid or ("unifiednoise" in iid and ntype == 1):
        val = _cell_noise_3d(px, py, pz)
    elif "fractal" in iid or ("unifiednoise" in iid and ntype == 3):
        val = _fbm(_value_noise_3d)
    else:
        val = _value_noise_3d(px, py, pz)

    outmin = eval_input_float(sh.GetInput("outmin"), tc, stage, resolver, 0.0)
    outmax = eval_input_float(sh.GetInput("outmax"), tc, stage, resolver, 1.0)
    amp_v = eval_input_vec3(sh.GetInput("amplitude"), tc, stage, resolver, (1.0, 1.0, 1.0))
    pivot_v = eval_input_float(sh.GetInput("pivot"), tc, stage, resolver, 0.0)
    mapped = outmin + val * (outmax - outmin)

    if "noise3d" in iid and "unified" not in iid and "worley" not in iid and "cell" not in iid:
        res = np.stack([
            pivot_v + (val - 0.5) * 2.0 * amp_v[0] + 0.5,
            pivot_v + (_value_noise_3d(px + 13.7, py + 7.1, pz + 3.3, 1) - 0.5) * 2.0 * amp_v[1] + 0.5,
            pivot_v + (_value_noise_3d(px + 29.1, py + 19.3, pz + 11.7, 2) - 0.5) * 2.0 * amp_v[2] + 0.5,
        ], axis=-1)
    elif abs(pivot_v) > 1e-4 or abs(amp_v[0] - 1.0) > 1e-4 or abs(amp_v[1] - 1.0) > 1e-4 or abs(amp_v[2] - 1.0) > 1e-4:
        res = np.stack([
            pivot_v + (mapped - 0.5) * amp_v[0] + 0.5,
            pivot_v + (mapped - 0.5) * amp_v[1] + 0.5,
            pivot_v + (mapped - 0.5) * amp_v[2] + 0.5,
        ], axis=-1)
    else:
        res = np.stack([mapped, mapped, mapped], axis=-1)

    if do_clamp:
        lo, hi = min(outmin, outmax), max(outmin, outmax)
        res = np.clip(res, lo, hi)
    if clamp_nonneg:
        res = np.maximum(res, 0.0)
    return np.asarray(res, dtype=np.float32)


def _eval_input(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any,
    u: np.ndarray,
    v: np.ndarray,
    default: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    visited: Optional[Set[str]] = None,
) -> np.ndarray:
    h, w = u.shape
    if not inp:
        return np.broadcast_to(np.array(default, dtype=np.float32), (h, w, 3)).copy()

    if not inp.HasConnectedSource():
        val = _read_attr_val(inp, tc)
        if val is None:
            return np.broadcast_to(np.array(default, dtype=np.float32), (h, w, 3)).copy()
        vec = _to_vec3(val, default)
        return np.broadcast_to(np.array(vec, dtype=np.float32), (h, w, 3)).copy()

    if visited is None:
        visited = set()
    conns = inp.GetConnectedSources()
    if not conns or not conns[0]:
        return np.broadcast_to(np.array(default, dtype=np.float32), (h, w, 3)).copy()

    src_prim = conns[0][0].source.GetPrim()
    src_name = str(getattr(conns[0][0], "sourceName", "") or "").lower()
    key = f"{src_prim.GetPath().pathString}:{src_name}"
    if key in visited:
        return np.broadcast_to(np.array(default, dtype=np.float32), (h, w, 3)).copy()
    visited = set(visited) | {key}

    if src_prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(src_prim)
        op = ng.GetOutput(src_name) if src_name else (ng.GetOutputs()[0] if ng.GetOutputs() else None)
        return _eval_input(op, tc, stage, resolver, u, v, default, visited)

    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""

    # 1. Triplanar Projection (blends filex / filey / filez using `blend` across synthetic spherical normals)
    if "triplanarprojection" in iid:
        gx = _resolve_asset_grid(sh.GetInput("filex"), tc, stage, resolver, h)
        gy = _resolve_asset_grid(sh.GetInput("filey"), tc, stage, resolver, h)
        gz = _resolve_asset_grid(sh.GetInput("filez"), tc, stage, resolver, h)
        dcol = np.broadcast_to(
            np.array(_to_vec3(_read_attr_val(sh.GetInput("default"), tc), (0.5, 0.5, 0.5)), dtype=np.float32),
            (h, w, 3),
        ).copy()
        if gx is None and gy is None and gz is None:
            return dcol
        # If only one axis is provided, replicate it across axes as a clean fallback
        valid_any = gy if gy is not None else (gx if gx is not None else gz)
        if gx is None:
            gx = valid_any
        if gy is None:
            gy = valid_any
        if gz is None:
            gz = valid_any
        blend_p = max(0.01, _to_float(_read_attr_val(sh.GetInput("blend"), tc), 1.0))
        # Synthetic spherical normal weights over UV for multi-axis triplanar blending
        theta = u * (2.0 * np.pi)
        phi = v * np.pi
        wx = np.abs(np.sin(phi) * np.cos(theta)) ** (1.0 / blend_p)
        wy = np.abs(np.cos(phi)) ** (1.0 / blend_p)
        wz = np.abs(np.sin(phi) * np.sin(theta)) ** (1.0 / blend_p)
        wsum = np.maximum(wx + wy + wz, 1e-6)
        wx = (wx / wsum)[..., None]
        wy = (wy / wsum)[..., None]
        wz = (wz / wsum)[..., None]
        return (gx * wx + gy * wy + gz * wz).astype(np.float32)

    # 2. Image / TiledImage / UsdUVTexture
    if "tiledimage" in iid or _matches_op(iid, "image") or "usduvtexture" in iid or "usd_uv_texture" in iid:
        uu, vv = _eval_uv(sh.GetInput("texcoord") or sh.GetInput("st"), tc, u, v, visited)
        if "tiledimage" in iid:
            tile = _to_vec2(_read_attr_val(sh.GetInput("uvtiling"), tc), (1.0, 1.0))
            off = _to_vec2(_read_attr_val(sh.GetInput("uvoffset"), tc), (0.0, 0.0))
            uu = uu * tile[0] + off[0]
            vv = vv * tile[1] + off[1]
        want_a = src_name in ("a", "w", "outa", "outw")
        grid = _resolve_asset_grid(sh.GetInput("file"), tc, stage, resolver, h, want_rgba=want_a)
        if grid is not None:
            sampled = _sample_image_uv(grid, uu, vv)
            if want_a and sampled.shape[-1] >= 4:
                return np.repeat(sampled[..., 3:4], 3, axis=-1)
            if "usduvtexture" in iid or "usd_uv_texture" in iid:
                sc = np.array(_to_vec3(_read_attr_val(sh.GetInput("scale"), tc), (1.0, 1.0, 1.0)), dtype=np.float32)
                bs = np.array(_to_vec3(_read_attr_val(sh.GetInput("bias"), tc), (0.0, 0.0, 0.0)), dtype=np.float32)
                sampled = sampled[..., :3] * sc + bs
                if src_name in ("r", "x"):
                    return np.repeat(sampled[..., 0:1], 3, axis=-1)
                if src_name in ("g", "y"):
                    return np.repeat(sampled[..., 1:2], 3, axis=-1)
                if src_name in ("b", "z"):
                    return np.repeat(sampled[..., 2:3], 3, axis=-1)
            return sampled[..., :3]
        dcol = _to_vec3(_read_attr_val(sh.GetInput("default") or sh.GetInput("fallback"), tc), (0.5, 0.5, 0.5))
        return np.broadcast_to(np.array(dcol, dtype=np.float32), (h, w, 3)).copy()

    # 3. 3D & 2D Procedural Noises
    if any(k in iid for k in ("unifiednoise3d", "noise3d", "fractal3d", "worleynoise3d", "cellnoise3d")):
        sx = u * 4.0
        sy = v * 4.0
        sz = (np.sin(u * np.pi * 2.0) * 0.5 + 0.5) * 2.0
        return evaluate_3d_noise_points(
            sh, tc, stage, resolver, sx, sy, sz, min_abs_freq=0.05, clamp_nonneg=True
        )

    if any(k in iid for k in ("noise2d", "unifiednoise2d", "fractal2d", "worleynoise2d", "cellnoise2d")):
        uu, vv = _eval_uv(sh.GetInput("texcoord"), tc, u, v, visited)
        freq = _to_vec3(_read_attr_val(sh.GetInput("freq"), tc), (4.0, 4.0, 1.0))
        px = uu * max(0.5, abs(freq[0])) * 4.0
        py = vv * max(0.5, abs(freq[1])) * 4.0
        pz = np.zeros_like(px)
        jitter = max(0.0, min(1.0, _to_float(_read_attr_val(sh.GetInput("jitter"), tc), 1.0)))
        if "worley" in iid:
            val = _worley_3d(px, py, pz, jitter=jitter)
        elif "cellnoise" in iid:
            val = _cell_noise_3d(px, py, pz)
        elif "fractal" in iid:
            val = (
                0.57 * _value_noise_3d(px, py, pz, 0)
                + 0.29 * _value_noise_3d(px * 2.0, py * 2.0, pz, 1)
                + 0.14 * _value_noise_3d(px * 4.0, py * 4.0, pz, 2)
            )
        else:
            val = _value_noise_3d(px, py, pz)
        return np.stack([val, val, val], axis=-1)

    # 4. Checkerboard, Ramps & Splits
    if "checkerboard" in iid:
        uu, vv = _eval_uv(sh.GetInput("texcoord"), tc, u, v, visited)
        c1 = _eval_input(sh.GetInput("color1"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        c2 = _eval_input(sh.GetInput("color2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        rep = eval_input_vec2(sh.GetInput("uvtiling"), tc, stage, resolver, (1.0, 1.0))
        off = eval_input_vec2(sh.GetInput("uvoffset"), tc, stage, resolver, (0.0, 0.0))
        cx = np.floor(uu * max(1.0, abs(rep[0])) + off[0]).astype(np.int64)
        cy = np.floor(vv * max(1.0, abs(rep[1])) + off[1]).astype(np.int64)
        mask = ((cx + cy) % 2 == 0)[..., None]
        return np.where(mask, c1, c2)

    if "ramp4" in iid:
        uu, vv = _eval_uv(sh.GetInput("texcoord"), tc, u, v, visited)
        vtl = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuetl"), tc), (0.0, 0.0, 0.0)), dtype=np.float32)
        vtr = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuetr"), tc), (1.0, 0.0, 0.0)), dtype=np.float32)
        vbl = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuebl"), tc), (0.0, 1.0, 0.0)), dtype=np.float32)
        vbr = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuebr"), tc), (1.0, 1.0, 1.0)), dtype=np.float32)
        tx = np.clip(uu, 0.0, 1.0)[..., None]
        ty = np.clip(vv, 0.0, 1.0)[..., None]
        top = vtl * (1.0 - tx) + vtr * tx
        bot = vbl * (1.0 - tx) + vbr * tx
        return bot * (1.0 - ty) + top * ty

    if "ramplr" in iid or "ramptb" in iid:
        uu, vv = _eval_uv(sh.GetInput("texcoord"), tc, u, v, visited)
        if "ramplr" in iid:
            vl = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuel"), tc), (0.0, 0.0, 0.0)), dtype=np.float32)
            vr = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuer"), tc), (1.0, 1.0, 1.0)), dtype=np.float32)
            t = np.clip(uu, 0.0, 1.0)[..., None]
            return vl * (1.0 - t) + vr * t
        vt = np.array(_to_vec3(_read_attr_val(sh.GetInput("valuet"), tc), (1.0, 1.0, 1.0)), dtype=np.float32)
        vb = np.array(_to_vec3(_read_attr_val(sh.GetInput("valueb"), tc), (0.0, 0.0, 0.0)), dtype=np.float32)
        t = np.clip(vv, 0.0, 1.0)[..., None]
        return vb * (1.0 - t) + vt * t

    if "splitlr" in iid or "splittb" in iid:
        uu, vv = _eval_uv(sh.GetInput("texcoord"), tc, u, v, visited)
        center = _to_float(_read_attr_val(sh.GetInput("center"), tc), 0.5)
        if "splitlr" in iid:
            vl = _eval_input(sh.GetInput("valuel"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
            vr = _eval_input(sh.GetInput("valuer"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
            return np.where((uu < center)[..., None], vl, vr)
        vt = _eval_input(sh.GetInput("valuet"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        vb = _eval_input(sh.GetInput("valueb"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return np.where((vv < center)[..., None], vb, vt)

    # 5. Constant & Blackbody
    if "constant" in iid:
        cv = _to_vec3(_read_attr_val(sh.GetInput("value"), tc), (1.0, 1.0, 1.0))
        return np.broadcast_to(np.array(cv, dtype=np.float32), (h, w, 3)).copy()
    if "blackbody" in iid:
        temp = eval_input_float(sh.GetInput("temperature"), tc, stage, resolver, 5000.0)
        rgb = _blackbody_rgb(temp)
        return np.broadcast_to(np.array(rgb, dtype=np.float32), (h, w, 3)).copy()

    # 6. Channel & Convert Nodes
    if "separate" in iid:
        ch = 0
        if src_name in ("outy", "outg", "y", "g"):
            ch = 1
        elif src_name in ("outz", "outb", "z", "b"):
            ch = 2
        elif src_name in ("outa", "outw", "a", "w"):
            ch = 3
        in_p = sh.GetInput("in")
        if ch == 3 and in_p and in_p.HasConnectedSource():
            # Direct RGBA image alpha read for Separate4.outa / outw
            c_in = in_p.GetConnectedSources()
            if c_in and c_in[0]:
                up_prim = c_in[0][0].source.GetPrim()
                if up_prim.IsA(UsdShade.Shader):
                    up_sh = UsdShade.Shader(up_prim)
                    up_iid = str((up_sh.GetIdAttr().Get() if up_sh.GetIdAttr() else "") or "").lower()
                    if "tiledimage" in up_iid or _matches_op(up_iid, "image") or "usduvtexture" in up_iid:
                        rgba = _resolve_asset_grid(up_sh.GetInput("file"), tc, stage, resolver, h, want_rgba=True)
                        if rgba is not None and rgba.shape[-1] >= 4:
                            uu, vv = _eval_uv(up_sh.GetInput("texcoord") or up_sh.GetInput("st"), tc, u, v, visited)
                            sampled_rgba = _sample_image_uv(rgba, uu, vv)
                            return np.repeat(sampled_rgba[..., 3:4], 3, axis=-1)
        a = _eval_input(in_p, tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        ch = min(ch, a.shape[-1] - 1)
        return np.repeat(a[..., ch:ch + 1], 3, axis=-1)

    if "combine" in iid:
        c0 = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)[..., 0]
        c1 = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)[..., 0]
        c2 = _eval_input(sh.GetInput("in3"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)[..., 0]
        return np.stack([c0, c1, c2], axis=-1)

    if "extract" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        idx = max(0, min(2, int(_to_float(_read_attr_val(sh.GetInput("index"), tc), 0.0))))
        return np.repeat(a[..., idx:idx + 1], 3, axis=-1)

    if "swizzle" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        ch_str = str(_read_attr_val(sh.GetInput("channels"), tc) or "rgb").lower()
        ch_map = {"r": 0, "x": 0, "g": 1, "y": 1, "b": 2, "z": 2}
        out_ch = []
        for i in range(3):
            c = ch_str[i] if i < len(ch_str) else ch_str[-1] if ch_str else "r"
            if c == "0":
                out_ch.append(np.zeros((h, w), dtype=np.float32))
            elif c == "1":
                out_ch.append(np.ones((h, w), dtype=np.float32))
            else:
                out_ch.append(a[..., ch_map.get(c, 0)])
        return np.stack(out_ch, axis=-1)

    if "switch" in iid:
        which = int(_to_float(_read_attr_val(sh.GetInput("which"), tc), 0.0))
        which = max(1, min(10, which + 1))
        return _eval_input(sh.GetInput(f"in{which}"), tc, stage, resolver, u, v, default, visited)

    if "convert" in iid:
        return _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, default, visited)

    # 7. Math Operators
    if _matches_op(iid, "multiply"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return a * b
    if _matches_op(iid, "add"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return a + b
    if _matches_op(iid, "subtract"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return a - b
    if _matches_op(iid, "divide"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        safe_b = np.where(np.abs(b) < 1e-6, np.where(b < 0, -1e-6, 1e-6), b)
        return a / safe_b
    if _matches_op(iid, "power"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return np.power(np.maximum(a, 0.0), np.clip(b, -10.0, 10.0))
    if _matches_op(iid, "clamp"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        lo = _eval_input(sh.GetInput("low"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        hi = _eval_input(sh.GetInput("high"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return np.minimum(np.maximum(a, lo), hi)
    if _matches_op(iid, "absval"):
        return np.abs(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "min"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return np.minimum(a, b)
    if _matches_op(iid, "max"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return np.maximum(a, b)
    if _matches_op(iid, "sin"):
        return np.sin(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "cos"):
        return np.cos(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "tan"):
        return np.tan(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "floor"):
        return np.floor(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "ceil"):
        return np.ceil(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "round"):
        return np.round(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "modulo"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return np.mod(a, np.where(np.abs(b) < 1e-6, 1.0, b))
    if _matches_op(iid, "exp"):
        return np.exp(np.clip(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited), -10.0, 10.0))
    if _matches_op(iid, "ln"):
        return np.log(np.maximum(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited), 1e-6))
    if _matches_op(iid, "sqrt"):
        return np.sqrt(np.maximum(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited), 0.0))
    if _matches_op(iid, "sign"):
        return np.sign(_eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited))
    if _matches_op(iid, "smoothstep"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        lo = _eval_input(sh.GetInput("low"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        hi = _eval_input(sh.GetInput("high"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        t = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    if _matches_op(iid, "dotproduct"):
        a = _eval_input(sh.GetInput("in1"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        b = _eval_input(sh.GetInput("in2"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        d = np.sum(a * b, axis=-1, keepdims=True)
        return np.repeat(d, 3, axis=-1)
    if _matches_op(iid, "magnitude"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        m = np.linalg.norm(a, axis=-1, keepdims=True)
        return np.repeat(m, 3, axis=-1)
    if _matches_op(iid, "normalize"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 1.0), visited)
        m = np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)
        return a / m
    if _matches_op(iid, "mix"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        m = _eval_input(sh.GetInput("mix"), tc, stage, resolver, u, v, (0.5, 0.5, 0.5), visited)
        return bg * (1.0 - m) + fg * m
    if _matches_op(iid, "invert"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        amt = _eval_input(sh.GetInput("amount"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        return amt - a

    # 8. Color Adjustment & Compositing
    if "remap" in iid or _matches_op(iid, "range"):
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        il = _to_float(_read_attr_val(sh.GetInput("inlow"), tc), 0.0)
        ih = _to_float(_read_attr_val(sh.GetInput("inhigh"), tc), 1.0)
        ol = _to_float(_read_attr_val(sh.GetInput("outlow"), tc), 0.0)
        oh = _to_float(_read_attr_val(sh.GetInput("outhigh"), tc), 1.0)
        gamma = max(0.01, _to_float(_read_attr_val(sh.GetInput("gamma"), tc), 1.0))
        denom = ih - il if abs(ih - il) > 1e-6 else 1e-6
        t = (a - il) / denom
        if _matches_op(iid, "range") and abs(gamma - 1.0) > 1e-4:
            t = np.sign(t) * np.power(np.abs(t), 1.0 / gamma)
        res = ol + t * (oh - ol)
        if bool(_read_attr_val(sh.GetInput("doclamp"), tc)):
            res = np.clip(res, min(ol, oh), max(ol, oh))
        return res

    if "colorcorrect" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        sat = _to_float(_read_attr_val(sh.GetInput("saturation"), tc), 1.0)
        con = _to_float(_read_attr_val(sh.GetInput("contrast"), tc), 1.0)
        piv = _to_float(_read_attr_val(sh.GetInput("contrastpivot"), tc), 0.18)
        gain = _to_float(_read_attr_val(sh.GetInput("gain"), tc), 1.0)
        lift = _to_float(_read_attr_val(sh.GetInput("lift"), tc), 0.0)
        gamma = max(0.01, _to_float(_read_attr_val(sh.GetInput("gamma"), tc), 1.0))
        hue = _to_float(_read_attr_val(sh.GetInput("hue"), tc), 0.0)
        if abs(hue) > 1e-5:
            hsv = _rgb_to_hsv_np(np.clip(a, 0.0, 1.0))
            hsv[..., 0] = (hsv[..., 0] + hue) % 1.0
            a = _hsv_to_rgb_np(hsv)
        lum = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])[..., None]
        a = lum + sat * (a - lum)
        a = (a - piv) * con + piv
        a = np.power(np.clip(a * gain + lift, 0.0, 10.0), 1.0 / gamma)
        return np.clip(a, 0.0, 1.0)

    if "hsvadjust" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        adj = _to_vec3(_read_attr_val(sh.GetInput("amount"), tc), (0.0, 1.0, 1.0))
        hsv = _rgb_to_hsv_np(np.clip(a, 0.0, 1.0))
        hsv[..., 0] = (hsv[..., 0] + adj[0]) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * adj[1], 0.0, 1.0)
        hsv[..., 2] = np.clip(hsv[..., 2] * adj[2], 0.0, 10.0)
        return _hsv_to_rgb_np(hsv)

    if "rgbtohsv" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return _rgb_to_hsv_np(np.clip(a, 0.0, 1.0))
    if "hsvtorgb" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        return _hsv_to_rgb_np(a)

    if "contrast" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.5, 0.5, 0.5), visited)
        amt = _to_float(_read_attr_val(sh.GetInput("amount"), tc), 1.0)
        piv = _to_float(_read_attr_val(sh.GetInput("pivot"), tc), 0.5)
        return (a - piv) * amt + piv

    if "saturate" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.5, 0.5, 0.5), visited)
        amt = _to_float(_read_attr_val(sh.GetInput("amount"), tc), 1.0)
        lum = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])[..., None]
        return lum + amt * (a - lum)

    if "luminance" in iid:
        a = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        return np.stack([lum, lum, lum], axis=-1)

    if _matches_op(iid, "overlay"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (0.5, 0.5, 0.5), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (0.5, 0.5, 0.5), visited)
        m = _to_float(_read_attr_val(sh.GetInput("mix"), tc), 1.0)
        res = np.where(bg < 0.5, 2.0 * fg * bg, 1.0 - 2.0 * (1.0 - fg) * (1.0 - bg))
        return bg * (1.0 - m) + res * m

    if _matches_op(iid, "screen"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        m = _to_float(_read_attr_val(sh.GetInput("mix"), tc), 1.0)
        res = 1.0 - (1.0 - fg) * (1.0 - bg)
        return bg * (1.0 - m) + res * m

    if _matches_op(iid, "dodge"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        m = _to_float(_read_attr_val(sh.GetInput("mix"), tc), 1.0)
        res = np.clip(bg / np.maximum(1.0 - fg, 1e-4), 0.0, 1.0)
        return bg * (1.0 - m) + res * m

    if _matches_op(iid, "burn"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (1.0, 1.0, 1.0), visited)
        m = _to_float(_read_attr_val(sh.GetInput("mix"), tc), 1.0)
        res = 1.0 - np.clip((1.0 - bg) / np.maximum(fg, 1e-4), 0.0, 1.0)
        return bg * (1.0 - m) + res * m

    if _matches_op(iid, "over"):
        fg = _eval_input(sh.GetInput("fg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        bg = _eval_input(sh.GetInput("bg"), tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)
        m = _to_float(_read_attr_val(sh.GetInput("mix"), tc), 1.0)
        return bg * (1.0 - m) + fg * m

    # 9. Bump / HeightToNormal / NormalMap
    if "bump" in iid or "heighttonormal" in iid:
        h_inp = sh.GetInput("height") or sh.GetInput("in")
        h_grid = _eval_input(h_inp, tc, stage, resolver, u, v, (0.0, 0.0, 0.0), visited)[..., 0]
        scale = _to_float(_read_attr_val(sh.GetInput("scale"), tc), 1.0) * 4.0
        gx = (np.roll(h_grid, -1, axis=1) - np.roll(h_grid, 1, axis=1)) * scale
        gy = (np.roll(h_grid, -1, axis=0) - np.roll(h_grid, 1, axis=0)) * scale
        nx = -gx
        ny = -gy
        nz = np.ones_like(nx)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        return np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)

    if "normalmap" in iid:
        n_in = _eval_input(sh.GetInput("in"), tc, stage, resolver, u, v, (0.5, 0.5, 1.0), visited)
        scale = _to_float(_read_attr_val(sh.GetInput("scale"), tc), 1.0)
        nx = (n_in[..., 0] * 2.0 - 1.0) * scale
        ny = (n_in[..., 1] * 2.0 - 1.0) * scale
        nz = n_in[..., 2] * 2.0 - 1.0
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        return np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)

    # Generic passthrough for any unknown single-input filter node
    for cand in ("in", "in1", "input", "tex", "image", "value1", "fg"):
        sub = sh.GetInput(cand)
        if sub and sub.HasConnectedSource():
            return _eval_input(sub, tc, stage, resolver, u, v, default, visited)
    return np.broadcast_to(np.array(default, dtype=np.float32), (h, w, 3)).copy()


_ONE_U = np.array([[0.5]], dtype=np.float32)
_ONE_V = np.array([[0.5]], dtype=np.float32)

_SPATIAL_TOKENS = (
    "image", "uvtexture", "tiledimage", "triplanar", "checkerboard",
    "noise", "fractal", "worley", "cellnoise", "ramp", "split", "bump",
    "normalmap", "heighttonormal", "texcoord", "position", "normal",
)


def _is_spatial_subgraph(shader_in: Optional[UsdShade.Input], visited: Optional[Set[str]] = None) -> bool:
    """Returns True if `shader_in` depends on any spatially-varying generator or texture."""
    if not shader_in or not shader_in.HasConnectedSource():
        return False
    if visited is None:
        visited = set()
    conns = shader_in.GetConnectedSources()
    if not conns or not conns[0]:
        return False
    src_prim = conns[0][0].source.GetPrim()
    pstr = src_prim.GetPath().pathString
    if pstr in visited:
        return False
    visited.add(pstr)
    if src_prim.IsA(UsdShade.NodeGraph):
        ng = UsdShade.NodeGraph(src_prim)
        return any(_is_spatial_subgraph(o, visited) for o in ng.GetOutputs())
    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""
    if any(tok in iid for tok in _SPATIAL_TOKENS):
        return True
    for inp in sh.GetInputs():
        if inp.HasConnectedSource() and _is_spatial_subgraph(inp, visited):
            return True
    return False


def eval_input_vec3(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode = Usd.TimeCode.Default(),
    stage: Optional[Usd.Stage] = None,
    resolver: Any = None,
    default: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[float, float, float]:
    """Recursively evaluates a UsdShade.Input (authored literal OR connected MaterialX subgraph) to a vec3."""
    if not inp:
        return default
    if not inp.HasConnectedSource():
        return _to_vec3(_read_attr_val(inp, tc), default)
    try:
        st = stage or (inp.GetPrim().GetStage() if inp.GetPrim() else None)
        arr = _eval_input(inp, tc, st, resolver, _ONE_U, _ONE_V, default)
        if arr is not None and arr.shape == (1, 1, 3):
            v0, v1, v2 = float(arr[0, 0, 0]), float(arr[0, 0, 1]), float(arr[0, 0, 2])
            if math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2):
                return (v0, v1, v2)
    except Exception:
        pass
    return _to_vec3(_read_attr_val(inp, tc), default)


def eval_input_vec2(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode = Usd.TimeCode.Default(),
    stage: Optional[Usd.Stage] = None,
    resolver: Any = None,
    default: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[float, float]:
    if not inp:
        return default
    if not inp.HasConnectedSource():
        return _to_vec2(_read_attr_val(inp, tc), default)
    v3 = eval_input_vec3(inp, tc, stage, resolver, (default[0], default[1], 0.0))
    return (v3[0], v3[1])


def eval_input_float(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode = Usd.TimeCode.Default(),
    stage: Optional[Usd.Stage] = None,
    resolver: Any = None,
    default: float = 0.0,
) -> float:
    if not inp:
        return default
    if not inp.HasConnectedSource():
        return _to_float(_read_attr_val(inp, tc), default)
    v3 = eval_input_vec3(inp, tc, stage, resolver, (default, default, default))
    return v3[0]


def _resolve_asset_path_only(
    inp: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any,
) -> Optional[str]:
    if not inp:
        return None
    fv = _read_attr_val(inp, tc)
    raw = fv.resolvedPath or fv.path if isinstance(fv, Sdf.AssetPath) else str(fv or "")
    if not raw:
        return None
    if resolver is not None:
        try:
            full_p, _ = resolver.resolve_udim_tiles(stage, raw, attr=inp.GetAttr(), tc=tc)
            if full_p and os.path.isfile(full_p):
                return full_p
        except Exception:
            pass
    return raw if os.path.isfile(raw) else None


_PORT_CH_MAP = {
    "outr": 0, "outx": 0, "r": 0, "x": 0,
    "outg": 1, "outy": 1, "g": 1, "y": 1,
    "outb": 2, "outz": 2, "b": 2, "z": 2,
    "outa": 3, "outw": 3, "a": 3, "w": 3,
}


def extract_proc3d_spec(
    shader_in: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any,
    channel_bit: int,
) -> Optional[Dict[str, Any]]:
    """
    If `shader_in` connects directly — OR through downstream scalar/color modifiers
    (`invert`, `remap`, `range`, `clamp`, `multiply`, `add`, `subtract`, `contrast`,
    `convert`, `separate`, `extract`) — to a 3D MaterialX Noise node, TriplanarProjection,
    Checkerboard, Ramp/Split, or Bump(3D Noise), returns a GPU-evaluable `proc3d_spec` dict.
    """
    if not shader_in or not shader_in.HasConnectedSource():
        return None
    conns = shader_in.GetConnectedSources()
    if not conns or not conns[0]:
        return None
    src_prim = conns[0][0].source.GetPrim()
    cur_src_name = str(getattr(conns[0][0], "sourceName", "") or "").lower()
    if not src_prim.IsA(UsdShade.Shader):
        return None
    sh = UsdShade.Shader(src_prim)
    id_attr = sh.GetIdAttr()
    iid = str(id_attr.Get() or "").lower() if id_attr else ""

    # Unwrap downstream affine/clamp/invert/convert/separate/extract modifiers (accumulating scale, bias, swizzle)
    post_scale = [1.0, 1.0, 1.0]
    post_bias = [0.0, 0.0, 0.0]
    post_clamp: Optional[Tuple[float, float]] = None
    selected_ch: int = -1
    visited_walk: Set[str] = set()
    for _ in range(8):
        pstr = src_prim.GetPath().pathString
        if pstr in visited_walk:
            break
        visited_walk.add(pstr)
        if _matches_op(iid, "convert") or _matches_op(iid, "luminance"):
            nxt = sh.GetInput("in")
        elif "separate" in iid:
            if selected_ch < 0:
                selected_ch = _PORT_CH_MAP.get(cur_src_name, 0)
            nxt = sh.GetInput("in")
        elif "extract" in iid:
            if selected_ch < 0:
                selected_ch = max(0, min(3, int(_to_float(_read_attr_val(sh.GetInput("index"), tc), 0.0))))
            nxt = sh.GetInput("in")
        elif _matches_op(iid, "invert"):
            amt = _to_vec3(_read_attr_val(sh.GetInput("amount"), tc), (1.0, 1.0, 1.0))
            for i in range(3):
                post_bias[i] = post_bias[i] + post_scale[i] * amt[i]
                post_scale[i] = -post_scale[i]
            nxt = sh.GetInput("in")
        elif "remap" in iid or _matches_op(iid, "range"):
            il = _to_float(_read_attr_val(sh.GetInput("inlow"), tc), 0.0)
            ih = _to_float(_read_attr_val(sh.GetInput("inhigh"), tc), 1.0)
            ol = _to_float(_read_attr_val(sh.GetInput("outlow"), tc), 0.0)
            oh = _to_float(_read_attr_val(sh.GetInput("outhigh"), tc), 1.0)
            sc = (oh - ol) / (ih - il if abs(ih - il) > 1e-6 else 1e-6)
            bs = ol - il * sc
            for i in range(3):
                post_bias[i] = post_bias[i] + post_scale[i] * bs
                post_scale[i] = post_scale[i] * sc
            if bool(_read_attr_val(sh.GetInput("doclamp"), tc)):
                post_clamp = (min(ol, oh), max(ol, oh))
            nxt = sh.GetInput("in")
        elif _matches_op(iid, "clamp"):
            lo = _to_float(_read_attr_val(sh.GetInput("low"), tc), 0.0)
            hi = _to_float(_read_attr_val(sh.GetInput("high"), tc), 1.0)
            post_clamp = (lo, hi)
            nxt = sh.GetInput("in")
        elif _matches_op(iid, "multiply"):
            i1, i2 = sh.GetInput("in1"), sh.GetInput("in2")
            if i1 and i1.HasConnectedSource() and not (i2 and i2.HasConnectedSource()):
                m = _to_vec3(_read_attr_val(i2, tc), (1.0, 1.0, 1.0))
                for i in range(3):
                    post_scale[i] *= m[i]
                nxt = i1
            elif i2 and i2.HasConnectedSource() and not (i1 and i1.HasConnectedSource()):
                m = _to_vec3(_read_attr_val(i1, tc), (1.0, 1.0, 1.0))
                for i in range(3):
                    post_scale[i] *= m[i]
                nxt = i2
            else:
                break
        elif _matches_op(iid, "add"):
            i1, i2 = sh.GetInput("in1"), sh.GetInput("in2")
            if i1 and i1.HasConnectedSource() and not (i2 and i2.HasConnectedSource()):
                a = _to_vec3(_read_attr_val(i2, tc), (0.0, 0.0, 0.0))
                for i in range(3):
                    post_bias[i] += post_scale[i] * a[i]
                nxt = i1
            elif i2 and i2.HasConnectedSource() and not (i1 and i1.HasConnectedSource()):
                a = _to_vec3(_read_attr_val(i1, tc), (0.0, 0.0, 0.0))
                for i in range(3):
                    post_bias[i] += post_scale[i] * a[i]
                nxt = i2
            else:
                break
        elif _matches_op(iid, "subtract"):
            i1, i2 = sh.GetInput("in1"), sh.GetInput("in2")
            if i1 and i1.HasConnectedSource() and not (i2 and i2.HasConnectedSource()):
                a = _to_vec3(_read_attr_val(i2, tc), (0.0, 0.0, 0.0))
                for i in range(3):
                    post_bias[i] -= post_scale[i] * a[i]
                nxt = i1
            else:
                break
        elif "contrast" in iid:
            amt = _to_float(_read_attr_val(sh.GetInput("amount"), tc), 1.0)
            piv = _to_float(_read_attr_val(sh.GetInput("pivot"), tc), 0.5)
            for i in range(3):
                post_bias[i] += post_scale[i] * (piv * (1.0 - amt))
                post_scale[i] *= amt
            nxt = sh.GetInput("in")
        else:
            break
        if not nxt or not nxt.HasConnectedSource():
            return None
        nconns = nxt.GetConnectedSources()
        if not nconns or not nconns[0]:
            return None
        src_prim = nconns[0][0].source.GetPrim()
        cur_src_name = str(getattr(nconns[0][0], "sourceName", "") or "").lower()
        if not src_prim.IsA(UsdShade.Shader):
            return None
        sh = UsdShade.Shader(src_prim)
        id_attr = sh.GetIdAttr()
        iid = str(id_attr.Get() or "").lower() if id_attr else ""

    bump_scale = 1.0
    if ("bump" in iid or "heighttonormal" in iid) and channel_bit == 8:
        bump_scale = eval_input_float(sh.GetInput("scale"), tc, stage, resolver, 1.0)
        h_inp = sh.GetInput("height") or sh.GetInput("in")
        if not h_inp or not h_inp.HasConnectedSource():
            return None
        h_conns = h_inp.GetConnectedSources()
        if not h_conns or not h_conns[0]:
            return None
        src_prim = h_conns[0][0].source.GetPrim()
        cur_src_name = str(getattr(h_conns[0][0], "sourceName", "") or "").lower()
        if not src_prim.IsA(UsdShade.Shader):
            return None
        sh = UsdShade.Shader(src_prim)
        id_attr = sh.GetIdAttr()
        iid = str(id_attr.Get() or "").lower() if id_attr else ""
        # Also unwrap Separate/Extract/Convert immediately upstream of Bump height!
        for _ in range(4):
            if _matches_op(iid, "convert"):
                unxt = sh.GetInput("in")
            elif "separate" in iid:
                if selected_ch < 0:
                    selected_ch = _PORT_CH_MAP.get(cur_src_name, 0)
                unxt = sh.GetInput("in")
            elif "extract" in iid:
                if selected_ch < 0:
                    selected_ch = max(0, min(3, int(_to_float(_read_attr_val(sh.GetInput("index"), tc), 0.0))))
                unxt = sh.GetInput("in")
            else:
                break
            if not unxt or not unxt.HasConnectedSource():
                return None
            uconns = unxt.GetConnectedSources()
            if not uconns or not uconns[0]:
                return None
            src_prim = uconns[0][0].source.GetPrim()
            cur_src_name = str(getattr(uconns[0][0], "sourceName", "") or "").lower()
            if not src_prim.IsA(UsdShade.Shader):
                return None
            sh = UsdShade.Shader(src_prim)
            id_attr = sh.GetIdAttr()
            iid = str(id_attr.Get() or "").lower() if id_attr else ""

    if "checkerboard" in iid:
        c1_in = sh.GetInput("color1")
        c2_in = sh.GetInput("color2")
        # Use analytic GPU checkerboard whenever color1/color2 are constant or driven by constant/math subgraphs
        if not (_is_spatial_subgraph(c1_in) or _is_spatial_subgraph(c2_in)):
            c1 = eval_input_vec3(c1_in, tc, stage, resolver, (1.0, 1.0, 1.0))
            c2 = eval_input_vec3(c2_in, tc, stage, resolver, (0.0, 0.0, 0.0))
            tiling = eval_input_vec2(sh.GetInput("uvtiling"), tc, stage, resolver, (1.0, 1.0))
            offset = eval_input_vec2(sh.GetInput("uvoffset"), tc, stage, resolver, (0.0, 0.0))
            c1 = (c1[0] * post_scale[0] + post_bias[0], c1[1] * post_scale[1] + post_bias[1], c1[2] * post_scale[2] + post_bias[2])
            c2 = (c2[0] * post_scale[0] + post_bias[0], c2[1] * post_scale[1] + post_bias[1], c2[2] * post_scale[2] + post_bias[2])
            return {
                "mode": 7,
                "channel_mask": int(channel_bit),
                "channel_swizzle": int(selected_ch),
                "freq": (tiling[0], tiling[1], 0.0),
                "offset": (offset[0], offset[1], 0.0),
                "amplitude": c1,
                "pivot": c2[0],
                "outmin": c2[1],
                "outmax": c2[2],
                "octaves": 1,
                "lacunarity": 2.0,
                "diminish": 0.5,
                "jitter": 1.0,
                "clampoutput": post_clamp is not None,
                "worley_solid": False,
                "is_unified": False,
                "blend": 1.0,
                "upaxis": 0,
                "filex": None,
                "filey": None,
                "filez": None,
            }

    if any(k in iid for k in ("ramplr", "ramptb", "splitlr", "splittb")):
        is_tb = ("ramptb" in iid or "splittb" in iid)
        is_split = ("splitlr" in iid or "splittb" in iid)
        in1 = sh.GetInput("valuet") if is_tb else sh.GetInput("valuel")
        in2 = sh.GetInput("valueb") if is_tb else sh.GetInput("valuer")
        if not (_is_spatial_subgraph(in1) or _is_spatial_subgraph(in2)):
            c1 = eval_input_vec3(in1, tc, stage, resolver, (0.0, 0.0, 0.0))
            c2 = eval_input_vec3(in2, tc, stage, resolver, (1.0, 1.0, 1.0))
            center = eval_input_float(sh.GetInput("center"), tc, stage, resolver, 0.5)
            c1 = (c1[0] * post_scale[0] + post_bias[0], c1[1] * post_scale[1] + post_bias[1], c1[2] * post_scale[2] + post_bias[2])
            c2 = (c2[0] * post_scale[0] + post_bias[0], c2[1] * post_scale[1] + post_bias[1], c2[2] * post_scale[2] + post_bias[2])
            sub_mode = (2 if is_split else 0) + (1 if is_tb else 0)
            return {
                "mode": 8,
                "channel_mask": int(channel_bit),
                "channel_swizzle": int(selected_ch),
                "freq": (1.0, 1.0, 1.0),
                "offset": (0.0, 0.0, 0.0),
                "amplitude": c1,
                "pivot": c2[0],
                "outmin": c2[1],
                "outmax": c2[2],
                "octaves": 1,
                "lacunarity": 2.0,
                "diminish": 0.5,
                "jitter": 1.0,
                "clampoutput": post_clamp is not None,
                "worley_solid": False,
                "is_unified": False,
                "blend": center,
                "upaxis": sub_mode,
                "filex": None,
                "filey": None,
                "filez": None,
            }

    if "triplanarprojection" in iid:
        fx = _resolve_asset_path_only(sh.GetInput("filex"), tc, stage, resolver)
        fy = _resolve_asset_path_only(sh.GetInput("filey"), tc, stage, resolver)
        fz = _resolve_asset_path_only(sh.GetInput("filez"), tc, stage, resolver)
        blend_v = max(0.02, eval_input_float(sh.GetInput("blend"), tc, stage, resolver, 1.0))
        upaxis = _parse_upaxis(_read_attr_val(sh.GetInput("upaxis"), tc))
        # Fold scalar invert/remap into outmin/outmax for Triplanar
        omin = post_bias[0]
        omax = post_bias[0] + post_scale[0]
        return {
            "mode": 6,
            "channel_mask": int(channel_bit),
            "channel_swizzle": int(selected_ch),
            "freq": (1.0, 1.0, 1.0),
            "offset": (0.0, 0.0, 0.0),
            "amplitude": (1.0, 1.0, 1.0),
            "pivot": 0.0,
            "outmin": omin,
            "outmax": omax,
            "octaves": 1,
            "lacunarity": 2.0,
            "diminish": 0.5,
            "jitter": 1.0,
            "clampoutput": post_clamp is not None,
            "worley_solid": False,
            "is_unified": False,
            "blend": blend_v,
            "upaxis": upaxis,
            "filex": fx,
            "filey": fy,
            "filez": fz,
        }

    if any(k in iid for k in ("unifiednoise3d", "noise3d", "fractal3d", "worleynoise3d", "cellnoise3d")):
        is_unified = "unifiednoise" in iid
        ntype = _parse_noise_type(_read_attr_val(sh.GetInput("type"), tc))
        if "worley" in iid or (is_unified and ntype == 2):
            mode = 3
        elif "cellnoise" in iid or (is_unified and ntype == 1):
            mode = 2
        elif "fractal" in iid or (is_unified and ntype == 3):
            mode = 4
        elif "noise3d" in iid and not is_unified:
            mode = 5
        else:
            mode = 1

        default_freq = (1.0, 1.0, 1.0)
        freq = eval_input_vec3(sh.GetInput("freq"), tc, stage, resolver, default_freq)
        offset = eval_input_vec3(sh.GetInput("offset"), tc, stage, resolver, (0.0, 0.0, 0.0))
        amp = eval_input_vec3(sh.GetInput("amplitude"), tc, stage, resolver, (1.0, 1.0, 1.0))
        pivot = eval_input_float(sh.GetInput("pivot"), tc, stage, resolver, 0.0)
        outmin = eval_input_float(sh.GetInput("outmin"), tc, stage, resolver, 0.0)
        outmax = eval_input_float(sh.GetInput("outmax"), tc, stage, resolver, 1.0)
        octaves = max(1, min(8, int(eval_input_float(sh.GetInput("octaves"), tc, stage, resolver, 3.0))))
        lac = max(1.0, eval_input_float(sh.GetInput("lacunarity"), tc, stage, resolver, 2.0))
        dim = max(0.0, min(1.0, eval_input_float(sh.GetInput("diminish"), tc, stage, resolver, 0.5)))
        jitter = max(0.0, min(1.0, eval_input_float(sh.GetInput("jitter"), tc, stage, resolver, 1.0)))
        clamp_raw = _read_attr_val(sh.GetInput("clampoutput"), tc)
        do_clamp = (True if clamp_raw is None else bool(clamp_raw)) if is_unified else False
        worley_solid = _parse_worley_solid(_read_attr_val(sh.GetInput("style"), tc))

        # Apply folded downstream modifiers (invert, remap, multiply, add, contrast, clamp)
        amp = (amp[0] * post_scale[0], amp[1] * post_scale[1], amp[2] * post_scale[2])
        pivot = pivot * post_scale[0] + post_bias[0]
        if post_clamp is not None:
            outmin, outmax = post_clamp
            do_clamp = True

        return {
            "mode": mode,
            "channel_mask": int(channel_bit),
            "channel_swizzle": int(selected_ch),
            "freq": freq,
            "offset": offset,
            "amplitude": amp,
            "pivot": pivot,
            "outmin": outmin,
            "outmax": outmax,
            "octaves": octaves,
            "lacunarity": lac,
            "diminish": dim,
            "jitter": jitter,
            "clampoutput": do_clamp,
            "worley_solid": worley_solid,
            "is_unified": is_unified,
            "blend": bump_scale if channel_bit == 8 else 1.0,
            "upaxis": 1,
            "filex": None,
            "filey": None,
            "filez": None,
        }

    return None


def evaluate_procedural_to_array(
    shader_in: Optional[UsdShade.Input],
    tc: Usd.TimeCode = Usd.TimeCode.Default(),
    stage: Optional[Usd.Stage] = None,
    resolver: Any = None,
    size: int = _TEX_SIZE,
) -> Optional[np.ndarray]:
    """Evaluates a MaterialX/UsdShade subgraph into a float32 RGB array of shape (size, size, 3) in [0, 1]."""
    if not shader_in or not shader_in.HasConnectedSource():
        return None
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(lin, lin)
    arr = _eval_input(shader_in, tc, stage, resolver, u, v, (0.5, 0.5, 0.5))
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def evaluate_procedural_to_texture(
    shader_in: Optional[UsdShade.Input],
    tc: Usd.TimeCode,
    stage: Optional[Usd.Stage],
    resolver: Any = None,
) -> Optional[str]:
    """
    If `shader_in` is driven by a MaterialX procedural / 3D / triplanar / math chain,
    evaluates and bakes it to a cached tileable PNG file and returns its path.
    """
    if not _subgraph_has_generator(shader_in):
        return None
    try:
        sig = _hash_subgraph(shader_in, tc)
        digest = hashlib.sha1(sig.encode("utf-8", errors="ignore")).hexdigest()[:16]
        if digest in _MEM_CACHE:
            p = _MEM_CACHE[digest]
            if p and os.path.isfile(p):
                return p

        os.makedirs(_CACHE_DIR, exist_ok=True)
        out_path = os.path.join(_CACHE_DIR, f"proc_{digest}.png")
        if os.path.isfile(out_path):
            _MEM_CACHE[digest] = out_path
            return out_path

        arr = evaluate_procedural_to_array(shader_in, tc, stage, resolver, size=_TEX_SIZE)
        if arr is None:
            return None
        img_u8 = (arr * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(img_u8, mode="RGB").save(out_path)
        _MEM_CACHE[digest] = out_path
        return out_path
    except Exception:
        return None
