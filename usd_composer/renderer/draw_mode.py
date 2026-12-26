"""OpenUSD GeomModelAPI Draw Mode evaluation and geometry generation (bounds, origin, cards)."""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from pxr import Gf, Usd, UsdGeom

from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.math_culling import compute_normal_matrix


_DRAW_MODE_NON_DEFAULT = {"bounds", "origin", "cards"}


@dataclass
class RenderDrawModeWireBatch:
    """Wireframe/line representation for GeomModelAPI draw modes ('bounds' and 'origin')."""

    prim_path: str
    mode: str  # "bounds" | "origin"
    transform_matrix: np.ndarray
    segments: List[Tuple[np.ndarray, Tuple[float, float, float]]]  # (Nx3 float32 GL_LINES, rgb)
    local_bbox_min: Gf.Vec3d
    local_bbox_max: Gf.Vec3d
    world_bbox_min: Gf.Vec3d
    world_bbox_max: Gf.Vec3d
    purpose: str = "default"


def resolve_prim_draw_mode(prim: Usd.Prim, tc: Usd.TimeCode) -> Optional[str]:
    """
    Resolves the effective GeomModelAPI draw mode on `prim` ('bounds', 'origin', 'cards')
    or returns None if full geometry should be traversed.

    Supports both standard OpenUSD `ComputeModelDrawMode()` (for model kinds) and explicit
    `model:applyDrawMode = True` authored directly on non-model prims (e.g. Xforms or Gprims).
    """
    if not prim or not prim.IsValid() or prim.IsPseudoRoot():
        return None

    has_geom_model = prim.HasAPI(UsdGeom.ModelAPI) or prim.HasAttribute("model:applyDrawMode")
    if has_geom_model:
        gm = UsdGeom.ModelAPI(prim)
        apply_attr = gm.GetModelApplyDrawModeAttr()
        if apply_attr and apply_attr.HasAuthoredValue():
            if not bool(apply_attr.Get(tc)):
                return None
            # Honor OpenUSD hierarchy computation first
            computed = str(gm.ComputeModelDrawMode() or "")
            if computed in _DRAW_MODE_NON_DEFAULT:
                return computed
            # Direct explicit applyDrawMode=True on prim without Model kind:
            dm_attr = gm.GetModelDrawModeAttr()
            dm_tok = str(dm_attr.Get(tc) or "") if dm_attr else ""
            if dm_tok in _DRAW_MODE_NON_DEFAULT:
                return dm_tok
            if dm_tok == "inherited":
                cur = prim.GetParent()
                while cur and cur.IsValid() and not cur.IsPseudoRoot():
                    p_dm_attr = UsdGeom.ModelAPI(cur).GetModelDrawModeAttr()
                    if p_dm_attr and p_dm_attr.HasAuthoredValue():
                        p_tok = str(p_dm_attr.Get(tc) or "")
                        if p_tok in _DRAW_MODE_NON_DEFAULT:
                            return p_tok
                        if p_tok == "default":
                            return None
                    cur = cur.GetParent()
            return None

    if Usd.ModelAPI(prim).IsModel():
        computed = str(UsdGeom.ModelAPI(prim).ComputeModelDrawMode() or "")
        if computed in _DRAW_MODE_NON_DEFAULT:
            return computed

    return None


def _get_draw_mode_color(prim: Usd.Prim, tc: Usd.TimeCode) -> Tuple[float, float, float]:
    gm = UsdGeom.ModelAPI(prim)
    col_attr = gm.GetModelDrawModeColorAttr()
    col = col_attr.Get(tc) if col_attr else None
    if col is not None:
        return (
            float(max(0.0, min(1.0, col[0]))),
            float(max(0.0, min(1.0, col[1]))),
            float(max(0.0, min(1.0, col[2]))),
        )
    return (0.18, 0.18, 0.18)


def _make_box_wire_lines(bmin: Gf.Vec3d, bmax: Gf.Vec3d) -> np.ndarray:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    pts = [
        # Bottom face
        [x0, y0, z0], [x1, y0, z0],
        [x1, y0, z0], [x1, y0, z1],
        [x1, y0, z1], [x0, y0, z1],
        [x0, y0, z1], [x0, y0, z0],
        # Top face
        [x0, y1, z0], [x1, y1, z0],
        [x1, y1, z0], [x1, y1, z1],
        [x1, y1, z1], [x0, y1, z1],
        [x0, y1, z1], [x0, y1, z0],
        # Vertical pillars
        [x0, y0, z0], [x0, y1, z0],
        [x1, y0, z0], [x1, y1, z0],
        [x1, y0, z1], [x1, y1, z1],
        [x0, y0, z1], [x0, y1, z1],
    ]
    return np.array(pts, dtype=np.float32)


def build_bounds_wire_batch(
    prim: Usd.Prim,
    tc: Usd.TimeCode,
    bmin: Gf.Vec3d,
    bmax: Gf.Vec3d,
    transform_matrix: np.ndarray,
    prim_purpose: str,
    compute_world_aabb_fn: Callable[[Gf.Vec3d, Gf.Vec3d, np.ndarray], Tuple[Gf.Vec3d, Gf.Vec3d]],
) -> RenderDrawModeWireBatch:
    color = _get_draw_mode_color(prim, tc)
    lines = _make_box_wire_lines(bmin, bmax)
    wmin, wmax = compute_world_aabb_fn(bmin, bmax, transform_matrix)
    return RenderDrawModeWireBatch(
        prim_path=prim.GetPath().pathString,
        mode="bounds",
        transform_matrix=transform_matrix,
        segments=[(lines, color)],
        local_bbox_min=bmin,
        local_bbox_max=bmax,
        world_bbox_min=wmin,
        world_bbox_max=wmax,
        purpose=prim_purpose,
    )


def build_origin_wire_batch(
    prim: Usd.Prim,
    tc: Usd.TimeCode,
    bmin: Optional[Gf.Vec3d],
    bmax: Optional[Gf.Vec3d],
    transform_matrix: np.ndarray,
    prim_purpose: str,
    compute_world_aabb_fn: Callable[[Gf.Vec3d, Gf.Vec3d, np.ndarray], Tuple[Gf.Vec3d, Gf.Vec3d]],
) -> RenderDrawModeWireBatch:
    if bmin is not None and bmax is not None:
        ext = max(abs(bmax[0] - bmin[0]), abs(bmax[1] - bmin[1]), abs(bmax[2] - bmin[2]))
        axis_len = max(0.5, 0.55 * float(ext))
        lmin, lmax = bmin, bmax
    else:
        axis_len = 1.0
        lmin = Gf.Vec3d(0.0, 0.0, 0.0)
        lmax = Gf.Vec3d(axis_len, axis_len, axis_len)

    # Expand local bbox to at least cover the drawn origin axes so frustum culling never drops them
    ax_min = Gf.Vec3d(min(float(lmin[0]), 0.0), min(float(lmin[1]), 0.0), min(float(lmin[2]), 0.0))
    ax_max = Gf.Vec3d(max(float(lmax[0]), axis_len), max(float(lmax[1]), axis_len), max(float(lmax[2]), axis_len))
    wmin, wmax = compute_world_aabb_fn(ax_min, ax_max, transform_matrix)

    x_seg = np.array([[0.0, 0.0, 0.0], [axis_len, 0.0, 0.0]], dtype=np.float32)
    y_seg = np.array([[0.0, 0.0, 0.0], [0.0, axis_len, 0.0]], dtype=np.float32)
    z_seg = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, axis_len]], dtype=np.float32)
    return RenderDrawModeWireBatch(
        prim_path=prim.GetPath().pathString,
        mode="origin",
        transform_matrix=transform_matrix,
        segments=[
            (x_seg, (0.95, 0.25, 0.25)),
            (y_seg, (0.25, 0.90, 0.30)),
            (z_seg, (0.25, 0.50, 0.98)),
        ],
        local_bbox_min=ax_min,
        local_bbox_max=ax_max,
        world_bbox_min=wmin,
        world_bbox_max=wmax,
        purpose=prim_purpose,
    )


def _make_quad_batch(
    prim_path: str,
    p0: List[float],
    p1: List[float],
    p2: List[float],
    p3: List[float],
    normal: List[float],
    tangent: List[float],
    transform_matrix: np.ndarray,
    bmin: Gf.Vec3d,
    bmax: Gf.Vec3d,
    wmin: Gf.Vec3d,
    wmax: Gf.Vec3d,
    prim_purpose: str,
    draw_mode_color: Tuple[float, float, float],
    tex_path: Optional[str],
    card_tag: str,
) -> RenderPrimBatch:
    verts = np.array([p0, p1, p2, p0, p2, p3], dtype=np.float32)
    norms = np.tile(np.array(normal, dtype=np.float32), (6, 1))
    tans = np.tile(np.array(tangent, dtype=np.float32), (6, 1))
    uvs = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=np.float32,
    )
    cols = np.ones((6, 3), dtype=np.float32)
    wire = np.array([p0, p1, p1, p2, p2, p3, p3, p0], dtype=np.float32)
    has_tex = bool(tex_path and os.path.exists(tex_path))
    m_f32 = np.ascontiguousarray(transform_matrix, dtype=np.float32)
    n_mat = compute_normal_matrix(m_f32)
    return RenderPrimBatch(
        prim_path=prim_path,
        transform_matrix=m_f32,
        world_bbox_min=wmin,
        world_bbox_max=wmax,
        local_bbox_min=bmin,
        local_bbox_max=bmax,
        vertices=verts,
        smooth_normals=norms,
        flat_normals=norms,
        uvs=uvs,
        tangents=tans,
        colors=cols,
        wire_vertices=wire,
        base_color=(1.0, 1.0, 1.0) if has_tex else draw_mode_color,
        roughness=0.85,
        metallic=0.0,
        diffuse_tex_path=tex_path if has_tex else None,
        vertex_count=6,
        face_count=2,
        purpose=prim_purpose,
        diffuse_is_srgb=True,
        diffuse_colorspace=0,
        normal_matrix=n_mat,
        geom_key=f"__card__:{prim_path}:{card_tag}",
        double_sided=True,
        alpha_cutout=has_tex,
    )


def build_cards_batches(
    prim: Usd.Prim,
    tc: Usd.TimeCode,
    bmin: Gf.Vec3d,
    bmax: Gf.Vec3d,
    transform_matrix: np.ndarray,
    prim_purpose: str,
    stage: Usd.Stage,
    resolve_asset_path_fn: Callable[[Optional[Usd.Stage], str], str],
    compute_world_aabb_fn: Callable[[Gf.Vec3d, Gf.Vec3d, np.ndarray], Tuple[Gf.Vec3d, Gf.Vec3d]],
) -> List[RenderPrimBatch]:
    """Builds RenderPrimBatch quad geometry for GeomModelAPI 'cards' draw mode."""
    gm = UsdGeom.ModelAPI(prim)
    color = _get_draw_mode_color(prim, tc)
    cg_attr = gm.GetModelCardGeometryAttr()
    cg_tok = str(cg_attr.Get(tc) or UsdGeom.Tokens.cross) if cg_attr else str(UsdGeom.Tokens.cross)

    getters = {
        "xpos": gm.GetModelCardTextureXPosAttr,
        "xneg": gm.GetModelCardTextureXNegAttr,
        "ypos": gm.GetModelCardTextureYPosAttr,
        "yneg": gm.GetModelCardTextureYNegAttr,
        "zpos": gm.GetModelCardTextureZPosAttr,
        "zneg": gm.GetModelCardTextureZNegAttr,
    }
    textures: Dict[str, Optional[str]] = {}
    for key, getter in getters.items():
        attr = getter()
        raw = ""
        if attr:
            val = attr.Get(tc)
            if val:
                raw = val.resolvedPath if getattr(val, "resolvedPath", "") else str(getattr(val, "path", val) or "")
        if raw:
            resolved = resolve_asset_path_fn(stage, raw)
            textures[key] = resolved if (resolved and os.path.exists(resolved)) else None
        else:
            textures[key] = None

    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    wmin, wmax = compute_world_aabb_fn(bmin, bmax, transform_matrix)
    prim_path = prim.GetPath().pathString
    out: List[RenderPrimBatch] = []

    def _emit(tag: str, p0, p1, p2, p3, normal, tangent, tex: Optional[str]):
        out.append(
            _make_quad_batch(
                prim_path=prim_path,
                p0=p0,
                p1=p1,
                p2=p2,
                p3=p3,
                normal=normal,
                tangent=tangent,
                transform_matrix=transform_matrix,
                bmin=bmin,
                bmax=bmax,
                wmin=wmin,
                wmax=wmax,
                prim_purpose=prim_purpose,
                draw_mode_color=color,
                tex_path=tex,
                card_tag=tag,
            )
        )

    if cg_tok == str(UsdGeom.Tokens.box) or (cg_tok == str(UsdGeom.Tokens.fromTexture) and any(textures.values())):
        emit_all = (cg_tok == str(UsdGeom.Tokens.box))
        if emit_all or textures["xpos"]:
            _emit("box_xpos", [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], [0, 0, -1], textures["xpos"])
        if emit_all or textures["xneg"]:
            _emit("box_xneg", [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], [0, 0, 1], textures["xneg"])
        if emit_all or textures["ypos"]:
            _emit("box_ypos", [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], [1, 0, 0], textures["ypos"])
        if emit_all or textures["yneg"]:
            _emit("box_yneg", [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], [1, 0, 0], textures["yneg"])
        if emit_all or textures["zpos"]:
            _emit("box_zpos", [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], [1, 0, 0], textures["zpos"])
        if emit_all or textures["zneg"]:
            _emit("box_zneg", [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], [-1, 0, 0], textures["zneg"])
        return out

    # Default 'cross' (or 'fromTexture' with no textures assigned): 3 orthogonal center planes
    eps_x = max(1e-4 * abs(x1 - x0), 1e-4)
    if textures["xpos"] and textures["xneg"] and textures["xpos"] != textures["xneg"]:
        _emit("cross_xpos", [cx + eps_x, y0, z1], [cx + eps_x, y0, z0], [cx + eps_x, y1, z0], [cx + eps_x, y1, z1], [1, 0, 0], [0, 0, -1], textures["xpos"])
        _emit("cross_xneg", [cx - eps_x, y0, z0], [cx - eps_x, y0, z1], [cx - eps_x, y1, z1], [cx - eps_x, y1, z0], [-1, 0, 0], [0, 0, 1], textures["xneg"])
    else:
        tex = textures["xpos"] or textures["xneg"]
        _emit("cross_x", [cx, y0, z1], [cx, y0, z0], [cx, y1, z0], [cx, y1, z1], [1, 0, 0], [0, 0, -1], tex)

    eps_y = max(1e-4 * abs(y1 - y0), 1e-4)
    if textures["ypos"] and textures["yneg"] and textures["ypos"] != textures["yneg"]:
        _emit("cross_ypos", [x0, cy + eps_y, z1], [x1, cy + eps_y, z1], [x1, cy + eps_y, z0], [x0, cy + eps_y, z0], [0, 1, 0], [1, 0, 0], textures["ypos"])
        _emit("cross_yneg", [x0, cy - eps_y, z0], [x1, cy - eps_y, z0], [x1, cy - eps_y, z1], [x0, cy - eps_y, z1], [0, -1, 0], [1, 0, 0], textures["yneg"])
    else:
        tex = textures["ypos"] or textures["yneg"]
        _emit("cross_y", [x0, cy, z1], [x1, cy, z1], [x1, cy, z0], [x0, cy, z0], [0, 1, 0], [1, 0, 0], tex)

    eps_z = max(1e-4 * abs(z1 - z0), 1e-4)
    if textures["zpos"] and textures["zneg"] and textures["zpos"] != textures["zneg"]:
        _emit("cross_zpos", [x0, y0, cz + eps_z], [x1, y0, cz + eps_z], [x1, y1, cz + eps_z], [x0, y1, cz + eps_z], [0, 0, 1], [1, 0, 0], textures["zpos"])
        _emit("cross_zneg", [x1, y0, cz - eps_z], [x0, y0, cz - eps_z], [x0, y1, cz - eps_z], [x1, y1, cz - eps_z], [0, 0, -1], [-1, 0, 0], textures["zneg"])
    else:
        tex = textures["zpos"] or textures["zneg"]
        _emit("cross_z", [x0, y0, cz], [x1, y0, cz], [x1, y1, cz], [x0, y1, cz], [0, 0, 1], [1, 0, 0], tex)

    return out
