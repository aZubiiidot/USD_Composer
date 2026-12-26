"""Extractors for UsdGeom.BasisCurves, UsdGeom.NurbsCurves, and UsdGeom.Points."""

from __future__ import annotations
from typing import Optional, Tuple, List
import math
import numpy as np
from pxr import Gf, Usd, UsdGeom

from usd_composer.core.color_manager import ColorManager
from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.math_culling import compute_normal_matrix


def _resolve_colors_and_widths(
    prim: Usd.Prim,
    tc: Usd.TimeCode,
    num_pts: int,
    curve_counts: Optional[List[int]] = None,
    default_width: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve per-point radii (widths * 0.5) and per-point RGB colors (N, 3)."""
    # Widths
    widths_attr = prim.GetAttribute("widths")
    raw_widths = widths_attr.Get(tc) if widths_attr and widths_attr.HasValue() else None
    interp_w = "vertex"
    if widths_attr:
        try:
            interp_w = str(UsdGeom.Primvar(widths_attr).GetInterpolation() or "vertex")
        except Exception:
            interp_w = "vertex"

    if raw_widths is None or len(raw_widths) == 0:
        radii = np.full(num_pts, default_width * 0.5, dtype=np.float32)
    else:
        w_arr = np.asarray(raw_widths, dtype=np.float32).ravel()
        if len(w_arr) == num_pts:
            radii = w_arr * 0.5
        elif len(w_arr) == 1:
            radii = np.full(num_pts, float(w_arr[0]) * 0.5, dtype=np.float32)
        elif curve_counts and len(w_arr) == len(curve_counts):
            radii = np.repeat(w_arr * 0.5, curve_counts).astype(np.float32)
        else:
            radii = np.resize(w_arr, num_pts).astype(np.float32) * 0.5
    radii = np.maximum(radii, 1e-4)

    # displayColor
    gprim = UsdGeom.Gprim(prim)
    dc_attr = gprim.GetDisplayColorAttr()
    raw_dc = dc_attr.Get(tc) if dc_attr and dc_attr.HasValue() else None
    if raw_dc is None or len(raw_dc) == 0:
        colors = np.ones((num_pts, 3), dtype=np.float32)
    else:
        c_arr = np.asarray(raw_dc, dtype=np.float32).reshape(-1, 3)
        if len(c_arr) == num_pts:
            colors = c_arr
        elif len(c_arr) == 1:
            colors = np.broadcast_to(c_arr[0], (num_pts, 3)).copy()
        elif curve_counts and len(c_arr) == len(curve_counts):
            colors = np.repeat(c_arr, curve_counts, axis=0).astype(np.float32)
        else:
            idx = np.arange(num_pts) % len(c_arr)
            colors = c_arr[idx].astype(np.float32)

    return radii, np.ascontiguousarray(colors, dtype=np.float32)


def _eval_cubic_bezier(p0, p1, p2, p3, t: np.ndarray) -> np.ndarray:
    u = 1.0 - t
    b0 = (u ** 3)[:, None]
    b1 = (3.0 * (u ** 2) * t)[:, None]
    b2 = (3.0 * u * (t ** 2))[:, None]
    b3 = (t ** 3)[:, None]
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_cubic_bspline(p0, p1, p2, p3, t: np.ndarray) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    u = 1.0 - t
    b0 = ((u ** 3) / 6.0)[:, None]
    b1 = ((3.0 * t3 - 6.0 * t2 + 4.0) / 6.0)[:, None]
    b2 = ((-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0)[:, None]
    b3 = (t3 / 6.0)[:, None]
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_catmull_rom(p0, p1, p2, p3, t: np.ndarray) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    b0 = (0.5 * (-t + 2.0 * t2 - t3))[:, None]
    b1 = (0.5 * (2.0 - 5.0 * t2 + 3.0 * t3))[:, None]
    b2 = (0.5 * (t + 4.0 * t2 - 3.0 * t3))[:, None]
    b3 = (0.5 * (-t2 + t3))[:, None]
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _subdivide_curve(
    pts: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    curve_type: str,
    basis: str,
    wrap: str,
    steps: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a single curve's control points into a polyline (M, 3), radii (M,), colors (M, 3)."""
    n = len(pts)
    if n < 2:
        return pts, radii, colors

    is_periodic = (wrap == "periodic")
    if curve_type != "cubic" or n < 4:
        if is_periodic and n >= 3:
            return (
                np.vstack([pts, pts[0:1]]),
                np.concatenate([radii, radii[0:1]]),
                np.vstack([colors, colors[0:1]]),
            )
        return pts, radii, colors

    t_vals = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:-1]
    out_pts: List[np.ndarray] = []
    out_rad: List[np.ndarray] = []
    out_col: List[np.ndarray] = []

    if basis == "bezier":
        # Cubic Bezier segments with stride 3
        end_idx = n if is_periodic else n - 3
        i = 0
        while i < end_idx:
            p0 = pts[i % n]
            p1 = pts[(i + 1) % n]
            p2 = pts[(i + 2) % n]
            p3 = pts[(i + 3) % n]
            out_pts.append(_eval_cubic_bezier(p0, p1, p2, p3, t_vals))
            r0, r1 = radii[i % n], radii[(i + 3) % n]
            out_rad.append(r0 * (1.0 - t_vals) + r1 * t_vals)
            c0, c1 = colors[i % n], colors[(i + 3) % n]
            out_col.append((1.0 - t_vals)[:, None] * c0 + t_vals[:, None] * c1)
            i += 3
        last_idx = 0 if is_periodic else min(i, n - 1)
        out_pts.append(pts[last_idx : last_idx + 1])
        out_rad.append(radii[last_idx : last_idx + 1])
        out_col.append(colors[last_idx : last_idx + 1])
    else:
        eval_fn = _eval_catmull_rom if basis == "catmullRom" else _eval_cubic_bspline
        if is_periodic:
            seg_count = n
            for i in range(seg_count):
                p0, p1, p2, p3 = pts[i % n], pts[(i + 1) % n], pts[(i + 2) % n], pts[(i + 3) % n]
                out_pts.append(eval_fn(p0, p1, p2, p3, t_vals))
                r1, r2 = radii[(i + 1) % n], radii[(i + 2) % n]
                out_rad.append(r1 * (1.0 - t_vals) + r2 * t_vals)
                c1, c2 = colors[(i + 1) % n], colors[(i + 2) % n]
                out_col.append((1.0 - t_vals)[:, None] * c1 + t_vals[:, None] * c2)
            # Close loop
            first_pt = eval_fn(pts[0], pts[1 % n], pts[2 % n], pts[3 % n], np.array([0.0], dtype=np.float32))
            out_pts.append(first_pt)
            out_rad.append(radii[1 % n : 1 % n + 1])
            out_col.append(colors[1 % n : 1 % n + 1])
        else:
            # Pinned / nonperiodic: pad ends for Catmull-Rom or B-spline if pinned
            if wrap == "pinned" or basis == "catmullRom":
                ext_pts = np.vstack([pts[0:1], pts, pts[-1:]])
                ext_rad = np.concatenate([radii[0:1], radii, radii[-1:]])
                ext_col = np.vstack([colors[0:1], colors, colors[-1:]])
            else:
                ext_pts, ext_rad, ext_col = pts, radii, colors
            m = len(ext_pts)
            for i in range(m - 3):
                out_pts.append(eval_fn(ext_pts[i], ext_pts[i + 1], ext_pts[i + 2], ext_pts[i + 3], t_vals))
                out_rad.append(ext_rad[i + 1] * (1.0 - t_vals) + ext_rad[i + 2] * t_vals)
                out_col.append((1.0 - t_vals)[:, None] * ext_col[i + 1] + t_vals[:, None] * ext_col[i + 2])
            last_pt = eval_fn(ext_pts[-4], ext_pts[-3], ext_pts[-2], ext_pts[-1], np.array([1.0], dtype=np.float32))
            out_pts.append(last_pt)
            out_rad.append(ext_rad[-2:-1])
            out_col.append(ext_col[-2:-1])

    if not out_pts:
        return pts, radii, colors
    return np.vstack(out_pts), np.concatenate(out_rad), np.vstack(out_col)


def _tessellate_polyline_tube(
    pts: np.ndarray,
    radii: np.ndarray,
    colors: np.ndarray,
    sides: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tessellate a polyline (M, 3) into a 3D tube mesh + centerline wire segments."""
    m = len(pts)
    # Tangents per vertex
    tangents_line = np.zeros_like(pts)
    if m == 2:
        d = pts[1] - pts[0]
        ln = np.linalg.norm(d)
        t = d / ln if ln > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        tangents_line[0] = t
        tangents_line[1] = t
    else:
        diffs = pts[1:] - pts[:-1]
        lens = np.linalg.norm(diffs, axis=1, keepdims=True)
        seg_t = np.divide(diffs, np.maximum(lens, 1e-8))
        tangents_line[0] = seg_t[0]
        tangents_line[-1] = seg_t[-1]
        mid = seg_t[:-1] + seg_t[1:]
        mid_len = np.linalg.norm(mid, axis=1, keepdims=True)
        tangents_line[1:-1] = np.where(mid_len > 1e-8, mid / np.maximum(mid_len, 1e-8), seg_t[:-1])

    # Parallel transport frames
    normals = np.zeros_like(pts)
    binormals = np.zeros_like(pts)
    t0 = tangents_line[0]
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(t0[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    n0 = np.cross(t0, ref)
    n0_len = np.linalg.norm(n0)
    n0 = n0 / n0_len if n0_len > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    normals[0] = n0
    binormals[0] = np.cross(t0, n0)

    for i in range(1, m):
        ti = tangents_line[i]
        prev_n = normals[i - 1]
        # Project previous normal onto plane perpendicular to ti
        proj = prev_n - np.dot(prev_n, ti) * ti
        plen = np.linalg.norm(proj)
        if plen > 1e-6:
            ni = proj / plen
        else:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(ti[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            ni = np.cross(ti, ref)
            ni /= max(np.linalg.norm(ni), 1e-8)
        normals[i] = ni
        binormals[i] = np.cross(ti, ni)

    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)[None, :]  # (1, sides)
    sin_a = np.sin(angles)[None, :]  # (1, sides)

    # Ring directions: (M, sides, 3)
    ring_dirs = (
        normals[:, None, :] * cos_a[:, :, None]
        + binormals[:, None, :] * sin_a[:, :, None]
    )
    ring_pts = pts[:, None, :] + ring_dirs * radii[:, None, None]  # (M, sides, 3)

    # Build triangle indices for (M - 1) * sides quads
    i_seg = np.arange(m - 1)[:, None]
    j_side = np.arange(sides)[None, :]
    j_next = (j_side + 1) % sides

    p00 = ring_pts[i_seg, j_side]
    p10 = ring_pts[i_seg + 1, j_side]
    p11 = ring_pts[i_seg + 1, j_next]
    p01 = ring_pts[i_seg, j_next]

    n00 = ring_dirs[i_seg, j_side]
    n10 = ring_dirs[i_seg + 1, j_side]
    n11 = ring_dirs[i_seg + 1, j_next]
    n01 = ring_dirs[i_seg, j_next]

    c0 = np.broadcast_to(colors[:-1, None, :], (m - 1, sides, 3))
    c1 = np.broadcast_to(colors[1:, None, :], (m - 1, sides, 3))

    t0_tan = np.broadcast_to(tangents_line[:-1, None, :], (m - 1, sides, 3))
    t1_tan = np.broadcast_to(tangents_line[1:, None, :], (m - 1, sides, 3))

    u0 = np.broadcast_to((np.arange(sides, dtype=np.float32) / sides)[None, :], (m - 1, sides))
    u1 = np.broadcast_to(((np.arange(sides, dtype=np.float32) + 1.0) / sides)[None, :], (m - 1, sides))
    v0 = np.broadcast_to((np.arange(m - 1, dtype=np.float32) / max(1, m - 1))[:, None], (m - 1, sides))
    v1 = np.broadcast_to(((np.arange(m - 1, dtype=np.float32) + 1.0) / max(1, m - 1))[:, None], (m - 1, sides))

    uv00 = np.stack([u0, v0], axis=-1)
    uv10 = np.stack([u0, v1], axis=-1)
    uv11 = np.stack([u1, v1], axis=-1)
    uv01 = np.stack([u1, v0], axis=-1)

    # 2 triangles per quad: (p00, p10, p11) and (p00, p11, p01)
    tri_v = np.stack([p00, p10, p11, p00, p11, p01], axis=2).reshape(-1, 3)
    tri_n = np.stack([n00, n10, n11, n00, n11, n01], axis=2).reshape(-1, 3)
    tri_c = np.stack([c0, c1, c1, c0, c1, c0], axis=2).reshape(-1, 3)
    tri_t = np.stack([t0_tan, t1_tan, t1_tan, t0_tan, t1_tan, t0_tan], axis=2).reshape(-1, 3)
    tri_uv = np.stack([uv00, uv10, uv11, uv00, uv11, uv01], axis=2).reshape(-1, 2)

    # Wire centerline segments
    wire = np.stack([pts[:-1], pts[1:]], axis=1).reshape(-1, 3)
    return (
        np.ascontiguousarray(tri_v, dtype=np.float32),
        np.ascontiguousarray(tri_n, dtype=np.float32),
        np.ascontiguousarray(tri_uv, dtype=np.float32),
        np.ascontiguousarray(tri_t, dtype=np.float32),
        np.ascontiguousarray(tri_c, dtype=np.float32),
        np.ascontiguousarray(wire, dtype=np.float32),
    )


class BasisCurvesExtractor:
    """Extracts RenderPrimBatch for UsdGeom.BasisCurves and UsdGeom.NurbsCurves."""

    def __init__(self, material_resolver, compute_world_aabb_fn):
        self.material_resolver = material_resolver
        self.compute_world_aabb = compute_world_aabb_fn

    def can_extract(self, prim: Usd.Prim) -> bool:
        return bool(prim and prim.IsValid() and prim.IsA(UsdGeom.Curves))

    def extract(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
    ) -> Optional[RenderPrimBatch]:
        curves = UsdGeom.Curves(prim)
        raw_pts = curves.GetPointsAttr().Get(tc)
        raw_counts = curves.GetCurveVertexCountsAttr().Get(tc)
        if not raw_pts or not raw_counts:
            return None

        pts = np.asarray(raw_pts, dtype=np.float32).reshape(-1, 3)
        counts = [int(c) for c in raw_counts]
        if len(pts) < 2:
            return None

        radii, colors = _resolve_colors_and_widths(prim, tc, len(pts), curve_counts=counts, default_width=0.05)

        curve_type = "linear"
        basis = "bspline"
        wrap = "nonperiodic"
        if prim.IsA(UsdGeom.BasisCurves):
            bc = UsdGeom.BasisCurves(prim)
            curve_type = str(bc.GetTypeAttr().Get(tc) or "linear")
            basis = str(bc.GetBasisAttr().Get(tc) or "bspline")
            wrap = str(bc.GetWrapAttr().Get(tc) or "nonperiodic")

        all_v, all_n, all_uv, all_t, all_c, all_w = [], [], [], [], [], []
        offset = 0
        for cnt in counts:
            if cnt < 2 or offset + cnt > len(pts):
                offset += max(0, cnt)
                continue
            sub_p = pts[offset : offset + cnt]
            sub_r = radii[offset : offset + cnt]
            sub_c = colors[offset : offset + cnt]
            offset += cnt

            ep, er, ec = _subdivide_curve(sub_p, sub_r, sub_c, curve_type, basis, wrap, steps=6)
            if len(ep) < 2:
                continue
            v, n, uv, t, c, w = _tessellate_polyline_tube(ep, er, ec, sides=6)
            all_v.append(v)
            all_n.append(n)
            all_uv.append(uv)
            all_t.append(t)
            all_c.append(c)
            all_w.append(w)

        if not all_v:
            return None

        verts = np.ascontiguousarray(np.vstack(all_v), dtype=np.float32)
        norms = np.ascontiguousarray(np.vstack(all_n), dtype=np.float32)
        uvs = np.ascontiguousarray(np.vstack(all_uv), dtype=np.float32)
        tangents = np.ascontiguousarray(np.vstack(all_t), dtype=np.float32)
        v_colors = np.ascontiguousarray(np.vstack(all_c), dtype=np.float32)
        wire_lines = np.ascontiguousarray(np.vstack(all_w), dtype=np.float32)

        mat_np = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        base_color, roughness, metallic, diff_tex, norm_tex, rough_tex, metal_tex = (
            self.material_resolver._resolve_material_and_textures(prim, tc, stage)
        )
        # If prim has authored displayColor and no bound material, keep base_color=(1,1,1) so vertex colors show cleanly
        dc_attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
        if dc_attr and dc_attr.HasValue():
            base_color = (1.0, 1.0, 1.0)

        l_min = Gf.Vec3d(float(np.min(verts[:, 0])), float(np.min(verts[:, 1])), float(np.min(verts[:, 2])))
        l_max = Gf.Vec3d(float(np.max(verts[:, 0])), float(np.max(verts[:, 1])), float(np.max(verts[:, 2])))
        w_min, w_max = self.compute_world_aabb(l_min, l_max, mat_np)
        norm_mat = compute_normal_matrix(mat_np)

        v_count = len(verts)
        f_count = v_count // 3

        return RenderPrimBatch(
            prim_path=prim.GetPath().pathString,
            transform_matrix=mat_np,
            world_bbox_min=w_min,
            world_bbox_max=w_max,
            local_bbox_min=l_min,
            local_bbox_max=l_max,
            vertices=verts,
            smooth_normals=norms,
            flat_normals=norms,
            uvs=uvs,
            tangents=tangents,
            colors=v_colors,
            wire_vertices=wire_lines,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            diffuse_tex_path=diff_tex,
            normal_tex_path=norm_tex,
            roughness_tex_path=rough_tex,
            metallic_tex_path=metal_tex,
            vertex_count=v_count,
            face_count=f_count,
            purpose=prim_purpose,
            diffuse_is_srgb=True,
            diffuse_colorspace=0,
            normal_matrix=norm_mat,
            geom_key=f"curves:{prim.GetPath().pathString}",
            double_sided=False,
            is_cw=False,
            _model_f32=np.ascontiguousarray(mat_np, dtype=np.float32).ravel(),
            _norm_f32=np.ascontiguousarray(norm_mat, dtype=np.float32).ravel(),
        )


# Precomputed unit octahedron (8 triangles = 24 vertices) for fast vectorized point-cloud expansion
_OCT_CORNERS = np.array([
    [ 0.0,  1.0,  0.0],
    [ 0.0, -1.0,  0.0],
    [ 1.0,  0.0,  0.0],
    [-1.0,  0.0,  0.0],
    [ 0.0,  0.0,  1.0],
    [ 0.0,  0.0, -1.0],
], dtype=np.float32)

_OCT_FACES = np.array([
    [0, 4, 2],
    [0, 2, 5],
    [0, 5, 3],
    [0, 3, 4],
    [1, 2, 4],
    [1, 5, 2],
    [1, 3, 5],
    [1, 4, 3],
], dtype=np.int32)

_OCT_VERTS = _OCT_CORNERS[_OCT_FACES].reshape(24, 3)  # (24, 3)
_OCT_UVS = np.tile(np.array([[0.5, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32), (8, 1))
_OCT_TANGENTS = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (24, 1))
_OCT_EDGE_PAIRS = np.array([
    [0, 2], [0, 3], [0, 4], [0, 5],
    [1, 2], [1, 3], [1, 4], [1, 5],
    [4, 2], [2, 5], [5, 3], [3, 4],
], dtype=np.int32)
_OCT_WIRE = _OCT_CORNERS[_OCT_EDGE_PAIRS].reshape(24, 3)


class PointsExtractor:
    """Extracts RenderPrimBatch for UsdGeom.Points (point clouds with per-point widths & displayColor)."""

    def __init__(self, material_resolver, compute_world_aabb_fn):
        self.material_resolver = material_resolver
        self.compute_world_aabb = compute_world_aabb_fn

    def can_extract(self, prim: Usd.Prim) -> bool:
        return bool(prim and prim.IsValid() and prim.IsA(UsdGeom.Points))

    def extract(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
    ) -> Optional[RenderPrimBatch]:
        pts_geom = UsdGeom.Points(prim)
        raw_pts = pts_geom.GetPointsAttr().Get(tc)
        if not raw_pts:
            return None

        pts = np.asarray(raw_pts, dtype=np.float32).reshape(-1, 3)
        n = len(pts)
        if n == 0:
            return None

        radii, colors = _resolve_colors_and_widths(prim, tc, n, curve_counts=None, default_width=0.1)

        # Vectorized expansion: (N, 24, 3)
        verts = (pts[:, None, :] + _OCT_VERTS[None, :, :] * radii[:, None, None]).reshape(-1, 3)
        norms = np.tile(_OCT_VERTS, (n, 1))
        uvs = np.tile(_OCT_UVS, (n, 1))
        tangents = np.tile(_OCT_TANGENTS, (n, 1))
        v_colors = np.repeat(colors, 24, axis=0)
        wire_lines = (pts[:, None, :] + _OCT_WIRE[None, :, :] * radii[:, None, None]).reshape(-1, 3)

        verts = np.ascontiguousarray(verts, dtype=np.float32)
        norms = np.ascontiguousarray(norms, dtype=np.float32)
        uvs = np.ascontiguousarray(uvs, dtype=np.float32)
        tangents = np.ascontiguousarray(tangents, dtype=np.float32)
        v_colors = np.ascontiguousarray(v_colors, dtype=np.float32)
        wire_lines = np.ascontiguousarray(wire_lines, dtype=np.float32)

        mat_np = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        base_color, roughness, metallic, diff_tex, norm_tex, rough_tex, metal_tex = (
            self.material_resolver._resolve_material_and_textures(prim, tc, stage)
        )
        dc_attr = UsdGeom.Gprim(prim).GetDisplayColorAttr()
        if dc_attr and dc_attr.HasValue():
            base_color = (1.0, 1.0, 1.0)

        l_min = Gf.Vec3d(float(np.min(verts[:, 0])), float(np.min(verts[:, 1])), float(np.min(verts[:, 2])))
        l_max = Gf.Vec3d(float(np.max(verts[:, 0])), float(np.max(verts[:, 1])), float(np.max(verts[:, 2])))
        w_min, w_max = self.compute_world_aabb(l_min, l_max, mat_np)
        norm_mat = compute_normal_matrix(mat_np)

        v_count = len(verts)
        f_count = v_count // 3

        return RenderPrimBatch(
            prim_path=prim.GetPath().pathString,
            transform_matrix=mat_np,
            world_bbox_min=w_min,
            world_bbox_max=w_max,
            local_bbox_min=l_min,
            local_bbox_max=l_max,
            vertices=verts,
            smooth_normals=norms,
            flat_normals=norms,
            uvs=uvs,
            tangents=tangents,
            colors=v_colors,
            wire_vertices=wire_lines,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            diffuse_tex_path=diff_tex,
            normal_tex_path=norm_tex,
            roughness_tex_path=rough_tex,
            metallic_tex_path=metal_tex,
            vertex_count=v_count,
            face_count=f_count,
            purpose=prim_purpose,
            diffuse_is_srgb=True,
            diffuse_colorspace=0,
            normal_matrix=norm_mat,
            geom_key=f"points:{prim.GetPath().pathString}",
            double_sided=False,
            is_cw=False,
            _model_f32=np.ascontiguousarray(mat_np, dtype=np.float32).ravel(),
            _norm_f32=np.ascontiguousarray(norm_mat, dtype=np.float32).ravel(),
        )
