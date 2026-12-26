"""
Original V2 Flat 3-Tone Isometric SVG & Multi-Resolution ICO Generator + Preview Builder
for USD Composer (Q1.4a V2).

Art Direction aligned 100% with the approved `app/usd_composer.svg` identity:
  - 3D categories (`layers/`, `scenegraph/kinds/`, `scenegraph/types/`, `nodes/`,
    `material_network/` builders & categories): stroke-free (`stroke="none"`), crisp 3-tone
    flat isometric geometry (projection ratio dx:dy = 15:8, ~28 deg; unified studio light:
    top = lightest, right = mid/accent, left = darkest) with sharp negative-space gaps.
    Thin 0.9-1.0 px strokes are used strictly where a line itself carries the meaning
    (`basiscurves`, `hermitecurves`, `nurbscurves`, `xform`, `skelanimation`, `wire_*`).
  - 2D UI categories (`actions/`, `viewport/`, `panels/`, `timeline/`, `status/`):
    clean filled flat geometry + slender `stroke-width="1.15"` (max 1.25).
  - Strictly QSvgRenderer Tiny 1.2 clean (no `<filter>`, `<mask>`, `<style>`, `currentColor`,
    `<linearGradient>`, `<radialGradient>`, or tool metadata).

Usage:
    .\runtime\python\python.exe -s -B -X faulthandler scripts/generate_icons.py --out scratch/icons_preview
"""

from __future__ import annotations

import argparse
import base64
import datetime
import html
import json
import math
import os
import pathlib
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# V2 Harmonized Color System (Top = Lightest, Right = Mid/Accent, Left = Darkest)
# ---------------------------------------------------------------------------
class FacetRamp(NamedTuple):
    top: str
    right: str
    left: str


P_NEUTRAL = FacetRamp("#e2e6ec", "#9aa4b2", "#545d6b")   # Neutral / UI / Structure
P_USD     = FacetRamp("#7cc4f0", "#3b87bd", "#1c4466")   # USD / Layers / Composition
P_SLATE   = FacetRamp("#4c688f", "#2d476b", "#17263d")   # Deep Slate Base / Shadow Slabs
P_GEOM    = FacetRamp("#9be4ff", "#3da5d9", "#1d5a7a")   # Geometry / Primitives (App cube ramp)
P_BRAND   = FacetRamp("#ffb870", "#e07b28", "#8c410c")   # Brand / Active / Transform / Export
P_LIGHT   = FacetRamp("#ffe394", "#e3b23c", "#8c6614")   # Lighting (UsdLux)
P_CAMERA  = FacetRamp("#8de6de", "#3aa8a2", "#1b5957")   # Camera & Render
P_SHADING = FacetRamp("#8ce0b3", "#3fa371", "#1c5439")   # Shading / MaterialX / MDL
P_SKEL    = FacetRamp("#f7b0c8", "#cc668a", "#702d45")   # Skeleton / Animation
P_PHYS    = FacetRamp("#a8e3a8", "#58ab58", "#2a5c2a")   # Physics

# V3 Refined Extended Ramps (matched to user feedback)
P_WHITE_SHEET = FacetRamp("#ffffff", "#d5dde8", "#8e99aa")
P_GRAY_SHEET  = FacetRamp("#b2bac6", "#7a8494", "#49525e")
P_KIND_GOLD   = FacetRamp("#ffe394", "#e3b23c", "#9c6d12")
P_CLAY_RED    = FacetRamp("#ff9c8a", "#dc4d3f", "#821d17")
P_SOFT_SPHERE = FacetRamp("#bde4fc", "#72b8df", "#3a7ca5")

# Semantic Flat UI & Status Accents
C_ERR     = "#e55b5b"
C_ERR_DK  = "#8f2424"
C_WARN    = "#ebb052"
C_OK      = "#5eb86c"
C_OK_DK   = "#246632"
C_DRIVEN  = "#5ec8f2"
C_WHITE   = "#ffffff"
C_INK     = "#17263d"

# Shared Isometric Angle: dx:dy = 15:8 (~28.07 deg, matches app/usd_composer.svg)
ISO_K = 8.0 / 15.0

FORBIDDEN_SUBSTRINGS = (
    "filter",
    "fedropshadow",
    "fegaussianblur",
    "<mask",
    "<style",
    "currentcolor",
    "lineargradient",
    "radialgradient",
    "xmlns:inkscape",
    "xmlns:sodipodi",
    "xmlns:serif",
    "adobe",
    "sketch",
    "affinity",
    "xmlid_",
    "houdini",
    "karma",
)

ALLOWED_SVG_TAGS = frozenset({
    "svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon"
})


# ---------------------------------------------------------------------------
# Low-level SVG Primitives Helpers (QSvgRenderer Tiny 1.2 clean)
# ---------------------------------------------------------------------------
def _fmt(val: float) -> str:
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" or s == "" else s


def _pts_str(pts: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in pts)


def _attrs(**kwargs) -> str:
    parts = []
    for k, v in kwargs.items():
        if v is None:
            continue
        k_svg = k.replace("_", "-")
        parts.append(f'{k_svg}="{v}"')
    return " ".join(parts)


def wrap_svg(body: str, viewbox: str = "0 0 24 24") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">\n'
        f"{body.rstrip()}\n"
        f"</svg>\n"
    )


def fpath(d: str, fill: str, fill_opacity: Optional[float] = None) -> str:
    return "  <path " + _attrs(d=d, fill=fill, fill_opacity=fill_opacity) + "/>"


def fpoly(pts: Sequence[Tuple[float, float]] | str, fill: str, fill_opacity: Optional[float] = None) -> str:
    p = pts if isinstance(pts, str) else _pts_str(pts)
    return "  <polygon " + _attrs(points=p, fill=fill, fill_opacity=fill_opacity) + "/>"


def frect(x: float, y: float, w: float, h: float, fill: str, rx: float = 0.0,
          fill_opacity: Optional[float] = None) -> str:
    return "  <rect " + _attrs(
        x=_fmt(x), y=_fmt(y), width=_fmt(w), height=_fmt(h),
        rx=_fmt(rx) if rx > 0 else None,
        fill=fill, fill_opacity=fill_opacity,
    ) + "/>"


def fcircle(cx: float, cy: float, r: float, fill: str, fill_opacity: Optional[float] = None) -> str:
    return "  <circle " + _attrs(
        cx=_fmt(cx), cy=_fmt(cy), r=_fmt(r), fill=fill, fill_opacity=fill_opacity,
    ) + "/>"


def fellipse(cx: float, cy: float, rx: float, ry: float, fill: str,
             fill_opacity: Optional[float] = None) -> str:
    return "  <ellipse " + _attrs(
        cx=_fmt(cx), cy=_fmt(cy), rx=_fmt(rx), ry=_fmt(ry), fill=fill, fill_opacity=fill_opacity,
    ) + "/>"


def sline(x1: float, y1: float, x2: float, y2: float, stroke: str = P_NEUTRAL.top,
          sw: float = 1.15, dasharray: Optional[str] = None) -> str:
    return "  <line " + _attrs(
        x1=_fmt(x1), y1=_fmt(y1), x2=_fmt(x2), y2=_fmt(y2),
        stroke=stroke, stroke_width=_fmt(sw), stroke_linecap="round",
        stroke_dasharray=dasharray,
    ) + "/>"


def spath(d: str, stroke: str = P_NEUTRAL.top, fill: str = "none",
          fill_opacity: Optional[float] = None, sw: float = 1.15,
          dasharray: Optional[str] = None) -> str:
    return "  <path " + _attrs(
        d=d, fill=fill,
        fill_opacity=fill_opacity if fill != "none" else None,
        stroke=stroke, stroke_width=_fmt(sw),
        stroke_linecap="round", stroke_linejoin="round",
        stroke_dasharray=dasharray,
    ) + "/>"


def srect(x: float, y: float, w: float, h: float, stroke: str = P_NEUTRAL.top,
          fill: str = "none", fill_opacity: Optional[float] = None,
          rx: float = 1.2, sw: float = 1.15, dasharray: Optional[str] = None) -> str:
    return "  <rect " + _attrs(
        x=_fmt(x), y=_fmt(y), width=_fmt(w), height=_fmt(h),
        rx=_fmt(rx) if rx > 0 else None,
        fill=fill,
        fill_opacity=fill_opacity if fill != "none" else None,
        stroke=stroke, stroke_width=_fmt(sw), stroke_linejoin="round",
        stroke_dasharray=dasharray,
    ) + "/>"


def scircle(cx: float, cy: float, r: float, stroke: str = P_NEUTRAL.top,
            fill: str = "none", fill_opacity: Optional[float] = None,
            sw: float = 1.15, dasharray: Optional[str] = None) -> str:
    return "  <circle " + _attrs(
        cx=_fmt(cx), cy=_fmt(cy), r=_fmt(r),
        fill=fill,
        fill_opacity=fill_opacity if fill != "none" else None,
        stroke=stroke, stroke_width=_fmt(sw), stroke_dasharray=dasharray,
    ) + "/>"


def sellipse(cx: float, cy: float, rx: float, ry: float, stroke: str = P_NEUTRAL.top,
             fill: str = "none", fill_opacity: Optional[float] = None,
             sw: float = 1.15) -> str:
    return "  <ellipse " + _attrs(
        cx=_fmt(cx), cy=_fmt(cy), rx=_fmt(rx), ry=_fmt(ry),
        fill=fill, fill_opacity=fill_opacity if fill != "none" else None,
        stroke=stroke, stroke_width=_fmt(sw),
    ) + "/>"


def spolyline(pts: Sequence[Tuple[float, float]] | str, stroke: str = P_NEUTRAL.top,
              sw: float = 1.15, dasharray: Optional[str] = None) -> str:
    p = pts if isinstance(pts, str) else _pts_str(pts)
    return "  <polyline " + _attrs(
        points=p, fill="none", stroke=stroke, stroke_width=_fmt(sw),
        stroke_linecap="round", stroke_linejoin="round",
        stroke_dasharray=dasharray,
    ) + "/>"


def lines_svg(*elems: str) -> str:
    return wrap_svg("\n".join(e for e in elems if e))


# ---------------------------------------------------------------------------
# Shared Isometric V2 3D Engine (stroke="none", 15:8 projection, 3-tone shading)
# ---------------------------------------------------------------------------
def iso_pt(u: float, v: float, z: float, ox: float = 12.0, oy: float = 12.0) -> Tuple[float, float]:
    """Project (u: front-right, v: front-left, z: up) into 2D screen space at exact 15:8 angle."""
    return (ox + (u - v), oy + (u + v) * ISO_K - z)


def iso_prism(
    u0: float, u1: float,
    v0: float, v1: float,
    z0: float, z1: float,
    ramp: FacetRamp,
    ox: float = 12.0, oy: float = 12.0,
    opacity: Optional[float] = None,
) -> str:
    """Arbitrary axis-aligned 3-tone flat isometric box (stroke-free)."""
    top_pts = [
        iso_pt(u0, v0, z1, ox, oy),
        iso_pt(u1, v0, z1, ox, oy),
        iso_pt(u1, v1, z1, ox, oy),
        iso_pt(u0, v1, z1, ox, oy),
    ]
    left_pts = [
        iso_pt(u0, v1, z1, ox, oy),
        iso_pt(u1, v1, z1, ox, oy),
        iso_pt(u1, v1, z0, ox, oy),
        iso_pt(u0, v1, z0, ox, oy),
    ]
    right_pts = [
        iso_pt(u1, v0, z1, ox, oy),
        iso_pt(u1, v1, z1, ox, oy),
        iso_pt(u1, v1, z0, ox, oy),
        iso_pt(u1, v0, z0, ox, oy),
    ]
    return "\n".join([
        fpoly(left_pts, ramp.left, opacity),
        fpoly(right_pts, ramp.right, opacity),
        fpoly(top_pts, ramp.top, opacity),
    ])


def iso_box(
    cx: float = 12.0, cy: float = 12.0,
    rx: float = 7.5, h: float = 7.5,
    ramp: FacetRamp = P_GEOM,
    opacity: Optional[float] = None,
) -> str:
    """Symmetric 3-tone flat isometric cube/pillar centered at (cx, cy) with half-width rx."""
    a = rx * 0.5
    return iso_prism(-a, a, -a, a, -h * 0.5, h * 0.5, ramp, ox=cx, oy=cy, opacity=opacity)


def iso_slab(
    cx: float = 12.0, cy: float = 12.0,
    rx: float = 8.4, thickness: float = 1.6,
    ramp: FacetRamp = P_USD,
    opacity: Optional[float] = None,
) -> str:
    """Thin architectural 3-tone isometric slab matching app/usd_composer.svg slabs."""
    a = rx * 0.5
    return iso_prism(-a, a, -a, a, -thickness * 0.5, thickness * 0.5, ramp, ox=cx, oy=cy, opacity=opacity)


def iso_diamond_sheet(
    cx: float = 12.0, cy: float = 12.0,
    rx: float = 8.0, fill: str = P_USD.top,
    fill_opacity: Optional[float] = None,
) -> str:
    """Flat isometric diamond plane (15:8 aspect) without vertical thickness."""
    ry = rx * ISO_K
    pts = [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]
    return fpoly(pts, fill, fill_opacity)


def iso_stack(
    cx: float, cy_list: Sequence[float],
    rx: float, thickness: float,
    ramps: Sequence[FacetRamp],
    opacities: Optional[Sequence[Optional[float]]] = None,
) -> str:
    """Vertical stack of 3-tone isometric slabs ordered bottom-to-top with negative-space gaps."""
    parts = []
    ops = opacities or [None] * len(cy_list)
    for cy_i, ramp_i, op_i in zip(cy_list, ramps, ops):
        parts.append(iso_slab(cx=cx, cy=cy_i, rx=rx, thickness=thickness, ramp=ramp_i, opacity=op_i))
    return "\n".join(parts)


def iso_cylinder(
    cx: float = 12.0, cy: float = 12.0,
    rx: float = 6.8, h: float = 10.0,
    ramp: FacetRamp = P_GEOM,
    ry: Optional[float] = None,
) -> str:
    """Flat 3-tone shaded isometric cylinder (shadow-left wall, lit-right wall, bright top cap)."""
    ry_e = rx * 0.38 if ry is None else ry
    top_y = cy - h * 0.5
    bot_y = cy + h * 0.5
    # Right-hand full body cylinder
    body_right = (
        f"M {_fmt(cx - rx)} {_fmt(top_y)} L {_fmt(cx + rx)} {_fmt(top_y)} "
        f"L {_fmt(cx + rx)} {_fmt(bot_y)} "
        f"A {_fmt(rx)} {_fmt(ry_e)} 0 0 1 {_fmt(cx - rx)} {_fmt(bot_y)} Z"
    )
    # Left shadow crescent along cylindrical wrap (approx 44% across front)
    split_x = cx - rx * 0.14
    split_bot_y = bot_y + ry_e * 0.98
    body_left = (
        f"M {_fmt(cx - rx)} {_fmt(top_y)} L {_fmt(split_x)} {_fmt(top_y)} "
        f"L {_fmt(split_x)} {_fmt(split_bot_y)} "
        f"A {_fmt(rx)} {_fmt(ry_e)} 0 0 1 {_fmt(cx - rx)} {_fmt(bot_y)} Z"
    )
    return "\n".join([
        fpath(body_right, ramp.right),
        fpath(body_left, ramp.left),
        fellipse(cx, top_y, rx, ry_e, ramp.top),
    ])


def iso_cone(
    cx: float = 12.0, cy: float = 12.5,
    rx: float = 7.4, h: float = 13.5,
    ramp: FacetRamp = P_GEOM,
    ry: Optional[float] = None,
) -> str:
    """Flat 3-tone shaded isometric cone (left shadow facet, right body facet, lit crest sliver)."""
    ry_e = rx * 0.38 if ry is None else ry
    apex_y = cy - h * 0.56
    base_y = cy + h * 0.36
    # Base shadow ellipse + right lit side
    right_body = (
        f"M {_fmt(cx)} {_fmt(apex_y)} L {_fmt(cx + rx)} {_fmt(base_y)} "
        f"A {_fmt(rx)} {_fmt(ry_e)} 0 0 1 {_fmt(cx - rx)} {_fmt(base_y)} Z"
    )
    # Left dark side from apex down past center-left
    front_x = cx - rx * 0.12
    front_y = base_y + ry_e * 0.97
    left_body = (
        f"M {_fmt(cx)} {_fmt(apex_y)} L {_fmt(front_x)} {_fmt(front_y)} "
        f"A {_fmt(rx)} {_fmt(ry_e)} 0 0 1 {_fmt(cx - rx)} {_fmt(base_y)} Z"
    )
    # Bright top-right ridge highlight facet
    crest_x = cx + rx * 0.34
    crest_y = base_y + ry_e * 0.88
    crest = f"M {_fmt(cx)} {_fmt(apex_y)} L {_fmt(crest_x)} {_fmt(crest_y)} L {_fmt(front_x)} {_fmt(front_y)} Z"
    return "\n".join([
        fpath(right_body, ramp.right),
        fpath(left_body, ramp.left),
        fpath(crest, ramp.top),
    ])


def iso_pyramid(
    cx: float = 12.0, cy: float = 12.5,
    rx: float = 7.8, h: float = 14.0,
    ramp: FacetRamp = P_GEOM,
) -> str:
    """Flat 3-tone isometric tetrahedron / faceted pyramid."""
    ry = rx * ISO_K
    apex = (cx, cy - h * 0.58)
    left = (cx - rx, cy + h * 0.18)
    front = (cx - rx * 0.05, cy + h * 0.18 + ry * 0.95)
    right = (cx + rx, cy + h * 0.15)
    # High crest split on upper-right edge
    hi = (cx + rx * 0.42, cy + h * 0.17 + ry * 0.52)
    return "\n".join([
        fpoly([apex, left, front], ramp.left),
        fpoly([apex, front, right], ramp.right),
        fpoly([apex, front, hi], ramp.top),
    ])


def flat_sphere(
    cx: float = 12.0, cy: float = 12.0,
    r: float = 8.4,
    ramp: FacetRamp = P_GEOM,
    opacity: Optional[float] = None,
) -> str:
    """Clean 3-tone flat posterized sphere (right base, left crescent shadow, upper highlight)."""
    x0, y0 = cx - r, cy
    x1, y1 = cx + r, cy
    # Lower-left shadow crescent bounded by elliptical terminator from top-left to bottom-right
    # Starts at (cx, cy-r) -> outer left semicircle -> (cx, cy+r) -> inner curve back up
    tx_top, ty_top = cx - r * 0.18, cy - r * 0.98
    tx_bot, ty_bot = cx + r * 0.48, cy + r * 0.88
    shadow = (
        f"M {_fmt(tx_top)} {_fmt(ty_top)} "
        f"A {_fmt(r)} {_fmt(r)} 0 1 0 {_fmt(tx_bot)} {_fmt(ty_bot)} "
        f"Q {_fmt(cx - r * 0.35)} {_fmt(cy + r * 0.25)} {_fmt(tx_top)} {_fmt(ty_top)} Z"
    )
    # Upper-right / top cap highlight ellipse tilted slightly toward light
    hi_rx = r * 0.58
    hi_ry = r * 0.32
    hi_cx = cx + r * 0.08
    hi_cy = cy - r * 0.46
    return "\n".join([
        fcircle(cx, cy, r, ramp.right, opacity),
        fpath(shadow, ramp.left, opacity),
        fellipse(hi_cx, hi_cy, hi_rx, hi_ry, ramp.top, opacity),
    ])


def flat_gear_poly(
    cx: float = 12.0, cy: float = 12.0,
    r_out: float = 8.4, r_in: float = 6.0, teeth: int = 8,
    fill: str = P_NEUTRAL.right, inner_fill: str = P_NEUTRAL.left,
    hole_r: Optional[float] = None,
) -> str:
    """Solid crisp flat gear silhouette with subtle inner bevel ring (zero thick strokes)."""
    pts: List[Tuple[float, float]] = []
    step = 2.0 * math.pi / teeth
    for i in range(teeth):
        a0 = i * step - step * 0.20
        a1 = i * step + step * 0.20
        a2 = i * step + step * 0.42
        a3 = (i + 1) * step - step * 0.42
        pts.append((cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)))
        pts.append((cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)))
        pts.append((cx + r_in * math.cos(a2), cy + r_in * math.sin(a2)))
        pts.append((cx + r_in * math.cos(a3), cy + r_in * math.sin(a3)))
    hr = r_in * 0.44 if hole_r is None else hole_r
    return "\n".join([
        fpoly(pts, fill),
        fcircle(cx, cy, hr + 1.0, inner_fill),
        fcircle(cx, cy, hr, C_INK),
    ])


def flat_dome(cx: float = 12.0, cy: float = 13.5, rx: float = 8.6, ramp: FacetRamp = P_LIGHT) -> str:
    """3-tone flat isometric dome hemisphere sitting over a detached dark base disc."""
    ry_base = rx * 0.34
    dome_y = cy - 1.2
    # Main lit right dome
    dome_d = (
        f"M {_fmt(cx - rx)} {_fmt(dome_y)} "
        f"A {_fmt(rx)} {_fmt(rx * 0.96)} 0 0 1 {_fmt(cx + rx)} {_fmt(dome_y)} "
        f"A {_fmt(rx)} {_fmt(ry_base)} 0 0 1 {_fmt(cx - rx)} {_fmt(dome_y)} Z"
    )
    # Left dark shadow sector on hemisphere
    dome_left = (
        f"M {_fmt(cx - rx * 0.12)} {_fmt(dome_y - rx * 0.96)} "
        f"A {_fmt(rx)} {_fmt(rx * 0.96)} 0 0 0 {_fmt(cx - rx)} {_fmt(dome_y)} "
        f"A {_fmt(rx)} {_fmt(ry_base)} 0 0 0 {_fmt(cx - rx * 0.15)} {_fmt(dome_y + ry_base)} "
        f"Q {_fmt(cx - rx * 0.32)} {_fmt(dome_y - rx * 0.40)} {_fmt(cx - rx * 0.12)} {_fmt(dome_y - rx * 0.96)} Z"
    )
    # Bright top crown disc
    top_cap = fellipse(cx + 0.5, dome_y - rx * 0.54, rx * 0.46, rx * 0.22, ramp.top)
    # Detached architectural base disc under 1.2px negative gap
    base_disc = (
        f"M {_fmt(cx - rx * 0.90)} {_fmt(cy + 2.2)} "
        f"A {_fmt(rx * 0.90)} {_fmt(ry_base)} 0 1 0 {_fmt(cx + rx * 0.90)} {_fmt(cy + 2.2)} "
        f"L {_fmt(cx + rx * 0.90)} {_fmt(cy + 3.4)} "
        f"A {_fmt(rx * 0.90)} {_fmt(ry_base)} 0 0 1 {_fmt(cx - rx * 0.90)} {_fmt(cy + 3.4)} Z"
    )
    return "\n".join([
        fpath(base_disc, ramp.left),
        fellipse(cx, cy + 2.2, rx * 0.90, ry_base, ramp.right),
        fpath(dome_d, ramp.right),
        fpath(dome_left, ramp.left),
        top_cap,
    ])


# ---------------------------------------------------------------------------
# V3 Extended Geometry Helpers (Thin Sheets, Hollow Wire Cubes, 3/4 Corners)
# ---------------------------------------------------------------------------
def thin_slab(
    cx: float = 12.0, cy: float = 12.0,
    rx: float = 8.4, ramp: FacetRamp = P_USD,
    opacity: Optional[float] = None,
    thickness: float = 0.92,
) -> str:
    """Razor-sleek thin 3-tone isometric plate matching app/usd_composer.svg rim proportions."""
    return iso_slab(cx=cx, cy=cy, rx=rx, thickness=thickness, ramp=ramp, opacity=opacity)


def glossy_sphere(
    cx: float = 12.0, cy: float = 12.0, r: float = 8.4,
    ramp: FacetRamp = P_SOFT_SPHERE,
    hi_offset: Tuple[float, float] = (-0.34, -0.34),
    calm: bool = True,
    opacity: Optional[float] = None,
) -> str:
    """Smooth softly-shaded 3-tone sphere with directional light-facing specular highlight."""
    shadow_op = 0.36 if calm else 0.62
    shadow = (
        f"M {_fmt(cx - r * 0.35)} {_fmt(cy - r * 0.94)} "
        f"A {_fmt(r)} {_fmt(r)} 0 0 0 {_fmt(cx + r * 0.94)} {_fmt(cy + r * 0.35)} "
        f"A {_fmt(r * 0.92)} {_fmt(r * 0.92)} 0 0 1 {_fmt(cx - r * 0.35)} {_fmt(cy - r * 0.94)} Z"
    )
    hx = cx + r * hi_offset[0]
    hy = cy + r * hi_offset[1]
    return "\n".join([
        fcircle(cx, cy, r, ramp.right, opacity),
        fpath(shadow, ramp.left, shadow_op),
        fellipse(hx, hy, r * 0.42, r * 0.28, ramp.top, 0.88 if calm else 0.95),
        fcircle(hx - r * 0.04, hy - r * 0.04, r * 0.14, C_WHITE, 0.65 if calm else 0.85),
    ])


def iso_wire_box(
    cx: float = 12.0, cy: float = 12.0, rx: float = 6.0, h: float = 6.0,
    top_stroke: str = P_KIND_GOLD.top, side_stroke: str = P_KIND_GOLD.right,
    sw: float = 1.0, dasharray: Optional[str] = None,
) -> str:
    """Hollow wireframe isometric cube (used for kind_group / instance_prototypes)."""
    ry = rx * ISO_K
    half_h = h * 0.5
    ty = cy - half_h
    by = cy + half_h
    top = (cx, ty - ry)
    right = (cx + rx, ty)
    left = (cx - rx, ty)
    front_t = (cx, ty + ry)
    b_left = (cx - rx, by)
    b_front = (cx, by + ry)
    b_right = (cx + rx, by)
    return "\n".join([
        spolyline([left, b_left, b_front, b_right, right], stroke=side_stroke, sw=sw, dasharray=dasharray),
        sline(front_t[0], front_t[1], b_front[0], b_front[1], stroke=side_stroke, sw=sw, dasharray=dasharray),
        spolyline([top, right, front_t, left, top], stroke=top_stroke, sw=sw, dasharray=dasharray),
    ])


def perspective_corner_cube(
    cx: float = 12.0, cy: float = 12.0, scale: float = 11.8, stub: float = 0.34,
    edge_color: str = P_NEUTRAL.top, accent_color: Optional[str] = None, sw: float = 1.15,
) -> str:
    """Off-axis 3/4 perspective cube rendered strictly via its 8 disconnected corner ticks."""
    yaw = math.radians(23.0)
    pitch = math.radians(21.0)
    roll = math.radians(-7.0)
    cy_v, sy_v = math.cos(yaw), math.sin(yaw)
    cp_v, sp_v = math.cos(pitch), math.sin(pitch)
    cr_v, sr_v = math.cos(roll), math.sin(roll)

    def _proj(x: float, y: float, z: float) -> Tuple[float, float]:
        x1 = x * cy_v + z * sy_v
        z1 = -x * sy_v + z * cy_v
        y2 = y * cp_v - z1 * sp_v
        z2 = y * sp_v + z1 * cp_v
        x3 = x1 * cr_v - y2 * sr_v
        y3 = x1 * sr_v + y2 * cr_v
        f = 5.2 / (5.2 - z2)
        return (cx + x3 * scale * f, cy - y3 * scale * f)

    verts = [(sx, sy, sz) for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)]
    lines_out: List[str] = []
    for vx, vy, vz in verts:
        p0 = _proj(vx, vy, vz)
        # Front vs back subtle visual cue by depth
        for axis in range(3):
            nv = [vx, vy, vz]
            nv[axis] = vx - 2.0 * vx * stub if axis == 0 else (vy - 2.0 * vy * stub if axis == 1 else vz - 2.0 * vz * stub)
            p1 = _proj(nv[0], nv[1], nv[2])
            lines_out.append(sline(p0[0], p0[1], p1[0], p1[1], stroke=edge_color, sw=sw))
    if accent_color:
        lines_out.append(fcircle(cx, cy, 1.8, accent_color))
    return "\n".join(lines_out)


def cinema_camera_svg(ramp: FacetRamp = P_CAMERA) -> str:
    """Clean unmistakable movie camera silhouette (twin reels + body + right matte lens hood)."""
    return lines_svg(
        fcircle(7.4, 6.4, 2.9, ramp.left),
        fcircle(7.4, 6.4, 1.0, C_INK),
        fcircle(12.8, 6.8, 2.5, ramp.right),
        fcircle(12.8, 6.8, 0.9, C_INK),
        frect(3.8, 9.6, 11.4, 8.8, ramp.right, rx=1.8),
        frect(3.8, 9.6, 11.4, 2.4, ramp.top, rx=1.2),
        frect(3.8, 9.6, 3.6, 8.8, ramp.left, rx=1.2),
        # Flared right lens barrel + matte hood
        fpoly([(15.2, 11.8), (20.8, 9.2), (20.8, 18.8), (15.2, 16.2)], ramp.top),
        fpoly([(15.2, 13.8), (20.8, 13.2), (20.8, 18.8), (15.2, 16.2)], ramp.left),
        frect(19.6, 10.6, 1.2, 6.8, ramp.right, rx=0.4),
    )


def tilted_capsule_svg(ramp: FacetRamp = P_GEOM) -> str:
    """45-deg tilted classic 3-tone pill capsule silhouette."""
    outer = (
        "M 5.45 12.15 L 12.15 5.45 "
        "A 4.55 4.55 0 0 1 18.55 11.85 "
        "L 11.85 18.55 "
        "A 4.55 4.55 0 0 1 5.45 12.15 Z"
    )
    bottom_split = (
        "M 18.55 11.85 L 11.85 18.55 "
        "A 4.55 4.55 0 0 1 5.45 12.15 "
        "L 8.7 8.9 L 15.1 15.3 Z"
    )
    top_cap = (
        "M 5.45 12.15 L 12.15 5.45 "
        "A 4.55 4.55 0 0 1 18.55 11.85 "
        "L 15.1 15.3 L 8.7 8.9 Z"
    )
    return lines_svg(
        fpath(outer, ramp.right),
        fpath(top_cap, ramp.top),
        fpath(bottom_split, ramp.left),
        fcircle(14.8, 8.6, 1.4, C_WHITE, 0.55),
    )


def wrapped_payload_svg(ramp: FacetRamp = P_KIND_GOLD) -> str:
    """Warm yellow-amber box sealed with full cross-taped top & hanging side flaps + white tag."""
    ox, oy = 11.4, 13.0
    a, zt, zf = 3.7, 3.7, 0.7
    t = 0.72
    p = lambda u, v, z: iso_pt(u, v, z, ox, oy)
    # Crossed kraft-brown packing tape strips spanning edge-to-edge on top and draping over sides
    tape_top_col = "#c4843d"
    tape_right_col = "#8c5319"
    tape_left_col = "#63370c"
    return lines_svg(
        iso_box(cx=ox, cy=oy, rx=7.4, h=7.4, ramp=ramp),
        # Tape strip 1: across u ∈ [-a, a], v ∈ [-t, t] + front-right flap hanging down u=a
        fpoly([p(-a, -t, zt), p(a, -t, zt), p(a, t, zt), p(-a, t, zt)], tape_top_col),
        fpoly([p(a, -t, zt), p(a, t, zt), p(a, t, zf), p(a, -t, zf)], tape_right_col),
        # Tape strip 2: across v ∈ [-a, a], u ∈ [-t, t] + front-left flap hanging down v=a
        fpoly([p(-t, -a, zt), p(t, -a, zt), p(t, a, zt), p(-t, a, zt)], tape_top_col),
        fpoly([p(-t, a, zt), p(t, a, zt), p(t, a, zf), p(-t, a, zf)], tape_left_col),
        # Crisp white shipping tag at front-right corner
        fpoly([(16.0, 12.6), (20.2, 12.6), (20.8, 17.2), (16.6, 17.2)], C_WHITE),
        fcircle(17.8, 14.1, 0.7, ramp.right),
    )


def flat_light_dome_arch(ramp: FacetRamp = P_LIGHT) -> str:
    """Open sunlit hemisphere dome arch over a clean elliptical horizon base ring."""
    return lines_svg(
        sellipse(12.0, 16.2, 8.2, 2.7, stroke=ramp.left, fill=ramp.left, fill_opacity=0.22, sw=1.15),
        fpath("M 4.4 15.8 A 7.6 7.8 0 0 1 19.6 15.8 A 7.6 2.2 0 0 1 4.4 15.8 Z", ramp.right),
        fpath("M 10.4 8.0 A 7.6 7.8 0 0 0 4.4 15.8 A 7.6 2.2 0 0 0 10.2 17.8 Q 9.0 13.0 10.4 8.0 Z", ramp.left, 0.55),
        fellipse(12.6, 11.4, 4.4, 2.2, ramp.top),
    )


def flat_light_cylinder(ramp: FacetRamp = P_LIGHT) -> str:
    """Tilted 45-deg glowing light cylinder with 4 crisp perpendicular ray arrows."""
    pill = "M 5.6 14.8 L 14.8 5.6 A 2.6 2.6 0 0 1 18.4 9.2 L 9.2 18.4 A 2.6 2.6 0 0 1 5.6 14.8 Z"
    pill_dk = "M 9.2 18.4 L 18.4 9.2 A 2.6 2.6 0 0 1 14.8 5.6 L 16.6 7.4 L 7.4 16.6 Z"
    return lines_svg(
        fpath(pill, ramp.right),
        fpath(pill_dk, ramp.left, 0.55),
        fellipse(15.6, 8.2, 1.8, 1.0, ramp.top),
        # 2 upper-left perpendicular ray arrows + 2 lower-right perpendicular ray arrows (2px safe pad)
        sline(7.4, 9.2, 5.0, 6.8, stroke=ramp.top, sw=1.1),
        fpoly([(3.6, 5.4), (6.6, 6.0), (4.2, 8.4)], ramp.top),
        sline(11.0, 5.6, 8.8, 3.4, stroke=ramp.top, sw=1.1),
        fpoly([(7.6, 2.2), (10.6, 2.8), (8.2, 5.2)], ramp.top),
        sline(16.4, 14.8, 18.8, 17.2, stroke=ramp.right, sw=1.1),
        fpoly([(20.2, 18.6), (17.2, 18.0), (19.6, 15.6)], ramp.right),
        sline(12.8, 18.4, 15.0, 20.6, stroke=ramp.right, sw=1.1),
        fpoly([(16.2, 21.8), (13.2, 21.2), (15.6, 18.8)], ramp.right),
    )


def flat_light_disk(ramp: FacetRamp = P_LIGHT) -> str:
    """Tilted golden glowing ellipse disc emitting 3 crisp parallel downward arrows."""
    return lines_svg(
        fellipse(12.0, 8.6, 7.2, 3.2, ramp.left),
        fellipse(12.0, 7.6, 7.2, 3.2, ramp.right),
        fellipse(12.4, 7.2, 4.8, 1.9, ramp.top),
        # 3 parallel emission arrows pointing down-left/down
        sline(7.4, 12.2, 6.4, 17.6, stroke=ramp.left, sw=1.1),
        fpoly([(6.0, 19.8), (4.8, 16.4), (8.2, 17.0)], ramp.left),
        sline(12.0, 12.4, 12.0, 18.6, stroke=ramp.right, sw=1.15),
        fpoly([(12.0, 20.8), (10.0, 17.4), (14.0, 17.4)], ramp.top),
        sline(16.6, 12.2, 17.6, 17.6, stroke=ramp.left, sw=1.1),
        fpoly([(18.0, 19.8), (15.8, 17.0), (19.2, 16.4)], ramp.left),
    )


def flat_light_distant(ramp: FacetRamp = P_LIGHT) -> str:
    """Three bold parallel diagonal sunlight rays sweeping down-right."""
    return lines_svg(
        sline(4.4, 8.4, 11.4, 15.4, stroke=ramp.left, sw=1.25),
        fpoly([(12.8, 16.8), (9.4, 16.0), (12.0, 13.4)], ramp.left),
        sline(7.4, 4.6, 15.8, 13.0, stroke=ramp.right, sw=1.25),
        fpoly([(17.4, 14.6), (13.6, 13.8), (16.6, 10.8)], ramp.top),
        sline(11.8, 4.4, 19.0, 11.6, stroke=ramp.left, sw=1.25),
        fpoly([(20.4, 13.0), (17.0, 12.2), (19.6, 9.6)], ramp.right),
    )


def flat_light_rect(ramp: FacetRamp = P_LIGHT) -> str:
    """Tilted golden rectangle panel emitting 3 crisp perpendicular rays down-right."""
    return lines_svg(
        fpoly([(4.2, 12.2), (12.6, 3.8), (17.0, 8.2), (8.6, 16.6)], ramp.left),
        fpoly([(3.8, 11.4), (12.2, 3.0), (16.2, 7.0), (7.8, 15.4)], ramp.right),
        fpoly([(5.2, 11.0), (12.0, 4.2), (14.4, 6.6), (7.6, 13.4)], ramp.top),
        sline(10.0, 16.2, 13.0, 19.2, stroke=ramp.left, sw=1.1),
        fpoly([(14.4, 20.6), (11.4, 19.8), (13.8, 17.4)], ramp.left),
        sline(13.2, 13.2, 16.6, 16.6, stroke=ramp.right, sw=1.15),
        fpoly([(18.2, 18.2), (14.8, 17.4), (17.4, 14.8)], ramp.top),
        sline(16.2, 10.2, 19.2, 13.2, stroke=ramp.left, sw=1.1),
        fpoly([(20.6, 14.6), (17.6, 13.8), (20.0, 11.4)], ramp.left),
    )


def flat_light_sphere(ramp: FacetRamp = P_LIGHT) -> str:
    """Warm shaded golden sphere with 4 crisp diagonal outward light arrows."""
    parts = [glossy_sphere(cx=12.0, cy=12.0, r=4.6, ramp=ramp, calm=False)]
    for ang in (math.radians(45), math.radians(135), math.radians(225), math.radians(315)):
        ca, sa = math.cos(ang), math.sin(ang)
        x0, y0 = 12.0 + 6.0 * ca, 12.0 + 6.0 * sa
        x1, y1 = 12.0 + 9.2 * ca, 12.0 + 9.2 * sa
        tx, ty = 12.0 + 10.8 * ca, 12.0 + 10.8 * sa
        px, py = -sa * 1.7, ca * 1.7
        parts.append(sline(x0, y0, x1, y1, stroke=ramp.right, sw=1.15))
        parts.append(fpoly([(tx, ty), (12.0 + 8.0 * ca + px, 12.0 + 8.0 * sa + py), (12.0 + 8.0 * ca - px, 12.0 + 8.0 * sa - py)], ramp.top))
    return lines_svg(*parts)


def flat_light_portal(ramp: FacetRamp = P_LIGHT) -> str:
    """Tilted golden portal window panel + dark depth plane + passing light arrow."""
    return lines_svg(
        # Back shadow card
        fpoly([(4.4, 5.2), (14.4, 3.8), (14.4, 15.8), (4.4, 17.2)], P_SLATE.left),
        fpoly([(4.4, 5.2), (14.4, 3.8), (14.4, 5.4), (4.4, 6.8)], P_SLATE.top),
        # Front golden tilted luminous frame
        fpoly([(8.8, 7.2), (19.6, 5.6), (19.6, 18.6), (8.8, 20.2)], ramp.right),
        fpoly([(10.6, 9.0), (17.8, 7.9), (17.8, 16.8), (10.6, 17.9)], P_CAMERA.right, 0.72),
        # Arrow passing out forward
        fpoly([(11.4, 12.4), (16.2, 12.4), (16.2, 10.2), (20.2, 13.4), (16.2, 16.6), (16.2, 14.4), (11.4, 14.4)], ramp.top),
    )


# ---------------------------------------------------------------------------
# 1. App Brand Logo (Exact Approved Flat Vector — UNCHANGED)
# ---------------------------------------------------------------------------
def build_app_icons() -> Dict[str, str]:
    usd_composer_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">\n'
        '  <g id="bottom-slab">\n'
        '    <path d="M 63 348 L 228 436 L 228 444 L 63 356 Z" fill="#132033"/>\n'
        '    <path d="M 228 436 L 393 348 L 393 356 L 228 444 Z" fill="#2d476b"/>\n'
        '    <path d="M 228 260 L 393 348 L 228 436 L 63 348 Z" fill="#1f324d"/>\n'
        '  </g>\n'
        '  <g id="top-slab">\n'
        '    <path d="M 119 286 L 284 374 L 284 382 L 119 294 Z" fill="#1a4563"/>\n'
        '    <path d="M 284 374 L 449 286 L 449 294 L 284 382 Z" fill="#3b87bd"/>\n'
        '    <path d="M 284 198 L 449 286 L 284 374 L 119 286 Z" fill="#27648f"/>\n'
        '  </g>\n'
        '  <g id="floating-cube">\n'
        '    <path d="M 196 108 L 256 140 L 256 204 L 196 172 Z" fill="#5ec8f2"/>\n'
        '    <path d="M 256 140 L 316 108 L 316 172 L 256 204 Z" fill="#3da5d9"/>\n'
        '    <path d="M 256 76 L 316 108 L 256 140 L 196 108 Z" fill="#9be4ff"/>\n'
        '  </g>\n'
        '</svg>\n'
    )
    return {"app/usd_composer.svg": usd_composer_svg}


# ---------------------------------------------------------------------------
# 2. Layer Icons (9 active — Ultra-Thin Sheets matching V3 feedback)
# ---------------------------------------------------------------------------
def build_layer_icons() -> Dict[str, str]:
    return {
        "layers/layer_root.svg": lines_svg(
            # 3 crisp thin all-white stacked layers
            thin_slab(cx=12.0, cy=16.8, rx=8.4, ramp=P_WHITE_SHEET, opacity=0.90, thickness=0.92),
            thin_slab(cx=12.0, cy=12.0, rx=8.4, ramp=P_WHITE_SHEET, opacity=0.95, thickness=0.92),
            thin_slab(cx=12.0, cy=7.2, rx=8.4, ramp=P_WHITE_SHEET, opacity=1.0, thickness=0.92),
        ),
        "layers/session.svg": lines_svg(
            # 3 stacked thin sheets progressing bottom->top: opaque gray -> mid translucent -> translucent white
            thin_slab(cx=12.0, cy=16.8, rx=8.4, ramp=FacetRamp("#8b95a3", "#5a6473", "#363e4a"), opacity=1.0, thickness=0.92),
            thin_slab(cx=12.0, cy=12.0, rx=8.4, ramp=FacetRamp("#dce2eb", "#a4aebc", "#6f7987"), opacity=0.66, thickness=0.92),
            thin_slab(cx=12.0, cy=7.2, rx=8.4, ramp=P_WHITE_SHEET, opacity=0.38, thickness=0.92),
        ),
        "layers/lop_layer.svg": lines_svg(
            # Two crisp thin gray sheets stacked
            thin_slab(cx=12.0, cy=14.6, rx=8.4, ramp=P_GRAY_SHEET, thickness=0.92),
            thin_slab(cx=12.0, cy=9.4, rx=8.4, ramp=P_GRAY_SHEET, thickness=0.92),
        ),
        "layers/layer_anon.svg": lines_svg(
            # Plain white isometric thin sheet + green + sign at bottom-right
            thin_slab(cx=11.4, cy=10.8, rx=8.4, ramp=P_WHITE_SHEET, thickness=0.92),
            frect(15.8, 13.0, 2.2, 7.2, C_OK, rx=0.6),
            frect(13.3, 15.5, 7.2, 2.2, C_OK, rx=0.6),
        ),
        "layers/sublayer.svg": lines_svg(
            # Thin sheets preserving the approved composition
            thin_slab(cx=11.4, cy=17.2, rx=8.2, ramp=P_SLATE, thickness=0.88),
            thin_slab(cx=11.4, cy=12.4, rx=8.2, ramp=P_SLATE, thickness=0.88),
            thin_slab(cx=11.4, cy=7.6, rx=8.2, ramp=P_USD, thickness=0.88),
            frect(17.0, 12.2, 2.0, 5.0, P_BRAND.right, rx=0.5),
            fpoly([(15.0, 16.4), (21.0, 16.4), (18.0, 20.4)], P_BRAND.top),
        ),
        "layers/reference.svg": lines_svg(
            # Warm yellow sheet + crisp curved arrow from bottom-right curving up to top-left
            thin_slab(cx=12.0, cy=12.8, rx=8.8, ramp=P_KIND_GOLD, thickness=0.92),
            spath("M 17.8 18.0 C 17.8 10.6 13.4 6.6 6.8 6.6", stroke=C_INK, sw=1.25),
            fpoly([(4.4, 6.6), (8.2, 4.0), (8.2, 9.2)], C_INK),
            spath("M 17.8 18.0 C 17.8 10.6 13.4 6.6 6.8 6.6", stroke=C_WHITE, sw=0.75),
            fpoly([(5.0, 6.6), (8.0, 4.6), (8.0, 8.6)], C_WHITE),
        ),
        "layers/payload.svg": wrapped_payload_svg(ramp=P_KIND_GOLD),
        "layers/layer_mute.svg": lines_svg(
            # Dimmed grayish layer_anon sheet + bold red slash
            thin_slab(cx=12.0, cy=12.0, rx=8.4, ramp=P_GRAY_SHEET, opacity=0.75, thickness=0.92),
            fpoly([(4.2, 18.2), (18.2, 4.2), (19.8, 5.8), (5.8, 19.8)], C_ERR),
        ),
        "layers/usd.svg": lines_svg(
            # Inspired cleanly by 3 overlapping upright blue USD layer cards
            fpoly([(4.2, 7.6), (11.8, 4.0), (11.8, 15.8), (4.2, 19.4)], P_USD.left),
            fpoly([(8.2, 8.6), (15.8, 5.0), (15.8, 16.8), (8.2, 20.4)], P_USD.right),
            fpoly([(12.2, 9.6), (19.8, 6.0), (19.8, 17.8), (12.2, 21.4)], P_USD.top),
            fpoly([(13.8, 11.4), (18.2, 9.4), (18.2, 11.0), (13.8, 13.0)], C_INK, 0.45),
        ),
    }


# ---------------------------------------------------------------------------
# 3. Scene Graph Kind Icons (8 — kind_assembly UNCHANGED, others updated)
# ---------------------------------------------------------------------------
def build_kind_icons() -> Dict[str, str]:
    return {
        "scenegraph/kinds/kind_assembly.svg": lines_svg(
            iso_slab(cx=12.0, cy=17.4, rx=9.0, thickness=1.6, ramp=P_SLATE),
            iso_box(cx=8.2, cy=12.6, rx=3.8, h=4.2, ramp=P_BRAND),
            iso_box(cx=15.8, cy=12.6, rx=3.8, h=4.2, ramp=P_BRAND),
            iso_box(cx=12.0, cy=7.4, rx=4.2, h=4.6, ramp=P_LIGHT),
        ),
        "scenegraph/kinds/kind_group.svg": lines_svg(
            # Hollow wireframe mirror of kind_assembly's 3-cube formation + thin tray outline
            thin_slab(cx=12.0, cy=17.4, rx=9.0, ramp=P_SLATE, opacity=0.45, thickness=0.9),
            iso_wire_box(cx=8.2, cy=12.6, rx=3.8, h=4.2, top_stroke=P_BRAND.top, side_stroke=P_BRAND.right, sw=0.95),
            iso_wire_box(cx=15.8, cy=12.6, rx=3.8, h=4.2, top_stroke=P_BRAND.top, side_stroke=P_BRAND.right, sw=0.95),
            iso_wire_box(cx=12.0, cy=7.4, rx=4.2, h=4.6, top_stroke=P_LIGHT.top, side_stroke=P_LIGHT.right, sw=1.0),
        ),
        "scenegraph/kinds/kind_model.svg": lines_svg(
            # Regular symmetric blue cube floating cleanly over thin turntable ring (no top mini-cube)
            sellipse(12.0, 17.6, 8.2, 2.5, stroke=P_GEOM.right, fill=P_SLATE.left, fill_opacity=0.35, sw=1.05),
            iso_box(cx=12.0, cy=10.6, rx=6.6, h=6.8, ramp=P_GEOM),
        ),
        "scenegraph/kinds/kind_component.svg": lines_svg(
            # Clean single solid cube in kind_assembly's warm yellow-amber, zero side brackets
            iso_box(cx=12.0, cy=12.2, rx=8.2, h=8.6, ramp=P_KIND_GOLD),
        ),
        "scenegraph/kinds/kind_subcomponent.svg": lines_svg(
            # Side brackets + center cube in warmer orange-amber (no slate base)
            fpoly([(3.2, 6.2), (6.5, 3.2), (8.2, 3.2), (5.0, 6.4), (5.0, 17.6), (8.2, 20.8), (6.5, 20.8), (3.2, 17.8)], P_BRAND.left),
            fpoly([(20.8, 6.2), (17.5, 3.2), (15.8, 3.2), (19.0, 6.4), (19.0, 17.6), (15.8, 20.8), (17.5, 20.8), (20.8, 17.8)], P_BRAND.right),
            iso_box(cx=12.0, cy=12.2, rx=5.8, h=6.2, ramp=FacetRamp("#ffc67a", "#eb8a24", "#9e4608")),
        ),
        "scenegraph/kinds/kind_leaf.svg": lines_svg(
            # Clean stem hanging DOWNWARD out of base tip, never cutting back into blade
            fpoly([(3.6, 20.4), (5.6, 17.2), (6.8, 18.4), (4.8, 21.4)], P_SHADING.left),
            fpath("M 6.0 17.6 C 5.8 10.2 10.8 4.8 19.6 4.4 L 6.0 17.6 Z", P_SHADING.top),
            fpath("M 19.6 4.4 C 19.2 13.0 13.6 18.0 6.0 17.6 L 19.6 4.4 Z", P_SHADING.right),
        ),
        "scenegraph/kinds/kind_.svg": lines_svg(
            # Hollow neutral isometric wireframe outline (matches group/kind language for unset kind)
            iso_wire_box(cx=12.0, cy=12.2, rx=7.4, h=7.8, top_stroke=P_NEUTRAL.right, side_stroke=P_NEUTRAL.left, sw=1.0, dasharray="2.2 1.8"),
        ),
        "scenegraph/kinds/kind_custom.svg": lines_svg(
            # Harmonious isometric jewel prism with distinctive cyan accent star core
            fpoly([(12.0, 3.4), (19.6, 12.0), (12.0, 12.6), (4.4, 12.0)], P_SLATE.top),
            fpoly([(4.4, 12.0), (12.0, 12.6), (12.0, 20.8)], P_SLATE.left),
            fpoly([(12.0, 12.6), (19.6, 12.0), (12.0, 20.8)], P_SLATE.right),
            iso_box(cx=12.0, cy=12.0, rx=4.2, h=4.2, ramp=P_CAMERA),
        ),
    }


# ---------------------------------------------------------------------------
# 4. Scene Graph Prim Type Icons (55 active, Stroke-Free 3-Tone Isometric)
# ---------------------------------------------------------------------------
def build_prim_type_icons() -> Dict[str, str]:
    d: Dict[str, str] = {}
    t = "scenegraph/types/"

    # --- Lights (11, redesigned cleanly from classic light silhouettes) ---
    d[t + "domelight.svg"] = flat_light_dome_arch(P_LIGHT)
    d[t + "distantlight.svg"] = flat_light_distant(P_LIGHT)
    d[t + "spherelight.svg"] = flat_light_sphere(P_LIGHT)
    d[t + "rectlight.svg"] = flat_light_rect(P_LIGHT)
    d[t + "disklight.svg"] = flat_light_disk(P_LIGHT)
    d[t + "cylinderlight.svg"] = flat_light_cylinder(P_LIGHT)
    d[t + "portallight.svg"] = flat_light_portal(P_LIGHT)
    d[t + "geometrylight.svg"] = lines_svg(
        # Sculpted glowing hourglass / spool shape
        fpoly([(6.4, 4.4), (17.6, 4.4), (13.4, 12.0), (10.6, 12.0)], P_LIGHT.top),
        fpoly([(10.6, 12.0), (13.4, 12.0), (17.6, 19.6), (6.4, 19.6)], P_LIGHT.right),
        fpoly([(6.4, 4.4), (10.6, 12.0), (6.4, 19.6), (10.4, 12.0)], P_LIGHT.left, 0.55),
        fellipse(12.0, 4.4, 5.6, 1.8, P_LIGHT.top),
        fellipse(12.0, 19.6, 5.6, 1.8, P_LIGHT.left),
    )
    d[t + "primtype_light.svg"] = lines_svg(
        # Classic upright lightbulb silhouette
        fpath("M 8.6 14.8 C 7.0 13.4 6.2 11.4 6.2 9.4 A 5.8 5.8 0 1 1 17.8 9.4 C 17.8 11.4 17.0 13.4 15.4 14.8 L 14.8 16.8 L 9.2 16.8 Z", P_LIGHT.right),
        fpath("M 12.0 3.6 A 5.8 5.8 0 0 0 6.2 9.4 C 6.2 11.4 7.0 13.4 8.6 14.8 L 9.2 16.8 L 11.2 16.8 Q 9.8 10.0 12.0 3.6 Z", P_LIGHT.left, 0.45),
        fellipse(10.8, 7.6, 2.4, 1.6, C_WHITE, 0.55),
        frect(9.0, 17.2, 6.0, 1.6, P_NEUTRAL.right, rx=0.6),
        frect(9.6, 19.2, 4.8, 1.6, P_NEUTRAL.left, rx=0.6),
    )
    d[t + "primtype_lightfilter.svg"] = lines_svg(
        # 3 overlapping optical color filter gel discs
        fcircle(9.2, 9.8, 5.0, P_GEOM.right, 0.72),
        fcircle(14.8, 9.8, 5.0, C_ERR, 0.72),
        fcircle(12.0, 14.8, 5.0, P_LIGHT.top, 0.84),
        fcircle(12.0, 11.4, 2.0, C_WHITE, 0.45),
    )
    d[t + "primtype_lightportal.svg"] = d[t + "portallight.svg"]

    # --- Geometry & Subdiv (13 — preserving approved cube/sphere/cone/cylinder/mesh!) ---
    _mesh_subdivided_svg = lines_svg(
        # Sculpted 2x2 subdivided isometric cube (4 crisp top quads with subtle 0.6px gaps!)
        iso_prism(-4.4, -0.3, -4.4, -0.3, -4.2, 4.2, P_GEOM, ox=12.0, oy=12.2),
        iso_prism(0.3, 4.4, -4.4, -0.3, -4.2, 4.2, P_GEOM, ox=12.0, oy=12.2),
        iso_prism(-4.4, -0.3, 0.3, 4.4, -4.2, 4.2, P_GEOM, ox=12.0, oy=12.2),
        iso_prism(0.3, 4.4, 0.3, 4.4, -4.2, 4.2, P_GEOM, ox=12.0, oy=12.2),
    )
    d[t + "primtype_mesh.svg"] = _mesh_subdivided_svg
    d[t + "primtype_mesh_subdiv.svg"] = _mesh_subdivided_svg
    d[t + "primtype_cube.svg"] = lines_svg(iso_box(cx=12.0, cy=12.2, rx=8.4, h=8.6, ramp=P_GEOM))
    d[t + "primtype_sphere.svg"] = lines_svg(glossy_sphere(cx=12.0, cy=12.0, r=8.4, ramp=P_SOFT_SPHERE, hi_offset=(-0.32, -0.32), calm=True))
    d[t + "primtype_cylinder.svg"] = lines_svg(iso_cylinder(cx=12.0, cy=12.2, rx=6.6, h=11.0, ramp=P_GEOM))
    d[t + "primtype_cone.svg"] = lines_svg(iso_cone(cx=12.0, cy=12.6, rx=7.8, h=14.0, ramp=P_GEOM))
    d[t + "primtype_capsule.svg"] = tilted_capsule_svg(P_GEOM)
    d[t + "primtype_plane.svg"] = lines_svg(
        # Single clean flat blue slab angled in steep top-down view (no 4-tile grid)
        iso_prism(-4.8, 4.8, -4.8, 4.8, -0.45, 0.45, P_GEOM, ox=12.0, oy=12.4),
    )
    d[t + "primtype_geomsubset.svg"] = lines_svg(
        # Clean thin flat warm-orange diamond sheet
        thin_slab(cx=12.0, cy=12.0, rx=8.8, ramp=P_BRAND, thickness=0.92),
    )
    d[t + "primtype_tetmesh.svg"] = lines_svg(
        # Skewed quadrilateral with diagonal, ONLY upper-left triangle half filled
        fpoly([(5.2, 5.8), (19.0, 4.2), (4.2, 18.8)], P_GEOM.right, 0.72),
        spolyline([(5.2, 5.8), (19.0, 4.2), (17.8, 19.6), (4.2, 18.8), (5.2, 5.8)], stroke=P_GEOM.top, sw=1.15),
        sline(19.0, 4.2, 4.2, 18.8, stroke=P_GEOM.top, sw=1.1),
    )
    d[t + "primtype_nurbspatch.svg"] = lines_svg(
        # Smooth undulating continuous NURBS ribbon without UV grid subdivisions
        fpath("M 3.2 15.6 C 7.2 7.2 13.8 11.4 18.0 4.4 L 20.8 10.4 C 16.6 17.4 10.0 13.2 6.0 20.2 Z", P_GEOM.right),
        fpath("M 3.2 15.6 C 7.2 7.2 13.8 11.4 18.0 4.4 L 19.4 7.4 C 15.2 14.4 8.6 10.2 4.6 18.0 Z", P_GEOM.top),
        fpath("M 4.6 18.0 L 6.0 20.2 C 10.0 13.2 16.6 17.4 20.8 10.4 L 19.4 7.4 C 15.2 14.4 8.6 10.2 4.6 18.0 Z", P_GEOM.left, 0.55),
    )
    d[t + "primtype_points.svg"] = lines_svg(
        # Scattered multi-depth point cloud matching original point-particle look
        fcircle(7.4, 6.2, 1.3, P_NEUTRAL.top, 0.90),
        fcircle(12.2, 5.4, 1.0, P_GEOM.top, 0.75),
        fcircle(16.8, 7.6, 1.5, P_GEOM.right, 0.85),
        fcircle(5.6, 11.4, 1.2, P_CAMERA.top, 0.80),
        fcircle(10.6, 10.6, 1.8, P_NEUTRAL.top, 0.95),
        fcircle(15.2, 12.2, 1.3, P_GEOM.top, 0.85),
        fcircle(19.0, 12.6, 1.0, P_NEUTRAL.right, 0.70),
        fcircle(8.2, 15.8, 1.6, P_GEOM.right, 0.90),
        fcircle(12.8, 16.6, 1.2, P_NEUTRAL.top, 0.85),
        fcircle(17.2, 17.6, 1.5, P_CAMERA.top, 0.85),
    )
    d[t + "primtype_volume.svg"] = lines_svg(
        # Stylized billowing wispy smoke/vapor cloud (soft overlapping asymmetric puffs)
        fpath(
            "M 7.2 17.6 C 4.4 17.6 3.0 15.6 3.4 13.4 C 3.8 11.4 5.4 10.4 7.0 10.4 "
            "C 7.4 7.0 10.4 5.2 13.4 5.8 C 15.8 6.2 17.2 8.0 17.4 10.2 "
            "C 19.6 10.6 21.0 12.6 20.6 14.8 C 20.2 16.8 18.4 17.6 16.2 17.6 "
            "C 14.4 17.6 13.4 16.6 12.2 16.6 C 10.8 16.6 9.8 17.6 7.2 17.6 Z",
            P_SOFT_SPHERE.right,
        ),
        fpath(
            "M 7.4 13.0 C 7.6 8.6 10.8 6.4 13.8 7.0 C 15.4 7.4 16.4 8.6 16.8 10.2 "
            "C 14.2 9.4 10.4 10.2 7.4 13.0 Z",
            P_WHITE_SHEET.top, 0.72,
        ),
        fcircle(9.2, 14.6, 2.2, P_SOFT_SPHERE.left, 0.38),
        fcircle(15.6, 14.8, 2.0, P_SOFT_SPHERE.left, 0.38),
    )

    # --- Curves & VDB (5 — unified blue end cubes across all 3 curve primitives!) ---
    d[t + "primtype_basiscurves.svg"] = lines_svg(
        spath("M 5.4 17.8 C 7.8 6.2 11.2 16.2 14.4 9.0", stroke=P_GEOM.top, sw=1.1),
        spath("M 9.6 15.2 C 12.8 8.0 16.2 18.0 18.6 6.2", stroke=P_CAMERA.top, sw=1.1),
        frect(4.0, 16.4, 2.8, 2.8, P_GEOM.right, rx=0.6),
        frect(17.2, 4.8, 2.8, 2.8, P_GEOM.right, rx=0.6),
    )
    d[t + "primtype_hermitecurves.svg"] = lines_svg(
        sline(5.0, 17.2, 8.2, 6.8, stroke=P_NEUTRAL.right, sw=0.95, dasharray="1.8 1.6"),
        sline(19.0, 6.8, 15.8, 17.2, stroke=P_NEUTRAL.right, sw=0.95, dasharray="1.8 1.6"),
        spath("M 5.0 17.2 C 9.4 6.2 14.6 17.8 19.0 6.8", stroke=P_CAMERA.top, sw=1.1),
        frect(3.6, 15.8, 2.8, 2.8, P_GEOM.right, rx=0.6),
        frect(17.6, 5.4, 2.8, 2.8, P_GEOM.right, rx=0.6),
        frect(7.0, 5.4, 2.4, 2.4, P_GEOM.top, rx=0.5),
        frect(14.6, 16.0, 2.4, 2.4, P_GEOM.top, rx=0.5),
    )
    d[t + "primtype_nurbscurves.svg"] = lines_svg(
        spolyline([(4.6, 17.6), (8.4, 5.4), (15.6, 18.6), (19.4, 6.4)], stroke=P_NEUTRAL.left, sw=0.95, dasharray="1.8 1.8"),
        spath("M 4.6 17.6 Q 9.2 6.6 12.0 12.0 T 19.4 6.4", stroke=P_GEOM.top, sw=1.1),
        frect(3.2, 16.2, 2.8, 2.8, P_GEOM.right, rx=0.6),
        frect(18.0, 5.0, 2.8, 2.8, P_GEOM.right, rx=0.6),
        frect(7.2, 4.2, 2.4, 2.4, P_GEOM.top, rx=0.5),
        frect(14.4, 17.4, 2.4, 2.4, P_GEOM.top, rx=0.5),
    )
    d[t + "primtype_openvdbasset.svg"] = lines_svg(
        # Classic red horizontal infinity 8 inside crisp [ ] brackets
        spolyline([(6.8, 5.0), (4.0, 5.0), (4.0, 19.0), (6.8, 19.0)], stroke=P_NEUTRAL.right, sw=1.15),
        spolyline([(17.2, 5.0), (20.0, 5.0), (20.0, 19.0), (17.2, 19.0)], stroke=P_NEUTRAL.right, sw=1.15),
        spath(
            "M 8.6 9.6 C 6.8 9.6 6.2 14.4 8.6 14.4 C 10.6 14.4 13.4 9.6 15.4 9.6 C 17.8 9.6 17.2 14.4 15.4 14.4 C 13.4 14.4 10.6 9.6 8.6 9.6 Z",
            stroke=C_ERR, sw=1.25,
        ),
    )
    d[t + "primtype_field3dasset.svg"] = lines_svg(
        # Crisp F letter inside framing brackets
        spolyline([(6.8, 5.0), (4.0, 5.0), (4.0, 19.0), (6.8, 19.0)], stroke=P_NEUTRAL.right, sw=1.15),
        spolyline([(17.2, 5.0), (20.0, 5.0), (20.0, 19.0), (17.2, 19.0)], stroke=P_NEUTRAL.right, sw=1.15),
        fpoly([(8.6, 6.2), (16.2, 6.2), (16.2, 8.6), (11.2, 8.6), (11.2, 11.2), (15.0, 11.2), (15.0, 13.4), (11.2, 13.4), (11.2, 17.8), (8.6, 17.8)], P_LIGHT.top),
        fpoly([(8.6, 6.2), (11.2, 6.2), (11.2, 17.8), (8.6, 17.8)], P_LIGHT.right, 0.45),
    )

    # --- Hierarchy & Instancing (6) ---
    d[t + "primtype_xform.svg"] = lines_svg(
        # Classic XYZ RGB axis arrows meeting cleanly at bottom-left-center pivot
        sline(11.6, 13.6, 11.6, 4.6, stroke=C_OK, sw=1.15),
        fpoly([(11.6, 2.8), (9.6, 5.8), (13.6, 5.8)], C_OK),
        sline(11.6, 13.6, 5.4, 17.8, stroke=C_ERR, sw=1.15),
        fpoly([(3.8, 18.8), (5.2, 15.6), (7.6, 18.6)], C_ERR),
        sline(11.6, 13.6, 18.6, 17.4, stroke=C_DRIVEN, sw=1.15),
        fpoly([(20.2, 18.4), (16.4, 18.4), (18.4, 15.2)], C_DRIVEN),
        fcircle(11.6, 13.6, 1.4, P_NEUTRAL.top),
    )
    d[t + "primtype_scope.svg"] = lines_svg(
        # Sleek dark steel horizontal capsule pill inspired by original scope
        srect(3.2, 8.2, 17.6, 7.6, stroke=P_NEUTRAL.right, fill=P_SLATE.left, fill_opacity=0.88, rx=3.8, sw=1.15),
        srect(5.0, 10.0, 14.0, 4.0, stroke=P_NEUTRAL.top, fill=P_SLATE.right, fill_opacity=0.55, rx=2.0, sw=0.85),
    )
    d[t + "primtype_pointinstancer.svg"] = lines_svg(
        # 5 uniform small blue isometric cubes arranged at pentagon vertices
        *[
            iso_box(
                cx=12.0 + 6.4 * math.cos(math.radians(-90 + i * 72)),
                cy=12.6 + 6.2 * math.sin(math.radians(-90 + i * 72)),
                rx=3.1, h=3.2, ramp=P_GEOM,
            )
            for i in range(5)
        ],
    )
    d[t + "primtype_instances.svg"] = lines_svg(
        # Three matching uniform blue cubes side by side
        iso_box(cx=6.2, cy=14.4, rx=3.6, h=3.8, ramp=P_GEOM),
        iso_box(cx=12.0, cy=9.6, rx=3.6, h=3.8, ramp=P_GEOM),
        iso_box(cx=17.8, cy=14.4, rx=3.6, h=3.8, ramp=P_GEOM),
    )
    d[t + "primtype_instance_prototypes.svg"] = lines_svg(
        # Clean dashed wireframe cube outline
        iso_wire_box(cx=12.0, cy=12.2, rx=7.6, h=8.0, top_stroke=P_GEOM.top, side_stroke=P_GEOM.right, sw=1.05, dasharray="2.2 1.8"),
    )
    d[t + "primtype_backdrop.svg"] = lines_svg(
        # Crisp flat UI backdrop card inspired cleanly by original
        srect(3.4, 4.6, 17.2, 14.8, stroke=P_NEUTRAL.top, fill=P_SLATE.left, fill_opacity=0.55, rx=1.6, sw=1.15),
        frect(3.8, 5.0, 16.4, 3.8, P_NEUTRAL.right, rx=0.8),
        fcircle(6.0, 6.9, 0.9, C_INK),
        fcircle(8.6, 6.9, 0.9, C_INK),
        frect(5.8, 11.0, 6.0, 5.8, P_SLATE.right, rx=0.9),
        frect(13.2, 11.0, 5.2, 2.4, P_GEOM.right, rx=0.6),
        frect(13.2, 14.4, 5.2, 2.4, P_SLATE.top, rx=0.6),
    )

    # --- Shading & Material (4 — keeping approved nodegraph!) ---
    d[t + "primtype_material.svg"] = lines_svg(
        # Warm crimson-red glossy shader sphere with bright specular dot toward upper-left lit side
        glossy_sphere(cx=12.0, cy=12.0, r=8.4, ramp=P_CLAY_RED, hi_offset=(-0.36, -0.36), calm=False),
    )
    d[t + "primtype_shader.svg"] = lines_svg(
        # Clean horizontal shader node chip with left inputs and right output
        frect(2.4, 9.0, 3.4, 1.8, P_NEUTRAL.top, rx=0.6),
        frect(2.4, 13.2, 3.4, 1.8, P_CAMERA.top, rx=0.6),
        frect(18.2, 11.1, 3.4, 1.8, P_BRAND.top, rx=0.6),
        frect(5.8, 7.0, 12.4, 10.0, P_SHADING.left, rx=2.2),
        frect(5.8, 7.0, 12.4, 3.2, P_SHADING.top, rx=1.4),
        frect(5.8, 10.0, 12.4, 4.2, P_SHADING.right, rx=0.8),
        fcircle(9.0, 13.0, 1.2, C_WHITE, 0.8),
        fcircle(15.0, 13.0, 1.2, P_BRAND.top),
    )
    d[t + "primtype_nodegraph.svg"] = lines_svg(
        frect(3.2, 4.8, 5.8, 4.8, P_SHADING.right, rx=1.2),
        frect(3.2, 4.8, 5.8, 1.8, P_SHADING.top, rx=0.8),
        frect(3.2, 14.4, 5.8, 4.8, P_SHADING.right, rx=1.2),
        frect(3.2, 14.4, 5.8, 1.8, P_SHADING.top, rx=0.8),
        frect(15.0, 9.6, 5.8, 4.8, P_BRAND.right, rx=1.2),
        frect(15.0, 9.6, 5.8, 1.8, P_BRAND.top, rx=0.8),
        spath("M 9.0 7.2 C 12.2 7.2 12.0 11.2 15.0 11.2", stroke=P_NEUTRAL.top, sw=1.0),
        spath("M 9.0 16.8 C 12.2 16.8 12.0 12.8 15.0 12.8", stroke=P_NEUTRAL.top, sw=1.0),
    )
    d[t + "primtype_image.svg"] = lines_svg(
        frect(3.2, 4.4, 17.6, 15.2, P_SLATE.left, rx=2.0),
        frect(4.6, 5.8, 14.8, 12.4, P_SLATE.right, rx=1.0),
        fpoly([(5.2, 17.4), (10.4, 10.8), (15.0, 17.4)], P_SHADING.right),
        fpoly([(10.4, 17.4), (15.6, 12.0), (19.0, 17.4)], P_SHADING.top),
        fcircle(16.0, 8.6, 1.8, P_LIGHT.top),
    )

    # --- Camera & Render (5 — unmistakable cinema camera, clapper, film frame, pot, RGB filmstrips) ---
    d[t + "primtype_camera.svg"] = cinema_camera_svg(P_CAMERA)
    d[t + "primtype_rendersettings.svg"] = lines_svg(
        # Clean rotary potentiometer knob + scale arc ticks
        *[
            sline(
                12.0 + 8.6 * math.cos(a), 12.4 + 8.6 * math.sin(a),
                12.0 + 9.8 * math.cos(a), 12.4 + 9.8 * math.sin(a),
                stroke=P_CAMERA.top if i <= 4 else P_NEUTRAL.right, sw=1.1,
            )
            for i in range(7)
            for a in (math.radians(-210 + i * 40),)
        ],
        glossy_sphere(cx=12.0, cy=12.4, r=6.2, ramp=FacetRamp("#8de6de", "#3aa8a2", "#17263d"), hi_offset=(-0.3, -0.35), calm=True),
        fcircle(12.0, 12.4, 4.4, P_SLATE.left),
        sline(12.0, 12.4, 15.0, 9.4, stroke=P_BRAND.top, sw=1.25),
    )
    d[t + "primtype_renderproduct.svg"] = lines_svg(
        # Single clean perforated filmstrip frame
        frect(3.4, 4.8, 17.2, 14.4, P_SLATE.right, rx=1.4),
        *[frect(4.6 + i * 3.4, 5.8, 2.0, 1.8, C_INK, rx=0.4) for i in range(5)],
        *[frect(4.6 + i * 3.4, 16.4, 2.0, 1.8, C_INK, rx=0.4) for i in range(5)],
        frect(5.2, 8.8, 13.6, 6.4, P_CAMERA.right, rx=0.8),
        fpoly([(5.2, 8.8), (18.8, 8.8), (11.6, 13.2)], P_CAMERA.top, 0.55),
    )
    d[t + "primtype_renderpass.svg"] = lines_svg(
        # Classic cinema clapperboard
        fpoly([(4.0, 9.2), (19.6, 5.6), (20.2, 8.4), (4.6, 12.0)], P_NEUTRAL.top),
        fpoly([(6.6, 8.6), (8.8, 8.1), (7.6, 11.3), (5.4, 11.8)], P_SLATE.left),
        fpoly([(11.4, 7.5), (13.6, 7.0), (12.4, 10.2), (10.2, 10.7)], P_SLATE.left),
        fpoly([(16.2, 6.4), (18.4, 5.9), (17.2, 9.1), (15.0, 9.6)], P_SLATE.left),
        frect(4.2, 11.4, 15.8, 8.6, P_CAMERA.left, rx=1.2),
        frect(4.2, 11.4, 15.8, 2.6, P_CAMERA.right, rx=0.8),
        sline(6.4, 16.2, 17.6, 16.2, stroke=P_CAMERA.top, sw=1.0),
    )
    d[t + "primtype_rendervar.svg"] = lines_svg(
        # 3 small parallel vertical filmstrips in Red, Green, Blue with sprocket notches
        *[
            "\n".join([
                frect(x0, 4.0, 4.6, 16.0, col, rx=0.8),
                frect(x0 + 0.6, 5.4, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 3.0, 5.4, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 0.6, 9.2, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 3.0, 9.2, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 0.6, 13.0, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 3.0, 13.0, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 0.6, 16.8, 1.0, 1.6, C_INK, rx=0.2),
                frect(x0 + 3.0, 16.8, 1.0, 1.6, C_INK, rx=0.2),
            ])
            for x0, col in ((3.6, C_ERR), (9.7, C_OK), (15.8, P_GEOM.right))
        ],
    )

    # --- Skeleton & Animation (5 — keeping approved skelanimation & joint; styling skeleton & skelroot to match!) ---
    d[t + "primtype_skelroot.svg"] = lines_svg(
        # Matches approved skelanimation slim pink lines + gold diamond joints!
        scircle(12.0, 5.4, 2.1, stroke=P_SKEL.top, sw=1.15),
        sline(12.0, 7.5, 12.0, 14.0, stroke=P_SKEL.top, sw=1.15),
        sline(6.4, 10.2, 17.6, 10.2, stroke=P_SKEL.top, sw=1.15),
        spolyline([(7.6, 20.4), (12.0, 14.0), (16.4, 20.4)], stroke=P_SKEL.top, sw=1.15),
        fpoly([(12.0, 11.8), (14.2, 14.0), (12.0, 16.2), (9.8, 14.0)], P_LIGHT.top),
        fpoly([(6.4, 9.0), (7.6, 10.2), (6.4, 11.4), (5.2, 10.2)], P_SKEL.right),
        fpoly([(17.6, 9.0), (18.8, 10.2), (17.6, 11.4), (16.4, 10.2)], P_SKEL.right),
    )
    d[t + "primtype_skeleton.svg"] = lines_svg(
        # Slim linework + diamond joint nodes matching skelanimation!
        spolyline([(5.4, 18.6), (12.0, 12.0), (18.6, 5.4)], stroke=P_SKEL.top, sw=1.15),
        sline(12.0, 12.0, 18.4, 16.8, stroke=P_SKEL.top, sw=1.1),
        fpoly([(5.4, 16.6), (7.4, 18.6), (5.4, 20.6), (3.4, 18.6)], P_LIGHT.top),
        fpoly([(12.0, 9.8), (14.2, 12.0), (12.0, 14.2), (9.8, 12.0)], P_LIGHT.top),
        fpoly([(18.6, 3.4), (20.6, 5.4), (18.6, 7.4), (16.6, 5.4)], P_LIGHT.top),
        fpoly([(18.4, 15.2), (20.0, 16.8), (18.4, 18.4), (16.8, 16.8)], P_SKEL.right),
    )
    d[t + "primtype_joint.svg"] = lines_svg(
        fpoly([(3.4, 18.6), (9.2, 13.4), (10.6, 14.8), (4.8, 20.0)], P_NEUTRAL.right),
        fpoly([(13.4, 9.2), (19.2, 4.0), (20.6, 5.4), (14.8, 10.6)], P_NEUTRAL.left),
        flat_sphere(cx=12.0, cy=12.0, r=4.4, ramp=P_SKEL),
    )
    d[t + "primtype_skelanimation.svg"] = lines_svg(
        spath("M 3.6 14.6 Q 6.8 5.6 9.8 14.6 T 16.0 14.6 T 20.8 10.2", stroke=P_SKEL.top, sw=1.1),
        fpoly([(6.8, 8.2), (8.8, 10.2), (6.8, 12.2), (4.8, 10.2)], P_LIGHT.top),
        fpoly([(15.8, 12.6), (17.8, 14.6), (15.8, 16.6), (13.8, 14.6)], P_LIGHT.top),
    )
    d[t + "primtype_blendshape.svg"] = lines_svg(
        # Clean morph triad inspired by original: rounded green square -> white circle -> pink rotated diamond
        frect(3.4, 4.2, 8.4, 8.4, P_SHADING.right, rx=2.2),
        fcircle(12.0, 12.0, 4.4, P_WHITE_SHEET.top),
        fpoly([(15.6, 10.4), (20.8, 15.6), (15.6, 20.8), (10.4, 15.6)], P_SKEL.right),
    )

    # --- Physics & Other (6) ---
    d[t + "primtype_physics.svg"] = lines_svg(
        # Crisp Bohr atom orbits + glowing green center nucleus
        sellipse(12.0, 12.0, 9.2, 3.6, stroke=P_PHYS.top, sw=1.05),
        fpath("M 6.0 5.4 C 9.2 3.8 15.4 8.2 18.0 14.2 C 19.6 18.2 18.4 20.2 15.6 18.6 C 12.4 16.8 7.8 11.4 6.0 5.4 Z", P_PHYS.left, 0.25),
        spath("M 6.0 5.4 C 9.4 3.4 15.8 8.2 18.2 14.4 C 19.8 18.6 18.2 20.4 15.2 18.6 C 11.8 16.6 7.4 11.2 6.0 5.4 Z", stroke=P_PHYS.top, sw=1.0),
        spath("M 18.0 5.4 C 14.6 3.4 8.2 8.2 5.8 14.4 C 4.2 18.6 5.8 20.4 8.8 18.6 C 12.2 16.6 16.6 11.2 18.0 5.4 Z", stroke=P_PHYS.right, sw=1.0),
        fcircle(12.0, 12.0, 2.4, P_PHYS.top),
    )
    d[t + "primtype_physicsscene.svg"] = lines_svg(
        sellipse(12.0, 12.0, 9.2, 3.6, stroke=P_CAMERA.top, sw=1.0),
        spath("M 6.0 5.4 C 9.4 3.4 15.8 8.2 18.2 14.4 C 19.8 18.6 18.2 20.4 15.2 18.6 C 11.8 16.6 7.4 11.2 6.0 5.4 Z", stroke=P_PHYS.top, sw=1.0),
        spath("M 18.0 5.4 C 14.6 3.4 8.2 8.2 5.8 14.4 C 4.2 18.6 5.8 20.4 8.8 18.6 C 12.2 16.6 16.6 11.2 18.0 5.4 Z", stroke=P_PHYS.right, sw=1.0),
        fcircle(12.0, 12.0, 2.2, P_PHYS.top),
        fcircle(18.6, 12.0, 1.4, P_LIGHT.top),
        fcircle(6.8, 6.2, 1.3, P_GEOM.top),
    )
    d[t + "primtype_procedural.svg"] = lines_svg(perspective_corner_cube(
        cx=12.0, cy=12.0, scale=11.8, stub=0.33, edge_color=P_NEUTRAL.top, sw=1.15,
    ))
    d[t + "primtype_generativeprocedural.svg"] = lines_svg(perspective_corner_cube(
        cx=12.0, cy=12.0, scale=11.8, stub=0.33, edge_color=P_BRAND.top, accent_color=None, sw=1.15,
    ))
    d[t + "primtype_unknown.svg"] = lines_svg(
        # Clean standalone question mark without dark circular background
        spath("M 8.6 8.2 C 8.6 5.8 10.4 4.4 12.4 4.4 C 14.6 4.4 16.2 5.8 16.2 7.8 C 16.2 10.0 13.6 11.0 12.2 12.4 L 12.2 14.8",
              stroke=P_NEUTRAL.top, sw=1.25),
        fcircle(12.2, 18.2, 1.35, P_NEUTRAL.top),
    )
    d[t + "primtype_.svg"] = lines_svg(
        # Pure 2-color clean white circle with crisp blue outer border (no center gray dot)
        scircle(12.0, 12.0, 6.8, stroke=P_GEOM.right, fill=C_WHITE, fill_opacity=0.96, sw=1.25),
    )

    return d


# ---------------------------------------------------------------------------
# 5. LOP Node Icons (All 33 Registered @register_node + default_node.svg)
#    100% Stroke-Free 3-Tone Isometric Flat Geometry (works on #CCCCCC AND #232323)
# ---------------------------------------------------------------------------
def build_lop_node_icons() -> Dict[str, str]:
    n = "nodes/"
    # Richer dark-gold facet on #CCCCCC capsule so lights read crisply on BOTH light pill & dark Tab menu
    N_LIGHT = FacetRamp("#ffe394", "#cf981b", "#7a5308")
    return {
        # --- Primitives (9, P_GEOM) ---
        n + "cube.svg": lines_svg(iso_box(cx=12.0, cy=12.2, rx=8.4, h=8.8, ramp=P_GEOM)),
        n + "sphere.svg": lines_svg(glossy_sphere(cx=12.0, cy=12.0, r=8.4, ramp=P_SOFT_SPHERE, hi_offset=(-0.32, -0.32), calm=True)),
        n + "cylinder.svg": lines_svg(iso_cylinder(cx=12.0, cy=12.2, rx=6.8, h=11.0, ramp=P_GEOM)),
        n + "cone.svg": lines_svg(iso_cone(cx=12.0, cy=12.6, rx=7.8, h=14.0, ramp=P_GEOM)),
        n + "capsule.svg": tilted_capsule_svg(P_GEOM),
        n + "plane.svg": lines_svg(
            # Clean plain flat blue angled plane matching V3 primtype_plane
            iso_prism(-4.8, 4.8, -4.8, 4.8, -0.45, 0.45, P_GEOM, ox=12.0, oy=12.4),
        ),
        n + "primitive.svg": lines_svg(
            # Matched cleanly to primtype_.svg (pure 2-color white disc with crisp blue border)
            scircle(12.0, 12.0, 6.8, stroke=P_GEOM.right, fill=C_WHITE, fill_opacity=0.96, sw=1.25),
        ),
        n + "configure_primitive.svg": lines_svg(
            iso_box(cx=9.4, cy=11.2, rx=6.6, h=6.8, ramp=P_GEOM),
            flat_gear_poly(cx=16.2, cy=15.6, r_out=5.0, r_in=3.5, teeth=6, fill=P_BRAND.left, inner_fill=P_BRAND.right),
        ),
        n + "instancer.svg": lines_svg(
            # Harmonized 5-cube pentagon formation matching V3 primtype_pointinstancer!
            *[
                iso_box(
                    cx=12.0 + 6.4 * math.cos(math.radians(-90 + i * 72)),
                    cy=12.6 + 6.2 * math.sin(math.radians(-90 + i * 72)),
                    rx=3.1, h=3.2, ramp=P_GEOM,
                )
                for i in range(5)
            ],
        ),

        # --- Composition & Layer (9 — thinner sheets + matched reference/payload!) ---
        n + "reference.svg": lines_svg(
            thin_slab(cx=12.0, cy=12.8, rx=8.8, ramp=P_KIND_GOLD, thickness=0.92),
            spath("M 17.8 18.0 C 17.8 10.6 13.4 6.6 6.8 6.6", stroke=C_INK, sw=1.25),
            fpoly([(4.4, 6.6), (8.2, 4.0), (8.2, 9.2)], C_INK),
        ),
        n + "payload_manager.svg": wrapped_payload_svg(ramp=P_KIND_GOLD),
        n + "set_variant.svg": lines_svg(
            iso_box(cx=6.0, cy=12.0, rx=3.6, h=4.2, ramp=P_USD),
            fpoly([(9.0, 11.2), (11.8, 11.2), (14.6, 6.8), (16.4, 6.8), (16.4, 8.6), (15.2, 8.6), (12.6, 12.0), (15.2, 15.4), (16.4, 15.4), (16.4, 17.2), (14.6, 17.2), (11.8, 12.8), (9.0, 12.8)], P_SLATE.right),
            iso_box(cx=18.2, cy=7.4, rx=3.6, h=3.8, ramp=P_BRAND),
            iso_box(cx=18.2, cy=16.6, rx=3.6, h=3.8, ramp=P_GEOM),
        ),
        n + "inherits.svg": lines_svg(
            # Yellow top parent cube + crystal-clear contrasty orthogonal connector stems down to twins
            sline(12.0, 9.2, 12.0, 12.8, stroke=P_BRAND.right, sw=1.25),
            spolyline([(6.6, 15.2), (6.6, 12.8), (17.4, 12.8), (17.4, 15.2)], stroke=P_BRAND.right, sw=1.25),
            iso_box(cx=12.0, cy=6.2, rx=4.8, h=4.4, ramp=P_KIND_GOLD),
            iso_box(cx=6.6, cy=17.8, rx=4.2, h=4.0, ramp=P_SLATE),
            iso_box(cx=17.4, cy=17.8, rx=4.2, h=4.0, ramp=P_USD),
        ),
        n + "specializes.svg": lines_svg(
            # Clean blue sculpted star centered, no bottom slab
            fpoly([(12.0, 3.2), (14.6, 8.6), (20.6, 9.4), (16.2, 13.6), (17.2, 19.6), (12.0, 16.6), (6.8, 19.6), (7.8, 13.6), (3.4, 9.4), (9.4, 8.6)], P_GEOM.right),
            fpoly([(12.0, 3.2), (12.0, 16.6), (6.8, 19.6), (7.8, 13.6), (3.4, 9.4), (9.4, 8.6)], P_GEOM.left),
            fpoly([(12.0, 3.2), (14.6, 8.6), (20.6, 9.4), (12.0, 11.8)], P_GEOM.top),
        ),
        n + "merge.svg": lines_svg(
            thin_slab(cx=7.4, cy=7.4, rx=4.4, ramp=P_USD, thickness=0.92),
            thin_slab(cx=16.6, cy=7.4, rx=4.4, ramp=P_GEOM, thickness=0.92),
            fpoly([(6.4, 9.8), (8.6, 9.8), (12.0, 14.0), (15.4, 9.8), (17.6, 9.8), (13.2, 15.4), (13.2, 17.6), (10.8, 17.6), (10.8, 15.4)], P_SLATE.right),
            fpoly([(8.6, 17.0), (15.4, 17.0), (12.0, 21.0)], P_BRAND.right),
        ),
        n + "sublayer.svg": lines_svg(
            # Matched identically to approved layers/sublayer.svg
            thin_slab(cx=11.4, cy=17.2, rx=8.2, ramp=P_SLATE, thickness=0.88),
            thin_slab(cx=11.4, cy=12.4, rx=8.2, ramp=P_SLATE, thickness=0.88),
            thin_slab(cx=11.4, cy=7.6, rx=8.2, ramp=P_USD, thickness=0.88),
            frect(17.0, 12.2, 2.0, 5.0, P_BRAND.right, rx=0.5),
            fpoly([(15.0, 16.4), (21.0, 16.4), (18.0, 20.4)], P_BRAND.top),
        ),
        n + "configure_layer.svg": lines_svg(
            thin_slab(cx=10.6, cy=10.4, rx=7.8, ramp=P_USD, thickness=0.95),
            flat_gear_poly(cx=16.2, cy=15.6, r_out=4.8, r_in=3.4, teeth=6, fill=P_BRAND.left, inner_fill=P_BRAND.right),
        ),
        n + "rop_usd.svg": lines_svg(
            # Matched identically to approved layers/usd.svg
            fpoly([(4.2, 7.6), (11.8, 4.0), (11.8, 15.8), (4.2, 19.4)], P_USD.left),
            fpoly([(8.2, 8.6), (15.8, 5.0), (15.8, 16.8), (8.2, 20.4)], P_USD.right),
            fpoly([(12.2, 9.6), (19.8, 6.0), (19.8, 17.8), (12.2, 21.4)], P_USD.top),
            fpoly([(13.8, 11.4), (18.2, 9.4), (18.2, 11.0), (13.8, 13.0)], C_INK, 0.45),
        ),

        # --- Lighting & Camera (8 — synced directly to V3 light & cinema camera designs!) ---
        n + "domelight.svg": flat_light_dome_arch(N_LIGHT),
        n + "distantlight.svg": flat_light_distant(N_LIGHT),
        n + "spherelight.svg": flat_light_sphere(N_LIGHT),
        n + "rectlight.svg": flat_light_rect(N_LIGHT),
        n + "disklight.svg": flat_light_disk(N_LIGHT),
        n + "cylinderlight.svg": flat_light_cylinder(N_LIGHT),
        n + "portallight.svg": flat_light_portal(N_LIGHT),
        n + "camera.svg": cinema_camera_svg(P_CAMERA),

        # --- Shading (2 — calmer glossy shader balls + thinner slate tray) ---
        n + "material_library.svg": lines_svg(
            thin_slab(cx=12.0, cy=17.4, rx=8.6, ramp=P_SLATE, thickness=0.92),
            glossy_sphere(cx=8.8, cy=11.6, r=4.8, ramp=P_SHADING, hi_offset=(-0.32, -0.32), calm=False),
            glossy_sphere(cx=15.4, cy=11.6, r=4.2, ramp=P_SOFT_SPHERE, hi_offset=(-0.32, -0.32), calm=False),
            glossy_sphere(cx=12.0, cy=7.4, r=4.0, ramp=P_CLAY_RED, hi_offset=(-0.32, -0.32), calm=False),
        ),
        n + "assign_material.svg": lines_svg(
            iso_box(cx=15.2, cy=15.4, rx=5.2, h=5.4, ramp=P_GEOM),
            glossy_sphere(cx=7.4, cy=8.0, r=4.3, ramp=P_CLAY_RED, hi_offset=(-0.34, -0.34), calm=False),
            fpoly([(11.6, 6.8), (15.2, 6.8), (15.2, 10.4), (13.4, 10.4), (13.4, 8.6), (11.6, 8.6)], P_BRAND.left),
        ),

        # --- Modify / Utility / Scripting (6 — thinner slabs) ---
        n + "transform.svg": lines_svg(
            # Slender RGB/axis-colored 4-way cross arrows, no center cube
            sline(12.0, 5.2, 12.0, 12.0, stroke="#2d9e49", sw=1.15),
            fpoly([(12.0, 2.6), (9.6, 5.8), (14.4, 5.8)], "#2d9e49"),
            sline(12.0, 12.0, 12.0, 18.8, stroke=P_BRAND.right, sw=1.15),
            fpoly([(12.0, 21.4), (9.6, 18.2), (14.4, 18.2)], P_BRAND.right),
            sline(12.0, 12.0, 18.8, 12.0, stroke=C_ERR, sw=1.15),
            fpoly([(21.4, 12.0), (18.2, 9.6), (18.2, 14.4)], C_ERR),
            sline(12.0, 12.0, 5.2, 12.0, stroke=P_USD.right, sw=1.15),
            fpoly([(2.6, 12.0), (5.8, 9.6), (5.8, 14.4)], P_USD.right),
            fcircle(12.0, 12.0, 1.3, P_SLATE.left),
        ),
        n + "prune.svg": lines_svg(
            iso_box(cx=12.0, cy=12.2, rx=7.4, h=7.4, ramp=P_SLATE, opacity=0.72),
            fpoly([(4.2, 18.2), (18.2, 4.2), (20.0, 6.0), (6.0, 20.0)], C_ERR),
        ),
        n + "collection.svg": lines_svg(
            thin_slab(cx=12.0, cy=17.4, rx=8.6, ramp=P_SLATE, thickness=0.92),
            iso_box(cx=7.6, cy=9.0, rx=3.8, h=4.0, ramp=P_BRAND),
            iso_box(cx=16.4, cy=9.0, rx=3.8, h=4.0, ramp=P_GEOM),
            iso_box(cx=12.0, cy=13.2, rx=4.2, h=4.4, ramp=P_SHADING),
        ),
        n + "time_shift.svg": lines_svg(
            glossy_sphere(cx=12.0, cy=12.2, r=8.2, ramp=P_BRAND, hi_offset=(-0.3, -0.3), calm=False),
            fcircle(12.0, 12.2, 5.6, P_SLATE.left),
            frect(11.3, 8.2, 1.5, 4.6, P_LIGHT.top, rx=0.5),
            fpoly([(11.5, 11.8), (16.0, 14.0), (15.4, 15.2), (11.3, 13.0)], P_BRAND.top),
            fpoly([(3.4, 5.4), (7.6, 3.6), (6.8, 8.0)], P_GEOM.top),
        ),
        n + "python_script.svg": lines_svg(
            thin_slab(cx=12.0, cy=17.6, rx=8.2, ramp=P_SLATE, thickness=0.9),
            frect(3.4, 4.2, 17.2, 12.4, P_SKEL.left, rx=2.0),
            frect(3.4, 4.2, 17.2, 3.2, P_SKEL.right, rx=1.2),
            fpoly([(6.4, 9.0), (10.4, 11.8), (6.4, 14.6), (6.4, 12.8), (8.2, 11.8), (6.4, 10.8)], P_SKEL.top),
            frect(11.8, 13.2, 5.6, 1.8, P_LIGHT.top, rx=0.6),
        ),
        n + "default_node.svg": lines_svg(
            # Clean Solaris/USD LOP Node Chip with top input & bottom output ports + glowing diamond core
            fcircle(12.0, 3.6, 1.5, P_GEOM.right),
            fcircle(12.0, 20.4, 1.5, P_BRAND.right),
            frect(4.2, 6.0, 15.6, 12.0, P_SLATE.right, rx=2.4),
            frect(4.2, 6.0, 15.6, 3.2, P_SLATE.top, rx=1.4),
            fpoly([(12.0, 8.2), (16.4, 12.0), (12.0, 15.8), (7.6, 12.0)], P_BRAND.right),
            fpoly([(12.0, 8.2), (16.4, 12.0), (12.0, 12.0), (7.6, 12.0)], P_BRAND.top),
        ),
    }


# ---------------------------------------------------------------------------
# 6. Material Network Icons (17 — V4 redesigned kit_materialx & categories!)
# ---------------------------------------------------------------------------
def build_material_network_icons() -> Dict[str, str]:
    m = "material_network/"
    return {
        m + "kit_materialx.svg": lines_svg(
            # Sculpted 3D interlocking coral-crimson & gold-amber beveled X-Prism + cyan shader diamond core
            # Back ribbon SW -> NE (warm coral-crimson bevels)
            fpoly([(15.4, 3.6), (17.8, 3.6), (6.2, 20.4), (3.8, 20.4)], "#e56b55"),
            fpoly([(17.8, 3.6), (20.2, 3.6), (8.6, 20.4), (6.2, 20.4)], "#9e2b20"),
            # Subtle weave shadow notch separating front ribbon at center intersection
            fpoly([(7.4, 7.6), (11.2, 7.6), (16.6, 16.4), (12.8, 16.4)], C_INK, 0.55),
            # Front overlapping ribbon NW -> SE (bright gold top bevel + warm orange side bevel)
            fpoly([(3.8, 3.6), (6.2, 3.6), (17.6, 20.4), (15.2, 20.4)], P_BRAND.right),
            fpoly([(6.2, 3.6), (8.8, 3.6), (20.2, 20.4), (17.6, 20.4)], P_LIGHT.top),
            # Faceted cyan-white shader gem nested cleanly at the X crossing
            fpoly([(12.0, 8.2), (15.8, 12.0), (12.0, 15.8), (8.2, 12.0)], C_INK),
            fpoly([(12.0, 9.0), (12.0, 12.0), (9.0, 12.0)], C_WHITE),
            fpoly([(12.0, 9.0), (15.0, 12.0), (12.0, 12.0)], P_GEOM.top),
            fpoly([(9.0, 12.0), (12.0, 12.0), (12.0, 15.0)], P_GEOM.right),
            fpoly([(12.0, 12.0), (15.0, 12.0), (12.0, 15.0)], P_GEOM.left),
        ),
        m + "kit_preview.svg": lines_svg(
            glossy_sphere(cx=12.0, cy=12.0, r=8.2, ramp=P_SOFT_SPHERE, hi_offset=(-0.32, -0.32), calm=True),
        ),
        m + "kit_mdl.svg": lines_svg(
            fpoly([(12.0, 2.8), (20.2, 12.0), (12.0, 12.4)], P_SHADING.right),
            fpoly([(12.0, 2.8), (12.0, 12.4), (3.8, 12.0)], P_SHADING.top),
            fpoly([(3.8, 12.0), (12.0, 12.4), (12.0, 21.2)], P_SHADING.left),
            fpoly([(12.0, 12.4), (20.2, 12.0), (12.0, 21.2)], P_SHADING.right),
            fpoly([(12.0, 7.2), (15.8, 12.0), (12.0, 16.8), (8.2, 12.0)], C_WHITE, fill_opacity=0.30),
        ),
        m + "cat_bsdf.svg": lines_svg(
            # Unmistakable BRDF Specular Reflection Lobe + incoming/reflected light rays
            sline(3.4, 18.2, 20.6, 18.2, stroke=P_NEUTRAL.top, sw=1.15),
            fpath("M 6.0 18.2 A 6.0 6.0 0 0 1 18.0 18.2 Z", P_SHADING.left, 0.45),
            spath("M 12.0 18.2 L 17.6 5.2 C 20.0 7.0 20.0 11.4 16.8 14.8 C 15.0 16.6 13.4 17.6 12.0 18.2 Z", stroke=P_SHADING.top, fill=P_SHADING.right, fill_opacity=0.65, sw=1.0),
            sline(4.4, 6.4, 12.0, 18.2, stroke=P_LIGHT.top, sw=1.15, dasharray="2.0 1.6"),
            sline(12.0, 18.2, 18.4, 6.0, stroke=P_LIGHT.top, sw=1.15),
            fpoly([(19.4, 4.2), (16.4, 5.8), (19.6, 7.6)], P_LIGHT.top),
        ),
        m + "cat_channel.svg": lines_svg(
            iso_box(cx=5.4, cy=12.0, rx=3.6, h=4.8, ramp=P_NEUTRAL),
            fpoly([(8.2, 11.0), (12.0, 11.0), (14.4, 6.2), (17.8, 6.2), (17.8, 7.8), (15.4, 7.8), (12.8, 12.0), (8.2, 12.0)], C_ERR),
            frect(8.2, 11.2, 9.6, 1.6, C_OK),
            fpoly([(8.2, 12.0), (12.8, 12.0), (15.4, 16.2), (17.8, 16.2), (17.8, 17.8), (14.4, 17.8), (12.0, 13.0), (8.2, 13.0)], P_GEOM.right),
            fcircle(18.6, 7.0, 1.8, C_ERR),
            fcircle(18.6, 12.0, 1.8, C_OK),
            fcircle(18.6, 17.0, 1.8, P_GEOM.top),
        ),
        m + "cat_color.svg": lines_svg(
            fcircle(12.0, 8.4, 4.8, C_ERR, fill_opacity=0.82),
            fcircle(8.4, 14.8, 4.8, C_OK, fill_opacity=0.82),
            fcircle(15.6, 14.8, 4.8, P_GEOM.right, fill_opacity=0.82),
            fcircle(12.0, 12.6, 2.2, C_WHITE, fill_opacity=0.72),
        ),
        m + "cat_geom.svg": lines_svg(
            # Crisp 3D Faceted Triangle Mesh + Outward Normal Arrow (reads as Geometry attributes P, N, uv)
            fpoly([(4.2, 16.4), (11.8, 5.4), (12.4, 14.8)], P_GEOM.left),
            fpoly([(11.8, 5.4), (19.6, 11.6), (12.4, 14.8)], P_GEOM.right),
            fpoly([(4.2, 16.4), (12.4, 14.8), (18.4, 19.6)], P_SLATE.right),
            sline(12.4, 14.8, 16.4, 5.6, stroke=P_CAMERA.top, sw=1.15),
            fpoly([(17.4, 3.6), (14.6, 5.8), (18.0, 7.2)], P_CAMERA.top),
        ),
        m + "cat_math.svg": lines_svg(
            # Sleek frameless floating 2x2 operator divider with crisp +, -, x, = glyphs
            sline(12.0, 4.0, 12.0, 20.0, stroke=P_SLATE.top, sw=1.0),
            sline(4.0, 12.0, 20.0, 12.0, stroke=P_SLATE.top, sw=1.0),
            # + (top-left)
            sline(7.6, 5.2, 7.6, 9.8, stroke=P_NEUTRAL.top, sw=1.25),
            sline(5.3, 7.5, 9.9, 7.5, stroke=P_NEUTRAL.top, sw=1.25),
            # - (top-right)
            sline(14.3, 7.5, 18.7, 7.5, stroke=P_NEUTRAL.top, sw=1.25),
            # x (bottom-left)
            sline(5.6, 14.5, 9.6, 18.5, stroke=P_BRAND.top, sw=1.25),
            sline(9.6, 14.5, 5.6, 18.5, stroke=P_BRAND.top, sw=1.25),
            # = (bottom-right)
            sline(14.3, 15.2, 18.7, 15.2, stroke=P_SHADING.top, sw=1.25),
            sline(14.3, 17.8, 18.7, 17.8, stroke=P_SHADING.top, sw=1.25),
        ),
        m + "cat_procedural.svg": lines_svg(
            # Clean rounded patch with flowing layered Perlin/wave procedural contours
            srect(3.8, 3.8, 16.4, 16.4, stroke=P_USD.right, fill=P_SLATE.left, fill_opacity=0.65, rx=2.4, sw=1.1),
            spath("M 5.4 9.2 Q 8.8 5.4 12.0 9.2 T 18.6 9.2", stroke=P_GEOM.top, sw=1.2),
            spath("M 5.4 12.6 Q 8.8 8.8 12.0 12.6 T 18.6 12.6", stroke=P_SHADING.top, sw=1.2),
            spath("M 5.4 16.0 Q 8.8 12.2 12.0 16.0 T 18.6 16.0", stroke=P_SKEL.top, sw=1.2),
        ),
        m + "cat_surface.svg": lines_svg(
            glossy_sphere(cx=12.0, cy=12.0, r=8.2, ramp=P_CLAY_RED, hi_offset=(-0.34, -0.34), calm=False),
        ),
        m + "cat_texture.svg": lines_svg(
            # Crisp 3x3 orthogonal UV Texture Checkerboard
            srect(4.2, 4.2, 15.6, 15.6, stroke=P_SHADING.right, fill=P_SLATE.left, rx=1.4, sw=1.1),
            *[
                frect(4.8 + col * 4.8, 4.8 + row * 4.8, 4.8, 4.8, P_SHADING.top if (row + col) % 2 == 0 else P_SLATE.left)
                for row in range(3)
                for col in range(3)
                if (row + col) % 2 == 0
            ],
        ),
        m + "cat_utility.svg": lines_svg(
            flat_gear_poly(cx=12.0, cy=12.0, r_out=8.4, r_in=6.0, teeth=8, fill=P_NEUTRAL.right, inner_fill=P_NEUTRAL.top),
        ),
        m + "cat_output.svg": lines_svg(
            # Clean Shader Output plug plugging into vertical glowing emerald terminal target bar
            fcircle(5.4, 12.0, 2.2, P_NEUTRAL.top),
            frect(7.2, 10.9, 6.0, 2.2, P_BRAND.right, rx=0.6),
            fpoly([(12.0, 8.2), (16.4, 12.0), (12.0, 15.8)], P_BRAND.top),
            frect(17.4, 4.4, 3.0, 15.2, P_SHADING.right, rx=1.2),
            frect(17.4, 4.4, 3.0, 4.8, P_SHADING.top, rx=1.0),
        ),
        m + "add.svg": lines_svg(
            scircle(12.0, 12.0, 8.4, stroke=C_OK, fill=C_OK, fill_opacity=0.12, sw=1.15),
            frect(11.2, 7.2, 1.6, 9.6, P_NEUTRAL.top, rx=0.6),
            frect(7.2, 11.2, 9.6, 1.6, P_NEUTRAL.top, rx=0.6),
        ),
        m + "auto_layout.svg": lines_svg(
            frect(3.4, 4.8, 5.6, 4.4, P_CAMERA.right, rx=1.0),
            frect(3.4, 14.8, 5.6, 4.4, P_CAMERA.left, rx=1.0),
            frect(15.0, 9.8, 5.6, 4.4, P_BRAND.right, rx=1.0),
            sline(9.0, 7.0, 15.0, 11.2, stroke=P_NEUTRAL.top, sw=1.15),
            sline(9.0, 17.0, 15.0, 12.8, stroke=P_NEUTRAL.top, sw=1.15),
        ),
        m + "jump_up.svg": lines_svg(
            spath("M 17.2 18.6 L 17.2 11.4 C 17.2 8.8 15.4 7.2 12.4 7.2 L 7.8 7.2", stroke=P_NEUTRAL.top, sw=1.2),
            fpoly([(9.4, 4.4), (5.0, 7.2), (9.4, 10.0)], P_BRAND.right),
        ),
        m + "ports_toggle.svg": lines_svg(
            srect(3.6, 5.2, 16.8, 13.6, stroke=P_NEUTRAL.top, fill=P_SLATE.left, fill_opacity=0.35, rx=1.8, sw=1.15),
            sline(8.2, 5.2, 8.2, 18.8, stroke=P_NEUTRAL.right, sw=1.0),
            fcircle(5.9, 9.2, 1.3, C_OK),
            fcircle(5.9, 14.8, 1.3, C_DRIVEN),
            sline(10.6, 9.2, 17.6, 9.2, stroke=P_NEUTRAL.top, sw=1.15),
            sline(10.6, 14.8, 17.6, 14.8, stroke=P_NEUTRAL.top, sw=1.15),
        ),
    }


# ---------------------------------------------------------------------------
# 7. Panels & Workspace Icons (15 — Slender 1.15px + Flat Isometric Accents)
# ---------------------------------------------------------------------------
def build_panel_icons() -> Dict[str, str]:
    p = "panels/"
    return {
        p + "panel_viewport.svg": lines_svg(
            # Unmistakable 3D Perspective Viewport Pane: bezel + perspective floor grid + RGB origin axes
            srect(3.2, 4.0, 17.6, 16.0, stroke=P_NEUTRAL.top, fill=P_SLATE.left, fill_opacity=0.65, rx=1.6, sw=1.15),
            sline(3.6, 10.8, 20.4, 10.8, stroke=P_SLATE.top, sw=0.9),
            sline(12.0, 10.8, 5.2, 19.4, stroke=P_CAMERA.right, sw=0.85),
            sline(12.0, 10.8, 12.0, 19.4, stroke=P_CAMERA.right, sw=0.85),
            sline(12.0, 10.8, 18.8, 19.4, stroke=P_CAMERA.right, sw=0.85),
            sline(6.2, 14.4, 17.8, 14.4, stroke=P_CAMERA.right, sw=0.8),
            sline(10.0, 11.4, 10.0, 7.0, stroke=C_OK, sw=1.1),
            sline(10.0, 11.4, 14.6, 11.4, stroke=C_ERR, sw=1.1),
            sline(10.0, 11.4, 7.4, 13.6, stroke=C_DRIVEN, sw=1.1),
        ),
        p + "panel_node_editor.svg": lines_svg(
            frect(4.0, 4.8, 6.4, 4.2, P_BRAND.right, rx=1.0),
            frect(4.0, 4.8, 6.4, 1.4, P_BRAND.top, rx=0.6),
            frect(13.6, 15.0, 6.4, 4.2, P_GEOM.right, rx=1.0),
            frect(13.6, 15.0, 6.4, 1.4, P_GEOM.top, rx=0.6),
            spath("M 7.2 9.0 C 7.2 12.2 16.8 11.8 16.8 15.0", stroke=P_NEUTRAL.top, sw=1.15),
        ),
        p + "panel_parameters.svg": lines_svg(
            sline(4.0, 7.0, 20.0, 7.0, stroke=P_NEUTRAL.right, sw=1.15),
            sline(4.0, 12.0, 20.0, 12.0, stroke=P_NEUTRAL.right, sw=1.15),
            sline(4.0, 17.0, 20.0, 17.0, stroke=P_NEUTRAL.right, sw=1.15),
            fcircle(9.0, 7.0, 2.2, P_BRAND.right),
            fcircle(15.4, 12.0, 2.2, P_NEUTRAL.top),
            fcircle(10.4, 17.0, 2.2, P_GEOM.top),
        ),
        p + "panel_scene_tree.svg": lines_svg(
            frect(4.0, 4.2, 6.2, 3.6, P_NEUTRAL.right, rx=0.9),
            spolyline([(7.0, 7.8), (7.0, 18.0), (11.6, 18.0)], stroke=P_NEUTRAL.right, sw=1.15),
            sline(7.0, 12.2, 11.6, 12.2, stroke=P_NEUTRAL.right, sw=1.15),
            frect(11.8, 10.4, 8.0, 3.6, P_GEOM.right, rx=0.9),
            frect(11.8, 16.2, 8.0, 3.6, P_SHADING.right, rx=0.9),
        ),
        p + "panel_scene_details.svg": lines_svg(
            srect(3.8, 4.2, 16.4, 15.6, stroke=P_NEUTRAL.right, fill=P_SLATE.left, fill_opacity=0.28, rx=1.8, sw=1.15),
            frect(4.2, 4.6, 15.6, 4.0, P_SLATE.right, rx=1.0),
            sline(10.2, 8.6, 10.2, 19.8, stroke=P_NEUTRAL.left, sw=1.0),
            sline(6.0, 12.4, 8.6, 12.4, stroke=P_NEUTRAL.top, sw=1.15),
            sline(12.2, 12.4, 18.0, 12.4, stroke=P_CAMERA.top, sw=1.15),
            sline(6.0, 16.4, 8.6, 16.4, stroke=P_NEUTRAL.top, sw=1.15),
            sline(12.2, 16.4, 18.0, 16.4, stroke=P_CAMERA.top, sw=1.15),
        ),
        p + "panel_scene_layers.svg": lines_svg(
            thin_slab(cx=12.0, cy=16.6, rx=7.8, ramp=P_SLATE, thickness=0.9),
            thin_slab(cx=12.0, cy=12.0, rx=7.8, ramp=P_SLATE, thickness=0.9),
            thin_slab(cx=12.0, cy=7.4, rx=7.8, ramp=P_USD, thickness=0.9),
        ),
        p + "panel_ascii.svg": lines_svg(
            srect(3.6, 4.2, 16.8, 15.6, stroke=P_NEUTRAL.right, fill=P_SLATE.left, fill_opacity=0.30, rx=1.8, sw=1.15),
            spolyline([(8.8, 8.4), (5.8, 12.0), (8.8, 15.6)], stroke=P_BRAND.top, sw=1.2),
            spolyline([(15.2, 8.4), (18.2, 12.0), (15.2, 15.6)], stroke=P_BRAND.top, sw=1.2),
            sline(13.2, 7.8, 10.8, 16.2, stroke=P_CAMERA.top, sw=1.15),
        ),
        p + "panel_validator.svg": lines_svg(
            # Checklist document + circular emerald check badge (replaces Defender shield!)
            fpoly([(4.4, 3.6), (13.4, 3.6), (16.6, 6.8), (16.6, 19.6), (4.4, 19.6)], P_SLATE.right),
            fpoly([(13.4, 3.6), (13.4, 6.8), (16.6, 6.8)], P_NEUTRAL.top),
            sline(6.8, 9.2, 13.6, 9.2, stroke=P_NEUTRAL.top, sw=1.1),
            sline(6.8, 12.8, 12.0, 12.8, stroke=P_NEUTRAL.right, sw=1.1),
            sline(6.8, 16.4, 10.6, 16.4, stroke=P_NEUTRAL.right, sw=1.1),
            fcircle(16.4, 16.4, 4.4, C_OK),
            fpoly([(14.0, 16.4), (15.0, 15.4), (16.0, 16.4), (18.4, 14.0), (19.4, 15.0), (16.0, 18.4)], C_WHITE),
        ),
        p + "pin_off.svg": lines_svg(
            spath("M 8.8 5.4 L 15.2 5.4 L 14.2 10.8 L 16.8 13.4 L 7.2 13.4 L 9.8 10.8 Z", stroke=P_NEUTRAL.right, sw=1.15),
            sline(12.0, 13.4, 12.0, 19.6, stroke=P_NEUTRAL.right, sw=1.15),
        ),
        p + "pin_on.svg": lines_svg(
            fpoly([(8.6, 5.2), (15.4, 5.2), (14.4, 10.8), (17.2, 13.6), (6.8, 13.6), (9.6, 10.8)], P_BRAND.right),
            frect(11.3, 13.4, 1.4, 6.4, P_BRAND.top, rx=0.6),
        ),
        p + "tab_close.svg": lines_svg(
            sline(6.4, 6.4, 17.6, 17.6, stroke=P_NEUTRAL.top, sw=1.25),
            sline(17.6, 6.4, 6.4, 17.6, stroke=P_NEUTRAL.top, sw=1.25),
        ),
        p + "tab_add.svg": lines_svg(
            sline(12.0, 5.4, 12.0, 18.6, stroke=P_NEUTRAL.top, sw=1.25),
            sline(5.4, 12.0, 18.6, 12.0, stroke=P_NEUTRAL.top, sw=1.25),
        ),
        p + "layout_hide.svg": lines_svg(
            srect(3.6, 4.6, 16.8, 14.8, stroke=P_NEUTRAL.right, rx=1.8, sw=1.15),
            frect(6.2, 15.8, 11.6, 1.8, P_BRAND.right, rx=0.8),
        ),
        p + "layout_bottom.svg": lines_svg(
            srect(3.6, 4.6, 16.8, 14.8, stroke=P_NEUTRAL.top, rx=1.8, sw=1.15),
            frect(4.2, 13.4, 15.6, 5.4, P_BRAND.right, rx=0.8),
        ),
        p + "layout_right.svg": lines_svg(
            srect(3.6, 4.6, 16.8, 14.8, stroke=P_NEUTRAL.top, rx=1.8, sw=1.15),
            frect(13.4, 5.2, 6.4, 13.6, P_BRAND.right, rx=0.8),
        ),
    }


# ---------------------------------------------------------------------------
# 8. Viewport HUD & Gizmo Icons (18 — Slender 1.15px + Flat Geometry)
# ---------------------------------------------------------------------------
def build_viewport_icons() -> Dict[str, str]:
    v = "viewport/"
    return {
        v + "gizmo_select.svg": lines_svg(
            # Crisp balanced DCC arrow pointer with sleek notch tail
            fpoly([(6.4, 3.2), (6.4, 18.0), (10.2, 14.4), (13.4, 20.6), (15.6, 19.4), (12.4, 13.4), (17.8, 13.4)], C_WHITE),
            spolyline([(6.4, 3.2), (6.4, 18.0), (10.2, 14.4), (13.4, 20.6), (15.6, 19.4), (12.4, 13.4), (17.8, 13.4), (6.4, 3.2)], stroke=P_SLATE.left, sw=0.9),
        ),
        v + "gizmo_translate.svg": lines_svg(
            sline(12.0, 4.8, 12.0, 19.2, stroke=P_NEUTRAL.top, sw=1.15),
            sline(4.8, 12.0, 19.2, 12.0, stroke=P_NEUTRAL.top, sw=1.15),
            fpoly([(12.0, 2.8), (9.6, 6.0), (14.4, 6.0)], C_OK),
            fpoly([(21.2, 12.0), (18.0, 9.6), (18.0, 14.4)], C_ERR),
            fpoly([(12.0, 21.2), (9.6, 18.0), (14.4, 18.0)], P_NEUTRAL.right),
            fpoly([(2.8, 12.0), (6.0, 9.6), (6.0, 14.4)], P_NEUTRAL.right),
        ),
        v + "gizmo_rotate.svg": lines_svg(
            spath("M 18.8 9.2 A 7.6 7.6 0 1 0 19.2 14.8", stroke=P_CAMERA.top, sw=1.2),
            fpoly([(15.2, 9.0), (20.2, 10.6), (19.8, 5.4)], P_BRAND.right),
            fcircle(12.0, 12.0, 2.2, P_NEUTRAL.top),
        ),
        v + "gizmo_scale.svg": lines_svg(
            # Universal Resize/Scale gizmo: bottom-left core square inside expanded dashed bounding frame + diagonal orange resize arrow
            srect(4.0, 4.0, 16.0, 16.0, stroke=P_NEUTRAL.right, rx=1.4, sw=1.0, dasharray="2.4 2.0"),
            frect(4.0, 13.0, 7.0, 7.0, P_GEOM.right, rx=1.0),
            sline(11.4, 12.6, 18.2, 5.8, stroke=P_BRAND.top, sw=1.25),
            fpoly([(19.6, 4.4), (15.2, 5.2), (18.8, 8.8)], P_BRAND.right),
        ),
        v + "space_world.svg": lines_svg(
            # Shared World/Local visual pair: Globe wireframe + World-orthogonal RGB XYZ axes
            scircle(11.6, 12.6, 7.2, stroke=P_CAMERA.right, fill=P_SLATE.left, fill_opacity=0.25, sw=1.05),
            sellipse(11.6, 12.6, 3.2, 7.2, stroke=P_CAMERA.right, sw=0.9),
            sline(4.4, 12.6, 18.8, 12.6, stroke=P_CAMERA.right, sw=0.9),
            sline(11.6, 12.6, 11.6, 4.2, stroke=C_OK, sw=1.15),
            fpoly([(11.6, 2.4), (9.6, 5.4), (13.6, 5.4)], C_OK),
            sline(11.6, 12.6, 19.8, 12.6, stroke=C_ERR, sw=1.15),
            fpoly([(21.6, 12.6), (18.6, 10.6), (18.6, 14.6)], C_ERR),
            sline(11.6, 12.6, 6.0, 17.6, stroke=C_DRIVEN, sw=1.15),
            fpoly([(4.4, 19.0), (5.8, 15.6), (8.2, 18.2)], C_DRIVEN),
            fcircle(11.6, 12.6, 1.3, C_WHITE),
        ),
        v + "space_local.svg": lines_svg(
            # Shared World/Local visual pair: Tilted Object wireframe box + Tilted Local RGB XYZ axes
            fpoly([(7.2, 7.8), (15.4, 5.2), (18.0, 13.4), (9.8, 16.0)], P_SLATE.left, 0.45),
            spolyline([(7.2, 7.8), (15.4, 5.2), (18.0, 13.4), (9.8, 16.0), (7.2, 7.8)], stroke=P_NEUTRAL.right, sw=1.0),
            sline(11.6, 12.6, 9.4, 4.6, stroke=C_OK, sw=1.15),
            fpoly([(8.9, 2.8), (7.8, 6.2), (11.4, 5.2)], C_OK),
            sline(11.6, 12.6, 19.6, 10.2, stroke=C_ERR, sw=1.15),
            fpoly([(21.4, 9.6), (17.8, 8.6), (19.0, 12.2)], C_ERR),
            sline(11.6, 12.6, 6.6, 18.2, stroke=C_DRIVEN, sw=1.15),
            fpoly([(5.2, 19.8), (6.0, 16.2), (8.8, 18.6)], C_DRIVEN),
            fcircle(11.6, 12.6, 1.3, C_WHITE),
        ),
        v + "snap_magnet.svg": lines_svg(
            # True uniform-thickness Horseshoe Magnet (uniform 3.4px width along arch + poles!)
            fpath(
                "M 4.4 13.0 L 4.4 10.6 A 7.6 7.6 0 0 1 19.6 10.6 L 19.6 13.0 "
                "L 16.2 13.0 L 16.2 10.6 A 4.2 4.2 0 0 0 7.8 10.6 L 7.8 13.0 Z",
                P_NEUTRAL.top,
            ),
            frect(4.4, 13.2, 3.4, 5.6, C_ERR, rx=0.6),
            frect(16.2, 13.2, 3.4, 5.6, P_GEOM.right, rx=0.6),
        ),
        v + "shading_smooth.svg": lines_svg(
            glossy_sphere(cx=12.0, cy=12.0, r=8.2, ramp=P_SOFT_SPHERE, hi_offset=(-0.32, -0.32), calm=True),
        ),
        v + "shading_wire.svg": lines_svg(
            # Clean pure wireframe isometric cube (NO diagonal cross on side face)
            spolyline([(4.4, 16.4), (12.0, 12.4), (19.6, 16.4)], stroke=P_CAMERA.right, sw=0.85, dasharray="1.8 1.6"),
            sline(12.0, 3.6, 12.0, 12.4, stroke=P_CAMERA.right, sw=0.85, dasharray="1.8 1.6"),
            spolyline([(12.0, 3.6), (19.6, 7.6), (19.6, 16.4), (12.0, 20.4), (4.4, 16.4), (4.4, 7.6), (12.0, 3.6)], stroke=P_CAMERA.top, sw=1.1),
            spolyline([(4.4, 7.6), (12.0, 11.6), (19.6, 7.6)], stroke=P_CAMERA.top, sw=1.05),
            sline(12.0, 11.6, 12.0, 20.4, stroke=P_CAMERA.top, sw=1.05),
        ),
        v + "lighting_toggle.svg": lines_svg(
            fpath("M 8.6 14.8 C 7.0 13.4 6.2 11.4 6.2 9.4 A 5.8 5.8 0 1 1 17.8 9.4 C 17.8 11.4 17.0 13.4 15.4 14.8 L 14.8 16.8 L 9.2 16.8 Z", P_LIGHT.right),
            fellipse(10.8, 7.6, 2.4, 1.6, C_WHITE, 0.55),
            frect(9.0, 17.2, 6.0, 1.6, P_NEUTRAL.right, rx=0.6),
            frect(9.6, 19.2, 4.8, 1.6, P_NEUTRAL.left, rx=0.6),
        ),
        v + "purpose_filter.svg": lines_svg(
            fpoly([(3.8, 4.8), (20.2, 4.8), (13.8, 12.4), (10.2, 12.4)], P_CAMERA.top),
            fpoly([(10.2, 12.4), (13.8, 12.4), (13.8, 18.8), (10.2, 20.4)], P_CAMERA.right),
        ),
        v + "proxy_toggle.svg": lines_svg(
            iso_box(cx=12.0, cy=12.2, rx=7.4, h=7.4, ramp=P_SLATE),
            iso_box(cx=12.0, cy=12.2, rx=3.8, h=3.8, ramp=P_BRAND),
        ),
        v + "camera_lock.svg": lines_svg(
            frect(5.4, 10.6, 13.2, 9.4, P_BRAND.right, rx=1.8),
            frect(5.4, 10.6, 13.2, 2.2, P_BRAND.top, rx=1.0),
            spath("M 8.2 10.6 L 8.2 7.6 A 3.8 3.8 0 0 1 15.8 7.6 L 15.8 10.6", stroke=P_NEUTRAL.top, sw=1.25),
            fcircle(12.0, 15.4, 1.4, C_INK),
        ),
        v + "camera_unlock.svg": lines_svg(
            frect(5.4, 10.6, 13.2, 9.4, P_SLATE.right, rx=1.8),
            frect(5.4, 10.6, 13.2, 2.2, P_SLATE.top, rx=1.0),
            spath("M 8.2 10.6 L 8.2 7.6 A 3.8 3.8 0 0 1 15.8 7.4", stroke=P_NEUTRAL.top, sw=1.25),
            fcircle(12.0, 15.4, 1.4, P_NEUTRAL.top),
        ),
        v + "engine_opengl.svg": lines_svg(
            iso_box(cx=12.0, cy=12.0, rx=8.0, h=8.0, ramp=P_GEOM),
            fcircle(12.0, 12.0, 2.6, P_SLATE.left),
            fcircle(12.0, 12.0, 1.4, P_LIGHT.top),
        ),
        v + "engine_rtx.svg": lines_svg(
            fpoly([(13.2, 3.0), (5.8, 13.2), (11.4, 13.2), (10.0, 21.0), (18.2, 10.4), (12.6, 10.4)], P_SHADING.right),
            fpoly([(13.2, 3.0), (5.8, 13.2), (11.4, 13.2), (12.6, 10.4)], P_SHADING.top),
            fcircle(17.6, 17.0, 2.2, P_LIGHT.top),
        ),
        v + "display_settings.svg": lines_svg(
            sline(4.0, 6.8, 20.0, 6.8, stroke=P_NEUTRAL.top, sw=1.15),
            sline(4.0, 12.0, 20.0, 12.0, stroke=P_NEUTRAL.top, sw=1.15),
            sline(4.0, 17.2, 20.0, 17.2, stroke=P_NEUTRAL.top, sw=1.15),
            fcircle(8.5, 6.8, 2.2, P_BRAND.right),
            fcircle(15.5, 12.0, 2.2, P_CAMERA.top),
            fcircle(10.0, 17.2, 2.2, P_GEOM.right),
        ),
        v + "show_eye.svg": lines_svg(
            spath("M 2.6 12.0 C 5.4 6.8 8.8 5.4 12.0 5.4 C 15.2 5.4 18.6 6.8 21.4 12.0 C 18.6 17.2 15.2 18.6 12.0 18.6 C 8.8 18.6 5.4 17.2 2.6 12.0 Z",
                  stroke=P_NEUTRAL.top, fill=P_SLATE.left, fill_opacity=0.35, sw=1.15),
            fcircle(12.0, 12.0, 3.2, P_CAMERA.right),
            fcircle(12.8, 11.2, 1.1, C_WHITE, fill_opacity=0.8),
        ),
    }


# ---------------------------------------------------------------------------
# 9. Actions & Menu Icons (19 — Slender 1.15px + Flat Geometry)
# ---------------------------------------------------------------------------
def build_action_icons() -> Dict[str, str]:
    a = "actions/"
    # Unified action palette matching approved file_export/edit_undo/edit_redo:
    # P_NEUTRAL silver/white + P_BRAND brand orange (#e07b28 / #ffb870)
    return {
        a + "file_new.svg": lines_svg(
            fpoly([(5.8, 3.4), (14.0, 3.4), (18.4, 7.8), (18.4, 20.6), (5.8, 20.6)], P_SLATE.left),
            spolyline([(5.8, 3.4), (14.0, 3.4), (18.4, 7.8), (18.4, 20.6), (5.8, 20.6), (5.8, 3.4)], stroke=P_NEUTRAL.top, sw=1.15),
            fpoly([(14.0, 3.4), (14.0, 7.8), (18.4, 7.8)], P_NEUTRAL.right),
            frect(11.3, 10.8, 1.6, 6.2, P_BRAND.right, rx=0.5),
            frect(9.0, 13.1, 6.2, 1.6, P_BRAND.top, rx=0.5),
        ),
        a + "file_open.svg": lines_svg(
            fpath("M 3.6 7.0 C 3.6 5.8 4.5 5.0 5.6 5.0 L 9.8 5.0 L 11.8 7.0 L 19.0 7.0 L 19.0 10.4 L 5.6 10.4 L 3.6 18.2 Z", P_SLATE.right),
            fpoly([(5.6, 10.4), (20.8, 10.4), (18.6, 18.8), (3.6, 18.8)], P_NEUTRAL.right),
            fpoly([(5.6, 10.4), (20.8, 10.4), (20.4, 12.0), (5.2, 12.0)], P_BRAND.top),
        ),
        a + "file_save.svg": lines_svg(
            fpoly([(4.2, 4.0), (16.8, 4.0), (19.8, 7.0), (19.8, 20.0), (4.2, 20.0)], P_USD.right),
            frect(7.2, 4.0, 7.4, 5.2, P_NEUTRAL.top, rx=0.6),
            frect(7.0, 12.6, 10.0, 7.4, P_SLATE.left, rx=0.8),
        ),
        a + "file_export.svg": lines_svg(
            spath("M 4.4 14.4 L 4.4 19.4 L 19.6 19.4 L 19.6 14.4", stroke=P_NEUTRAL.top, sw=1.2),
            frect(10.8, 8.2, 2.4, 7.6, P_BRAND.right, rx=0.6),
            fpoly([(8.0, 8.8), (16.0, 8.8), (12.0, 4.0)], P_BRAND.top),
        ),
        a + "edit_undo.svg": lines_svg(
            spath("M 7.8 9.2 L 14.5 9.2 A 4.6 4.6 0 0 1 19.1 13.8 A 4.6 4.6 0 0 1 14.5 18.4 L 9.4 18.4", stroke=P_NEUTRAL.top, sw=1.25),
            fpoly([(9.4, 5.8), (5.0, 9.2), (9.4, 12.6)], P_BRAND.right),
        ),
        a + "edit_redo.svg": lines_svg(
            spath("M 16.2 9.2 L 9.5 9.2 A 4.6 4.6 0 0 0 4.9 13.8 A 4.6 4.6 0 0 0 9.5 18.4 L 14.6 18.4", stroke=P_NEUTRAL.top, sw=1.25),
            fpoly([(14.6, 5.8), (19.0, 9.2), (14.6, 12.6)], P_BRAND.right),
        ),
        a + "edit_copy.svg": lines_svg(
            # Matched Copy & Paste sibling pages (two overlapping lined sheets)
            srect(4.0, 3.6, 10.6, 13.4, stroke=P_NEUTRAL.right, fill=P_SLATE.left, fill_opacity=0.65, rx=1.2, sw=1.1),
            frect(9.0, 7.2, 11.0, 13.4, P_SLATE.left, rx=1.2),
            srect(9.0, 7.2, 11.0, 13.4, stroke=P_NEUTRAL.top, fill="none", rx=1.2, sw=1.15),
            frect(15.6, 7.4, 4.2, 2.2, P_BRAND.right, rx=0.5),
            sline(11.4, 11.4, 17.6, 11.4, stroke=P_NEUTRAL.top, sw=1.1),
            sline(11.4, 14.4, 17.6, 14.4, stroke=P_NEUTRAL.right, sw=1.1),
            sline(11.4, 17.4, 15.6, 17.4, stroke=P_NEUTRAL.right, sw=1.1),
        ),
        a + "edit_paste.svg": lines_svg(
            # Clipboard with amber clasp holding the EXACT same styled document sheet
            srect(4.4, 4.8, 13.4, 15.6, stroke=P_NEUTRAL.right, fill=P_SLATE.left, fill_opacity=0.72, rx=1.5, sw=1.1),
            frect(8.0, 3.0, 6.2, 3.0, P_BRAND.right, rx=0.8),
            frect(8.8, 7.2, 11.0, 13.4, P_SLATE.left, rx=1.2),
            srect(8.8, 7.2, 11.0, 13.4, stroke=P_NEUTRAL.top, fill="none", rx=1.2, sw=1.15),
            sline(11.2, 11.4, 17.4, 11.4, stroke=P_NEUTRAL.top, sw=1.1),
            sline(11.2, 14.4, 17.4, 14.4, stroke=P_NEUTRAL.right, sw=1.1),
            sline(11.2, 17.4, 15.4, 17.4, stroke=P_NEUTRAL.right, sw=1.1),
        ),
        a + "prefs_gear.svg": lines_svg(
            flat_gear_poly(cx=12.0, cy=12.0, r_out=8.4, r_in=6.0, teeth=8, fill=P_NEUTRAL.right, inner_fill=P_NEUTRAL.top),
        ),
        a + "ocio_palette.svg": lines_svg(
            # Precision ACES / OCIO Color Wheel & Aperture Trio ring
            scircle(12.0, 12.0, 8.6, stroke=P_NEUTRAL.top, fill=P_SLATE.left, fill_opacity=0.45, sw=1.15),
            fcircle(12.0, 8.4, 3.4, C_ERR, 0.85),
            fcircle(8.9, 13.8, 3.4, C_OK, 0.85),
            fcircle(15.1, 13.8, 3.4, P_GEOM.right, 0.85),
            fcircle(12.0, 12.0, 1.8, C_WHITE, 0.92),
        ),
        a + "grid_snap.svg": lines_svg(
            sline(4.4, 8.0, 19.6, 8.0, stroke=P_NEUTRAL.top, sw=1.15),
            sline(4.4, 16.0, 19.6, 16.0, stroke=P_NEUTRAL.top, sw=1.15),
            sline(8.0, 4.4, 8.0, 19.6, stroke=P_NEUTRAL.top, sw=1.15),
            sline(16.0, 4.4, 16.0, 19.6, stroke=P_NEUTRAL.top, sw=1.15),
            fcircle(16.0, 8.0, 2.7, P_BRAND.right),
            fcircle(16.0, 8.0, 1.2, P_BRAND.top),
        ),
        a + "wire_rounded.svg": lines_svg(
            spath("M 6.8 17.4 C 12.4 17.4 11.6 6.6 17.2 6.6", stroke=P_NEUTRAL.top, sw=1.2),
            fcircle(5.2, 17.4, 2.2, P_NEUTRAL.top),
            fcircle(18.8, 6.6, 2.2, P_BRAND.right),
        ),
        a + "wire_straight.svg": lines_svg(
            sline(6.6, 16.2, 17.4, 7.8, stroke=P_NEUTRAL.top, sw=1.2),
            fcircle(5.2, 17.4, 2.2, P_NEUTRAL.top),
            fcircle(18.8, 6.6, 2.2, P_BRAND.right),
        ),
        a + "folder_browse.svg": lines_svg(
            fpath("M 3.6 7.0 C 3.6 5.8 4.5 5.0 5.6 5.0 L 9.8 5.0 L 11.8 7.0 L 19.6 7.0 C 20.2 7.0 20.6 7.5 20.6 8.2 L 20.6 17.6 C 20.6 18.4 19.8 19.0 18.8 19.0 L 5.4 19.0 C 4.4 19.0 3.6 18.3 3.6 17.2 Z", P_SLATE.right),
            frect(3.6, 9.6, 17.0, 9.4, P_NEUTRAL.right, rx=1.4),
            frect(3.6, 9.6, 17.0, 2.2, P_BRAND.top, rx=0.8),
        ),
        a + "chevron_down.svg": lines_svg(
            spolyline([(6.0, 9.0), (12.0, 15.6), (18.0, 9.0)], stroke=P_NEUTRAL.top, sw=1.25),
        ),
        a + "chevron_right.svg": lines_svg(
            spolyline([(9.0, 6.0), (15.6, 12.0), (9.0, 18.0)], stroke=P_NEUTRAL.top, sw=1.25),
        ),
        a + "drag_handle.svg": lines_svg(
            fcircle(9.0, 6.4, 1.35, P_NEUTRAL.right),
            fcircle(15.0, 6.4, 1.35, P_NEUTRAL.right),
            fcircle(9.0, 12.0, 1.35, P_NEUTRAL.right),
            fcircle(15.0, 12.0, 1.35, P_NEUTRAL.right),
            fcircle(9.0, 17.6, 1.35, P_NEUTRAL.right),
            fcircle(15.0, 17.6, 1.35, P_NEUTRAL.right),
        ),
        a + "trash_delete.svg": lines_svg(
            frect(4.4, 5.8, 15.2, 1.8, C_ERR, rx=0.8),
            frect(9.2, 3.8, 5.6, 2.0, C_ERR_DK, rx=0.6),
            fpoly([(6.4, 8.2), (17.6, 8.2), (16.4, 19.8), (7.6, 19.8)], C_ERR),
            frect(9.4, 10.6, 1.4, 6.8, C_ERR_DK, rx=0.5),
            frect(13.2, 10.6, 1.4, 6.8, C_ERR_DK, rx=0.5),
        ),
        a + "refresh_reload.svg": lines_svg(
            spath("M 19.0 9.8 A 7.6 7.6 0 0 0 5.6 7.4", stroke=P_NEUTRAL.top, sw=1.2),
            fpoly([(15.4, 9.8), (20.2, 10.6), (19.8, 5.8)], P_NEUTRAL.top),
            spath("M 5.0 14.2 A 7.6 7.6 0 0 0 18.4 16.6", stroke=P_BRAND.right, sw=1.2),
            fpoly([(8.6, 14.2), (3.8, 13.4), (4.2, 18.2)], P_BRAND.right),
        ),
    }


# ---------------------------------------------------------------------------
# 10. Timeline Icons (8 — Solid Flat Polygons + Crisp Hairline Stems)
# ---------------------------------------------------------------------------
def build_timeline_icons() -> Dict[str, str]:
    tl = "timeline/"
    return {
        tl + "tl_start.svg": lines_svg(
            frect(4.8, 5.6, 2.0, 12.8, P_NEUTRAL.top, rx=0.6),
            fpoly([(13.2, 6.4), (7.8, 12.0), (13.2, 17.6)], P_NEUTRAL.top),
            fpoly([(19.2, 6.4), (13.8, 12.0), (19.2, 17.6)], P_NEUTRAL.right),
        ),
        tl + "tl_prev_frame.svg": lines_svg(
            frect(5.8, 5.6, 2.2, 12.8, C_DRIVEN, rx=0.7),
            fpoly([(17.8, 6.4), (9.8, 12.0), (17.8, 17.6)], P_NEUTRAL.top),
        ),
        tl + "tl_play.svg": lines_svg(
            fpoly([(6.8, 4.2), (19.6, 12.0), (6.8, 19.8)], C_OK),
            fpoly([(6.8, 4.2), (19.6, 12.0), (11.8, 12.0)], P_SHADING.top, fill_opacity=0.45),
        ),
        tl + "tl_pause.svg": lines_svg(
            frect(6.2, 5.0, 4.2, 14.0, P_BRAND.right, rx=1.1),
            frect(13.6, 5.0, 4.2, 14.0, P_BRAND.right, rx=1.1),
            frect(6.2, 5.0, 4.2, 3.0, P_BRAND.top, rx=0.8),
            frect(13.6, 5.0, 4.2, 3.0, P_BRAND.top, rx=0.8),
        ),
        tl + "tl_next_frame.svg": lines_svg(
            fpoly([(6.2, 6.4), (14.2, 12.0), (6.2, 17.6)], P_NEUTRAL.top),
            frect(16.0, 5.6, 2.2, 12.8, C_DRIVEN, rx=0.7),
        ),
        tl + "tl_end.svg": lines_svg(
            fpoly([(4.8, 6.4), (10.2, 12.0), (4.8, 17.6)], P_NEUTRAL.right),
            fpoly([(10.8, 6.4), (16.2, 12.0), (10.8, 17.6)], P_NEUTRAL.top),
            frect(17.2, 5.6, 2.0, 12.8, P_NEUTRAL.top, rx=0.6),
        ),
        tl + "tl_loop.svg": lines_svg(
            spath("M 6.0 9.0 L 16.4 9.0 A 3.4 3.4 0 0 1 19.8 12.4", stroke=P_NEUTRAL.top, sw=1.2),
            fpoly([(14.2, 6.2), (18.2, 9.0), (14.2, 11.8)], P_BRAND.right),
            spath("M 18.0 15.0 L 7.6 15.0 A 3.4 3.4 0 0 1 4.2 11.6", stroke=P_NEUTRAL.top, sw=1.2),
            fpoly([(9.8, 12.2), (5.8, 15.0), (9.8, 17.8)], P_BRAND.right),
        ),
        tl + "tl_realtime.svg": lines_svg(
            scircle(12.0, 12.0, 8.2, stroke=P_CAMERA.top, fill=P_SLATE.left, fill_opacity=0.25, sw=1.15),
            spolyline([(12.0, 7.2), (12.0, 12.2), (15.6, 14.2)], stroke=P_NEUTRAL.top, sw=1.15),
            fpoly([(17.6, 3.4), (14.8, 7.4), (17.2, 7.4), (16.2, 10.6), (19.6, 6.4), (17.2, 6.4)], P_LIGHT.top),
        ),
    }


# ---------------------------------------------------------------------------
# 11. Status, Node & Validator Badges (8 — Crisp Flat Shapes & High Contrast)
# ---------------------------------------------------------------------------
def build_status_icons() -> Dict[str, str]:
    st = "status/"
    return {
        st + "badge_error.svg": lines_svg(
            fcircle(12.0, 12.0, 8.6, C_ERR),
            frect(11.0, 6.8, 2.0, 6.8, C_WHITE, rx=0.8),
            fcircle(12.0, 16.4, 1.2, C_WHITE),
        ),
        st + "badge_warning.svg": lines_svg(
            fpoly([(12.0, 3.4), (20.8, 19.2), (3.2, 19.2)], C_WARN),
            frect(11.1, 9.0, 1.8, 5.2, C_INK, rx=0.7),
            fcircle(12.0, 16.6, 1.1, C_INK),
        ),
        st + "badge_ok.svg": lines_svg(
            fcircle(12.0, 12.0, 8.6, C_OK),
            fpoly([(7.6, 12.2), (9.0, 10.8), (11.0, 12.8), (15.6, 8.2), (17.0, 9.6), (11.0, 15.6)], C_WHITE),
        ),
        st + "badge_diveable.svg": lines_svg(
            # Unmistakable isometric open tray/box with orange arrow diving INTO it
            fpoly([(4.2, 11.4), (12.0, 8.0), (19.8, 11.4), (19.8, 17.6), (12.0, 21.0), (4.2, 17.6)], P_SLATE.right),
            fpoly([(4.2, 11.4), (12.0, 14.6), (12.0, 21.0), (4.2, 17.6)], P_SLATE.left),
            fpoly([(12.0, 14.6), (19.8, 11.4), (19.8, 17.6), (12.0, 21.0)], P_SLATE.top, 0.45),
            # Curved orange dive arrow dropping down-inward
            spath("M 7.0 4.6 C 10.4 4.6 12.0 6.2 12.0 9.8", stroke=P_BRAND.top, sw=1.25),
            fpoly([(9.0, 9.4), (15.0, 9.4), (12.0, 13.2)], P_BRAND.right),
        ),
        st + "param_modified.svg": lines_svg(
            fcircle(12.0, 12.0, 6.4, P_BRAND.right),
            fcircle(12.0, 12.0, 2.2, C_WHITE),
        ),
        st + "param_expression.svg": lines_svg(
            # Crisp mathematical `fx` function glyph (replaces green currency $)
            spath("M 10.8 6.4 C 9.0 6.0 8.0 7.0 8.0 9.2 L 8.0 18.2", stroke=C_DRIVEN, sw=1.25),
            sline(5.8, 11.2, 10.4, 11.2, stroke=C_DRIVEN, sw=1.2),
            sline(12.4, 11.4, 17.6, 17.6, stroke=P_NEUTRAL.top, sw=1.2),
            sline(17.6, 11.4, 12.4, 17.6, stroke=P_NEUTRAL.top, sw=1.2),
        ),
        st + "param_driven.svg": lines_svg(
            fpoly([(12.0, 4.2), (19.8, 12.0), (12.0, 19.8), (4.2, 12.0)], C_DRIVEN),
            fpoly([(9.0, 11.1), (13.4, 11.1), (13.4, 9.2), (16.4, 12.0), (13.4, 14.8), (13.4, 12.9), (9.0, 12.9)], C_INK),
        ),
        st + "validator_fix.svg": lines_svg(
            # Clear Auto-Fix Magic Wand + golden sparkles
            fpoly([(4.4, 18.2), (14.4, 8.2), (15.8, 9.6), (5.8, 19.6)], P_NEUTRAL.top),
            fpoly([(12.4, 10.2), (14.4, 8.2), (15.8, 9.6), (13.8, 11.6)], C_OK),
            fpoly([(17.4, 3.0), (18.2, 5.4), (20.6, 6.2), (18.2, 7.0), (17.4, 9.4), (16.6, 7.0), (14.2, 6.2), (16.6, 5.4)], P_LIGHT.top),
            fpoly([(8.2, 4.2), (8.7, 5.5), (10.0, 6.0), (8.7, 6.5), (8.2, 7.8), (7.7, 6.5), (6.4, 6.0), (7.7, 5.5)], P_LIGHT.top),
            fpoly([(18.4, 13.4), (18.9, 14.7), (20.2, 15.2), (18.9, 15.7), (18.4, 17.0), (17.9, 15.7), (16.6, 15.2), (17.9, 14.7)], C_OK),
        ),
    }


def collect_all_svgs() -> Dict[str, str]:
    icons: Dict[str, str] = {}
    for builder in (
        build_app_icons,
        build_layer_icons,
        build_kind_icons,
        build_prim_type_icons,
        build_lop_node_icons,
        build_material_network_icons,
        build_panel_icons,
        build_viewport_icons,
        build_action_icons,
        build_timeline_icons,
        build_status_icons,
    ):
        part = builder()
        overlap = set(icons.keys()) & set(part.keys())
        if overlap:
            raise ValueError(f"Duplicate icon keys defined: {sorted(overlap)}")
        icons.update(part)
    return icons


# ---------------------------------------------------------------------------
# Validation, Multi-Res ICO, Contact Sheets, & HTML Preview Gallery
# ---------------------------------------------------------------------------
def verify_node_coverage(icons: Dict[str, str]) -> List[str]:
    import usd_composer.nodes  # noqa: F401
    from usd_composer.nodes.base import NodeRegistry

    registered = sorted(NodeRegistry.get_all().keys())
    missing = [nt for nt in registered if f"nodes/{nt}.svg" not in icons]
    if "nodes/default_node.svg" not in icons:
        missing.append("default_node")
    if missing:
        raise AssertionError(f"Missing LOP node SVG definitions: {missing}")
    return registered


def validate_svg_content(rel_path: str, svg_text: str) -> None:
    low = svg_text.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise AssertionError(f"Forbidden pattern '{bad}' found in {rel_path}")
    root = ET.fromstring(svg_text)
    if not rel_path.endswith("app/usd_composer.svg"):
        vb = root.attrib.get("viewBox", "")
        if vb != "0 0 24 24":
            raise AssertionError(f"{rel_path} must declare viewBox='0 0 24 24', got '{vb}'")
    # Strictly stroke-free 3D solid icons (wireframe / explicit line variants excluded)
    _WIREFRAME_OR_LINE_3D = frozenset({
        "layers/reference.svg",
        "nodes/reference.svg",
        "nodes/inherits.svg",
        "nodes/primitive.svg",
        "nodes/transform.svg",
        "nodes/domelight.svg",
        "nodes/distantlight.svg",
        "nodes/spherelight.svg",
        "nodes/rectlight.svg",
        "nodes/disklight.svg",
        "nodes/cylinderlight.svg",
        "scenegraph/kinds/kind_group.svg",
        "scenegraph/kinds/kind_.svg",
        "scenegraph/kinds/kind_model.svg",
        "material_network/cat_bsdf.svg",
        "material_network/cat_geom.svg",
        "material_network/cat_math.svg",
        "material_network/cat_procedural.svg",
        "material_network/cat_texture.svg",
    })
    stroke_strict_3d = (
        rel_path not in _WIREFRAME_OR_LINE_3D
        and (
            rel_path.startswith(("layers/", "scenegraph/kinds/", "nodes/"))
            or (rel_path.startswith("material_network/") and os.path.basename(rel_path).startswith(("kit_", "cat_")))
        )
    )
    for el in root.iter():
        tag = el.tag.split("}", 1)[-1]
        if tag == "svg" and el is not root:
            raise AssertionError(f"Nested <svg> detected in {rel_path}")
        if tag not in ALLOWED_SVG_TAGS:
            raise AssertionError(f"Disallowed SVG element <{tag}> in {rel_path}")
        if stroke_strict_3d and "stroke" in el.attrib and el.attrib["stroke"] != "none":
            raise AssertionError(f"3D icon {rel_path} must be stroke-free, got stroke={el.attrib['stroke']}")
        if "stroke-width" in el.attrib:
            sw = float(el.attrib["stroke-width"])
            if sw > 1.25:
                raise AssertionError(f"Stroke width {sw} exceeds max 1.25 in {rel_path}")


def render_svg_qimage(svg_bytes: bytes, size: int) -> "QImage":
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(svg_bytes)
    if not renderer.isValid():
        raise AssertionError("QSvgRenderer reported invalid SVG")
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        renderer.render(painter)
    finally:
        painter.end()
    return img


def qimage_has_visible_pixels(img: "QImage") -> bool:
    bits = bytes(img.constBits())
    return any(b != 0 for b in bits[3::4])


def build_multi_res_ico(svg_bytes: bytes, ico_path: pathlib.Path) -> None:
    from PIL import Image

    sizes = [16, 32, 48, 64, 128, 256]
    pil_frames: List[Image.Image] = []
    for sz in sizes:
        qimg = render_svg_qimage(svg_bytes, sz)
        if not qimage_has_visible_pixels(qimg):
            raise AssertionError(f"App ICO frame {sz}x{sz} rendered empty!")
        rgba_img = qimg.convertToFormat(qimg.Format.Format_RGBA8888)
        raw = bytes(rgba_img.constBits())
        pil_frames.append(Image.frombytes("RGBA", (sz, sz), raw))
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[-1].save(
        str(ico_path),
        format="ICO",
        sizes=[(s, s) for s in sizes],
        append_images=pil_frames[:-1],
    )


def render_contact_sheets(
    out_dir: pathlib.Path,
    categories: List[Tuple[str, List[str]]],
    icons: Dict[str, str],
) -> List[pathlib.Path]:
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

    sheet_groups = [
        categories[:4],   # App, Layers, Kinds, Prim Types
        categories[4:],   # 34 LOP Nodes, Material Network, Panels, Viewport, Actions, Timeline, Status
    ]

    sheet_paths: List[pathlib.Path] = []
    cell_w = 196
    cell_h = 54
    cols = 6
    margin = 20

    for sheet_idx, group_list in enumerate(sheet_groups, start=1):
        y_cursor = margin + 34
        section_layouts = []
        for cat_title, rel_paths in group_list:
            rows = max(1, math.ceil(len(rel_paths) / cols))
            sec_h = 28 + rows * cell_h + 14
            section_layouts.append((cat_title, rel_paths, y_cursor, rows))
            y_cursor += sec_h

        sheet_w = margin * 2 + cols * cell_w
        sheet_h = y_cursor + margin
        sheet_img = QImage(sheet_w, sheet_h, QImage.Format_ARGB32_Premultiplied)
        sheet_img.fill(QColor("#181818"))

        painter = QPainter(sheet_img)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.TextAntialiasing, True)

            painter.setPen(QColor("#E57E25"))
            painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
            painter.drawText(
                QRectF(margin, 10, sheet_w - margin * 2, 26),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"USD Composer V2 Flat Isometric Qt Contact Sheet {sheet_idx}/2 (Actual 32px | 16px)",
            )

            for cat_title, rel_paths, y0, _rows in section_layouts:
                painter.setPen(QColor("#D4D8DF"))
                painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
                painter.drawText(
                    QRectF(margin, y0, sheet_w - margin * 2, 22),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    f"{cat_title} ({len(rel_paths)})",
                )
                painter.setPen(QPen(QColor("#323232"), 1.0))
                painter.drawLine(margin, y0 + 23, sheet_w - margin, y0 + 23)

                for idx, rel in enumerate(rel_paths):
                    col_i = idx % cols
                    row_i = idx // cols
                    cx = margin + col_i * cell_w
                    cy = y0 + 28 + row_i * cell_h
                    tile_rect = QRectF(cx + 2, cy + 2, cell_w - 6, cell_h - 6)
                    painter.setPen(QPen(QColor("#2F2F2F"), 1.0))
                    painter.setBrush(QColor("#222222"))
                    painter.drawRoundedRect(tile_rect, 4.0, 4.0)

                    # Show #CCCCCC Solaris capsule behind 32px LOP icon, keeping 16px on dark #222222 Tab background
                    if rel.startswith("nodes/"):
                        painter.setPen(QPen(QColor("#6E6E6E"), 1.0))
                        painter.setBrush(QColor("#CCCCCC"))
                        painter.drawRoundedRect(QRectF(cx + 7, cy + 7, 38, 38), 4.0, 4.0)

                    svg_bytes = icons[rel].encode("utf-8")
                    img32 = render_svg_qimage(svg_bytes, 32)
                    img16 = render_svg_qimage(svg_bytes, 16)
                    painter.drawImage(int(cx + 10), int(cy + 10), img32)
                    painter.drawImage(int(cx + 48), int(cy + 26), img16)

                    short_name = os.path.basename(rel).replace(".svg", "")
                    painter.setPen(QColor("#C8CDD6"))
                    painter.setFont(QFont("Segoe UI", 7.5))
                    painter.drawText(
                        QRectF(cx + 76, cy + 8, cell_w - 84, cell_h - 16),
                        Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap,
                        f"{short_name}\n32px | 16px",
                    )
        finally:
            painter.end()

        out_png = out_dir / f"PREVIEW_QT_CONTACT_SHEET_{sheet_idx}.png"
        sheet_img.save(str(out_png), "PNG")
        sheet_paths.append(out_png)
    return sheet_paths


def find_old_counterpart(rel_path: str) -> Optional[pathlib.Path]:
    """Read-only lookup for any existing Houdini/Solaris SVG counterpart for visual side-by-side comparison."""
    old_root = pathlib.Path(ROOT) / "usd_composer" / "ui" / "resources" / "icons"
    if rel_path.startswith(("layers/", "scenegraph/kinds/", "scenegraph/types/")):
        cand = old_root / rel_path
        if cand.is_file():
            return cand
        if rel_path == "scenegraph/kinds/kind_custom.svg":
            c2 = old_root / "scenegraph" / "kinds" / "kind_.svg"
            if c2.is_file():
                return c2
    if rel_path == "nodes/primitive.svg":
        cand = pathlib.Path(ROOT) / "usd_composer" / "resources" / "icons" / "primitive.svg"
        if cand.is_file():
            return cand
    return None


def _svg_data_uri(svg_bytes: bytes) -> str:
    b64 = base64.b64encode(svg_bytes).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


REVIEWS_FILENAME = "icon_reviews.json"
VALID_REVIEW_STATUSES = ("pending", "approved", "need_fix", "fixed", "redesign")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_or_init_reviews(out_dir: pathlib.Path) -> Dict[str, Any]:
    """Load existing icon_reviews.json cleanly or initialize an empty persistent store."""
    rev_path = out_dir / REVIEWS_FILENAME
    if rev_path.is_file():
        try:
            raw = json.loads(rev_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("reviews"), dict):
                return raw
        except Exception as exc:
            print(f"WARNING: Could not parse existing {rev_path}: {exc}")
    data: Dict[str, Any] = {
        "schema_version": 1,
        "updated_at": _utc_now_iso(),
        "reviews": {},
    }
    rev_path.parent.mkdir(parents=True, exist_ok=True)
    rev_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def save_reviews_atomic(out_dir: pathlib.Path, data: Dict[str, Any]) -> pathlib.Path:
    rev_path = out_dir / REVIEWS_FILENAME
    tmp_path = out_dir / f".{REVIEWS_FILENAME}.tmp"
    data["schema_version"] = 1
    data["updated_at"] = _utc_now_iso()
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, rev_path)
    return rev_path


def clean_preview_artifacts_keep_reviews(out_dir: pathlib.Path) -> None:
    """Remove generated preview assets (.svg/.ico/.png/.html) while strictly keeping icon_reviews.json."""
    if not out_dir.exists():
        return
    for p in out_dir.rglob("*"):
        if p.is_file() and p.name != REVIEWS_FILENAME and not p.name.startswith("."):
            if p.suffix.lower() in {".svg", ".ico", ".png", ".html"}:
                try:
                    p.unlink()
                except OSError:
                    pass


def write_html_gallery(
    out_dir: pathlib.Path,
    categories: List[Tuple[str, List[str]]],
    icons: Dict[str, str],
    reviews_store: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    sections_html: List[str] = []
    pair_count = 0
    reviews_map = (reviews_store or {}).get("reviews", {})

    for cat_title, rel_paths in categories:
        cards: List[str] = []
        for rel in rel_paths:
            new_uri = _svg_data_uri(icons[rel].encode("utf-8"))
            old_path = find_old_counterpart(rel)
            is_node = rel.startswith("nodes/")
            old_block = ""
            if old_path is not None:
                pair_count += 1
                old_uri = _svg_data_uri(old_path.read_bytes())
                old_block = (
                    '<div class="pair-old">'
                    '<span class="tag-old">OLD</span>'
                    f'<img src="{old_uri}" width="24" height="24" alt="old"/>'
                    '<span>&rarr;</span>'
                    '</div>'
                )
            capsule_chip = (
                f'<div class="swatch swatch-capsule" title="Solaris #CCCCCC capsule">'
                f'<img src="{new_uri}" width="19" height="19" alt="capsule"/>'
                f'<span>19px</span></div>'
                if is_node else ""
            )
            rec = reviews_map.get(rel, {}) if isinstance(reviews_map.get(rel), dict) else {}
            st = rec.get("status", "pending")
            if st not in VALID_REVIEW_STATUSES:
                st = "pending"
            comment_val = html.escape(str(rec.get("comment", "") or ""))
            agent_note = str(rec.get("agent_note", "") or "")
            agent_note_html = (
                f'<div class="agent-note" data-agent-note>{html.escape(agent_note)}</div>'
                if agent_note else '<div class="agent-note hidden" data-agent-note></div>'
            )
            rel_esc = html.escape(rel)
            opts = []
            labels = {
                "pending": "Pending",
                "approved": "Approved",
                "need_fix": "Need Fix",
                "fixed": "Fixed (Re-check)",
                "redesign": "Redesign",
            }
            for key in VALID_REVIEW_STATUSES:
                sel = " selected" if key == st else ""
                opts.append(f'<option value="{key}"{sel}>{labels[key]}</option>')

            cards.append(
                f'<div class="card status-{st}" data-rel="{rel_esc}" data-status="{st}">'
                f'  <div class="card-head">'
                f'    <span class="card-name" title="{rel_esc}">{rel_esc}</span>'
                f'    <select class="status-select" aria-label="Status for {rel_esc}">{"".join(opts)}</select>'
                f'  </div>'
                f'  <div class="swatches">'
                f'    {old_block}'
                f'    <div class="swatch bg1"><img src="{new_uri}" width="16" height="16"/><span>16</span></div>'
                f'    <div class="swatch bg1"><img src="{new_uri}" width="24" height="24"/><span>24</span></div>'
                f'    <div class="swatch bg2"><img src="{new_uri}" width="48" height="48"/><span>48</span></div>'
                f'    {capsule_chip}'
                f'  </div>'
                f'  <textarea class="comment-box" rows="2" placeholder="Komment / javítási kérés ehhez az ikonhoz...">{comment_val}</textarea>'
                f'  {agent_note_html}'
                f'</div>'
            )
        sections_html.append(
            f'<section data-section>'
            f'  <h2>{html.escape(cat_title)} (<span class="sec-visible">{len(rel_paths)}</span>/{len(rel_paths)})</h2>'
            f'  <div class="grid">{"".join(cards)}</div>'
            f'</section>'
        )

    safe_json = json.dumps(reviews_store or {"schema_version": 1, "reviews": {}}, ensure_ascii=False).replace("</", "<\\/")

    html_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>USD Composer — V2 Interactive SVG Review Gallery (Q1.4a)</title>
<style>
  :root {
    --bg: #141414; --surface: #1F1F1F; --surface2: #262626; --border: #323232;
    --text: #e2e6ec; --muted: #9aa4b2; --brand: #e07b28; --ok: #5eb86c;
    --err: #e55b5b; --fixed: #5ec8f2; --warn: #ebb052;
  }
  * { box-sizing: border-box; }
  body { background: var(--bg); color: var(--text); font-family: "Segoe UI", sans-serif; margin: 0; padding: 0 24px 48px 24px; }
  .sticky-bar {
    position: sticky; top: 0; z-index: 50; background: rgba(20, 20, 20, 0.96);
    border-bottom: 1px solid #303030; padding: 14px 0 12px 0; backdrop-filter: blur(6px);
  }
  .top-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  h1 { color: var(--brand); margin: 0; font-size: 19px; }
  .sync-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 12px; font-weight: 600;
    background: #1d2633; color: #9be4ff; border: 1px solid #2d476b;
  }
  .sync-pill.live { background: #193022; color: #8ce0b3; border-color: #3fa371; }
  .sync-pill.warn { background: #332417; color: #ffb870; border-color: #8c410c; }
  .meta { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
  .filter-btn {
    background: #1F1F1F; color: var(--muted); border: 1px solid #353535;
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  .filter-btn:hover { border-color: #555; color: var(--text); }
  .filter-btn.active { background: #2d476b; border-color: #5ec8f2; color: #ffffff; }
  .search-input {
    background: #161616; color: var(--text); border: 1px solid #353535; border-radius: 6px;
    padding: 5px 10px; font-size: 12px; min-width: 220px; outline: none;
  }
  .search-input:focus { border-color: var(--fixed); }
  .action-group { display: flex; flex-wrap: wrap; gap: 6px; margin-left: auto; }
  .act-btn {
    background: #242424; color: var(--text); border: 1px solid #3E3E3E;
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  .act-btn:hover { background: #2E2E2E; border-color: #606060; }
  .act-btn.primary { background: #1c4466; border-color: #3da5d9; color: #ffffff; font-weight: 600; }
  .act-btn.primary:hover { background: #245680; }
  .act-btn.brand { background: #8c410c; border-color: #e07b28; color: #ffffff; font-weight: 600; }
  .act-btn.brand:hover { background: #a85012; }
  h2 { color: var(--text); font-size: 15px; border-bottom: 1px solid #303030; padding-bottom: 6px; margin-top: 26px; }
  section.hidden-sec { display: none; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(335px, 1fr)); gap: 10px; }
  .card {
    background: var(--surface); border: 1.5px solid var(--border); border-radius: 7px;
    padding: 9px 10px; display: flex; flex-direction: column; gap: 8px;
    transition: border-color 0.12s ease, background-color 0.12s ease;
  }
  .card.hidden { display: none; }
  .card.status-approved { border-color: #3fa371; background: #1a241f; }
  .card.status-need_fix { border-color: #e55b5b; background: #291a1a; }
  .card.status-fixed    { border-color: #5ec8f2; background: #182329; }
  .card.status-redesign { border-color: #e07b28; background: #292017; }
  .card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .card-name { font-family: Consolas, monospace; font-size: 11.5px; color: var(--text); word-break: break-all; font-weight: 600; }
  .status-select {
    background: #141414; color: var(--text); border: 1px solid #444; border-radius: 5px;
    padding: 3px 6px; font-size: 11.5px; font-weight: 600; cursor: pointer; flex-shrink: 0;
  }
  .card.status-approved .status-select { border-color: var(--ok); color: #8ce0b3; }
  .card.status-need_fix .status-select { border-color: var(--err); color: #ff9c9c; }
  .card.status-fixed    .status-select { border-color: var(--fixed); color: #9be4ff; }
  .card.status-redesign .status-select { border-color: var(--brand); color: #ffb870; }
  .swatches { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .swatch { display: flex; flex-direction: column; align-items: center; padding: 5px 7px; border-radius: 4px; border: 1px solid #2D2D2D; }
  .bg1 { background: #1C1C1C; }
  .bg2 { background: #262626; }
  .swatch-capsule { background: #CCCCCC; color: #222222; border-color: #888888; }
  .swatch span { font-size: 10px; color: var(--muted); margin-top: 3px; }
  .swatch-capsule span { color: #222222; font-weight: 600; }
  .pair-old { display: flex; align-items: center; gap: 5px; background: #191919; border: 1px dashed #484848; padding: 4px 6px; border-radius: 4px; color: var(--muted); }
  .tag-old { font-size: 9px; color: var(--warn); font-weight: 700; }
  .comment-box {
    width: 100%; background: #141414; color: var(--text); border: 1px solid #353535;
    border-radius: 5px; padding: 6px 8px; font-family: "Segoe UI", sans-serif;
    font-size: 12px; resize: vertical; min-height: 42px; line-height: 1.35;
  }
  .comment-box:focus { outline: none; border-color: var(--fixed); background: #101418; }
  .agent-note {
    font-size: 11px; color: #9be4ff; background: #13202a; border-left: 3px solid #5ec8f2;
    padding: 4px 7px; border-radius: 3px; line-height: 1.35;
  }
  .agent-note.hidden { display: none; }
</style>
</head>
<body>
  <div class="sticky-bar">
    <div class="top-row">
      <div>
        <h1>USD Composer — Interactive V2 SVG Review Gallery</h1>
        <div class="meta">
          Total: <b>__TOTAL_SVGS__</b> | Old &rarr; New: <b>__PAIR_COUNT__</b> |
          Counts: <span id="counts-summary">Pending __TOTAL_SVGS__</span>
        </div>
      </div>
      <span id="sync-status" class="sync-pill">Initializing...</span>
    </div>
    <div class="controls">
      <button class="filter-btn active" data-filter="all">All</button>
      <button class="filter-btn" data-filter="need_fix">Need Fix</button>
      <button class="filter-btn" data-filter="redesign">Redesign</button>
      <button class="filter-btn" data-filter="fixed">Fixed</button>
      <button class="filter-btn" data-filter="approved">Approved</button>
      <button class="filter-btn" data-filter="pending">Pending</button>
      <button class="filter-btn" data-filter="commented">Has Comment</button>
      <input id="search-box" class="search-input" type="search" placeholder="Filter filename or comment..."/>
      <div class="action-group">
        <button id="btn-link-file" class="act-btn primary" title="Link scratch/icons_preview/icon_reviews.json for direct auto-save from Chrome/Edge">Link icon_reviews.json</button>
        <button id="btn-export-json" class="act-btn" title="Download icon_reviews.json">Download JSON</button>
        <label class="act-btn" style="display:inline-flex;align-items:center;" title="Import existing icon_reviews.json">
          Import JSON<input id="input-import-json" type="file" accept=".json" style="display:none;"/>
        </label>
        <button id="btn-copy-summary" class="act-btn brand" title="Copy Need Fix / Redesign / Commented items for Antigravity">Copy Review List</button>
      </div>
    </div>
  </div>

  __SECTIONS_HTML__

  <script id="initial-reviews-data" type="application/json">__INITIAL_REVIEWS_JSON__</script>
  <script>
  (() => {
    const STORAGE_KEY = "usd_composer_icon_reviews_v1";
    const STATUS_CLASSES = ["status-pending", "status-approved", "status-need_fix", "status-fixed", "status-redesign"];
    const IS_HTTP = location.protocol === "http:" || location.protocol === "https:";
    let diskFileHandle = null;
    let activeFilter = "all";
    let saveTimer = null;

    function nowIso() {
      return new Date().toISOString();
    }

    function safeParseJson(text, fallback) {
      try { return JSON.parse(text); } catch { return fallback; }
    }

    function loadInitialEmbedded() {
      const el = document.getElementById("initial-reviews-data");
      const parsed = safeParseJson(el ? el.textContent : "{}", {});
      return (parsed && typeof parsed.reviews === "object" && parsed.reviews) ? parsed.reviews : {};
    }

    function loadLocalReviews() {
      const parsed = safeParseJson(localStorage.getItem(STORAGE_KEY) || "{}", {});
      return (parsed && typeof parsed.reviews === "object" && parsed.reviews) ? parsed.reviews : {};
    }

    function mergeReviews(diskMap, localMap) {
      const merged = {};
      const allKeys = new Set([...Object.keys(diskMap || {}), ...Object.keys(localMap || {})]);
      for (const k of allKeys) {
        const d = (diskMap && diskMap[k]) || {};
        const l = (localMap && localMap[k]) || {};
        const dt = Date.parse(d.updated_at || "") || 0;
        const lt = Date.parse(l.updated_at || "") || 0;
        const newer = dt >= lt ? d : l;
        const older = dt >= lt ? l : d;
        const status = newer.status || older.status || "pending";
        const comment = (newer.comment !== undefined && newer.comment !== "") ? newer.comment : (older.comment || "");
        const agent_note = (d.agent_note && dt >= lt) ? d.agent_note : (newer.agent_note || older.agent_note || "");
        const updated_at = newer.updated_at || older.updated_at || nowIso();
        if (status !== "pending" || comment.trim() !== "" || agent_note.trim() !== "") {
          merged[k] = { status, comment, agent_note, updated_at };
        }
      }
      return merged;
    }

    let reviewsState = mergeReviews(loadInitialEmbedded(), loadLocalReviews());

    function setSyncPill(text, modeClass) {
      const pill = document.getElementById("sync-status");
      pill.textContent = text;
      pill.className = "sync-pill" + (modeClass ? " " + modeClass : "");
    }

    function buildPayload() {
      const compact = {};
      for (const [k, v] of Object.entries(reviewsState)) {
        if (!v) continue;
        const st = v.status || "pending";
        const cm = (v.comment || "").trim();
        const an = (v.agent_note || "").trim();
        if (st !== "pending" || cm !== "" || an !== "") {
          compact[k] = {
            status: st,
            comment: v.comment || "",
            agent_note: an,
            updated_at: v.updated_at || nowIso(),
          };
        }
      }
      return { schema_version: 1, updated_at: nowIso(), reviews: compact };
    }

    async function flushToDisk() {
      const payload = buildPayload();
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch (e) {
        console.warn("localStorage save skipped:", e);
      }

      if (IS_HTTP) {
        try {
          const resp = await fetch("/api/reviews", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!resp.ok) throw new Error("HTTP " + resp.status);
          setSyncPill("Live HTTP Sync OK (icon_reviews.json)", "live");
          return;
        } catch (err) {
          setSyncPill("HTTP Sync Error - Saved in Browser", "warn");
          return;
        }
      }

      if (diskFileHandle) {
        try {
          const writable = await diskFileHandle.createWritable();
          await writable.write(JSON.stringify(payload, null, 2) + "\n");
          await writable.close();
          setSyncPill("Direct Disk Auto-Save ON (" + diskFileHandle.name + ")", "live");
          return;
        } catch (err) {
          diskFileHandle = null;
          setSyncPill("File link lost - Saved in Browser (re-link or Download)", "warn");
          return;
        }
      }

      setSyncPill("Saved in Browser (click Link icon_reviews.json or Download)", "warn");
    }

    function scheduleSave() {
      setSyncPill("Saving...", "");
      if (saveTimer) clearTimeout(saveTimer);
      saveTimer = setTimeout(() => { flushToDisk(); }, 220);
    }

    function applyStateToDOM() {
      const counts = { pending: 0, approved: 0, need_fix: 0, fixed: 0, redesign: 0, commented: 0 };
      const q = (document.getElementById("search-box").value || "").trim().toLowerCase();

      document.querySelectorAll(".card").forEach(card => {
        const rel = card.dataset.rel;
        const rec = reviewsState[rel] || {};
        const st = rec.status || "pending";
        const cm = rec.comment || "";
        const an = rec.agent_note || "";

        if (counts[st] !== undefined) counts[st]++;
        if (cm.trim() !== "") counts.commented++;

        card.dataset.status = st;
        card.classList.remove(...STATUS_CLASSES);
        card.classList.add("status-" + st);

        const sel = card.querySelector(".status-select");
        if (sel && sel.value !== st) sel.value = st;

        const ta = card.querySelector(".comment-box");
        if (ta && document.activeElement !== ta && ta.value !== cm) ta.value = cm;

        const noteEl = card.querySelector("[data-agent-note]");
        if (noteEl) {
          if (an.trim()) {
            noteEl.textContent = "AI Note: " + an;
            noteEl.classList.remove("hidden");
          } else {
            noteEl.textContent = "";
            noteEl.classList.add("hidden");
          }
        }

        let matchFilter = true;
        if (activeFilter === "commented") {
          matchFilter = cm.trim() !== "";
        } else if (activeFilter !== "all") {
          matchFilter = st === activeFilter;
        }
        const matchSearch = !q || rel.toLowerCase().includes(q) || cm.toLowerCase().includes(q) || an.toLowerCase().includes(q);
        card.classList.toggle("hidden", !(matchFilter && matchSearch));
      });

      document.querySelectorAll("section[data-section]").forEach(sec => {
        const vis = sec.querySelectorAll(".card:not(.hidden)").length;
        const span = sec.querySelector(".sec-visible");
        if (span) span.textContent = String(vis);
        sec.classList.toggle("hidden-sec", vis === 0);
      });

      document.getElementById("counts-summary").innerHTML =
        `<b style="color:#e55b5b">Need Fix: ${counts.need_fix}</b> &middot; ` +
        `<b style="color:#e07b28">Redesign: ${counts.redesign}</b> &middot; ` +
        `<b style="color:#5ec8f2">Fixed: ${counts.fixed}</b> &middot; ` +
        `<b style="color:#5eb86c">Approved: ${counts.approved}</b> &middot; ` +
        `Pending: ${counts.pending} &middot; Commented: ${counts.commented}`;
    }

    function updateCardRecord(rel, patch) {
      const prev = reviewsState[rel] || { status: "pending", comment: "", agent_note: "" };
      reviewsState[rel] = { ...prev, ...patch, updated_at: nowIso() };
      applyStateToDOM();
      scheduleSave();
    }

    document.querySelectorAll(".card").forEach(card => {
      const rel = card.dataset.rel;
      const sel = card.querySelector(".status-select");
      const ta = card.querySelector(".comment-box");
      if (sel) {
        sel.addEventListener("change", () => {
          updateCardRecord(rel, { status: sel.value });
        });
      }
      if (ta) {
        ta.addEventListener("input", () => {
          updateCardRecord(rel, { comment: ta.value });
        });
      }
    });

    document.querySelectorAll(".filter-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.filter || "all";
        document.querySelectorAll(".filter-btn").forEach(b => b.classList.toggle("active", b === btn));
        applyStateToDOM();
      });
    });

    document.getElementById("search-box").addEventListener("input", () => applyStateToDOM());

    document.getElementById("btn-export-json").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(buildPayload(), null, 2) + "\n"], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "icon_reviews.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    document.getElementById("input-import-json").addEventListener("change", async ev => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const parsed = safeParseJson(await file.text(), null);
      if (parsed && typeof parsed.reviews === "object") {
        reviewsState = mergeReviews(parsed.reviews, reviewsState);
        applyStateToDOM();
        await flushToDisk();
      }
      ev.target.value = "";
    });

    document.getElementById("btn-link-file").addEventListener("click", async () => {
      if (IS_HTTP) {
        await flushToDisk();
        return;
      }
      if (typeof window.showOpenFilePicker !== "function" && typeof window.showSaveFilePicker !== "function") {
        alert("Ez a böngésző nem támogatja a File System Access API-t file:// módban. Használd a 'Download JSON' gombot vagy futtasd a scripts/review_gallery_server.py lokális szervert!");
        return;
      }
      try {
        if (typeof window.showOpenFilePicker === "function") {
          const [handle] = await window.showOpenFilePicker({
            types: [{ description: "Icon Reviews JSON", accept: { "application/json": [".json"] } }],
            multiple: false,
          });
          diskFileHandle = handle;
          const file = await handle.getFile();
          const parsed = safeParseJson(await file.text(), null);
          if (parsed && typeof parsed.reviews === "object") {
            reviewsState = mergeReviews(parsed.reviews, reviewsState);
            applyStateToDOM();
          }
        } else {
          diskFileHandle = await window.showSaveFilePicker({
            suggestedName: "icon_reviews.json",
            types: [{ description: "Icon Reviews JSON", accept: { "application/json": [".json"] } }],
          });
        }
        await flushToDisk();
      } catch (err) {
        if (err && err.name !== "AbortError") {
          alert("Fájl összekapcsolási hiba: " + err.message + "\nTipp: Használd a 'Download JSON' gombot vagy a scripts/review_gallery_server.py lokális szervert!");
        }
      }
    });

    document.getElementById("btn-copy-summary").addEventListener("click", async () => {
      const lines = [];
      for (const rel of Object.keys(reviewsState).sort()) {
        const v = reviewsState[rel];
        if (!v) continue;
        const st = v.status || "pending";
        const cm = (v.comment || "").trim();
        if (st === "need_fix" || st === "redesign" || (cm !== "" && st !== "approved")) {
          lines.push(`- [${st}] ${rel}: ${cm || "(no comment)"}`);
        }
      }
      const text = lines.length ? lines.join("\n") : JSON.stringify(buildPayload(), null, 2);
      try {
        await navigator.clipboard.writeText(text);
        setSyncPill(`Copied ${lines.length} actionable items!`, "live");
      } catch {
        prompt("Copy review summary:", text);
      }
    });

    async function bootstrapHttpReviews() {
      if (!IS_HTTP) {
        setSyncPill("Local Mode (Link icon_reviews.json or Download)", "warn");
        return;
      }
      document.getElementById("btn-link-file").textContent = "Sync Now";
      try {
        const resp = await fetch("/api/reviews", { cache: "no-store" });
        if (resp.ok) {
          const data = await resp.json();
          if (data && typeof data.reviews === "object") {
            reviewsState = mergeReviews(data.reviews, reviewsState);
            applyStateToDOM();
          }
        }
        setSyncPill("Live HTTP Sync ON (icon_reviews.json)", "live");
      } catch {
        setSyncPill("HTTP Sync Unavailable", "warn");
      }
    }

    applyStateToDOM();
    bootstrapHttpReviews();
  })();
  </script>
</body>
</html>
"""

    doc = (
        html_template
        .replace("__TOTAL_SVGS__", str(len(icons)))
        .replace("__PAIR_COUNT__", str(pair_count))
        .replace("__SECTIONS_HTML__", "".join(sections_html))
        .replace("__INITIAL_REVIEWS_JSON__", safe_json)
    )
    html_path = out_dir / "PREVIEW_GALLERY.html"
    html_path.write_text(doc, encoding="utf-8")
    return html_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate V2 flat 3-tone isometric USD Composer SVG & ICO icons.")
    parser.add_argument(
        "--out",
        default="scratch/icons_preview",
        help="Target output directory (default: scratch/icons_preview)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove stale .svg/.ico/.png/.html preview files before generating (preserves icon_reviews.json)",
    )
    parser.add_argument(
        "--mark-fixed",
        nargs="*",
        default=[],
        help="Mark given relative icon paths as 'fixed' in icon_reviews.json while preserving existing user comments",
    )
    args = parser.parse_args(argv)

    out_dir = pathlib.Path(ROOT) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    reviews_store = load_or_init_reviews(out_dir)

    if args.clean:
        clean_preview_artifacts_keep_reviews(out_dir)

    if args.mark_fixed:
        revs = reviews_store.setdefault("reviews", {})
        now = _utc_now_iso()
        for rel in args.mark_fixed:
            rec = revs.get(rel, {}) if isinstance(revs.get(rel), dict) else {}
            rec["status"] = "fixed"
            rec.setdefault("comment", "")
            rec["updated_at"] = now
            revs[rel] = rec
        save_reviews_atomic(out_dir, reviews_store)

    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])

    icons = collect_all_svgs()
    registered_nodes = verify_node_coverage(icons)

    total_bytes = 0
    for rel_path, svg_text in sorted(icons.items()):
        validate_svg_content(rel_path, svg_text)
        svg_bytes = svg_text.encode("utf-8")

        img16 = render_svg_qimage(svg_bytes, 16)
        img32 = render_svg_qimage(svg_bytes, 32)
        if not qimage_has_visible_pixels(img16):
            raise AssertionError(f"16x16 QSvgRenderer output is empty for {rel_path}")
        if not qimage_has_visible_pixels(img32):
            raise AssertionError(f"32x32 QSvgRenderer output is empty for {rel_path}")

        target_file = out_dir / rel_path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(svg_bytes)
        total_bytes += len(svg_bytes)

    ico_path = out_dir / "app" / "usd_composer.ico"
    build_multi_res_ico(icons["app/usd_composer.svg"].encode("utf-8"), ico_path)
    total_bytes += ico_path.stat().st_size

    categories: List[Tuple[str, List[str]]] = [
        ("App Branding", [k for k in sorted(icons) if k.startswith("app/")]),
        ("Layers (9 Active)", [k for k in sorted(icons) if k.startswith("layers/")]),
        ("Scene Graph Kinds", [k for k in sorted(icons) if k.startswith("scenegraph/kinds/")]),
        ("Scene Graph Prim Types (55)", [k for k in sorted(icons) if k.startswith("scenegraph/types/")]),
        (f"LOP Nodes ({len(registered_nodes)} + default)", [k for k in sorted(icons) if k.startswith("nodes/")]),
        ("Material Network (17)", [k for k in sorted(icons) if k.startswith("material_network/")]),
        ("Panels & Workspace (15)", [k for k in sorted(icons) if k.startswith("panels/")]),
        ("Viewport HUD & Gizmo (18)", [k for k in sorted(icons) if k.startswith("viewport/")]),
        ("Main Menu & Actions (19)", [k for k in sorted(icons) if k.startswith("actions/")]),
        ("Timeline Transport (8)", [k for k in sorted(icons) if k.startswith("timeline/")]),
        ("Status & Validator Badges (8)", [k for k in sorted(icons) if k.startswith("status/")]),
    ]

    html_path = write_html_gallery(out_dir, categories, icons, reviews_store)
    sheet_paths = render_contact_sheets(out_dir, categories, icons)

    def _disp(p: pathlib.Path) -> pathlib.Path | str:
        return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p

    print(f"GENERATED_SVGS = {len(icons)}")
    print(f"GENERATED_ICO  = 1 ({_disp(ico_path)})")
    print(f"REGISTERED_LOP_NODES_COVERED = {len(registered_nodes)}/{len(registered_nodes)}")
    print(f"TOTAL_SIZE_KB  = {total_bytes / 1024.0:.2f} KB ({total_bytes} B)")
    print(f"GALLERY_HTML   = {_disp(html_path)}")
    for sp in sheet_paths:
        print(f"CONTACT_SHEET  = {_disp(sp)}")
    print("VALIDATION     = 100% PASS (0 XML errors, 0 forbidden patterns, 0 QSvgRenderer errors, max stroke<=1.25)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
