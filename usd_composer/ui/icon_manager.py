"""Centralized, HiDPI-aware cached SVG icon loader for UI panels, nodes, layers, and Scene Graph."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_LOGGER = logging.getLogger(__name__)

_ICONS_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "resources", "icons"
)

_LIGHT_TYPE_ICON_MAP: Dict[str, str] = {
    "domelight": "domelight.svg",
    "distantlight": "distantlight.svg",
    "rectlight": "rectlight.svg",
    "disklight": "disklight.svg",
    "spherelight": "spherelight.svg",
    "cylinderlight": "cylinderlight.svg",
    "geometrylight": "geometrylight.svg",
    "portallight": "portallight.svg",
    "luxlight": "primtype_light.svg",
    "lightfilter": "primtype_lightfilter.svg",
}

_LAYER_ROLE_ICON_MAP: Dict[str, str] = {
    "root": "layer_root.svg",
    "session": "session.svg",
    "lop": "lop_layer.svg",
    "lop_anon": "layer_anon.svg",
    "sublayer": "sublayer.svg",
    "reference": "reference.svg",
    "payload": "payload.svg",
    "muted": "layer_mute.svg",
    "default": "usd.svg",
}

_BUILDER_ICON_MAP: Dict[str, str] = {
    "materialx": "material_network/kit_materialx.svg",
    "preview": "material_network/kit_preview.svg",
    "mdl": "material_network/kit_mdl.svg",
}

_MATERIAL_CAT_ICON_MAP: Dict[str, str] = {
    "bsdf & lama": "material_network/cat_bsdf.svg",
    "bsdf": "material_network/cat_bsdf.svg",
    "channel & convert": "material_network/cat_channel.svg",
    "channel": "material_network/cat_channel.svg",
    "color": "material_network/cat_color.svg",
    "geometry & uv": "material_network/cat_geom.svg",
    "geometry / primvar": "material_network/cat_geom.svg",
    "uv / transform": "material_network/cat_geom.svg",
    "math": "material_network/cat_math.svg",
    "output": "material_network/cat_output.svg",
    "procedural": "material_network/cat_procedural.svg",
    "surface": "material_network/cat_surface.svg",
    "surface & material": "material_network/cat_surface.svg",
    "nvidia core surface": "material_network/cat_surface.svg",
    "texture": "material_network/cat_texture.svg",
    "texture & image": "material_network/cat_texture.svg",
    "utility": "material_network/cat_utility.svg",
    "custom": "material_network/cat_utility.svg",
    "builders": "material_network/kit_materialx.svg",
}


class IconManager:
    """Thread-affine HiDPI SVG/QIcon cache avoiding repeated disk reads and SVG parsing."""

    _icon_cache: Dict[Tuple[str, int, float], QIcon] = {}
    _svg_cache: Dict[str, Optional[QSvgRenderer]] = {}
    _dir_listing_cache: Dict[str, set[str]] = {}
    _node_rel_cache: Dict[str, str] = {}

    @classmethod
    def clear_cache(cls) -> None:
        cls._icon_cache.clear()
        cls._svg_cache.clear()
        cls._dir_listing_cache.clear()
        cls._node_rel_cache.clear()

    @classmethod
    def get_icons_root(cls) -> str:
        return _ICONS_ROOT

    @classmethod
    def get_icon_path(cls, rel_path: str) -> str:
        norm = rel_path.replace("\\", "/").lstrip("/")
        full = os.path.join(_ICONS_ROOT, *norm.split("/"))
        return full.replace("\\", "/") if os.path.isfile(full) else ""

    @classmethod
    def _resolve_dpr(cls, dpr: Optional[float] = None) -> float:
        if dpr is not None:
            try:
                return max(1.0, min(4.0, round(float(dpr), 2)))
            except (TypeError, ValueError):
                return 1.0
        try:
            app = QGuiApplication.instance()
            if app is not None:
                scr = app.primaryScreen()
                if scr is not None:
                    return max(1.0, min(4.0, round(float(scr.devicePixelRatio()), 2)))
        except Exception as exc:
            _LOGGER.debug("Device pixel ratio query failed: %s", exc)
        return 1.0

    @classmethod
    def _has_file(cls, subdir: str, filename: str) -> bool:
        files = cls._dir_listing_cache.get(subdir)
        if files is None:
            full_dir = os.path.join(_ICONS_ROOT, subdir)
            if os.path.isdir(full_dir):
                files = {f.lower() for f in os.listdir(full_dir)}
            else:
                files = set()
            cls._dir_listing_cache[subdir] = files
        return filename.lower() in files

    @classmethod
    def get_svg_renderer(cls, rel_path: str) -> Optional[QSvgRenderer]:
        norm = rel_path.replace("\\", "/").lstrip("/")
        if norm in cls._svg_cache:
            return cls._svg_cache[norm]
        full = os.path.join(_ICONS_ROOT, *norm.split("/"))
        renderer: Optional[QSvgRenderer] = None
        if os.path.isfile(full):
            r = QSvgRenderer(full)
            if r.isValid():
                renderer = r
            else:
                _LOGGER.warning("Invalid SVG icon rejected: %s", full)
        cls._svg_cache[norm] = renderer
        return renderer

    @classmethod
    def get_icon(
        cls,
        rel_path: str,
        size: int = 16,
        dpr: Optional[float] = None,
    ) -> QIcon:
        norm = rel_path.replace("\\", "/").lstrip("/")
        logical_size = max(8, int(size))
        eff_dpr = cls._resolve_dpr(dpr)
        key = (norm, logical_size, eff_dpr)
        cached = cls._icon_cache.get(key)
        if cached is not None:
            return cached

        full = os.path.join(_ICONS_ROOT, *norm.split("/"))
        if not os.path.isfile(full):
            empty = QIcon()
            cls._icon_cache[key] = empty
            return empty

        if not norm.lower().endswith(".svg") or QGuiApplication.instance() is None:
            icon = QIcon(full)
            cls._icon_cache[key] = icon
            return icon

        renderer = cls.get_svg_renderer(norm)
        if renderer is None or not renderer.isValid():
            empty = QIcon()
            cls._icon_cache[key] = empty
            return empty

        icon = QIcon()
        # Rasterize crisp HiDPI pixmaps (1x + device DPR / 2x) so 125%–200% displays stay sharp
        scales = sorted({1.0, eff_dpr, 2.0})
        for sc in scales:
            px = max(8, int(round(logical_size * sc)))
            pm = QPixmap(px, px)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                renderer.render(painter, pm.rect().toRectF())
            finally:
                painter.end()
            pm.setDevicePixelRatio(sc)
            icon.addPixmap(pm)

        cls._icon_cache[key] = icon
        return icon

    @classmethod
    def get_node_icon_rel_path(
        cls,
        node_type: str,
        icon_name: Optional[str] = None,
        category: str = "",
    ) -> str:
        cache_key = f"{icon_name or ''}|{node_type}|{category}"
        cached = cls._node_rel_cache.get(cache_key)
        if cached is not None:
            return cached

        candidates: List[str] = []
        if icon_name:
            fn = icon_name if icon_name.endswith(".svg") else f"{icon_name}.svg"
            if "/" in fn or "\\" in fn:
                candidates.append(fn.replace("\\", "/"))
            else:
                candidates.append(f"nodes/{fn}")
        if node_type:
            candidates.append(f"nodes/{node_type}.svg")
            candidates.append(f"nodes/{node_type.replace('_', '')}.svg")
        if category:
            cat_slug = category.lower().replace(" ", "_").replace("&", "").replace("__", "_")
            candidates.append(f"nodes/category_{cat_slug}.svg")
            candidates.append(f"nodes/{cat_slug}.svg")
        candidates.append("nodes/default_node.svg")

        chosen = ""
        for rel in candidates:
            if cls.get_icon_path(rel):
                chosen = rel
                break
        cls._node_rel_cache[cache_key] = chosen
        return chosen

    @classmethod
    def get_node_svg_renderer(
        cls,
        node_type: str,
        icon_name: Optional[str] = None,
        category: str = "",
    ) -> Optional[QSvgRenderer]:
        rel = cls.get_node_icon_rel_path(node_type, icon_name=icon_name, category=category)
        return cls.get_svg_renderer(rel) if rel else None

    @classmethod
    def get_node_icon(
        cls,
        node_type: str,
        size: int = 16,
        dpr: Optional[float] = None,
        icon_name: Optional[str] = None,
        category: str = "",
    ) -> QIcon:
        rel = cls.get_node_icon_rel_path(node_type, icon_name=icon_name, category=category)
        return cls.get_icon(rel, size=size, dpr=dpr) if rel else QIcon()

    @classmethod
    def get_material_builder_rel_path(cls, builder_type: str) -> str:
        return _BUILDER_ICON_MAP.get((builder_type or "").strip().lower(), "material_network/kit_materialx.svg")

    @classmethod
    def get_material_builder_icon(
        cls,
        builder_type: str,
        size: int = 16,
        dpr: Optional[float] = None,
    ) -> QIcon:
        return cls.get_icon(cls.get_material_builder_rel_path(builder_type), size=size, dpr=dpr)

    @classmethod
    def get_material_builder_renderer(cls, builder_type: str) -> Optional[QSvgRenderer]:
        return cls.get_svg_renderer(cls.get_material_builder_rel_path(builder_type))

    @classmethod
    def get_material_category_rel_path(cls, category: str) -> str:
        c_low = (category or "").strip().lower()
        if c_low in _MATERIAL_CAT_ICON_MAP:
            return _MATERIAL_CAT_ICON_MAP[c_low]
        if "texture" in c_low or "image" in c_low:
            return "material_network/cat_texture.svg"
        if "surface" in c_low or "material" in c_low:
            return "material_network/cat_surface.svg"
        if "geom" in c_low or "uv" in c_low or "primvar" in c_low:
            return "material_network/cat_geom.svg"
        if "bsdf" in c_low or "edf" in c_low or "vdf" in c_low or "lama" in c_low:
            return "material_network/cat_bsdf.svg"
        if "color" in c_low:
            return "material_network/cat_color.svg"
        if "channel" in c_low or "convert" in c_low:
            return "material_network/cat_channel.svg"
        if "math" in c_low or "logic" in c_low:
            return "material_network/cat_math.svg"
        if "procedur" in c_low or "noise" in c_low or "pattern" in c_low:
            return "material_network/cat_procedural.svg"
        if "output" in c_low:
            return "material_network/cat_output.svg"
        return "material_network/cat_utility.svg"

    @classmethod
    def get_material_category_icon(
        cls,
        category: str,
        size: int = 16,
        dpr: Optional[float] = None,
    ) -> QIcon:
        return cls.get_icon(cls.get_material_category_rel_path(category), size=size, dpr=dpr)

    @classmethod
    def get_material_category_renderer(cls, category: str) -> Optional[QSvgRenderer]:
        return cls.get_svg_renderer(cls.get_material_category_rel_path(category))

    @classmethod
    def get_prim_icon(
        cls,
        kind: str = "",
        type_name: str = "",
        is_subdiv: bool = False,
        specifier: str = "",
    ) -> QIcon:
        """Returns cached QIcon for a USD prim: Kind takes priority over Type."""
        k_low = (kind or "").strip().lower()
        if k_low and k_low != "none":
            fname = f"kind_{k_low}.svg"
            if cls._has_file(os.path.join("scenegraph", "kinds"), fname):
                return cls.get_icon(f"scenegraph/kinds/{fname}")
            return cls.get_icon("scenegraph/kinds/kind_.svg")

        t_low = (type_name or "").strip().lower()
        if t_low:
            if t_low in _LIGHT_TYPE_ICON_MAP:
                return cls.get_icon(f"scenegraph/types/{_LIGHT_TYPE_ICON_MAP[t_low]}")
            if t_low == "mesh" and is_subdiv:
                return cls.get_icon("scenegraph/types/primtype_mesh_subdiv.svg")
            fname = f"primtype_{t_low}.svg"
            if cls._has_file(os.path.join("scenegraph", "types"), fname):
                return cls.get_icon(f"scenegraph/types/{fname}")
            return cls.get_icon("scenegraph/types/primtype_unknown.svg")

        return cls.get_icon("scenegraph/types/primtype_.svg")

    @classmethod
    def get_layer_icon(
        cls,
        role: str,
        is_muted: bool = False,
        is_anonymous: bool = False,
    ) -> QIcon:
        """Returns cached QIcon for a layer entry in Scene Graph Layers."""
        if is_muted:
            return cls.get_icon(f"layers/{_LAYER_ROLE_ICON_MAP['muted']}")
        r_low = (role or "default").strip().lower()
        if r_low == "lop" and is_anonymous:
            r_low = "lop_anon"
        fname = _LAYER_ROLE_ICON_MAP.get(r_low, _LAYER_ROLE_ICON_MAP["default"])
        return cls.get_icon(f"layers/{fname}")
