"""
Color management system for USD Composer powered by OpenColorIO (OCIO 2.4+).
Provides ACES 2.0 / ACES 1.3 CG pipeline, colorspace transforms, and GLSL display transform definitions.
Full parity with Houdini Solaris OCIO Editor and color rules.
"""

import fnmatch
import logging
import os
import re
from typing import Optional, List, Dict, Any, Tuple, Callable
import numpy as np

_LOGGER = logging.getLogger(__name__)

try:
    import PyOpenColorIO as ocio
    HAS_OCIO = True
except ImportError:
    ocio = None
    HAS_OCIO = False


class ColorManager:
    """
    Manages OCIO configurations, display transforms, and texture colorspace ingestion.
    Includes built-in Houdini file rules and standard ACES/sRGB color transforms.
    """

    HOUDINI_FILE_RULES: List[Dict[str, str]] = [
        {"name": "srgb_tx", "pattern": "*srgb_tx*", "extension": "*", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "srgb_texture", "pattern": "*srgb_texture*", "extension": "*", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "ACEScg", "pattern": "*ACEScg*", "extension": "*", "regex": "", "colorspace": "ACEScg"},
        {"name": "lin_rec709", "pattern": "*lin_rec709*", "extension": "*", "regex": "", "colorspace": "Linear Rec.709 (sRGB)"},
        {"name": "lin_srgb", "pattern": "*lin_srgb*", "extension": "*", "regex": "", "colorspace": "Linear Rec.709 (sRGB)"},
        {"name": "jpg", "pattern": "*", "extension": "jpg", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "jpeg", "pattern": "*", "extension": "jpeg", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "tga", "pattern": "*", "extension": "tga", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "png", "pattern": "*", "extension": "png", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "tif", "pattern": "*", "extension": "tif", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "tiff", "pattern": "*", "extension": "tiff", "regex": "", "colorspace": "sRGB Encoded Rec.709 (sRGB)"},
        {"name": "exr", "pattern": "*", "extension": "exr", "regex": "", "colorspace": "Linear Rec.709 (sRGB)"},
        {"name": "Default", "pattern": "", "extension": "", "regex": "", "colorspace": "ACES2065-1"},
    ]

    _instance: Optional["ColorManager"] = None

    @classmethod
    def get_instance(cls) -> "ColorManager":
        if cls._instance is None:
            cls._instance = ColorManager()
        return cls._instance

    def __init__(self, custom_config_path: Optional[str] = None):
        self.config: Optional[Any] = None
        self.active_display: str = "sRGB - Display"
        self.active_view: str = "ACES 1.3 - SDR 100 nits (Rec.709)"
        self.render_working_space: str = "Linear Rec.709 (sRGB)"
        self.active_mode: str = "ACES"  # "ACES", "sRGB", "Raw"
        self.ocio_enabled: bool = True
        self.file_rules: List[Dict[str, str]] = [dict(r) for r in self.HOUDINI_FILE_RULES]
        self._listeners: List[Callable[[], None]] = []
        self._ocio_lut_cache: Dict[Tuple[str, str, str, int], np.ndarray] = {}
        self.init_config(custom_config_path)

    def add_listener(self, cb: Callable[[], None]):
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[], None]):
        if cb in self._listeners:
            self._listeners.remove(cb)

    def _notify_listeners(self):
        for cb in self._listeners:
            try:
                cb()
            except Exception as e:
                print(f"[ColorManager Listener Error]: {e}")

    def init_config(self, custom_config_path: Optional[str] = None):
        if not HAS_OCIO:
            print("[ColorManager Warning]: PyOpenColorIO is not available. Using fallback ACES curves.")
            return

        try:
            if custom_config_path and os.path.exists(custom_config_path):
                self.config = ocio.Config.CreateFromFile(custom_config_path)
            elif os.environ.get("OCIO") and os.path.exists(os.environ.get("OCIO")):
                self.config = ocio.Config.CreateFromEnv()
            else:
                self.config = ocio.Config.CreateFromBuiltinConfig("cg-config-v2.2.0_aces-v1.3_ocio-v2.4")

            displays = list(self.config.getDisplays())
            if displays:
                for d in displays:
                    if "srgb" in d.lower():
                        self.active_display = d
                        break
                else:
                    self.active_display = displays[0]

                views = list(self.config.getViews(self.active_display))
                if views:
                    for v in views:
                        if "aces" in v.lower() and "sdr" in v.lower():
                            self.active_view = v
                            break
                    else:
                        self.active_view = views[0]
        except Exception as e:
            print(f"[ColorManager Error initializing OCIO]: {e}")
            try:
                self.config = ocio.GetCurrentConfig()
            except Exception:
                self.config = None

        try:
            from usd_composer.core.preferences import PreferencesManager
            prefs = PreferencesManager.get_instance()
            saved_ws = prefs.get("ocio.working_space", None)
            if isinstance(saved_ws, str) and saved_ws:
                self.render_working_space = saved_ws
            saved_view = prefs.get("ocio.active_view", None)
            if isinstance(saved_view, str) and saved_view:
                avail_views = self.get_views()
                if saved_view in avail_views:
                    self.active_view = saved_view
                elif avail_views and self.active_view not in avail_views:
                    self.active_view = avail_views[0]
            saved_rules = prefs.get("ocio.file_rules", None)
            if isinstance(saved_rules, list) and saved_rules:
                self.file_rules = [dict(r) for r in saved_rules]
        except Exception as _exc:
            _LOGGER.warning("Failed loading OCIO preferences: %s", _exc)

    def get_displays(self) -> List[str]:
        if self.config:
            try:
                return list(self.config.getDisplays())
            except Exception as _exc:
                _LOGGER.debug("OCIO getDisplays failed: %s", _exc)
        return [
            "sRGB - Display",
            "Display P3 - Display",
            "Display P3 HDR - Display",
            "P3-D65 - Display",
            "Rec.1886 Rec.709 - Display",
            "Rec.2100-HLG - Display",
            "Rec.2100-PQ - Display",
            "ST2084-P3-D65 - Display",
        ]

    def get_views(self, display: Optional[str] = None) -> List[str]:
        if self.config:
            try:
                disp = display or self.active_display
                views = list(self.config.getViews(disp))
                if views:
                    return views
            except Exception as _exc:
                _LOGGER.debug("OCIO getViews failed: %s", _exc)
        return [
            "ACES 1.3 - SDR 100 nits (Rec.709)",
            "Un-tone-mapped",
            "Raw",
        ]

    def get_available_colorspaces(self) -> List[str]:
        if self.config:
            try:
                cs = [c.getName() for c in self.config.getColorSpaces()]
                if cs:
                    return cs
            except Exception as _exc:
                _LOGGER.debug("OCIO getColorSpaces failed: %s", _exc)
        return [
            "sRGB Encoded Rec.709 (sRGB)",
            "Linear Rec.709 (sRGB)",
            "ACEScg",
            "ACES2065-1",
            "sRGB - Display",
            "ACEScc",
            "ACEScct",
            "Linear P3-D65",
            "sRGB Encoded P3-D65",
            "Raw",
        ]

    def get_available_working_spaces(self) -> List[str]:
        spaces = [
            "Linear Rec.709 (sRGB)",
            "ACEScg",
            "ACES2065-1",
            "Linear P3-D65",
            "Linear AdobeRGB",
            "Linear Rec.2020",
        ]
        all_cs = self.get_available_colorspaces()
        for s in spaces:
            if s not in all_cs:
                all_cs.append(s)
        return [s for s in spaces if s in all_cs] or spaces

    def set_display_and_view(self, display: str, view: str, notify: bool = True):
        self.active_display = display
        self.active_view = view
        if not self.ocio_enabled or "Raw" in view or "None" in view:
            self.active_mode = "Raw"
        elif "ACES" in view:
            self.active_mode = "ACES"
        else:
            self.active_mode = "sRGB"
        if notify:
            self._notify_listeners()

    def set_render_working_space(self, working_space: str, notify: bool = True):
        self.render_working_space = working_space
        if notify:
            self._notify_listeners()

    def set_ocio_enabled(self, enabled: bool):
        self.ocio_enabled = enabled
        if not enabled:
            self.active_mode = "Raw"
        else:
            if "ACES" in self.active_view:
                self.active_mode = "ACES"
            elif "Raw" in self.active_view:
                self.active_mode = "Raw"
            else:
                self.active_mode = "sRGB"
        self._notify_listeners()

    def set_file_rules(self, rules: List[Dict[str, str]], notify: bool = True):
        self.file_rules = [dict(r) for r in rules]
        if notify:
            self._notify_listeners()

    def resolve_file_colorspace(self, file_path: str) -> str:
        """
        Resolves input texture colorspace using Houdini OCIO pattern and extension rules.
        e.g. 'Axe_..._BaseColor.srgb_tx.jpg' -> 'sRGB Encoded Rec.709 (sRGB)'
             'tomoco_studio.exr' -> 'Linear Rec.709 (sRGB)'
        """
        if not file_path:
            return "sRGB Encoded Rec.709 (sRGB)"
        base_name = os.path.basename(file_path).lower()
        ext = os.path.splitext(file_path)[1].lstrip(".").lower()

        for rule in self.file_rules:
            name = rule.get("name", "")
            if name == "Default":
                continue
            regex = rule.get("regex", "").strip()
            pattern = rule.get("pattern", "").strip()
            rule_ext = rule.get("extension", "").strip()
            colorspace = rule.get("colorspace", "sRGB Encoded Rec.709 (sRGB)")

            if regex:
                try:
                    if re.search(regex, base_name, re.IGNORECASE):
                        return colorspace
                except Exception as _exc:
                    _LOGGER.warning("Invalid OCIO file rule regex '%s': %s", regex, _exc)
                continue

            pattern_match = (not pattern or pattern == "*") or fnmatch.fnmatch(base_name, pattern.lower())
            ext_match = (not rule_ext or rule_ext == "*") or (ext == rule_ext.lower())

            if pattern and pattern != "*" and rule_ext and rule_ext != "*":
                if pattern_match and ext_match:
                    return colorspace
            elif pattern and pattern != "*":
                if pattern_match:
                    return colorspace
            elif rule_ext and rule_ext != "*":
                if ext_match:
                    return colorspace

        # Find Default rule
        for rule in self.file_rules:
            if rule.get("name") == "Default":
                return rule.get("colorspace", "ACES2065-1")

        return "ACES2065-1"

    def is_linear_colorspace(self, colorspace_name: str) -> bool:
        """Returns True if the colorspace is already linear float (e.g. EXR, ACEScg, Linear Rec.709)."""
        cs_low = colorspace_name.lower()
        return any(k in cs_low for k in ("linear", "lin_", "acescg", "aces2065", "raw"))

    def get_shader_params(self) -> Tuple[int, int, int]:
        """Returns (display_mode_idx, view_mode_idx, ocio_enabled_int) for GLSL shaders."""
        d_name = (self.active_display or "").lower()
        if "p3" in d_name:
            disp_mode_idx = 1
        elif "1886" in d_name:
            disp_mode_idx = 2
        elif "raw" in d_name:
            disp_mode_idx = 3
        else:
            disp_mode_idx = 0

        v_name = (self.active_view or "").lower()
        if not self.ocio_enabled or "raw" in v_name:
            view_mode_idx = 2
        elif "un-tone" in v_name or "untone" in v_name:
            view_mode_idx = 1
        else:
            view_mode_idx = 0

        return disp_mode_idx, view_mode_idx, (1 if self.ocio_enabled else 0)

    def resolve_colorspace_idx(self, file_path: Optional[str], default_idx: int = 1) -> int:
        """Maps resolved texture colorspace to GLSL enum: 0=sRGB, 1=Linear Rec.709, 2=ACEScg, 3=ACES2065-1."""
        if not file_path:
            return default_idx
        cs = self.resolve_file_colorspace(file_path).lower()
        if "srgb encoded" in cs:
            return 0
        if "acescg" in cs:
            return 2
        if "aces2065" in cs:
            return 3
        if "raw" in cs or "linear" in cs or "lin_rec709" in cs:
            return 1
        return default_idx

    def linearize_srgb_color(self, rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Converts an sRGB float color tuple (0..1) to linear RGB."""
        def to_lin(c: float) -> float:
            c = max(0.0, min(1.0, c))
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        return (to_lin(rgb[0]), to_lin(rgb[1]), to_lin(rgb[2]))

    def get_display_lut_3d(
        self,
        size: int = 33,
        min_ev: float = -10.0,
        max_ev: float = 6.0,
        display_override: Optional[str] = None,
        view_override: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Generates a cached (size, size, size, 3) float32 OCIO 3D LUT using a log2 HDR shaper."""
        if not HAS_OCIO or self.config is None:
            return None
        disp = display_override or self.active_display
        view = view_override or self.active_view
        key = (
            disp,
            view,
            str(self.render_working_space),
            int(size),
            round(float(min_ev), 4),
            round(float(max_ev), 4),
        )
        if key in self._ocio_lut_cache:
            return self._ocio_lut_cache[key]
        try:
            avail_displays = list(self.config.getDisplays())
            if not avail_displays:
                return None
            if disp not in avail_displays:
                low_d = disp.lower()
                disp = next((d for d in avail_displays if low_d.split()[0] in d.lower()), avail_displays[0])
            avail_views = list(self.config.getViews(disp))
            if not avail_views:
                return None
            if view not in avail_views:
                low_v = view.lower()
                if "aces" in low_v:
                    view = next((v for v in avail_views if "aces" in v.lower()), avail_views[0])
                elif "un-tone" in low_v or "untone" in low_v:
                    view = next((v for v in avail_views if "un-tone" in v.lower() or "untone" in v.lower()), avail_views[0])
                elif "raw" in low_v:
                    view = next((v for v in avail_views if "raw" in v.lower()), avail_views[0])
                else:
                    view = avail_views[0]

            # Shaper: lin = max(exp2(min_ev + u * span) - exp2(min_ev), 0) -> u=0 maps to exact 0.0
            t = np.linspace(0.0, 1.0, int(size), dtype=np.float32)
            bz, gy, rx = np.meshgrid(t, t, t, indexing="ij")
            uvw = np.stack([rx, gy, bz], axis=-1).astype(np.float32)
            eps = np.float32(2.0 ** min_ev)
            lin = np.maximum(np.exp2(np.float32(min_ev) + uvw * np.float32(max_ev - min_ev)) - eps, 0.0)
            flat = np.ascontiguousarray(lin.reshape(-1, 3), dtype=np.float32)

            src_space = self.render_working_space or "Linear Rec.709 (sRGB)"
            try:
                avail_cs = {c.getName() for c in self.config.getColorSpaces()}
                if src_space not in avail_cs:
                    if "Linear Rec.709 (sRGB)" in avail_cs:
                        src_space = "Linear Rec.709 (sRGB)"
                    elif "Linear Rec.709" in avail_cs:
                        src_space = "Linear Rec.709"
                    elif avail_cs:
                        src_space = next(iter(avail_cs))
            except Exception as _exc:
                _LOGGER.debug("OCIO working space lookup failed: %s", _exc)

            proc = self.config.getProcessor(ocio.DisplayViewTransform(src=src_space, display=disp, view=view))
            cpu = proc.getDefaultCPUProcessor()
            cpu.applyRGB(flat)
            lut = np.clip(flat.reshape(int(size), int(size), int(size), 3), 0.0, 1.0).astype(np.float32)
            self._ocio_lut_cache[key] = lut
            return lut
        except Exception as e:
            print(f"[ColorManager LUT Error]: {e}")
            return None

    @staticmethod
    def get_glsl_aces_functions() -> str:
        """Returns standard GLSL code implementing Stephen Hill ACES RRT+ODT + sRGB EOTF."""
        return """
        // Linear Rec.709 to sRGB Display Transform via Hill ACES RRT+ODT + sRGB EOTF
        vec3 ACEScg_to_sRGB(vec3 color) {
            const mat3 ACESInputMat = mat3(
                0.59719, 0.07600, 0.02840,
                0.35458, 0.90834, 0.13383,
                0.04823, 0.01566, 0.83777
            );
            const mat3 ACESOutputMat = mat3(
                 1.60475, -0.10208, -0.00327,
                -0.53108,  1.10813, -0.07276,
                -0.07367, -0.00605,  1.07602
            );
            vec3 v = ACESInputMat * color;
            vec3 a = v * (v + 0.0245786) - 0.000090537;
            vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
            vec3 lin = clamp(ACESOutputMat * (a / b), 0.0, 1.0);
            vec3 lo = lin * 12.92;
            vec3 hi = 1.055 * pow(max(lin, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
            return clamp(mix(lo, hi, step(vec3(0.0031308), lin)), 0.0, 1.0);
        }

        vec3 srgbToLinear(vec3 c) {
            return pow(clamp(c, 0.0, 1.0), vec3(2.2));
        }

        vec3 linearToSrgb(vec3 c) {
            return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
        }
        """
