"""
Official OpenUSD UsdLux Light Nodes for USD Composer.
Authors standard, DCC-interoperable UsdLux light schemas:
- DomeLight (HDRI environment)
- DistantLight (directional sun)
- SphereLight (point / omni / sphere)
- RectLight (quad / softbox)
- DiskLight (circular area light)
- CylinderLight (linear tube light)
- PortalLight (window portal for DomeLight guidance)
"""

import math
from typing import Optional, Tuple, Any, List
from pxr import Usd, Sdf, UsdLux, UsdGeom, Gf

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import (
    BaseNode,
    register_node,
    validate_prim_path,
    ensure_parent_hierarchy,
)


def _compute_effective_color(color_val: Any, enable_ct: bool, color_temp: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Returns (final_rgb, blackbody_tint) matching UsdLux enableColorTemperature + D65 6500K."""
    c_rgb = (
        (float(color_val[0]), float(color_val[1]), float(color_val[2]))
        if hasattr(color_val, "__len__") and len(color_val) >= 3
        else (1.0, 1.0, 1.0)
    )
    tint = (1.0, 1.0, 1.0)
    if enable_ct:
        try:
            bb = UsdLux.BlackbodyTemperatureAsRgb(float(color_temp or 6500.0))
            tint = (float(bb[0]), float(bb[1]), float(bb[2]))
        except Exception:
            tint = (1.0, 1.0, 1.0)
    return (c_rgb[0] * tint[0], c_rgb[1] * tint[1], c_rgb[2] * tint[2]), tint


class _BaseLightNode(BaseNode):
    """Shared parameters, UsdLux authoring, and interactive viewport fast-sync behavior."""
    supports_transform_gizmo = True

    def _add_common_light_params(
        self,
        include_normalize: bool = True,
        include_shaping: bool = True,
        include_shadow: bool = True,
        default_intensity: float = 5.0,
        max_intensity: float = 1000.0,
    ):
        self.add_parameter(Parameter(
            name="intensity", label="Intensity", param_type=ParamType.FLOAT,
            default=float(default_intensity), min_value=0.0, max_value=float(max_intensity),
            help_text="Linear intensity.",
        ))
        self.add_parameter(Parameter(
            name="exposure", label="Exposure (EV)", param_type=ParamType.FLOAT,
            default=0.0, min_value=-10.0, max_value=10.0,
            help_text="Exposure stops (power of 2 intensity scale).",
        ))
        if include_normalize:
            self.add_parameter(Parameter(
                name="normalize", label="Normalize Power", param_type=ParamType.BOOL,
                default=False,
                help_text="Keep total emitted power constant regardless of surface area (UsdLux inputs:normalize).",
            ))
        self.add_parameter(Parameter(
            name="color", label="Color", param_type=ParamType.COLOR3,
            default=(1.0, 1.0, 1.0), help_text="Light color tint.",
        ))
        self.add_parameter(Parameter(
            name="enable_color_temperature", label="Enable Color Temperature", param_type=ParamType.BOOL,
            default=False, help_text="Modulate light color using Kelvin temperature (6500K = D65 neutral).",
        ))
        self.add_parameter(Parameter(
            name="color_temperature", label="Color Temperature (K)", param_type=ParamType.FLOAT,
            default=6500.0, min_value=1000.0, max_value=15000.0,
            help_text="Blackbody temperature in Kelvin when Enable Color Temperature is checked.",
        ))
        self.add_parameter(Parameter(
            name="diffuse", label="Diffuse Multiplier", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.0, max_value=10.0,
            help_text="Multiplier for diffuse lighting contribution (inputs:diffuse).",
        ))
        self.add_parameter(Parameter(
            name="specular", label="Specular Multiplier", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.0, max_value=10.0,
            help_text="Multiplier for specular lighting contribution (inputs:specular).",
        ))
        if include_shaping:
            self.add_parameter(Parameter(
                name="cone_angle", label="Cone Angle (Half Deg)", param_type=ParamType.FLOAT,
                default=180.0, min_value=0.5, max_value=180.0,
                help_text="Spotlight cone half-angle in degrees (180 = omnidirectional / unshaped).",
            ))
            self.add_parameter(Parameter(
                name="cone_softness", label="Cone Softness", param_type=ParamType.FLOAT,
                default=0.0, min_value=0.0, max_value=1.0,
                help_text="Normalized cone edge softness (0 = sharp, 1 = soft fade from axis).",
            ))
            self.add_parameter(Parameter(
                name="shaping_focus", label="Shaping Focus", param_type=ParamType.FLOAT,
                default=0.0, min_value=0.0, max_value=100.0,
                help_text="Cosine power concentration along -Z emission axis (shaping:focus).",
            ))
            self.add_parameter(Parameter(
                name="shaping_focus_tint", label="Focus Tint", param_type=ParamType.COLOR3,
                default=(0.0, 0.0, 0.0),
                help_text="Off-axis falloff tint color (shaping:focusTint).",
            ))
            self.add_parameter(Parameter(
                name="ies_file", label="IES Profile", param_type=ParamType.FILE_LOAD,
                default="", help_text="Optional LM-63 .ies photometric profile file (shaping:ies:file).",
            ))
        if include_shadow:
            self.add_parameter(Parameter(
                name="shadow_enable", label="Enable Shadows", param_type=ParamType.BOOL,
                default=True, help_text="Toggle shadow casting for this light (ShadowAPI).",
            ))
            self.add_parameter(Parameter(
                name="shadow_color", label="Shadow Color", param_type=ParamType.COLOR3,
                default=(0.0, 0.0, 0.0), help_text="Color of cast shadows (0,0,0 = black shadow).",
            ))

    def _add_transform_params(self):
        self.add_parameter(Parameter(
            name="position", label="Position XYZ", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="World position.",
        ))
        self.add_parameter(Parameter(
            name="rotation", label="Rotation XYZ", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Orientation Euler angles in degrees.",
        ))
        self.add_parameter(Parameter(
            name="scale", label="Scale XYZ", param_type=ParamType.VEC3,
            default=(1.0, 1.0, 1.0), help_text="Local scale.",
        ))

    def _author_common_light_attrs(
        self,
        prim: Usd.Prim,
        include_normalize: bool = True,
        include_shaping: bool = True,
        include_shadow: bool = True,
    ):
        light_api = UsdLux.LightAPI(prim)
        light_api.CreateIntensityAttr().Set(float(self.get_param_value("intensity") or 0.0))
        light_api.CreateExposureAttr().Set(float(self.get_param_value("exposure") or 0.0))
        c = self.get_param_value("color") or (1.0, 1.0, 1.0)
        light_api.CreateColorAttr().Set(Gf.Vec3f(float(c[0]), float(c[1]), float(c[2])))
        en_ct = bool(self.get_param_value("enable_color_temperature", False))
        ct_val = float(self.get_param_value("color_temperature", 6500.0) or 6500.0)
        if en_ct or abs(ct_val - 6500.0) > 1e-3:
            light_api.CreateEnableColorTemperatureAttr().Set(en_ct)
            light_api.CreateColorTemperatureAttr().Set(ct_val)
        diff_m = float(self.get_param_value("diffuse", 1.0) if self.get_param_value("diffuse", 1.0) is not None else 1.0)
        spec_m = float(self.get_param_value("specular", 1.0) if self.get_param_value("specular", 1.0) is not None else 1.0)
        if abs(diff_m - 1.0) > 1e-5:
            light_api.CreateDiffuseAttr().Set(diff_m)
        if abs(spec_m - 1.0) > 1e-5:
            light_api.CreateSpecularAttr().Set(spec_m)
        if include_normalize:
            is_norm = bool(self.get_param_value("normalize", False))
            if is_norm:
                light_api.CreateNormalizeAttr().Set(True)
        if include_shaping:
            ca = float(self.get_param_value("cone_angle", 180.0) if self.get_param_value("cone_angle", 180.0) is not None else 180.0)
            cs = float(self.get_param_value("cone_softness", 0.0) or 0.0)
            foc = float(self.get_param_value("shaping_focus", 0.0) or 0.0)
            ft = self.get_param_value("shaping_focus_tint", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            ies = str(self.get_param_value("ies_file", "") or "").strip()
            has_ft = any(abs(float(x)) > 1e-5 for x in ft[:3])
            if ca < 179.99 or cs > 1e-4 or foc > 1e-4 or has_ft or ies:
                shaping = UsdLux.ShapingAPI.Apply(prim)
                shaping.CreateShapingConeAngleAttr().Set(ca)
                shaping.CreateShapingConeSoftnessAttr().Set(cs)
                shaping.CreateShapingFocusAttr().Set(foc)
                shaping.CreateShapingFocusTintAttr().Set(Gf.Vec3f(float(ft[0]), float(ft[1]), float(ft[2])))
                if ies:
                    shaping.CreateShapingIesFileAttr().Set(Sdf.AssetPath(ies))
        if include_shadow:
            sh_en = bool(self.get_param_value("shadow_enable", True))
            sh_col = self.get_param_value("shadow_color", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            has_sc = any(abs(float(x)) > 1e-5 for x in sh_col[:3])
            if (not sh_en) or has_sc:
                sh_api = UsdLux.ShadowAPI.Apply(prim)
                sh_api.CreateShadowEnableAttr().Set(sh_en)
                sh_api.CreateShadowColorAttr().Set(Gf.Vec3f(float(sh_col[0]), float(sh_col[1]), float(sh_col[2])))

    def apply_interactive_viewport_sync(self, param_name: str, value: Any, viewports: List[Any], param_panels: List[Any]) -> bool:
        if super().apply_interactive_viewport_sync(param_name, value, viewports, param_panels):
            return True
        paths = self.get_target_prim_paths(evaluate=True)
        prim_path = paths[0] if paths else None
        if not prim_path:
            return False
        if param_name in ("intensity", "exposure"):
            exp = float(value if param_name == "exposure" else (self.get_param_value("exposure") or 0.0))
            base_i = float(value if param_name == "intensity" else (self.get_param_value("intensity") or 1.0))
            total_intensity = base_i * (2.0 ** exp)
            for vp in viewports:
                for sl in getattr(vp.renderer, "scene_lights", []):
                    if sl.prim_path == prim_path:
                        sl.intensity = total_intensity * float(getattr(sl, "raw_area_scale", 1.0))
                self._refresh_viewport(vp)
            return True
        elif param_name in ("color", "enable_color_temperature", "color_temperature"):
            c_val = value if param_name == "color" else self.get_param_value("color")
            en_ct = bool(value if param_name == "enable_color_temperature" else self.get_param_value("enable_color_temperature", False))
            ct_k = float(value if param_name == "color_temperature" else (self.get_param_value("color_temperature", 6500.0) or 6500.0))
            final_col, tint = _compute_effective_color(c_val, en_ct, ct_k)
            for vp in viewports:
                for sl in getattr(vp.renderer, "scene_lights", []):
                    if sl.prim_path == prim_path:
                        sl.color = final_col
                        sl.color_temp_tint = tint
                self._refresh_viewport(vp)
            return True
        elif param_name in ("diffuse", "specular", "cone_angle", "cone_softness", "shaping_focus", "shadow_enable", "shadow_color"):
            for vp in viewports:
                for sl in getattr(vp.renderer, "scene_lights", []):
                    if sl.prim_path == prim_path:
                        if param_name == "diffuse":
                            sl.diffuse = float(value)
                        elif param_name == "specular":
                            sl.specular = float(value)
                        elif param_name == "cone_angle":
                            sl.cone_angle = float(value)
                        elif param_name == "cone_softness":
                            sl.cone_softness = float(value)
                        elif param_name == "shaping_focus":
                            sl.cone_focus = float(value)
                        elif param_name == "shadow_enable":
                            sl.cast_shadows = bool(value)
                            vp.renderer.invalidate_shadow_cache()
                        elif param_name == "shadow_color" and hasattr(value, "__len__"):
                            sl.shadow_color = (float(value[0]), float(value[1]), float(value[2]))
                self._refresh_viewport(vp)
            return True
        elif param_name in (
            "radius", "width", "height", "length", "angle",
            "normalize", "treat_as_point", "treat_as_line",
        ):
            from usd_composer.renderer.geometry import LightVisualizer

            def _p_val(name: str, fallback: Any) -> Any:
                return value if param_name == name else self.get_param_value(name, fallback)

            r_loc = float(_p_val("radius", 0.5 if self.node_type != "cylinderlight" else 0.1) or 0.0)
            w_loc = float(_p_val("width", 1.0) or 1.0)
            h_loc = float(_p_val("height", 1.0) or 1.0)
            l_loc = float(_p_val("length", 1.0) or 1.0)
            ang = float(_p_val("angle", 0.53) or 0.53)
            is_norm = bool(_p_val("normalize", False))
            treat_pt = bool(_p_val("treat_as_point", False))
            treat_line = bool(_p_val("treat_as_line", False))
            base_i = float(self.get_param_value("intensity") or 1.0)
            exp = float(self.get_param_value("exposure") or 0.0)

            for vp in viewports:
                r = getattr(vp, "renderer", None)
                if r is None:
                    continue
                sx = sy = sz = 1.0
                for lb in getattr(r, "light_batches", []):
                    if lb.prim_path == prim_path:
                        mat = getattr(lb, "transform_matrix", None)
                        if mat is not None:
                            sx = max(math.sqrt(float(mat[0, 0] ** 2 + mat[0, 1] ** 2 + mat[0, 2] ** 2)), 1e-6)
                            sy = max(math.sqrt(float(mat[1, 0] ** 2 + mat[1, 1] ** 2 + mat[1, 2] ** 2)), 1e-6)
                            sz = max(math.sqrt(float(mat[2, 0] ** 2 + mat[2, 1] ** 2 + mat[2, 2] ** 2)), 1e-6)
                        new_wire = LightVisualizer.build_for_light_type(
                            lb.light_type,
                            radius=r_loc,
                            width=w_loc,
                            height=h_loc,
                            length=l_loc,
                            treat_as_point=treat_pt,
                            treat_as_line=treat_line,
                        )
                        if new_wire is not None:
                            lb.wire_lines = new_wire
                            r._light_overlay_cache_sig = None
                            r._light_pick_cache_sig = None

                mpu = float(getattr(r, "stage_meters_per_unit", 1.0))
                for sl in getattr(r, "scene_lights", []):
                    if sl.prim_path != prim_path:
                        continue
                    lt = int(getattr(sl, "light_type", 0))
                    if lt == 0:
                        sl.radius = ang
                    elif lt == 1:
                        r_w = max(0.001, r_loc * max(sx, sy, sz))
                        sl.radius = r_w
                        sl.size = (2.0 * r_w, 2.0 * r_w)
                    elif lt == 2:
                        w_w = max(0.001, w_loc * sx)
                        h_w = max(0.001, h_loc * sy)
                        sl.size = (w_w, h_w)
                        sl.radius = 0.5 * max(w_w, h_w)
                    elif lt == 3:
                        r_w = max(0.001, r_loc * max(sx, sy))
                        sl.radius = r_w
                        sl.size = (2.0 * r_w, 2.0 * r_w)
                    elif lt == 4:
                        r_w = max(0.001, r_loc * max(sy, sz))
                        l_w = max(0.001, l_loc * sx)
                        sl.radius = r_w
                        sl.size = (l_w, 2.0 * r_w)
                    sl.is_normalized = is_norm
                    sl.treat_as_point = treat_pt
                    sl.treat_as_line = treat_line
                    if hasattr(r, "_compute_lux_raw_area_scale"):
                        sl.raw_area_scale = r._compute_lux_raw_area_scale(
                            lt, sl.size, is_norm, mpu, treat_pt, treat_line
                        )
                    sl.intensity = (base_i * (2.0 ** exp)) * float(getattr(sl, "raw_area_scale", 1.0))
                self._refresh_viewport(vp)
            return True
        return False

    @staticmethod
    def _refresh_viewport(vp: Any) -> None:
        if hasattr(vp, "_sync_or_schedule_dome_ibl"):
            vp._sync_or_schedule_dome_ibl()
        pt = getattr(vp, "pathtracer", None)
        renderer = getattr(vp, "renderer", None)
        if pt is not None and renderer is not None and hasattr(pt, "mark_stage_changed"):
            pt.mark_stage_changed(renderer)
        if hasattr(vp, "notify_pathtracer_interactive"):
            vp.notify_pathtracer_interactive(geometry_changed=False)
        vp.update()

    def _prepare_light_stage(
        self,
        in_stage: Optional[Usd.Stage],
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer], Optional[Sdf.Path]]:
        stage, layer = self.create_layer_and_stage(in_stage)
        if not stage:
            return None, None, None
        path_str = str(self.get_param_value("prim_path", "/World/lights/$OS") or "").strip()
        prim_path = validate_prim_path(path_str)
        if prim_path is None:
            return stage, layer, None
        ensure_parent_hierarchy(stage, prim_path)
        return stage, layer, prim_path

    def _apply_node_xform(self, prim: Usd.Prim) -> None:
        t = self.get_param_value("position") or (0.0, 0.0, 0.0)
        r = self.get_param_value("rotation") or (0.0, 0.0, 0.0)
        s = self.get_param_value("scale") or (1.0, 1.0, 1.0)
        _apply_xform(
            prim,
            t=(float(t[0]), float(t[1]), float(t[2])),
            r=(float(r[0]), float(r[1]), float(r[2])),
            s=(float(s[0]), float(s[1]), float(s[2])),
        )


def _apply_xform(
    prim: Usd.Prim,
    t: Tuple[float, float, float] = (0, 0, 0),
    r: Tuple[float, float, float] = (0, 0, 0),
    s: Tuple[float, float, float] = (1, 1, 1),
):
    """Applies standard translate, rotateXYZ, scale xform ops."""
    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    op_t = xformable.AddTranslateOp()
    op_t.Set(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
    op_r = xformable.AddRotateXYZOp()
    op_r.Set(Gf.Vec3f(float(r[0]), float(r[1]), float(r[2])))
    op_s = xformable.AddScaleOp()
    op_s.Set(Gf.Vec3f(float(s[0]), float(s[1]), float(s[2])))


@register_node
class DomeLightNode(_BaseLightNode):
    node_type = "domelight"
    nice_name = "Dome Light"
    category = "Lighting"
    description = "Authors a USD UsdLux.DomeLight with HDRI environment texture and rotation."

    def apply_interactive_viewport_sync(self, param_name: str, value: Any, viewports: List[Any], param_panels: List[Any]) -> bool:
        paths = self.get_target_prim_paths(evaluate=True)
        dome_path = paths[0] if paths else None
        if param_name in ("position", "rotation", "scale", "translate", "rotate", "rotation_y"):
            handled = super().apply_interactive_viewport_sync(param_name, value, viewports, param_panels)
            xf = self.get_transform_values()
            if xf:
                r_val = xf[1]
                if param_name == "rotation_y":
                    r_val = (r_val[0], float(value), r_val[2])
                elif param_name in ("rotation", "rotate") and isinstance(value, (list, tuple)) and len(value) >= 3:
                    r_val = value
                for vp in viewports:
                    r = getattr(vp, "renderer", None)
                    if r is None:
                        continue
                    if dome_path and getattr(r, "dome_prim_path", None) and r.dome_prim_path != dome_path:
                        continue
                    r.set_dome_rotation_euler((float(r_val[0]), float(r_val[1]), float(r_val[2])))
                    self._refresh_viewport(vp)
            return handled
        elif param_name in ("intensity", "exposure"):
            exp = float(value if param_name == "exposure" else (self.get_param_value("exposure") or 0.0))
            base_i = float(value if param_name == "intensity" else (self.get_param_value("intensity") or 1.0))
            total_intensity = base_i * (2.0 ** exp)
            for vp in viewports:
                r = getattr(vp, "renderer", None)
                if r is None:
                    continue
                if dome_path and getattr(r, "dome_prim_path", None) and r.dome_prim_path != dome_path:
                    continue
                r.dome_intensity = total_intensity
                self._refresh_viewport(vp)
            return True
        elif param_name in ("color", "enable_color_temperature", "color_temperature"):
            c_val = value if param_name == "color" else self.get_param_value("color")
            en_ct = bool(value if param_name == "enable_color_temperature" else self.get_param_value("enable_color_temperature", False))
            ct_k = float(value if param_name == "color_temperature" else (self.get_param_value("color_temperature", 6500.0) or 6500.0))
            final_col, tint = _compute_effective_color(c_val, en_ct, ct_k)
            for vp in viewports:
                r = getattr(vp, "renderer", None)
                if r is None:
                    continue
                if dome_path and getattr(r, "dome_prim_path", None) and r.dome_prim_path != dome_path:
                    continue
                r.dome_color = final_col
                r.dome_color_temp_tint = tint
                self._refresh_viewport(vp)
            return True
        elif param_name in ("texture_file", "format"):
            tex_raw = str(value if param_name == "texture_file" else (self.get_param_value("texture_file") or "")).strip()
            fmt_raw = str(value if param_name == "format" else (self.get_param_value("format") or "latlong")).strip().lower()
            for vp in viewports:
                r = getattr(vp, "renderer", None)
                if r is None:
                    continue
                if dome_path and getattr(r, "dome_prim_path", None) and r.dome_prim_path != dome_path:
                    continue
                resolved_tex = None
                if tex_raw:
                    if hasattr(r, "_resolve_asset_path") and getattr(vp, "stage", None) is not None:
                        resolved_tex = r._resolve_asset_path(vp.stage, tex_raw)
                    else:
                        resolved_tex = tex_raw
                r.dome_texture_path = resolved_tex
                if fmt_raw == "mirroredball":
                    r.dome_texture_format = 1
                elif fmt_raw == "angular":
                    r.dome_texture_format = 2
                else:
                    r.dome_texture_format = 0
                if hasattr(r, "invalidate_shadow_cache"):
                    r.invalidate_shadow_cache()
                self._refresh_viewport(vp)
            return True
        return False

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="texture_file", label="Texture File", param_type=ParamType.FILE_LOAD,
            default="", help_text="Path to HDRI, EXR, or panoramic image texture."
        ))
        self.add_parameter(Parameter(
            name="format", label="Format", param_type=ParamType.CHOICE,
            default="latlong", options=["latlong", "mirroredBall", "angular"],
            help_text="Environment map projection format."
        ))
        self._add_common_light_params(
            include_normalize=False, include_shaping=False, include_shadow=False,
            default_intensity=1.0, max_intensity=100.0,
        )
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.DomeLight.Define(stage, prim_path)
        tex_path = self.get_param_value("texture_file")
        if tex_path:
            light.CreateTextureFileAttr().Set(Sdf.AssetPath(tex_path))
        fmt = self.get_param_value("format")
        if fmt:
            light.CreateTextureFormatAttr().Set(fmt)

        self._author_common_light_attrs(light.GetPrim(), include_normalize=False, include_shaping=False, include_shadow=False)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class DistantLightNode(_BaseLightNode):
    node_type = "distantlight"
    nice_name = "Distant Light"
    category = "Lighting"
    description = "Authors a directional sun light (UsdLux.DistantLight)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="angle", label="Angular Size", param_type=ParamType.FLOAT,
            default=0.53, min_value=0.0, max_value=45.0, help_text="Angular diameter in degrees (0.53 for Earth Sun)."
        ))
        self._add_common_light_params(
            include_normalize=True, include_shaping=False, include_shadow=True,
            default_intensity=1.0, max_intensity=100.0,
        )
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.DistantLight.Define(stage, prim_path)
        light.CreateAngleAttr().Set(float(self.get_param_value("angle")))
        self._author_common_light_attrs(light.GetPrim(), include_normalize=True, include_shaping=False, include_shadow=True)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class SphereLightNode(_BaseLightNode):
    node_type = "spherelight"
    nice_name = "Sphere Light"
    category = "Lighting"
    description = "Authors a point / omni spherical light (UsdLux.SphereLight)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="radius", label="Radius", param_type=ParamType.FLOAT,
            default=0.5, min_value=0.001, max_value=50.0, help_text="Sphere radius."
        ))
        self.add_parameter(Parameter(
            name="treat_as_point", label="Treat As Point", param_type=ParamType.BOOL,
            default=False, help_text="Treat as zero-radius point light (UsdLux inputs:treatAsPoint)."
        ))
        self._add_common_light_params(include_normalize=True, include_shaping=True, include_shadow=True)
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.SphereLight.Define(stage, prim_path)
        light.CreateRadiusAttr().Set(float(self.get_param_value("radius")))
        if bool(self.get_param_value("treat_as_point", False)):
            light.CreateTreatAsPointAttr().Set(True)
        self._author_common_light_attrs(light.GetPrim(), include_normalize=True, include_shaping=True, include_shadow=True)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class RectLightNode(_BaseLightNode):
    node_type = "rectlight"
    nice_name = "Rect Light"
    category = "Lighting"
    description = "Authors a rectangular area light / softbox (UsdLux.RectLight)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="width", label="Width", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.01, max_value=50.0, help_text="Rectangle width."
        ))
        self.add_parameter(Parameter(
            name="height", label="Height", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.01, max_value=50.0, help_text="Rectangle height."
        ))
        self.add_parameter(Parameter(
            name="texture_file", label="Texture File", param_type=ParamType.FILE_LOAD,
            default="", help_text="Optional emissive softbox/gobo texture (inputs:texture:file)."
        ))
        self._add_common_light_params(include_normalize=True, include_shaping=True, include_shadow=True)
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.RectLight.Define(stage, prim_path)
        light.CreateWidthAttr().Set(float(self.get_param_value("width")))
        light.CreateHeightAttr().Set(float(self.get_param_value("height")))
        tex_p = str(self.get_param_value("texture_file", "") or "").strip()
        if tex_p:
            light.CreateTextureFileAttr().Set(Sdf.AssetPath(tex_p))
        self._author_common_light_attrs(light.GetPrim(), include_normalize=True, include_shaping=True, include_shadow=True)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class DiskLightNode(_BaseLightNode):
    node_type = "disklight"
    nice_name = "Disk Light"
    category = "Lighting"
    description = "Authors a circular area disk light (UsdLux.DiskLight)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="radius", label="Radius", param_type=ParamType.FLOAT,
            default=0.5, min_value=0.01, max_value=50.0, help_text="Disk radius."
        ))
        self._add_common_light_params(include_normalize=True, include_shaping=True, include_shadow=True)
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.DiskLight.Define(stage, prim_path)
        light.CreateRadiusAttr().Set(float(self.get_param_value("radius")))
        self._author_common_light_attrs(light.GetPrim(), include_normalize=True, include_shaping=True, include_shadow=True)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class CylinderLightNode(_BaseLightNode):
    node_type = "cylinderlight"
    nice_name = "Cylinder Light"
    category = "Lighting"
    description = "Authors a linear tube light (UsdLux.CylinderLight)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="length", label="Length", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.01, max_value=50.0, help_text="Cylinder tube length along local X."
        ))
        self.add_parameter(Parameter(
            name="radius", label="Radius", param_type=ParamType.FLOAT,
            default=0.1, min_value=0.001, max_value=10.0, help_text="Cylinder tube radius."
        ))
        self.add_parameter(Parameter(
            name="treat_as_line", label="Treat As Line", param_type=ParamType.BOOL,
            default=False, help_text="Treat as zero-radius line light (UsdLux inputs:treatAsLine)."
        ))
        self._add_common_light_params(include_normalize=True, include_shaping=True, include_shadow=True)
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        light = UsdLux.CylinderLight.Define(stage, prim_path)
        light.CreateLengthAttr().Set(float(self.get_param_value("length")))
        light.CreateRadiusAttr().Set(float(self.get_param_value("radius")))
        if bool(self.get_param_value("treat_as_line", False)):
            light.CreateTreatAsLineAttr().Set(True)
        self._author_common_light_attrs(light.GetPrim(), include_normalize=True, include_shaping=True, include_shadow=True)
        self._apply_node_xform(light.GetPrim())
        return stage, layer


@register_node
class PortalLightNode(_BaseLightNode):
    node_type = "portallight"
    nice_name = "Portal Light"
    category = "Lighting"
    description = "Authors a UsdLux.PortalLight portal guide prim (non-emitting window portal)."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/World/lights/$OS", help_text="Destination prim path."
        ))
        self.add_parameter(Parameter(
            name="width", label="Width", param_type=ParamType.FLOAT,
            default=2.0, min_value=0.01, max_value=50.0, help_text="Portal width."
        ))
        self.add_parameter(Parameter(
            name="height", label="Height", param_type=ParamType.FLOAT,
            default=2.0, min_value=0.01, max_value=50.0, help_text="Portal height."
        ))
        self._add_transform_params()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer, prim_path = self._prepare_light_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        portal = UsdLux.PortalLight.Define(stage, prim_path)
        portal.CreateWidthAttr().Set(float(self.get_param_value("width") or 2.0))
        portal.CreateHeightAttr().Set(float(self.get_param_value("height") or 2.0))
        self._apply_node_xform(portal.GetPrim())
        return stage, layer
