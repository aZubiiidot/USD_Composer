"""
Camera Node for USD Composer.
Creates and configures UsdGeom.Camera primitives matching Houdini Solaris Camera LOP.
Includes resolution presets, automatic vertical aperture calculation, and standard OpenUSD authoring.
"""

from typing import Optional, Tuple, Any, Dict
from pxr import Usd, Sdf, UsdGeom, Gf

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.expressions import ExpressionEngine
from usd_composer.nodes.base import BaseNode, register_node, validate_prim_path, ensure_parent_hierarchy
from usd_composer.core.xform_utils import build_houdini_transform_matrix


@register_node
class CameraNode(BaseNode):
    node_type = "camera"
    nice_name = "Camera"
    category = "Lights & Cameras"
    description = "Defines a UsdGeom.Camera primitive with optical, resolution, clipping, and transform properties."
    supports_transform_gizmo = True

    _TRANSFORM_ONLY_PARAMS = frozenset({"translate", "rotate", "scale"})

    _PRESET_TO_RES = (
        ("16:9 (1920x1080)", (1920, 1080)),
        ("16:9 (3840x2160)", (3840, 2160)),
        ("2.39:1 (Anamorphic)", (2048, 858)),
        ("1:1 (Square)", (1080, 1080)),
        ("4:3 (1440x1080)", (1440, 1080)),
    )

    @classmethod
    def _res_for_preset(cls, preset: str) -> Optional[Tuple[int, int]]:
        for label, res in cls._PRESET_TO_RES:
            if label == preset or label.split(" ", 1)[0] in preset:
                return res
        return None

    @classmethod
    def _preset_for_res(cls, res_w: int, res_h: int) -> str:
        for label, res in cls._PRESET_TO_RES:
            if res == (res_w, res_h):
                return label
        return "Custom"

    def is_transform_only_param(self, param_name: str) -> bool:
        return param_name in self._TRANSFORM_ONLY_PARAMS

    def get_gizmo_pivot_and_op(self) -> Tuple[Optional[Tuple[float, float, float]], str]:
        return None, f"transform:{self.name}"

    def sync_coupled_parameters(self, changed_param_name: str, new_value: Any) -> Dict[str, Any]:
        return self.sync_optical_parameters(changed_param_name, new_value)

    def build_interactive_matrix(self, overrides: Optional[Dict[str, Any]] = None) -> Gf.Matrix4d:
        ov = overrides or {}
        tr = list(ov.get("translate") or self.get_param_value("translate") or (0.0, 2.0, 8.0))
        ro = list(ov.get("rotate") or self.get_param_value("rotate") or (0.0, 0.0, 0.0))
        sc = list(ov.get("scale") or self.get_param_value("scale") or (1.0, 1.0, 1.0))
        return build_houdini_transform_matrix(translate=tr, rotate=ro, scale=sc)

    def apply_interactive_viewport_sync(self, param_name: str, value: Any, viewports, param_panels) -> bool:
        import numpy as np
        updates = self.sync_optical_parameters(param_name, value)
        if updates:
            from usd_composer.ui.parameters.widget_factory import sync_widget_value
            for panel in param_panels:
                if panel.current_node and panel.current_node.id == self.id:
                    for u_name, u_val in updates.items():
                        w = panel.param_widgets.get(u_name)
                        if w is not None:
                            sync_widget_value(w, u_val)

        paths = self.get_target_prim_paths(evaluate=True)
        prim_path = paths[0] if paths else None
        c_fl = float(self.get_param_value("focal_length", 50.0) or 50.0)
        c_hap = float(self.get_param_value("horizontal_aperture", 20.955) or 20.955)
        c_vap = float(self.get_param_value("vertical_aperture", 11.787) or 11.787)
        c_near = float(self.get_param_value("near_clip", 0.1) or 0.1)
        c_far = float(self.get_param_value("far_clip", 10000.0) or 10000.0)
        c_fstop = float(self.get_param_value("f_stop", 0.0) or 0.0)
        c_focus = float(self.get_param_value("focus_distance", 5.0) or 5.0)
        c_proj = str(self.get_param_value("projection", "perspective") or "perspective")
        cam_mat = self.build_interactive_matrix({param_name: value})

        for vp in viewports:
            if vp.stage and prim_path:
                if hasattr(vp, "_apply_interactive_matrix"):
                    vp._apply_interactive_matrix(prim_path, cam_mat, op_suffix=self.name)
                cam_prim = vp.stage.GetPrimAtPath(Sdf.Path(prim_path))
                if cam_prim.IsValid() and cam_prim.IsA(UsdGeom.Camera):
                    cam_geom = UsdGeom.Camera(cam_prim)
                    cam_geom.CreateFocalLengthAttr().Set(c_fl)
                    cam_geom.CreateHorizontalApertureAttr().Set(c_hap)
                    cam_geom.CreateVerticalApertureAttr().Set(c_vap)
                    cam_geom.CreateClippingRangeAttr().Set(Gf.Vec2f(c_near, c_far))
                    cam_geom.CreateFStopAttr().Set(c_fstop)
                    cam_geom.CreateFocusDistanceAttr().Set(c_focus)
                    cam_geom.CreateProjectionAttr().Set(
                        UsdGeom.Tokens.orthographic if c_proj == "orthographic" else UsdGeom.Tokens.perspective
                    )
                    if vp.camera.active_camera_path == prim_path:
                        vp.camera.sync_from_usd_camera(cam_prim, vp.current_time)
                if hasattr(vp.renderer, "update_camera_batch"):
                    vp.renderer.update_camera_batch(
                        prim_path, mat=np.array(cam_mat, dtype=np.float32),
                        fl=c_fl, hap=c_hap, vap=c_vap,
                    )
            vp.update()
        return True

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/cameras/$OS", help_text="Path for the camera primitive."
        ))
        self.add_parameter(Parameter(
            name="projection", label="Projection", param_type=ParamType.CHOICE,
            default="perspective", options=["perspective", "orthographic"],
            help_text="Camera lens projection type."
        ))
        self.add_parameter(Parameter(
            name="aspect_preset", label="Aspect Preset", param_type=ParamType.CHOICE,
            default="16:9 (1920x1080)",
            options=[
                "16:9 (1920x1080)",
                "16:9 (3840x2160)",
                "2.39:1 (Anamorphic)",
                "1:1 (Square)",
                "4:3 (1440x1080)",
                "Custom",
            ],
            help_text="Standard resolution / aspect ratio preset."
        ))
        self.add_parameter(Parameter(
            name="resolution_w", label="Resolution Width", param_type=ParamType.INT,
            default=1920, min_value=16, max_value=16384,
            help_text="Render image width in pixels."
        ))
        self.add_parameter(Parameter(
            name="resolution_h", label="Resolution Height", param_type=ParamType.INT,
            default=1080, min_value=16, max_value=16384,
            help_text="Render image height in pixels."
        ))
        self.add_parameter(Parameter(
            name="focal_length", label="Focal Length (mm)", param_type=ParamType.FLOAT,
            default=50.0, min_value=1.0, max_value=1000.0,
            help_text="Perspective focal length in millimeters."
        ))
        self.add_parameter(Parameter(
            name="horizontal_aperture", label="Horizontal Aperture (mm)", param_type=ParamType.FLOAT,
            default=20.955, min_value=0.1, max_value=200.0,
            help_text="Horizontal aperture of the sensor film gate in millimeters."
        ))
        self.add_parameter(Parameter(
            name="vertical_aperture", label="Vertical Aperture (mm)", param_type=ParamType.FLOAT,
            default=11.787, min_value=0.1, max_value=200.0,
            help_text="Vertical aperture of the sensor film gate in millimeters (calculated from resolution)."
        ))
        self.add_parameter(Parameter(
            name="near_clip", label="Near Clipping", param_type=ParamType.FLOAT,
            default=0.1, min_value=0.001, max_value=1000.0,
            help_text="Near clipping plane distance."
        ))
        self.add_parameter(Parameter(
            name="far_clip", label="Far Clipping", param_type=ParamType.FLOAT,
            default=10000.0, min_value=1.0, max_value=1000000.0,
            help_text="Far clipping plane distance."
        ))
        self.add_parameter(Parameter(
            name="f_stop", label="F-Stop", param_type=ParamType.FLOAT,
            default=0.0, min_value=0.0, max_value=64.0,
            help_text="Lens aperture f-stop for depth of field (0 disables DoF)."
        ))
        self.add_parameter(Parameter(
            name="focus_distance", label="Focus Distance", param_type=ParamType.FLOAT,
            default=5.0, min_value=0.01, max_value=10000.0,
            help_text="Focus plane distance from camera position."
        ))
        # Transform parameters
        self.add_parameter(Parameter(
            name="translate", label="Translate", param_type=ParamType.VEC3,
            default=(0.0, 2.0, 8.0), help_text="Camera position XYZ in world/parent space."
        ))
        self.add_parameter(Parameter(
            name="rotate", label="Rotate", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Camera Euler rotation XYZ in degrees."
        ))
        self.add_parameter(Parameter(
            name="scale", label="Scale", param_type=ParamType.VEC3,
            default=(1.0, 1.0, 1.0), help_text="Scale factors XYZ."
        ))

    def sync_optical_parameters(self, changed_param_name: str, new_val: Any = None) -> dict:
        """
        Couples aspect preset, resolution, and horizontal/vertical aperture.
        Returns a dict of {param_name: new_value} for any coupled parameters that changed.
        """
        updates = {}
        preset = str(self.get_param_value("aspect_preset", "16:9 (1920x1080)") or "16:9 (1920x1080)")
        res_w = int(self.get_param_value("resolution_w", 1920) or 1920)
        res_h = int(self.get_param_value("resolution_h", 1080) or 1080)
        hap = float(self.get_param_value("horizontal_aperture", 20.955) or 20.955)
        vap = float(self.get_param_value("vertical_aperture", 11.787) or 11.787)

        if new_val is not None:
            if changed_param_name == "aspect_preset":
                preset = str(new_val)
            elif changed_param_name == "resolution_w":
                res_w = int(new_val)
            elif changed_param_name == "resolution_h":
                res_h = int(new_val)
            elif changed_param_name == "horizontal_aperture":
                hap = float(new_val)
            elif changed_param_name == "vertical_aperture":
                vap = float(new_val)

        if changed_param_name == "aspect_preset":
            matched = self._res_for_preset(preset)
            if matched is not None:
                res_w, res_h = matched

            if preset != "Custom":
                updates["resolution_w"] = res_w
                updates["resolution_h"] = res_h
                self.set_param_value("resolution_w", res_w, mark_dirty=False)
                self.set_param_value("resolution_h", res_h, mark_dirty=False)
                new_vap = round(hap * (float(res_h) / max(1.0, float(res_w))), 4)
                updates["vertical_aperture"] = new_vap
                self.set_param_value("vertical_aperture", new_vap, mark_dirty=False)

        elif changed_param_name in ("resolution_w", "resolution_h"):
            expected_preset = self._preset_for_res(res_w, res_h)

            if preset != expected_preset:
                updates["aspect_preset"] = expected_preset
                self.set_param_value("aspect_preset", expected_preset, mark_dirty=False)

            new_vap = round(hap * (float(res_h) / max(1.0, float(res_w))), 4)
            updates["vertical_aperture"] = new_vap
            self.set_param_value("vertical_aperture", new_vap, mark_dirty=False)

        elif changed_param_name == "horizontal_aperture":
            new_vap = round(hap * (float(res_h) / max(1.0, float(res_w))), 4)
            updates["vertical_aperture"] = new_vap
            self.set_param_value("vertical_aperture", new_vap, mark_dirty=False)

        elif changed_param_name == "vertical_aperture":
            if preset != "Custom":
                updates["aspect_preset"] = "Custom"
                self.set_param_value("aspect_preset", "Custom", mark_dirty=False)

        return updates

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer = self.create_layer_and_stage(in_stage)
        if not stage:
            return in_stage, in_layer

        raw_path = str(self.get_param_value("prim_path", "") or "")
        resolved_path = ExpressionEngine.resolve(raw_path, self, getattr(self, "graph", None))
        sdf_path = validate_prim_path(resolved_path)
        if sdf_path is None:
            sdf_path = Sdf.Path(f"/cameras/{self.name}")

        ensure_parent_hierarchy(stage, sdf_path)
        cam = UsdGeom.Camera.Define(stage, sdf_path)
        if not cam:
            return stage, layer

        # Resolution & Aperture handling
        raw_rw = self.get_param_value("resolution_w", 1920)
        raw_rh = self.get_param_value("resolution_h", 1080)
        raw_hap = self.get_param_value("horizontal_aperture", 20.955)
        raw_vap = self.get_param_value("vertical_aperture", 11.787)
        res_w = 1920 if raw_rw is None else max(1, int(raw_rw))
        res_h = 1080 if raw_rh is None else max(1, int(raw_rh))
        hap = 20.955 if raw_hap is None else float(raw_hap)
        vap = 11.787 if raw_vap is None else float(raw_vap)
        preset = str(self.get_param_value("aspect_preset", "16:9 (1920x1080)") or "16:9 (1920x1080)")

        # Preset and resolution synchronization
        last_preset = getattr(self, "_last_preset", None)
        if last_preset is None:
            self._last_preset = preset

        if preset != getattr(self, "_last_preset", preset):
            # Preset was explicitly changed: update resolution to match preset
            self._last_preset = preset
            if preset != "Custom":
                matched = self._res_for_preset(preset)
                if matched is not None:
                    res_w, res_h = matched
                self.set_param_value("resolution_w", res_w, mark_dirty=False)
                self.set_param_value("resolution_h", res_h, mark_dirty=False)
        elif preset != "Custom":
            expected_preset = self._preset_for_res(res_w, res_h)

            if preset != expected_preset:
                preset = expected_preset
                self.set_param_value("aspect_preset", preset, mark_dirty=False)
                self._last_preset = preset

        if preset == "Custom":
            raw_vap_custom = self.get_param_value("vertical_aperture", 20.25)
            vap = 20.25 if raw_vap_custom is None else float(raw_vap_custom)
        else:
            vap = round(hap * (float(res_h) / max(1.0, float(res_w))), 4)
            self.set_param_value("vertical_aperture", vap, mark_dirty=False)

        # Optical properties
        proj = str(self.get_param_value("projection", "perspective") or "perspective")
        if proj == "orthographic":
            cam.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        else:
            cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)

        fl = float(self.get_param_value("focal_length", 50.0) or 50.0)
        cam.CreateFocalLengthAttr().Set(fl)
        cam.CreateHorizontalApertureAttr().Set(hap)
        cam.CreateVerticalApertureAttr().Set(vap)

        # Author resolution attribute on camera prim
        prim = cam.GetPrim()
        res_attr = prim.CreateAttribute("resolution", Sdf.ValueTypeNames.Int2, custom=True)
        res_attr.Set(Gf.Vec2i(res_w, res_h))

        cnear = float(self.get_param_value("near_clip", 0.1) or 0.1)
        cfar = float(self.get_param_value("far_clip", 10000.0) or 10000.0)
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(cnear, cfar))

        f_stop = float(self.get_param_value("f_stop", 0.0) or 0.0)
        cam.CreateFStopAttr().Set(f_stop)

        focus_dist = float(self.get_param_value("focus_distance", 5.0) or 5.0)
        cam.CreateFocusDistanceAttr().Set(focus_dist)

        # Transform matrix (OpenUSD convention)
        tr = self.get_param_value("translate") or (0.0, 2.0, 8.0)
        ro = self.get_param_value("rotate") or (0.0, 0.0, 0.0)
        sc = self.get_param_value("scale") or (1.0, 1.0, 1.0)

        mat = build_houdini_transform_matrix(
            translate=tr,
            rotate=ro,
            scale=sc,
        )

        op_name = f"transform:{self.name}"
        xform_op = None
        for op in cam.GetOrderedXformOps():
            if op.GetOpName() == f"xformOp:{op_name}":
                xform_op = op
                break

        if not xform_op:
            xform_op = cam.AddTransformOp(opSuffix=self.name)

        xform_op.Set(mat, Usd.TimeCode.Default())
        return stage, layer
