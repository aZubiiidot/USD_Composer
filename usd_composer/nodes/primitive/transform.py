"""
Transform Node and Matrix Utilities for USD Composer.
Matches Houdini Solaris Transform LOP matrix architecture.
"""

from typing import Optional, Tuple, Dict, Any
from pxr import Usd, Sdf, UsdGeom, Gf

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.core.expressions import ExpressionEngine
from usd_composer.core.prim_pattern import is_prim_pattern, resolve_prim_patterns
from usd_composer.core.xform_utils import build_houdini_transform_matrix
from usd_composer.nodes.base import BaseNode, register_node, validate_prim_path, ensure_parent_hierarchy


@register_node
class TransformNode(BaseNode):
    node_type = "transform"
    nice_name = "Transform"
    category = "Modify"
    description = "Transforms a target USD primitive and its hierarchy matching Houdini Solaris Transform LOP."
    supports_transform_gizmo = True

    _TRANSFORM_ONLY_PARAMS = frozenset({
        "translate", "rotate", "scale", "shear", "uniform_scale",
        "pivot", "pivot_rotate", "xform_order", "rot_order",
    })

    def is_transform_only_param(self, param_name: str) -> bool:
        return param_name in self._TRANSFORM_ONLY_PARAMS

    def get_gizmo_pivot_and_op(self) -> Tuple[Optional[Tuple[float, float, float]], str]:
        p = self.get_param_value("pivot")
        piv = (float(p[0]), float(p[1]), float(p[2])) if isinstance(p, (list, tuple)) and len(p) >= 3 else None
        return piv, f"transform:{self.name}"

    def build_interactive_matrix(self, overrides: Optional[Dict[str, Any]] = None) -> Gf.Matrix4d:
        ov = overrides or {}
        t_val = list(ov.get("translate") or self.get_param_value("translate") or (0, 0, 0))
        r_val = list(ov.get("rotate") or self.get_param_value("rotate") or (0, 0, 0))
        s_val = list(ov.get("scale") or self.get_param_value("scale") or (1, 1, 1))
        sh_val = list(ov.get("shear") or self.get_param_value("shear") or (0, 0, 0))
        u_scale = float(ov.get("uniform_scale", self.get_param_value("uniform_scale", 1.0) or 1.0))
        p_val = list(ov.get("pivot") or self.get_param_value("pivot") or (0, 0, 0))
        pr_val = list(ov.get("pivot_rotate") or self.get_param_value("pivot_rotate") or (0, 0, 0))
        xo = str(ov.get("xform_order", self.get_param_value("xform_order", "Scale Rot Trans")))
        ro = str(ov.get("rot_order", self.get_param_value("rot_order", "Rx Ry Rz")))
        return build_houdini_transform_matrix(
            translate=t_val, rotate=r_val, scale=s_val, shear=sh_val,
            uniform_scale=u_scale, pivot_translate=p_val, pivot_rotate=pr_val,
            xform_order=xo, rot_order=ro,
        )

    def apply_interactive_viewport_sync(self, param_name: str, value: Any, viewports, param_panels) -> bool:
        paths = self.get_target_prim_paths(evaluate=True)
        if not paths:
            return False
        raw_pat = " ".join(paths)
        mat = self.build_interactive_matrix({param_name: value})
        for vp in viewports:
            if vp.stage:
                if is_prim_pattern(raw_pat):
                    for m_prim in resolve_prim_patterns(vp.stage, raw_pat):
                        if not m_prim.IsValid() or m_prim.IsInstanceProxy():
                            continue
                        vp._apply_interactive_matrix(m_prim.GetPath().pathString, mat, op_suffix=self.name)
                elif Sdf.Path.IsValidPathString(paths[0]):
                    vp._apply_interactive_matrix(paths[0], mat, op_suffix=self.name)
            vp.update()
        return True

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="$LASTPRIM", help_text="Target prim path to transform."
        ))
        self.add_parameter(Parameter(
            name="xform_order", label="Transform Order", param_type=ParamType.CHOICE,
            default="Scale Rot Trans",
            options=[
                "Scale Rot Trans",
                "Scale Trans Rot",
                "Rot Scale Trans",
                "Rot Trans Scale",
                "Trans Scale Rot",
                "Trans Rot Scale",
            ],
            help_text="Order in which scale, rotation, and translation are applied."
        ))
        self.add_parameter(Parameter(
            name="rot_order", label="Rotate Order", param_type=ParamType.CHOICE,
            default="Rx Ry Rz",
            options=["Rx Ry Rz", "Rx Rz Ry", "Ry Rx Rz", "Ry Rz Rx", "Rz Rx Ry", "Rz Ry Rx"],
            help_text="Euler rotation axis order."
        ))
        self.add_parameter(Parameter(
            name="translate", label="Translate", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Translation XYZ."
        ))
        self.add_parameter(Parameter(
            name="rotate", label="Rotate", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Rotation angles XYZ in degrees."
        ))
        self.add_parameter(Parameter(
            name="scale", label="Scale", param_type=ParamType.VEC3,
            default=(1.0, 1.0, 1.0), help_text="Scale factors XYZ."
        ))
        self.add_parameter(Parameter(
            name="shear", label="Shear", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Shear factors XY, XZ, YZ."
        ))
        self.add_parameter(Parameter(
            name="uniform_scale", label="Uniform Scale", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.0001, max_value=100.0, help_text="Global multiplier for scale."
        ))
        self.add_parameter(Parameter(
            name="pivot", label="Pivot Translate", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Center of rotation and scale."
        ))
        self.add_parameter(Parameter(
            name="pivot_rotate", label="Pivot Rotate", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Pivot orientation Euler angles."
        ))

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
        if not raw_path.strip() or raw_path.strip() == "$LASTPRIM":
            raw_path = ExpressionEngine.resolve("$LASTPRIM", self, getattr(self, "graph", None)) or ""

        mat = build_houdini_transform_matrix(
            translate=self.get_param_value("translate") or (0.0, 0.0, 0.0),
            rotate=self.get_param_value("rotate") or (0.0, 0.0, 0.0),
            scale=self.get_param_value("scale") or (1.0, 1.0, 1.0),
            shear=self.get_param_value("shear") or (0.0, 0.0, 0.0),
            uniform_scale=float(self.get_param_value("uniform_scale", 1.0) or 1.0),
            pivot_translate=self.get_param_value("pivot") or (0.0, 0.0, 0.0),
            pivot_rotate=self.get_param_value("pivot_rotate") or (0.0, 0.0, 0.0),
            xform_order=str(self.get_param_value("xform_order", "Scale Rot Trans")),
            rot_order=str(self.get_param_value("rot_order", "Rx Ry Rz")),
        )

        if is_prim_pattern(raw_path):
            target_prims = resolve_prim_patterns(stage, raw_path)
        else:
            sdf_path = validate_prim_path(raw_path)
            if sdf_path is None:
                return stage, layer
            prim = stage.GetPrimAtPath(sdf_path)
            if not prim.IsValid():
                ensure_parent_hierarchy(stage, sdf_path)
                prim = stage.OverridePrim(sdf_path)
            if not prim.IsA(UsdGeom.Xformable) and not prim.GetTypeName():
                prim.SetTypeName("Xform")
            target_prims = [prim]

        last_suffix = getattr(self, "_last_op_suffix", None)
        op_name = f"transform:{self.name}"
        for prim in target_prims:
            if not prim.IsValid() or prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Xformable):
                continue
            sdf_path = prim.GetPath()
            xformable = UsdGeom.Xformable(prim)

            if last_suffix and last_suffix != self.name:
                old_prop = f"xformOp:transform:{last_suffix}"
                prim_spec = layer.GetPrimAtPath(sdf_path)
                if prim_spec and old_prop in prim_spec.properties:
                    prim_spec.RemoveProperty(prim_spec.properties[old_prop])
                    order_attr = prim_spec.properties.get("xformOpOrder")
                    if order_attr and order_attr.default:
                        order_attr.default = [x for x in order_attr.default if x != old_prop]

            xform_op = None
            for op in xformable.GetOrderedXformOps():
                if op.GetOpName() == f"xformOp:{op_name}":
                    xform_op = op
                    break

            if not xform_op:
                existing_ops = list(xformable.GetOrderedXformOps())
                xform_op = xformable.AddTransformOp(opSuffix=self.name)
                if existing_ops:
                    xformable.SetXformOpOrder([xform_op] + existing_ops)

            xform_op.Set(mat, Usd.TimeCode.Default())

        self._last_op_suffix = self.name
        return stage, layer
