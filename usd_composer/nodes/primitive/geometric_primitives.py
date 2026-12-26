"""
Dedicated UsdGeom Schema Primitive Nodes for USD Composer.
Provides Cube, Sphere, Cylinder, Cone, Capsule, and procedural Plane nodes.
All nodes conform to standard OpenUSD UsdGeom schemas and author matrix4d xformOp:transform.
"""

from typing import Optional
import numpy as np
from pxr import Usd, Sdf, UsdGeom, Gf, Vt

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import (
    BaseNode,
    register_node,
    validate_prim_path,
    ensure_parent_hierarchy,
)
from usd_composer.core.xform_utils import build_houdini_transform_matrix


def _apply_primitive_xform(prim: Usd.Prim, t=(0.0, 0.0, 0.0), r=(0.0, 0.0, 0.0), s=(1.0, 1.0, 1.0)):
    """Applies matrix4d xformOp:transform to primitive at Usd.TimeCode.Default()."""
    xformable = UsdGeom.Xformable(prim)
    mat = build_houdini_transform_matrix(
        translate=t,
        rotate=r,
        scale=s,
    )
    xformable.ClearXformOpOrder()
    op = xformable.AddTransformOp()
    op.Set(mat, Usd.TimeCode.Default())


class _BaseGeoPrimitiveNode(BaseNode):
    supports_transform_gizmo = True

    def _prepare_prim_stage(self, in_stage: Optional[Usd.Stage]):
        stage, layer = self.create_layer_and_stage(in_stage)
        if not stage:
            return None, None, None
        raw_path = str(self.get_param_value("prim_path", "/$OS") or "")
        prim_path = validate_prim_path(raw_path)
        if prim_path is None:
            return stage, layer, None
        ensure_parent_hierarchy(stage, prim_path)
        return stage, layer, prim_path

    def _apply_node_xform(self, prim: Usd.Prim) -> None:
        t = self.get_param_value("position") or (0.0, 0.0, 0.0)
        r = self.get_param_value("rotation") or (0.0, 0.0, 0.0)
        s = self.get_param_value("scale") or (1.0, 1.0, 1.0)
        _apply_primitive_xform(prim, t, r, s)

    @staticmethod
    def _compute_axis_extent(half_len: float, rad: float, axis_str: str) -> Vt.Vec3fArray:
        if axis_str == "X":
            return Vt.Vec3fArray([Gf.Vec3f(-half_len, -rad, -rad), Gf.Vec3f(half_len, rad, rad)])
        if axis_str == "Y":
            return Vt.Vec3fArray([Gf.Vec3f(-rad, -half_len, -rad), Gf.Vec3f(rad, half_len, rad)])
        return Vt.Vec3fArray([Gf.Vec3f(-rad, -rad, -half_len), Gf.Vec3f(rad, rad, half_len)])


    def _add_prim_path_param(self) -> None:
        self.add_parameter(Parameter(
            name="prim_path", label="Primitive Path", param_type=ParamType.PRIM_PATH,
            default="/$OS", help_text="Destination USD prim path.",
        ))

    def _add_transform_params(self) -> None:
        self.add_parameter(Parameter(
            name="position", label="Position XYZ", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="World position.",
        ))
        self.add_parameter(Parameter(
            name="rotation", label="Rotation XYZ", param_type=ParamType.VEC3,
            default=(0.0, 0.0, 0.0), help_text="Rotation angles in degrees.",
        ))
        self.add_parameter(Parameter(
            name="scale", label="Scale XYZ", param_type=ParamType.VEC3,
            default=(1.0, 1.0, 1.0), help_text="Scale factors.",
        ))

    def _add_radius_height_axis_params(
        self,
        *,
        default_radius: float,
        radius_help: str,
        height_help: str,
    ) -> None:
        self._add_prim_path_param()
        self.add_parameter(Parameter(
            name="radius", label="Radius", param_type=ParamType.FLOAT,
            default=default_radius, min_value=0.001, help_text=radius_help,
        ))
        self.add_parameter(Parameter(
            name="height", label="Height", param_type=ParamType.FLOAT,
            default=2.0, min_value=0.001, help_text=height_help,
        ))
        self.add_parameter(Parameter(
            name="axis", label="Axis", param_type=ParamType.CHOICE,
            default="Z", options=["X", "Y", "Z"], help_text="Alignment axis.",
        ))
        self._add_transform_params()

    def _cook_axis_prim(self, in_stage, in_layer, schema_cls, default_radius: float, include_cap_in_extent: bool = False):
        stage, layer, prim_path = self._prepare_prim_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        gprim = schema_cls.Define(stage, prim_path)
        rad = float(self.get_param_value("radius", default_radius))
        h = float(self.get_param_value("height", 2.0))
        axis_str = str(self.get_param_value("axis", "Z"))
        gprim.CreateRadiusAttr().Set(rad)
        gprim.CreateHeightAttr().Set(h)
        gprim.CreateAxisAttr().Set(axis_str)
        half_len = (h * 0.5 + rad) if include_cap_in_extent else (h * 0.5)
        gprim.CreateExtentAttr().Set(self._compute_axis_extent(half_len, rad, axis_str))
        self._apply_node_xform(gprim.GetPrim())
        return stage, layer


@register_node
class CubeNode(_BaseGeoPrimitiveNode):
    node_type = "cube"
    nice_name = "Cube"
    category = "Primitives"
    description = "Authors a standard UsdGeom.Cube primitive."

    def _init_parameters(self):
        self._add_prim_path_param()
        self.add_parameter(Parameter(
            name="size", label="Size", param_type=ParamType.FLOAT,
            default=2.0, min_value=0.001, help_text="Length of cube sides."
        ))
        self._add_transform_params()

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        stage, layer, prim_path = self._prepare_prim_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        cube = UsdGeom.Cube.Define(stage, prim_path)
        sz = float(self.get_param_value("size", 2.0))
        cube.CreateSizeAttr().Set(sz)
        half_sz = sz * 0.5
        cube.CreateExtentAttr().Set(Vt.Vec3fArray([
            Gf.Vec3f(-half_sz, -half_sz, -half_sz),
            Gf.Vec3f(half_sz, half_sz, half_sz)
        ]))
        self._apply_node_xform(cube.GetPrim())
        return stage, layer


@register_node
class SphereNode(_BaseGeoPrimitiveNode):
    node_type = "sphere"
    nice_name = "Sphere"
    category = "Primitives"
    description = "Authors a standard UsdGeom.Sphere primitive."

    def _init_parameters(self):
        self._add_prim_path_param()
        self.add_parameter(Parameter(
            name="radius", label="Radius", param_type=ParamType.FLOAT,
            default=1.0, min_value=0.001, help_text="Sphere radius."
        ))
        self._add_transform_params()

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        stage, layer, prim_path = self._prepare_prim_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        sphere = UsdGeom.Sphere.Define(stage, prim_path)
        rad = float(self.get_param_value("radius", 1.0))
        sphere.CreateRadiusAttr().Set(rad)
        sphere.CreateExtentAttr().Set(Vt.Vec3fArray([
            Gf.Vec3f(-rad, -rad, -rad),
            Gf.Vec3f(rad, rad, rad)
        ]))
        self._apply_node_xform(sphere.GetPrim())
        return stage, layer


@register_node
class CylinderNode(_BaseGeoPrimitiveNode):
    node_type = "cylinder"
    nice_name = "Cylinder"
    category = "Primitives"
    description = "Authors a standard UsdGeom.Cylinder primitive."

    def _init_parameters(self):
        self._add_radius_height_axis_params(
            default_radius=1.0,
            radius_help="Cylinder cross-section radius.",
            height_help="Cylinder height.",
        )

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        return self._cook_axis_prim(in_stage, in_layer, UsdGeom.Cylinder, default_radius=1.0)


@register_node
class ConeNode(_BaseGeoPrimitiveNode):
    node_type = "cone"
    nice_name = "Cone"
    category = "Primitives"
    description = "Authors a standard UsdGeom.Cone primitive."

    def _init_parameters(self):
        self._add_radius_height_axis_params(
            default_radius=1.0,
            radius_help="Base radius.",
            height_help="Cone height.",
        )

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        return self._cook_axis_prim(in_stage, in_layer, UsdGeom.Cone, default_radius=1.0)


@register_node
class CapsuleNode(_BaseGeoPrimitiveNode):
    node_type = "capsule"
    nice_name = "Capsule"
    category = "Primitives"
    description = "Authors a standard UsdGeom.Capsule primitive."

    def _init_parameters(self):
        self._add_radius_height_axis_params(
            default_radius=0.5,
            radius_help="Cap and cylinder radius.",
            height_help="Total height.",
        )

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        return self._cook_axis_prim(
            in_stage, in_layer, UsdGeom.Capsule, default_radius=0.5, include_cap_in_extent=True
        )


@register_node
class PlaneNode(_BaseGeoPrimitiveNode):
    node_type = "plane"
    nice_name = "Plane"
    category = "Primitives"
    description = "Procedural subdivision plane / grid authored as UsdGeom.Mesh."

    def _init_parameters(self):
        self._add_prim_path_param()
        self.add_parameter(Parameter(
            name="width", label="Width", param_type=ParamType.FLOAT,
            default=10.0, min_value=0.001, help_text="Dimension along width axis."
        ))
        self.add_parameter(Parameter(
            name="length", label="Length", param_type=ParamType.FLOAT,
            default=10.0, min_value=0.001, help_text="Dimension along depth/height axis."
        ))
        self.add_parameter(Parameter(
            name="subdivisions", label="Subdivisions", param_type=ParamType.INT,
            default=1, min_value=1, max_value=256, help_text="Grid segments per axis."
        ))
        self.add_parameter(Parameter(
            name="axis", label="Orientation", param_type=ParamType.CHOICE,
            default="Y", options=["X", "Y", "Z"], help_text="Plane normal alignment."
        ))
        self._add_transform_params()

    def cook(self, in_stage: Optional[Usd.Stage], in_layer: Optional[Sdf.Layer], time_code: float = 0.0):
        stage, layer, prim_path = self._prepare_prim_stage(in_stage)
        if stage is None:
            return in_stage, in_layer
        if prim_path is None:
            return stage, layer

        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        w = float(self.get_param_value("width", 10.0))
        l = float(self.get_param_value("length", 10.0))
        axis = str(self.get_param_value("axis", "Y"))
        subs = max(1, int(self.get_param_value("subdivisions", 1)))

        hw, hl = w * 0.5, l * 0.5
        xs = np.linspace(-hw, hw, subs + 1)
        zs = np.linspace(-hl, hl, subs + 1)

        points = []
        uvs = []
        for j in range(subs + 1):
            v_coord = j / subs
            for i in range(subs + 1):
                u_coord = i / subs
                uvs.append(Gf.Vec2f(u_coord, v_coord))
                if axis == "Z":
                    points.append(Gf.Vec3f(xs[i], zs[j], 0.0))
                elif axis == "X":
                    points.append(Gf.Vec3f(0.0, xs[i], zs[j]))
                else:  # Y floor (X, Z)
                    points.append(Gf.Vec3f(xs[i], 0.0, zs[j]))

        face_counts = []
        face_indices = []
        for j in range(subs):
            for i in range(subs):
                idx0 = j * (subs + 1) + i
                idx1 = idx0 + 1
                idx2 = (j + 1) * (subs + 1) + (i + 1)
                idx3 = (j + 1) * (subs + 1) + i
                face_counts.append(4)
                # Counter-clockwise perimeter winding so normal points up (+Y, +Z, +X)
                if axis == "Y":
                    face_indices.extend([idx0, idx3, idx2, idx1])  # normal points +Y
                elif axis == "Z":
                    face_indices.extend([idx0, idx1, idx2, idx3])  # normal points +Z
                else:
                    face_indices.extend([idx0, idx1, idx2, idx3])

        mesh.CreatePointsAttr().Set(Vt.Vec3fArray(points))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray(face_counts))
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray(face_indices))

        norm_vec = Gf.Vec3f(0, 1, 0) if axis == "Y" else (Gf.Vec3f(0, 0, 1) if axis == "Z" else Gf.Vec3f(1, 0, 0))
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray([norm_vec] * len(points)))
        UsdGeom.PointBased(mesh).SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        primvar_api = UsdGeom.PrimvarsAPI(mesh)
        uv_pv = primvar_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        uv_pv.Set(Vt.Vec2fArray(uvs))

        min_pt = Gf.Vec3f(min(p[0] for p in points), min(p[1] for p in points), min(p[2] for p in points))
        max_pt = Gf.Vec3f(max(p[0] for p in points), max(p[1] for p in points), max(p[2] for p in points))
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray([min_pt, max_pt]))
        self._apply_node_xform(mesh.GetPrim())
        return stage, layer
