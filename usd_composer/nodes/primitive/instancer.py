"""
Instancer node for USD Composer.
Creates a UsdGeom.PointInstancer with Grid, Circle, or Random instance distributions
referencing one or more prototype prims on the input stage.
"""

import math
import random
from typing import List, Optional, Tuple
from pxr import Gf, Sdf, Usd, UsdGeom, Vt
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import (
    BaseNode,
    ensure_parent_hierarchy,
    register_node,
    validate_prim_path,
)


@register_node
class InstancerNode(BaseNode):
    node_type = "instancer"
    nice_name = "Instancer"
    category = "Primitives"
    description = "Creates a UsdGeom.PointInstancer scattering prototype primitives in Grid, Circle, or Random patterns."

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="prim_path",
                label="Instancer Path",
                param_type=ParamType.PRIM_PATH,
                default="/World/instancer1",
                help_text="USD path for the created PointInstancer prim.",
            )
        )
        self.add_parameter(
            Parameter(
                name="prototype_paths",
                label="Prototype Paths",
                param_type=ParamType.STRING,
                default="/cube",
                help_text="Comma or space-separated USD prim paths of prototypes to instance.",
            )
        )
        self.add_parameter(
            Parameter(
                name="pattern",
                label="Pattern",
                param_type=ParamType.CHOICE,
                default="Grid",
                options=["Grid", "Circle", "Random"],
            )
        )
        self.add_parameter(
            Parameter(
                name="count_x",
                label="Count / X",
                param_type=ParamType.INT,
                default=5,
                min_value=1,
                max_value=500,
                help_text="Grid X count, or total instance count for Circle/Random.",
            )
        )
        self.add_parameter(
            Parameter(
                name="count_z",
                label="Count Z (Grid)",
                param_type=ParamType.INT,
                default=5,
                min_value=1,
                max_value=500,
                help_text="Grid Z count (used when Pattern is Grid).",
            )
        )
        self.add_parameter(
            Parameter(
                name="spacing",
                label="Spacing / Radius",
                param_type=ParamType.FLOAT,
                default=2.5,
                min_value=0.01,
                max_value=1000.0,
            )
        )
        self.add_parameter(
            Parameter(
                name="seed",
                label="Seed",
                param_type=ParamType.INT,
                default=42,
                min_value=0,
                max_value=999999,
            )
        )
        self.add_parameter(
            Parameter(
                name="random_yaw",
                label="Random Yaw",
                param_type=ParamType.BOOL,
                default=False,
            )
        )
        self.add_parameter(
            Parameter(
                name="scale_min",
                label="Min Scale",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.01,
                max_value=100.0,
            )
        )
        self.add_parameter(
            Parameter(
                name="scale_max",
                label="Max Scale",
                param_type=ParamType.FLOAT,
                default=1.0,
                min_value=0.01,
                max_value=100.0,
            )
        )

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if not in_stage:
            return None, None

        stage, layer = self.create_layer_and_stage(in_stage)
        prim_path_str = self.get_param_value("prim_path", "/World/instancer1") or "/World/instancer1"
        sdf_path = validate_prim_path(prim_path_str)
        if sdf_path is None:
            print(f"[InstancerNode] Invalid prim_path ignored: {prim_path_str!r}")
            return stage, layer
        ensure_parent_hierarchy(stage, sdf_path)

        raw_protos = str(self.get_param_value("prototype_paths", "/World/geo/cube1"))
        tokens = [t.strip() for t in raw_protos.replace(",", " ").split() if t.strip()]
        proto_paths: List[Sdf.Path] = []
        for tok in tokens:
            try:
                p = Sdf.Path(tok)
                if p.IsPrimPath():
                    proto_paths.append(p)
            except Exception:
                continue

        instancer = UsdGeom.PointInstancer.Define(stage, sdf_path)
        if proto_paths:
            instancer.CreatePrototypesRel().SetTargets(proto_paths)

        pattern = self.get_param_value("pattern", "Grid")
        cx = max(1, int(self.get_param_value("count_x", 5)))
        cz = max(1, int(self.get_param_value("count_z", 5)))
        spacing = float(self.get_param_value("spacing", 2.5))
        seed = int(self.get_param_value("seed", 42))
        random_yaw = bool(self.get_param_value("random_yaw", False))
        s_min = float(self.get_param_value("scale_min", 1.0))
        s_max = max(s_min, float(self.get_param_value("scale_max", 1.0)))

        rng = random.Random(seed)
        positions: List[Gf.Vec3f] = []
        proto_indices: List[int] = []
        orientations: List[Gf.Quath] = []
        scales: List[Gf.Vec3f] = []

        if pattern == "Grid":
            offset_x = (cx - 1) * spacing * 0.5
            offset_z = (cz - 1) * spacing * 0.5
            for ix in range(cx):
                for iz in range(cz):
                    positions.append(Gf.Vec3f(ix * spacing - offset_x, 0.0, iz * spacing - offset_z))
        elif pattern == "Circle":
            for i in range(cx):
                angle = (2.0 * math.pi * i) / cx
                positions.append(Gf.Vec3f(math.cos(angle) * spacing, 0.0, math.sin(angle) * spacing))
        else:  # Random
            for _ in range(cx):
                angle = rng.uniform(0.0, 2.0 * math.pi)
                radius = math.sqrt(rng.uniform(0.0, 1.0)) * spacing
                positions.append(Gf.Vec3f(math.cos(angle) * radius, 0.0, math.sin(angle) * radius))

        num_protos = max(1, len(proto_paths))
        for idx in range(len(positions)):
            proto_indices.append(rng.randrange(num_protos) if pattern == "Random" else (idx % num_protos))
            if random_yaw:
                yaw = rng.uniform(0.0, 2.0 * math.pi)
                half = yaw * 0.5
                orientations.append(Gf.Quath(math.cos(half), 0.0, math.sin(half), 0.0))
            else:
                orientations.append(Gf.Quath(1.0, 0.0, 0.0, 0.0))
            sc = rng.uniform(s_min, s_max) if s_max > s_min else s_min
            scales.append(Gf.Vec3f(sc, sc, sc))

        instancer.CreatePositionsAttr().Set(Vt.Vec3fArray(positions))
        instancer.CreateProtoIndicesAttr().Set(Vt.IntArray(proto_indices))
        instancer.CreateOrientationsAttr().Set(Vt.QuathArray(orientations))
        instancer.CreateScalesAttr().Set(Vt.Vec3fArray(scales))

        return stage, layer
