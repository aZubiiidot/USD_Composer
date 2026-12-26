"""GPU mesh buffers, render batch dataclasses, light visualizers, and procedural geometry."""

from __future__ import annotations
import math
import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from OpenGL import GL
from pxr import Gf


@dataclass
class RenderLightInfo:
    light_type: int  # 0: Distant, 1: Sphere, 2: Rect, 3: Disk, 4: Cylinder
    position: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    color: Tuple[float, float, float]
    intensity: float
    prim_path: str = ""
    right: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    up: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    size: Tuple[float, float] = (1.0, 1.0)
    radius: float = 0.0
    is_dome_virtual: bool = False
    cast_shadows: bool = True
    shadow_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cone_angle: float = 180.0
    cone_softness: float = 0.0
    cone_focus: float = 0.0
    cone_focus_tint: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    diffuse: float = 1.0
    specular: float = 1.0
    texture_file: Optional[str] = None
    ies_file: Optional[str] = None
    treat_as_point: bool = False
    treat_as_line: bool = False
    is_normalized: bool = False
    raw_area_scale: float = 1.0
    color_temp_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class RenderLightBatch:
    prim_path: str
    transform_matrix: np.ndarray
    wire_lines: np.ndarray
    light_type: str
    color: Tuple[float, float, float]
    world_pos: Gf.Vec3d


class LightVisualizer:
    """Generates wireframe line arrays for USD light prim representations in the viewport."""

    @staticmethod
    def make_rect_light(w: float = 1.0, h: float = 1.0) -> np.ndarray:
        hw, hh = float(w) * 0.5, float(h) * 0.5
        arr = [
            [-hw, -hh, 0], [ hw, -hh, 0],
            [ hw, -hh, 0], [ hw,  hh, 0],
            [ hw,  hh, 0], [-hw,  hh, 0],
            [-hw,  hh, 0], [-hw, -hh, 0],
            # Normal indicator arrow along -Z (light emission)
            [0, 0, 0], [0, 0, -max(w, h) * 0.6],
            [0, 0, -max(w, h) * 0.6], [ 0.08 * w, 0, -max(w, h) * 0.45],
            [0, 0, -max(w, h) * 0.6], [-0.08 * w, 0, -max(w, h) * 0.45],
        ]
        return np.array(arr, dtype=np.float32)

    @staticmethod
    def make_disk_light(r: float = 0.5, segs: int = 24) -> np.ndarray:
        lines = []
        for i in range(segs):
            t0 = 2.0 * math.pi * float(i) / segs
            t1 = 2.0 * math.pi * float(i + 1) / segs
            lines.extend([
                [math.cos(t0) * r, math.sin(t0) * r, 0],
                [math.cos(t1) * r, math.sin(t1) * r, 0],
            ])
        lines.extend([
            [0, 0, 0], [0, 0, -r * 0.8],
            [0, 0, -r * 0.8], [ 0.1 * r, 0, -r * 0.6],
            [0, 0, -r * 0.8], [-0.1 * r, 0, -r * 0.6],
        ])
        return np.array(lines, dtype=np.float32)

    @staticmethod
    def make_sphere_light(r: float = 0.5, segs: int = 20) -> np.ndarray:
        lines = []
        for i in range(segs):
            t0 = 2.0 * math.pi * float(i) / segs
            t1 = 2.0 * math.pi * float(i + 1) / segs
            c0, s0 = math.cos(t0) * r, math.sin(t0) * r
            c1, s1 = math.cos(t1) * r, math.sin(t1) * r
            lines.extend([[c0, s0, 0], [c1, s1, 0]])
            lines.extend([[c0, 0, s0], [c1, 0, s1]])
            lines.extend([[0, c0, s0], [0, c1, s1]])
        return np.array(lines, dtype=np.float32)

    @staticmethod
    def make_cylinder_light(r: float = 0.1, length: float = 1.0, segs: int = 16) -> np.ndarray:
        lines = []
        hl = float(length) * 0.5
        for i in range(segs):
            t0 = 2.0 * math.pi * float(i) / segs
            t1 = 2.0 * math.pi * float(i + 1) / segs
            c0, s0 = math.cos(t0) * r, math.sin(t0) * r
            c1, s1 = math.cos(t1) * r, math.sin(t1) * r
            lines.extend([[-hl, c0, s0], [-hl, c1, s1]])
            lines.extend([[ hl, c0, s0], [ hl, c1, s1]])
        lines.extend([
            [-hl,  r,  0], [hl,  r,  0],
            [-hl, -r,  0], [hl, -r,  0],
            [-hl,  0,  r], [hl,  0,  r],
            [-hl,  0, -r], [hl,  0, -r],
        ])
        return np.array(lines, dtype=np.float32)

    @staticmethod
    def make_distant_light(sz: float = 0.6) -> np.ndarray:
        lines = []
        segs = 16
        for i in range(segs):
            t0 = 2.0 * math.pi * float(i) / segs
            t1 = 2.0 * math.pi * float(i + 1) / segs
            lines.extend([
                [math.cos(t0) * sz, math.sin(t0) * sz, 0],
                [math.cos(t1) * sz, math.sin(t1) * sz, 0],
            ])
        for dx, dy in [(-sz * 0.45, -sz * 0.45), (sz * 0.45, -sz * 0.45), (sz * 0.45, sz * 0.45), (-sz * 0.45, sz * 0.45)]:
            lines.extend([
                [dx, dy, 0], [dx, dy, -sz * 1.6],
                [dx, dy, -sz * 1.6], [dx + sz * 0.12, dy, -sz * 1.3],
            ])
        return np.array(lines, dtype=np.float32)

    @classmethod
    def build_for_light_type(
        cls,
        light_type: str,
        *,
        radius: float = 0.5,
        width: float = 1.0,
        height: float = 1.0,
        length: float = 1.0,
        treat_as_point: bool = False,
        treat_as_line: bool = False,
    ) -> Optional[np.ndarray]:
        """Builds light locator wireframe segments matching UsdLux prim type and dimensions."""
        lt = (light_type or "").lower()
        if lt == "domelight":
            return cls.make_dome_light(1.0)
        if lt in ("rectlight", "portallight"):
            return cls.make_rect_light(float(width), float(height))
        if lt == "distantlight":
            return cls.make_distant_light(0.8)
        if lt == "spherelight":
            return cls.make_sphere_light(0.05 if treat_as_point else float(radius))
        if lt == "disklight":
            return cls.make_disk_light(float(radius))
        if lt == "cylinderlight":
            return cls.make_cylinder_light(0.015 if treat_as_line else float(radius), float(length))
        return None

    @staticmethod
    def make_dome_light(sz: float = 1.0) -> np.ndarray:
        lines = []
        segs = 24
        for i in range(segs):
            t0 = 2.0 * math.pi * float(i) / segs
            t1 = 2.0 * math.pi * float(i + 1) / segs
            lines.extend([
                [math.cos(t0) * sz, 0, math.sin(t0) * sz],
                [math.cos(t1) * sz, 0, math.sin(t1) * sz],
            ])
        lines.extend([
            [-sz, 0, 0], [sz, 0, 0],
            [0, 0, -sz], [0, 0, sz],
            [0, 0, 0], [0, sz * 0.7, 0],
        ])
        return np.array(lines, dtype=np.float32)

    @staticmethod
    def make_camera_frustum(fl: float = 50.0, hap: float = 20.955, vap: float = 15.2908, sz: float = 0.5) -> np.ndarray:
        bw, bh, bd = 0.3 * sz, 0.22 * sz, 0.35 * sz
        aspect = hap / max(0.1, vap)
        tan_h = (vap * 0.5) / max(1.0, fl)
        tan_w = tan_h * aspect
        d = 0.8 * sz
        fw = d * tan_w
        fh = d * tan_h

        lines = [
            # Body box (z from 0 to +bd)
            [-bw, -bh, 0], [ bw, -bh, 0],
            [ bw, -bh, 0], [ bw,  bh, 0],
            [ bw,  bh, 0], [-bw,  bh, 0],
            [-bw,  bh, 0], [-bw, -bh, 0],

            [-bw, -bh, bd], [ bw, -bh, bd],
            [ bw, -bh, bd], [ bw,  bh, bd],
            [ bw,  bh, bd], [-bw,  bh, bd],
            [-bw, -bh, bd], [-bw, -bh, bd],

            [-bw, -bh, 0], [-bw, -bh, bd],
            [ bw, -bh, 0], [ bw, -bh, bd],
            [ bw,  bh, 0], [ bw,  bh, bd],
            [-bw,  bh, 0], [-bw,  bh, bd],

            # Frustum cone from origin to -d
            [0, 0, 0], [-fw, -fh, -d],
            [0, 0, 0], [ fw, -fh, -d],
            [0, 0, 0], [ fw,  fh, -d],
            [0, 0, 0], [-fw,  fh, -d],

            # Frustum film plane at -d
            [-fw, -fh, -d], [ fw, -fh, -d],
            [ fw, -fh, -d], [ fw,  fh, -d],
            [ fw,  fh, -d], [-fw,  fh, -d],
            [-fw,  fh, -d], [-fw, -fh, -d],

            # Up-vector indicator triangle on top of film plane
            [-fw * 0.4, fh, -d], [0, fh + 0.15 * sz, -d],
            [0, fh + 0.15 * sz, -d], [fw * 0.4, fh, -d],
        ]
        return np.array(lines, dtype=np.float32)


class GPUMeshBuffers:
    """Manages VRAM VAO/VBO handles for a shared or single mesh geometry."""

    def __init__(self):
        self.vao_smooth: int = 0
        self.vao_flat: int = 0
        self.vao_wire: int = 0
        self.vbo_pos: int = 0
        self.vbo_prev_pos: int = 0
        self.vbo_smooth_norm: int = 0
        self.vbo_flat_norm: int = 0
        self.vbo_uv: int = 0
        self.vbo_tangent: int = 0
        self.vbo_color: int = 0
        self.vbo_wire: int = 0
        self.vertex_count: int = 0
        self.wire_vertex_count: int = 0
        self.uploaded: bool = False

    @staticmethod
    def _upload_vbo(data: np.ndarray) -> int:
        arr = np.ascontiguousarray(data, dtype=np.float32)
        vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
        return vbo

    def upload(
        self,
        vertices: np.ndarray,
        smooth_normals: np.ndarray,
        flat_normals: np.ndarray,
        uvs: np.ndarray,
        tangents: np.ndarray,
        colors: np.ndarray,
        wire_vertices: Optional[np.ndarray],
        tangent_signs: Optional[np.ndarray] = None,
    ) -> bool:
        if self.uploaded:
            return True
        if vertices is None or len(vertices) == 0:
            return False
        try:
            self.vertex_count = int(len(vertices))
            self.vbo_pos = self._upload_vbo(vertices)
            self.vbo_prev_pos = self._upload_vbo(vertices)
            self.vbo_smooth_norm = self._upload_vbo(smooth_normals)
            self.vbo_flat_norm = self._upload_vbo(flat_normals)
            self.vbo_uv = self._upload_vbo(uvs)
            tan_arr = np.asarray(tangents, dtype=np.float32)
            if tan_arr.ndim == 2 and tan_arr.shape[1] == 3:
                signs = (
                    np.asarray(tangent_signs, dtype=np.float32).reshape(-1, 1)
                    if tangent_signs is not None and len(tangent_signs) == len(tan_arr)
                    else np.ones((len(tan_arr), 1), dtype=np.float32)
                )
                tan4 = np.hstack([tan_arr, signs]).astype(np.float32)
            else:
                tan4 = tan_arr
            self.vbo_tangent = self._upload_vbo(tan4)
            self.vbo_color = self._upload_vbo(colors)

            for attr_vao_name, norm_vbo in (("vao_smooth", self.vbo_smooth_norm), ("vao_flat", self.vbo_flat_norm)):
                vao = int(GL.glGenVertexArrays(1))
                GL.glBindVertexArray(vao)
                for loc, vbo, comps in (
                    (0, self.vbo_pos, 3),
                    (1, norm_vbo, 3),
                    (2, self.vbo_uv, 2),
                    (3, self.vbo_tangent, 4),
                    (4, self.vbo_color, 3),
                ):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                    GL.glEnableVertexAttribArray(loc)
                    GL.glVertexAttribPointer(loc, comps, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
                setattr(self, attr_vao_name, vao)

            if wire_vertices is not None and len(wire_vertices) > 0:
                self.wire_vertex_count = int(len(wire_vertices))
                self.vbo_wire = self._upload_vbo(wire_vertices)
                self.vao_wire = int(GL.glGenVertexArrays(1))
                GL.glBindVertexArray(self.vao_wire)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_wire)
                GL.glEnableVertexAttribArray(0)
                GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)

            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self.uploaded = True
            return True
        except Exception as e:
            print(f"[GPUMeshBuffers Upload Warning]: {e}")
            self.dispose()
            return False

    def snapshot_prev_positions(self) -> bool:
        """Copies current vbo_pos into vbo_prev_pos on GPU for per-vertex velocity calculation."""
        if not self.uploaded or not self.vbo_pos or not self.vbo_prev_pos or self.vertex_count <= 0:
            return False
        try:
            nbytes = int(self.vertex_count) * 3 * 4
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, self.vbo_pos)
            GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, self.vbo_prev_pos)
            GL.glCopyBufferSubData(GL.GL_COPY_READ_BUFFER, GL.GL_COPY_WRITE_BUFFER, 0, 0, nbytes)
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, 0)
            GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, 0)
            return True
        except Exception:
            return False

    def update_positions_normals(
        self,
        vertices: np.ndarray,
        smooth_normals: Optional[np.ndarray] = None,
        flat_normals: Optional[np.ndarray] = None,
        wire_vertices: Optional[np.ndarray] = None,
        tangents: Optional[np.ndarray] = None,
        tangent_signs: Optional[np.ndarray] = None,
    ) -> bool:
        """Updates vertex positions/normals/wire/tangent VBOs in-place via glBufferSubData without reallocating VAOs."""
        if not self.uploaded or vertices is None or len(vertices) != self.vertex_count:
            return False
        try:
            self.snapshot_prev_positions()
            def _subdata(vbo: int, data: Optional[np.ndarray], expected_len: int):
                if vbo and data is not None and len(data) == expected_len:
                    arr = np.ascontiguousarray(data, dtype=np.float32)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                    GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, arr.nbytes, arr)

            _subdata(self.vbo_pos, vertices, self.vertex_count)
            _subdata(self.vbo_smooth_norm, smooth_normals, self.vertex_count)
            _subdata(self.vbo_flat_norm, flat_normals, self.vertex_count)
            if self.vbo_tangent and tangents is not None and len(tangents) == self.vertex_count:
                tan_arr = np.asarray(tangents, dtype=np.float32)
                signs_arr = (
                    np.asarray(tangent_signs, dtype=np.float32).reshape(-1, 1)
                    if tangent_signs is not None and len(tangent_signs) == len(tan_arr)
                    else np.ones((len(tan_arr), 1), dtype=np.float32)
                )
                tan4 = np.ascontiguousarray(np.hstack([tan_arr, signs_arr]), dtype=np.float32)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_tangent)
                GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, tan4.nbytes, tan4)
            if wire_vertices is not None and self.vbo_wire and len(wire_vertices) == self.wire_vertex_count:
                _subdata(self.vbo_wire, wire_vertices, self.wire_vertex_count)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            return True
        except Exception:
            return False

    def dispose(self):
        try:
            vaos = [v for v in (self.vao_smooth, self.vao_flat, self.vao_wire) if v]
            if vaos:
                GL.glDeleteVertexArrays(len(vaos), vaos)
            vbos = [
                v for v in (
                    self.vbo_pos,
                    self.vbo_prev_pos,
                    self.vbo_smooth_norm,
                    self.vbo_flat_norm,
                    self.vbo_uv,
                    self.vbo_tangent,
                    self.vbo_color,
                    self.vbo_wire,
                )
                if v
            ]
            if vbos:
                GL.glDeleteBuffers(len(vbos), vbos)
        except Exception:
            pass
        self.vao_smooth = 0
        self.vao_flat = 0
        self.vao_wire = 0
        self.vbo_pos = 0
        self.vbo_prev_pos = 0
        self.vbo_smooth_norm = 0
        self.vbo_flat_norm = 0
        self.vbo_uv = 0
        self.vbo_tangent = 0
        self.vbo_color = 0
        self.vbo_wire = 0
        self.uploaded = False


@dataclass
class RenderPrimBatch:
    prim_path: str
    transform_matrix: np.ndarray
    world_bbox_min: Gf.Vec3d
    world_bbox_max: Gf.Vec3d
    local_bbox_min: Gf.Vec3d
    local_bbox_max: Gf.Vec3d
    vertices: np.ndarray         # N x 3 (triangulated for shaded PBR)
    smooth_normals: np.ndarray   # N x 3
    flat_normals: np.ndarray     # N x 3
    uvs: np.ndarray              # N x 2
    tangents: np.ndarray         # N x 3
    colors: np.ndarray           # N x 3
    wire_vertices: np.ndarray    # M x 3 (perimeter line segments only - NO diagonals!)
    base_color: Tuple[float, float, float]
    roughness: float
    metallic: float
    diffuse_tex_id: Optional[int] = None
    normal_tex_id: Optional[int] = None
    roughness_tex_id: Optional[int] = None
    metallic_tex_id: Optional[int] = None
    diffuse_tex_path: Optional[str] = None
    normal_tex_path: Optional[str] = None
    roughness_tex_path: Optional[str] = None
    metallic_tex_path: Optional[str] = None
    vertex_count: int = 0
    face_count: int = 0
    purpose: str = "default"
    diffuse_is_srgb: bool = True
    diffuse_colorspace: int = 0
    normal_matrix: Optional[np.ndarray] = None
    gpu_buffers: Optional[GPUMeshBuffers] = None
    geom_key: Optional[str] = None
    double_sided: bool = False
    is_cw: bool = False
    _model_f32: Optional[np.ndarray] = None
    _norm_f32: Optional[np.ndarray] = None
    instancer_path: Optional[str] = None
    prototype_path: Optional[str] = None
    skel_path: Optional[str] = None
    _tri_idx: Optional[np.ndarray] = None
    _wire_idx: Optional[np.ndarray] = None
    alpha_cutout: bool = False
    normal_scale: float = 1.0
    base_remap: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    base_gamma: float = 1.0
    rough_remap: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    rough_gamma: float = 1.0
    rough_gamma_encode: bool = False
    rough_is_srgb: bool = False
    opacity_tex_path: Optional[str] = None
    opacity: float = 1.0
    ior: float = 1.5
    transmission: float = 0.0
    transmission_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    transmission_depth: float = 0.0
    thin_walled: bool = False
    subsurface: float = 0.0
    subsurface_color: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    subsurface_radius: Tuple[float, float, float] = (1.0, 0.35, 0.2)
    subsurface_anisotropy: float = 0.0
    coat_weight: float = 0.0
    coat_roughness: float = 0.1
    coat_ior: float = 1.5
    coat_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    specular_weight: float = 1.0
    specular_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    emission_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    emission_weight: float = 0.0
    emission_tex_path: Optional[str] = None
    flip_tangent_u: bool = False
    flip_tangent_v: bool = False
    uv_translate: Tuple[float, float] = (0.0, 0.0)
    uv_rotate: float = 0.0
    uv_scale: Tuple[float, float] = (1.0, 1.0)
    enable_orm_texture: bool = False
    orm_tex_path: Optional[str] = None
    udim_tiles: Optional[Dict[str, Dict[int, str]]] = None
    material_ir: Optional[Any] = None
    tangent_signs: Optional[np.ndarray] = None
    _deform_topo_steps: Optional[Any] = None
    _deform_is_lh: bool = False
    _deform_has_disp: bool = False
    _gpu_deform_dirty_cpu: bool = False
    instance_matrices: Optional[np.ndarray] = None
    instance_prim_paths: Optional[List[str]] = None
    uvs1: Optional[np.ndarray] = None
    proto_key: Optional[str] = None
    lod_applied: bool = False

    @property
    def instance_count(self) -> int:
        if self.instance_matrices is not None:
            return int(len(self.instance_matrices))
        return 1

    @property
    def prim_purpose(self) -> str:
        return self.purpose


class ProceduralMeshGenerator:
    """Generates triangulated arrays + quad perimeter wire lines for USD intrinsic geometry."""

    @staticmethod
    def make_cube(size: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        h = float(size) * 0.5
        faces = [
            ([[-h, -h,  h], [ h, -h,  h], [ h,  h,  h], [-h,  h,  h]], [ 0,  0,  1]),
            ([[ h, -h, -h], [-h, -h, -h], [-h,  h, -h], [ h,  h, -h]], [ 0,  0, -1]),
            ([[ h, -h,  h], [ h, -h, -h], [ h,  h, -h], [ h,  h,  h]], [ 1,  0,  0]),
            ([[-h, -h, -h], [-h, -h,  h], [-h,  h,  h], [-h,  h, -h]], [-1,  0,  0]),
            ([[-h,  h,  h], [ h,  h,  h], [ h,  h, -h], [-h,  h, -h]], [ 0,  1,  0]),
            ([[-h, -h, -h], [ h, -h, -h], [ h, -h,  h], [-h, -h,  h]], [ 0, -1,  0]),
        ]
        verts, norms, uvs, tangents = [], [], [], []
        wire_lines = []
        for (v0, v1, v2, v3), n in faces:
            # Shaded triangles
            verts.extend([v0, v1, v2, v0, v2, v3])
            norms.extend([n] * 6)
            uvs.extend([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]])
            tan = [1.0, 0.0, 0.0] if abs(n[1]) > 0.8 else [0.0, 1.0, 0.0]
            tangents.extend([tan] * 6)
            # Pure Quad wire perimeter lines (4 edges, NO diagonal!)
            wire_lines.extend([v0, v1, v1, v2, v2, v3, v3, v0])

        return (
            np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(uvs, dtype=np.float32),
            np.array(tangents, dtype=np.float32),
            np.array(wire_lines, dtype=np.float32),
            8, 6,
        )

    @staticmethod
    def make_sphere(radius: float = 1.0, rings: int = 16, sectors: int = 24) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        r = float(radius)
        verts, norms, uvs, tangents = [], [], [], []
        wire_lines = []
        for i in range(rings):
            t1, t2 = i * math.pi / rings, (i + 1) * math.pi / rings
            for j in range(sectors):
                p1, p2 = j * 2.0 * math.pi / sectors, (j + 1) * 2.0 * math.pi / sectors

                def pt(th, ph):
                    nx, ny, nz = math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)
                    return [nx * r, ny * r, nz * r], [nx, ny, nz], [ph / (2.0 * math.pi), th / math.pi]

                v1, n1, uv1 = pt(t1, p1)
                v2, n2, uv2 = pt(t2, p1)
                v3, n3, uv3 = pt(t2, p2)
                v4, n4, uv4 = pt(t1, p2)

                # CCW outward-facing winding matching outward normals
                verts.extend([v1, v3, v2, v1, v4, v3])
                norms.extend([n1, n3, n2, n1, n4, n3])
                uvs.extend([uv1, uv3, uv2, uv1, uv4, uv3])
                t_vec = [-math.sin(p1), 0.0, math.cos(p1)]
                tangents.extend([t_vec] * 6)

                # Quad wire perimeter (4 edges, NO diagonal!)
                wire_lines.extend([v1, v2, v2, v3, v3, v4, v4, v1])

        return (
            np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(uvs, dtype=np.float32),
            np.array(tangents, dtype=np.float32),
            np.array(wire_lines, dtype=np.float32),
            (rings + 1) * sectors, rings * sectors,
        )

    @staticmethod
    def make_cylinder_or_cone(
        r_bot: float = 1.0, r_top: float = 1.0, height: float = 2.0, axis: str = "Z", sectors: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        hh = float(height) * 0.5
        verts, norms, uvs, tangents = [], [], [], []
        wire_lines = []
        for j in range(sectors):
            p1, p2 = j * 2.0 * math.pi / sectors, (j + 1) * 2.0 * math.pi / sectors
            c1, s1, c2, s2 = math.cos(p1), math.sin(p1), math.cos(p2), math.sin(p2)
            b1, b2 = [c1 * r_bot, s1 * r_bot, -hh], [c2 * r_bot, s2 * r_bot, -hh]
            t2, t1 = [c2 * r_top, s2 * r_top, hh], [c1 * r_top, s1 * r_top, hh]
            n1, n2 = [c1, s1, 0.0], [c2, s2, 0.0]

            verts.extend([b1, b2, t2, b1, t2, t1])
            norms.extend([n1, n2, n2, n1, n2, n1])
            uvs.extend([[j / sectors, 0.0], [(j + 1) / sectors, 0.0], [(j + 1) / sectors, 1.0],
                        [j / sectors, 0.0], [(j + 1) / sectors, 1.0], [j / sectors, 1.0]])
            tangents.extend([[-s1, c1, 0.0]] * 6)

            # Quad side wireframe
            wire_lines.extend([b1, b2, b2, t2, t2, t1, t1, b1])

            if r_bot > 1e-5:
                bot_center = [0.0, 0.0, -hh]
                verts.extend([bot_center, b2, b1])
                norms.extend([[0.0, 0.0, -1.0]] * 3)
                uvs.extend([[0.5, 0.5], [0.5 + c2 * 0.5, 0.5 + s2 * 0.5], [0.5 + c1 * 0.5, 0.5 + s1 * 0.5]])
                tangents.extend([[1.0, 0.0, 0.0]] * 3)
                wire_lines.extend([b1, b2])
            if r_top > 1e-5:
                top_center = [0.0, 0.0, hh]
                verts.extend([top_center, t1, t2])
                norms.extend([[0.0, 0.0, 1.0]] * 3)
                uvs.extend([[0.5, 0.5], [0.5 + c1 * 0.5, 0.5 + s1 * 0.5], [0.5 + c2 * 0.5, 0.5 + s2 * 0.5]])
                tangents.extend([[1.0, 0.0, 0.0]] * 3)
                wire_lines.extend([t1, t2])

        v_arr = np.array(verts, dtype=np.float32)
        n_arr = np.array(norms, dtype=np.float32)
        t_arr = np.array(tangents, dtype=np.float32)
        w_arr = np.array(wire_lines, dtype=np.float32)
        if axis == "Y":
            v_arr = np.column_stack([v_arr[:, 0], v_arr[:, 2], -v_arr[:, 1]]).astype(np.float32)
            n_arr = np.column_stack([n_arr[:, 0], n_arr[:, 2], -n_arr[:, 1]]).astype(np.float32)
            t_arr = np.column_stack([t_arr[:, 0], t_arr[:, 2], -t_arr[:, 1]]).astype(np.float32)
            w_arr = np.column_stack([w_arr[:, 0], w_arr[:, 2], -w_arr[:, 1]]).astype(np.float32)
        elif axis == "X":
            v_arr = np.column_stack([v_arr[:, 2], v_arr[:, 1], -v_arr[:, 0]]).astype(np.float32)
            n_arr = np.column_stack([n_arr[:, 2], n_arr[:, 1], -n_arr[:, 0]]).astype(np.float32)
            t_arr = np.column_stack([t_arr[:, 2], t_arr[:, 1], -t_arr[:, 0]]).astype(np.float32)
            w_arr = np.column_stack([w_arr[:, 2], w_arr[:, 1], -w_arr[:, 0]]).astype(np.float32)

        return v_arr, n_arr, np.array(uvs, dtype=np.float32), t_arr, w_arr, sectors * 2 + 2, sectors * 2

    @staticmethod
    def make_capsule(
        radius: float = 0.5, height: float = 2.0, axis: str = "Z", rings: int = 8, sectors: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Generates a procedural capsule (cylinder + 2 hemispherical caps) along the given axis."""
        r = float(radius)
        hh = float(height) * 0.5
        verts, norms, uvs, tangents = [], [], [], []
        wire_lines = []

        # 1. Cylinder body side quads
        for j in range(sectors):
            p1, p2 = j * 2.0 * math.pi / sectors, (j + 1) * 2.0 * math.pi / sectors
            c1, s1, c2, s2 = math.cos(p1), math.sin(p1), math.cos(p2), math.sin(p2)
            b1, b2 = [c1 * r, s1 * r, -hh], [c2 * r, s2 * r, -hh]
            t2, t1 = [c2 * r, s2 * r, hh], [c1 * r, s1 * r, hh]
            n1, n2 = [c1, s1, 0.0], [c2, s2, 0.0]

            verts.extend([b1, b2, t2, b1, t2, t1])
            norms.extend([n1, n2, n2, n1, n2, n1])
            uvs.extend([[j / sectors, 0.25], [(j + 1) / sectors, 0.25], [(j + 1) / sectors, 0.75],
                        [j / sectors, 0.25], [(j + 1) / sectors, 0.75], [j / sectors, 0.75]])
            tangents.extend([[-s1, c1, 0.0]] * 6)
            wire_lines.extend([b1, b2, b2, t2, t2, t1, t1, b1])

        # 2. Top Hemisphere (from z=hh upwards)
        for i in range(rings):
            t1 = (i / rings) * (math.pi * 0.5)
            t2 = ((i + 1) / rings) * (math.pi * 0.5)
            sin_t1, cos_t1 = math.sin(t1), math.cos(t1)
            sin_t2, cos_t2 = math.sin(t2), math.cos(t2)

            for j in range(sectors):
                p1 = j * 2.0 * math.pi / sectors
                p2 = (j + 1) * 2.0 * math.pi / sectors
                c1, s1 = math.cos(p1), math.sin(p1)
                c2, s2 = math.cos(p2), math.sin(p2)

                # Normals on unit sphere
                nr0 = [cos_t1 * c1, cos_t1 * s1, sin_t1]
                nr1 = [cos_t1 * c2, cos_t1 * s2, sin_t1]
                nr2 = [cos_t2 * c2, cos_t2 * s2, sin_t2]
                nr3 = [cos_t2 * c1, cos_t2 * s1, sin_t2]

                # Displaced by top cylinder center (0, 0, hh)
                v0 = [nr0[0] * r, nr0[1] * r, hh + nr0[2] * r]
                v1 = [nr1[0] * r, nr1[1] * r, hh + nr1[2] * r]
                v2 = [nr2[0] * r, nr2[1] * r, hh + nr2[2] * r]
                v3 = [nr3[0] * r, nr3[1] * r, hh + nr3[2] * r]

                verts.extend([v0, v1, v2, v0, v2, v3])
                norms.extend([nr0, nr1, nr2, nr0, nr2, nr3])
                uvs.extend([[j / sectors, 0.75 + 0.25 * (i / rings)],
                            [(j + 1) / sectors, 0.75 + 0.25 * (i / rings)],
                            [(j + 1) / sectors, 0.75 + 0.25 * ((i + 1) / rings)],
                            [j / sectors, 0.75 + 0.25 * (i / rings)],
                            [(j + 1) / sectors, 0.75 + 0.25 * ((i + 1) / rings)],
                            [j / sectors, 0.75 + 0.25 * ((i + 1) / rings)]])
                tangents.extend([[-s1, c1, 0.0]] * 6)
                wire_lines.extend([v0, v1, v1, v2, v2, v3, v3, v0])

        # 3. Bottom Hemisphere (from z=-hh downwards)
        for i in range(rings):
            t1 = (i / rings) * (math.pi * 0.5)
            t2 = ((i + 1) / rings) * (math.pi * 0.5)
            sin_t1, cos_t1 = math.sin(t1), math.cos(t1)
            sin_t2, cos_t2 = math.sin(t2), math.cos(t2)

            for j in range(sectors):
                p1 = j * 2.0 * math.pi / sectors
                p2 = (j + 1) * 2.0 * math.pi / sectors
                c1, s1 = math.cos(p1), math.sin(p1)
                c2, s2 = math.cos(p2), math.sin(p2)

                nr0 = [cos_t1 * c1, cos_t1 * s1, -sin_t1]
                nr1 = [cos_t1 * c2, cos_t1 * s2, -sin_t1]
                nr2 = [cos_t2 * c2, cos_t2 * s2, -sin_t2]
                nr3 = [cos_t2 * c1, cos_t2 * s1, -sin_t2]

                v0 = [nr0[0] * r, nr0[1] * r, -hh + nr0[2] * r]
                v1 = [nr1[0] * r, nr1[1] * r, -hh + nr1[2] * r]
                v2 = [nr2[0] * r, nr2[1] * r, -hh + nr2[2] * r]
                v3 = [nr3[0] * r, nr3[1] * r, -hh + nr3[2] * r]

                # Winding order for downward normal
                verts.extend([v0, v2, v1, v0, v3, v2])
                norms.extend([nr0, nr2, nr1, nr0, nr3, nr2])
                uvs.extend([[j / sectors, 0.25 - 0.25 * (i / rings)],
                            [(j + 1) / sectors, 0.25 - 0.25 * ((i + 1) / rings)],
                            [(j + 1) / sectors, 0.25 - 0.25 * (i / rings)],
                            [j / sectors, 0.25 - 0.25 * (i / rings)],
                            [j / sectors, 0.25 - 0.25 * ((i + 1) / rings)],
                            [(j + 1) / sectors, 0.25 - 0.25 * ((i + 1) / rings)]])
                tangents.extend([[-s1, c1, 0.0]] * 6)
                wire_lines.extend([v0, v1, v1, v2, v2, v3, v3, v0])

        v_arr = np.array(verts, dtype=np.float32)
        n_arr = np.array(norms, dtype=np.float32)
        t_arr = np.array(tangents, dtype=np.float32)
        w_arr = np.array(wire_lines, dtype=np.float32)
        if axis == "Y":
            v_arr = np.column_stack([v_arr[:, 0], v_arr[:, 2], -v_arr[:, 1]]).astype(np.float32)
            n_arr = np.column_stack([n_arr[:, 0], n_arr[:, 2], -n_arr[:, 1]]).astype(np.float32)
            t_arr = np.column_stack([t_arr[:, 0], t_arr[:, 2], -t_arr[:, 1]]).astype(np.float32)
            w_arr = np.column_stack([w_arr[:, 0], w_arr[:, 2], -w_arr[:, 1]]).astype(np.float32)
        elif axis == "X":
            v_arr = np.column_stack([v_arr[:, 2], v_arr[:, 1], -v_arr[:, 0]]).astype(np.float32)
            n_arr = np.column_stack([n_arr[:, 2], n_arr[:, 1], -n_arr[:, 0]]).astype(np.float32)
            t_arr = np.column_stack([t_arr[:, 2], t_arr[:, 1], -t_arr[:, 0]]).astype(np.float32)
            w_arr = np.column_stack([w_arr[:, 2], w_arr[:, 1], -w_arr[:, 0]]).astype(np.float32)

        total_v = (rings * 2 + 2) * sectors
        total_f = (rings * 2 + 1) * sectors
        return v_arr, n_arr, np.array(uvs, dtype=np.float32), t_arr, w_arr, total_v, total_f
