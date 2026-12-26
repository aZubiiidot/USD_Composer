"""
3D Transform Gizmo (Translate, Rotate, Scale) for USD Composer Viewport.
Supports World and Local coordinate systems with interactive screen-space ray manipulation.
"""

from enum import Enum
import math
from typing import Optional, Tuple
import numpy as np
from OpenGL import GL
from pxr import Gf


class GizmoMode(Enum):
    SELECT = 0
    TRANSLATE = 1
    SCALE = 2
    ROTATE = 3


class CoordSpace(Enum):
    WORLD = 0
    LOCAL = 1


class TransformGizmo:
    """Renders and manipulates a 3D translation/rotation/scale gizmo in the OpenGL viewport."""

    def __init__(self):
        self.mode: GizmoMode = GizmoMode.TRANSLATE
        self.coord_space: CoordSpace = CoordSpace.WORLD

        # Selection state
        self.active_axis: Optional[str] = None
        self.hover_axis: Optional[str] = None
        self.is_dragging: bool = False

        # Transform tracking
        self.world_matrix: np.ndarray = np.eye(4, dtype=np.float32)
        self.world_position: Gf.Vec3d = Gf.Vec3d(0, 0, 0)

        # Snapping state
        self.snap_enabled: bool = False
        self.snap_translate: float = 0.25
        self.snap_rotate: float = 15.0
        self.snap_scale: float = 0.25

    def set_transform(self, mat: np.ndarray, pivot_world_pos: Optional[Gf.Vec3d] = None):
        """Sets the current 4x4 world transformation matrix of the target object."""
        self.world_matrix = np.array(mat, dtype=np.float32)
        if pivot_world_pos is not None:
            self.world_position = Gf.Vec3d(pivot_world_pos)
        else:
            self.world_position = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))

    def compute_screen_scale(self, camera_eye: Gf.Vec3d) -> float:
        """Keeps gizmo size visually constant on screen regardless of distance."""
        dist = (self.world_position - camera_eye).GetLength()
        return max(float(dist) * 0.075, 0.1)

    def _ensure_gl_resources(self) -> bool:
        if getattr(self, "_gl_ready", False):
            return True
        try:
            from usd_composer.renderer.shaders.utility import ThickLineShader, GizmoFlatShader

            self._line_shader = ThickLineShader()
            self._flat_shader = GizmoFlatShader()
            self._line_shader.init_gl()
            self._flat_shader.init_gl()
            if not self._line_shader.is_valid or not self._flat_shader.is_valid:
                self.dispose_gl()
                return False
            self._vao = int(GL.glGenVertexArrays(1))
            self._vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._gl_ready = True
            return True
        except Exception:
            self.dispose_gl()
            return False

    def dispose_gl(self):
        """Idempotently deletes gizmo VAO/VBO and shader programs."""
        for bind_fn, target in ((GL.glBindVertexArray, None), (GL.glBindBuffer, GL.GL_ARRAY_BUFFER)):
            try:
                bind_fn(0) if target is None else bind_fn(target, 0)
            except Exception:
                pass
        vao = int(getattr(self, "_vao", 0) or 0)
        if vao:
            try:
                GL.glDeleteVertexArrays(1, [vao])
            except Exception:
                pass
            self._vao = 0
        vbo = int(getattr(self, "_vbo", 0) or 0)
        if vbo:
            try:
                GL.glDeleteBuffers(1, [vbo])
            except Exception:
                pass
            self._vbo = 0
        for sh_attr in ("_line_shader", "_flat_shader"):
            sh = getattr(self, sh_attr, None)
            if sh is not None and hasattr(sh, "dispose_gl"):
                sh.dispose_gl()
            setattr(self, sh_attr, None)
        self._gl_ready = False

    cleanup_gl = dispose_gl

    def _draw_lines(self, verts: np.ndarray, color: Tuple[float, float, float], line_width: float):
        if len(verts) == 0:
            return
        arr = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        GL.glUseProgram(self._line_shader.program)
        GL.glUniformMatrix4fv(self._line_shader.loc_model, 1, GL.GL_FALSE, self._cur_model)
        GL.glUniformMatrix4fv(self._line_shader.loc_view, 1, GL.GL_FALSE, self._cur_view)
        GL.glUniformMatrix4fv(self._line_shader.loc_proj, 1, GL.GL_FALSE, self._cur_proj)
        GL.glUniform1i(self._line_shader.loc_use_instancing, 0)
        GL.glUniform1f(self._line_shader.loc_depth_bias, 0.0)
        GL.glUniform2f(self._line_shader.loc_viewport_size, float(self._cur_vp[0]), float(self._cur_vp[1]))
        GL.glUniform1f(self._line_shader.loc_line_width, float(line_width))
        GL.glUniform4f(self._line_shader.loc_color, float(color[0]), float(color[1]), float(color[2]), 1.0)
        GL.glBindVertexArray(self._vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STREAM_DRAW)
        GL.glDrawArrays(GL.GL_LINES, 0, len(arr))

    def _draw_tris(self, verts: np.ndarray, color: Tuple[float, float, float, float]):
        if len(verts) == 0:
            return
        arr = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        GL.glUseProgram(self._flat_shader.program)
        GL.glUniformMatrix4fv(self._flat_shader.loc_mvp, 1, GL.GL_FALSE, self._cur_mvp)
        GL.glUniform4f(self._flat_shader.loc_color, float(color[0]), float(color[1]), float(color[2]), float(color[3]))
        GL.glBindVertexArray(self._vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STREAM_DRAW)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(arr))

    def render(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        camera_eye: Gf.Vec3d,
        viewport_size: Optional[Tuple[int, int]] = None,
    ):
        """Renders the 3D Gizmo in the Core 4.5 OpenGL viewport using VAO + GLSL shaders."""
        if self.mode == GizmoMode.SELECT:
            return
        if not self._ensure_gl_resources():
            return

        if viewport_size is None:
            vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
            vp_w, vp_h = max(1, int(vp[2])), max(1, int(vp[3]))
        else:
            vp_w, vp_h = max(1, int(viewport_size[0])), max(1, int(viewport_size[1]))

        scale = self.compute_screen_scale(camera_eye)
        g_mat = np.eye(4, dtype=np.float32)
        if self.coord_space == CoordSpace.LOCAL:
            rot = self.world_matrix[:3, :3].copy()
            for row in range(3):
                norm = np.linalg.norm(rot[row, :])
                if norm > 1e-6:
                    rot[row, :] /= norm
            g_mat[:3, :3] = rot * scale
        else:
            g_mat[0, 0] = scale
            g_mat[1, 1] = scale
            g_mat[2, 2] = scale
        g_mat[3, :3] = [float(self.world_position[0]), float(self.world_position[1]), float(self.world_position[2])]

        view_f32 = np.ascontiguousarray(view_mat, dtype=np.float32)
        proj_f32 = np.ascontiguousarray(proj_mat, dtype=np.float32)
        self._cur_model = np.ascontiguousarray(g_mat, dtype=np.float32).ravel()
        self._cur_view = view_f32.ravel()
        self._cur_proj = proj_f32.ravel()
        self._cur_mvp = np.ascontiguousarray(g_mat @ view_f32 @ proj_f32, dtype=np.float32).ravel()
        self._cur_vp = (vp_w, vp_h)

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)

        if self.mode == GizmoMode.TRANSLATE:
            self._render_translate_gizmo()
        elif self.mode == GizmoMode.ROTATE:
            self._render_rotate_gizmo()
        elif self.mode == GizmoMode.SCALE:
            self._render_scale_gizmo()

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_center_box(self, radius: float, color: Tuple[float, float, float]):
        r = radius
        tris = np.array([
            [-r, -r,  r], [ r, -r,  r], [ r,  r,  r], [-r, -r,  r], [ r,  r,  r], [-r,  r,  r],
            [ r, -r, -r], [-r, -r, -r], [-r,  r, -r], [ r, -r, -r], [-r,  r, -r], [ r,  r, -r],
            [-r,  r,  r], [ r,  r,  r], [ r,  r, -r], [-r,  r,  r], [ r,  r, -r], [-r,  r, -r],
            [-r, -r, -r], [ r, -r, -r], [ r, -r,  r], [-r, -r, -r], [ r, -r,  r], [-r, -r,  r],
            [ r, -r,  r], [ r, -r, -r], [ r,  r, -r], [ r, -r,  r], [ r,  r, -r], [ r,  r,  r],
            [-r, -r, -r], [-r, -r,  r], [-r,  r,  r], [-r, -r, -r], [-r,  r,  r], [-r,  r, -r],
        ], dtype=np.float32)
        self._draw_tris(tris, (color[0], color[1], color[2], 1.0))

    def _render_translate_gizmo(self):
        col_x = (1.0, 1.0, 0.2) if self.active_axis == "X" or self.hover_axis == "X" else (0.92, 0.22, 0.22)
        col_y = (1.0, 1.0, 0.2) if self.active_axis == "Y" or self.hover_axis == "Y" else (0.22, 0.88, 0.22)
        col_z = (1.0, 1.0, 0.2) if self.active_axis == "Z" or self.hover_axis == "Z" else (0.25, 0.50, 0.98)
        col_center = (1.0, 1.0, 0.2) if self.active_axis == "CENTER" or self.hover_axis == "CENTER" else (0.9, 0.9, 0.9)

        lw_x = 4.5 if (self.active_axis == "X" or self.hover_axis == "X") else 2.2
        self._draw_lines(np.array([[0, 0, 0], [1.0, 0, 0]], dtype=np.float32), col_x, lw_x)

        lw_y = 4.5 if (self.active_axis == "Y" or self.hover_axis == "Y") else 2.2
        self._draw_lines(np.array([[0, 0, 0], [0, 1.0, 0]], dtype=np.float32), col_y, lw_y)

        lw_z = 4.5 if (self.active_axis == "Z" or self.hover_axis == "Z") else 2.2
        self._draw_lines(np.array([[0, 0, 0], [0, 0, 1.0]], dtype=np.float32), col_z, lw_z)

        self._draw_arrow_tip((1.0, 0, 0), "X", col_x, lw_x)
        self._draw_arrow_tip((0, 1.0, 0), "Y", col_y, lw_y)
        self._draw_arrow_tip((0, 0, 1.0), "Z", col_z, lw_z)

        c_rad = 0.055 if (self.active_axis == "CENTER" or self.hover_axis == "CENTER") else 0.038
        self._draw_center_box(c_rad, col_center)

        s_min, s_max = 0.14, 0.38
        col_xy = (1.0, 1.0, 0.2) if self.active_axis == "XY" or self.hover_axis == "XY" else (0.25, 0.50, 0.98)
        col_xz = (1.0, 1.0, 0.2) if self.active_axis == "XZ" or self.hover_axis == "XZ" else (0.22, 0.88, 0.22)
        col_yz = (1.0, 1.0, 0.2) if self.active_axis == "YZ" or self.hover_axis == "YZ" else (0.92, 0.22, 0.22)

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        for name, col, p0, p1, p2, p3 in (
            ("XY", col_xy, [s_min, s_min, 0], [s_max, s_min, 0], [s_max, s_max, 0], [s_min, s_max, 0]),
            ("XZ", col_xz, [s_min, 0, s_min], [s_max, 0, s_min], [s_max, 0, s_max], [s_min, 0, s_max]),
            ("YZ", col_yz, [0, s_min, s_min], [0, s_max, s_min], [0, s_max, s_max], [0, s_min, s_max]),
        ):
            is_hi = (self.active_axis == name or self.hover_axis == name)
            alpha = 0.45 if is_hi else 0.2
            self._draw_tris(np.array([p0, p1, p2, p0, p2, p3], dtype=np.float32), (col[0], col[1], col[2], alpha))
            self._draw_lines(np.array([p0, p1, p1, p2, p2, p3, p3, p0], dtype=np.float32), col, 3.0 if is_hi else 1.5)

        GL.glDisable(GL.GL_BLEND)

    def _render_rotate_gizmo(self):
        col_x = (1.0, 1.0, 0.2) if self.active_axis == "X" or self.hover_axis == "X" else (0.92, 0.22, 0.22)
        col_y = (1.0, 1.0, 0.2) if self.active_axis == "Y" or self.hover_axis == "Y" else (0.22, 0.88, 0.22)
        col_z = (1.0, 1.0, 0.2) if self.active_axis == "Z" or self.hover_axis == "Z" else (0.25, 0.50, 0.98)
        col_center = (1.0, 1.0, 0.2) if self.active_axis == "CENTER" or self.hover_axis == "CENTER" else (0.8, 0.8, 0.8)

        lw_x = 4.2 if (self.active_axis == "X" or self.hover_axis == "X") else 2.0
        self._draw_circle_ring("X", col_x, lw=lw_x)

        lw_y = 4.2 if (self.active_axis == "Y" or self.hover_axis == "Y") else 2.0
        self._draw_circle_ring("Y", col_y, lw=lw_y)

        lw_z = 4.2 if (self.active_axis == "Z" or self.hover_axis == "Z") else 2.0
        self._draw_circle_ring("Z", col_z, lw=lw_z)

        c_rad = 0.048 if (self.active_axis == "CENTER" or self.hover_axis == "CENTER") else 0.032
        self._draw_center_box(c_rad, col_center)

    def _render_scale_gizmo(self):
        col_x = (1.0, 1.0, 0.2) if self.active_axis == "X" or self.hover_axis == "X" else (0.92, 0.22, 0.22)
        col_y = (1.0, 1.0, 0.2) if self.active_axis == "Y" or self.hover_axis == "Y" else (0.22, 0.88, 0.22)
        col_z = (1.0, 1.0, 0.2) if self.active_axis == "Z" or self.hover_axis == "Z" else (0.25, 0.50, 0.98)

        self._draw_lines(np.array([[0, 0, 0], [1.0, 0, 0]], dtype=np.float32), col_x, 2.2)
        self._draw_lines(np.array([[0, 0, 0], [0, 1.0, 0]], dtype=np.float32), col_y, 2.2)
        self._draw_lines(np.array([[0, 0, 0], [0, 0, 1.0]], dtype=np.float32), col_z, 2.2)

        self._draw_cube_tip((1.0, 0, 0), 0.08, col_x)
        self._draw_cube_tip((0, 1.0, 0), 0.08, col_y)
        self._draw_cube_tip((0, 0, 1.0), 0.08, col_z)

        col_uni = (1.0, 1.0, 0.2) if self.active_axis == "UNIFORM" or self.hover_axis == "UNIFORM" else (0.8, 0.8, 0.8)
        self._draw_cube_tip((0, 0, 0), 0.08, col_uni)

    def _draw_arrow_tip(self, tip: Tuple[float, float, float], axis: str, color: Tuple[float, float, float], lw: float = 2.2):
        x, y, z = tip
        sz = 0.12
        if axis == "X":
            segs = [
                [x, y, z], [x - sz, y + sz * 0.4, z],
                [x, y, z], [x - sz, y - sz * 0.4, z],
                [x, y, z], [x - sz, y, z + sz * 0.4],
                [x, y, z], [x - sz, y, z - sz * 0.4],
            ]
        elif axis == "Y":
            segs = [
                [x, y, z], [x + sz * 0.4, y - sz, z],
                [x, y, z], [x - sz * 0.4, y - sz, z],
                [x, y, z], [x, y - sz, z + sz * 0.4],
                [x, y, z], [x, y - sz, z - sz * 0.4],
            ]
        else:
            segs = [
                [x, y, z], [x + sz * 0.4, y, z - sz],
                [x, y, z], [x - sz * 0.4, y, z - sz],
                [x, y, z], [x, y + sz * 0.4, z - sz],
                [x, y, z], [x, y - sz * 0.4, z - sz],
            ]
        self._draw_lines(np.array(segs, dtype=np.float32), color, lw)

    def _draw_cube_tip(self, center: Tuple[float, float, float], size: float, color: Tuple[float, float, float]):
        cx, cy, cz = center
        h = size * 0.5
        segs = [
            [cx - h, cy - h, cz - h], [cx + h, cy - h, cz - h],
            [cx + h, cy - h, cz - h], [cx + h, cy + h, cz - h],
            [cx + h, cy + h, cz - h], [cx - h, cy + h, cz - h],
            [cx - h, cy + h, cz - h], [cx - h, cy - h, cz - h],
            [cx - h, cy - h, cz + h], [cx + h, cy - h, cz + h],
            [cx + h, cy - h, cz + h], [cx + h, cy + h, cz + h],
            [cx + h, cy + h, cz + h], [cx - h, cy + h, cz + h],
            [cx - h, cy + h, cz + h], [cx - h, cy - h, cz + h],
            [cx - h, cy - h, cz - h], [cx - h, cy - h, cz + h],
            [cx + h, cy - h, cz - h], [cx + h, cy - h, cz + h],
            [cx + h, cy + h, cz - h], [cx + h, cy + h, cz + h],
            [cx - h, cy + h, cz - h], [cx - h, cy + h, cz + h],
        ]
        self._draw_lines(np.array(segs, dtype=np.float32), color, 2.0)

    def _draw_circle_ring(self, axis: str, color: Tuple[float, float, float], radius: float = 1.0, segments: int = 48, lw: float = 2.0):
        pts = []
        for i in range(segments):
            th = 2.0 * math.pi * float(i) / segments
            c = math.cos(th) * radius
            s = math.sin(th) * radius
            if axis == "X":
                pts.append([0.0, c, s])
            elif axis == "Y":
                pts.append([c, 0.0, s])
            else:
                pts.append([c, s, 0.0])
        segs = []
        for i in range(segments):
            segs.append(pts[i])
            segs.append(pts[(i + 1) % segments])
        self._draw_lines(np.array(segs, dtype=np.float32), color, lw)

    def test_hit(self, ray_origin: Gf.Vec3d, ray_dir: Gf.Vec3d, camera_eye: Gf.Vec3d) -> Optional[str]:
        """Tests ray intersection against gizmo axes and returns the hit axis name."""
        if self.mode == GizmoMode.SELECT:
            return None

        scale = self.compute_screen_scale(camera_eye)
        pos = self.world_position

        # Check distance from ray to Gizmo axes
        axes = [
            ("X", Gf.Vec3d(1, 0, 0)),
            ("Y", Gf.Vec3d(0, 1, 0)),
            ("Z", Gf.Vec3d(0, 0, 1)),
        ]
        if self.coord_space == CoordSpace.LOCAL:
            # Transform axis vectors by local rotation (rows of row-major world_matrix)
            rot = self.world_matrix[:3, :3]
            axes = [
                ("X", Gf.Vec3d(float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])).GetNormalized()),
                ("Y", Gf.Vec3d(float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])).GetNormalized()),
                ("Z", Gf.Vec3d(float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])).GetNormalized()),
            ]

        # Uniform / center pivot handle test
        dist_to_center = Gf.Cross(ray_dir, pos - ray_origin).GetLength()
        if self.mode == GizmoMode.SCALE:
            if dist_to_center < scale * 0.25:
                return "UNIFORM"
        elif self.mode in (GizmoMode.TRANSLATE, GizmoMode.ROTATE):
            if dist_to_center < scale * 0.24:
                return "CENTER"

        # Planar handle hit testing for Translate mode (XY, XZ, YZ quads)
        if self.mode == GizmoMode.TRANSLATE:
            plane_defs = [
                ("XY", axes[2][1], axes[0][1], axes[1][1]),  # Normal Z, u=X, v=Y
                ("XZ", axes[1][1], axes[0][1], axes[2][1]),  # Normal Y, u=X, v=Z
                ("YZ", axes[0][1], axes[1][1], axes[2][1]),  # Normal X, u=Y, v=Z
            ]
            for pl_name, norm_vec, u_vec, v_vec in plane_defs:
                denom = Gf.Dot(ray_dir, norm_vec)
                if abs(denom) > 1e-4:
                    t = Gf.Dot(pos - ray_origin, norm_vec) / denom
                    if t > 0:
                        pt = ray_origin + ray_dir * t
                        offset = pt - pos
                        u_proj = Gf.Dot(offset, u_vec)
                        v_proj = Gf.Dot(offset, v_vec)
                        if 0.10 * scale <= u_proj <= 0.42 * scale and 0.10 * scale <= v_proj <= 0.42 * scale:
                            return pl_name

        # Dedicated hit testing for Rotate mode (circular rings / torus tracks)
        if self.mode == GizmoMode.ROTATE:
            best_axis = None
            min_err = float("inf")
            ring_radius = scale
            threshold = scale * 0.32

            for axis_name, axis_vec in axes:
                # 1. Plane intersection test
                denom = Gf.Dot(ray_dir, axis_vec)
                hit_err = float("inf")
                if abs(denom) > 1e-4:
                    t = Gf.Dot(pos - ray_origin, axis_vec) / denom
                    if t > 0:
                        pt = ray_origin + ray_dir * t
                        dist_to_center = (pt - pos).GetLength()
                        hit_err = abs(dist_to_center - ring_radius)

                # 2. Grazing angle fallback: distance from ray to 3D circle points
                ref = Gf.Vec3d(0, 1, 0) if abs(axis_vec[1]) < 0.9 else Gf.Vec3d(1, 0, 0)
                u_vec = Gf.Cross(axis_vec, ref).GetNormalized()
                v_vec = Gf.Cross(axis_vec, u_vec).GetNormalized()
                for step in range(48):
                    ang = 2.0 * math.pi * float(step) / 48.0
                    ring_pt = pos + (u_vec * math.cos(ang) + v_vec * math.sin(ang)) * ring_radius
                    w = ring_pt - ray_origin
                    proj = Gf.Dot(w, ray_dir)
                    if proj > 0:
                        closest_pt = ray_origin + ray_dir * proj
                        d = (closest_pt - ring_pt).GetLength()
                        if d < hit_err:
                            hit_err = d

                if hit_err < threshold and hit_err < min_err:
                    min_err = hit_err
                    best_axis = axis_name

            return best_axis

        best_axis = None
        min_dist = float("inf")

        for axis_name, axis_vec in axes:
            # Segment from pos to pos + axis_vec * scale
            p0 = pos
            p1 = pos + axis_vec * scale

            # Distance between ray and axis segment
            v = p1 - p0
            w0 = ray_origin - p0
            a = Gf.Dot(ray_dir, ray_dir)
            b = Gf.Dot(ray_dir, v)
            c = Gf.Dot(v, v)
            d = Gf.Dot(ray_dir, w0)
            e = Gf.Dot(v, w0)

            denom = a * c - b * b
            if abs(denom) > 1e-6:
                sc = (b * e - c * d) / denom
                tc = (a * e - b * d) / denom
                if sc > 0.0 and 0.0 <= tc <= 1.15:
                    closest_ray = ray_origin + ray_dir * sc
                    closest_seg = p0 + v * tc
                    dist = (closest_ray - closest_seg).GetLength()
                    threshold = scale * 0.28
                    if dist < threshold and dist < min_dist:
                        min_dist = dist
                        best_axis = axis_name

        return best_axis
