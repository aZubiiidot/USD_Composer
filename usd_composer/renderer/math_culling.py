"""Math, frustum culling, and GLSL shader program compilation helpers."""

from __future__ import annotations
from typing import Optional, Dict
import numpy as np
from OpenGL import GL


def compute_normal_matrix(transform_matrix: np.ndarray) -> np.ndarray:
    """Computes the 3x3 inverse-transpose normal matrix from a 4x4 transform."""
    m_3x3 = np.asarray(transform_matrix[:3, :3], dtype=np.float32)
    try:
        return np.linalg.inv(m_3x3).T.astype(np.float32)
    except Exception:
        return np.eye(3, dtype=np.float32)


def extract_frustum_planes(view_mat: np.ndarray, proj_mat: np.ndarray) -> np.ndarray:
    """Extracts 6 normalized frustum planes (a, b, c, d) from row-major Gf view & projection matrices."""
    vp = np.asarray(view_mat, dtype=np.float64) @ np.asarray(proj_mat, dtype=np.float64)
    c0, c1, c2, c3 = vp[:, 0], vp[:, 1], vp[:, 2], vp[:, 3]
    planes = np.array([
        c3 + c0,  # Left
        c3 - c0,  # Right
        c3 + c1,  # Bottom
        c3 - c1,  # Top
        c3 + c2,  # Near
        c3 - c2,  # Far
    ], dtype=np.float64)
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return (planes / norms).astype(np.float32)


def is_aabb_in_frustum(planes: np.ndarray, bbox_min, bbox_max) -> bool:
    """Tests an axis-aligned bounding box against 6 frustum planes using the p-vertex test."""
    min_x, min_y, min_z = float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])
    max_x, max_y, max_z = float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])
    for i in range(6):
        a, b, c, d = float(planes[i, 0]), float(planes[i, 1]), float(planes[i, 2]), float(planes[i, 3])
        px = max_x if a >= 0.0 else min_x
        py = max_y if b >= 0.0 else min_y
        pz = max_z if c >= 0.0 else min_z
        if a * px + b * py + c * pz + d < 0.0:
            return False
    return True


def batch_frustum_cull(planes: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Vectorized p-vertex frustum culling for N AABBs -> boolean mask of shape (N,)."""
    if len(mins) == 0:
        return np.empty((0,), dtype=bool)
    visible = np.ones((len(mins),), dtype=bool)
    for i in range(6):
        a, b, c, d = planes[i, 0], planes[i, 1], planes[i, 2], planes[i, 3]
        px = maxs[:, 0] if a >= 0.0 else mins[:, 0]
        py = maxs[:, 1] if b >= 0.0 else mins[:, 1]
        pz = maxs[:, 2] if c >= 0.0 else mins[:, 2]
        visible &= (a * px + b * py + c * pz + d) >= 0.0
    return visible


def is_ortho_projection(proj_mat: np.ndarray) -> bool:
    """Returns True if row-major 4x4 projection matrix is orthographic."""
    p = np.asarray(proj_mat, dtype=np.float64)
    return abs(float(p[3, 3]) - 1.0) < 1e-4 and abs(float(p[2, 3])) < 1e-4


def batch_screen_size_cull(
    mins: np.ndarray,
    maxs: np.ndarray,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    viewport_height: int,
    min_px_radius: float = 2.5,
) -> np.ndarray:
    """Vectorized AABB projected pixel-radius test (supports Perspective and Ortho) -> boolean mask (N,)."""
    n = len(mins)
    if n == 0 or min_px_radius <= 0.0:
        return np.ones((n,), dtype=bool)
    centers = 0.5 * (mins + maxs)
    ext = 0.5 * (maxs - mins)
    radii = np.linalg.norm(ext, axis=1)
    p = np.asarray(proj_mat, dtype=np.float64)
    proj_y = abs(float(p[1, 1]))
    scale_px = proj_y * (0.5 * float(max(1, int(viewport_height))))
    if is_ortho_projection(p):
        return (radii * scale_px) >= float(min_px_radius)
    v = np.asarray(view_mat, dtype=np.float64)
    view_z = (
        centers[:, 0] * float(v[0, 2])
        + centers[:, 1] * float(v[1, 2])
        + centers[:, 2] * float(v[2, 2])
        + float(v[3, 2])
    )
    view_depth = -view_z
    # Keep objects whose bounding sphere crosses/contains the camera eye plane
    near_keep = view_depth <= radii
    safe_depth = np.maximum(view_depth, 1e-4)
    px_radii = (radii * scale_px) / safe_depth
    return near_keep | (px_radii >= float(min_px_radius))


def batch_ray_aabb_cull(
    ray_orig: np.ndarray,
    ray_dir: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
) -> np.ndarray:
    """Vectorized slab Ray-AABB test over N bounding boxes -> 1D array of hit indices."""
    if mins is None or maxs is None or len(mins) == 0:
        return np.empty((0,), dtype=np.int32)
    ro = np.asarray(ray_orig, dtype=np.float32)
    rd = np.asarray(ray_dir, dtype=np.float32)
    safe_rd = np.where(np.abs(rd) < 1e-8, np.where(rd >= 0.0, 1e-8, -1e-8), rd)
    inv_d = 1.0 / safe_rd
    t1 = (mins - ro) * inv_d
    t2 = (maxs - ro) * inv_d
    tmin = np.maximum(
        np.maximum(np.minimum(t1[:, 0], t2[:, 0]), np.minimum(t1[:, 1], t2[:, 1])),
        np.minimum(t1[:, 2], t2[:, 2]),
    )
    tmax = np.minimum(
        np.minimum(np.maximum(t1[:, 0], t2[:, 0]), np.maximum(t1[:, 1], t2[:, 1])),
        np.maximum(t1[:, 2], t2[:, 2]),
    )
    return np.flatnonzero(tmax >= np.maximum(tmin, 0.0)).astype(np.int32)


def unproject_pixel_to_ray(
    pixel_x: int,
    pixel_y: int,
    width: int,
    height: int,
    view_mat,
    proj_mat,
):
    """Unprojects a viewport pixel (x, y from top-left) into (ray_orig, ray_dir) float32 arrays."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    ndc_x = (2.0 * (float(pixel_x) + 0.5) / w) - 1.0
    ndc_y = 1.0 - (2.0 * (float(pixel_y) + 0.5) / h)
    vp = np.asarray(view_mat, dtype=np.float64) @ np.asarray(proj_mat, dtype=np.float64)
    try:
        inv_vp = np.linalg.inv(vp)
    except Exception:
        return None, None
    p_near = np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64) @ inv_vp
    p_far = np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64) @ inv_vp
    if abs(p_near[3]) > 1e-12:
        p_near = p_near[:3] / p_near[3]
    else:
        p_near = p_near[:3]
    if abs(p_far[3]) > 1e-12:
        p_far = p_far[:3] / p_far[3]
    else:
        p_far = p_far[:3]
    d = p_far - p_near
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        return None, None
    return p_near.astype(np.float32), (d / norm).astype(np.float32)


class GLShaderProgramMixin:
    """Provides idempotent OpenGL shader program disposal for shader wrapper classes."""

    def dispose_gl(self):
        prog = getattr(self, "program", None)
        if prog:
            try:
                GL.glDeleteProgram(int(prog))
            except Exception:
                pass
        self.program = None
        self.is_valid = False
        if hasattr(self, "_tried"):
            self._tried = False


def _compile_shader_program(
    vs_src: str,
    fs_src: str,
    attrib_bindings: Dict[int, str],
    label: str,
    gs_src: Optional[str] = None,
) -> Optional[int]:
    """Compiles and links a GLSL shader program with deterministic attribute bindings."""
    vs = None
    gs = None
    fs = None
    prog = None
    linked = False
    try:
        vs = GL.glCreateShader(GL.GL_VERTEX_SHADER)
        GL.glShaderSource(vs, vs_src)
        GL.glCompileShader(vs)
        if not GL.glGetShaderiv(vs, GL.GL_COMPILE_STATUS):
            print(f"[{label} VS Error]: {GL.glGetShaderInfoLog(vs)}")
            return None

        if gs_src is not None:
            gs = GL.glCreateShader(GL.GL_GEOMETRY_SHADER)
            GL.glShaderSource(gs, gs_src)
            GL.glCompileShader(gs)
            if not GL.glGetShaderiv(gs, GL.GL_COMPILE_STATUS):
                print(f"[{label} GS Error]: {GL.glGetShaderInfoLog(gs)}")
                return None

        fs = GL.glCreateShader(GL.GL_FRAGMENT_SHADER)
        GL.glShaderSource(fs, fs_src)
        GL.glCompileShader(fs)
        if not GL.glGetShaderiv(fs, GL.GL_COMPILE_STATUS):
            print(f"[{label} FS Error]: {GL.glGetShaderInfoLog(fs)}")
            return None

        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, vs)
        if gs is not None:
            GL.glAttachShader(prog, gs)
        GL.glAttachShader(prog, fs)
        for loc, name in attrib_bindings.items():
            GL.glBindAttribLocation(prog, loc, name)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            print(f"[{label} Link Error]: {GL.glGetProgramInfoLog(prog)}")
            return None
        linked = True
        return prog
    except Exception as e:
        print(f"[{label} Exception]: {e}")
        return None
    finally:
        for sh in (vs, gs, fs):
            if sh:
                try:
                    GL.glDeleteShader(int(sh))
                except Exception:
                    pass
        if not linked and prog:
            try:
                GL.glDeleteProgram(int(prog))
            except Exception:
                pass
