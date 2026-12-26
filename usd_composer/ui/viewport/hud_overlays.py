"""Viewport 2D/3D HUD overlays: grid, grid labels, filmgate, and orientation tripod."""

from __future__ import annotations
import math
import numpy as np
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL import GL
from pxr import Gf
from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont

from usd_composer.ui.viewport.hud_theme import _GridTextTextureCache


class HudOverlayMixin:
    """Mixin providing 3D grid, axis labels, camera filmgate, and orientation tripod rendering."""

    def _ensure_grid_shaders(self) -> bool:
        if getattr(self, "_grid_gl_ready", False):
            return True
        try:
            from usd_composer.renderer.shaders.utility import GridLineShader, GridTextShader

            self._grid_line_shader = GridLineShader()
            self._grid_text_shader = GridTextShader()
            self._grid_line_shader.init_gl()
            self._grid_text_shader.init_gl()
            if not self._grid_line_shader.is_valid or not self._grid_text_shader.is_valid:
                self._cleanup_hud_gl()
                return False
            self._grid_vao = int(GL.glGenVertexArrays(1))
            self._grid_vbo_pos = int(GL.glGenBuffers(1))
            self._grid_vbo_col = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._grid_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo_pos)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo_col)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)

            self._grid_text_vao = int(GL.glGenVertexArrays(1))
            self._grid_text_vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._grid_text_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_text_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 20, None)
            GL.glEnableVertexAttribArray(1)
            import ctypes
            GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 20, ctypes.c_void_p(12))

            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._grid_gl_ready = True
            return True
        except Exception:
            try:
                GL.glBindVertexArray(0)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            except Exception:
                pass
            self._cleanup_hud_gl()
            return False

    def _cleanup_hud_gl(self):
        """Idempotently deletes 3D grid VAOs, VBOs, and grid shader programs."""
        vaos = []
        for vao_attr in ("_grid_vao", "_grid_text_vao"):
            v = int(getattr(self, vao_attr, 0) or 0)
            if v:
                vaos.append(v)
                setattr(self, vao_attr, 0)
        if vaos:
            try:
                GL.glDeleteVertexArrays(len(vaos), vaos)
            except Exception:
                pass
        vbos = []
        for vbo_attr in ("_grid_vbo_pos", "_grid_vbo_col", "_grid_text_vbo"):
            v = int(getattr(self, vbo_attr, 0) or 0)
            if v:
                vbos.append(v)
                setattr(self, vbo_attr, 0)
        if vbos:
            try:
                GL.glDeleteBuffers(len(vbos), vbos)
            except Exception:
                pass
        for sh_attr in ("_grid_line_shader", "_grid_text_shader"):
            sh = getattr(self, sh_attr, None)
            if sh is not None and hasattr(sh, "dispose_gl"):
                sh.dispose_gl()
            setattr(self, sh_attr, None)
        self._grid_gl_ready = False

    dispose_hud_gl = _cleanup_hud_gl

    def _draw_flat_grid_text(
        self,
        text: str,
        cx: float,
        cy: float,
        cz: float,
        char_h: float,
        plane: str = "xz",
        color_rgb: tuple[int, int, int] = (185, 190, 200),
        alpha: float = 1.0,
    ):
        """
        Draws flat textured text using DM Sans font directly on the 3D grid plane
        with Core 330 VAO + analytical horizon fog.
        """
        if alpha <= 0.01 or char_h <= 1e-4:
            return
        if not getattr(self, "_grid_gl_ready", False):
            return

        cache = _GridTextTextureCache.get_instance()
        tex_info = cache.get_texture(text, color_rgb)
        if not tex_info:
            return

        tex_id, tw, th = tex_info
        world_w = char_h * (float(tw) / float(th))
        hw = world_w * 0.5
        hh = char_h * 0.5

        if plane == "xz":
            p0 = (cx - hw, cy, cz - hh, 0.0, 0.0)
            p1 = (cx + hw, cy, cz - hh, 1.0, 0.0)
            p2 = (cx + hw, cy, cz + hh, 1.0, 1.0)
            p3 = (cx - hw, cy, cz + hh, 0.0, 1.0)
        elif plane == "xz_rot":
            p0 = (cx - hh, cy, cz - hw, 0.0, 0.0)
            p1 = (cx - hh, cy, cz + hw, 1.0, 0.0)
            p2 = (cx + hh, cy, cz + hw, 1.0, 1.0)
            p3 = (cx + hh, cy, cz - hw, 0.0, 1.0)
        elif plane == "xy":
            p0 = (cx - hw, cy + hh, cz, 0.0, 0.0)
            p1 = (cx + hw, cy + hh, cz, 1.0, 0.0)
            p2 = (cx + hw, cy - hh, cz, 1.0, 1.0)
            p3 = (cx - hw, cy - hh, cz, 0.0, 1.0)
        elif plane == "xy_rot":
            p0 = (cx + hh, cy - hw, cz, 0.0, 0.0)
            p1 = (cx + hh, cy + hw, cz, 1.0, 0.0)
            p2 = (cx - hh, cy + hw, cz, 1.0, 1.0)
            p3 = (cx - hh, cy - hw, cz, 0.0, 1.0)
        elif plane == "yz":
            p0 = (cx, cy + hh, cz - hw, 0.0, 0.0)
            p1 = (cx, cy + hh, cz + hw, 1.0, 0.0)
            p2 = (cx, cy - hh, cz + hw, 1.0, 1.0)
            p3 = (cx, cy - hh, cz - hw, 0.0, 1.0)
        else:  # yz_rot
            p0 = (cx, cy - hw, cz + hh, 0.0, 0.0)
            p1 = (cx, cy + hw, cz + hh, 1.0, 0.0)
            p2 = (cx, cy + hw, cz - hh, 1.0, 1.0)
            p3 = (cx, cy - hw, cz - hh, 0.0, 1.0)

        quad = np.array([p0, p1, p2, p0, p2, p3], dtype=np.float32)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
        GL.glUniform1f(self._grid_text_shader.loc_alpha, max(0.0, min(1.0, float(alpha))))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_text_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STREAM_DRAW)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

    @staticmethod
    def _compute_filmgate_geometry(w: float, h: float, ar: float, g_fit: str = "best"):
        """Returns (gate_x, gate_y, gate_w, gate_h, mask_rects) in top-left Qt coordinates."""
        ar = max(0.01, float(ar))
        vp_ar = max(0.01, float(w) / max(1.0, float(h)))
        gf = str(g_fit or "best").lower()
        fit_vertical = (gf == "vertical") or (gf == "best" and vp_ar > ar)
        if gf == "horizontal" and vp_ar > ar:
            gate_w = w
            gate_h = w / ar
            gate_x = 0.0
            gate_y = (h - gate_h) * 0.5
            mask_rects = []
        elif fit_vertical:
            gate_h = h
            gate_w = h * ar
            gate_x = (w - gate_w) * 0.5
            gate_y = 0.0
            mask_rects = [
                QRectF(0.0, 0.0, max(0.0, gate_x), h),
                QRectF(gate_x + gate_w, 0.0, max(0.0, w - (gate_x + gate_w)), h),
            ]
        else:
            gate_w = w
            gate_h = w / ar
            gate_x = 0.0
            gate_y = (h - gate_h) * 0.5
            mask_rects = [
                QRectF(0.0, 0.0, w, max(0.0, gate_y)),
                QRectF(0.0, gate_y + gate_h, w, max(0.0, h - (gate_y + gate_h))),
            ]
        return gate_x, gate_y, gate_w, gate_h, mask_rects

    def _draw_camera_filmgate(self, painter: QPainter):
        """
        Renders a filmgate crop mask (70% opacity letterbox / pillarbox) with 1px border
        when looking through an active USD camera or using Fix Resolution in Render mode,
        or a 1px filmgate frame on free perspective camera when enabled.
        """
        if not getattr(self, "show_camera_mask", True):
            return
        is_render_fixed = (
            getattr(self, "render_engine", "OpenGL") == "RTX"
            and getattr(getattr(self, "pathtracer", None), "render_resolution_mode", "viewport") == "fixed"
        )
        has_cam = bool(self.camera.active_camera_path)

        w = float(self.width())
        h = float(self.height())
        if w <= 1 or h <= 1:
            return

        if has_cam:
            ar = getattr(self.camera, "aspect_ratio", 16.0 / 9.0)
        elif is_render_fixed:
            pt = getattr(self, "pathtracer", None)
            fw = float(getattr(pt, "fixed_width", 1920) if pt else 1920)
            fh = max(1.0, float(getattr(pt, "fixed_height", 1080) if pt else 1080))
            ar = fw / fh
        else:
            ar = getattr(self.camera, "aspect_ratio", 16.0 / 9.0) or (16.0 / 9.0)
        if ar <= 0.01:
            ar = 16.0 / 9.0

        g_fit = str(getattr(self.camera, "gate_fit", "best") or "best").lower()
        gate_x, gate_y, gate_w, gate_h, mask_rects = self._compute_filmgate_geometry(w, h, ar, g_fit)

        # 1. Draw 70% dark mask outside filmgate when in USD camera or fixed render resolution
        if has_cam or is_render_fixed:
            mask_color = QColor(0, 0, 0, 180)
            painter.setBrush(QBrush(mask_color))
            painter.setPen(Qt.NoPen)
            for r in mask_rects:
                painter.drawRect(r)

        # 2. Draw 1px crisp white border around active filmgate
        gate_rect = QRectF(gate_x, gate_y, gate_w, gate_h)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(220, 220, 230, 200), 1.0, Qt.SolidLine))
        painter.drawRect(gate_rect)

        # 3. Optional Safe Frames (Action Safe 90% and Title Safe 80%) & Center Crosshair
        if getattr(self, "show_safe_frames", False):
            # 90% Action Safe
            as_w = gate_w * 0.90
            as_h = gate_h * 0.90
            as_x = gate_x + (gate_w - as_w) * 0.5
            as_y = gate_y + (gate_h - as_h) * 0.5
            painter.setPen(QPen(QColor(160, 170, 190, 130), 1.0, Qt.DashLine))
            painter.drawRect(QRectF(as_x, as_y, as_w, as_h))

            # 80% Title Safe
            ts_w = gate_w * 0.80
            ts_h = gate_h * 0.80
            ts_x = gate_x + (gate_w - ts_w) * 0.5
            ts_y = gate_y + (gate_h - ts_h) * 0.5
            painter.setPen(QPen(QColor(130, 140, 160, 110), 1.0, Qt.DashLine))
            painter.drawRect(QRectF(ts_x, ts_y, ts_w, ts_h))

            # Center Crosshair
            cc_x = gate_x + gate_w * 0.5
            cc_y = gate_y + gate_h * 0.5
            ch_sz = 8.0
            painter.setPen(QPen(QColor(200, 200, 210, 140), 1.0, Qt.SolidLine))
            painter.drawLine(QPointF(cc_x - ch_sz, cc_y), QPointF(cc_x + ch_sz, cc_y))
            painter.drawLine(QPointF(cc_x, cc_y - ch_sz), QPointF(cc_x, cc_y + ch_sz))

    def _draw_grid(self, view_mat: Gf.Matrix4d, proj_mat: Gf.Matrix4d):
        """Draws optimized ground and orthographic grid planes with Core 330 VAO/VBO, analytical horizon fog, and integer labels."""
        if not getattr(self, "show_grid", True):
            return
        if not self._ensure_grid_shaders():
            return

        v_name = (self.camera.active_view_name or "Perspective").lower()
        is_ortho = self.camera.is_orthographic or v_name in ("top", "front", "right", "side")

        def compute_grid_transition(target_val: float):
            if target_val <= 1.0:
                return 1, 1, 1.0
            k = max(1, int(math.ceil(math.log(target_val, 5))))
            high_tier = 5 ** k
            low_tier = 5 ** (k - 1)
            t_start = low_tier * 1.8
            if target_val <= t_start:
                sub_fade = 1.0
            else:
                progress = (target_val - t_start) / (high_tier - t_start)
                progress = max(0.0, min(1.0, progress))
                sub_fade = 1.0 - progress * progress * (3.0 - 2.0 * progress)
            return high_tier, low_tier, sub_fade

        view_f32 = np.ascontiguousarray(view_mat, dtype=np.float32).ravel()
        proj_f32 = np.ascontiguousarray(proj_mat, dtype=np.float32).ravel()
        fog_color = (0.14, 0.14, 0.14)

        def _upload_and_draw_lines(grid_key, pos_chunks, col_chunks, use_fog: int, fog_start: float, fog_end: float):
            if getattr(self, "_grid_cache_key", None) != grid_key:
                if pos_chunks:
                    grid_pos = np.ascontiguousarray(np.vstack(pos_chunks), dtype=np.float32)
                    grid_col = np.ascontiguousarray(np.vstack(col_chunks), dtype=np.float32)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo_pos)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, grid_pos.nbytes, grid_pos, GL.GL_DYNAMIC_DRAW)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo_col)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, grid_col.nbytes, grid_col, GL.GL_DYNAMIC_DRAW)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                    self._grid_vert_count = int(len(grid_pos))
                else:
                    self._grid_vert_count = 0
                self._grid_cache_key = grid_key

            if getattr(self, "_grid_vert_count", 0) > 0:
                lsh = self._grid_line_shader
                GL.glUseProgram(lsh.program)
                GL.glUniformMatrix4fv(lsh.loc_view, 1, GL.GL_FALSE, view_f32)
                GL.glUniformMatrix4fv(lsh.loc_proj, 1, GL.GL_FALSE, proj_f32)
                GL.glUniform1i(lsh.loc_use_fog, int(use_fog))
                GL.glUniform1f(lsh.loc_fog_start, float(fog_start))
                GL.glUniform1f(lsh.loc_fog_end, float(fog_end))
                GL.glUniform3f(lsh.loc_fog_color, *fog_color)
                GL.glBindVertexArray(self._grid_vao)
                GL.glDrawArrays(GL.GL_LINES, 0, self._grid_vert_count)
                GL.glBindVertexArray(0)

        def _begin_text_pass(use_fog: int, fog_start: float, fog_end: float):
            tsh = self._grid_text_shader
            GL.glUseProgram(tsh.program)
            GL.glUniformMatrix4fv(tsh.loc_view, 1, GL.GL_FALSE, view_f32)
            GL.glUniformMatrix4fv(tsh.loc_proj, 1, GL.GL_FALSE, proj_f32)
            GL.glUniform1i(tsh.loc_tex, 0)
            GL.glUniform1i(tsh.loc_use_fog, int(use_fog))
            GL.glUniform1f(tsh.loc_fog_start, float(fog_start))
            GL.glUniform1f(tsh.loc_fog_end, float(fog_end))
            GL.glUniform3f(tsh.loc_fog_color, *fog_color)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glBindVertexArray(self._grid_text_vao)

        def _end_text_pass():
            GL.glDepthMask(GL.GL_TRUE)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glUseProgram(0)

        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glLineWidth(1.0)

            if not is_ortho:
                eye = self.camera.get_eye_position()
                eye_y = abs(float(eye[1]))
                cam_dir = (self.camera.target - eye)
                cam_len = float(cam_dir.GetLength())
                cam_fwd = cam_dir / max(cam_len, 1e-6)
                sin_pitch = abs(float(cam_fwd[1]))
                ground_dist = (eye_y / max(0.04, sin_pitch)) if eye_y > 0.02 else 1.0
                cam_dist = max(float(self.camera.distance), 0.2)
                d_ref = max(0.5, min(cam_dist, ground_dist) if eye_y < cam_dist else ground_dist)

                fl = float(getattr(self.camera, "focal_length", 50.0))
                zoom_factor = max(0.05, fl / 50.0)
                target_val = (d_ref * 0.22) / zoom_factor
                high_tier, low_tier, sub_fade = compute_grid_transition(target_val)

                fog_end = max(50.0, d_ref * 4.5)
                fog_start = fog_end * 0.35

                grid_rad = int(math.ceil(fog_end * 1.05))
                center_x = int(round(eye[0]))
                center_z = int(round(eye[2]))
                min_x, max_x = center_x - grid_rad, center_x + grid_rad
                min_z, max_z = center_z - grid_rad, center_z + grid_rad
                step = low_tier if sub_fade > 0.0 else high_tier

                c_min_r = 0.14 + (0.22 - 0.14) * sub_fade
                c_min_g = 0.14 + (0.22 - 0.14) * sub_fade
                c_min_b = 0.14 + (0.23 - 0.14) * sub_fade

                start_x = int(math.floor(min_x / float(step))) * step
                end_x = int(math.ceil(max_x / float(step))) * step
                start_z = int(math.floor(min_z / float(step))) * step
                end_z = int(math.ceil(max_z / float(step))) * step

                subdiv = max(float(step), float(grid_rad) / 28.0)
                z_samples = np.arange(start_z, end_z + subdiv, subdiv, dtype=np.float32)
                if z_samples[-1] < end_z:
                    z_samples = np.append(z_samples, float(end_z))
                x_samples = np.arange(start_x, end_x + subdiv, subdiv, dtype=np.float32)
                if x_samples[-1] < end_x:
                    x_samples = np.append(x_samples, float(end_x))

                grid_key = ("persp", step, high_tier, start_x, end_x, start_z, end_z, len(z_samples), len(x_samples), round(sub_fade, 3))
                pos_chunks, col_chunks = [], []
                if getattr(self, "_grid_cache_key", None) != grid_key:
                    z_pairs = np.empty((max(0, len(z_samples) - 1) * 2,), dtype=np.float32)
                    if len(z_samples) > 1:
                        z_pairs[0::2] = z_samples[:-1]
                        z_pairs[1::2] = z_samples[1:]
                        nz = len(z_pairs)
                        for x in range(start_x, end_x + step, step):
                            col = (0.28, 0.38, 0.65) if x == 0 else ((0.26, 0.27, 0.30) if x % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pts = np.zeros((nz, 3), dtype=np.float32)
                            pts[:, 0] = float(x)
                            pts[:, 2] = z_pairs
                            cols = np.empty((nz, 3), dtype=np.float32)
                            cols[:] = col
                            pos_chunks.append(pts)
                            col_chunks.append(cols)

                    x_pairs = np.empty((max(0, len(x_samples) - 1) * 2,), dtype=np.float32)
                    if len(x_samples) > 1:
                        x_pairs[0::2] = x_samples[:-1]
                        x_pairs[1::2] = x_samples[1:]
                        nx = len(x_pairs)
                        for z in range(start_z, end_z + step, step):
                            col = (0.55, 0.26, 0.26) if z == 0 else ((0.26, 0.27, 0.30) if z % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pts = np.zeros((nx, 3), dtype=np.float32)
                            pts[:, 0] = x_pairs
                            pts[:, 2] = float(z)
                            cols = np.empty((nx, 3), dtype=np.float32)
                            cols[:] = col
                            pos_chunks.append(pts)
                            col_chunks.append(cols)

                _upload_and_draw_lines(grid_key, pos_chunks, col_chunks, 1, fog_start, fog_end)

                y_plane = 0.002
                char_scale = max(d_ref / 6.0, 0.4) / zoom_factor
                char_h = 0.27 * char_scale
                axis_offset = 0.24 * char_scale
                max_label_dist = min(int(fog_end), max(high_tier * 8, int(d_ref * 2.0)))

                _begin_text_pass(1, fog_start, fog_end)
                if min_x <= 0 <= max_x and min_z <= 0 <= max_z:
                    self._draw_flat_grid_text("0", -axis_offset * 0.6, y_plane, axis_offset * 0.4, char_h, "xz", (220, 105, 105), alpha=1.0)
                    self._draw_flat_grid_text("0", axis_offset * 0.6, y_plane, -axis_offset * 0.4, char_h, "xz", (115, 145, 230), alpha=1.0)
                for x in range(start_x, end_x + step, step):
                    if x == 0 or abs(x) > max_label_dist:
                        continue
                    is_major = (x % high_tier == 0)
                    this_h = char_h if is_major else char_h * sub_fade
                    this_a = 1.0 if is_major else sub_fade
                    if this_a > 0.02:
                        self._draw_flat_grid_text(str(int(x)), float(x), y_plane, axis_offset, this_h, "xz", (185, 190, 200), alpha=this_a)
                for z in range(start_z, end_z + step, step):
                    if z == 0 or abs(z) > max_label_dist:
                        continue
                    is_major = (z % high_tier == 0)
                    this_h = char_h if is_major else char_h * sub_fade
                    this_a = 1.0 if is_major else sub_fade
                    if this_a > 0.02:
                        self._draw_flat_grid_text(str(int(z)), axis_offset, y_plane, float(z), this_h, "xz", (185, 190, 200), alpha=this_a)
                _end_text_pass()

            else:
                aspect = max(float(self.width()), 1.0) / max(float(self.height()), 1.0)
                tan_fov = math.tan(math.radians(max(1.0, self.camera.fov) * 0.5))
                half_h = max(0.5, float(self.camera.distance) * tan_fov)
                half_w = half_h * aspect
                screen_h = max(self.height(), 1)
                world_per_pixel = (2.0 * half_h) / float(screen_h)

                min_major_units = 85.0 * world_per_pixel
                high_tier, low_tier, sub_fade = compute_grid_transition(min_major_units)
                step = low_tier if sub_fade > 0.0 else high_tier

                c_min_r = 0.14 + (0.22 - 0.14) * sub_fade
                c_min_g = 0.14 + (0.22 - 0.14) * sub_fade
                c_min_b = 0.14 + (0.23 - 0.14) * sub_fade

                char_h = 18.0 * world_per_pixel
                axis_offset = 18.0 * world_per_pixel

                if v_name == "front":
                    min_u = int(math.floor((self.camera.target[0] - half_w * 1.05) / float(step))) * step
                    max_u = int(math.ceil((self.camera.target[0] + half_w * 1.05) / float(step))) * step
                    min_v = int(math.floor((self.camera.target[1] - half_h * 1.05) / float(step))) * step
                    max_v = int(math.ceil((self.camera.target[1] + half_h * 1.05) / float(step))) * step
                    grid_key = ("front", step, high_tier, min_u, max_u, min_v, max_v, round(sub_fade, 3))
                    pos_chunks, col_chunks = [], []
                    if getattr(self, "_grid_cache_key", None) != grid_key:
                        for u in range(min_u, max_u + step, step):
                            col = (0.30, 0.58, 0.30) if u == 0 else ((0.26, 0.27, 0.30) if u % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[float(u), float(min_v), 0.0], [float(u), float(max_v), 0.0]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                        for v in range(min_v, max_v + step, step):
                            col = (0.55, 0.26, 0.26) if v == 0 else ((0.26, 0.27, 0.30) if v % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[float(min_u), float(v), 0.0], [float(max_u), float(v), 0.0]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                    _upload_and_draw_lines(grid_key, pos_chunks, col_chunks, 0, 0.0, 1.0)

                    z_plane = 0.002
                    _begin_text_pass(0, 0.0, 1.0)
                    if min_u <= 0 <= max_u and min_v <= 0 <= max_v:
                        self._draw_flat_grid_text("0", -axis_offset * 0.6, -axis_offset * 0.4, z_plane, char_h, "xy", (220, 105, 105), alpha=1.0)
                        self._draw_flat_grid_text("0", axis_offset * 0.6, axis_offset * 0.4, z_plane, char_h, "xy", (110, 210, 120), alpha=1.0)
                    for u in range(min_u, max_u + step, step):
                        if u == 0:
                            continue
                        is_major = (u % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(u)), float(u), -axis_offset, z_plane, char_h if is_major else char_h * sub_fade, "xy", (185, 190, 200), alpha=this_a)
                    for v in range(min_v, max_v + step, step):
                        if v == 0:
                            continue
                        is_major = (v % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(v)), axis_offset, float(v), z_plane, char_h if is_major else char_h * sub_fade, "xy_rot", (185, 190, 200), alpha=this_a)
                    _end_text_pass()

                elif v_name in ("right", "side"):
                    min_u = int(math.floor((self.camera.target[2] - half_w * 1.05) / float(step))) * step
                    max_u = int(math.ceil((self.camera.target[2] + half_w * 1.05) / float(step))) * step
                    min_v = int(math.floor((self.camera.target[1] - half_h * 1.05) / float(step))) * step
                    max_v = int(math.ceil((self.camera.target[1] + half_h * 1.05) / float(step))) * step
                    grid_key = ("right", step, high_tier, min_u, max_u, min_v, max_v, round(sub_fade, 3))
                    pos_chunks, col_chunks = [], []
                    if getattr(self, "_grid_cache_key", None) != grid_key:
                        for u in range(min_u, max_u + step, step):
                            col = (0.30, 0.58, 0.30) if u == 0 else ((0.26, 0.27, 0.30) if u % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[0.0, float(min_v), float(u)], [0.0, float(max_v), float(u)]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                        for v in range(min_v, max_v + step, step):
                            col = (0.28, 0.38, 0.65) if v == 0 else ((0.26, 0.27, 0.30) if v % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[0.0, float(v), float(min_u)], [0.0, float(v), float(max_u)]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                    _upload_and_draw_lines(grid_key, pos_chunks, col_chunks, 0, 0.0, 1.0)

                    x_plane = 0.002
                    _begin_text_pass(0, 0.0, 1.0)
                    if min_u <= 0 <= max_u and min_v <= 0 <= max_v:
                        self._draw_flat_grid_text("0", x_plane, -axis_offset * 0.4, -axis_offset * 0.6, char_h, "yz", (115, 145, 230), alpha=1.0)
                        self._draw_flat_grid_text("0", x_plane, axis_offset * 0.4, axis_offset * 0.6, char_h, "yz", (110, 210, 120), alpha=1.0)
                    for u in range(min_u, max_u + step, step):
                        if u == 0:
                            continue
                        is_major = (u % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(u)), x_plane, -axis_offset, float(u), char_h if is_major else char_h * sub_fade, "yz", (185, 190, 200), alpha=this_a)
                    for v in range(min_v, max_v + step, step):
                        if v == 0:
                            continue
                        is_major = (v % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(v)), x_plane, float(v), axis_offset, char_h if is_major else char_h * sub_fade, "yz_rot", (185, 190, 200), alpha=this_a)
                    _end_text_pass()

                else:
                    min_u = int(math.floor((self.camera.target[0] - half_w * 1.05) / float(step))) * step
                    max_u = int(math.ceil((self.camera.target[0] + half_w * 1.05) / float(step))) * step
                    min_v = int(math.floor((self.camera.target[2] - half_h * 1.05) / float(step))) * step
                    max_v = int(math.ceil((self.camera.target[2] + half_h * 1.05) / float(step))) * step
                    grid_key = ("top", step, high_tier, min_u, max_u, min_v, max_v, round(sub_fade, 3))
                    pos_chunks, col_chunks = [], []
                    if getattr(self, "_grid_cache_key", None) != grid_key:
                        for u in range(min_u, max_u + step, step):
                            col = (0.28, 0.38, 0.65) if u == 0 else ((0.26, 0.27, 0.30) if u % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[float(u), 0.0, float(min_v)], [float(u), 0.0, float(max_v)]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                        for v in range(min_v, max_v + step, step):
                            col = (0.55, 0.26, 0.26) if v == 0 else ((0.26, 0.27, 0.30) if v % high_tier == 0 else (c_min_r, c_min_g, c_min_b))
                            pos_chunks.append(np.array([[float(min_u), 0.0, float(v)], [float(max_u), 0.0, float(v)]], dtype=np.float32))
                            col_chunks.append(np.array([col, col], dtype=np.float32))
                    _upload_and_draw_lines(grid_key, pos_chunks, col_chunks, 0, 0.0, 1.0)

                    y_plane = 0.002
                    _begin_text_pass(0, 0.0, 1.0)
                    if min_u <= 0 <= max_u and min_v <= 0 <= max_v:
                        self._draw_flat_grid_text("0", -axis_offset * 0.6, y_plane, axis_offset * 0.4, char_h, "xz", (220, 105, 105), alpha=1.0)
                        self._draw_flat_grid_text("0", axis_offset * 0.6, y_plane, -axis_offset * 0.4, char_h, "xz", (115, 145, 230), alpha=1.0)
                    for u in range(min_u, max_u + step, step):
                        if u == 0:
                            continue
                        is_major = (u % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(u)), float(u), y_plane, axis_offset, char_h if is_major else char_h * sub_fade, "xz", (185, 190, 200), alpha=this_a)
                    for v in range(min_v, max_v + step, step):
                        if v == 0:
                            continue
                        is_major = (v % high_tier == 0)
                        this_a = 1.0 if is_major else sub_fade
                        if this_a > 0.02:
                            self._draw_flat_grid_text(str(int(v)), axis_offset, y_plane, float(v), char_h if is_major else char_h * sub_fade, "xz_rot", (185, 190, 200), alpha=this_a)
                    _end_text_pass()

        except Exception:
            pass

    def _draw_orientation_tripod(self, painter: QPainter):
        """
        Draws a floating transparent 3D orientation axis tripod with X, Y, Z labels in the bottom-left corner.
        Follows true 3D camera projection from view matrix continuously and without gimbal flipping.
        """
        cx, cy = 46, self.height() - 46
        radius = 26.0

        # Exact camera space projection of world axes
        vm = self.camera.get_view_matrix()
        vx = vm.TransformDir(Gf.Vec3d.XAxis())
        vy = vm.TransformDir(Gf.Vec3d.YAxis())
        vz = vm.TransformDir(Gf.Vec3d.ZAxis())

        # In camera coordinates:
        # Camera X is screen right: dx = vx[0]
        # Camera Y is screen up, but QPainter Y increases downwards: dy = -vx[1]
        # Camera Z is depth along optical axis
        axes = [
            (vx[2], "X", vx[0], -vx[1], QColor(235, 75, 75, 230)),
            (vy[2], "Y", vy[0], -vy[1], QColor(75, 225, 75, 230)),
            (vz[2], "Z", vz[0], -vz[1], QColor(75, 140, 245, 230)),
        ]
        # Sort by depth ascending so farthest axis draws first, nearest axis draws on top
        axes.sort(key=lambda a: a[0])

        font = QFont("Segoe UI", 8, QFont.Bold)
        painter.setFont(font)

        for depth, name, dx, dy, col in axes:
            tip_x = cx + dx * radius
            tip_y = cy + dy * radius

            # Axis line
            painter.setPen(QPen(col, 2.2, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(int(cx), int(cy), int(tip_x), int(tip_y))

            # Tip end dot
            painter.setBrush(QBrush(col))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPoint(int(tip_x), int(tip_y)), 2, 2)

            # Continuous, non-popping label position centered along axis direction
            dist = math.hypot(dx, dy)
            if dist > 0.001:
                ux, uy = dx / dist, dy / dist
            else:
                ux, uy = 0.0, -1.0
            lbl_cx = tip_x + ux * 10.0
            lbl_cy = tip_y + uy * 10.0

            painter.setPen(col)
            label_rect = QRect(int(lbl_cx - 8), int(lbl_cy - 8), 16, 16)
            painter.drawText(label_rect, Qt.AlignCenter, name)
