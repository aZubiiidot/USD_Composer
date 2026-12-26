"""Unified GPU ID-Buffer Picking & Marquee Box Selection (Meshes + Curve-Only Lights & BBoxes)."""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from OpenGL import GL
from pxr import Gf

_LOGGER = logging.getLogger(__name__)

from usd_composer.renderer.math_culling import (
    extract_frustum_planes,
    is_aabb_in_frustum,
    batch_ray_aabb_cull,
)


class GLPickingMixin:
    """Unified O(1) GPU FBO picking and marquee selection, with clean CPU ray fallback."""

    def _cleanup_picking_fbo_handles(self):
        if getattr(self, "_picking_fbo", 0):
            try:
                GL.glDeleteFramebuffers(1, [int(self._picking_fbo)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteFramebuffers picking cleanup failed: %s", _exc)
            self._picking_fbo = 0
        if getattr(self, "_picking_color_tex", 0):
            try:
                GL.glDeleteTextures([int(self._picking_color_tex)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures picking cleanup failed: %s", _exc)
            self._picking_color_tex = 0
        if getattr(self, "_picking_depth_rb", 0):
            try:
                GL.glDeleteRenderbuffers(1, [int(self._picking_depth_rb)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteRenderbuffers picking cleanup failed: %s", _exc)
            self._picking_depth_rb = 0
        self._picking_w = 0
        self._picking_h = 0

    def _ensure_picking_fbo(self, width: int, height: int) -> bool:
        w = max(1, int(width))
        h = max(1, int(height))
        if self._picking_fbo and self._picking_w == w and self._picking_h == h:
            return True
        self._cleanup_picking_fbo_handles()
        try:
            self._picking_fbo = int(GL.glGenFramebuffers(1))
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._picking_fbo)

            self._picking_color_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._picking_color_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._picking_color_tex, 0)

            self._picking_depth_rb = int(GL.glGenRenderbuffers(1))
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._picking_depth_rb)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self._picking_depth_rb)

            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, 0)
            if status != GL.GL_FRAMEBUFFER_COMPLETE:
                self._cleanup_picking_fbo_handles()
                return False
            self._picking_w = w
            self._picking_h = h
            return True
        except Exception as _exc:
            _LOGGER.warning("Picking FBO allocation failed (%dx%d): %s", w, h, _exc)
            for bind_fn, target in (
                (GL.glBindFramebuffer, GL.GL_FRAMEBUFFER),
                (GL.glBindTexture, GL.GL_TEXTURE_2D),
                (GL.glBindRenderbuffer, GL.GL_RENDERBUFFER),
            ):
                try:
                    bind_fn(target, 0)
                except Exception as _clean_exc:
                    _LOGGER.debug("Picking FBO bind cleanup failed: %s", _clean_exc)
            self._cleanup_picking_fbo_handles()
            return False

    def _draw_wire_lines_for_picking(self, verts: np.ndarray, model_arr: np.ndarray, pid: int):
        """Uploads a temporary or stream wire buffer with attribute 0 and draws GL_LINES via active picking shader."""
        if verts is None or len(verts) == 0:
            return
        v_f32 = np.ascontiguousarray(verts, dtype=np.float32)
        if not getattr(self, "_pick_wire_vao", 0):
            self._pick_wire_vao = int(GL.glGenVertexArrays(1))
            self._pick_wire_vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._pick_wire_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._pick_wire_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        else:
            GL.glBindVertexArray(self._pick_wire_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._pick_wire_vbo)

        GL.glBufferData(GL.GL_ARRAY_BUFFER, v_f32.nbytes, v_f32, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        sh = self.picking_thick_line_shader if getattr(self, "picking_thick_line_shader", None) and self.picking_thick_line_shader.is_valid else self.picking_shader
        GL.glUniform1i(sh.loc_use_instancing, 0)
        if getattr(sh, "loc_use_vertex_id", -1) != -1:
            GL.glUniform1i(sh.loc_use_vertex_id, 0)
        GL.glUniform1i(sh.loc_base_id, int(pid))
        GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, model_arr)
        GL.glDrawArrays(GL.GL_LINES, 0, len(v_f32))

    def _render_picking_buffer(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        viewport_width: int,
        viewport_height: int,
        draw_mode: Optional[str] = None,
        default_fbo: Optional[int] = None,
    ) -> Optional[Tuple[int, int, int, Any, List[str]]]:
        """Renders visible meshes and drawn light/bbox wire curves into _picking_fbo."""
        if not self.batches and not self.light_batches and not getattr(self, "draw_mode_wire_batches", []):
            return None
        w = max(1, int(viewport_width))
        h = max(1, int(viewport_height))
        eff_mode = draw_mode if draw_mode is not None else getattr(self, "_last_draw_mode", "Smooth Shaded")

        self.picking_shader.init_gl()
        if getattr(self, "picking_thick_line_shader", None) is not None:
            self.picking_thick_line_shader.init_gl()
        if not self.picking_shader.is_valid or not self._ensure_picking_fbo(w, h):
            return None

        prev_fbo = int(default_fbo) if default_fbo is not None else int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        prev_vp = GL.glGetIntegerv(GL.GL_VIEWPORT)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._picking_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)

        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()
        frustum_planes = extract_frustum_planes(view_mat, proj_mat)

        GL.glUseProgram(self.picking_shader.program)
        GL.glUniformMatrix4fv(self.picking_shader.loc_view, 1, GL.GL_FALSE, view_arr)
        GL.glUniformMatrix4fv(self.picking_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)
        if getattr(self.picking_shader, "loc_alpha_cutout", -1) != -1:
            GL.glUniform1i(self.picking_shader.loc_alpha_cutout, 0)
        if getattr(self.picking_shader, "loc_opacity_map", -1) != -1:
            GL.glUniform1i(self.picking_shader.loc_opacity_map, 0)
        if getattr(self.picking_shader, "loc_diffuse_map", -1) != -1:
            GL.glUniform1i(self.picking_shader.loc_diffuse_map, 1)

        id_to_path: List[str] = [""]
        visible_mesh_batches = []
        if self.batches:
            for b in self.batches:
                if b.purpose not in self.active_purposes or self._is_batch_locally_muted(b):
                    continue
                if not is_aabb_in_frustum(frustum_planes, b.world_bbox_min, b.world_bbox_max):
                    continue
                visible_mesh_batches.append(b)

        thick_sh = getattr(self, "picking_thick_line_shader", None)
        use_thick_line = bool(thick_sh is not None and thick_sh.is_valid)

        def _bind_thick_line_shader(line_w: float):
            if use_thick_line:
                GL.glUseProgram(thick_sh.program)
                GL.glUniformMatrix4fv(thick_sh.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(thick_sh.loc_proj, 1, GL.GL_FALSE, proj_arr)
                GL.glUniform2f(thick_sh.loc_viewport_size, float(w), float(h))
                GL.glUniform1f(thick_sh.loc_line_width, float(line_w))
                return thick_sh
            return self.picking_shader

        # 1. Meshes: solid faces (unless Bounding Box mode, where ONLY drawn bbox wires are pickable)
        if self.show_meshes and eff_mode != "Bounding Box" and visible_mesh_batches:
            is_wire_only = (eff_mode == "Wireframe")
            mesh_sh = _bind_thick_line_shader(5.0) if is_wire_only else self.picking_shader
            for batch in visible_mesh_batches:
                gpu_buf = self._ensure_batch_gpu_buffers(batch)
                if gpu_buf is None:
                    continue
                if not is_wire_only and getattr(self.picking_shader, "loc_alpha_cutout", -1) != -1:
                    is_cut = 1 if (getattr(batch, "alpha_cutout", False) or getattr(batch, "opacity_tex_path", None)) else 0
                    GL.glUniform1i(self.picking_shader.loc_alpha_cutout, is_cut)
                    GL.glUniform1f(self.picking_shader.loc_opacity, float(getattr(batch, "opacity", 1.0)))
                    if is_cut:
                        from usd_composer.renderer.textures import TextureManager
                        op_path = getattr(batch, "opacity_tex_path", None)
                        op_tid = TextureManager.get_texture(op_path) if op_path else None
                        GL.glUniform1i(self.picking_shader.loc_has_opacity_map, 1 if op_tid else 0)
                        if op_tid:
                            GL.glActiveTexture(GL.GL_TEXTURE0)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, op_tid)
                        diff_path = getattr(batch, "diffuse_tex_path", None)
                        diff_tid = TextureManager.get_texture(diff_path) if (diff_path and not op_tid) else None
                        GL.glUniform1i(self.picking_shader.loc_has_diffuse_map, 1 if diff_tid else 0)
                        if diff_tid:
                            GL.glActiveTexture(GL.GL_TEXTURE1)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, diff_tid)
                inst_mats = getattr(batch, "instance_matrices", None)
                if inst_mats is not None and len(inst_mats) > 0:
                    pid = len(id_to_path)
                    inst_paths = getattr(batch, "instance_prim_paths", None)
                    if inst_paths and len(inst_paths) == len(inst_mats):
                        id_to_path.extend(inst_paths)
                    else:
                        id_to_path.extend([batch.prim_path] * len(inst_mats))
                    GL.glUniform1i(mesh_sh.loc_use_instancing, 1)
                    GL.glUniform1i(mesh_sh.loc_base_id, pid)
                    if is_wire_only and gpu_buf.vao_wire and gpu_buf.wire_vertex_count > 0:
                        GL.glBindVertexArray(gpu_buf.vao_wire)
                        self._bind_instance_vbo(inst_mats)
                        GL.glDrawArraysInstanced(GL.GL_LINES, 0, gpu_buf.wire_vertex_count, len(inst_mats))
                        self._unbind_instance_attribs()
                    elif not is_wire_only and gpu_buf.vao_smooth and gpu_buf.vertex_count > 0:
                        GL.glBindVertexArray(gpu_buf.vao_smooth)
                        self._bind_instance_vbo(inst_mats)
                        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(inst_mats))
                        self._unbind_instance_attribs()
                    continue
                pid = len(id_to_path)
                id_to_path.append(batch.prim_path)
                GL.glUniform1i(mesh_sh.loc_use_instancing, 0)
                GL.glUniform1i(mesh_sh.loc_base_id, pid)
                m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).flatten()
                GL.glUniformMatrix4fv(mesh_sh.loc_model, 1, GL.GL_FALSE, m_f32)
                if is_wire_only and gpu_buf.vao_wire and gpu_buf.wire_vertex_count > 0:
                    GL.glBindVertexArray(gpu_buf.vao_wire)
                    GL.glDrawArrays(GL.GL_LINES, 0, gpu_buf.wire_vertex_count)
                elif not is_wire_only and gpu_buf.vao_smooth and gpu_buf.vertex_count > 0:
                    GL.glBindVertexArray(gpu_buf.vao_smooth)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)

        # 2. Visible Bounding Box wire curves (+-3px line tolerance via quad expansion)
        bboxes_visible = bool(getattr(self, "show_bboxes", False) or eff_mode == "Bounding Box")
        if self.show_meshes and bboxes_visible and visible_mesh_batches:
            ident_f32 = np.eye(4, dtype=np.float32).ravel()
            _bind_thick_line_shader(7.0)
            for b in visible_mesh_batches:
                mn = b.world_bbox_min
                mx = b.world_bbox_max
                x0, y0, z0 = float(mn[0]), float(mn[1]), float(mn[2])
                x1, y1, z1 = float(mx[0]), float(mx[1]), float(mx[2])
                if max(abs(x0), abs(y0), abs(z0), abs(x1), abs(y1), abs(z1)) > 1e15:
                    continue
                pid = len(id_to_path)
                id_to_path.append(b.prim_path)
                box_verts = np.array([
                    [x0, y0, z0], [x1, y0, z0], [x1, y0, z0], [x1, y0, z1],
                    [x1, y0, z1], [x0, y0, z1], [x0, y0, z1], [x0, y0, z0],
                    [x0, y1, z0], [x1, y1, z0], [x1, y1, z0], [x1, y1, z1],
                    [x1, y1, z1], [x0, y1, z1], [x0, y1, z1], [x0, y1, z0],
                    [x0, y0, z0], [x0, y1, z0], [x1, y0, z0], [x1, y1, z0],
                    [x1, y0, z1], [x1, y1, z1], [x0, y0, z1], [x0, y1, z1],
                ], dtype=np.float32)
                self._draw_wire_lines_for_picking(box_verts, ident_f32, pid)

        # 3. Visible Light, Camera & Skeleton wires (batched single VBO + frustum culling)
        if self.light_batches and (self.show_lights or self.show_skeletons):
            import ctypes
            sh_pick_line = _bind_thick_line_shader(7.0)
            active_lbs = []
            for lb in self.light_batches:
                if lb.light_type == "Skeleton":
                    if not self.show_skeletons or self._is_prim_locally_muted(lb.prim_path):
                        continue
                elif not self.show_lights or self._is_prim_locally_muted(lb.prim_path):
                    continue
                if getattr(self, "active_camera_path", None) == lb.prim_path:
                    continue
                if lb.wire_lines is None or len(lb.wire_lines) == 0:
                    continue
                pid = len(id_to_path)
                id_to_path.append(lb.prim_path)
                active_lbs.append((lb, pid))

            if active_lbs:
                pick_sig = (
                    int(getattr(self, "_scene_revision", 0)),
                    int(getattr(self, "_xform_revision", 0)),
                    bool(self.show_lights),
                    bool(self.show_skeletons),
                    getattr(self, "active_camera_path", None),
                    frozenset(self.locally_muted_prims),
                    tuple((lb.prim_path, pid) for lb, pid in active_lbs),
                )
                if pick_sig != getattr(self, "_light_pick_cache_sig", None) or not getattr(self, "_light_pick_vao", 0):
                    vert_chunks = []
                    centers = []
                    radii = []
                    firsts = []
                    counts = []
                    cursor = 0
                    for lb, pid in active_lbs:
                        v_loc = np.asarray(lb.wire_lines, dtype=np.float32)
                        m = np.asarray(lb.transform_matrix, dtype=np.float32)
                        v_w = v_loc @ m[:3, :3] + m[3, :3]
                        r_c = float(pid % 256) / 255.0
                        g_c = float((pid // 256) % 256) / 255.0
                        b_c = float((pid // 65536) % 256) / 255.0
                        rgb_arr = np.broadcast_to(np.array([r_c, g_c, b_c], dtype=np.float32), (len(v_w), 3))
                        vert_chunks.append(np.hstack((v_w, rgb_arr)))
                        vmin = v_w.min(axis=0)
                        vmax = v_w.max(axis=0)
                        c_pt = 0.5 * (vmin + vmax)
                        rad_pt = float(np.linalg.norm(0.5 * (vmax - vmin)))
                        centers.append(c_pt)
                        radii.append(max(rad_pt, 0.05))
                        firsts.append(cursor)
                        counts.append(len(v_w))
                        cursor += len(v_w)

                    packed = np.ascontiguousarray(np.vstack(vert_chunks), dtype=np.float32)
                    if not getattr(self, "_light_pick_vao", 0):
                        self._light_pick_vao = int(GL.glGenVertexArrays(1))
                        self._light_pick_vbo = int(GL.glGenBuffers(1))
                    GL.glBindVertexArray(self._light_pick_vao)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._light_pick_vbo)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, packed.nbytes, packed, GL.GL_STATIC_DRAW)
                    GL.glEnableVertexAttribArray(0)
                    GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(0))
                    GL.glEnableVertexAttribArray(1)
                    GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(12))
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                    self._light_pick_centers = np.asarray(centers, dtype=np.float32)
                    self._light_pick_radii = np.asarray(radii, dtype=np.float32)
                    self._light_pick_firsts = np.asarray(firsts, dtype=np.int32)
                    self._light_pick_counts = np.asarray(counts, dtype=np.int32)
                    self._light_pick_total_verts = int(cursor)
                    self._light_pick_cache_sig = pick_sig

                centers = self._light_pick_centers
                radii = self._light_pick_radii
                signed_d = centers @ frustum_planes[:, :3].T + frustum_planes[:, 3]
                vis_mask = np.all(signed_d >= -radii[:, None], axis=1)
                if np.any(vis_mask):
                    ident_f32 = np.eye(4, dtype=np.float32).ravel()
                    GL.glBindVertexArray(self._light_pick_vao)
                    GL.glUniform1i(sh_pick_line.loc_use_instancing, 0)
                    if getattr(sh_pick_line, "loc_use_vertex_id", -1) != -1:
                        GL.glUniform1i(sh_pick_line.loc_use_vertex_id, 1)
                    GL.glUniformMatrix4fv(sh_pick_line.loc_model, 1, GL.GL_FALSE, ident_f32)
                    if np.all(vis_mask):
                        GL.glDrawArrays(GL.GL_LINES, 0, self._light_pick_total_verts)
                    else:
                        f_vis = np.ascontiguousarray(self._light_pick_firsts[vis_mask], dtype=np.int32)
                        c_vis = np.ascontiguousarray(self._light_pick_counts[vis_mask], dtype=np.int32)
                        GL.glMultiDrawArrays(GL.GL_LINES, f_vis, c_vis, len(f_vis))
                    if getattr(sh_pick_line, "loc_use_vertex_id", -1) != -1:
                        GL.glUniform1i(sh_pick_line.loc_use_vertex_id, 0)

        # 4. GeomModelAPI wire batches ('bounds' / 'origin' drawMode)
        if self.show_meshes and getattr(self, "draw_mode_wire_batches", None):
            _bind_thick_line_shader(7.0)
            for dw in self.draw_mode_wire_batches:
                if dw.purpose not in self.active_purposes or self._is_prim_locally_muted(dw.prim_path):
                    continue
                if not is_aabb_in_frustum(frustum_planes, dw.world_bbox_min, dw.world_bbox_max):
                    continue
                pid = len(id_to_path)
                id_to_path.append(dw.prim_path)
                m_arr = dw.transform_matrix.astype(np.float32).flatten()
                for seg_verts, _ in dw.segments:
                    self._draw_wire_lines_for_picking(seg_verts, m_arr, pid)

        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        return w, h, prev_fbo, prev_vp, id_to_path

    def pick_prim_at_pixel(
        self,
        x: int,
        y: int,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        viewport_width: int,
        viewport_height: int,
        ray: Optional[Gf.Ray] = None,
        draw_mode: Optional[str] = None,
        default_fbo: Optional[int] = None,
    ) -> Optional[str]:
        """O(1) GPU ID-buffer picking at pixel (x, y); lights/bboxes pick strictly on drawn wires (+-3px)."""
        rendered = self._render_picking_buffer(
            view_mat, proj_mat, viewport_width, viewport_height,
            draw_mode=draw_mode, default_fbo=default_fbo,
        )
        if rendered is None:
            return self.pick_prim(ray) if ray is not None else None

        w, h, prev_fbo, prev_vp, id_to_path = rendered
        picked_path: Optional[str] = None
        try:
            px = max(0, min(w - 1, int(x)))
            py = max(0, min(h - 1, h - 1 - int(y)))
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._picking_fbo)
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            raw = GL.glReadPixels(px, py, 1, 1, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
            rgba = np.frombuffer(raw, dtype=np.uint8)
            pid = int(rgba[0]) + (int(rgba[1]) << 8) + (int(rgba[2]) << 16)
            if 0 < pid < len(id_to_path):
                picked_path = id_to_path[pid]
        except Exception:
            picked_path = self.pick_prim(ray) if ray is not None else None
        finally:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
            GL.glViewport(int(prev_vp[0]), int(prev_vp[1]), int(prev_vp[2]), int(prev_vp[3]))
        return picked_path

    def pick_prims_in_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        viewport_width: int,
        viewport_height: int,
        draw_mode: Optional[str] = None,
        default_fbo: Optional[int] = None,
    ) -> List[str]:
        """Selects all prims whose visible geometry or drawn wire curves intersect the marquee rectangle."""
        rendered = self._render_picking_buffer(
            view_mat, proj_mat, viewport_width, viewport_height,
            draw_mode=draw_mode, default_fbo=default_fbo,
        )
        if rendered is None:
            return []

        w, h, prev_fbo, prev_vp, id_to_path = rendered
        found: List[str] = []
        try:
            lx0 = max(0, min(w - 1, int(min(x0, x1))))
            lx1 = max(0, min(w - 1, int(max(x0, x1))))
            top_y = max(0, min(h - 1, int(min(y0, y1))))
            bot_y = max(0, min(h - 1, int(max(y0, y1))))
            rw = max(1, lx1 - lx0 + 1)
            rh = max(1, bot_y - top_y + 1)
            gl_y = max(0, min(h - rh, h - 1 - bot_y))
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._picking_fbo)
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            raw = GL.glReadPixels(lx0, gl_y, rw, rh, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)
            pids = (
                arr[:, 0].astype(np.int32)
                + (arr[:, 1].astype(np.int32) << 8)
                + (arr[:, 2].astype(np.int32) << 16)
            )
            nonzero = pids[pids > 0]
            if len(nonzero) > 0:
                seen = set()
                for pid in np.unique(nonzero):
                    ipid = int(pid)
                    if 0 < ipid < len(id_to_path):
                        p = id_to_path[ipid]
                        if p not in seen:
                            seen.add(p)
                            found.append(p)
        finally:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
            GL.glViewport(int(prev_vp[0]), int(prev_vp[1]), int(prev_vp[2]), int(prev_vp[3]))
        return found

    @staticmethod
    def _draw_wire_box(bmin: Gf.Vec3d, bmax: Gf.Vec3d, color: Tuple[float, float, float]):
        """Deprecated fixed-function fallback removed for Core 4.5 compatibility."""
        return

    @staticmethod
    def _ray_mesh_intersect(ray_orig: np.ndarray, ray_dir: np.ndarray, vertices: np.ndarray) -> Optional[float]:
        n_tris = len(vertices) // 3
        if n_tris == 0:
            return None
        tris = vertices[: n_tris * 3].reshape(n_tris, 3, 3)
        v0 = tris[:, 0, :]
        v1 = tris[:, 1, :]
        v2 = tris[:, 2, :]

        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(ray_dir, e2)
        a = np.einsum("ij,ij->i", e1, h)
        mask = np.abs(a) > 1e-6
        if not np.any(mask):
            return None

        f = np.zeros_like(a)
        f[mask] = 1.0 / a[mask]
        s = ray_orig - v0
        u = f * np.einsum("ij,ij->i", s, h)
        mask &= (u >= 0.0) & (u <= 1.0)
        if not np.any(mask):
            return None

        q = np.cross(s, e1)
        v = f * np.einsum("ij,ij->i", q, np.broadcast_to(ray_dir, q.shape))
        mask &= (v >= 0.0) & (u + v <= 1.0)
        if not np.any(mask):
            return None

        t = f * np.einsum("ij,ij->i", e2, q)
        mask &= t > 1e-4
        if not np.any(mask):
            return None
        return float(np.min(t[mask]))

    @staticmethod
    def _ray_box_edges_intersect(ray: Gf.Ray, b_min: Gf.Vec3d, b_max: Gf.Vec3d, threshold: float = 0.08) -> Optional[float]:
        x0, y0, z0 = float(b_min[0]), float(b_min[1]), float(b_min[2])
        x1, y1, z1 = float(b_max[0]), float(b_max[1]), float(b_max[2])
        edges = [
            ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y0, z1)),
            ((x1, y0, z1), (x0, y0, z1)), ((x0, y0, z1), (x0, y0, z0)),
            ((x0, y1, z0), (x1, y1, z0)), ((x1, y1, z0), (x1, y1, z1)),
            ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y1, z0)),
            ((x0, y0, z0), (x0, y1, z0)), ((x1, y0, z0), (x1, y1, z0)),
            ((x1, y0, z1), (x1, y1, z1)), ((x0, y0, z1), (x0, y1, z1)),
        ]
        ray_orig = np.array([float(ray.startPoint[0]), float(ray.startPoint[1]), float(ray.startPoint[2])], dtype=np.float32)
        ray_dir = np.array([float(ray.direction[0]), float(ray.direction[1]), float(ray.direction[2])], dtype=np.float32)
        best_t = float("inf")
        found = False
        for p0, p1 in edges:
            a = np.array(p0, dtype=np.float32)
            b = np.array(p1, dtype=np.float32)
            u = ray_dir
            v = b - a
            w = ray_orig - a
            A = float(np.dot(u, u))
            B = float(np.dot(u, v))
            C = float(np.dot(v, v))
            D = float(np.dot(u, w))
            E = float(np.dot(v, w))
            denom = A * C - B * B
            if denom < 1e-6:
                sc = 0.0
                tc = np.clip(E / max(C, 1e-6), 0.0, 1.0)
            else:
                sc = (B * E - C * D) / denom
                tc = (A * E - B * D) / denom
                tc = np.clip(tc, 0.0, 1.0)
                sc = max(0.0, (-D + B * tc) / max(A, 1e-6))
            p_ray = ray_orig + sc * u
            p_seg = a + tc * v
            dist = float(np.linalg.norm(p_ray - p_seg))
            if dist <= threshold and sc < best_t:
                best_t = sc
                found = True
        return best_t if found else None

    @staticmethod
    def _ray_light_wire_intersect(
        ray_orig: np.ndarray,
        ray_dir: np.ndarray,
        wire_lines: np.ndarray,
        transform_matrix: np.ndarray,
        world_pos: Gf.Vec3d,
        threshold: float = 0.08,
    ) -> Optional[float]:
        """Strict wire-segment ray test (no interior origin sphere blocking objects inside DomeLights)."""
        if wire_lines is None or len(wire_lines) < 2:
            return None
        n_segs = len(wire_lines) // 2
        if n_segs == 0:
            return None
        pts_local = wire_lines[: n_segs * 2]
        pts_h = np.hstack([pts_local, np.ones((len(pts_local), 1), dtype=np.float32)])
        pts_w = (pts_h @ transform_matrix.astype(np.float32))[:, :3]
        segs = pts_w.reshape(n_segs, 2, 3)

        p1 = segs[:, 0, :]
        p2 = segs[:, 1, :]
        v = p2 - p1
        w = ray_orig[None, :] - p1
        A = float(np.dot(ray_dir, ray_dir))
        B = np.einsum("j,ij->i", ray_dir, v)
        C = np.einsum("ij,ij->i", v, v)
        D = np.einsum("j,ij->i", ray_dir, w)
        E = np.einsum("ij,ij->i", v, w)

        denom = A * C - B * B
        safe_denom = np.where(np.abs(denom) > 1e-6, denom, 1.0)
        tc = np.where(np.abs(denom) > 1e-6, (A * E - B * D) / safe_denom, E / np.maximum(C, 1e-6))
        tc = np.clip(tc, 0.0, 1.0)
        sc = np.maximum(0.0, (-D + B * tc) / max(A, 1e-6))

        p_ray = ray_orig[None, :] + sc[:, None] * ray_dir[None, :]
        p_seg = p1 + tc[:, None] * v
        dists = np.linalg.norm(p_ray - p_seg, axis=1)
        rel_thresh = np.maximum(threshold, 0.012 * sc)
        hits = (dists <= rel_thresh) & (sc > 1e-4)
        if np.any(hits):
            return float(np.min(sc[hits]))
        return None

    def pick_prim(self, ray: Gf.Ray) -> Optional[str]:
        """CPU ray picking fallback (respects active_purposes, mutes, and wire-only lights/bboxes)."""
        best_dist = float("inf")
        best_path: Optional[str] = None
        ray_orig = np.array([float(ray.startPoint[0]), float(ray.startPoint[1]), float(ray.startPoint[2])], dtype=np.float32)
        ray_dir = np.array([float(ray.direction[0]), float(ray.direction[1]), float(ray.direction[2])], dtype=np.float32)
        eff_mode = getattr(self, "_last_draw_mode", "Smooth Shaded")

        if self.show_lights:
            for lb in self.light_batches:
                if self._is_prim_locally_muted(lb.prim_path):
                    continue
                if lb.light_type == "Skeleton" and not self.show_skeletons:
                    continue
                t_light = self._ray_light_wire_intersect(
                    ray_orig, ray_dir, lb.wire_lines, lb.transform_matrix, lb.world_pos
                )
                if t_light is not None and 0.0 <= t_light < best_dist:
                    best_dist = t_light
                    best_path = lb.prim_path

        if self.show_meshes:
            for dw in self.draw_mode_wire_batches:
                if dw.purpose not in self.active_purposes or self._is_prim_locally_muted(dw.prim_path):
                    continue
                wpos = Gf.Vec3d(float(dw.transform_matrix[3, 0]), float(dw.transform_matrix[3, 1]), float(dw.transform_matrix[3, 2]))
                for seg_verts, _ in dw.segments:
                    t_dm = self._ray_light_wire_intersect(ray_orig, ray_dir, seg_verts, dw.transform_matrix, wpos)
                    if t_dm is not None and 0.0 <= t_dm < best_dist:
                        best_dist = t_dm
                        best_path = dw.prim_path
            if self._bbox_mins is not None and len(self._bbox_mins) == len(self.batches):
                hit_indices = batch_ray_aabb_cull(ray_orig, ray_dir, self._bbox_mins, self._bbox_maxs)
                candidate_batches = [self.batches[int(i)] for i in hit_indices]
            else:
                candidate_batches = self.batches

            bboxes_visible = bool(self.show_bboxes or eff_mode == "Bounding Box")
            for batch in candidate_batches:
                if batch.purpose not in self.active_purposes or self._is_batch_locally_muted(batch):
                    continue
                rng = Gf.Range3d(batch.world_bbox_min, batch.world_bbox_max)
                hit_box, _, _ = ray.Intersect(rng)
                if not hit_box:
                    continue

                if eff_mode != "Bounding Box" and len(batch.vertices) >= 3:
                    pts_h = np.hstack([batch.vertices, np.ones((len(batch.vertices), 1), dtype=np.float32)])
                    pts_world = (pts_h @ batch.transform_matrix.astype(np.float32))[:, :3]
                    t_mesh = self._ray_mesh_intersect(ray_orig, ray_dir, pts_world)
                    if t_mesh is not None and 0.0 <= t_mesh < best_dist:
                        best_dist = t_mesh
                        best_path = batch.prim_path

                if bboxes_visible:
                    t_edge = self._ray_box_edges_intersect(ray, batch.world_bbox_min, batch.world_bbox_max)
                    if t_edge is not None and 0.0 <= t_edge < best_dist:
                        best_dist = t_edge
                        best_path = batch.prim_path

        return best_path
