"""Screen-space Post-Processing (SSAO, Separable Bilateral Blur, MSAA, FXAA, Selection Outline)."""

from __future__ import annotations
import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
from OpenGL import GL
from pxr import Gf

_LOGGER = logging.getLogger(__name__)

from usd_composer.renderer.geometry import GPUMeshBuffers, RenderPrimBatch


class GLPostFXMixin:
    """Mixin for SSAO, MSAA resolve, FXAA, and Selection Silhouette Outline."""

    def _ensure_fullscreen_quad_vao(self) -> bool:
        if self._ssao_quad_vao:
            return True
        try:
            quad = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
            self._ssao_quad_vbo = GPUMeshBuffers._upload_vbo(quad)
            self._ssao_quad_vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(self._ssao_quad_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._ssao_quad_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            return True
        except Exception:
            return False

    def _ensure_ao_fbo(self, w: int, h: int) -> bool:
        w = max(int(w), 1)
        h = max(int(h), 1)
        if self._ao_fbo and self._ao_blur_fbo and self._ao_w == w and self._ao_h == h:
            return True
        try:
            if not self._ao_fbo:
                self._ao_fbo = int(GL.glGenFramebuffers(1))
                self._ao_color_tex = int(GL.glGenTextures(1))
                self._ao_depth_tex = int(GL.glGenTextures(1))
                self._ao_raw_fbo = int(GL.glGenFramebuffers(1))
                self._ao_raw_tex = int(GL.glGenTextures(1))
            if not getattr(self, "_ao_blur_fbo", 0):
                self._ao_blur_fbo = int(GL.glGenFramebuffers(1))
                self._ao_blur_tex = int(GL.glGenTextures(1))

            for tid in (self._ao_color_tex, self._ao_raw_tex, self._ao_blur_tex):
                GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_depth_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT32F, w, h, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._ao_color_tex, 0)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._ao_depth_tex, 0)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_raw_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._ao_raw_tex, 0)
            raw_status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_blur_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._ao_blur_tex, 0)
            blur_status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if (
                status == GL.GL_FRAMEBUFFER_COMPLETE
                and raw_status == GL.GL_FRAMEBUFFER_COMPLETE
                and blur_status == GL.GL_FRAMEBUFFER_COMPLETE
            ):
                self._ao_w = w
                self._ao_h = h
                return True
            return False
        except Exception:
            return False

    def _composite_ao(self, target_fbo: int, w: int, h: int, proj_arr: np.ndarray):
        if not self.ssao_shader.is_valid or not self.ssao_blur_shader.is_valid:
            return
        if not self._ensure_fullscreen_quad_vao():
            return

        if target_fbo != self._msaa_fbo:
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._ao_fbo)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target_fbo)
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glViewport(0, 0, w, h)

        # Pass 1: Compute raw SSAO (3-tap min-delta normal + smooth horizon falloff)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_raw_fbo)
        GL.glUseProgram(self.ssao_shader.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_depth_tex)
        GL.glUniform1i(self.ssao_shader.loc_depth_tex, 0)

        proj_m = proj_arr.reshape(4, 4)
        try:
            inv_proj = np.linalg.inv(proj_m).astype(np.float32).ravel()
        except Exception:
            inv_proj = np.eye(4, dtype=np.float32).ravel()
        GL.glUniformMatrix4fv(self.ssao_shader.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)
        GL.glUniform2f(self.ssao_shader.loc_texel_size, 1.0 / max(w, 1), 1.0 / max(h, 1))
        inv_mpu = 1.0 / max(1e-4, min(100.0, float(getattr(self, "stage_meters_per_unit", 1.0))))
        if self.ssao_shader.loc_ao_radius != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_radius, float(self.ao_radius) * inv_mpu)
        if self.ssao_shader.loc_ao_intensity != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_intensity, float(self.ao_intensity))
        if self.ssao_shader.loc_ao_bias != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_bias, float(self.ao_bias) * inv_mpu)
        if getattr(self.ssao_shader, "loc_frame_jitter", -1) != -1:
            GL.glUniform1f(self.ssao_shader.loc_frame_jitter, 0.0)

        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Pass 2a: Separable horizontal linear-Z bilateral blur (_ao_raw_tex -> _ao_blur_fbo)
        bsh = self.ssao_blur_shader
        GL.glUseProgram(bsh.program)
        GL.glUniform2f(bsh.loc_texel_size, 1.0 / max(w, 1), 1.0 / max(h, 1))
        if bsh.loc_inv_proj != -1:
            GL.glUniformMatrix4fv(bsh.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)

        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_depth_tex)
        GL.glUniform1i(bsh.loc_depth_tex, 2)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_blur_fbo)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_raw_tex)
        GL.glUniform1i(bsh.loc_ao_tex, 1)
        if bsh.loc_blur_dir != -1:
            GL.glUniform2f(bsh.loc_blur_dir, 1.0, 0.0)
        if bsh.loc_composite != -1:
            GL.glUniform1i(bsh.loc_composite, 0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Pass 2b: Separable vertical bilateral blur + multiply-composite onto target_fbo
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_color_tex)
        GL.glUniform1i(bsh.loc_color_tex, 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_blur_tex)
        GL.glUniform1i(bsh.loc_ao_tex, 1)
        if bsh.loc_blur_dir != -1:
            GL.glUniform2f(bsh.loc_blur_dir, 0.0, 1.0)
        if bsh.loc_composite != -1:
            GL.glUniform1i(bsh.loc_composite, 1)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (GL.GL_TEXTURE2, GL.GL_TEXTURE1, GL.GL_TEXTURE0):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _ensure_outline_fbo(self, w: int, h: int) -> bool:
        w = max(int(w), 1)
        h = max(int(h), 1)
        if getattr(self, "_outline_fbo", 0) and self._outline_w == w and self._outline_h == h:
            return True
        try:
            if not getattr(self, "_outline_fbo", 0):
                self._outline_fbo = int(GL.glGenFramebuffers(1))
                self._outline_mask_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._outline_mask_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._outline_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._outline_mask_tex, 0)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._outline_w = w
                self._outline_h = h
                return True
            return False
        except Exception:
            return False

    def render_selection_outline(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        selected_prim_path: Optional[Any],
        viewport_width: int,
        viewport_height: int,
        target_fbo: Optional[int] = None,
        outline_color: Tuple[float, float, float] = (1.0, 0.60, 0.12),
        outline_width: float = 2.0,
        display_rect: Optional[Tuple[int, int, int, int]] = None,
    ):
        """Renders crisp screen-space selection silhouette outline (zero wireframe bleed-through).

        Works identically in OpenGL shaded modes and over Path Tracer / RTX outputs without resetting samples.
        """
        if not getattr(self, "show_selection_highlight", True) or not selected_prim_path:
            return
        if isinstance(selected_prim_path, (set, list, tuple)):
            selected_set = {p for p in selected_prim_path if p}
            selected_prefixes = [p.rstrip("/") + "/" for p in selected_set if p]
        elif selected_prim_path:
            selected_set = {str(selected_prim_path)}
            selected_prefixes = [str(selected_prim_path).rstrip("/") + "/"]
        else:
            return
        if not selected_set:
            return

        sel_batches = []
        for b in self.batches:
            if b.purpose not in self.active_purposes or self._is_batch_locally_muted(b):
                continue
            p = b.prim_path
            if p in selected_set or any(p.startswith(pref) for pref in selected_prefixes):
                sel_batches.append(b)
        if not sel_batches:
            return

        w = max(1, int(viewport_width))
        h = max(1, int(viewport_height))
        mask_w, mask_h = (max(1, int(display_rect[2])), max(1, int(display_rect[3]))) if display_rect else (w, h)
        self.picking_shader.init_gl()
        self.outline_shader.init_gl()
        if not self.picking_shader.is_valid or not self.outline_shader.is_valid:
            return
        if not self._ensure_outline_fbo(mask_w, mask_h) or not self._ensure_fullscreen_quad_vao():
            return

        prev_fbo = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)) if target_fbo is None else int(target_fbo)
        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()

        # Pass 1: Rasterize selected meshes into _outline_fbo mask
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._outline_fbo)
        GL.glViewport(0, 0, mask_w, mask_h)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)

        psh = self.picking_shader
        GL.glUseProgram(psh.program)
        GL.glUniformMatrix4fv(psh.loc_view, 1, GL.GL_FALSE, view_arr)
        GL.glUniformMatrix4fv(psh.loc_proj, 1, GL.GL_FALSE, proj_arr)
        GL.glUniform1i(psh.loc_base_id, 255)
        if getattr(psh, "loc_alpha_cutout", -1) != -1:
            GL.glUniform1i(psh.loc_alpha_cutout, 0)
        for b in sel_batches:
            gpu_buf = self._ensure_batch_gpu_buffers(b)
            if gpu_buf is None or not gpu_buf.vao_smooth or gpu_buf.vertex_count == 0:
                continue
            inst_mats = getattr(b, "instance_matrices", None)
            if inst_mats is not None and len(inst_mats) > 0:
                GL.glUniform1i(psh.loc_use_instancing, 1)
                GL.glBindVertexArray(gpu_buf.vao_smooth)
                self._bind_instance_vbo(inst_mats)
                GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(inst_mats))
                self._unbind_instance_attribs()
            else:
                GL.glUniform1i(psh.loc_use_instancing, 0)
                m_f32 = b._model_f32 if b._model_f32 is not None else b.transform_matrix.astype(np.float32).flatten()
                GL.glUniformMatrix4fv(psh.loc_model, 1, GL.GL_FALSE, m_f32)
                GL.glBindVertexArray(gpu_buf.vao_smooth)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)

        GL.glBindVertexArray(0)

        # Pass 2: Composite screen-space outline edge onto target FBO
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
        if display_rect is not None:
            GL.glViewport(int(display_rect[0]), int(display_rect[1]), mask_w, mask_h)
        else:
            GL.glViewport(0, 0, w, h)

        osh = self.outline_shader
        GL.glUseProgram(osh.program)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._outline_mask_tex)
        GL.glUniform1i(osh.loc_mask_tex, 0)
        GL.glUniform2f(osh.loc_texel_size, 1.0 / float(mask_w), 1.0 / float(mask_h))
        GL.glUniform3f(osh.loc_outline_color, float(outline_color[0]), float(outline_color[1]), float(outline_color[2]))
        GL.glUniform1f(osh.loc_outline_width, float(outline_width))

        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glViewport(0, 0, w, h)

    def _ensure_msaa_fbo(self, w: int, h: int, samples: int) -> bool:
        if samples <= 1 or w <= 1 or h <= 1:
            return False
        try:
            max_samples = int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES))
            eff_samples = max(2, min(int(samples), max(2, max_samples)))
        except Exception:
            eff_samples = min(int(samples), 4)
        if self._msaa_fbo and self._msaa_w == w and self._msaa_h == h and self._msaa_samples_alloc == eff_samples:
            return True
        try:
            if not self._msaa_fbo:
                self._msaa_fbo = int(GL.glGenFramebuffers(1))
            if not self._msaa_color_rb:
                self._msaa_color_rb = int(GL.glGenRenderbuffers(1))
            if not self._msaa_depth_rb:
                self._msaa_depth_rb = int(GL.glGenRenderbuffers(1))

            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._msaa_color_rb)
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, eff_samples, GL.GL_RGBA8, w, h)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._msaa_depth_rb)
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, eff_samples, GL.GL_DEPTH_COMPONENT32F, w, h)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, 0)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._msaa_fbo)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self._msaa_color_rb)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self._msaa_depth_rb)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._msaa_w = w
                self._msaa_h = h
                self._msaa_samples_alloc = eff_samples
                return True
            return False
        except Exception:
            return False

    def _ensure_ldr_overlay_fbo(self, w: int, h: int) -> bool:
        w = max(int(w), 1)
        h = max(int(h), 1)
        if getattr(self, "_ldr_overlay_fbo", 0) and getattr(self, "_ldr_overlay_w", 0) == w and getattr(self, "_ldr_overlay_h", 0) == h:
            return True
        try:
            if not getattr(self, "_ldr_overlay_fbo", 0):
                self._ldr_overlay_fbo = int(GL.glGenFramebuffers(1))
                self._ldr_overlay_tex = int(GL.glGenTextures(1))
                self._ldr_overlay_depth_tex = int(GL.glGenTextures(1))

            GL.glBindTexture(GL.GL_TEXTURE_2D, self._ldr_overlay_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindTexture(GL.GL_TEXTURE_2D, self._ldr_overlay_depth_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT32F, w, h, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ldr_overlay_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._ldr_overlay_tex, 0)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._ldr_overlay_depth_tex, 0)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._ldr_overlay_w = w
                self._ldr_overlay_h = h
                return True
            return False
        except Exception:
            return False

    def begin_msaa_frame(self, w: int, h: int, default_fbo: int = 0, draw_mode: Optional[str] = None) -> int:
        is_draft = (getattr(self, "quality_preset", "High") == "Draft")
        eff_mode = draw_mode if draw_mode is not None else getattr(self, "_last_draw_mode", "Smooth Shaded")
        is_shaded = (eff_mode in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface"))
        aa_mode = str(getattr(self, "aa_mode", "TAA"))
        if (is_draft or not is_shaded) and self.enable_aa and aa_mode != "Off" and int(getattr(self, "aa_msaa_samples", 4)) > 1:
            if self._ensure_msaa_fbo(w, h, int(self.aa_msaa_samples)):
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._msaa_fbo)
                return self._msaa_fbo
        if self._ensure_ldr_overlay_fbo(w, h):
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ldr_overlay_fbo)
            return self._ldr_overlay_fbo
        return default_fbo

    def blit_ldr_overlay_to_default(self, w: int, h: int, default_fbo: int = 0):
        ldr_fbo = getattr(self, "_ldr_overlay_fbo", 0)
        if not ldr_fbo or ldr_fbo == default_fbo or w <= 0 or h <= 0:
            return
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, ldr_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, default_fbo)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, default_fbo)

    def resolve_msaa_to_fbo(self, src_fbo: int, dst_fbo: int, w: int, h: int, copy_depth: bool = True):
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, src_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, dst_fbo)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        if copy_depth:
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, dst_fbo)

    def _ensure_aa_fbo(self, w: int, h: int) -> bool:
        if self._aa_fbo and self._aa_w == w and self._aa_h == h:
            return True
        try:
            if not self._aa_fbo:
                self._aa_fbo = int(GL.glGenFramebuffers(1))
            if not self._aa_color_tex:
                self._aa_color_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._aa_color_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._aa_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._aa_color_tex, 0)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._aa_w = w
                self._aa_h = h
                return True
            return False
        except Exception:
            return False

    def apply_aa_pass(self, w: int, h: int, target_fbo: int = 0, src_fbo: Optional[int] = None):
        if w <= 1 or h <= 1:
            return
        active_src = src_fbo if (src_fbo is not None and src_fbo != target_fbo) else None
        aa_mode = str(getattr(self, "aa_mode", "TAA"))
        if not self.enable_aa or aa_mode == "Off":
            if active_src is not None:
                self.resolve_msaa_to_fbo(active_src, target_fbo, w, h, copy_depth=True)
            return
        if getattr(self, "_taa_ran_this_frame", False):
            if active_src is not None:
                self.resolve_msaa_to_fbo(active_src, target_fbo, w, h, copy_depth=True)
            return

        self.fxaa_shader.init_gl()
        if not self.fxaa_shader.is_valid or not self._ensure_aa_fbo(w, h) or not self._ensure_fullscreen_quad_vao():
            if active_src is not None:
                self.resolve_msaa_to_fbo(active_src, target_fbo, w, h, copy_depth=True)
            return

        read_fbo = active_src if active_src is not None else target_fbo
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, read_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._aa_fbo)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        if active_src is not None:
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target_fbo)
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glViewport(0, 0, w, h)

        GL.glUseProgram(self.fxaa_shader.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._aa_color_tex)
        GL.glUniform1i(self.fxaa_shader.loc_color_tex, 0)
        GL.glUniform2f(self.fxaa_shader.loc_texel_size, 1.0 / max(w, 1), 1.0 / max(h, 1))
        if self.fxaa_shader.loc_aa_subpixel != -1:
            GL.glUniform1f(self.fxaa_shader.loc_aa_subpixel, float(self.aa_subpixel))
        if self.fxaa_shader.loc_aa_edge_threshold != -1:
            GL.glUniform1f(self.fxaa_shader.loc_aa_edge_threshold, float(self.aa_edge_threshold))

        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    @staticmethod
    def _alloc_tex2d(tid: int, internal_fmt: int, w: int, h: int, fmt: int, pix_type: int, nearest: bool = True) -> int:
        if not tid:
            tid = int(GL.glGenTextures(1))
        filt = GL.GL_NEAREST if nearest else GL.GL_LINEAR
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal_fmt, w, h, 0, fmt, pix_type, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return tid

    def _ensure_deferred_and_hdr_buffers(self, w: int, h: int) -> bool:
        w = max(int(w), 1)
        h = max(int(h), 1)
        if getattr(self, "_gbuf_fbo", 0) and getattr(self, "_gbuf_w", 0) == w and getattr(self, "_gbuf_h", 0) == h:
            return True
        try:
            if not getattr(self, "_gbuf_fbo", 0):
                self._gbuf_fbo = int(GL.glGenFramebuffers(1))
                self._hdr_scene_fbo = int(GL.glGenFramebuffers(1))

            self._gbuf_rt0 = self._alloc_tex2d(getattr(self, "_gbuf_rt0", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, True)
            self._gbuf_rt1 = self._alloc_tex2d(getattr(self, "_gbuf_rt1", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, True)
            self._gbuf_rt2 = self._alloc_tex2d(getattr(self, "_gbuf_rt2", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, True)
            self._gbuf_rt3_id = self._alloc_tex2d(getattr(self, "_gbuf_rt3_id", 0), GL.GL_RG32UI, w, h, GL.GL_RG_INTEGER, GL.GL_UNSIGNED_INT, True)
            self._gbuf_rt4_vel = self._alloc_tex2d(getattr(self, "_gbuf_rt4_vel", 0), GL.GL_RG16F, w, h, GL.GL_RG, GL.GL_FLOAT, False)
            self._tex_spec_emissive = self._alloc_tex2d(getattr(self, "_tex_spec_emissive", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._tex_diff_irrad = self._alloc_tex2d(getattr(self, "_tex_diff_irrad", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._tex_hdr_scene = self._alloc_tex2d(getattr(self, "_tex_hdr_scene", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._gbuf_depth_tex = self._alloc_tex2d(getattr(self, "_gbuf_depth_tex", 0), GL.GL_DEPTH_COMPONENT32F, w, h, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, True)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._gbuf_fbo)
            for idx, tid in enumerate((
                self._gbuf_rt0,
                self._gbuf_rt1,
                self._gbuf_rt2,
                self._gbuf_rt3_id,
                self._gbuf_rt4_vel,
                self._tex_spec_emissive,
            )):
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0 + idx, GL.GL_TEXTURE_2D, tid, 0)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._gbuf_depth_tex, 0)
            GL.glDrawBuffers(6, [
                GL.GL_COLOR_ATTACHMENT0,
                GL.GL_COLOR_ATTACHMENT1,
                GL.GL_COLOR_ATTACHMENT2,
                GL.GL_COLOR_ATTACHMENT3,
                GL.GL_COLOR_ATTACHMENT4,
                GL.GL_COLOR_ATTACHMENT5,
            ])
            s_gbuf = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._hdr_scene_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_hdr_scene, 0)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._gbuf_depth_tex, 0)
            s_hdr = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)

            # Cluster grid & index SSBO sizing (16x16x24 tiles, max 64 lights/cluster)
            tx = (w + 15) >> 4
            ty = (h + 15) >> 4
            n_clusters = max(1, tx * ty * 24)
            if not getattr(self, "_cluster_grid_ssbo", 0):
                self._cluster_grid_ssbo = int(GL.glGenBuffers(1))
                self._cluster_index_ssbo = int(GL.glGenBuffers(1))
            if n_clusters > getattr(self, "_cluster_capacity", 0):
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._cluster_grid_ssbo)
                GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, n_clusters * 8, None, GL.GL_DYNAMIC_DRAW)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._cluster_index_ssbo)
                GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, n_clusters * 64 * 4, None, GL.GL_DYNAMIC_DRAW)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
                self._cluster_capacity = n_clusters
            self._cluster_dims = (tx, ty, 24)

            # 5-mip Dual-Kawase Bloom pyramid
            if not getattr(self, "_bloom_ds_fbos", None):
                self._bloom_ds_fbos = [int(GL.glGenFramebuffers(1)) for _ in range(5)]
                self._bloom_ds_texs = [0] * 5
                self._bloom_up_fbos = [int(GL.glGenFramebuffers(1)) for _ in range(4)]
                self._bloom_up_texs = [0] * 4

            bw, bh = w, h
            mip_sizes = []
            for m in range(5):
                bw = max(1, bw >> 1)
                bh = max(1, bh >> 1)
                mip_sizes.append((bw, bh))
                self._bloom_ds_texs[m] = self._alloc_tex2d(self._bloom_ds_texs[m], GL.GL_RGBA16F, bw, bh, GL.GL_RGBA, GL.GL_FLOAT, False)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._bloom_ds_fbos[m])
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._bloom_ds_texs[m], 0)
            for m in range(4):
                uw, uh = mip_sizes[m]
                self._bloom_up_texs[m] = self._alloc_tex2d(self._bloom_up_texs[m], GL.GL_RGBA16F, uw, uh, GL.GL_RGBA, GL.GL_FLOAT, False)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._bloom_up_fbos[m])
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._bloom_up_texs[m], 0)
            self._bloom_mip_sizes = mip_sizes

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if s_gbuf == GL.GL_FRAMEBUFFER_COMPLETE and s_hdr == GL.GL_FRAMEBUFFER_COMPLETE:
                self._gbuf_w = w
                self._gbuf_h = h
                return True
            return False
        except Exception as e:
            print(f"[GLPostFX GBuffer/HDR Init Error]: {e}")
            return False

    def _composite_opaque_to_hdr_scene(self, w: int, h: int):
        sh = self.hdr_composite_shader
        sh.init_gl()
        if not sh.is_valid or not self._ensure_fullscreen_quad_vao():
            return
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._hdr_scene_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(sh.program)
        for unit, loc, tid in (
            (0, sh.loc_diff_irrad_tex, self._tex_diff_irrad),
            (1, sh.loc_spec_em_tex, self._tex_spec_emissive),
            (2, sh.loc_gbuf_rt0, self._gbuf_rt0),
            (3, sh.loc_gbuf_depth, self._gbuf_depth_tex),
        ):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
            if loc != -1:
                GL.glUniform1i(loc, unit)
        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (3, 2, 1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def reset_temporal_history(self, reset_hdr: bool = False):
        """Reset TAA, SSGI, SSR, and optionally HDR temporal history buffers."""
        self._taa_hist_valid = False
        self._taa_frame_idx = 0
        self._ssgi_hist_valid = False
        self._ssgi_frame_idx = 0
        self._ssr_hist_valid = False
        self._ssr_frame_idx = 0
        self._gtao_frame_idx = 0
        if reset_hdr:
            self._prev_hdr_valid = False
            self._prev_view_unj = None
            self._prev_proj_unj = None
            self._prev_vp_unj = None

    def reset_taa_history(self):
        """Reset TAA and SSGI temporal accumulation buffers on camera cut, stage change, or preset switch."""
        self.reset_temporal_history(reset_hdr=False)

    def needs_temporal_convergence(self, draw_mode: str = "Smooth Shaded") -> bool:
        """Return True when settled OpenGL frames benefit from a finite TAA/SSGI/SSR convergence burst."""
        if getattr(self, "quality_preset", "High") == "Draft":
            return False
        if draw_mode not in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface"):
            return False
        aa_taa = bool(getattr(self, "enable_aa", True)) and str(getattr(self, "aa_mode", "TAA")) == "TAA"
        use_ssgi = bool(getattr(self, "enable_ssgi", False))
        use_ssr = bool(getattr(self, "enable_ssr", False))
        return aa_taa or use_ssgi or use_ssr

    def _ensure_taa_buffers(self, w: int, h: int) -> bool:
        w = max(1, int(w))
        h = max(1, int(h))
        if getattr(self, "_taa_hist_fbo", 0) and getattr(self, "_taa_out_fbo", 0) and self._taa_w == w and self._taa_h == h:
            return True
        try:
            if not self._taa_hist_fbo:
                self._taa_hist_fbo = int(GL.glGenFramebuffers(1))
                self._taa_out_fbo = int(GL.glGenFramebuffers(1))
            self._taa_hist_tex = self._alloc_tex2d(
                self._taa_hist_tex, GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_HALF_FLOAT, nearest=False
            )
            self._taa_out_tex = self._alloc_tex2d(
                self._taa_out_tex, GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_HALF_FLOAT, nearest=False
            )
            for fbo, tex in ((self._taa_hist_fbo, self._taa_hist_tex), (self._taa_out_fbo, self._taa_out_tex)):
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
                if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                    return False
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            self._taa_w = w
            self._taa_h = h
            self._taa_hist_valid = False
            return True
        except Exception:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            return False

    def _run_taa_pass(self, w: int, h: int) -> int:
        """Run Karis-tonemapped TAA resolve on linear HDR _tex_hdr_scene, returning resolved HDR texture ID."""
        sh = getattr(self, "taa_shader", None)
        if sh is None:
            return int(self._tex_hdr_scene)
        sh.init_gl()
        if not sh.is_valid or not self._ensure_taa_buffers(w, h) or not self._ensure_fullscreen_quad_vao():
            return int(self._tex_hdr_scene)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._taa_out_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(sh.program)

        for unit, tid in (
            (0, self._tex_hdr_scene),
            (1, self._taa_hist_tex if self._taa_hist_valid else self._tex_hdr_scene),
            (2, self._gbuf_rt4_vel),
            (3, self._gbuf_depth_tex),
        ):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)

        if sh.locs.get("u_texel_size", -1) != -1:
            GL.glUniform2f(sh.locs["u_texel_size"], 1.0 / max(w, 1), 1.0 / max(h, 1))
        if sh.locs.get("u_history_valid", -1) != -1:
            GL.glUniform1i(sh.locs["u_history_valid"], 1 if self._taa_hist_valid else 0)
        if sh.locs.get("u_sharpness", -1) != -1:
            GL.glUniform1f(sh.locs["u_sharpness"], float(getattr(self, "taa_sharpness", 0.25)))
        if sh.locs.get("u_frame_idx", -1) != -1:
            GL.glUniform1i(sh.locs["u_frame_idx"], int(getattr(self, "_taa_frame_idx", 0)))

        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (3, 2, 1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

        self._taa_hist_fbo, self._taa_out_fbo = self._taa_out_fbo, self._taa_hist_fbo
        self._taa_hist_tex, self._taa_out_tex = self._taa_out_tex, self._taa_hist_tex
        self._taa_hist_valid = True
        self._taa_frame_idx = int(getattr(self, "_taa_frame_idx", 0)) + 1
        return int(self._taa_hist_tex)

    def _run_bloom_and_hdr_display(self, w: int, h: int, target_fbo: int, cm, color_mode: str, hdr_tex: Optional[int] = None):
        if not self._ensure_fullscreen_quad_vao():
            return
        scene_hdr_tex = int(hdr_tex) if hdr_tex else int(self._tex_hdr_scene)
        use_bloom = bool(getattr(self, "enable_bloom", False)) and float(getattr(self, "bloom_intensity", 0.12)) > 1e-4
        bloom_tid = scene_hdr_tex
        if use_bloom:
            ds_sh = self.bloom_ds_shader
            up_sh = self.bloom_up_shader
            ds_sh.init_gl()
            up_sh.init_gl()
            if ds_sh.is_valid and up_sh.is_valid:
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glDepthMask(GL.GL_FALSE)
                GL.glBindVertexArray(self._ssao_quad_vao)
                GL.glUseProgram(ds_sh.program)
                thresh = float(getattr(self, "bloom_threshold", 1.0))
                if ds_sh.loc_threshold != -1:
                    GL.glUniform1f(ds_sh.loc_threshold, thresh)
                if ds_sh.loc_knee != -1:
                    GL.glUniform1f(ds_sh.loc_knee, max(0.1, thresh * 0.5))

                src_tid = scene_hdr_tex
                src_w, src_h = w, h
                for m, (mw, mh) in enumerate(self._bloom_mip_sizes):
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._bloom_ds_fbos[m])
                    GL.glViewport(0, 0, mw, mh)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, src_tid)
                    GL.glUniform1i(ds_sh.loc_src_tex, 0)
                    GL.glUniform2f(ds_sh.loc_texel_size, 1.0 / max(src_w, 1), 1.0 / max(src_h, 1))
                    GL.glUniform1i(ds_sh.loc_is_first_pass, 1 if m == 0 else 0)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
                    src_tid = self._bloom_ds_texs[m]
                    src_w, src_h = mw, mh

                GL.glUseProgram(up_sh.program)
                if up_sh.loc_filter_radius != -1:
                    GL.glUniform1f(up_sh.loc_filter_radius, 1.0)
                low_tid = self._bloom_ds_texs[4]
                lw, lh = self._bloom_mip_sizes[4]
                for m in range(3, -1, -1):
                    uw, uh = self._bloom_mip_sizes[m]
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._bloom_up_fbos[m])
                    GL.glViewport(0, 0, uw, uh)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, low_tid)
                    GL.glUniform1i(up_sh.loc_src_tex, 0)
                    GL.glActiveTexture(GL.GL_TEXTURE1)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, self._bloom_ds_texs[m])
                    GL.glUniform1i(up_sh.loc_high_tex, 1)
                    GL.glUniform2f(up_sh.loc_texel_size, 1.0 / max(lw, 1), 1.0 / max(lh, 1))
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
                    low_tid = self._bloom_up_texs[m]
                    lw, lh = uw, uh
                bloom_tid = self._bloom_up_texs[0]
            else:
                use_bloom = False

        disp_sh = self.gl_display_shader
        disp_sh.init_gl()
        if not disp_sh.is_valid:
            return
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(disp_sh.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, scene_hdr_tex)
        GL.glUniform1i(disp_sh.loc_hdr_tex, 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, bloom_tid)
        GL.glUniform1i(disp_sh.loc_bloom_tex, 1)
        GL.glUniform1i(disp_sh.loc_enable_bloom, 1 if use_bloom else 0)
        GL.glUniform1f(disp_sh.loc_bloom_intensity, float(getattr(self, "bloom_intensity", 0.12)))
        GL.glUniform1f(disp_sh.loc_exposure, float(getattr(self, "exposure", 0.0)))

        d_name = cm.active_display.lower()
        disp_mode_idx = 1 if "p3" in d_name else (2 if "1886" in d_name else (3 if "raw" in d_name else 0))
        v_name = cm.active_view.lower()
        if not cm.ocio_enabled or "raw" in v_name or color_mode == "Raw":
            view_mode_idx = 2
        elif "un-tone" in v_name or "untone" in v_name or color_mode == "sRGB":
            view_mode_idx = 1
        else:
            view_mode_idx = 0

        GL.glUniform1i(disp_sh.loc_display_mode, disp_mode_idx)
        GL.glUniform1i(disp_sh.loc_view_mode, view_mode_idx)
        GL.glUniform1i(disp_sh.loc_ocio_enabled, 1 if cm.ocio_enabled else 0)
        from usd_composer.renderer.textures import TextureManager
        ocio_lut_tid = TextureManager.get_ocio_lut_texture(cm) if (cm.ocio_enabled and view_mode_idx != 2 and color_mode != "Raw") else None
        if ocio_lut_tid and disp_sh.loc_ocio_lut3d != -1:
            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_3D, ocio_lut_tid)
            GL.glUniform1i(disp_sh.loc_ocio_lut3d, 2)
            GL.glUniform1i(disp_sh.loc_has_ocio_lut, 1)
        elif disp_sh.loc_has_ocio_lut != -1:
            GL.glUniform1i(disp_sh.loc_has_ocio_lut, 0)

        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit, tgt in ((2, GL.GL_TEXTURE_3D), (1, GL.GL_TEXTURE_2D), (0, GL.GL_TEXTURE_2D)):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(tgt, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)

        if target_fbo != self._gbuf_fbo and target_fbo != self._hdr_scene_fbo and target_fbo != 0:
            can_blit_depth = (target_fbo in (getattr(self, "_ldr_overlay_fbo", 0), getattr(self, "_ao_fbo", 0)))
            if can_blit_depth:
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._gbuf_fbo)
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target_fbo)
                GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _ensure_gtao_textures(self, ao_w: int, ao_h: int) -> bool:
        ao_w = max(1, int(ao_w))
        ao_h = max(1, int(ao_h))
        if getattr(self, "_gtao_tex", 0) and getattr(self, "_gtao_w", 0) == ao_w and getattr(self, "_gtao_h", 0) == ao_h:
            return True
        try:
            self._gtao_raw_tex = self._alloc_tex2d(getattr(self, "_gtao_raw_tex", 0), GL.GL_RGBA16F, ao_w, ao_h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._gtao_tmp_tex = self._alloc_tex2d(getattr(self, "_gtao_tmp_tex", 0), GL.GL_RGBA16F, ao_w, ao_h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._gtao_tex = self._alloc_tex2d(getattr(self, "_gtao_tex", 0), GL.GL_RGBA16F, ao_w, ao_h, GL.GL_RGBA, GL.GL_FLOAT, False)
            self._gtao_w = ao_w
            self._gtao_h = ao_h
            return True
        except Exception:
            return False

    def _run_xegtao_pass(self, full_w: int, full_h: int, proj_m4: np.ndarray, inv_proj: np.ndarray) -> bool:
        cs = self.xegtao_cs
        dn = self.xegtao_denoise_cs
        cs.init_gl()
        dn.init_gl()
        if not cs.is_valid or not dn.is_valid:
            return False
        half = bool(getattr(self, "ao_half_res", False))
        ao_w = max(1, (full_w + 1) >> 1) if half else max(1, full_w)
        ao_h = max(1, (full_h + 1) >> 1) if half else max(1, full_h)
        if not self._ensure_gtao_textures(ao_w, ao_h):
            return False

        is_ortho = 1 if abs(float(proj_m4[2, 3])) < 1e-5 else 0
        wg_x = (ao_w + 15) >> 4
        wg_y = (ao_h + 15) >> 4

        GL.glUseProgram(cs.program)
        GL.glBindImageTexture(0, self._gtao_raw_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_depth_tex)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_rt1)
        locs = cs.locs
        GL.glUniformMatrix4fv(locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
        GL.glUniformMatrix4fv(locs["u_proj"], 1, GL.GL_FALSE, proj_m4.ravel())
        GL.glUniform2i(locs["u_ao_size"], ao_w, ao_h)
        GL.glUniform2i(locs["u_full_size"], full_w, full_h)
        GL.glUniform1i(locs["u_is_ortho"], is_ortho)
        inv_mpu = 1.0 / max(1e-4, min(100.0, float(getattr(self, "stage_meters_per_unit", 1.0))))
        GL.glUniform1f(locs["u_ao_radius"], float(getattr(self, "ao_radius", 0.35)) * inv_mpu)
        GL.glUniform1f(locs["u_ao_intensity"], float(getattr(self, "ao_intensity", 1.0)))
        GL.glUniform1f(locs["u_ao_bias"], float(getattr(self, "ao_bias", 0.03)) * inv_mpu)
        if locs.get("u_frame_jitter", -1) != -1:
            if getattr(self, "quality_preset", "High") == "Draft":
                gtao_jit = 0.0
            else:
                gtao_idx = int(getattr(self, "_gtao_frame_idx", 0))
                self._gtao_frame_idx = (gtao_idx + 1) & 63
                gtao_jit = (gtao_idx * 0.61803398875) % 1.0
            GL.glUniform1f(locs["u_frame_jitter"], float(gtao_jit))
        GL.glDispatchCompute(wg_x, wg_y, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

        GL.glUseProgram(dn.program)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_depth_tex)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_rt1)
        GL.glUniform2i(dn.locs["u_ao_size"], ao_w, ao_h)
        if dn.locs.get("u_inv_proj", -1) != -1:
            GL.glUniformMatrix4fv(dn.locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)

        # Pass 1: Horizontal separable bilateral blur (_gtao_raw_tex -> _gtao_tmp_tex)
        GL.glBindImageTexture(0, self._gtao_tmp_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gtao_raw_tex)
        if dn.locs.get("u_blur_dir", -1) != -1:
            GL.glUniform2i(dn.locs["u_blur_dir"], 1, 0)
        GL.glDispatchCompute(wg_x, wg_y, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

        # Pass 2: Vertical separable bilateral blur (_gtao_tmp_tex -> _gtao_tex)
        GL.glBindImageTexture(0, self._gtao_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gtao_tmp_tex)
        if dn.locs.get("u_blur_dir", -1) != -1:
            GL.glUniform2i(dn.locs["u_blur_dir"], 0, 1)
        GL.glDispatchCompute(wg_x, wg_y, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
        GL.glBindImageTexture(0, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
        GL.glUseProgram(0)
        return True

    def _run_deferred_ssao_pass(self, full_w: int, full_h: int, proj_m4: np.ndarray, inv_proj: np.ndarray) -> bool:
        """Runs classic SSAOShader + bilateral SSAOBlurShader onto _gtao_tex (.a = ao, .rgb = 0) for Lookdev 'SSAO' mode."""
        self.ssao_shader.init_gl()
        self.ssao_blur_shader.init_gl()
        if not self.ssao_shader.is_valid or not self.ssao_blur_shader.is_valid:
            return False
        if not self._ensure_fullscreen_quad_vao():
            return False
        w = max(1, int(full_w))
        h = max(1, int(full_h))
        if not self._ensure_ao_fbo(w, h) or not self._ensure_gtao_textures(w, h):
            return False
        if not getattr(self, "_ssao_gtao_out_fbo", 0):
            self._ssao_gtao_out_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssao_gtao_out_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._gtao_tex, 0)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            return False

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_BLEND)
        GL.glViewport(0, 0, w, h)

        # Pass 1: Raw SSAO on G-Buffer depth
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_raw_fbo)
        GL.glUseProgram(self.ssao_shader.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_depth_tex)
        GL.glUniform1i(self.ssao_shader.loc_depth_tex, 0)
        GL.glUniformMatrix4fv(self.ssao_shader.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)
        GL.glUniform2f(self.ssao_shader.loc_texel_size, 1.0 / w, 1.0 / h)
        inv_mpu = 1.0 / max(1e-4, min(100.0, float(getattr(self, "stage_meters_per_unit", 1.0))))
        if self.ssao_shader.loc_ao_radius != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_radius, float(self.ao_radius) * inv_mpu)
        if self.ssao_shader.loc_ao_intensity != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_intensity, float(self.ao_intensity))
        if self.ssao_shader.loc_ao_bias != -1:
            GL.glUniform1f(self.ssao_shader.loc_ao_bias, float(self.ao_bias) * inv_mpu)
        if getattr(self.ssao_shader, "loc_frame_jitter", -1) != -1:
            use_tj = (
                bool(getattr(self, "enable_aa", True))
                and str(getattr(self, "aa_mode", "TAA")) == "TAA"
                and str(getattr(self, "quality_preset", "High")) != "Draft"
            )
            jitter = ((int(getattr(self, "_taa_frame_idx", 0)) % 16) * 0.61803398875) if use_tj else 0.0
            GL.glUniform1f(self.ssao_shader.loc_frame_jitter, float(jitter))
        GL.glBindVertexArray(self._ssao_quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Pass 2a: Horizontal bilateral blur -> _ao_blur_fbo
        bsh = self.ssao_blur_shader
        GL.glUseProgram(bsh.program)
        GL.glUniform2f(bsh.loc_texel_size, 1.0 / w, 1.0 / h)
        if bsh.loc_inv_proj != -1:
            GL.glUniformMatrix4fv(bsh.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_depth_tex)
        GL.glUniform1i(bsh.loc_depth_tex, 2)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_blur_fbo)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_raw_tex)
        GL.glUniform1i(bsh.loc_ao_tex, 1)
        if bsh.loc_blur_dir != -1:
            GL.glUniform2f(bsh.loc_blur_dir, 1.0, 0.0)
        if bsh.loc_composite != -1:
            GL.glUniform1i(bsh.loc_composite, 0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Pass 2b: Vertical bilateral blur -> _gtao_tex (.a = ao, .rgb = 0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssao_gtao_out_fbo)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ao_blur_tex)
        GL.glUniform1i(bsh.loc_ao_tex, 1)
        if bsh.loc_blur_dir != -1:
            GL.glUniform2f(bsh.loc_blur_dir, 0.0, 1.0)
        if bsh.loc_composite != -1:
            GL.glUniform1i(bsh.loc_composite, 2)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (GL.GL_TEXTURE2, GL.GL_TEXTURE1, GL.GL_TEXTURE0):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        return True

    def _ensure_gl3_buffers(self, w: int, h: int, ssgi_half: bool) -> bool:
        w = max(1, int(w))
        h = max(1, int(h))
        ssgi_w = max(1, (w + 1) >> 1) if ssgi_half else w
        ssgi_h = max(1, (h + 1) >> 1) if ssgi_half else h
        same_wh = (getattr(self, "_gl3_w", 0) == w and getattr(self, "_gl3_h", 0) == h)
        same_ssgi = (getattr(self, "_ssgi_w", 0) == ssgi_w and getattr(self, "_ssgi_h", 0) == ssgi_h)
        if getattr(self, "_hiz_depth_tex", 0) and same_wh and same_ssgi:
            return True
        try:
            # 1. Immutable mipmapped Hi-Z R32F depth pyramid (recreated on resize)
            if not same_wh:
                old_hiz = getattr(self, "_hiz_depth_tex", 0)
                if old_hiz:
                    try:
                        GL.glDeleteTextures(1, [old_hiz])
                    except Exception as _exc:
                        _LOGGER.debug("glDeleteTextures Hi-Z resize cleanup failed: %s", _exc)
                hiz_mips = 1 + int(math.floor(math.log2(max(w, h, 1))))
                hiz_tex = int(GL.glGenTextures(1))
                GL.glBindTexture(GL.GL_TEXTURE_2D, hiz_tex)
                GL.glTexStorage2D(GL.GL_TEXTURE_2D, hiz_mips, GL.GL_R32F, w, h)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST_MIPMAP_NEAREST)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
                self._hiz_depth_tex = hiz_tex
                self._hiz_mip_count = hiz_mips

                self._ssr_raw_tex = self._alloc_tex2d(getattr(self, "_ssr_raw_tex", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssr_tex = self._alloc_tex2d(getattr(self, "_ssr_tex", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssr_hist_tex = self._alloc_tex2d(getattr(self, "_ssr_hist_tex", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssr_depth_tex = self._alloc_tex2d(getattr(self, "_ssr_depth_tex", 0), GL.GL_R32F, w, h, GL.GL_RED, GL.GL_FLOAT, True)
                self._ssr_hist_depth_tex = self._alloc_tex2d(getattr(self, "_ssr_hist_depth_tex", 0), GL.GL_R32F, w, h, GL.GL_RED, GL.GL_FLOAT, True)
                self._ssr_hist_valid = False

                # Previous frame HDR pyramid + Scene Refraction Mip Snapshot + SSSS + Backface Depth
                for fbo_attr, tex_attr in (("_prev_hdr_fbo", "_prev_hdr_tex"), ("_refract_fbo", "_scene_refract_tex")):
                    if not getattr(self, fbo_attr, 0):
                        setattr(self, fbo_attr, int(GL.glGenFramebuffers(1)))
                    tid = self._alloc_tex2d(getattr(self, tex_attr, 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
                    setattr(self, tex_attr, tid)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, getattr(self, fbo_attr))
                    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tid, 0)
                self._hdr_max_mip = float(max(0, int(math.floor(math.log2(max(w, h, 1))))))

                # SSSS temporary + output FBO targeting _tex_diff_irrad
                if not getattr(self, "_ssss_tmp_fbo", 0):
                    self._ssss_tmp_fbo = int(GL.glGenFramebuffers(1))
                    self._ssss_out_fbo = int(GL.glGenFramebuffers(1))
                self._ssss_tmp_tex = self._alloc_tex2d(getattr(self, "_ssss_tmp_tex", 0), GL.GL_RGBA16F, w, h, GL.GL_RGBA, GL.GL_FLOAT, False)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssss_tmp_fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._ssss_tmp_tex, 0)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssss_out_fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_diff_irrad, 0)

                # Backface depth pre-pass FBO
                if not getattr(self, "_refract_backdepth_fbo", 0):
                    self._refract_backdepth_fbo = int(GL.glGenFramebuffers(1))
                self._refract_backdepth_tex = self._alloc_tex2d(
                    getattr(self, "_refract_backdepth_tex", 0),
                    GL.GL_DEPTH_COMPONENT32F, w, h, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, True,
                )
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._refract_backdepth_fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._refract_backdepth_tex, 0)
                GL.glDrawBuffer(GL.GL_NONE)
                GL.glReadBuffer(GL.GL_NONE)

                self._prev_hdr_valid = False
                self._ssgi_hist_valid = False
                self._gl3_w = w
                self._gl3_h = h

            if not same_ssgi or not getattr(self, "_ssgi_tex", 0):
                self._ssgi_raw_tex = self._alloc_tex2d(getattr(self, "_ssgi_raw_tex", 0), GL.GL_RGBA16F, ssgi_w, ssgi_h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssgi_tmp_tex = self._alloc_tex2d(getattr(self, "_ssgi_tmp_tex", 0), GL.GL_RGBA16F, ssgi_w, ssgi_h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssgi_tex = self._alloc_tex2d(getattr(self, "_ssgi_tex", 0), GL.GL_RGBA16F, ssgi_w, ssgi_h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssgi_hist_tex = self._alloc_tex2d(getattr(self, "_ssgi_hist_tex", 0), GL.GL_RGBA16F, ssgi_w, ssgi_h, GL.GL_RGBA, GL.GL_FLOAT, False)
                self._ssgi_depth_tex = self._alloc_tex2d(getattr(self, "_ssgi_depth_tex", 0), GL.GL_R32F, ssgi_w, ssgi_h, GL.GL_RED, GL.GL_FLOAT, True)
                self._ssgi_hist_depth_tex = self._alloc_tex2d(getattr(self, "_ssgi_hist_depth_tex", 0), GL.GL_R32F, ssgi_w, ssgi_h, GL.GL_RED, GL.GL_FLOAT, True)
                self._ssgi_hist_valid = False
                self._ssgi_w = ssgi_w
                self._ssgi_h = ssgi_h

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            return True
        except Exception as e:
            print(f"[GLPostFX GL3 Buffer Error]: {e}")
            return False

    def _run_hiz_depth_pass(self, full_w: int, full_h: int) -> bool:
        copy_cs = self.hiz_copy_cs
        ds_cs = self.hiz_ds_cs
        copy_cs.init_gl()
        ds_cs.init_gl()
        if not copy_cs.is_valid or not ds_cs.is_valid:
            return False

        # Mip 0 copy DEPTH32F -> R32F
        GL.glUseProgram(copy_cs.program)
        GL.glBindImageTexture(0, self._hiz_depth_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_depth_tex)
        GL.glUniform2i(copy_cs.loc_dst_size, full_w, full_h)
        GL.glDispatchCompute((full_w + 15) >> 4, (full_h + 15) >> 4, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

        # Conservative NPOT min-depth downsample chain
        GL.glUseProgram(ds_cs.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._hiz_depth_tex)
        src_w, src_h = full_w, full_h
        for mip in range(1, getattr(self, "_hiz_mip_count", 1)):
            dst_w = max(1, src_w >> 1)
            dst_h = max(1, src_h >> 1)
            GL.glBindImageTexture(0, self._hiz_depth_tex, mip, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
            GL.glUniform1i(ds_cs.loc_src_mip, mip - 1)
            GL.glUniform2i(ds_cs.loc_src_size, src_w, src_h)
            GL.glUniform2i(ds_cs.loc_dst_size, dst_w, dst_h)
            GL.glDispatchCompute((dst_w + 15) >> 4, (dst_h + 15) >> 4, 1)
            GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
            src_w, src_h = dst_w, dst_h
        GL.glBindImageTexture(0, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
        GL.glUseProgram(0)
        return True

    def _snapshot_hdr_mipmap(self, w: int, h: int, dst_fbo: int, dst_tex: int):
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._hdr_scene_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, dst_fbo)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, dst_tex)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def _run_ssr_ssgi_passes(
        self,
        full_w: int,
        full_h: int,
        proj_m4: np.ndarray,
        inv_proj: np.ndarray,
        inv_view: np.ndarray,
        prev_vp_arr: np.ndarray,
        use_ssr: bool,
        use_ssgi: bool,
    ) -> Tuple[bool, bool]:
        if not getattr(self, "_prev_hdr_valid", False):
            return False, False
        is_ortho = 1 if abs(float(proj_m4[2, 3])) < 1e-5 else 0
        ssr_ok = False
        ssgi_ok = False

        if use_ssr:
            sh = self.hiz_ssr_cs
            sdn = self.ssr_denoise_cs
            sh.init_gl()
            sdn.init_gl()
            if sh.is_valid and sdn.is_valid:
                GL.glUseProgram(sh.program)
                GL.glBindImageTexture(0, self._ssr_raw_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                for unit, tid in (
                    (0, self._gbuf_rt1),
                    (1, self._gbuf_depth_tex),
                    (2, self._hiz_depth_tex),
                    (3, self._prev_hdr_tex),
                ):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                locs = sh.locs
                GL.glUniformMatrix4fv(locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
                GL.glUniformMatrix4fv(locs["u_proj"], 1, GL.GL_FALSE, proj_m4.ravel())
                GL.glUniformMatrix4fv(locs["u_inv_view"], 1, GL.GL_FALSE, inv_view)
                GL.glUniformMatrix4fv(locs["u_prev_vp"], 1, GL.GL_FALSE, prev_vp_arr)
                GL.glUniform2i(locs["u_viewport_size"], full_w, full_h)
                GL.glUniform1i(locs["u_hiz_mip_count"], int(getattr(self, "_hiz_mip_count", 1)))
                GL.glUniform1f(locs["u_hdr_max_mip"], float(getattr(self, "_hdr_max_mip", 4.0)))
                GL.glUniform1i(locs["u_is_ortho"], is_ortho)
                GL.glUniform1f(locs["u_roughness_cutoff"], float(getattr(self, "ssr_roughness_cutoff", 0.65)))
                if locs.get("u_frame_jitter", -1) != -1:
                    if getattr(self, "quality_preset", "High") == "Draft" or getattr(self, "_effective_interactive_nav", False):
                        ssr_jit = 0.0
                    else:
                        ssr_jit = (int(getattr(self, "_ssr_frame_idx", 0)) * 0.61803398875) % 1.0
                    GL.glUniform1f(locs["u_frame_jitter"], float(ssr_jit))
                if locs.get("u_stage_meters_per_unit", -1) != -1:
                    GL.glUniform1f(locs["u_stage_meters_per_unit"], float(getattr(self, "stage_meters_per_unit", 1.0)))
                GL.glDispatchCompute((full_w + 15) >> 4, (full_h + 15) >> 4, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

                wg_x_full = (full_w + 15) >> 4
                wg_y_full = (full_h + 15) >> 4
                GL.glUseProgram(sdn.program)
                GL.glBindImageTexture(0, self._ssr_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                GL.glBindImageTexture(1, self._ssr_depth_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
                for unit, tid in (
                    (0, self._ssr_raw_tex),
                    (1, self._ssr_hist_tex),
                    (2, self._gbuf_depth_tex),
                    (3, self._gbuf_rt1),
                    (4, self._gbuf_rt4_vel),
                    (5, self._ssr_hist_depth_tex),
                ):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                sdn_locs = sdn.locs
                GL.glUniform2i(sdn_locs["u_viewport_size"], full_w, full_h)
                GL.glUniform1i(sdn_locs["u_has_history"], 1 if getattr(self, "_ssr_hist_valid", False) else 0)
                if sdn_locs.get("u_inv_proj", -1) != -1:
                    GL.glUniformMatrix4fv(sdn_locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
                GL.glDispatchCompute(wg_x_full, wg_y_full, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

                if hasattr(GL, "glCopyImageSubData"):
                    GL.glCopyImageSubData(
                        self._ssr_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        self._ssr_hist_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        full_w, full_h, 1,
                    )
                    GL.glCopyImageSubData(
                        self._ssr_depth_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        self._ssr_hist_depth_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        full_w, full_h, 1,
                    )
                    self._ssr_hist_valid = True
                    self._ssr_frame_idx = (int(getattr(self, "_ssr_frame_idx", 0)) + 1) % 1024
                GL.glBindImageTexture(1, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
                ssr_ok = True

        if use_ssgi:
            gsh = self.ssgi_cs
            dsh = self.ssgi_denoise_cs
            ash = self.ssgi_atrous_cs
            gsh.init_gl()
            dsh.init_gl()
            ash.init_gl()
            if gsh.is_valid and dsh.is_valid and ash.is_valid:
                sw = int(getattr(self, "_ssgi_w", full_w))
                sh_h = int(getattr(self, "_ssgi_h", full_h))
                wg_x = (sw + 15) >> 4
                wg_y = (sh_h + 15) >> 4
                mpu = float(getattr(self, "stage_meters_per_unit", 1.0))

                GL.glUseProgram(gsh.program)
                GL.glBindImageTexture(0, self._ssgi_raw_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                for unit, tid in (
                    (0, self._gbuf_rt1),
                    (1, self._gbuf_depth_tex),
                    (2, self._hiz_depth_tex),
                    (3, self._prev_hdr_tex),
                ):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                locs = gsh.locs
                GL.glUniformMatrix4fv(locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
                GL.glUniformMatrix4fv(locs["u_proj"], 1, GL.GL_FALSE, proj_m4.ravel())
                GL.glUniformMatrix4fv(locs["u_inv_view"], 1, GL.GL_FALSE, inv_view)
                GL.glUniformMatrix4fv(locs["u_prev_vp"], 1, GL.GL_FALSE, prev_vp_arr)
                GL.glUniform2i(locs["u_ssgi_size"], sw, sh_h)
                GL.glUniform2i(locs["u_full_size"], full_w, full_h)
                GL.glUniform1f(locs["u_hdr_max_mip"], float(getattr(self, "_hdr_max_mip", 4.0)))
                GL.glUniform1i(locs["u_is_ortho"], is_ortho)
                if locs.get("u_frame_jitter", -1) != -1:
                    GL.glUniform1f(locs["u_frame_jitter"], float(getattr(self, "_ssgi_frame_idx", 0) % 16))
                if locs.get("u_stage_meters_per_unit", -1) != -1:
                    GL.glUniform1f(locs["u_stage_meters_per_unit"], mpu)
                GL.glDispatchCompute(wg_x, wg_y, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

                # Pass 2: Pre-spatial progressive temporal accumulation into _ssgi_tmp_tex
                ssgi_fidx = int(getattr(self, "_ssgi_frame_idx", 0))
                GL.glUseProgram(dsh.program)
                GL.glBindImageTexture(0, self._ssgi_tmp_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                GL.glBindImageTexture(1, self._ssgi_depth_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)
                for unit, tid in (
                    (0, self._ssgi_raw_tex),
                    (1, self._ssgi_hist_tex),
                    (2, self._gbuf_depth_tex),
                    (3, self._gbuf_rt1),
                    (4, self._gbuf_rt4_vel),
                    (5, self._ssgi_hist_depth_tex),
                ):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                dlocs = dsh.locs
                GL.glUniform2i(dlocs["u_ssgi_size"], sw, sh_h)
                GL.glUniform1i(dlocs["u_has_history"], 1 if getattr(self, "_ssgi_hist_valid", False) else 0)
                if dlocs.get("u_frame_idx", -1) != -1:
                    GL.glUniform1i(dlocs["u_frame_idx"], ssgi_fidx)
                if dlocs.get("u_inv_proj", -1) != -1:
                    GL.glUniformMatrix4fv(dlocs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
                GL.glDispatchCompute(wg_x, wg_y, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

                # Store un-blurred temporal accumulation into history (never feed spatial blur into history)
                if hasattr(GL, "glCopyImageSubData"):
                    GL.glCopyImageSubData(
                        self._ssgi_tmp_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        self._ssgi_hist_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        sw, sh_h, 1,
                    )
                    GL.glCopyImageSubData(
                        self._ssgi_depth_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        self._ssgi_hist_depth_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                        sw, sh_h, 1,
                    )
                    self._ssgi_hist_valid = True
                    self._ssgi_frame_idx = (ssgi_fidx + 1) % 1024
                GL.glBindImageTexture(1, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_R32F)

                # Pass 3: 3-pass edge-aware A-Trous wavelet filter (step = 1, 2, 4) -> final in _ssgi_tex
                GL.glUseProgram(ash.program)
                alocs = ash.locs
                GL.glUniform2i(alocs["u_ssgi_size"], sw, sh_h)
                if alocs.get("u_stage_meters_per_unit", -1) != -1:
                    GL.glUniform1f(alocs["u_stage_meters_per_unit"], mpu)
                if alocs.get("u_inv_proj", -1) != -1:
                    GL.glUniformMatrix4fv(alocs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
                for unit, tid in ((1, self._gbuf_depth_tex), (2, self._gbuf_rt1)):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                ping_pong = (
                    (1, self._ssgi_tmp_tex, self._ssgi_tex),
                    (2, self._ssgi_tex, self._ssgi_tmp_tex),
                    (4, self._ssgi_tmp_tex, self._ssgi_tex),
                )
                for step_sz, src_tex, dst_tex in ping_pong:
                    GL.glBindImageTexture(0, dst_tex, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, src_tex)
                    GL.glUniform1i(alocs["u_step_size"], step_sz)
                    GL.glDispatchCompute(wg_x, wg_y, 1)
                    GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
                ssgi_ok = True

        GL.glBindImageTexture(0, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
        GL.glUseProgram(0)
        return ssr_ok, ssgi_ok

    def _run_ssss_pass(self, w: int, h: int, proj_m4: np.ndarray, inv_proj: np.ndarray):
        sh = self.ssss_shader
        sh.init_gl()
        if not sh.is_valid or not self._ensure_fullscreen_quad_vao():
            return
        if not getattr(self, "_ssss_tmp_fbo", 0) or not getattr(self, "_ssss_out_fbo", 0):
            return
        is_ortho = 1 if abs(float(proj_m4[2, 3])) < 1e-5 else 0
        locs = sh.locs
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(sh.program)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._material_ssbo._ssbo)
        GL.glUniformMatrix4fv(locs["u_proj"], 1, GL.GL_FALSE, proj_m4.ravel())
        GL.glUniformMatrix4fv(locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
        GL.glUniform2f(locs["u_texel_size"], 1.0 / max(w, 1), 1.0 / max(h, 1))
        GL.glUniform1i(locs["u_is_ortho"], is_ortho)
        inv_mpu = 1.0 / max(1e-4, min(100.0, float(getattr(self, "stage_meters_per_unit", 1.0))))
        GL.glUniform1f(locs["u_sss_world_scale"], float(getattr(self, "ssss_world_scale", 0.04)) * inv_mpu)

        for unit, tid in ((1, self._gbuf_rt2), (2, self._gbuf_rt3_id), (3, self._gbuf_depth_tex)):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)

        GL.glBindVertexArray(self._ssao_quad_vao)

        # Horizontal pass: _tex_diff_irrad -> _ssss_tmp_fbo
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssss_tmp_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_diff_irrad)
        GL.glUniform2f(locs["u_blur_dir"], 1.0, 0.0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Vertical pass: _ssss_tmp_tex -> _ssss_out_fbo (_tex_diff_irrad)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ssss_out_fbo)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._ssss_tmp_tex)
        GL.glUniform2f(locs["u_blur_dir"], 0.0, 1.0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (3, 2, 1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def release_lookdev_buffers(self):
        """Frees all Deferred/HDR/Bloom/TAA/HiZ/SSR/SSGI/GTAO/MSAA/LDR-overlay GL buffers; recreated lazily on next frame."""
        fbos = []
        for attr in (
            "_ao_fbo", "_ao_raw_fbo", "_ao_blur_fbo", "_ssao_gtao_out_fbo",
            "_outline_fbo", "_msaa_fbo", "_ldr_overlay_fbo", "_aa_fbo",
            "_gbuf_fbo", "_hdr_scene_fbo", "_taa_hist_fbo", "_taa_out_fbo",
            "_prev_hdr_fbo", "_refract_fbo", "_ssss_tmp_fbo", "_ssss_out_fbo",
            "_refract_backdepth_fbo",
        ):
            v = int(getattr(self, attr, 0) or 0)
            if v:
                fbos.append(v)
                setattr(self, attr, 0)
        for list_attr in ("_bloom_ds_fbos", "_bloom_up_fbos"):
            lst = getattr(self, list_attr, None)
            if lst:
                fbos.extend(int(x) for x in lst if x)
                setattr(self, list_attr, [])
        if fbos:
            try:
                GL.glDeleteFramebuffers(len(fbos), fbos)
            except Exception as _exc:
                _LOGGER.debug("glDeleteFramebuffers LookDev release failed: %s", _exc)

        rbos = []
        for attr in ("_msaa_color_rb", "_msaa_depth_rb"):
            v = int(getattr(self, attr, 0) or 0)
            if v:
                rbos.append(v)
                setattr(self, attr, 0)
        if rbos:
            try:
                GL.glDeleteRenderbuffers(len(rbos), rbos)
            except Exception as _exc:
                _LOGGER.debug("glDeleteRenderbuffers LookDev release failed: %s", _exc)

        texs = []
        for attr in (
            "_ao_color_tex", "_ao_depth_tex", "_ao_raw_tex", "_ao_blur_tex",
            "_outline_mask_tex", "_ldr_overlay_tex", "_ldr_overlay_depth_tex",
            "_aa_color_tex", "_gbuf_rt0", "_gbuf_rt1", "_gbuf_rt2", "_gbuf_rt3_id",
            "_gbuf_rt4_vel", "_tex_spec_emissive", "_tex_diff_irrad",
            "_tex_hdr_scene", "_gbuf_depth_tex", "_taa_hist_tex", "_taa_out_tex",
            "_gtao_raw_tex", "_gtao_tmp_tex", "_gtao_tex", "_hiz_depth_tex",
            "_ssr_raw_tex", "_ssr_tex", "_ssr_hist_tex", "_ssr_depth_tex", "_ssr_hist_depth_tex",
            "_prev_hdr_tex", "_scene_refract_tex", "_ssss_tmp_tex",
            "_refract_backdepth_tex", "_ssgi_raw_tex", "_ssgi_tmp_tex", "_ssgi_tex", "_ssgi_hist_tex",
            "_ssgi_depth_tex", "_ssgi_hist_depth_tex",
        ):
            v = int(getattr(self, attr, 0) or 0)
            if v:
                texs.append(v)
                setattr(self, attr, 0)
        for list_attr in ("_bloom_ds_texs", "_bloom_up_texs"):
            lst = getattr(self, list_attr, None)
            if lst:
                texs.extend(int(x) for x in lst if x)
                setattr(self, list_attr, [])
        if texs:
            try:
                GL.glDeleteTextures(texs)
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures LookDev release failed: %s", _exc)

        ssbos = []
        for attr in ("_cluster_grid_ssbo", "_cluster_index_ssbo"):
            v = int(getattr(self, attr, 0) or 0)
            if v:
                ssbos.append(v)
                setattr(self, attr, 0)
        if ssbos:
            try:
                GL.glDeleteBuffers(len(ssbos), ssbos)
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers LookDev release failed: %s", _exc)

        for dim_attr in (
            "_ao_w", "_ao_h", "_outline_w", "_outline_h",
            "_msaa_w", "_msaa_h", "_msaa_samples_alloc",
            "_ldr_overlay_w", "_ldr_overlay_h", "_aa_w", "_aa_h",
            "_gbuf_w", "_gbuf_h", "_taa_w", "_taa_h",
            "_gtao_w", "_gtao_h", "_gl3_w", "_gl3_h",
            "_ssgi_w", "_ssgi_h", "_cluster_capacity",
        ):
            if hasattr(self, dim_attr):
                setattr(self, dim_attr, 0)
        self._prev_hdr_valid = False
        self._taa_hist_valid = False
        self._ssgi_hist_valid = False
        self._ssr_hist_valid = False
