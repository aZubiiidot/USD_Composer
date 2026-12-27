"""Static shadow atlas caching and multi-light shadow map pass."""

from __future__ import annotations
import ctypes
import logging
import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from OpenGL import GL
from pxr import Gf

_LOGGER = logging.getLogger(__name__)

from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.math_culling import extract_frustum_planes, batch_frustum_cull


class GLShadowMixin:
    """Mixin providing 2x2 Shadow Atlas management and static shadow caching for UsdStageGLRenderer."""

    def invalidate_shadow_cache(self):
        self._shadow_cache_sig = None
        self._shadow_cache_result = None
        self._shadow_last_sig = None
        self._shadow_last_result = None
        self._shadow_active_aabb_sig = None
        self._shadow_active_aabb_val = None

    def _get_active_scene_aabb(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Computes and caches active-scene world AABB/center/radius by scene/xform/purpose/mute revision."""
        has_bboxes = (
            self._bbox_mins is not None
            and self._bbox_maxs is not None
            and len(self._bbox_mins) == len(self.batches)
        )
        aabb_sig = (
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            tuple(sorted(self.active_purposes)),
            tuple(sorted(self.locally_muted_prims)),
            len(self.batches),
            has_bboxes,
        )
        cached_val = getattr(self, "_shadow_active_aabb_val", None)
        if aabb_sig == getattr(self, "_shadow_active_aabb_sig", None) and cached_val is not None:
            self._shadow_aabb_cache_hits = getattr(self, "_shadow_aabb_cache_hits", 0) + 1
            return cached_val

        self._shadow_aabb_cache_misses = getattr(self, "_shadow_aabb_cache_misses", 0) + 1
        if has_bboxes and hasattr(self, "_get_active_unmuted_mask"):
            act_mask = self._get_active_unmuted_mask()
            if act_mask is not None and len(act_mask) == len(self.batches) and np.any(act_mask):
                s_min = np.min(self._bbox_mins[act_mask], axis=0).astype(np.float32)
                s_max = np.max(self._bbox_maxs[act_mask], axis=0).astype(np.float32)
            elif act_mask is not None and len(act_mask) == len(self.batches):
                s_min = np.array([-10.0, -10.0, -10.0], dtype=np.float32)
                s_max = np.array([10.0, 10.0, 10.0], dtype=np.float32)
            else:
                has_bboxes = False
        if not (has_bboxes and hasattr(self, "_get_active_unmuted_mask")):
            active_mins = []
            active_maxs = []
            for idx, b in enumerate(self.batches):
                if b.purpose not in self.active_purposes or self._is_batch_locally_muted(b):
                    continue
                if has_bboxes:
                    active_mins.append(self._bbox_mins[idx])
                    active_maxs.append(self._bbox_maxs[idx])
                else:
                    active_mins.append(b.world_bbox_min)
                    active_maxs.append(b.world_bbox_max)
            if active_mins:
                s_min = np.min(np.asarray(active_mins, dtype=np.float32), axis=0)
                s_max = np.max(np.asarray(active_maxs, dtype=np.float32), axis=0)
            else:
                s_min = np.array([-10.0, -10.0, -10.0], dtype=np.float32)
                s_max = np.array([10.0, 10.0, 10.0], dtype=np.float32)
        s_center = (s_min + s_max) * 0.5
        s_radius = max(float(np.linalg.norm(s_max - s_min) * 0.5), 0.05)
        res = (s_min, s_max, s_center, s_radius)
        self._shadow_active_aabb_sig = aabb_sig
        self._shadow_active_aabb_val = res
        return res

    def _cleanup_shadow_atlas_handles(self):
        if getattr(self, "_shadow_fbo", 0):
            try:
                GL.glDeleteFramebuffers(1, [int(self._shadow_fbo)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteFramebuffers shadow atlas cleanup failed: %s", _exc)
            self._shadow_fbo = 0
        if getattr(self, "_shadow_tex", 0):
            try:
                GL.glDeleteTextures([int(self._shadow_tex)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures shadow atlas cleanup failed: %s", _exc)
            self._shadow_tex = 0
        self._shadow_atlas_alloc_size = 0

    def _ensure_shadow_atlas(self) -> bool:
        sz = max(512, int(getattr(self, "shadow_map_size", 2048)))
        if self._shadow_fbo and self._shadow_tex and self._shadow_atlas_alloc_size == sz:
            return True
        try:
            if not self._shadow_fbo:
                self._shadow_fbo = int(GL.glGenFramebuffers(1))
            if not self._shadow_tex:
                self._shadow_tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, sz, sz, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._shadow_fbo)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._shadow_tex, 0)
            GL.glDrawBuffer(GL.GL_NONE)
            GL.glReadBuffer(GL.GL_NONE)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._shadow_atlas_alloc_size = sz
                self._shadow_cache_sig = None
                return True
            self._cleanup_shadow_atlas_handles()
            return False
        except Exception as _exc:
            _LOGGER.warning("Shadow atlas allocation failed (%d): %s", sz, _exc)
            for bind_fn, target in ((GL.glBindFramebuffer, GL.GL_FRAMEBUFFER), (GL.glBindTexture, GL.GL_TEXTURE_2D)):
                try:
                    bind_fn(target, 0)
                except Exception as _clean_exc:
                    _LOGGER.debug("Shadow atlas bind cleanup failed: %s", _clean_exc)
            self._cleanup_shadow_atlas_handles()
            return False

    def _compute_light_vp_matrix(
        self,
        ltype: int,
        pos,
        direction,
        scene_min: np.ndarray,
        scene_max: np.ndarray,
        scene_center: np.ndarray,
        scene_radius: float,
        tile_sz: int = 1024,
        light_size: Tuple[float, float] = (0.5, 0.0),
        is_dome_virtual: bool = False,
    ) -> Tuple[Optional[np.ndarray], float, Tuple[float, float, float, float]]:
        default_pcss = (0.1, 50.0, 0.01, 1.0 if ltype == 0 else 0.0)
        if ltype < 0:
            return None, 0.005, default_pcss
        up_hint = Gf.Vec3d(0, 0, 1) if self.stage_up_axis == "Z" else Gf.Vec3d(0, 1, 0)
        if ltype == 0:
            ldir = Gf.Vec3d(float(direction[0]), float(direction[1]), float(direction[2]))
            if ldir.GetLength() < 1e-6:
                return None, 0.005, default_pcss
            ldir.Normalize()
            if abs(Gf.Dot(ldir, up_hint)) > 0.98:
                up_hint = Gf.Vec3d(1, 0, 0)
            sc = Gf.Vec3d(float(scene_center[0]), float(scene_center[1]), float(scene_center[2]))
            eye0 = sc - ldir * (scene_radius * 1.5)
            lv0 = Gf.Matrix4d().SetLookAt(eye0, sc, up_hint)
            # Project active scene AABB corners into light view space for tight ortho fit + texel snapping
            xs = [float(scene_min[0]), float(scene_max[0])]
            ys = [float(scene_min[1]), float(scene_max[1])]
            zs = [float(scene_min[2]), float(scene_max[2])]
            lpts = np.array([
                list(lv0.Transform(Gf.Vec3d(x, y, z)))
                for x in xs for y in ys for z in zs
            ], dtype=np.float64)
            lmin = lpts.min(axis=0)
            lmax = lpts.max(axis=0)
            hx = max(float(lmax[0] - lmin[0]) * 0.55, 0.5)
            hy = max(float(lmax[1] - lmin[1]) * 0.55, 0.5)
            r = max(hx, hy, 1.0)
            world_texel = (2.0 * r) / float(max(tile_sz, 256))
            cx = round(float(lmin[0] + lmax[0]) * 0.5 / world_texel) * world_texel
            cy = round(float(lmin[1] + lmax[1]) * 0.5 / world_texel) * world_texel
            # Light view looks down -Z so objects in front have negative z
            z_span = max(float(lmax[2] - lmin[2]), 1.0)
            n = 0.1
            f = max(z_span + scene_radius * 2.0, 10.0)
            # Shift eye back in world space cleanly with snapped center offset
            inv_lv0 = lv0.GetInverse()
            snapped_focus = inv_lv0.Transform(Gf.Vec3d(cx, cy, float(lmax[2]) + scene_radius * 0.75))
            lv = Gf.Matrix4d().SetLookAt(snapped_focus, snapped_focus + ldir, up_hint)
            ortho = np.array([
                [1.0 / r, 0.0, 0.0, 0.0],
                [0.0, 1.0 / r, 0.0, 0.0],
                [0.0, 0.0, -2.0 / (f - n), 0.0],
                [0.0, 0.0, -(f + n) / (f - n), 1.0],
            ], dtype=np.float32)
            lv_arr = np.array(lv, dtype=np.float32)
            vp_mat = np.ascontiguousarray(lv_arr @ ortho, dtype=np.float32)
            if is_dome_virtual:
                sun_tan = 0.032
            else:
                half_ang_rad = math.radians(max(float(light_size[0]), 0.0) * 0.5)
                sun_tan = max(0.0005, min(0.25, math.tan(half_ang_rad) * 2.5))
            light_uv_spread = (sun_tan / (2.0 * r)) * 0.5
            return vp_mat, float(world_texel), (n, f, float(light_uv_spread), 1.0)

        eye = Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]))
        ldir = Gf.Vec3d(float(direction[0]), float(direction[1]), float(direction[2]))
        if ldir.GetLength() < 1e-6:
            tgt = Gf.Vec3d(float(scene_center[0]), float(scene_center[1]), float(scene_center[2]))
        else:
            ldir.Normalize()
            tgt = eye + ldir * max(scene_radius, 10.0)
        fwd = tgt - eye
        if fwd.GetLength() < 1e-5:
            return None, 0.005, default_pcss
        fwd.Normalize()
        if abs(Gf.Dot(fwd, up_hint)) > 0.98:
            up_hint = Gf.Vec3d(1, 0, 0)
        lv = Gf.Matrix4d().SetLookAt(eye, tgt, up_hint)
        fr = Gf.Frustum()
        fov = 145.0 if ltype in (2, 3) else 105.0
        # Fixed small near plane (0.05 .. 0.2) prevents clipping near lights & stabilizes PCSS
        near_p = max(0.05, min(0.20, scene_radius * 0.015))
        far_p = max(scene_radius * 4.5, 2.0)
        fr.SetPerspective(fov, 1.0, near_p, far_p)
        lp = np.array(fr.ComputeProjectionMatrix(), dtype=np.float32)
        lv_arr = np.array(lv, dtype=np.float32)
        tan_half = float(np.tan(np.radians(fov * 0.5)))
        light_rad = max(float(light_size[0]), float(light_size[1]), 0.15) * (0.5 if ltype == 2 else 1.0)
        light_uv_spread = (light_rad / max(2.0 * tan_half, 1e-4)) * 0.5
        world_texel = (scene_radius * 2.0) / float(max(tile_sz, 256))
        return np.ascontiguousarray(lv_arr @ lp, dtype=np.float32), float(world_texel), (float(near_p), float(far_p), float(light_uv_spread), 0.0)

    def _render_shadow_pass(
        self,
        eye_pos: Gf.Vec3d,
        prev_fbo: int,
        vp_rect,
        override_lights: Optional[Tuple[List[Any], bool]] = None,
    ) -> Tuple[List[int], List[np.ndarray], List[float], List[Tuple[float, float, float, float]]]:
        has_shadow = [0, 0, 0, 0]
        light_vps = [np.eye(4, dtype=np.float32) for _ in range(4)]
        shadow_texel_world = [0.005, 0.005, 0.005, 0.005]
        shadow_pcss_params: List[Tuple[float, float, float, float]] = [(0.1, 50.0, 0.01, 1.0) for _ in range(4)]
        self._shadow_slot_light_indices = [-1, -1, -1, -1]
        if not self.enable_shadows or not self.shadow_shader.is_valid or not self.batches:
            return has_shadow, light_vps, shadow_texel_world, shadow_pcss_params
        if not self._ensure_shadow_atlas():
            return has_shadow, light_vps, shadow_texel_world, shadow_pcss_params

        light_specs: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float], float, bool]] = []
        is_dynamic_headlight = False
        scene_aabb: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = None
        if self.lighting_mode == "Headlight":
            is_dynamic_headlight = True
            scene_aabb = self._get_active_scene_aabb()
            s_center = scene_aabb[2]
            e_dir = (s_center[0] - float(eye_pos[0]), s_center[1] - float(eye_pos[1]), s_center[2] - float(eye_pos[2]))
            light_specs.append((0, (0.0, 0.0, 0.0), e_dir, (0.5, 0.5), 180.0, False))
            self._shadow_slot_light_indices = [0, -1, -1, -1]
        elif self.lighting_mode in ("Scene Lights", "Default Lights"):
            if override_lights is not None:
                eff_lights, eff_authored = override_lights
            else:
                eff_lights, eff_authored, _, _ = self._get_effective_lights()
            if not eff_authored:
                is_dynamic_headlight = True
                scene_aabb = self._get_active_scene_aabb()
                s_center = scene_aabb[2]
                e_dir = (s_center[0] - float(eye_pos[0]), s_center[1] - float(eye_pos[1]), s_center[2] - float(eye_pos[2]))
                light_specs.append((0, (0.0, 0.0, 0.0), e_dir, (0.5, 0.5), 180.0, False))
                self._shadow_slot_light_indices = [0, -1, -1, -1]
            else:
                ex, ey, ez = float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2])
                candidates = []
                for idx, sl in enumerate(eff_lights):
                    if not bool(getattr(sl, "cast_shadows", True)):
                        continue
                    col = getattr(sl, "color", (1.0, 1.0, 1.0))
                    max_c = max(float(col[0]), float(col[1]), float(col[2]), 0.0)
                    eff_int = max_c * max(float(getattr(sl, "intensity", 0.0)), 0.0)
                    if eff_int <= 1e-6:
                        continue
                    is_dv = bool(getattr(sl, "is_dome_virtual", False))
                    if int(getattr(sl, "light_type", 0)) == 0:
                        score = (1e9 if not is_dv else 5e8) * max(eff_int, 1e-3)
                    else:
                        lp = sl.position
                        dx = float(lp[0]) - ex
                        dy = float(lp[1]) - ey
                        dz = float(lp[2]) - ez
                        d2 = max(dx * dx + dy * dy + dz * dz, 1.0)
                        score = eff_int / d2
                    candidates.append((score, -idx, idx, sl))
                candidates.sort(reverse=True)
                slot_indices = [-1, -1, -1, -1]
                for slot_i, (_, _, idx, sl) in enumerate(candidates[:4]):
                    l_sz = tuple(getattr(sl, "size", (0.5, 0.5)))
                    c_ang = float(getattr(sl, "cone_angle", 180.0))
                    is_dv = bool(getattr(sl, "is_dome_virtual", False))
                    light_specs.append((sl.light_type, sl.position, sl.direction, (float(l_sz[0]), float(l_sz[1])), c_ang, is_dv))
                    slot_indices[slot_i] = idx
                self._shadow_slot_light_indices = slot_indices

        if not light_specs:
            return has_shadow, light_vps, shadow_texel_world, shadow_pcss_params

        sz = max(512, int(getattr(self, "shadow_map_size", 2048)))
        texel_factor = float(getattr(self, "shadow_texel_cull_factor", 1.5))
        freeze_lights_key = () if is_dynamic_headlight else tuple(
            (
                int(lt),
                tuple(round(float(v), 5) for v in lp),
                tuple(round(float(v), 5) for v in ld),
                tuple(round(float(v), 4) for v in lsz),
                round(float(ca), 3),
                bool(dv),
            )
            for lt, lp, ld, lsz, ca, dv in light_specs[:4]
        )
        freeze_key = (
            sz,
            int(self._shadow_tex),
            self.lighting_mode,
            bool(is_dynamic_headlight),
            bool(getattr(self, "show_textures", True)),
            self.stage_up_axis,
            tuple(sorted(self.active_purposes)),
            tuple(sorted(self.locally_muted_prims)),
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            len(self.batches),
            freeze_lights_key,
        )
        eff_nav = (
            self._resolve_effective_interactive_nav()
            if hasattr(self, "_resolve_effective_interactive_nav")
            else (bool(getattr(self, "interactive_nav", False)) and bool(getattr(self, "enable_interactive_fast", True)))
        )
        if (
            eff_nav
            and self._shadow_tex
            and getattr(self, "_shadow_last_result", None) is not None
            and getattr(self, "_shadow_last_sig", None) == freeze_key
        ):
            self._shadow_freeze_hits = getattr(self, "_shadow_freeze_hits", 0) + 1
            return self._shadow_last_result

        headlight_eye_key = (
            (
                round(float(eye_pos[0]), 2),
                round(float(eye_pos[1]), 2),
                round(float(eye_pos[2]), 2),
            )
            if is_dynamic_headlight
            else ()
        )
        cache_sig = (
            sz,
            round(texel_factor, 4),
            self.lighting_mode,
            bool(is_dynamic_headlight),
            bool(getattr(self, "show_textures", True)),
            self.stage_up_axis,
            tuple(sorted(self.active_purposes)),
            tuple(sorted(self.locally_muted_prims)),
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            len(self.batches),
            freeze_lights_key,
            headlight_eye_key,
        )
        cached = getattr(self, "_shadow_cache_result", None)
        if cache_sig == getattr(self, "_shadow_cache_sig", None) and cached is not None:
            self._shadow_cache_hits = getattr(self, "_shadow_cache_hits", 0) + 1
            self._shadow_last_sig = freeze_key
            self._shadow_last_result = cached
            return cached

        if scene_aabb is None:
            scene_aabb = self._get_active_scene_aabb()
        s_min, s_max, s_center, s_radius = scene_aabb

        self._ensure_mega_vbo()
        if hasattr(self, "_ensure_material_ssbo"):
            self._ensure_material_ssbo()
        mega_active = bool(self._mega_groups and self._mega_vao_smooth)
        mega_opaque_set = getattr(self, "_mega_opaque_set", self._mega_batch_set)
        mega_all_set = getattr(self, "_mega_batch_set", mega_opaque_set)
        mega_excl = self._mega_excluded

        if hasattr(self, "_ensure_persistent_static_groups"):
            self._ensure_persistent_static_groups(mega_active, mega_opaque_set, mega_excl)
        if hasattr(self, "_ensure_inst_mega_buckets"):
            self._ensure_inst_mega_buckets(mega_active, mega_opaque_set, mega_excl)

        inst_mega_buckets = getattr(self, "_inst_mega_buckets", {}) or {}
        inst_mega_batches = getattr(self, "_inst_mega_member_batches", set()) or set()
        inst_mega_sg_set = getattr(self, "_inst_mega_member_sgs", set()) or set()
        inst_mega_sg_batch_indices: set = set()
        if inst_mega_sg_set:
            for sg in (getattr(self, "_static_group_list", None) or ()):
                if getattr(sg, "cull_key", None) in inst_mega_sg_set:
                    inst_mega_sg_batch_indices.update(getattr(sg, "member_indices", ()))

        use_shadow_ssbo_cutout = bool(
            getattr(self, "_material_ssbo", None) is not None
            and getattr(self.shadow_shader, "loc_use_vertex_mat_id", -1) != -1
        )
        mega_skip_set = mega_all_set if use_shadow_ssbo_cutout else mega_opaque_set

        fallback_groups: Dict[Tuple, List[RenderPrimBatch]] = {}
        for idx, b in enumerate(self.batches):
            if b.purpose not in self.active_purposes or self._is_batch_locally_muted(b):
                continue
            if self._is_batch_translucent(b):
                continue
            if mega_active and idx in mega_skip_set and idx not in mega_excl:
                continue
            if id(b) in inst_mega_batches or idx in inst_mega_sg_batch_indices:
                continue
            gpu_buf = self._ensure_batch_gpu_buffers(b)
            if gpu_buf and gpu_buf.vao_smooth:
                is_cut = bool(getattr(b, "alpha_cutout", False))
                op_path = getattr(b, "opacity_tex_path", None) if is_cut else None
                df_path = getattr(b, "diffuse_tex_path", None) if (is_cut and not op_path) else None
                b_op = round(float(getattr(b, "opacity", 1.0)), 4) if is_cut else 1.0
                gkey = (id(gpu_buf), is_cut, op_path, df_path, b_op)
                fallback_groups.setdefault(gkey, []).append(b)

        tile_sz = sz // 2
        tile_coords = [(0, 0), (tile_sz, 0), (0, tile_sz), (tile_sz, tile_sz)]
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._shadow_fbo)
        GL.glViewport(0, 0, sz, sz)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(2.0, 4.0)
        sh = self.shadow_shader
        GL.glUseProgram(sh.program)
        if getattr(sh, "loc_show_textures", -1) != -1:
            GL.glUniform1i(sh.loc_show_textures, 1 if getattr(self, "show_textures", True) else 0)

        from usd_composer.renderer.textures import TextureManager

        has_aabbs = (
            self._bbox_mins is not None
            and self._bbox_maxs is not None
            and len(self._bbox_mins) == len(self.batches)
        )
        bbox_centers = 0.5 * (self._bbox_mins + self._bbox_maxs) if has_aabbs else None
        bbox_radii = 0.5 * np.linalg.norm(self._bbox_maxs - self._bbox_mins, axis=1) if has_aabbs else None
        batch_idx_map = {id(b): idx for idx, b in enumerate(self.batches)} if has_aabbs else {}
        shadow_cull_stats = {
            "lights": 0,
            "total_draws": 0,
            "culled_draws": 0,
            "texel_culled_draws": 0,
            "drawn_draws": 0,
        }
        eye_4x4 = np.eye(4, dtype=np.float32)

        for li, (ltype, lpos, ldir, lsz, _ca, is_dv) in enumerate(light_specs[:4]):
            lvp, w_texel, pcss_p = self._compute_light_vp_matrix(
                ltype, lpos, ldir, s_min, s_max, s_center, s_radius,
                tile_sz=tile_sz, light_size=lsz, is_dome_virtual=is_dv,
            )
            if lvp is None:
                continue
            has_shadow[li] = 1
            light_vps[li] = lvp
            shadow_texel_world[li] = float(w_texel)
            shadow_pcss_params[li] = pcss_p
            shadow_cull_stats["lights"] += 1
            tx, ty = tile_coords[li]
            GL.glViewport(tx, ty, tile_sz, tile_sz)
            GL.glUniformMatrix4fv(sh.loc_light_vp, 1, GL.GL_FALSE, lvp.ravel())

            light_cull_mask: Optional[np.ndarray] = None
            if has_aabbs:
                light_planes = extract_frustum_planes(lvp, eye_4x4)
                light_cull_mask = batch_frustum_cull(light_planes, self._bbox_mins, self._bbox_maxs)
                if texel_factor > 0.0 and bbox_radii is not None:
                    if ltype == 0:
                        texel_keep = bbox_radii >= (float(w_texel) * texel_factor)
                    else:
                        fov = 145.0 if ltype in (2, 3) else 105.0
                        tan_half = float(np.tan(np.radians(fov * 0.5)))
                        near_p = max(0.05, min(0.20, s_radius * 0.015))
                        lpos_arr = np.asarray(lpos, dtype=np.float32)
                        dists = np.linalg.norm(bbox_centers - lpos_arr, axis=1)
                        eff_dists = np.maximum(dists - bbox_radii, near_p)
                        texel_worlds = (2.0 * eff_dists * tan_half) / float(max(tile_sz, 256))
                        texel_keep = bbox_radii >= (texel_worlds * texel_factor)
                    texel_dropped = int(np.count_nonzero(light_cull_mask & (~texel_keep)))
                    shadow_cull_stats["texel_culled_draws"] += texel_dropped
                    light_cull_mask = light_cull_mask & texel_keep

            if inst_mega_buckets:
                shadow_packed_px = {
                    pack["cull_key"]: (0.0,) * len(pack["member_idx_sets"])
                    for pack in inst_mega_buckets.values()
                }
                self._gl_culler.dispatch_packed_cull_buckets(
                    shadow_packed_px,
                    light_planes,
                    view_arr=eye_4x4,
                    proj_y=1.0,
                    vp_h=float(tile_sz),
                    is_ortho=1,
                )
                GL.glUseProgram(sh.program)
                GL.glUniformMatrix4fv(sh.loc_light_vp, 1, GL.GL_FALSE, lvp.ravel())
                if getattr(sh, "loc_show_textures", -1) != -1:
                    GL.glUniform1i(sh.loc_show_textures, 1 if getattr(self, "show_textures", True) else 0)

            mat_ssbo = getattr(self, "_material_ssbo", None)
            tex_arrays = getattr(mat_ssbo, "bucket_tex_arrays", ()) if mat_ssbo is not None else ()
            scalar_arrays = getattr(mat_ssbo, "bucket_scalar_arrays", ()) if mat_ssbo is not None else ()
            show_tex = bool(getattr(self, "show_textures", True))
            if use_shadow_ssbo_cutout and mat_ssbo is not None and getattr(mat_ssbo, "_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, mat_ssbo._ssbo)
                if getattr(mat_ssbo, "udim_ssbo", 0):
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, mat_ssbo.udim_ssbo)

            if mega_active:
                if getattr(sh, "loc_alpha_cutout", -1) != -1:
                    GL.glUniform1i(sh.loc_alpha_cutout, 0)
                if getattr(sh, "loc_use_vertex_mat_id", -1) != -1:
                    GL.glUniform1i(sh.loc_use_vertex_mat_id, 0)
                GL.glBindVertexArray(self._mega_vao_smooth)
                GL.glUniform1i(sh.loc_use_instancing, 0)
                GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, self._IDENTITY_4X4_F32)
                for _, (b_indices, firsts, counts) in self._mega_groups.items():
                    vis_mask = light_cull_mask[b_indices] if light_cull_mask is not None else np.ones((len(b_indices),), dtype=bool)
                    if mega_excl:
                        vis_mask = vis_mask & np.array([int(bi) not in mega_excl for bi in b_indices], dtype=bool)
                    shadow_cull_stats["total_draws"] += len(b_indices)
                    kept_cnt = int(np.count_nonzero(vis_mask))
                    shadow_cull_stats["drawn_draws"] += kept_cnt
                    shadow_cull_stats["culled_draws"] += len(b_indices) - kept_cnt
                    f_arr = np.ascontiguousarray(firsts[vis_mask], dtype=np.int32)
                    c_arr = np.ascontiguousarray(counts[vis_mask], dtype=np.int32)
                    if len(f_arr) > 0:
                        GL.glMultiDrawArrays(GL.GL_TRIANGLES, f_arr, c_arr, len(f_arr))

                mega_cut_buckets = getattr(self, "_mega_tex_cutout_buckets", None) or {}
                if use_shadow_ssbo_cutout and mega_cut_buckets:
                    if getattr(sh, "loc_alpha_cutout", -1) != -1:
                        GL.glUniform1i(sh.loc_alpha_cutout, 1)
                    if getattr(sh, "loc_use_vertex_mat_id", -1) != -1:
                        GL.glUniform1i(sh.loc_use_vertex_mat_id, 1)
                    for bid, (b_indices, firsts, counts) in mega_cut_buckets.items():
                        vis_mask = light_cull_mask[b_indices] if light_cull_mask is not None else np.ones((len(b_indices),), dtype=bool)
                        if mega_excl:
                            vis_mask = vis_mask & np.array([int(bi) not in mega_excl for bi in b_indices], dtype=bool)
                        shadow_cull_stats["total_draws"] += len(b_indices)
                        kept_cnt = int(np.count_nonzero(vis_mask))
                        if kept_cnt <= 0:
                            shadow_cull_stats["culled_draws"] += len(b_indices)
                            continue
                        tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and show_tex) else 0
                        scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and show_tex) else 0
                        GL.glActiveTexture(GL.GL_TEXTURE2)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                        if getattr(sh, "loc_has_tex_array", -1) != -1:
                            GL.glUniform1i(sh.loc_has_tex_array, 1 if tex_arr_id else 0)
                        GL.glActiveTexture(GL.GL_TEXTURE3)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                        if getattr(sh, "loc_has_scalar_array", -1) != -1:
                            GL.glUniform1i(sh.loc_has_scalar_array, 1 if scalar_arr_id else 0)
                        f_arr = np.ascontiguousarray(firsts[vis_mask], dtype=np.int32)
                        c_arr = np.ascontiguousarray(counts[vis_mask], dtype=np.int32)
                        shadow_cull_stats["drawn_draws"] += kept_cnt
                        shadow_cull_stats["culled_draws"] += len(b_indices) - kept_cnt
                        GL.glMultiDrawArrays(GL.GL_TRIANGLES, f_arr, c_arr, len(f_arr))

            if inst_mega_buckets:
                GL.glUniform1i(sh.loc_use_instancing, 1)
                for is_cut_pass in (False, True):
                    if is_cut_pass and not use_shadow_ssbo_cutout:
                        continue
                    if getattr(sh, "loc_alpha_cutout", -1) != -1:
                        GL.glUniform1i(sh.loc_alpha_cutout, 1 if is_cut_pass else 0)
                    if getattr(sh, "loc_use_vertex_mat_id", -1) != -1:
                        GL.glUniform1i(sh.loc_use_vertex_mat_id, 1 if is_cut_pass else 0)
                    for (b_cut, bid), pack in inst_mega_buckets.items():
                        if bool(b_cut) != is_cut_pass:
                            continue
                        vao = pack.get("vao_smooth", 0)
                        if not vao:
                            continue
                        if is_cut_pass:
                            tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and show_tex) else 0
                            scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and show_tex) else 0
                            GL.glActiveTexture(GL.GL_TEXTURE2)
                            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                            if getattr(sh, "loc_has_tex_array", -1) != -1:
                                GL.glUniform1i(sh.loc_has_tex_array, 1 if tex_arr_id else 0)
                            GL.glActiveTexture(GL.GL_TEXTURE3)
                            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                            if getattr(sh, "loc_has_scalar_array", -1) != -1:
                                GL.glUniform1i(sh.loc_has_scalar_array, 1 if scalar_arr_id else 0)
                        GL.glBindVertexArray(vao)
                        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, pack["cmd_buf"])
                        GL.glMultiDrawArraysIndirect(GL.GL_TRIANGLES, ctypes.c_void_p(0), int(pack["n_cmds"]), 16)
                        shadow_cull_stats["total_draws"] += 1
                        shadow_cull_stats["drawn_draws"] += 1
                GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, 0)

            if getattr(sh, "loc_use_vertex_mat_id", -1) != -1:
                GL.glUniform1i(sh.loc_use_vertex_mat_id, 0)
            for (_, is_cut, op_path, df_path, b_op), group in fallback_groups.items():
                if light_cull_mask is not None:
                    vis_group = [b for b in group if light_cull_mask[batch_idx_map[id(b)]]]
                    shadow_cull_stats["total_draws"] += 1
                    if not vis_group:
                        shadow_cull_stats["culled_draws"] += 1
                        continue
                    shadow_cull_stats["drawn_draws"] += 1
                else:
                    vis_group = group
                    shadow_cull_stats["total_draws"] += 1
                    shadow_cull_stats["drawn_draws"] += 1
                rep = vis_group[0]
                gpu_buf = rep.gpu_buffers
                if getattr(sh, "loc_alpha_cutout", -1) != -1:
                    GL.glUniform1i(sh.loc_alpha_cutout, 1 if is_cut else 0)
                if getattr(sh, "loc_opacity", -1) != -1:
                    GL.glUniform1f(sh.loc_opacity, float(b_op))
                op_tid = TextureManager.get_texture(op_path) if (is_cut and show_tex and op_path) else 0
                df_tid = TextureManager.get_texture(df_path) if (is_cut and show_tex and df_path) else 0
                if getattr(sh, "loc_has_opacity_map", -1) != -1:
                    GL.glUniform1i(sh.loc_has_opacity_map, 1 if op_tid else 0)
                if op_tid:
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, op_tid)
                if getattr(sh, "loc_has_diffuse_map", -1) != -1:
                    GL.glUniform1i(sh.loc_has_diffuse_map, 1 if df_tid else 0)
                if df_tid:
                    GL.glActiveTexture(GL.GL_TEXTURE1)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, df_tid)

                GL.glBindVertexArray(gpu_buf.vao_smooth)
                inst_mats = self._collect_group_matrices(vis_group)
                if inst_mats is not None and len(inst_mats) > 0:
                    GL.glUniform1i(sh.loc_use_instancing, 1)
                    self._bind_instance_vbo(inst_mats)
                    GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(inst_mats))
                    self._unbind_instance_attribs()
                else:
                    GL.glUniform1i(sh.loc_use_instancing, 0)
                    m_f32 = rep._model_f32 if rep._model_f32 is not None else rep.transform_matrix.astype(np.float32).flatten()
                    GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, m_f32)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)
        self._last_shadow_cull_stats = shadow_cull_stats

        GL.glActiveTexture(GL.GL_TEXTURE3)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, 0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, 0)
        GL.glBindVertexArray(0)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glUseProgram(0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
        GL.glViewport(int(vp_rect[0]), int(vp_rect[1]), int(vp_rect[2]), int(vp_rect[3]))
        res = (has_shadow, light_vps, shadow_texel_world, shadow_pcss_params)
        self._shadow_last_sig = freeze_key
        self._shadow_last_result = res
        if cache_sig is not None:
            self._shadow_cache_sig = cache_sig
            self._shadow_cache_result = res
        return res
