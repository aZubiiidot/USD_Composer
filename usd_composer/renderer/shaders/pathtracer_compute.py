"""OpenGL 4.3 Compute Shader Path Tracer with SSBOs, Shared-Memory BVH Stack & Texture Arrays."""

from __future__ import annotations
from typing import Dict, Optional
from OpenGL import GL
from usd_composer.renderer.math_culling import GLShaderProgramMixin
from usd_composer.renderer.shaders.common_glsl import GLSL_DIELECTRIC_AND_SSS_HELPERS, build_udim_glsl_helpers


class PathTracerComputeShader(GLShaderProgramMixin):
    """High-throughput GLSL 4.30 Compute Path Tracer with std430 SSBOs and Texture2DArrays."""

    CS_CODE = """
    #version 430 core
    #define COMPUTE_SHADER 1
    layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

    shared uint wg_active_cnt;

    layout(std430, binding = 0) readonly buffer BvhBuf { vec4 b_bvh[]; };
    layout(std430, binding = 1) readonly buffer VertBuf { vec4 b_verts[]; };
    layout(std430, binding = 2) readonly buffer NormBuf { vec4 b_norms[]; };
    layout(std430, binding = 3) readonly buffer TanBuf { vec4 b_tans[]; };
    layout(std430, binding = 4) readonly buffer MatBuf { vec4 b_mats[]; };
    layout(std430, binding = 5) buffer StatsBuf { uint b_active_pixels; };
    layout(std430, binding = 6) readonly buffer InstBuf { vec4 b_insts[]; };
""" + build_udim_glsl_helpers(9) + """

    layout(rgba32f, binding = 0) readonly uniform image2D img_prev_accum;
    layout(rgba32f, binding = 1) writeonly uniform image2D img_out_accum;
    layout(rgba32f, binding = 2) uniform image2D img_gbuf;
    layout(rgba32f, binding = 3) readonly uniform image2D img_prev_albedo;
    layout(rgba32f, binding = 4) writeonly uniform image2D img_out_albedo;

    uniform sampler2DArray u_diff_array;
    uniform sampler2DArray u_norm_array;
    uniform sampler2DArray u_rough_array;
    uniform sampler2DArray u_opacity_array;
    uniform int u_has_diff_array;
    uniform int u_has_norm_array;
    uniform int u_has_rough_array;
    uniform int u_has_opacity_array;

    uniform sampler2D u_dome_map;
    uniform sampler2D u_dome_cdf;

    uniform mat4 u_inv_proj;
    uniform mat4 u_inv_view;
    uniform vec3 u_eye_pos;
    uniform vec2 u_resolution;
    uniform int u_sample_count;
    uniform int u_spf;
    uniform int u_max_bounces;
    uniform int u_num_tris;
    uniform int u_num_nodes;
    uniform int u_static_num_nodes;
    uniform int u_use_tlas;
    uniform int u_dyn_bvh_root;
    uniform int u_dyn_tri_start;
    uniform mat4 u_dyn_world_mat;
    uniform mat4 u_dyn_inv_mat;
    uniform mat3 u_dyn_norm_mat;
    uniform float u_firefly_clamp;
    uniform int u_rtx_mode;
    uniform int u_interactive_mode;
    uniform float u_frame_seed;
    uniform int u_adaptive_sampling;
    uniform int u_adaptive_min_samples;
    uniform float u_adaptive_threshold;

    uniform int u_lighting_mode;
    uniform int u_has_dome_light;
    uniform int u_has_dome_map;
    uniform int u_has_dome_cdf;
    uniform int u_dome_colorspace;
    uniform vec3 u_dome_color;
    uniform float u_dome_intensity;
    uniform mat3 u_dome_rot_mat;
    uniform int u_show_dome_bg;
    uniform vec3 u_bg_color;
    uniform int u_enable_shadows;
    uniform int u_enable_diffuse;
    uniform int u_enable_specular;
    uniform float u_meters_per_unit;

    uniform int u_num_lights;
    uniform int u_light_type[8];
    uniform vec3 u_light_pos[8];
    uniform vec3 u_light_dir[8];
    uniform vec3 u_light_right[8];
    uniform vec3 u_light_up[8];
    uniform vec2 u_light_size[8];
    uniform vec3 u_light_color[8];
    uniform float u_light_intensity[8];
    uniform float u_light_radius[8];
    uniform float u_light_cone_angle[8];
    uniform float u_light_cone_softness[8];
    uniform int u_light_is_dome_virtual[8];

    const float PI = 3.14159265359;

    const mat3 M_ACEScg_to_Rec709 = mat3(
        1.70505, -0.13026, -0.02401,
       -0.62420,  1.14080, -0.12897,
       -0.08085, -0.01054,  1.15298
    );

    const mat3 M_ACES2065_to_Rec709 = mat3(
        2.52169, -0.27854, -0.01594,
       -1.16723,  1.30470, -0.11974,
       -0.35446, -0.02616,  1.13568
    );

    vec3 convert_dome_color(vec3 col) {
        if (u_dome_colorspace == 0) return pow(max(col, vec3(0.0)), vec3(2.2));
        if (u_dome_colorspace == 2) return max(M_ACEScg_to_Rec709 * col, vec3(0.0));
        if (u_dome_colorspace == 3) return max(M_ACES2065_to_Rec709 * col, vec3(0.0));
        return max(col, vec3(0.0));
    }

    uint rng_state;
    uint pcg_hash(uint v) {
        uint state = v * 747796405u + 2891336453u;
        uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    float rand() {
        rng_state = pcg_hash(rng_state);
        return float(rng_state) / 4294967296.0;
    }

    vec2 rand2() { return vec2(rand(), rand()); }

    float srgb_to_lin_scalar(float c) {
        if (c <= 0.04045) return c / 12.92;
        return pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    }

    vec3 srgb_to_lin_vec3(vec3 c) {
        vec3 lo = c / 12.92;
        vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
        return mix(lo, hi, step(vec3(0.04045), c));
    }

    float lin_to_srgb_scalar(float c) {
        if (c <= 0.0031308) return 12.92 * max(c, 0.0);
        return 1.055 * pow(max(c, 0.0), 0.4166667) - 0.055;
    }

    int resolve_pt_slot(int slot, vec2 uv, out bool is_udim) {
        if (slot <= -1000) {
            is_udim = true;
            return resolve_udim_layer(-1, (-slot) - 1000, uv);
        }
        is_udim = false;
        return slot;
    }

    vec3 sample_diff_tex(int slot, vec2 uv) {
        if (u_has_diff_array == 1 && (slot >= 0 || slot <= -1000)) {
            bool is_u = false;
            int lyr = resolve_pt_slot(slot, uv, is_u);
            if (lyr < 0) return vec3(1.0);
            vec2 s_uv = is_u ? fract(uv) : uv;
            vec4 c = textureLod(u_diff_array, vec3(s_uv, float(lyr)), 0.0);
            return srgb_to_lin_vec3(max(c.rgb, vec3(0.0)));
        }
        return vec3(1.0);
    }

    vec3 sample_norm_tex(int slot, vec2 uv) {
        if (u_has_norm_array == 1 && (slot >= 0 || slot <= -1000)) {
            bool is_u = false;
            int lyr = resolve_pt_slot(slot, uv, is_u);
            if (lyr < 0) return vec3(0.0, 0.0, 1.0);
            vec2 s_uv = is_u ? fract(uv) : uv;
            return textureLod(u_norm_array, vec3(s_uv, float(lyr)), 0.0).rgb * 2.0 - 1.0;
        }
        return vec3(0.0, 0.0, 1.0);
    }

    float sample_rough_tex(int slot, vec2 uv, float fallback_r) {
        if (u_has_rough_array == 1 && (slot >= 0 || slot <= -1000)) {
            bool is_u = false;
            int lyr = resolve_pt_slot(slot, uv, is_u);
            if (lyr < 0) return fallback_r;
            vec2 s_uv = is_u ? fract(uv) : uv;
            return textureLod(u_rough_array, vec3(s_uv, float(lyr)), 0.0).r;
        }
        return fallback_r;
    }

    float sample_opacity_tex(int slot, vec2 uv) {
        if (u_has_opacity_array == 1 && (slot >= 0 || slot <= -1000)) {
            bool is_u = false;
            int lyr = resolve_pt_slot(slot, uv, is_u);
            if (lyr < 0) return 1.0;
            vec2 s_uv = is_u ? fract(uv) : uv;
            return textureLod(u_opacity_array, vec3(s_uv, float(lyr)), 0.0).r;
        }
        return 1.0;
    }

    float sample_diff_alpha(int slot, vec2 uv) {
        if (u_has_diff_array == 1 && (slot >= 0 || slot <= -1000)) {
            bool is_u = false;
            int lyr = resolve_pt_slot(slot, uv, is_u);
            if (lyr < 0) return 1.0;
            vec2 s_uv = is_u ? fract(uv) : uv;
            return textureLod(u_diff_array, vec3(s_uv, float(lyr)), 0.0).a;
        }
        return 1.0;
    }

    vec3 apply_remap_vec3(vec3 v, vec4 r) {
        float denom = r.y - r.x;
        if (abs(denom) < 1e-6) return v;
        return mix(vec3(r.z), vec3(r.w), clamp((v - vec3(r.x)) / denom, 0.0, 1.0));
    }

    float apply_remap_float(float v, vec4 r) {
        float denom = r.y - r.x;
        if (abs(denom) < 1e-6) return v;
        return mix(r.z, r.w, clamp((v - r.x) / denom, 0.0, 1.0));
    }

    bool intersect_aabb(vec3 ro, vec3 inv_rd, vec3 bmin, vec3 bmax, float max_t, out float t_near) {
        vec3 t0 = (bmin - ro) * inv_rd;
        vec3 t1 = (bmax - ro) * inv_rd;
        vec3 tmin = min(t0, t1);
        vec3 tmax = max(t0, t1);
        float near_v = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
        float far_v = min(min(tmax.x, tmax.y), min(tmax.z, max_t));
        t_near = near_v;
        return far_v >= near_v;
    }

    bool intersect_tri(
        vec3 ro, vec3 rd, int tri_idx, float max_t,
        out float out_t, out float out_u, out float out_v
    ) {
        int i0 = tri_idx * 3;
        vec3 v0 = b_verts[i0].xyz;
        vec3 v1 = b_verts[i0 + 1].xyz;
        vec3 v2 = b_verts[i0 + 2].xyz;

        vec3 e1 = v1 - v0;
        vec3 e2 = v2 - v0;
        vec3 pvec = cross(rd, e2);
        float det = dot(e1, pvec);
        if (abs(det) < 1e-10) return false;
        float inv_det = 1.0 / det;

        vec3 tvec = ro - v0;
        float u = dot(tvec, pvec) * inv_det;
        if (u < 0.0 || u > 1.0) return false;

        vec3 qvec = cross(tvec, e1);
        float v = dot(rd, qvec) * inv_det;
        if (v < 0.0 || u + v > 1.0) return false;

        float t = dot(e2, qvec) * inv_det;
        if (t > 1e-4 && t < max_t) {
            out_t = t; out_u = u; out_v = v;
            return true;
        }
        return false;
    }

    vec3 inst_transform_norm(int inst_idx, vec3 n_local) {
        if (inst_idx < 0) return n_local;
        int ib = inst_idx * 10;
        vec3 r0 = b_insts[ib + 7].xyz;
        vec3 r1 = b_insts[ib + 8].xyz;
        vec3 r2 = b_insts[ib + 9].xyz;
        return normalize(vec3(dot(r0, n_local), dot(r1, n_local), dot(r2, n_local)));
    }

    vec3 inst_transform_tan(int inst_idx, vec3 t_local) {
        if (inst_idx < 0) return t_local;
        int ib = inst_idx * 10;
        vec3 r0 = b_insts[ib + 4].xyz;
        vec3 r1 = b_insts[ib + 5].xyz;
        vec3 r2 = b_insts[ib + 6].xyz;
        return vec3(dot(r0, t_local), dot(r1, t_local), dot(r2, t_local));
    }

    bool _trace_bvh_subtree_closest(int root_node, vec3 ro, vec3 rd, inout float hit_t, inout int hit_tri, inout vec2 hit_bary) {
        float start_t = hit_t;
        vec3 safe_rd = vec3(
            abs(rd.x) < 1e-8 ? (rd.x < 0.0 ? -1e-8 : 1e-8) : rd.x,
            abs(rd.y) < 1e-8 ? (rd.y < 0.0 ? -1e-8 : 1e-8) : rd.y,
            abs(rd.z) < 1e-8 ? (rd.z < 0.0 ? -1e-8 : 1e-8) : rd.z
        );
        vec3 inv_rd = 1.0 / safe_rd;

        vec4 d0 = b_bvh[root_node * 2];
        vec4 d1 = b_bvh[root_node * 2 + 1];
        float t_box;
        if (!intersect_aabb(ro, inv_rd, d0.xyz, d1.xyz, hit_t, t_box)) {
            return false;
        }

        int stack[32];
        float t_stack[32];
        int sp = 0;

        while (true) {
            if (d1.w > 0.0) {
                int tri_start = int(d0.w + 0.5);
                int tri_count = int(d1.w + 0.5);
                for (int i = 0; i < tri_count; i++) {
                    float t, u, v;
                    if (intersect_tri(ro, rd, tri_start + i, hit_t, t, u, v)) {
                        hit_t = t;
                        hit_tri = tri_start + i;
                        hit_bary = vec2(u, v);
                    }
                }
            } else {
                int left_c = int(d0.w + 0.5);
                int right_c = int(-d1.w + 0.5);
                vec4 l0 = b_bvh[left_c * 2];
                vec4 l1 = b_bvh[left_c * 2 + 1];
                vec4 r0 = b_bvh[right_c * 2];
                vec4 r1 = b_bvh[right_c * 2 + 1];

                float tl, tr;
                bool hl = intersect_aabb(ro, inv_rd, l0.xyz, l1.xyz, hit_t, tl);
                bool hr = intersect_aabb(ro, inv_rd, r0.xyz, r1.xyz, hit_t, tr);

                if (hl && hr) {
                    if (tl < tr) {
                        if (sp < 32) { stack[sp] = right_c; t_stack[sp] = tr; sp++; }
                        d0 = l0; d1 = l1;
                    } else {
                        if (sp < 32) { stack[sp] = left_c; t_stack[sp] = tl; sp++; }
                        d0 = r0; d1 = r1;
                    }
                    continue;
                } else if (hl) {
                    d0 = l0; d1 = l1;
                    continue;
                } else if (hr) {
                    d0 = r0; d1 = r1;
                    continue;
                }
            }

            bool popped = false;
            while (sp > 0) {
                --sp;
                if (t_stack[sp] < hit_t) {
                    int next_idx = stack[sp];
                    d0 = b_bvh[next_idx * 2];
                    d1 = b_bvh[next_idx * 2 + 1];
                    popped = true;
                    break;
                }
            }
            if (!popped) break;
        }
        return hit_t < start_t;
    }

    bool trace_bvh_closest(vec3 ro, vec3 rd, out float hit_t, out int hit_tri, out vec2 hit_bary, out int hit_inst) {
        hit_t = 1e20;
        hit_tri = -1;
        hit_bary = vec2(0.0);
        hit_inst = -1;
        if (u_num_nodes <= 0 || u_num_tris <= 0) return false;
        if (u_use_tlas == 1) {
            vec3 safe_rd = vec3(
                abs(rd.x) < 1e-8 ? (rd.x < 0.0 ? -1e-8 : 1e-8) : rd.x,
                abs(rd.y) < 1e-8 ? (rd.y < 0.0 ? -1e-8 : 1e-8) : rd.y,
                abs(rd.z) < 1e-8 ? (rd.z < 0.0 ? -1e-8 : 1e-8) : rd.z
            );
            vec3 inv_rd = 1.0 / safe_rd;
            vec4 d0 = b_bvh[0];
            vec4 d1 = b_bvh[1];
            float t_box;
            if (!intersect_aabb(ro, inv_rd, d0.xyz, d1.xyz, hit_t, t_box)) {
                return false;
            }
            int stack[32];
            float t_stack[32];
            int sp = 0;
            while (true) {
                if (d1.w > 0.0) {
                    int inst_start = int(d0.w + 0.5);
                    int inst_count = int(d1.w + 0.5);
                    for (int ii = 0; ii < inst_count; ii++) {
                        int inst_id = inst_start + ii;
                        int ib = inst_id * 10;
                        int blas_root = int(b_insts[ib].x + 0.5);
                        vec4 i1 = b_insts[ib + 1];
                        vec4 i2 = b_insts[ib + 2];
                        vec4 i3 = b_insts[ib + 3];
                        vec3 ro_l = vec3(dot(i1, vec4(ro, 1.0)), dot(i2, vec4(ro, 1.0)), dot(i3, vec4(ro, 1.0)));
                        vec3 rd_l = vec3(dot(i1.xyz, rd), dot(i2.xyz, rd), dot(i3.xyz, rd));
                        if (_trace_bvh_subtree_closest(blas_root, ro_l, rd_l, hit_t, hit_tri, hit_bary)) {
                            hit_inst = inst_id;
                        }
                    }
                } else {
                    int left_c = int(d0.w + 0.5);
                    int right_c = int(-d1.w + 0.5);
                    vec4 l0 = b_bvh[left_c * 2];
                    vec4 l1 = b_bvh[left_c * 2 + 1];
                    vec4 r0 = b_bvh[right_c * 2];
                    vec4 r1 = b_bvh[right_c * 2 + 1];
                    float tl, tr;
                    bool hl = intersect_aabb(ro, inv_rd, l0.xyz, l1.xyz, hit_t, tl);
                    bool hr = intersect_aabb(ro, inv_rd, r0.xyz, r1.xyz, hit_t, tr);
                    if (hl && hr) {
                        if (tl < tr) {
                            if (sp < 32) { stack[sp] = right_c; t_stack[sp] = tr; sp++; }
                            d0 = l0; d1 = l1;
                        } else {
                            if (sp < 32) { stack[sp] = left_c; t_stack[sp] = tl; sp++; }
                            d0 = r0; d1 = r1;
                        }
                        continue;
                    } else if (hl) {
                        d0 = l0; d1 = l1;
                        continue;
                    } else if (hr) {
                        d0 = r0; d1 = r1;
                        continue;
                    }
                }
                bool popped = false;
                while (sp > 0) {
                    --sp;
                    if (t_stack[sp] < hit_t) {
                        int next_idx = stack[sp];
                        d0 = b_bvh[next_idx * 2];
                        d1 = b_bvh[next_idx * 2 + 1];
                        popped = true;
                        break;
                    }
                }
                if (!popped) break;
            }
            return hit_tri >= 0;
        }
        if (u_static_num_nodes > 0) {
            _trace_bvh_subtree_closest(0, ro, rd, hit_t, hit_tri, hit_bary);
        }
        if (u_dyn_bvh_root >= 0) {
            vec3 ro_d = (u_dyn_inv_mat * vec4(ro, 1.0)).xyz;
            vec3 rd_d = (u_dyn_inv_mat * vec4(rd, 0.0)).xyz;
            _trace_bvh_subtree_closest(u_dyn_bvh_root, ro_d, rd_d, hit_t, hit_tri, hit_bary);
        }
        return hit_tri >= 0;
    }
    """ + GLSL_DIELECTRIC_AND_SSS_HELPERS + """
    vec3 _trace_bvh_subtree_shadow(int root_node, vec3 ro, vec3 rd, vec3 world_rd, float max_t, bool is_dyn, int inst_idx) {
        vec3 safe_rd = vec3(
            abs(rd.x) < 1e-8 ? (rd.x < 0.0 ? -1e-8 : 1e-8) : rd.x,
            abs(rd.y) < 1e-8 ? (rd.y < 0.0 ? -1e-8 : 1e-8) : rd.y,
            abs(rd.z) < 1e-8 ? (rd.z < 0.0 ? -1e-8 : 1e-8) : rd.z
        );
        vec3 inv_rd = 1.0 / safe_rd;

        vec4 d0 = b_bvh[root_node * 2];
        vec4 d1 = b_bvh[root_node * 2 + 1];
        float t_box;
        if (!intersect_aabb(ro, inv_rd, d0.xyz, d1.xyz, max_t, t_box)) {
            return vec3(1.0);
        }

        vec3 vis = vec3(1.0);
        int stack[32];
        int sp = 0;

        while (true) {
            if (d1.w > 0.0) {
                int tri_start = int(d0.w + 0.5);
                int tri_count = int(d1.w + 0.5);
                for (int i = 0; i < tri_count; i++) {
                    float t, u, v;
                    int tri_idx = tri_start + i;
                    if (intersect_tri(ro, rd, tri_idx, max_t, t, u, v)) {
                        int mb = tri_idx * 9;
                        vec4 sm2 = b_mats[mb + 2];
                        vec4 sm5 = b_mats[mb + 5];
                        vec4 sm8 = b_mats[mb + 8];
                        float op = clamp(sm2.w, 0.0, 1.0);
                        int op_slot = int(round(sm8.w));
                        bool is_cutout = (int(round(sm5.w)) & 4) != 0;
                        if (op_slot >= 0 || is_cutout) {
                            int ti = tri_idx * 3;
                            float sw = 1.0 - u - v;
                            vec2 suv = vec2(
                                sw * b_verts[ti].w + u * b_verts[ti + 1].w + v * b_verts[ti + 2].w,
                                sw * b_norms[ti].w + u * b_norms[ti + 1].w + v * b_norms[ti + 2].w
                            );
                            if (op_slot >= 0) {
                                op *= sample_opacity_tex(op_slot, suv);
                            } else {
                                int d_slot_s = int(round(b_mats[mb + 1].y));
                                if (d_slot_s >= 0) op *= sample_diff_alpha(d_slot_s, suv);
                            }
                            if (op < 0.55) {
                                continue;
                            }
                        }
                        float tr = clamp(sm5.y, 0.0, 1.0);
                        if (op < 0.99 && !is_cutout && op_slot < 0) {
                            vec4 sm0 = b_mats[mb];
                            vis *= mix(vec3(1.0), clamp(sm0.rgb, vec3(0.25), vec3(1.0)), 0.30) * (1.0 - op);
                            if (max(max(vis.r, vis.g), vis.b) < 0.005) return vec3(0.0);
                        } else if (tr > 0.01) {
                            int ti = tri_idx * 3;
                            vec3 wn0 = b_norms[ti].xyz;
                            vec3 wn1 = b_norms[ti + 1].xyz;
                            vec3 wn2 = b_norms[ti + 2].xyz;
                            vec3 n_tri = normalize((1.0 - u - v) * wn0 + u * wn1 + v * wn2);
                            if (inst_idx >= 0) {
                                n_tri = inst_transform_norm(inst_idx, n_tri);
                            } else if (is_dyn) {
                                n_tri = normalize(u_dyn_norm_mat * n_tri);
                            }
                            bool s_enter = dot(n_tri, world_rd) < 0.0;
                            bool s_thin = (int(round(sm5.w)) & 1) != 0;
                            float ior_s = max(sm5.x, 1.0);
                            float f_s = fresnel_dielectric(abs(dot(n_tri, world_rd)), s_enter ? (1.0 / ior_s) : ior_s);
                            vec4 sm6 = b_mats[mb + 6];
                            vec3 t_col = (s_enter || s_thin) ? clamp(sm6.rgb, vec3(0.02), vec3(1.0)) : vec3(1.0);
                            vis *= tr * t_col * (1.0 - f_s * 0.45);
                            if (max(max(vis.r, vis.g), vis.b) < 0.005) return vec3(0.0);
                        } else {
                            return vec3(0.0);
                        }
                    }
                }
            } else {
                int left_c = int(d0.w + 0.5);
                int right_c = int(-d1.w + 0.5);
                vec4 l0 = b_bvh[left_c * 2];
                vec4 l1 = b_bvh[left_c * 2 + 1];
                vec4 r0 = b_bvh[right_c * 2];
                vec4 r1 = b_bvh[right_c * 2 + 1];

                float tl, tr;
                bool hl = intersect_aabb(ro, inv_rd, l0.xyz, l1.xyz, max_t, tl);
                bool hr = intersect_aabb(ro, inv_rd, r0.xyz, r1.xyz, max_t, tr);

                if (hl && hr) {
                    if (tl < tr) {
                        if (sp < 32) stack[sp++] = right_c;
                        d0 = l0; d1 = l1;
                    } else {
                        if (sp < 32) stack[sp++] = left_c;
                        d0 = r0; d1 = r1;
                    }
                    continue;
                } else if (hl) {
                    d0 = l0; d1 = l1;
                    continue;
                } else if (hr) {
                    d0 = r0; d1 = r1;
                    continue;
                }
            }

            if (sp <= 0) break;
            int next_idx = stack[--sp];
            d0 = b_bvh[next_idx * 2];
            d1 = b_bvh[next_idx * 2 + 1];
        }
        return vis;
    }

    vec3 trace_bvh_shadow(vec3 ro, vec3 rd, float max_t) {
        if (u_enable_shadows == 0 || u_num_nodes <= 0 || u_num_tris <= 0) return vec3(1.0);
        vec3 vis = vec3(1.0);
        if (u_use_tlas == 1) {
            vec3 safe_rd = vec3(
                abs(rd.x) < 1e-8 ? (rd.x < 0.0 ? -1e-8 : 1e-8) : rd.x,
                abs(rd.y) < 1e-8 ? (rd.y < 0.0 ? -1e-8 : 1e-8) : rd.y,
                abs(rd.z) < 1e-8 ? (rd.z < 0.0 ? -1e-8 : 1e-8) : rd.z
            );
            vec3 inv_rd = 1.0 / safe_rd;
            vec4 d0 = b_bvh[0];
            vec4 d1 = b_bvh[1];
            float t_box;
            if (!intersect_aabb(ro, inv_rd, d0.xyz, d1.xyz, max_t, t_box)) {
                return vec3(1.0);
            }
            int stack[32];
            int sp = 0;
            while (true) {
                if (d1.w > 0.0) {
                    int inst_start = int(d0.w + 0.5);
                    int inst_count = int(d1.w + 0.5);
                    for (int ii = 0; ii < inst_count; ii++) {
                        int inst_id = inst_start + ii;
                        int ib = inst_id * 10;
                        int blas_root = int(b_insts[ib].x + 0.5);
                        vec4 i1 = b_insts[ib + 1];
                        vec4 i2 = b_insts[ib + 2];
                        vec4 i3 = b_insts[ib + 3];
                        vec3 ro_l = vec3(dot(i1, vec4(ro, 1.0)), dot(i2, vec4(ro, 1.0)), dot(i3, vec4(ro, 1.0)));
                        vec3 rd_l = vec3(dot(i1.xyz, rd), dot(i2.xyz, rd), dot(i3.xyz, rd));
                        vis *= _trace_bvh_subtree_shadow(blas_root, ro_l, rd_l, rd, max_t, false, inst_id);
                        if (max(max(vis.r, vis.g), vis.b) < 0.005) return vec3(0.0);
                    }
                } else {
                    int left_c = int(d0.w + 0.5);
                    int right_c = int(-d1.w + 0.5);
                    vec4 l0 = b_bvh[left_c * 2];
                    vec4 l1 = b_bvh[left_c * 2 + 1];
                    vec4 r0 = b_bvh[right_c * 2];
                    vec4 r1 = b_bvh[right_c * 2 + 1];
                    float tl, tr;
                    bool hl = intersect_aabb(ro, inv_rd, l0.xyz, l1.xyz, max_t, tl);
                    bool hr = intersect_aabb(ro, inv_rd, r0.xyz, r1.xyz, max_t, tr);
                    if (hl && hr) {
                        if (tl < tr) {
                            if (sp < 32) stack[sp++] = right_c;
                            d0 = l0; d1 = l1;
                        } else {
                            if (sp < 32) stack[sp++] = left_c;
                            d0 = r0; d1 = r1;
                        }
                        continue;
                    } else if (hl) {
                        d0 = l0; d1 = l1;
                        continue;
                    } else if (hr) {
                        d0 = r0; d1 = r1;
                        continue;
                    }
                }
                if (sp <= 0) break;
                int next_idx = stack[--sp];
                d0 = b_bvh[next_idx * 2];
                d1 = b_bvh[next_idx * 2 + 1];
            }
            return vis;
        }
        if (u_static_num_nodes > 0) {
            vis *= _trace_bvh_subtree_shadow(0, ro, rd, rd, max_t, false, -1);
            if (max(max(vis.r, vis.g), vis.b) < 0.005) return vec3(0.0);
        }
        if (u_dyn_bvh_root >= 0) {
            vec3 ro_d = (u_dyn_inv_mat * vec4(ro, 1.0)).xyz;
            vec3 rd_d = (u_dyn_inv_mat * vec4(rd, 0.0)).xyz;
            vis *= _trace_bvh_subtree_shadow(u_dyn_bvh_root, ro_d, rd_d, rd, max_t, true, -1);
        }
        return vis;
    }

    vec3 sample_dome(vec3 dir, float lod) {
        if (u_has_dome_light == 0) return vec3(0.0);
        if (u_has_dome_map == 1) {
            vec3 rot_d = normalize(u_dome_rot_mat * dir);
            vec2 uv = vec2(
                atan(-rot_d.x, rot_d.z) / (2.0 * PI) + 0.5,
                asin(clamp(rot_d.y, -1.0, 1.0)) / PI + 0.5
            );
            return convert_dome_color(textureLod(u_dome_map, uv, lod).rgb) * u_dome_color * u_dome_intensity;
        }
        return u_dome_color * u_dome_intensity;
    }

    void sample_dome_importance(vec2 xi, out vec3 dir_w, out vec3 rad, out float pdf_sr) {
        int lo_y = 0, hi_y = 255;
        for (int k = 0; k < 8; k++) {
            int mid = (lo_y + hi_y) >> 1;
            float c = texelFetch(u_dome_cdf, ivec2(0, mid), 0).g;
            if (c <= xi.y) lo_y = mid + 1;
            else hi_y = mid;
        }
        lo_y = clamp(lo_y, 0, 255);
        float cy0 = (lo_y > 0) ? texelFetch(u_dome_cdf, ivec2(0, lo_y - 1), 0).g : 0.0;
        float cy1 = texelFetch(u_dome_cdf, ivec2(0, lo_y), 0).g;
        float fy = clamp((xi.y - cy0) / max(cy1 - cy0, 1e-7), 0.0, 1.0);

        int lo_x = 0, hi_x = 511;
        for (int k = 0; k < 9; k++) {
            int mid = (lo_x + hi_x) >> 1;
            float c = texelFetch(u_dome_cdf, ivec2(mid, lo_y), 0).r;
            if (c <= xi.x) lo_x = mid + 1;
            else hi_x = mid;
        }
        lo_x = clamp(lo_x, 0, 511);
        float cx0 = (lo_x > 0) ? texelFetch(u_dome_cdf, ivec2(lo_x - 1, lo_y), 0).r : 0.0;
        float cx1 = texelFetch(u_dome_cdf, ivec2(lo_x, lo_y), 0).r;
        float fx = clamp((xi.x - cx0) / max(cx1 - cx0, 1e-7), 0.0, 1.0);

        float u_env = (float(lo_x) + fx) / 512.0;
        float v_env = (float(lo_y) + fy) / 256.0;
        float phi = (u_env - 0.5) * 2.0 * PI;
        float lat = (v_env - 0.5) * PI;
        float clat = cos(lat);
        vec3 rot_d = vec3(-clat * sin(phi), sin(lat), clat * cos(phi));
        dir_w = normalize(transpose(u_dome_rot_mat) * rot_d);
        rad = convert_dome_color(textureLod(u_dome_map, vec2(u_env, v_env), 0.0).rgb) * u_dome_color * u_dome_intensity;
        pdf_sr = max(texelFetch(u_dome_cdf, ivec2(lo_x, lo_y), 0).b, 1e-5);
    }

    float dome_env_pdf(vec3 dir_w) {
        vec3 rot_d = normalize(u_dome_rot_mat * dir_w);
        vec2 uv = vec2(
            atan(-rot_d.x, rot_d.z) / (2.0 * PI) + 0.5,
            asin(clamp(rot_d.y, -1.0, 1.0)) / PI + 0.5
        );
        int ix = clamp(int(uv.x * 512.0), 0, 511);
        int iy = clamp(int(uv.y * 256.0), 0, 255);
        return max(texelFetch(u_dome_cdf, ivec2(ix, iy), 0).b, 1e-5);
    }

    void build_onb(vec3 N, out vec3 T, out vec3 B) {
        vec3 up = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        T = normalize(cross(up, N));
        B = cross(N, T);
    }

    vec3 sample_cosine_hemisphere(vec3 N, vec2 r2) {
        float phi = 2.0 * PI * r2.x;
        float cos_theta = sqrt(max(0.0, 1.0 - r2.y));
        float sin_theta = sqrt(max(0.0, r2.y));
        vec3 T, B;
        build_onb(N, T, B);
        return normalize(T * (cos(phi) * sin_theta) + B * (sin(phi) * sin_theta) + N * cos_theta);
    }

    vec3 sample_ggx_half(vec3 N, float roughness, vec2 r2) {
        float a = roughness * roughness;
        float phi = 2.0 * PI * r2.x;
        float denom = 1.0 + (a * a - 1.0) * r2.y;
        float cos_theta = sqrt(max(0.0, (1.0 - r2.y) / max(denom, 1e-6)));
        float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
        vec3 T, B;
        build_onb(N, T, B);
        return normalize(T * (cos(phi) * sin_theta) + B * (sin(phi) * sin_theta) + N * cos_theta);
    }

    float DistributionGGX(vec3 N, vec3 H, float roughness) {
        float a = roughness * roughness;
        float a2 = a * a;
        float NdotH = max(dot(N, H), 0.0);
        float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
        return a2 / max(PI * denom * denom, 1e-5);
    }

    float lambda_ggx(float cosTheta, float alpha) {
        float c2 = cosTheta * cosTheta;
        float tan2 = max((1.0 - c2) / max(c2, 1e-6), 0.0);
        return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
    }

    float GeometrySmithGGX(vec3 N, vec3 V, vec3 L, float roughness) {
        float alpha = roughness * roughness;
        float NdotV = max(dot(N, V), 1e-4);
        float NdotL = max(dot(N, L), 1e-4);
        return 1.0 / (1.0 + lambda_ggx(NdotV, alpha) + lambda_ggx(NdotL, alpha));
    }

    float eval_brdf_pdf(vec3 N, vec3 V, vec3 L, float roughness, float spec_prob) {
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL <= 0.0) return 1e-6;
        vec3 H = normalize(V + L);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 1e-4);
        float D = DistributionGGX(N, H, roughness);
        float pdf_spec = (D * NdotH) / max(4.0 * VdotH, 1e-4);
        float pdf_diff = NdotL / PI;
        return max(spec_prob * pdf_spec + (1.0 - spec_prob) * pdf_diff, 1e-6);
    }

    vec3 fresnelSchlick(float cosTheta, vec3 F0) {
        return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    }

    vec3 eval_direct_nee(
        vec3 P, vec3 geom_face_N, vec3 N, vec3 V, float hit_t,
        vec3 base_col, float roughness, float metallic, vec3 F0,
        float spec_prob, float diff_weight
    ) {
        vec3 direct_Lo = vec3(0.0);
        if (u_lighting_mode == 1) {
            if (u_has_dome_light != 0 && u_has_dome_cdf == 1 && u_has_dome_map == 1 && u_dome_intensity > 1e-5) {
                vec3 L_env, L_rad;
                float pdf_env;
                sample_dome_importance(rand2(), L_env, L_rad, pdf_env);
                float NdotL = max(dot(N, L_env), 0.0);
                if (NdotL > 0.0005 && dot(geom_face_N, L_env) > -0.1) {
                    vec3 sh_origin = P + geom_face_N * max(hit_t * 0.0005, 0.002);
                    vec3 sh_vis = trace_bvh_shadow(sh_origin, L_env, 1e6);
                    if (max(max(sh_vis.r, sh_vis.g), sh_vis.b) > 0.002) {
                        vec3 H = normalize(V + L_env);
                        float NDF = DistributionGGX(N, H, roughness);
                        float G = GeometrySmithGGX(N, V, L_env, roughness);
                        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                        vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
                        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                        vec3 diff = (u_enable_diffuse == 1) ? (kD * diff_weight * base_col / PI) : vec3(0.0);
                        vec3 sp = (u_enable_specular == 1) ? spec : vec3(0.0);
                        float pdf_brdf = eval_brdf_pdf(N, V, L_env, roughness, spec_prob);
                        float w_nee = (pdf_env * pdf_env) / max(pdf_env * pdf_env + pdf_brdf * pdf_brdf, 1e-8);
                        direct_Lo += (diff + sp) * NdotL * L_rad * sh_vis * (w_nee / max(pdf_env, 1e-5));
                    }
                }
            }
            for (int li = 0; li < u_num_lights && li < 8; li++) {
                bool is_dome_sun = (u_light_is_dome_virtual[li] == 1);
                int ltype = u_light_type[li];
                vec3 L;
                float dist_to_l = 1e10;
                float atten = 1.0;

                if (ltype == 0) {
                    vec3 ldir = normalize(-u_light_dir[li]);
                    float ang_r = is_dome_sun ? 0.045 : clamp(u_light_radius[li] * 0.015, 0.0, 0.05);
                    if (ang_r > 1e-4) {
                        vec3 lT, lB;
                        build_onb(ldir, lT, lB);
                        vec2 j = rand2() * 2.0 - 1.0;
                        ldir = normalize(ldir + (lT * j.x + lB * j.y) * ang_r);
                    }
                    L = ldir;
                    dist_to_l = 1e6;
                } else if (ltype == 2) {
                    vec2 j = rand2() - 0.5;
                    vec3 lpos = u_light_pos[li] + u_light_right[li] * (j.x * max(u_light_size[li].x, 0.001)) + u_light_up[li] * (j.y * max(u_light_size[li].y, 0.001));
                    vec3 to_l = lpos - P;
                    dist_to_l = length(to_l);
                    L = to_l / max(dist_to_l, 1e-5);
                    float emit_cos = max(dot(-L, normalize(u_light_dir[li])), 0.0);
                    atten = emit_cos / max(dist_to_l * dist_to_l, 0.05);
                } else if (ltype == 3) {
                    float rr = sqrt(rand()) * max(u_light_size[li].x * 0.5, u_light_radius[li]);
                    float ph = 2.0 * PI * rand();
                    vec3 lpos = u_light_pos[li] + (u_light_right[li] * cos(ph) + u_light_up[li] * sin(ph)) * rr;
                    vec3 to_l = lpos - P;
                    dist_to_l = length(to_l);
                    L = to_l / max(dist_to_l, 1e-5);
                    float emit_cos = max(dot(-L, normalize(u_light_dir[li])), 0.0);
                    atten = emit_cos / max(dist_to_l * dist_to_l, 0.05);
                } else {
                    vec3 lpos = u_light_pos[li];
                    float rad = max(u_light_radius[li], 0.0);
                    if (rad > 1e-4) {
                        vec3 lT, lB;
                        vec3 to_p = normalize(P - lpos);
                        build_onb(to_p, lT, lB);
                        float rr = sqrt(rand()) * rad;
                        float ph = 2.0 * PI * rand();
                        lpos += (lT * cos(ph) + lB * sin(ph)) * rr;
                    }
                    vec3 to_l = lpos - P;
                    dist_to_l = length(to_l);
                    L = to_l / max(dist_to_l, 1e-5);
                    atten = 1.0 / max(dist_to_l * dist_to_l, 0.05);
                    if (u_light_cone_angle[li] < 179.9) {
                        float cos_theta = dot(-L, normalize(u_light_dir[li]));
                        float outer_rad = radians(clamp(u_light_cone_angle[li], 0.5, 179.9));
                        float cos_outer = cos(outer_rad);
                        float cos_inner = cos(outer_rad * (1.0 - clamp(u_light_cone_softness[li], 0.0, 1.0)));
                        atten *= smoothstep(cos_outer, max(cos_inner, cos_outer + 0.0001), cos_theta);
                    }
                }

                float NdotL = max(dot(N, L), 0.0);
                if (NdotL > 0.0005 && dot(geom_face_N, L) > -0.1) {
                    vec3 sh_origin = P + geom_face_N * max(hit_t * 0.0005, 0.002);
                    vec3 sh_vis = trace_bvh_shadow(sh_origin, L, dist_to_l - 0.01);
                    if (max(max(sh_vis.r, sh_vis.g), sh_vis.b) > 0.002) {
                        vec3 H = normalize(V + L);
                        float NDF = DistributionGGX(N, H, roughness);
                        float G = GeometrySmithGGX(N, V, L, roughness);
                        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                        vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
                        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                        vec3 diff = (u_enable_diffuse == 1) ? (kD * diff_weight * base_col / PI) : vec3(0.0);
                        vec3 sp = (u_enable_specular == 1) ? spec : vec3(0.0);
                        float i_scale = is_dome_sun ? 0.85 : PI;
                        direct_Lo += (diff + sp) * NdotL * (u_light_color[li] * (u_light_intensity[li] * i_scale * atten)) * sh_vis;
                    }
                }
            }
        } else if (u_lighting_mode == 0 && u_has_dome_light == 0) {
            vec3 key_dir = normalize(vec3(0.45, 0.78, 0.42));
            float NdotL = max(dot(N, key_dir), 0.0);
            if (NdotL > 0.001) {
                vec3 sh_origin = P + geom_face_N * max(hit_t * 0.0005, 0.002);
                vec3 sh_vis = trace_bvh_shadow(sh_origin, key_dir, 1e5);
                if (max(max(sh_vis.r, sh_vis.g), sh_vis.b) > 0.002) {
                    vec3 H = normalize(V + key_dir);
                    float NDF = DistributionGGX(N, H, roughness);
                    float G = GeometrySmithGGX(N, V, key_dir, roughness);
                    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
                    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                    vec3 diff = (u_enable_diffuse == 1) ? (kD * diff_weight * base_col / PI) : vec3(0.0);
                    vec3 sp = (u_enable_specular == 1) ? spec : vec3(0.0);
                    direct_Lo += (diff + sp) * NdotL * 1.4 * sh_vis;
                }
            }
        }
        return direct_Lo;
    }

    vec3 trace_path(
        vec3 ro_in, vec3 rd_in,
        out vec3 first_N, out float first_t, out vec3 first_alb, out float first_hit_mask
    ) {
        vec3 radiance = vec3(0.0);
        vec3 throughput = vec3(1.0);
        vec3 ro = ro_in;
        vec3 rd = rd_in;

        first_N = vec3(0.0, 1.0, 0.0);
        first_t = -1.0;
        first_alb = vec3(0.0);
        first_hit_mask = 0.0;

        int max_b = max(u_max_bounces, 1);
        int diff_bounces = 0;
        int trans_bounces = 0;
        int alpha_skips = 0;
        float last_brdf_pdf = 1.0;
        bool in_glass = false;
        vec3 glass_sigma_a = vec3(0.0);

        int max_steps = max_b + 14;
        for (int iter = 0; iter <= max_steps; iter++) {
            float hit_t;
            int hit_tri;
            vec2 bary;
            int hit_inst;
            if (!trace_bvh_closest(ro, rd, hit_t, hit_tri, bary, hit_inst)) {
                vec3 sky = vec3(0.0);
                // Cutout air-skips keep straight primary-ray status so void stays u_bg_color (never leaking HDRI dome)
                bool is_primary_ray = (diff_bounces == 0 && trans_bounces == 0);
                if (is_primary_ray) {
                    sky = (u_show_dome_bg == 1 && u_has_dome_light != 0) ? sample_dome(rd, 0.0) : u_bg_color;
                } else {
                    if (u_has_dome_light != 0) {
                        if (u_has_dome_cdf == 1 && u_has_dome_map == 1) {
                            sky = sample_dome(rd, 0.0);
                            float pdf_e = dome_env_pdf(rd);
                            float w_mis = (last_brdf_pdf * last_brdf_pdf) / max(last_brdf_pdf * last_brdf_pdf + pdf_e * pdf_e, 1e-8);
                            sky *= w_mis;
                        } else {
                            float env_lod = (u_has_dome_map == 1 && last_brdf_pdf < 1e2) ? 1.5 : 0.0;
                            sky = sample_dome(rd, env_lod);
                            float dome_cap = max(8.0 * max(u_dome_intensity, 0.1), 1.0);
                            float sm = max(max(sky.r, sky.g), sky.b);
                            if (sm > dome_cap) sky *= dome_cap / sm;
                        }
                    } else if (u_lighting_mode == 0) {
                        sky = mix(vec3(0.18, 0.20, 0.24), vec3(0.92, 0.96, 1.02), 0.5 + 0.5 * rd.y);
                    }
                }
                if (diff_bounces > 0 && u_firefly_clamp > 0.1) {
                    float m = max(max(sky.r, sky.g), sky.b);
                    if (m > u_firefly_clamp * 2.0) sky *= (u_firefly_clamp * 2.0) / m;
                }
                radiance += throughput * sky;
                break;
            }

            if (in_glass) {
                float mpu = max(u_meters_per_unit, 1e-4);
                throughput *= exp(-glass_sigma_a * (max(hit_t, 0.0) * mpu));
            }

            float w = 1.0 - bary.x - bary.y;
            int i0 = hit_tri * 3;
            vec4 v0 = b_verts[i0];
            vec4 v1 = b_verts[i0 + 1];
            vec4 v2 = b_verts[i0 + 2];
            vec4 n0 = b_norms[i0];
            vec4 n1 = b_norms[i0 + 1];
            vec4 n2 = b_norms[i0 + 2];
            vec4 t0 = b_tans[i0];
            vec4 t1 = b_tans[i0 + 1];
            vec4 t2 = b_tans[i0 + 2];

            vec3 P = ro + rd * hit_t;
            bool hit_dyn = (u_dyn_bvh_root >= 0 && hit_tri >= u_dyn_tri_start);
            vec3 N_geo = normalize(w * n0.xyz + bary.x * n1.xyz + bary.y * n2.xyz);
            vec3 tri_cross = cross(v1.xyz - v0.xyz, v2.xyz - v0.xyz);
            vec3 n_avg = n0.xyz + n1.xyz + n2.xyz;
            vec3 tri_N_raw = (dot(tri_cross, tri_cross) > 1e-12) ? normalize(tri_cross) : N_geo;
            if (dot(tri_N_raw, n_avg) < 0.0) {
                tri_N_raw = -tri_N_raw;
            }
            if (hit_inst >= 0) {
                N_geo = inst_transform_norm(hit_inst, N_geo);
                tri_N_raw = inst_transform_norm(hit_inst, tri_N_raw);
            } else if (hit_dyn) {
                N_geo = normalize(u_dyn_norm_mat * N_geo);
                tri_N_raw = normalize(u_dyn_norm_mat * tri_N_raw);
            }
            vec2 uv = vec2(
                w * v0.w + bary.x * v1.w + bary.y * v2.w,
                w * n0.w + bary.x * n1.w + bary.y * n2.w
            );

            int m_base = hit_tri * 9;
            vec4 m0 = b_mats[m_base];
            vec4 m1 = b_mats[m_base + 1];
            vec4 m2 = b_mats[m_base + 2];
            vec4 m3 = b_mats[m_base + 3];
            vec4 m4 = b_mats[m_base + 4];
            vec4 m5 = b_mats[m_base + 5];
            vec4 m6 = b_mats[m_base + 6];
            vec4 m7 = b_mats[m_base + 7];
            vec4 m8 = b_mats[m_base + 8];

            int diff_slot = int(round(m1.y));
            int norm_slot = int(round(m1.z));
            int rough_slot = int(round(m1.w));
            int op_slot = int(round(m8.w));
            int mat_flags_i = int(round(m5.w));
            bool is_cutout = (mat_flags_i & 4) != 0;
            bool flip_tan_v = (mat_flags_i & 8) != 0;
            bool flip_tan_u = (mat_flags_i & 16) != 0;

            float mat_opacity = clamp(m2.w, 0.0, 1.0);
            if (op_slot >= 0 || op_slot <= -1000) {
                mat_opacity *= sample_opacity_tex(op_slot, uv);
            } else if (is_cutout && (diff_slot >= 0 || diff_slot <= -1000)) {
                mat_opacity *= sample_diff_alpha(diff_slot, uv);
            }
            if ((is_cutout || op_slot >= 0 || op_slot <= -1000) && mat_opacity < 0.55 && alpha_skips < 12) {
                alpha_skips++;
                ro = P + rd * max(hit_t * 0.0005, 0.002);
                continue;
            }
            if (!is_cutout && op_slot == -1 && mat_opacity < 0.99 && rand() > mat_opacity && alpha_skips < 12) {
                alpha_skips++;
                throughput *= mix(vec3(1.0), clamp(m0.rgb, vec3(0.25), vec3(1.0)), 0.30);
                ro = P + rd * max(hit_t * 0.0005, 0.002);
                continue;
            }

            vec3 N = N_geo;
            if (norm_slot >= 0 || norm_slot <= -1000) {
                vec3 T_interp = w * t0.xyz + bary.x * t1.xyz + bary.y * t2.xyz;
                if (hit_inst >= 0) {
                    T_interp = inst_transform_tan(hit_inst, T_interp);
                } else if (hit_dyn) {
                    T_interp = mat3(u_dyn_world_mat) * T_interp;
                }
                if (dot(T_interp, T_interp) > 1e-6) {
                    vec3 T = normalize(T_interp - dot(T_interp, N_geo) * N_geo);
                    float h_sign = ((w * t0.w + bary.x * t1.w + bary.y * t2.w) < 0.0) ? -1.0 : 1.0;
                    vec3 B = cross(N_geo, T) * h_sign;
                    vec3 n_tex = sample_norm_tex(norm_slot, uv);
                    if (flip_tan_u) n_tex.x = -n_tex.x;
                    if (flip_tan_v) n_tex.y = -n_tex.y;
                    n_tex.xy *= m2.x;
                    n_tex = normalize(n_tex);
                    N = normalize(T * n_tex.x + B * n_tex.y + N_geo * n_tex.z);
                }
            }
            bool entering = (dot(tri_N_raw, -rd) >= 0.0);
            vec3 geom_face_N = entering ? tri_N_raw : -tri_N_raw;
            if (!entering) {
                N = -N;
            }
            float ndotg_n = dot(N, geom_face_N);
            if (ndotg_n < 0.05) {
                N = normalize(N + geom_face_N * (0.05 - ndotg_n));
            }
            float ndotv_n = dot(N, -rd);
            if (ndotv_n < 0.05) {
                N = normalize(N + (-rd) * (0.05 - ndotv_n));
            }

            vec3 base_col = m0.rgb;
            if (diff_slot >= 0 || diff_slot <= -1000) {
                vec3 tex_lin = sample_diff_tex(diff_slot, uv);
                if (m2.y > 1.01 || m2.y < 0.99) tex_lin = pow(max(tex_lin, vec3(0.0)), vec3(m2.y));
                base_col *= apply_remap_vec3(tex_lin, m3);
            }
            base_col = clamp(base_col, vec3(0.0), vec3(1.0));

            float roughness = m0.a;
            if (rough_slot >= 0 || rough_slot <= -1000) {
                float r_raw = sample_rough_tex(rough_slot, uv, roughness);
                int rough_raw_code = int(floor(m2.z + 0.5));
                int rough_flags = rough_raw_code & 15;
                int rg_code = rough_raw_code >> 4;
                float rough_gamma = (rg_code > 0) ? (float(rg_code) / 100.0) : 1.0;
                bool rough_gamma_enc = (rough_flags & 1) != 0;
                bool rough_is_srgb = (rough_flags & 2) != 0;
                float r_in = rough_is_srgb ? srgb_to_lin_scalar(r_raw) : r_raw;
                if (abs(rough_gamma - 1.0) > 1e-3 && rough_gamma > 0.01) {
                    r_in = pow(max(r_in, 0.0), rough_gamma);
                }
                float r_remapped = apply_remap_float(r_in, m4);
                roughness = rough_gamma_enc ? lin_to_srgb_scalar(r_remapped) : r_remapped;
            }
            roughness = clamp(roughness, 0.04, 1.0);
            float metallic = clamp(m1.x, 0.0, 1.0);

            float mat_ior = max(m5.x, 1.0);
            float mat_trans = clamp(m5.y, 0.0, 1.0) * (1.0 - metallic);
            float mat_trans_depth = max(m5.z, 0.0);
            bool mat_thin = (int(round(m5.w)) & 1) != 0;
            vec3 trans_color = clamp(m6.rgb, vec3(0.001), vec3(1.0));
            float mat_sss = clamp(m6.w, 0.0, 1.0) * (1.0 - metallic) * (1.0 - mat_trans);
            vec3 sss_mfp = max(m7.rgb, vec3(0.002));
            float sss_g = clamp(m7.w, -0.9, 0.9);
            vec3 sss_color = clamp(m8.rgb, vec3(0.0), vec3(1.0));

            if (first_hit_mask < 0.5) {
                first_N = N;
                first_t = hit_t;
                vec3 alb_eff = mix(base_col, sss_color, mat_sss);
                alb_eff = mix(alb_eff, trans_color, mat_trans * 0.85);
                first_alb = max(mix(alb_eff, vec3(1.0), metallic * 0.85), vec3(0.12));
                first_hit_mask = 1.0;
                if (u_lighting_mode == 2) {
                    radiance = base_col * 1.8;
                    break;
                }
            }

            vec3 V = -rd;
            float f0_diel = pow((mat_ior - 1.0) / max(mat_ior + 1.0, 1.001), 2.0);
            vec3 F0 = mix(vec3(f0_diel), base_col, metallic);
            vec3 F_V = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 5.0);
            float lumF = dot(F_V, vec3(0.2126, 0.7152, 0.0722));
            float lumD = dot(mix(base_col, sss_color, mat_sss) * (1.0 - metallic), vec3(0.2126, 0.7152, 0.0722));
            float spec_prob = clamp(lumF / max(lumF + lumD, 1e-4), 0.04, 0.95);
            if (u_enable_specular == 0) spec_prob = 0.0;
            if (u_enable_diffuse == 0 && u_enable_specular == 1) spec_prob = 1.0;

            float diff_weight = (1.0 - mat_trans) * (1.0 - mat_sss * 0.85);
            vec3 direct_Lo = eval_direct_nee(
                P, geom_face_N, N, V, hit_t,
                base_col, roughness, metallic, F0, spec_prob, diff_weight
            );

            if ((diff_bounces > 0 || trans_bounces > 0) && u_firefly_clamp > 0.1) {
                float dm = max(max(direct_Lo.r, direct_Lo.g), direct_Lo.b);
                if (dm > u_firefly_clamp) direct_Lo *= u_firefly_clamp / dm;
            }
            radiance += throughput * direct_Lo;

            if (mat_trans > 0.01 && rand() < mat_trans) {
                if (trans_bounces >= 8) break;
                trans_bounces++;
                float eps_tr = max(hit_t * 0.0005, 0.002);
                float eta = mat_thin ? (1.0 / mat_ior) : (entering ? (1.0 / mat_ior) : mat_ior);
                vec3 H = (roughness < 0.06) ? N : sample_ggx_half(N, roughness, rand2());
                if (dot(H, V) < 0.0) H = -H;
                float VdotH = clamp(dot(V, H), 0.0, 1.0);
                float NdotV = max(dot(N, V), 1e-4);
                float NdotH = max(dot(N, H), 1e-4);
                float F_d = fresnel_dielectric(VdotH, eta);
                vec3 refr_dir = refract(-V, H, eta);
                bool is_tir = (dot(refr_dir, refr_dir) < 1e-6);

                if (is_tir || rand() < F_d) {
                    vec3 refl_dir = reflect(-V, H);
                    if (dot(geom_face_N, refl_dir) <= 0.0) {
                        refl_dir = normalize(refl_dir - geom_face_N * (dot(geom_face_N, refl_dir) - 0.02));
                    }
                    if (roughness >= 0.06) {
                        float G = GeometrySmithGGX(N, V, refl_dir, roughness);
                        throughput *= clamp((G * VdotH) / max(NdotV * NdotH, 1e-4), 0.0, 2.5);
                    }
                    ro = P + geom_face_N * eps_tr;
                    rd = normalize(refl_dir);
                } else if (mat_thin) {
                    vec3 thin_dir = (roughness < 0.06) ? rd : normalize(rd + (H - N) * roughness * 0.45);
                    throughput *= trans_color;
                    in_glass = false;
                    glass_sigma_a = vec3(0.0);
                    ro = P - geom_face_N * eps_tr;
                    rd = thin_dir;
                } else {
                    if (roughness >= 0.06) {
                        float G = GeometrySmithGGX(N, V, -refr_dir, roughness);
                        throughput *= clamp((G * VdotH) / max(NdotV * NdotH, 1e-4), 0.0, 2.5);
                    }
                    if (entering) {
                        in_glass = true;
                        if (mat_trans_depth > 1e-4) {
                            glass_sigma_a = -log(trans_color) / mat_trans_depth;
                        } else {
                            glass_sigma_a = vec3(0.0);
                            throughput *= trans_color;
                        }
                    } else {
                        in_glass = false;
                        glass_sigma_a = vec3(0.0);
                    }
                    ro = P - geom_face_N * eps_tr;
                    rd = normalize(refr_dir);
                }
                last_brdf_pdf = (roughness < 0.08) ? 1e4 : eval_brdf_pdf(N, V, rd, roughness, 1.0);
                if (trans_bounces >= 4) {
                    float p_rr = clamp(max(max(throughput.r, throughput.g), throughput.b), 0.1, 0.98);
                    if (rand() > p_rr) break;
                    throughput /= p_rr;
                }
                continue;
            }

            if (diff_bounces >= max_b) break;

            vec3 next_dir;
            if (rand() < spec_prob) {
                vec3 H = sample_ggx_half(N, roughness, rand2());
                next_dir = reflect(-V, H);
                if (dot(N, next_dir) <= 0.005) {
                    next_dir = normalize(next_dir + N * (0.02 - dot(N, next_dir)));
                }
                float VdotH = max(dot(V, H), 0.005);
                float NdotV = max(dot(N, V), 0.005);
                float NdotH = max(dot(N, H), 0.005);
                vec3 F_H = fresnelSchlick(VdotH, F0);
                float G = GeometrySmithGGX(N, V, next_dir, roughness);
                vec3 brdf_weight = (F_H * G * VdotH) / max(spec_prob * NdotV * NdotH, 1e-4);
                throughput *= clamp(brdf_weight, vec3(0.0), vec3(3.0));
                last_brdf_pdf = eval_brdf_pdf(N, V, next_dir, roughness, spec_prob);
            } else if (mat_sss > 0.01 && u_enable_diffuse == 1 && rand() < mat_sss) {
                float mpu = max(u_meters_per_unit, 1e-4);
                vec3 alpha_s = chiang_single_scatter_albedo(sss_color);
                vec3 sigma_t = (1.0 / sss_mfp) * mpu;
                float eps_s = max(hit_t * 0.0005, 0.002);
                vec3 sss_ro = P - geom_face_N * eps_s;
                vec3 sss_rd = sample_cosine_hemisphere(-geom_face_N, rand2());
                throughput *= (vec3(1.0) - F_V) / max(1.0 - spec_prob, 1e-4);

                bool exited = false;
                for (int s_step = 0; s_step < 12; s_step++) {
                    int ch = clamp(int(rand() * 3.0), 0, 2);
                    float st_c = (ch == 0) ? sigma_t.r : ((ch == 1) ? sigma_t.g : sigma_t.b);
                    float d_free = -log(max(1.0 - rand(), 1e-5)) / max(st_c, 1e-4);

                    float sss_t;
                    int sss_tri;
                    vec2 sss_bary;
                    int sss_inst;
                    bool hit_wall = trace_bvh_closest(sss_ro, sss_rd, sss_t, sss_tri, sss_bary, sss_inst);
                    if (hit_wall && sss_t <= d_free) {
                        vec3 T_seg = exp(-sigma_t * max(sss_t, 0.0));
                        float pdf_exit = (T_seg.r + T_seg.g + T_seg.b) / 3.0;
                        throughput *= T_seg / max(pdf_exit, 1e-5);

                        int ei0 = sss_tri * 3;
                        float ew = 1.0 - sss_bary.x - sss_bary.y;
                        vec3 en0 = b_norms[ei0].xyz;
                        vec3 en1 = b_norms[ei0 + 1].xyz;
                        vec3 en2 = b_norms[ei0 + 2].xyz;
                        vec3 out_N = normalize(ew * en0 + sss_bary.x * en1 + sss_bary.y * en2);
                        if (sss_inst >= 0) {
                            out_N = inst_transform_norm(sss_inst, out_N);
                        } else if (u_dyn_bvh_root >= 0 && sss_tri >= u_dyn_tri_start) {
                            out_N = normalize(u_dyn_norm_mat * out_N);
                        }
                        if (dot(out_N, sss_rd) < 0.0) out_N = -out_N;
                        vec3 P_exit = sss_ro + sss_rd * sss_t;

                        vec3 exit_nee = eval_direct_nee(
                            P_exit, out_N, out_N, -sss_rd, sss_t,
                            vec3(1.0), 0.5, 0.0, vec3(0.04), 0.0, 1.0
                        );
                        radiance += throughput * exit_nee;
                        ro = P_exit + out_N * eps_s;
                        next_dir = sample_cosine_hemisphere(out_N, rand2());
                        last_brdf_pdf = max(dot(out_N, next_dir) / PI, 1e-6);
                        exited = true;
                        break;
                    }
                    if (!hit_wall) break;
                    vec3 T_seg = exp(-sigma_t * d_free);
                    float pdf_scat = dot(sigma_t * T_seg, vec3(1.0 / 3.0));
                    throughput *= (alpha_s * sigma_t * T_seg) / max(pdf_scat, 1e-5);
                    sss_ro = sss_ro + sss_rd * d_free;
                    sss_rd = sample_henyey_greenstein(sss_rd, sss_g, rand2());
                    if (s_step >= 2) {
                        float p_rr = clamp(max(max(throughput.r, throughput.g), throughput.b), 0.05, 0.95);
                        if (rand() > p_rr) break;
                        throughput /= p_rr;
                    }
                }
                if (!exited) break;
                diff_bounces++;
                rd = normalize(next_dir);
                continue;
            } else {
                next_dir = sample_cosine_hemisphere(N, rand2());
                if (dot(N, next_dir) <= 0.001) break;
                vec3 kD = (vec3(1.0) - F_V) * (1.0 - metallic);
                throughput *= (kD * base_col) / max(1.0 - spec_prob, 1e-4);
                last_brdf_pdf = eval_brdf_pdf(N, V, next_dir, roughness, spec_prob);
            }

            if (dot(geom_face_N, next_dir) < 0.0) {
                next_dir = normalize(next_dir - geom_face_N * (dot(geom_face_N, next_dir) - 0.02));
            }

            diff_bounces++;
            if (diff_bounces >= 2) {
                float p = clamp(max(max(throughput.r, throughput.g), throughput.b), 0.05, 0.95);
                if (rand() > p) break;
                throughput /= p;
            }

            ro = P + geom_face_N * max(hit_t * 0.0005, 0.002);
            rd = normalize(next_dir);
        }

        if (u_firefly_clamp > 0.1 && first_hit_mask > 0.5) {
            float lum = dot(radiance, vec3(0.2126, 0.7152, 0.0722));
            float lim = max(u_firefly_clamp * 6.0, 20.0);
            if (lum > lim) radiance *= lim / lum;
        }
        return max(radiance, vec3(0.0));
    }

    void main() {
        if (gl_LocalInvocationIndex == 0u) {
            wg_active_cnt = 0u;
        }
        barrier();

        ivec2 ipx = ivec2(gl_GlobalInvocationID.xy);
        int res_w = int(u_resolution.x + 0.5);
        int res_h = int(u_resolution.y + 0.5);
        bool in_bounds = (ipx.x < res_w && ipx.y < res_h);
        bool px_needs_more = false;

        if (in_bounds) {
            vec4 prev_data = (u_sample_count > 0) ? imageLoad(img_prev_accum, ipx) : vec4(0.0);
            vec4 prev_a = (u_sample_count > 0) ? imageLoad(img_prev_albedo, ipx) : vec4(0.0);

            bool already_converged = false;
            if (u_adaptive_sampling == 1 && u_interactive_mode == 0 && u_sample_count > 0 && prev_data.a < -0.5) {
                float conv_n = -prev_data.a;
                already_converged = true;
                if (conv_n >= float(u_sample_count) - 0.5) {
                    imageStore(img_out_accum, ipx, prev_data);
                    imageStore(img_out_albedo, ipx, prev_a);
                    // Preserve existing G-Buffer (normal + depth) so denoiser and depth-occlusion stay intact
                }
            }

            if (!already_converged) {
                px_needs_more = true;
                uvec2 px = uvec2(ipx);
                uint seed_in = px.x * 1973u + px.y * 9277u + uint(u_sample_count + 1) * 26699u + uint(u_frame_seed * 65536.0);
                rng_state = pcg_hash(seed_in);

                int spf = max(u_spf, 1);
                vec3 rad_sum = vec3(0.0);
                vec3 prim_N = vec3(0.0, 1.0, 0.0);
                float prim_t = -1.0;
                vec3 prim_alb = vec3(0.0);
                float prim_hit = 0.0;
                int hit_cnt = 0;

                vec2 frag_xy = vec2(ipx) + vec2(0.5);
                vec2 q_shift = vec2(
                    fract(sin(dot(vec2(px), vec2(12.9898, 78.233))) * 43758.5453),
                    fract(sin(dot(vec2(px), vec2(39.3468, 11.135))) * 24634.6345)
                );

                for (int s = 0; s < spf; s++) {
                    vec2 jitter = (u_sample_count == 0 && s == 0)
                        ? vec2(0.0)
                        : (fract(q_shift + float(u_sample_count + s) * vec2(0.7548776662, 0.5698402910)) - 0.5);
                    vec2 uv = (frag_xy + jitter) / max(u_resolution, vec2(1.0));
                    vec2 ndc = uv * 2.0 - 1.0;
                    vec4 ray_eye = u_inv_proj * vec4(ndc, -1.0, 1.0);
                    ray_eye = vec4(ray_eye.xy, -1.0, 0.0);
                    vec3 ray_world = normalize((u_inv_view * ray_eye).xyz);

                    vec3 fN, fAlb;
                    float ft, fHit;
                    rad_sum += trace_path(u_eye_pos, ray_world, fN, ft, fAlb, fHit);
                    if (fHit > 0.5) hit_cnt++;
                    if (s == 0 || (prim_hit < 0.5 && fHit > 0.5)) {
                        prim_N = fN; prim_t = ft; prim_alb = fAlb; prim_hit = fHit;
                    }
                }

                vec3 sample_rad = rad_sum / float(spf);
                float n_cur = float(u_sample_count + spf);
                float w = float(spf) / n_cur;
                float cur_cov = float(hit_cnt) / float(spf);
                float cov = (u_sample_count <= 0) ? cur_cov : mix(prev_a.a, cur_cov, w);
                vec3 prev_rad = prev_data.rgb;
                vec3 final_rad = (u_sample_count <= 0) ? sample_rad : mix(prev_rad, sample_rad, w);

                float accum_state = 0.0;
                if (u_sample_count > 0) {
                    float lum_new = max(dot(sample_rad, vec3(0.2126, 0.7152, 0.0722)), 0.0);
                    float lum_old = max(dot(prev_rad, vec3(0.2126, 0.7152, 0.0722)), 0.0);
                    float lum_cur = max(dot(final_rad, vec3(0.2126, 0.7152, 0.0722)), 0.0);
                    float p_new = sqrt(lum_new / (1.0 + lum_new));
                    float p_old = sqrt(lum_old / (1.0 + lum_old));
                    float p_cur = sqrt(lum_cur / (1.0 + lum_cur));
                    float m2_prev = max(prev_data.a, 0.0);
                    bool is_silhouette = (cov > 0.001 && cov < 0.999);
                    float m2_new = is_silhouette ? m2_prev : max(0.0, m2_prev + float(spf) * (p_new - p_old) * (p_new - p_cur));
                    accum_state = m2_new;

                    if (u_adaptive_sampling == 1 && u_interactive_mode == 0) {
                        if (cov < 0.001 && m2_new < 1e-6 && (u_sample_count + spf) >= 4) {
                            accum_state = -n_cur;
                        } else if (is_silhouette) {
                            if ((u_sample_count + spf) >= max(u_adaptive_min_samples, 24)) {
                                accum_state = -n_cur;
                            }
                        } else if ((u_sample_count + spf) >= u_adaptive_min_samples) {
                            float variance = m2_new / max(n_cur - 1.0, 1.0);
                            float std_err = sqrt(variance / max(n_cur, 1.0));
                            float rel_err = std_err / max(p_cur, 0.25);
                            if (rel_err < u_adaptive_threshold) {
                                accum_state = -n_cur;
                            }
                        }
                    }
                }

                if (accum_state < -0.5) {
                    px_needs_more = false;
                }

                imageStore(img_out_accum, ipx, vec4(final_rad, accum_state));
                if (u_sample_count == 0) {
                    imageStore(img_gbuf, ipx, vec4(prim_N * 0.5 + 0.5, prim_t));
                } else if (prim_hit > 0.5) {
                    vec4 prev_g = imageLoad(img_gbuf, ipx);
                    if (prev_g.w < 0.0) {
                        imageStore(img_gbuf, ipx, vec4(prim_N * 0.5 + 0.5, prim_t));
                    } else if (u_sample_count < 8 && abs(prev_g.w - prim_t) < max(prim_t * 0.05, 0.05)) {
                        vec3 avg_n = normalize(mix(prev_g.xyz * 2.0 - 1.0, prim_N, w));
                        imageStore(img_gbuf, ipx, vec4(avg_n * 0.5 + 0.5, mix(prev_g.w, prim_t, w)));
                    }
                }
                vec3 blended_a = prev_a.rgb;
                if (prim_hit > 0.5) {
                    blended_a = (u_sample_count <= 0 || prev_a.a < 0.001) ? prim_alb : mix(prev_a.rgb, prim_alb, w);
                }
                imageStore(img_out_albedo, ipx, vec4(blended_a, cov));
            }
        }

        if (px_needs_more) {
            atomicAdd(wg_active_cnt, 1u);
        }
        barrier();
        if (gl_LocalInvocationIndex == 0u && wg_active_cnt > 0u) {
            atomicAdd(b_active_pixels, wg_active_cnt);
        }
    }
    """

    UNIFORM_NAMES = (
        "u_diff_array", "u_norm_array", "u_rough_array", "u_opacity_array",
        "u_has_diff_array", "u_has_norm_array", "u_has_rough_array", "u_has_opacity_array",
        "u_dome_map", "u_dome_cdf",
        "u_inv_proj", "u_inv_view", "u_eye_pos", "u_resolution",
        "u_sample_count", "u_spf", "u_max_bounces", "u_num_tris", "u_num_nodes",
        "u_static_num_nodes", "u_use_tlas", "u_dyn_bvh_root", "u_dyn_tri_start",
        "u_dyn_world_mat", "u_dyn_inv_mat", "u_dyn_norm_mat",
        "u_firefly_clamp", "u_rtx_mode", "u_interactive_mode", "u_frame_seed",
        "u_adaptive_sampling", "u_adaptive_min_samples", "u_adaptive_threshold",
        "u_lighting_mode", "u_has_dome_light", "u_has_dome_map", "u_has_dome_cdf", "u_dome_colorspace",
        "u_dome_color", "u_dome_intensity", "u_dome_rot_mat",
        "u_show_dome_bg", "u_bg_color",
        "u_enable_shadows", "u_enable_diffuse", "u_enable_specular",
        "u_meters_per_unit",
        "u_num_lights",
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self._tried: bool = False
        self._loc: Dict[str, int] = {}
        self.loc_light_type = [-1] * 8
        self.loc_light_pos = [-1] * 8
        self.loc_light_dir = [-1] * 8
        self.loc_light_right = [-1] * 8
        self.loc_light_up = [-1] * 8
        self.loc_light_size = [-1] * 8
        self.loc_light_color = [-1] * 8
        self.loc_light_intensity = [-1] * 8
        self.loc_light_radius = [-1] * 8
        self.loc_light_cone_angle = [-1] * 8
        self.loc_light_cone_softness = [-1] * 8
        self.loc_light_is_dome_virtual = [-1] * 8

    def ensure_compiled(self) -> bool:
        if self._tried:
            return self.is_valid
        self._tried = True
        try:
            cs = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
            GL.glShaderSource(cs, self.CS_CODE)
            GL.glCompileShader(cs)
            if not GL.glGetShaderiv(cs, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(cs)
                print(f"[PathTracerComputeShader Compile Error]: {log}")
                GL.glDeleteShader(cs)
                self.is_valid = False
                return False
            prog = GL.glCreateProgram()
            GL.glAttachShader(prog, cs)
            GL.glLinkProgram(prog)
            GL.glDeleteShader(cs)
            if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
                log = GL.glGetProgramInfoLog(prog)
                print(f"[PathTracerComputeShader Link Error]: {log}")
                GL.glDeleteProgram(prog)
                self.is_valid = False
                return False
            self.program = int(prog)
            self.is_valid = True
            for name in self.UNIFORM_NAMES:
                self._loc[name] = GL.glGetUniformLocation(self.program, name)
            for i in range(8):
                self.loc_light_type[i] = GL.glGetUniformLocation(self.program, f"u_light_type[{i}]")
                self.loc_light_pos[i] = GL.glGetUniformLocation(self.program, f"u_light_pos[{i}]")
                self.loc_light_dir[i] = GL.glGetUniformLocation(self.program, f"u_light_dir[{i}]")
                self.loc_light_right[i] = GL.glGetUniformLocation(self.program, f"u_light_right[{i}]")
                self.loc_light_up[i] = GL.glGetUniformLocation(self.program, f"u_light_up[{i}]")
                self.loc_light_size[i] = GL.glGetUniformLocation(self.program, f"u_light_size[{i}]")
                self.loc_light_color[i] = GL.glGetUniformLocation(self.program, f"u_light_color[{i}]")
                self.loc_light_intensity[i] = GL.glGetUniformLocation(self.program, f"u_light_intensity[{i}]")
                self.loc_light_radius[i] = GL.glGetUniformLocation(self.program, f"u_light_radius[{i}]")
                self.loc_light_cone_angle[i] = GL.glGetUniformLocation(self.program, f"u_light_cone_angle[{i}]")
                self.loc_light_cone_softness[i] = GL.glGetUniformLocation(self.program, f"u_light_cone_softness[{i}]")
                self.loc_light_is_dome_virtual[i] = GL.glGetUniformLocation(self.program, f"u_light_is_dome_virtual[{i}]")
            return True
        except Exception:
            self.is_valid = False
            return False

    def get_loc(self, name: str) -> int:
        return self._loc.get(name, -1)

    def bind(self):
        if self.program:
            GL.glUseProgram(self.program)

    def unbind(self):
        GL.glUseProgram(0)
