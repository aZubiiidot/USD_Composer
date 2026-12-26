"""OpenGL 4.5 NPOT-safe Hi-Z Pyramid, Hi-Z Screen-Space Reflections, and SSGI Compute Shaders."""

from __future__ import annotations

from typing import Optional
from OpenGL import GL

from usd_composer.renderer.math_culling import GLShaderProgramMixin
from usd_composer.renderer.shaders.clustered_lighting import _compile_cs_program
from usd_composer.renderer.shaders.common_glsl import GLSL_OCTAHEDRAL, GLSL_SAFE_MATH


class HiZCopyDepthCS(GLShaderProgramMixin):
    """Copies DEPTH32F G-Buffer depth into R32F Hi-Z Mip 0."""

    CS_CODE = """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(r32f, binding = 0) writeonly uniform image2D u_out_hiz;
    uniform sampler2D u_depth_tex;
    uniform ivec2 u_dst_size;

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_dst_size.x || px.y >= u_dst_size.y) return;
        float d = texelFetch(u_depth_tex, px, 0).r;
        imageStore(u_out_hiz, px, vec4(d, 0.0, 0.0, 1.0));
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_depth_tex = -1
        self.loc_dst_size = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "HiZCopyDepthCS")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_depth_tex = GL.glGetUniformLocation(prog, "u_depth_tex")
        self.loc_dst_size = GL.glGetUniformLocation(prog, "u_dst_size")
        GL.glUseProgram(prog)
        if self.loc_depth_tex != -1:
            GL.glUniform1i(self.loc_depth_tex, 0)
        GL.glUseProgram(0)


class HiZDownsampleCS(GLShaderProgramMixin):
    """NPOT-safe conservative min-depth Hi-Z mipmap generator (pulls extra odd-edge texels)."""

    CS_CODE = """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(r32f, binding = 0) writeonly uniform image2D u_dst_hiz;
    uniform sampler2D u_src_hiz;
    uniform int u_src_mip;
    uniform ivec2 u_src_size;
    uniform ivec2 u_dst_size;

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_dst_size.x || px.y >= u_dst_size.y) return;

        ivec2 base = px * 2;
        ivec2 max_c = u_src_size - ivec2(1);
        float d00 = texelFetch(u_src_hiz, clamp(base, ivec2(0), max_c), u_src_mip).r;
        float d10 = texelFetch(u_src_hiz, clamp(base + ivec2(1, 0), ivec2(0), max_c), u_src_mip).r;
        float d01 = texelFetch(u_src_hiz, clamp(base + ivec2(0, 1), ivec2(0), max_c), u_src_mip).r;
        float d11 = texelFetch(u_src_hiz, clamp(base + ivec2(1, 1), ivec2(0), max_c), u_src_mip).r;
        float d_min = min(min(d00, d10), min(d01, d11));

        bool extra_x = ((u_src_size.x & 1) != 0) && (px.x == u_dst_size.x - 1);
        bool extra_y = ((u_src_size.y & 1) != 0) && (px.y == u_dst_size.y - 1);
        if (extra_x) {
            float e0 = texelFetch(u_src_hiz, clamp(base + ivec2(2, 0), ivec2(0), max_c), u_src_mip).r;
            float e1 = texelFetch(u_src_hiz, clamp(base + ivec2(2, 1), ivec2(0), max_c), u_src_mip).r;
            d_min = min(d_min, min(e0, e1));
        }
        if (extra_y) {
            float f0 = texelFetch(u_src_hiz, clamp(base + ivec2(0, 2), ivec2(0), max_c), u_src_mip).r;
            float f1 = texelFetch(u_src_hiz, clamp(base + ivec2(1, 2), ivec2(0), max_c), u_src_mip).r;
            d_min = min(d_min, min(f0, f1));
        }
        if (extra_x && extra_y) {
            float c22 = texelFetch(u_src_hiz, clamp(base + ivec2(2, 2), ivec2(0), max_c), u_src_mip).r;
            d_min = min(d_min, c22);
        }
        imageStore(u_dst_hiz, px, vec4(d_min, 0.0, 0.0, 1.0));
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_src_hiz = -1
        self.loc_src_mip = -1
        self.loc_src_size = -1
        self.loc_dst_size = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "HiZDownsampleCS")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_src_hiz = GL.glGetUniformLocation(prog, "u_src_hiz")
        self.loc_src_mip = GL.glGetUniformLocation(prog, "u_src_mip")
        self.loc_src_size = GL.glGetUniformLocation(prog, "u_src_size")
        self.loc_dst_size = GL.glGetUniformLocation(prog, "u_dst_size")
        GL.glUseProgram(prog)
        if self.loc_src_hiz != -1:
            GL.glUniform1i(self.loc_src_hiz, 0)
        GL.glUseProgram(0)


class HiZSSRComputeShader(GLShaderProgramMixin):
    """Hierarchical Z Screen-Space Reflections with roughness cone mip sampling & Ortho support."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ssr;

    uniform sampler2D u_gbuf_rt1;
    uniform sampler2D u_gbuf_depth;
    uniform sampler2D u_hiz_tex;
    uniform sampler2D u_prev_hdr_tex;

    uniform mat4 u_inv_proj;
    uniform mat4 u_proj;
    uniform mat4 u_inv_view;
    uniform mat4 u_prev_vp;
    uniform ivec2 u_viewport_size;
    uniform int u_hiz_mip_count;
    uniform float u_hdr_max_mip;
    uniform int u_is_ortho;
    uniform float u_roughness_cutoff;
    uniform float u_frame_jitter;
    uniform float u_stage_meters_per_unit;

    const float PI = 3.14159265359;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + """
    vec3 reconstruct_view_pos(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return vp.xyz / max(abs(vp.w), 1e-6);
    }

    vec3 project_to_uv_z(vec3 view_pos) {
        vec4 cp = u_proj * vec4(view_pos, 1.0);
        vec3 ndc = cp.xyz / max(abs(cp.w), 1e-6);
        return ndc * 0.5 + 0.5;
    }

    vec3 sample_ggx_half(vec2 xi, vec3 N, float roughness) {
        float a = roughness * roughness;
        float phi = 2.0 * PI * xi.x;
        float cos_t = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0, 1.0));
        float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        vec3 up = (abs(N.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 T = safe_normalize(cross(up, N), vec3(1.0, 0.0, 0.0));
        vec3 B = cross(N, T);
        return safe_normalize(T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + N * cos_t, N);
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_viewport_size.x || px.y >= u_viewport_size.y) return;

        float depth = texelFetch(u_gbuf_depth, px, 0).r;
        if (depth >= 0.99999) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }
        vec4 rt1 = texelFetch(u_gbuf_rt1, px, 0);
        float roughness = clamp(rt1.z, 0.04, 1.0);
        float cutoff = clamp(u_roughness_cutoff, 0.08, 0.98);
        if (roughness > cutoff) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }

        vec2 uv = (vec2(px) + 0.5) / vec2(u_viewport_size);
        vec3 P_v = reconstruct_view_pos(uv, depth);
        vec3 N_v = oct_decode(rt1.xy);
        vec3 V_v = (u_is_ortho == 1) ? vec3(0.0, 0.0, 1.0) : safe_normalize(-P_v, vec3(0.0, 0.0, 1.0));

        float ign1 = fract(52.9829189 * fract(dot(vec2(px) + 0.5, vec2(0.06711056, 0.00583715))) + u_frame_jitter);
        float ign2 = fract(ign1 * 17.319 + 0.37 + u_frame_jitter * 0.61803399);
        vec3 H_v = (roughness > 0.08) ? sample_ggx_half(vec2(ign1, ign2 * 0.85), N_v, roughness) : N_v;
        vec3 R_v = reflect(-V_v, H_v);
        if (dot(R_v, N_v) <= 0.001) {
            R_v = reflect(-V_v, N_v);
        }

        // Clamp ray end before crossing near plane in perspective view
        float ray_len = (u_is_ortho == 1) ? 40.0 : clamp(abs(P_v.z) * 4.0, 8.0, 120.0);
        if (u_is_ortho == 0 && R_v.z > 0.001) {
            float max_fwd = max((-0.05 - P_v.z) / R_v.z, 0.05);
            ray_len = min(ray_len, max_fwd);
        }

        // Scale self-intersection origin bias and thickness threshold by stage metersPerUnit
        float inv_mpu = 1.0 / clamp(u_stage_meters_per_unit > 1e-6 ? u_stage_meters_per_unit : 1.0, 1e-4, 100.0);
        float origin_bias = max(0.015 * inv_mpu, abs(P_v.z) * 0.004);
        vec3 P_start_v = P_v + N_v * origin_bias;
        vec3 p0_s = project_to_uv_z(P_start_v);
        vec3 p1_s = project_to_uv_z(P_start_v + R_v * ray_len);
        vec3 d_s = p1_s - p0_s;
        if (length(d_s.xy) < 1e-5) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }

        // Hierarchical ray march across min-depth Hi-Z pyramid
        int max_mip = max(u_hiz_mip_count - 1, 0);
        int mip = min(2, max_mip);
        float t_min = max(1.75 / max(float(max(u_viewport_size.x, u_viewport_size.y)) * length(d_s.xy), 1e-4), 0.002);
        float t = t_min;
        bool hit = false;
        vec2 hit_uv = vec2(0.0);
        float hit_depth = 1.0;

        for (int iter = 0; iter < 48; iter++) {
            if (t >= 1.0) break;
            vec3 cur_s = p0_s + d_s * t;
            if (cur_s.x < 0.0 || cur_s.x > 1.0 || cur_s.y < 0.0 || cur_s.y > 1.0 || cur_s.z <= 0.0 || cur_s.z >= 1.0) {
                break;
            }
            float hiz_d = textureLod(u_hiz_tex, cur_s.xy, float(mip)).r;
            if (cur_s.z >= hiz_d) {
                if (mip == 0) {
                    if (hiz_d < 0.99995) {
                        vec3 ray_v = reconstruct_view_pos(cur_s.xy, cur_s.z);
                        vec3 hit_v = reconstruct_view_pos(cur_s.xy, hiz_d);
                        float thick = abs(ray_v.z - hit_v.z);
                        float max_thick = max(0.08 * inv_mpu, abs(hit_v.z) * 0.035);
                        if (thick <= max_thick) {
                            // Binary refinement around hit
                            float lo = max(t_min, t - 0.035);
                            float hi = t;
                            for (int b = 0; b < 5; b++) {
                                float mid = 0.5 * (lo + hi);
                                vec3 ms = p0_s + d_s * mid;
                                float md = textureLod(u_hiz_tex, clamp(ms.xy, 0.0, 1.0), 0.0).r;
                                if (ms.z >= md) hi = mid; else lo = mid;
                            }
                            vec3 fs = p0_s + d_s * hi;
                            vec2 cand_uv = clamp(fs.xy, 0.001, 0.999);
                            float fd = textureLod(u_hiz_tex, cand_uv, 0.0).r;
                            if (fd < 0.99995 && length((cand_uv - uv) * vec2(u_viewport_size)) > 1.5) {
                                vec3 hit_N = oct_decode(textureLod(u_gbuf_rt1, cand_uv, 0.0).xy);
                                if (dot(R_v, hit_N) <= 0.15) {
                                    hit = true;
                                    hit_uv = cand_uv;
                                    hit_depth = fd;
                                    break;
                                }
                            }
                        }
                    }
                    t += max(0.015, t * 0.04);
                } else {
                    mip--;
                }
            } else {
                float step_sz = max(1.0 / float(max(u_viewport_size.x >> mip, 1)), 0.004) / max(length(d_s.xy), 0.1);
                t += step_sz * 1.15;
                if (mip < max_mip && (iter & 3) == 3) {
                    mip++;
                }
            }
        }

        if (!hit) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }

        vec3 hit_v = reconstruct_view_pos(hit_uv, hit_depth);
        vec3 hit_w = (u_inv_view * vec4(hit_v, 1.0)).xyz;
        vec4 prev_cp = u_prev_vp * vec4(hit_w, 1.0);
        if (prev_cp.w <= 1e-5) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }
        vec2 prev_uv = (prev_cp.xy / prev_cp.w) * 0.5 + 0.5;
        if (prev_uv.x <= 0.001 || prev_uv.x >= 0.999 || prev_uv.y <= 0.001 || prev_uv.y >= 0.999) {
            imageStore(u_out_ssr, px, vec4(0.0));
            return;
        }

        float screen_dist_px = length((hit_uv - uv) * vec2(u_viewport_size));
        float cone_tan = tan(clamp(roughness * roughness * 0.65, 0.0, 1.1));
        float mip_lod = clamp(log2(max(screen_dist_px * cone_tan, 1.0)), 0.0, u_hdr_max_mip);
        vec3 ssr_rad = max(textureLod(u_prev_hdr_tex, prev_uv, mip_lod).rgb, vec3(0.0));

        vec2 edge_d = min(hit_uv, 1.0 - hit_uv);
        float edge_fade = smoothstep(0.0, 0.075, min(edge_d.x, edge_d.y));
        vec2 p_edge = min(prev_uv, 1.0 - prev_uv);
        edge_fade *= smoothstep(0.0, 0.05, min(p_edge.x, p_edge.y));
        float rough_fade = 1.0 - smoothstep(cutoff * 0.45, cutoff, roughness);
        float conf = clamp(edge_fade * rough_fade, 0.0, 1.0);
        imageStore(u_out_ssr, px, vec4(clamp(ssr_rad, vec3(0.0), vec3(65000.0)), conf));
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "HiZSSRComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_gbuf_rt1", "u_gbuf_depth", "u_hiz_tex", "u_prev_hdr_tex",
            "u_inv_proj", "u_proj", "u_inv_view", "u_prev_vp",
            "u_viewport_size", "u_hiz_mip_count", "u_hdr_max_mip",
            "u_is_ortho", "u_roughness_cutoff", "u_frame_jitter", "u_stage_meters_per_unit",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (("u_gbuf_rt1", 0), ("u_gbuf_depth", 1), ("u_hiz_tex", 2), ("u_prev_hdr_tex", 3)):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


class SSGIComputeShader(GLShaderProgramMixin):
    """Screen-Space Global Illumination Compute Shader (cosine hemisphere Hi-Z rays)."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ssgi;

    uniform sampler2D u_gbuf_rt1;
    uniform sampler2D u_gbuf_depth;
    uniform sampler2D u_hiz_tex;
    uniform sampler2D u_prev_hdr_tex;

    uniform mat4 u_inv_proj;
    uniform mat4 u_proj;
    uniform mat4 u_inv_view;
    uniform mat4 u_prev_vp;
    uniform ivec2 u_ssgi_size;
    uniform ivec2 u_full_size;
    uniform float u_hdr_max_mip;
    uniform int u_is_ortho;
    uniform float u_frame_jitter;
    uniform float u_stage_meters_per_unit;

    const float PI = 3.14159265359;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + """
    vec3 reconstruct_view_pos(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return vp.xyz / max(abs(vp.w), 1e-6);
    }

    vec3 project_to_uv_z(vec3 view_pos) {
        vec4 cp = u_proj * vec4(view_pos, 1.0);
        vec3 ndc = cp.xyz / max(abs(cp.w), 1e-6);
        return ndc * 0.5 + 0.5;
    }

    vec3 cosine_hemisphere(vec2 xi, vec3 N) {
        float phi = 2.0 * PI * xi.x;
        float r = sqrt(clamp(xi.y, 0.0, 1.0));
        float z = sqrt(max(0.0, 1.0 - xi.y));
        vec3 up = (abs(N.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 T = safe_normalize(cross(up, N), vec3(1.0, 0.0, 0.0));
        vec3 B = cross(N, T);
        return safe_normalize(T * (cos(phi) * r) + B * (sin(phi) * r) + N * z, N);
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_ssgi_size.x || px.y >= u_ssgi_size.y) return;

        vec2 uv = (vec2(px) + 0.5) / vec2(u_ssgi_size);
        float depth = textureLod(u_gbuf_depth, uv, 0.0).r;
        if (depth >= 0.99999) {
            imageStore(u_out_ssgi, px, vec4(0.0));
            return;
        }

        vec3 P_v = reconstruct_view_pos(uv, depth);
        vec3 N_v = oct_decode(textureLod(u_gbuf_rt1, uv, 0.0).xy);

        float inv_mpu = 1.0 / clamp(u_stage_meters_per_unit > 1e-6 ? u_stage_meters_per_unit : 1.0, 1e-4, 100.0);
        float origin_bias = max(0.008 * inv_mpu, abs(P_v.z) * 0.004);
        vec3 P_start_v = P_v + N_v * origin_bias;
        vec3 p0_s = project_to_uv_z(P_start_v);
        if (p0_s.x < 0.001 || p0_s.x > 0.999 || p0_s.y < 0.001 || p0_s.y > 0.999) {
            imageStore(u_out_ssgi, px, vec4(0.0));
            return;
        }

        float ign1 = fract(52.9829189 * fract(dot(vec2(px) + 0.5, vec2(0.06711056, 0.00583715))) + u_frame_jitter * 0.75487767);
        float ign2 = fract(ign1 * 13.713 + 0.29 + u_frame_jitter * 0.56984029);

        const int NUM_RAYS = 8;
        const int NUM_STEPS = 16;
        vec3 irrad_sum = vec3(0.0);
        float hit_cnt = 0.0;
        float ray_world_len = (u_is_ortho == 1) ? (8.0 * inv_mpu) : clamp(abs(P_v.z) * 1.4, 2.5 * inv_mpu, 25.0 * inv_mpu);
        float min_self_dist = max(0.025 * inv_mpu, abs(P_v.z) * 0.012);

        for (int ri = 0; ri < NUM_RAYS; ri++) {
            float u1 = fract(ign1 + (float(ri) + 0.5) / float(NUM_RAYS));
            float u2_raw = fract(ign2 + float(ri) * 0.61803399);
            // Enforce minimum elevation (~20 deg) to avoid grazing coplanar self-hits on flat floors
            float u2 = clamp(u2_raw * 0.88, 0.0, 0.88);
            vec3 dir_v = cosine_hemisphere(vec2(u1, u2), N_v);
            if (dot(dir_v, N_v) < 0.25) continue;

            float rl = ray_world_len;
            if (u_is_ortho == 0 && dir_v.z > 0.001) {
                rl = min(rl, max((-0.05 - P_start_v.z) / dir_v.z, 0.05));
            }
            vec3 p1_s = project_to_uv_z(P_start_v + dir_v * rl);
            vec3 d_s = p1_s - p0_s;
            if (length(d_s.xy) < 1e-4) continue;

            for (int si = 1; si <= NUM_STEPS; si++) {
                float t = (float(si) + 0.25 * fract(ign2 + float(ri) * 0.38196601)) / float(NUM_STEPS);
                vec3 cs = p0_s + d_s * (t * t);
                if (cs.x < 0.002 || cs.x > 0.998 || cs.y < 0.002 || cs.y > 0.998 || cs.z <= 0.0 || cs.z >= 1.0) break;
                float sd = textureLod(u_hiz_tex, cs.xy, 1.0).r;
                if (sd >= 0.99995) continue;
                if (cs.z >= sd) {
                    vec3 rv = reconstruct_view_pos(cs.xy, cs.z);
                    vec3 hv = reconstruct_view_pos(cs.xy, sd);
                    vec3 delta_v = hv - P_v;
                    float dist_v = length(delta_v);
                    float plane_eps = max(0.015 * inv_mpu, dist_v * 0.06);
                    // Reject coplanar floor/wall self-hits and continue marching
                    if (dist_v < min_self_dist || dot(delta_v, N_v) < plane_eps) {
                        continue;
                    }
                    float thickness = max(0.45 * inv_mpu, abs(hv.z) * 0.18);
                    if (abs(rv.z - hv.z) <= thickness) {
                        vec3 hw = (u_inv_view * vec4(hv, 1.0)).xyz;
                        vec4 pcp = u_prev_vp * vec4(hw, 1.0);
                        if (pcp.w > 1e-5) {
                            vec2 puv = (pcp.xy / pcp.w) * 0.5 + 0.5;
                            if (puv.x > 0.001 && puv.x < 0.999 && puv.y > 0.001 && puv.y < 0.999) {
                                vec3 hit_col = max(textureLod(u_prev_hdr_tex, puv, min(2.0, u_hdr_max_mip)).rgb, vec3(0.0));
                                irrad_sum += min(hit_col, vec3(32.0));
                                hit_cnt += 1.0;
                            }
                        }
                    }
                    break;
                }
            }
        }

        vec3 avg_irrad = irrad_sum / float(NUM_RAYS);
        float hit_frac = clamp(hit_cnt / float(NUM_RAYS), 0.0, 1.0);
        imageStore(u_out_ssgi, px, vec4(avg_irrad, hit_frac));
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "SSGIComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_gbuf_rt1", "u_gbuf_depth", "u_hiz_tex", "u_prev_hdr_tex",
            "u_inv_proj", "u_proj", "u_inv_view", "u_prev_vp",
            "u_ssgi_size", "u_full_size", "u_hdr_max_mip", "u_is_ortho",
            "u_frame_jitter", "u_stage_meters_per_unit",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (("u_gbuf_rt1", 0), ("u_gbuf_depth", 1), ("u_hiz_tex", 2), ("u_prev_hdr_tex", 3)):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


class SSGIDenoiseComputeShader(GLShaderProgramMixin):
    """Velocity-reprojected progressive temporal accumulation for SSGI (pre-spatial)."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ssgi;
    layout(r32f, binding = 1) writeonly uniform image2D u_out_ssgi_depth;

    uniform sampler2D u_raw_ssgi_tex;
    uniform sampler2D u_prev_ssgi_tex;
    uniform sampler2D u_gbuf_depth;
    uniform sampler2D u_gbuf_rt1;
    uniform sampler2D u_gbuf_rt4_vel;
    uniform sampler2D u_prev_ssgi_depth_tex;
    uniform ivec2 u_ssgi_size;
    uniform int u_has_history;
    uniform int u_frame_idx;
    uniform mat4 u_inv_proj;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + """
    float linearize_z(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return abs(vp.z / max(abs(vp.w), 1e-5));
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_ssgi_size.x || px.y >= u_ssgi_size.y) return;

        vec2 uv = (vec2(px) + 0.5) / vec2(u_ssgi_size);
        float c_d = textureLod(u_gbuf_depth, uv, 0.0).r;
        if (c_d >= 0.99999) {
            imageStore(u_out_ssgi, px, vec4(0.0));
            imageStore(u_out_ssgi_depth, px, vec4(1.0, 0.0, 0.0, 0.0));
            return;
        }
        float c_z = linearize_z(uv, c_d);
        vec4 cur = max(texelFetch(u_raw_ssgi_tex, px, 0), vec4(0.0));

        if (u_has_history == 1 && u_frame_idx > 0) {
            vec2 vel = textureLod(u_gbuf_rt4_vel, uv, 0.0).rg;
            vec2 prev_uv = uv - vel;
            if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
                float prev_d = textureLod(u_prev_ssgi_depth_tex, prev_uv, 0.0).r;
                if (prev_d < 0.99999) {
                    float prev_z = linearize_z(prev_uv, prev_d);
                    float dz_hist = abs(prev_z - c_z) / max(c_z * 0.035, 0.015);
                    float wd_hist = exp(-dz_hist * dz_hist * 0.5);
                    float vel_px = length(vel * vec2(u_ssgi_size));
                    float motion_atten = exp(-vel_px * 0.25);
                    float n_acc = float(min(max(u_frame_idx, 0) + 1, 12));
                    float alpha_static = 1.0 / n_acc;
                    float alpha = clamp(max(alpha_static, 1.0 - wd_hist * motion_atten), 0.08, 1.0);
                    vec4 prev = max(textureLod(u_prev_ssgi_tex, prev_uv, 0.0), vec4(0.0));
                    cur = mix(prev, cur, alpha);
                }
            }
        }
        imageStore(u_out_ssgi, px, max(cur, vec4(0.0)));
        imageStore(u_out_ssgi_depth, px, vec4(c_d, 0.0, 0.0, 0.0));
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "SSGIDenoiseComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_raw_ssgi_tex", "u_prev_ssgi_tex", "u_gbuf_depth",
            "u_gbuf_rt1", "u_gbuf_rt4_vel", "u_prev_ssgi_depth_tex",
            "u_ssgi_size", "u_has_history", "u_frame_idx", "u_inv_proj",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (
            ("u_raw_ssgi_tex", 0), ("u_prev_ssgi_tex", 1),
            ("u_gbuf_depth", 2), ("u_gbuf_rt1", 3), ("u_gbuf_rt4_vel", 4),
            ("u_prev_ssgi_depth_tex", 5),
        ):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


class SSGIATrousComputeShader(GLShaderProgramMixin):
    """Edge-aware 3-pass A-Trous wavelet spatial filter (step=1,2,4) for SSGI."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ssgi;

    uniform sampler2D u_in_ssgi_tex;
    uniform sampler2D u_gbuf_depth;
    uniform sampler2D u_gbuf_rt1;
    uniform ivec2 u_ssgi_size;
    uniform int u_step_size;
    uniform float u_stage_meters_per_unit;
    uniform mat4 u_inv_proj;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + """
    float linearize_z(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return abs(vp.z / max(abs(vp.w), 1e-5));
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_ssgi_size.x || px.y >= u_ssgi_size.y) return;

        vec2 uv = (vec2(px) + 0.5) / vec2(u_ssgi_size);
        float c_d = textureLod(u_gbuf_depth, uv, 0.0).r;
        if (c_d >= 0.99999) {
            imageStore(u_out_ssgi, px, vec4(0.0));
            return;
        }
        float inv_mpu = 1.0 / clamp(u_stage_meters_per_unit > 1e-6 ? u_stage_meters_per_unit : 1.0, 1e-4, 100.0);
        float c_z = linearize_z(uv, c_d);
        float sigma_z = max(c_z * 0.035, 0.015 * inv_mpu);
        vec3 c_N = oct_decode(textureLod(u_gbuf_rt1, uv, 0.0).xy);
        vec2 texel = 1.0 / vec2(max(u_ssgi_size, ivec2(1)));
        float step_f = float(max(u_step_size, 1));

        const float k1d[3] = float[3](0.375, 0.25, 0.0625);
        vec4 sum = vec4(0.0);
        float w_sum = 0.0;

        for (int dy = -2; dy <= 2; dy++) {
            float ky = k1d[abs(dy)];
            for (int dx = -2; dx <= 2; dx++) {
                float ks = k1d[abs(dx)] * ky;
                vec2 suv = clamp(uv + vec2(float(dx), float(dy)) * step_f * texel, 0.001, 0.999);
                float sd = textureLod(u_gbuf_depth, suv, 0.0).r;
                if (sd >= 0.99999) continue;
                float sz = linearize_z(suv, sd);
                vec3 sN = oct_decode(textureLod(u_gbuf_rt1, suv, 0.0).xy);
                float dz = abs(sz - c_z) / sigma_z;
                float wz = exp(-dz * dz * 0.5);
                float wn = pow(max(dot(c_N, sN), 0.0), 12.0);
                float w = ks * wz * wn;
                sum += max(textureLod(u_in_ssgi_tex, suv, 0.0), vec4(0.0)) * w;
                w_sum += w;
            }
        }
        vec4 out_val = (w_sum > 1e-5) ? (sum / w_sum) : texelFetch(u_in_ssgi_tex, px, 0);
        imageStore(u_out_ssgi, px, max(out_val, vec4(0.0)));
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "SSGIATrousComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_in_ssgi_tex", "u_gbuf_depth", "u_gbuf_rt1",
            "u_ssgi_size", "u_step_size", "u_stage_meters_per_unit", "u_inv_proj",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (("u_in_ssgi_tex", 0), ("u_gbuf_depth", 1), ("u_gbuf_rt1", 2)):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


class SSRDenoiseComputeShader(GLShaderProgramMixin):
    """Roughness-adaptive cross-bilateral spatial + velocity-reprojected temporal filter for Hi-Z SSR."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ssr;
    layout(r32f, binding = 1) writeonly uniform image2D u_out_ssr_depth;

    uniform sampler2D u_raw_ssr_tex;
    uniform sampler2D u_prev_ssr_tex;
    uniform sampler2D u_gbuf_depth;
    uniform sampler2D u_gbuf_rt1;
    uniform sampler2D u_gbuf_rt4_vel;
    uniform sampler2D u_prev_ssr_depth_tex;
    uniform ivec2 u_viewport_size;
    uniform int u_has_history;
    uniform mat4 u_inv_proj;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + """
    float linearize_z(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return abs(vp.z / max(abs(vp.w), 1e-5));
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_viewport_size.x || px.y >= u_viewport_size.y) return;

        vec2 uv = (vec2(px) + 0.5) / vec2(u_viewport_size);
        float c_d = texelFetch(u_gbuf_depth, px, 0).r;
        if (c_d >= 0.99999) {
            imageStore(u_out_ssr, px, vec4(0.0));
            imageStore(u_out_ssr_depth, px, vec4(1.0, 0.0, 0.0, 0.0));
            return;
        }
        vec4 c_rt1 = texelFetch(u_gbuf_rt1, px, 0);
        float c_rough = clamp(c_rt1.z, 0.02, 1.0);
        vec4 c_raw = texelFetch(u_raw_ssr_tex, px, 0);
        float c_z = linearize_z(uv, c_d);

        vec4 cur = c_raw;
        if (c_rough >= 0.04) {
            vec3 c_N = oct_decode(c_rt1.xy);
            vec2 texel = 1.0 / vec2(max(u_viewport_size, ivec2(1)));
            int rad = (c_rough < 0.14) ? 1 : 2;
            float sigma_z = max(c_z * 0.03, 0.012);
            float sigma_r = max(c_rough * 0.35, 0.08);
            float ws_denom = max(1.5 + c_rough * 10.0, 1.5);

            vec3 col_acc = vec3(0.0);
            float w_col = 0.0;
            float conf_acc = 0.0;
            float w_conf = 0.0;
            for (int dy = -rad; dy <= rad; dy++) {
                for (int dx = -rad; dx <= rad; dx++) {
                    vec2 suv = clamp(uv + vec2(float(dx), float(dy)) * texel, 0.001, 0.999);
                    float sd = textureLod(u_gbuf_depth, suv, 0.0).r;
                    if (sd >= 0.99999) continue;
                    vec4 s_rt1 = textureLod(u_gbuf_rt1, suv, 0.0);
                    vec3 sN = oct_decode(s_rt1.xy);
                    float s_rough = clamp(s_rt1.z, 0.02, 1.0);
                    float sz = linearize_z(suv, sd);
                    float dz = abs(sz - c_z) / sigma_z;
                    float wd = exp(-dz * dz * 0.5);
                    float wn = pow(max(dot(c_N, sN), 0.0), 12.0);
                    float wr = exp(-abs(s_rough - c_rough) / sigma_r);
                    float ws = exp(-float(dx * dx + dy * dy) / ws_denom);
                    float w = wd * wn * wr * ws;
                    vec4 s_val = textureLod(u_raw_ssr_tex, suv, 0.0);
                    float hit_w = w * clamp(s_val.a, 0.0, 1.0);
                    col_acc += max(s_val.rgb, vec3(0.0)) * hit_w;
                    w_col += hit_w;
                    conf_acc += clamp(s_val.a, 0.0, 1.0) * w;
                    w_conf += w;
                }
            }
            cur.rgb = (w_col > 1e-5) ? (col_acc / w_col) : c_raw.rgb;
            cur.a = (w_conf > 1e-5) ? (conf_acc / w_conf) : c_raw.a;
        }

        if (u_has_history == 1) {
            vec2 vel = textureLod(u_gbuf_rt4_vel, uv, 0.0).rg;
            vec2 prev_uv = uv - vel;
            if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
                float prev_d = textureLod(u_prev_ssr_depth_tex, prev_uv, 0.0).r;
                if (prev_d < 0.99999) {
                    float prev_z = linearize_z(prev_uv, prev_d);
                    float dz_hist = abs(prev_z - c_z) / max(c_z * 0.03, 0.012);
                    float wd_hist = exp(-dz_hist * dz_hist * 0.5);
                    float vel_px = length(vel * vec2(u_viewport_size));
                    float base_blend = (c_rough < 0.04) ? 0.35 : 0.65;
                    float hist_w = base_blend * wd_hist * exp(-vel_px * 0.15);
                    if (hist_w > 0.02) {
                        vec4 prev = textureLod(u_prev_ssr_tex, prev_uv, 0.0);
                        cur = mix(cur, prev, hist_w);
                    }
                }
            }
        }
        imageStore(u_out_ssr, px, max(cur, vec4(0.0)));
        imageStore(u_out_ssr_depth, px, vec4(c_d, 0.0, 0.0, 0.0));
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "SSRDenoiseComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_raw_ssr_tex", "u_prev_ssr_tex", "u_gbuf_depth",
            "u_gbuf_rt1", "u_gbuf_rt4_vel", "u_prev_ssr_depth_tex",
            "u_viewport_size", "u_has_history", "u_inv_proj",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (
            ("u_raw_ssr_tex", 0), ("u_prev_ssr_tex", 1),
            ("u_gbuf_depth", 2), ("u_gbuf_rt1", 3), ("u_gbuf_rt4_vel", 4),
            ("u_prev_ssr_depth_tex", 5),
        ):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)
