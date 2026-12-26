"""OpenGL 4.5 XeGTAO Compute & Edge-Preserving Spatial Denoise Shaders (Persp & Ortho)."""

from __future__ import annotations

from typing import Optional
from OpenGL import GL

from usd_composer.renderer.math_culling import GLShaderProgramMixin
from usd_composer.renderer.shaders.clustered_lighting import _compile_cs_program
from usd_composer.renderer.shaders.common_glsl import GLSL_OCTAHEDRAL, GLSL_SAFE_MATH


class XeGTAOComputeShader(GLShaderProgramMixin):
    """16x16 Compute XeGTAO producing view-space Bent Normal (.rgb) and Visibility (.a)."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ao_bent;

    uniform sampler2D u_depth_tex;
    uniform sampler2D u_gbuf_rt1;
    uniform mat4 u_inv_proj;
    uniform mat4 u_proj;
    uniform ivec2 u_ao_size;
    uniform ivec2 u_full_size;
    uniform int u_is_ortho;
    uniform float u_ao_radius;
    uniform float u_ao_intensity;
    uniform float u_ao_bias;
    uniform float u_frame_jitter;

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

    float integrate_arc(float h1, float h2, float n_angle) {
        float cos_n = cos(n_angle);
        float sin_n = sin(n_angle);
        float a = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin_n;
        float b = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin_n;
        return 0.25 * (a + b);
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_ao_size.x || px.y >= u_ao_size.y) return;

        vec2 uv = (vec2(px) + 0.5) / vec2(u_ao_size);
        float depth = textureLod(u_depth_tex, uv, 0.0).r;
        if (depth >= 0.99999) {
            imageStore(u_out_ao_bent, px, vec4(0.0, 0.0, 1.0, 1.0));
            return;
        }

        vec3 P_v = reconstruct_view_pos(uv, depth);
        vec3 N_v = oct_decode(textureLod(u_gbuf_rt1, uv, 0.0).xy);
        vec3 V_v = (u_is_ortho == 1) ? vec3(0.0, 0.0, 1.0) : safe_normalize(-P_v, vec3(0.0, 0.0, 1.0));

        // Compute world-to-UV pixel radius scale for both Perspective and Orthographic projections
        vec4 p_off = u_proj * vec4(P_v + vec3(u_ao_radius, 0.0, 0.0), 1.0);
        vec2 uv_off = (p_off.xy / max(abs(p_off.w), 1e-6)) * 0.5 + 0.5;
        float screen_rad_uv = clamp(abs(uv_off.x - uv.x), 2.0 / float(max(u_full_size.x, 1)), 0.25);
        float aspect = float(u_full_size.x) / float(max(u_full_size.y, 1));
        vec2 rad_uv = vec2(screen_rad_uv, screen_rad_uv * aspect);

        float ign = fract(52.9829189 * fract(dot(vec2(px) + 0.5, vec2(0.06711056, 0.00583715))) + u_frame_jitter);
        float jit = fract(ign * 7.13 + u_frame_jitter * 0.61803399);

        const int NUM_SLICES = 4;
        const int NUM_STEPS = 6;
        float vis_sum = 0.0;
        vec3 bent_sum = vec3(0.0);
        float falloff_r = max(u_ao_radius, 0.02);
        float falloff_start = 0.25 * falloff_r;

        for (int s = 0; s < NUM_SLICES; s++) {
            float phi = (float(s) + ign) * (PI / float(NUM_SLICES));
            vec2 dir_uv = vec2(cos(phi), sin(phi)) * rad_uv;
            vec3 slice_dir_v = safe_normalize(vec3(cos(phi), sin(phi), 0.0), vec3(1.0, 0.0, 0.0));

            vec3 ortho_dir = safe_normalize(slice_dir_v - dot(slice_dir_v, V_v) * V_v, slice_dir_v);
            vec3 axis_v = cross(ortho_dir, V_v);
            float axis_len = length(axis_v);
            vec3 axis_n = (axis_len > 1e-5) ? (axis_v / axis_len) : vec3(0.0, 1.0, 0.0);
            vec3 proj_N = (axis_len > 1e-5) ? (N_v - axis_n * dot(N_v, axis_n)) : N_v;
            float proj_N_len = max(length(proj_N), 1e-4);
            float cos_n = clamp(dot(proj_N, V_v) / proj_N_len, -1.0, 1.0);
            float sin_n = dot(proj_N, ortho_dir) / proj_N_len;
            float n_angle = atan(sin_n, cos_n);

            // h_pos marches +ortho_dir (side == 0, +theta); h_neg marches -ortho_dir (side == 1, -theta)
            float h_pos = -1.0;
            float h_neg = -1.0;

            for (int step_i = 1; step_i <= NUM_STEPS; step_i++) {
                float t = (float(step_i) - 0.5 + 0.5 * jit) / float(NUM_STEPS);
                vec2 s_off = dir_uv * (t * t);

                for (int side = 0; side < 2; side++) {
                    vec2 suv = uv + ((side == 0) ? s_off : -s_off);
                    if (suv.x < 0.001 || suv.x > 0.999 || suv.y < 0.001 || suv.y > 0.999) continue;
                    float sd = textureLod(u_depth_tex, suv, 0.0).r;
                    if (sd >= 0.99999) continue;
                    vec3 sP = reconstruct_view_pos(suv, sd);
                    vec3 diff = sP - P_v;
                    float dist = length(diff);
                    if (dist < 1e-4 || dist > falloff_r) continue;
                    vec3 ds = diff / dist;
                    float cos_h = dot(ds, V_v) - u_ao_bias * 0.15;
                    float falloff_t = clamp((dist - falloff_start) / max(falloff_r - falloff_start, 1e-4), 0.0, 1.0);
                    float w_fall = 1.0 - falloff_t * falloff_t;
                    float depth_jump = max(abs(diff.z) - falloff_start, 0.0) / max(falloff_r, 1e-4);
                    float w_thin = 1.0 / (1.0 + 3.0 * depth_jump * depth_jump);
                    float weighted_h = mix(-1.0, cos_h, w_fall * w_thin);
                    if (side == 0) h_pos = max(h_pos, weighted_h);
                    else h_neg = max(h_neg, weighted_h);
                }
            }

            float acos_pos = acos(clamp(h_pos, -1.0, 1.0));
            float acos_neg = acos(clamp(h_neg, -1.0, 1.0));
            float th1 = n_angle + max(-acos_neg - n_angle, -PI * 0.5);
            float th2 = n_angle + min(acos_pos - n_angle, PI * 0.5);

            float slice_vis = max(integrate_arc(th1, th2, n_angle) * proj_N_len, 0.0);
            vis_sum += slice_vis;

            float bent_angle = 0.5 * (th1 + th2);
            vec3 bent_slice = V_v * cos(bent_angle) + ortho_dir * sin(bent_angle);
            bent_sum += bent_slice * clamp(slice_vis, 0.0, 1.0);
        }

        float ao = clamp(vis_sum / float(NUM_SLICES), 0.0, 1.0);
        ao = pow(ao, clamp(u_ao_intensity, 0.25, 3.0));
        vec3 bent_N = safe_normalize(bent_sum, N_v);
        imageStore(u_out_ao_bent, px, vec4(bent_N, ao));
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
        prog = _compile_cs_program(self.CS_CODE, "XeGTAOComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        for name in (
            "u_depth_tex",
            "u_gbuf_rt1",
            "u_inv_proj",
            "u_proj",
            "u_ao_size",
            "u_full_size",
            "u_is_ortho",
            "u_ao_radius",
            "u_ao_intensity",
            "u_ao_bias",
            "u_frame_jitter",
        ):
            self.locs[name] = GL.glGetUniformLocation(prog, name)
        GL.glUseProgram(prog)
        if self.locs["u_depth_tex"] != -1:
            GL.glUniform1i(self.locs["u_depth_tex"], 0)
        if self.locs["u_gbuf_rt1"] != -1:
            GL.glUniform1i(self.locs["u_gbuf_rt1"], 1)
        GL.glUseProgram(0)


class XeGTAODenoiseComputeShader(GLShaderProgramMixin):
    """Separable 2-pass edge-preserving 9-tap linear-Z cross-bilateral spatial denoise for XeGTAO."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_ao_bent;

    uniform sampler2D u_raw_ao_tex;
    uniform sampler2D u_depth_tex;
    uniform sampler2D u_gbuf_rt1;
    uniform ivec2 u_ao_size;
    uniform ivec2 u_blur_dir;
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
        if (px.x >= u_ao_size.x || px.y >= u_ao_size.y) return;

        vec2 texel = 1.0 / vec2(u_ao_size);
        vec2 uv = (vec2(px) + 0.5) * texel;
        float cd = textureLod(u_depth_tex, uv, 0.0).r;
        if (cd >= 0.99999) {
            imageStore(u_out_ao_bent, px, vec4(0.0, 0.0, 1.0, 1.0));
            return;
        }
        float cz = linearize_z(uv, cd);
        float sigma_z = max(cz * 0.03, 0.012);
        vec3 cN = oct_decode(textureLod(u_gbuf_rt1, uv, 0.0).xy);

        vec4 acc = vec4(0.0);
        float w_sum = 0.0;
        vec2 step_uv = vec2(u_blur_dir) * texel;
        for (int k = -4; k <= 4; k++) {
            vec2 suv = clamp(uv + float(k) * step_uv, vec2(0.001), vec2(0.999));
            float sd = textureLod(u_depth_tex, suv, 0.0).r;
            if (sd >= 0.99999) continue;
            float sz = linearize_z(suv, sd);
            vec3 sN = oct_decode(textureLod(u_gbuf_rt1, suv, 0.0).xy);
            float dz = abs(sz - cz) / sigma_z;
            float w_d = exp(-dz * dz * 0.5);
            float w_n = pow(max(dot(cN, sN), 0.0), 12.0);
            float w_s = exp(-0.14 * float(k * k));
            float w = w_d * w_n * w_s;
            acc += textureLod(u_raw_ao_tex, suv, 0.0) * w;
            w_sum += w;
        }
        vec4 res = (w_sum > 1e-4) ? (acc / w_sum) : textureLod(u_raw_ao_tex, uv, 0.0);
        res.rgb = safe_normalize(res.rgb, cN);
        res.a = clamp(res.a, 0.0, 1.0);
        imageStore(u_out_ao_bent, px, res);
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
        prog = _compile_cs_program(self.CS_CODE, "XeGTAODenoiseComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        for name in ("u_raw_ao_tex", "u_depth_tex", "u_gbuf_rt1", "u_ao_size", "u_blur_dir", "u_inv_proj"):
            self.locs[name] = GL.glGetUniformLocation(prog, name)
        GL.glUseProgram(prog)
        if self.locs["u_raw_ao_tex"] != -1:
            GL.glUniform1i(self.locs["u_raw_ao_tex"], 0)
        if self.locs["u_depth_tex"] != -1:
            GL.glUniform1i(self.locs["u_depth_tex"], 1)
        if self.locs["u_gbuf_rt1"] != -1:
            GL.glUniform1i(self.locs["u_gbuf_rt1"], 2)
        GL.glUseProgram(0)
