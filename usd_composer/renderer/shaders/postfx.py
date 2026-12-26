"""Screen-space post-processing shaders: SSAO, SSAO Blur, and FXAA."""

from __future__ import annotations
from typing import Optional
from OpenGL import GL
from usd_composer.renderer.math_culling import GLShaderProgramMixin, _compile_shader_program
from usd_composer.renderer.shaders.common_glsl import (
    GLSL_COLOR_MATRICES,
    GLSL_DISPLAY_TRANSFORMS,
    GLSL_MATERIAL_LIGHT_STRUCTS,
)


class SSAOShader(GLShaderProgramMixin):
    """Fullscreen Screen-Space Ambient Occlusion raw occlusion pass."""

    VS_CODE = """
    #version 330 core
    in vec2 in_pos;
    out vec2 v_uv;
    void main() {
        v_uv = in_pos * 0.5 + 0.5;
        gl_Position = vec4(in_pos, 0.0, 1.0);
    }
    """

    FS_CODE = """
    #version 330 core
    in vec2 v_uv;
    out vec4 frag_color;
    uniform sampler2D u_depth_tex;
    uniform mat4 u_inv_proj;
    uniform vec2 u_texel_size;
    uniform float u_ao_radius;
    uniform float u_ao_intensity;
    uniform float u_ao_bias;
    uniform float u_frame_jitter;

    vec3 reconstruct_view_pos(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return vp.xyz / max(abs(vp.w), 0.00001) * sign(vp.w);
    }

    vec3 sample_view_pos_or(vec2 uv, vec3 fallback) {
        float d = texture(u_depth_tex, clamp(uv, 0.001, 0.999)).r;
        if (d >= 0.99995) {
            return fallback;
        }
        return reconstruct_view_pos(uv, d);
    }

    float interleaved_noise(vec2 xy) {
        // Pure IGN + optional temporal golden-ratio TAA offset (avoids 4x4 Bayer banding)
        float ign = fract(52.9829189 * fract(dot(floor(xy), vec2(0.06711056, 0.00583715))));
        return fract(ign + u_frame_jitter);
    }

    void main() {
        float d = texture(u_depth_tex, v_uv).r;
        if (d >= 0.99995) {
            frag_color = vec4(1.0);
            return;
        }
        vec3 pos = reconstruct_view_pos(v_uv, d);
        // 3-tap minimum-delta view-space normal (eliminates dFdx/dFdy quad edge flicker & silhouettes)
        vec3 p_l = sample_view_pos_or(v_uv - vec2(u_texel_size.x, 0.0), pos);
        vec3 p_r = sample_view_pos_or(v_uv + vec2(u_texel_size.x, 0.0), pos);
        vec3 p_d = sample_view_pos_or(v_uv - vec2(0.0, u_texel_size.y), pos);
        vec3 p_u = sample_view_pos_or(v_uv + vec2(0.0, u_texel_size.y), pos);
        vec3 dl = pos - p_l;
        vec3 dr = p_r - pos;
        vec3 dd = pos - p_d;
        vec3 du = p_u - pos;
        vec3 dPdx = (abs(dl.z) < abs(dr.z) && dot(dl, dl) > 1e-10) ? dl : ((dot(dr, dr) > 1e-10) ? dr : dl);
        vec3 dPdy = (abs(dd.z) < abs(du.z) && dot(dd, dd) > 1e-10) ? dd : ((dot(du, du) > 1e-10) ? du : dd);
        vec3 n_raw = cross(dPdx, dPdy);
        vec3 N = (dot(n_raw, n_raw) > 1e-12) ? normalize(n_raw) : vec3(0.0, 0.0, 1.0);
        if (N.z < 0.0) {
            N = -N;
        }

        float radius = clamp(abs(pos.z) * (max(u_ao_radius, 0.05) * 0.1667), 0.015, 36.0);
        float bias = max(radius * (max(u_ao_bias, 0.001) * 2.4), 0.0005);
        float ang = interleaved_noise(gl_FragCoord.xy) * 6.2831853;
        float ca = cos(ang);
        float sa = sin(ang);
        mat2 rot = mat2(ca, -sa, sa, ca);

        float occ = 0.0;
        for (int i = 0; i < 16; i++) {
            float fi = float(i) + 0.5;
            float r_frac = sqrt(fi / 16.0);
            float theta = fi * 2.39996323;
            vec2 dir = rot * (vec2(cos(theta), sin(theta)) * r_frac);
            vec2 sample_uv = clamp(v_uv + dir * (radius / max(abs(pos.z), 0.05)) * vec2(1.0, u_texel_size.x / max(u_texel_size.y, 1e-6)), 0.001, 0.999);
            float sd = texture(u_depth_tex, sample_uv).r;
            if (sd < 0.99995) {
                vec3 spos = reconstruct_view_pos(sample_uv, sd);
                vec3 v_diff = spos - pos;
                float dist = length(v_diff);
                if (dist > 1e-5) {
                    float range_check = smoothstep(radius * 1.65, radius * 0.1, dist);
                    float dz = spos.z - pos.z;
                    float depth_fade = smoothstep(bias * 0.6, bias * 2.8 + 0.012 * max(abs(pos.z), 0.1), dz);
                    float ndotl = smoothstep(0.08, 0.35, dot(N, v_diff / dist));
                    occ += depth_fade * ndotl * range_check;
                }
            }
        }
        float ao = clamp(1.0 - (occ / 16.0) * (max(u_ao_intensity, 0.05) * 1.304), 0.10, 1.0);
        frag_color = vec4(ao, ao, ao, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_depth_tex = -1
        self.loc_inv_proj = -1
        self.loc_texel_size = -1
        self.loc_ao_radius = -1
        self.loc_ao_intensity = -1
        self.loc_ao_bias = -1
        self.loc_frame_jitter = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_pos"},
            "SSAOShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_depth_tex = GL.glGetUniformLocation(prog, "u_depth_tex")
        self.loc_inv_proj = GL.glGetUniformLocation(prog, "u_inv_proj")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_ao_radius = GL.glGetUniformLocation(prog, "u_ao_radius")
        self.loc_ao_intensity = GL.glGetUniformLocation(prog, "u_ao_intensity")
        self.loc_ao_bias = GL.glGetUniformLocation(prog, "u_ao_bias")
        self.loc_frame_jitter = GL.glGetUniformLocation(prog, "u_frame_jitter")


class SSAOBlurShader(GLShaderProgramMixin):
    """Separable linear-Z bilateral blur and composite shader for SSAO."""

    VS_CODE = SSAOShader.VS_CODE

    FS_CODE = """
    #version 330 core
    in vec2 v_uv;
    out vec4 frag_color;
    uniform sampler2D u_color_tex;
    uniform sampler2D u_ao_tex;
    uniform sampler2D u_depth_tex;
    uniform vec2 u_texel_size;
    uniform vec2 u_blur_dir;
    uniform int u_composite;
    uniform mat4 u_inv_proj;

    float linearize_z(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return abs(vp.z / max(abs(vp.w), 0.00001));
    }

    void main() {
        vec4 base_col = (u_composite == 1) ? texture(u_color_tex, v_uv) : vec4(1.0);
        float center_d = texture(u_depth_tex, v_uv).r;
        if (center_d >= 0.99995) {
            frag_color = (u_composite == 1) ? base_col : vec4(1.0);
            return;
        }
        float center_z = linearize_z(v_uv, center_d);
        float sigma_z = max(center_z * 0.025, 0.012);
        vec2 step_uv = u_blur_dir * u_texel_size;

        float ao_sum = 0.0;
        float w_sum = 0.0;
        for (int k = -6; k <= 6; k++) {
            float fk = float(k);
            vec2 suv = clamp(v_uv + fk * step_uv, 0.001, 0.999);
            float sd = texture(u_depth_tex, suv).r;
            if (sd >= 0.99995) continue;
            float sz = linearize_z(suv, sd);
            float dz = (sz - center_z) / sigma_z;
            float w_z = exp(-dz * dz * 0.5);
            float w_s = exp(-(fk * fk) / 14.0);
            float w = w_z * w_s;
            ao_sum += texture(u_ao_tex, suv).r * w;
            w_sum += w;
        }
        float ao = (w_sum > 0.0001) ? (ao_sum / w_sum) : texture(u_ao_tex, v_uv).r;
        if (u_composite == 1) {
            frag_color = vec4(base_col.rgb * ao, base_col.a);
        } else if (u_composite == 2) {
            frag_color = vec4(0.0, 0.0, 0.0, ao);
        } else {
            frag_color = vec4(ao, ao, ao, 1.0);
        }
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_color_tex = -1
        self.loc_ao_tex = -1
        self.loc_depth_tex = -1
        self.loc_texel_size = -1
        self.loc_blur_dir = -1
        self.loc_composite = -1
        self.loc_inv_proj = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_pos"},
            "SSAOBlurShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_color_tex = GL.glGetUniformLocation(prog, "u_color_tex")
        self.loc_ao_tex = GL.glGetUniformLocation(prog, "u_ao_tex")
        self.loc_depth_tex = GL.glGetUniformLocation(prog, "u_depth_tex")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_blur_dir = GL.glGetUniformLocation(prog, "u_blur_dir")
        self.loc_composite = GL.glGetUniformLocation(prog, "u_composite")
        self.loc_inv_proj = GL.glGetUniformLocation(prog, "u_inv_proj")


class FXAAShader(GLShaderProgramMixin):
    """Fullscreen FXAA 3.11 Quality post-process shader with 12-step edge search."""

    VS_CODE = SSAOShader.VS_CODE

    FS_CODE = """
    #version 330 core
    in vec2 v_uv;
    out vec4 frag_color;
    uniform sampler2D u_color_tex;
    uniform vec2 u_texel_size;
    uniform float u_aa_subpixel;
    uniform float u_aa_edge_threshold;

    float fxaa_luma(vec3 rgb) {
        return dot(rgb, vec3(0.299, 0.587, 0.114));
    }

    void main() {
        vec3 rgbM = texture(u_color_tex, v_uv).rgb;
        float lumaM = fxaa_luma(rgbM);

        float lumaN = fxaa_luma(texture(u_color_tex, v_uv + vec2( 0.0,  1.0) * u_texel_size).rgb);
        float lumaS = fxaa_luma(texture(u_color_tex, v_uv + vec2( 0.0, -1.0) * u_texel_size).rgb);
        float lumaE = fxaa_luma(texture(u_color_tex, v_uv + vec2( 1.0,  0.0) * u_texel_size).rgb);
        float lumaW = fxaa_luma(texture(u_color_tex, v_uv + vec2(-1.0,  0.0) * u_texel_size).rgb);

        float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaE, lumaW)));
        float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaE, lumaW)));
        float lumaRange = lumaMax - lumaMin;

        float edge_thresh = max(u_aa_edge_threshold, 0.0312);
        if (lumaRange < max(0.0312, lumaMax * edge_thresh)) {
            frag_color = vec4(rgbM, 1.0);
            return;
        }

        float lumaNW = fxaa_luma(texture(u_color_tex, v_uv + vec2(-1.0,  1.0) * u_texel_size).rgb);
        float lumaNE = fxaa_luma(texture(u_color_tex, v_uv + vec2( 1.0,  1.0) * u_texel_size).rgb);
        float lumaSW = fxaa_luma(texture(u_color_tex, v_uv + vec2(-1.0, -1.0) * u_texel_size).rgb);
        float lumaSE = fxaa_luma(texture(u_color_tex, v_uv + vec2( 1.0, -1.0) * u_texel_size).rgb);

        float lumaNS = lumaN + lumaS;
        float lumaWE = lumaW + lumaE;
        float subpixRcpRange = 1.0 / max(lumaRange, 0.0001);
        float subpixNSWE = lumaNS + lumaWE;
        float edgeHorz1 = (-2.0 * lumaM) + lumaNS;
        float edgeVert1 = (-2.0 * lumaM) + lumaWE;

        float edgeHorz2 = (-2.0 * lumaE) + (lumaNE + lumaSE);
        float edgeVert2 = (-2.0 * lumaN) + (lumaNW + lumaNE);
        float edgeHorz4 = (abs(edgeHorz1) * 2.0) + abs(edgeHorz2);
        float edgeVert4 = (abs(edgeVert1) * 2.0) + abs(edgeVert2);
        float edgeHorz3 = (-2.0 * lumaW) + (lumaNW + lumaSW);
        float edgeVert3 = (-2.0 * lumaS) + (lumaSW + lumaSE);
        float edgeHorz = edgeHorz4 + abs(edgeHorz3);
        float edgeVert = edgeVert4 + abs(edgeVert3);

        bool isHorizontal = (edgeHorz >= edgeVert);

        float luma1 = isHorizontal ? lumaS : lumaW;
        float luma2 = isHorizontal ? lumaN : lumaE;
        float gradient1 = luma1 - lumaM;
        float gradient2 = luma2 - lumaM;

        bool is1Steepest = abs(gradient1) >= abs(gradient2);
        float gradientScaled = 0.25 * max(abs(gradient1), abs(gradient2));

        float stepLength = isHorizontal ? u_texel_size.y : u_texel_size.x;
        float lumaLocalAverage = 0.0;
        if (is1Steepest) {
            stepLength = -stepLength;
            lumaLocalAverage = 0.5 * (luma1 + lumaM);
        } else {
            lumaLocalAverage = 0.5 * (luma2 + lumaM);
        }

        vec2 currentUv = v_uv;
        if (isHorizontal) {
            currentUv.y += stepLength * 0.5;
        } else {
            currentUv.x += stepLength * 0.5;
        }

        vec2 offset = isHorizontal ? vec2(u_texel_size.x, 0.0) : vec2(0.0, u_texel_size.y);
        vec2 uv1 = currentUv - offset;
        vec2 uv2 = currentUv + offset;

        float lumaEnd1 = fxaa_luma(texture(u_color_tex, uv1).rgb) - lumaLocalAverage;
        float lumaEnd2 = fxaa_luma(texture(u_color_tex, uv2).rgb) - lumaLocalAverage;
        bool reached1 = abs(lumaEnd1) >= gradientScaled;
        bool reached2 = abs(lumaEnd2) >= gradientScaled;
        bool reachedBoth = reached1 && reached2;

        if (!reached1) uv1 -= offset;
        if (!reached2) uv2 += offset;

        if (!reachedBoth) {
            for (int i = 0; i < 10; i++) {
                float q = (i < 4) ? 1.0 : ((i < 7) ? 1.5 : ((i < 9) ? 2.0 : 4.0));
                if (!reached1) {
                    lumaEnd1 = fxaa_luma(texture(u_color_tex, uv1).rgb) - lumaLocalAverage;
                }
                if (!reached2) {
                    lumaEnd2 = fxaa_luma(texture(u_color_tex, uv2).rgb) - lumaLocalAverage;
                }
                reached1 = abs(lumaEnd1) >= gradientScaled;
                reached2 = abs(lumaEnd2) >= gradientScaled;
                reachedBoth = reached1 && reached2;
                if (!reached1) uv1 -= offset * q;
                if (!reached2) uv2 += offset * q;
                if (reachedBoth) break;
            }
        }

        float dist1 = isHorizontal ? (v_uv.x - uv1.x) : (v_uv.y - uv1.y);
        float dist2 = isHorizontal ? (uv2.x - v_uv.x) : (uv2.y - v_uv.y);
        bool isDirection1 = dist1 < dist2;
        float distFinal = min(dist1, dist2);
        float edgeThickness = max(dist1 + dist2, 0.00001);
        float pixelOffset = -distFinal / edgeThickness + 0.5;

        bool isLumaCenterSmaller = lumaM < lumaLocalAverage;
        bool correctVariation = ((isDirection1 ? lumaEnd1 : lumaEnd2) < 0.0) != isLumaCenterSmaller;
        float finalOffset = correctVariation ? pixelOffset : 0.0;

        float lumaAverage = (1.0 / 12.0) * (2.0 * subpixNSWE + lumaNW + lumaNE + lumaSW + lumaSE);
        float subpixOffset1 = clamp(abs(lumaAverage - lumaM) * subpixRcpRange, 0.0, 1.0);
        float subpixOffset2 = (-2.0 * subpixOffset1 + 3.0) * subpixOffset1 * subpixOffset1;
        float subpixOffsetFinal = subpixOffset2 * subpixOffset2 * clamp(u_aa_subpixel, 0.0, 1.0);

        finalOffset = max(finalOffset, subpixOffsetFinal);

        vec2 finalUv = v_uv;
        if (isHorizontal) {
            finalUv.y += finalOffset * stepLength;
        } else {
            finalUv.x += finalOffset * stepLength;
        }

        vec3 finalRgb = texture(u_color_tex, finalUv).rgb;
        frag_color = vec4(finalRgb, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_color_tex = -1
        self.loc_texel_size = -1
        self.loc_aa_subpixel = -1
        self.loc_aa_edge_threshold = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_pos"},
            "FXAAShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_color_tex = GL.glGetUniformLocation(prog, "u_color_tex")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_aa_subpixel = GL.glGetUniformLocation(prog, "u_aa_subpixel")
        self.loc_aa_edge_threshold = GL.glGetUniformLocation(prog, "u_aa_edge_threshold")


_FULLSCREEN_QUAD_VS = """
#version 450 core
layout(location = 0) in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""


class HDRCompositeShader(GLShaderProgramMixin):
    """Composites split diffuse irradiance * albedo + specular/emissive into linear HDR buffer."""

    FS_CODE = """
    #version 450 core
    in vec2 v_uv;
    out vec4 out_hdr;
    uniform sampler2D u_diff_irrad_tex;
    uniform sampler2D u_spec_em_tex;
    uniform sampler2D u_gbuf_rt0;
    uniform sampler2D u_gbuf_depth;

    vec3 sanitize_hdr(vec3 v) {
        bvec3 bad = bvec3(isnan(v.x) || isinf(v.x), isnan(v.y) || isinf(v.y), isnan(v.z) || isinf(v.z));
        vec3 safe = mix(v, vec3(0.0), bad);
        return clamp(safe, vec3(0.0), vec3(65504.0));
    }

    void main() {
        float depth = textureLod(u_gbuf_depth, v_uv, 0.0).r;
        if (isnan(depth) || isinf(depth)) {
            depth = 1.0;
        }
        vec3 spec_em = sanitize_hdr(textureLod(u_spec_em_tex, v_uv, 0.0).rgb);
        if (depth >= 0.99999) {
            out_hdr = vec4(spec_em, 1.0);
            return;
        }
        vec3 diff = sanitize_hdr(textureLod(u_diff_irrad_tex, v_uv, 0.0).rgb);
        vec3 alb = sanitize_hdr(textureLod(u_gbuf_rt0, v_uv, 0.0).rgb);
        vec3 hdr = sanitize_hdr(diff * alb + spec_em);
        out_hdr = vec4(hdr, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_diff_irrad_tex = -1
        self.loc_spec_em_tex = -1
        self.loc_gbuf_rt0 = -1
        self.loc_gbuf_depth = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(_FULLSCREEN_QUAD_VS, self.FS_CODE, {0: "in_pos"}, "HDRCompositeShader")
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_diff_irrad_tex = GL.glGetUniformLocation(prog, "u_diff_irrad_tex")
        self.loc_spec_em_tex = GL.glGetUniformLocation(prog, "u_spec_em_tex")
        self.loc_gbuf_rt0 = GL.glGetUniformLocation(prog, "u_gbuf_rt0")
        self.loc_gbuf_depth = GL.glGetUniformLocation(prog, "u_gbuf_depth")


class BloomDownsampleShader(GLShaderProgramMixin):
    """CoD 13-tap Karis-averaged Dual-Kawase downsample for firefly-free HDR Bloom."""

    FS_CODE = """
    #version 450 core
    in vec2 v_uv;
    out vec4 out_color;
    uniform sampler2D u_src_tex;
    uniform vec2 u_texel_size;
    uniform int u_is_first_pass;
    uniform float u_threshold;
    uniform float u_knee;

    float karis_weight(vec3 col) {
        float luma = dot(max(col, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
        return 1.0 / (1.0 + luma);
    }

    vec3 apply_threshold(vec3 c) {
        float br = max(max(c.r, c.g), c.b);
        float rq = clamp(br - u_threshold + u_knee, 0.0, 2.0 * u_knee);
        rq = (rq * rq) / max(4.0 * u_knee, 1e-4);
        float w = max(rq, br - u_threshold) / max(br, 1e-4);
        return max(c * w, vec3(0.0));
    }

    void main() {
        float x = u_texel_size.x;
        float y = u_texel_size.y;
        vec3 a = texture(u_src_tex, v_uv + vec2(-2.0 * x,  2.0 * y)).rgb;
        vec3 b = texture(u_src_tex, v_uv + vec2( 0.0,      2.0 * y)).rgb;
        vec3 c = texture(u_src_tex, v_uv + vec2( 2.0 * x,  2.0 * y)).rgb;
        vec3 d = texture(u_src_tex, v_uv + vec2(-2.0 * x,  0.0)).rgb;
        vec3 e = texture(u_src_tex, v_uv).rgb;
        vec3 f = texture(u_src_tex, v_uv + vec2( 2.0 * x,  0.0)).rgb;
        vec3 g = texture(u_src_tex, v_uv + vec2(-2.0 * x, -2.0 * y)).rgb;
        vec3 h = texture(u_src_tex, v_uv + vec2( 0.0,     -2.0 * y)).rgb;
        vec3 i = texture(u_src_tex, v_uv + vec2( 2.0 * x, -2.0 * y)).rgb;
        vec3 j = texture(u_src_tex, v_uv + vec2(-x,  y)).rgb;
        vec3 k = texture(u_src_tex, v_uv + vec2( x,  y)).rgb;
        vec3 l = texture(u_src_tex, v_uv + vec2(-x, -y)).rgb;
        vec3 m = texture(u_src_tex, v_uv + vec2( x, -y)).rgb;

        vec3 ds;
        if (u_is_first_pass == 1) {
            vec3 g0 = apply_threshold((a + b + d + e) * 0.25);
            vec3 g1 = apply_threshold((b + c + e + f) * 0.25);
            vec3 g2 = apply_threshold((d + e + g + h) * 0.25);
            vec3 g3 = apply_threshold((e + f + h + i) * 0.25);
            vec3 g4 = apply_threshold((j + k + l + m) * 0.25);
            float kw0 = karis_weight(g0) * 0.125;
            float kw1 = karis_weight(g1) * 0.125;
            float kw2 = karis_weight(g2) * 0.125;
            float kw3 = karis_weight(g3) * 0.125;
            float kw4 = karis_weight(g4) * 0.5;
            ds = (g0 * kw0 + g1 * kw1 + g2 * kw2 + g3 * kw3 + g4 * kw4) / max(kw0 + kw1 + kw2 + kw3 + kw4, 1e-5);
        } else {
            ds = e * 0.125;
            ds += (a + c + g + i) * 0.03125;
            ds += (b + d + f + h) * 0.0625;
            ds += (j + k + l + m) * 0.125;
        }
        if (!(ds.r >= 0.0 && ds.g >= 0.0 && ds.b >= 0.0)) ds = vec3(0.0);
        out_color = vec4(clamp(ds, vec3(0.0), vec3(65000.0)), 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_src_tex = -1
        self.loc_texel_size = -1
        self.loc_is_first_pass = -1
        self.loc_threshold = -1
        self.loc_knee = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(_FULLSCREEN_QUAD_VS, self.FS_CODE, {0: "in_pos"}, "BloomDownsampleShader")
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_src_tex = GL.glGetUniformLocation(prog, "u_src_tex")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_is_first_pass = GL.glGetUniformLocation(prog, "u_is_first_pass")
        self.loc_threshold = GL.glGetUniformLocation(prog, "u_threshold")
        self.loc_knee = GL.glGetUniformLocation(prog, "u_knee")


class BloomUpsampleShader(GLShaderProgramMixin):
    """9-tap tent filter Dual-Kawase upsample combining current mip + lower blurred mip."""

    FS_CODE = """
    #version 450 core
    in vec2 v_uv;
    out vec4 out_color;
    uniform sampler2D u_src_tex;
    uniform sampler2D u_high_tex;
    uniform vec2 u_texel_size;
    uniform float u_filter_radius;

    void main() {
        float x = u_texel_size.x * u_filter_radius;
        float y = u_texel_size.y * u_filter_radius;
        vec3 c = vec3(0.0);
        c += texture(u_src_tex, v_uv + vec2(-x,  y)).rgb * 1.0;
        c += texture(u_src_tex, v_uv + vec2(0.0, y)).rgb * 2.0;
        c += texture(u_src_tex, v_uv + vec2( x,  y)).rgb * 1.0;
        c += texture(u_src_tex, v_uv + vec2(-x,  0.0)).rgb * 2.0;
        c += texture(u_src_tex, v_uv).rgb * 4.0;
        c += texture(u_src_tex, v_uv + vec2( x,  0.0)).rgb * 2.0;
        c += texture(u_src_tex, v_uv + vec2(-x, -y)).rgb * 1.0;
        c += texture(u_src_tex, v_uv + vec2(0.0,-y)).rgb * 2.0;
        c += texture(u_src_tex, v_uv + vec2( x, -y)).rgb * 1.0;
        vec3 base = texture(u_high_tex, v_uv).rgb;
        out_color = vec4(base + c * (1.0 / 16.0), 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_src_tex = -1
        self.loc_high_tex = -1
        self.loc_texel_size = -1
        self.loc_filter_radius = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(_FULLSCREEN_QUAD_VS, self.FS_CODE, {0: "in_pos"}, "BloomUpsampleShader")
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_src_tex = GL.glGetUniformLocation(prog, "u_src_tex")
        self.loc_high_tex = GL.glGetUniformLocation(prog, "u_high_tex")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_filter_radius = GL.glGetUniformLocation(prog, "u_filter_radius")


class GLDisplayPostShader(GLShaderProgramMixin):
    """Applies HDR Bloom mix + EV exposure (exp2) + OCIO 3D LUT / ACES / sRGB display transform."""

    FS_CODE = (
        """
    #version 450 core
    in vec2 v_uv;
    out vec4 out_color;
    uniform sampler2D u_hdr_tex;
    uniform sampler2D u_bloom_tex;
    uniform int u_enable_bloom;
    uniform float u_bloom_intensity;
    uniform float u_exposure;
    uniform int u_display_mode;
    uniform int u_view_mode;
    uniform int u_ocio_enabled;
    uniform sampler3D u_ocio_lut3d;
    uniform int u_has_ocio_lut;
    const int u_dome_colorspace = 1;
"""
        + GLSL_COLOR_MATRICES
        + GLSL_DISPLAY_TRANSFORMS
        + """
    void main() {
        vec3 hdr = max(texture(u_hdr_tex, v_uv).rgb, vec3(0.0));
        if (u_enable_bloom == 1 && u_bloom_intensity > 0.0001) {
            hdr += max(texture(u_bloom_tex, v_uv).rgb, vec3(0.0)) * u_bloom_intensity;
        }
        hdr *= exp2(u_exposure);
        vec3 ldr = apply_viewport_display_transform(hdr);
        if (!(ldr.r >= 0.0 && ldr.g >= 0.0 && ldr.b >= 0.0)) ldr = vec3(0.0);
        out_color = vec4(clamp(ldr, 0.0, 1.0), 1.0);
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_hdr_tex = -1
        self.loc_bloom_tex = -1
        self.loc_enable_bloom = -1
        self.loc_bloom_intensity = -1
        self.loc_exposure = -1
        self.loc_display_mode = -1
        self.loc_view_mode = -1
        self.loc_ocio_enabled = -1
        self.loc_ocio_lut3d = -1
        self.loc_has_ocio_lut = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(_FULLSCREEN_QUAD_VS, self.FS_CODE, {0: "in_pos"}, "GLDisplayPostShader")
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_hdr_tex = GL.glGetUniformLocation(prog, "u_hdr_tex")
        self.loc_bloom_tex = GL.glGetUniformLocation(prog, "u_bloom_tex")
        self.loc_enable_bloom = GL.glGetUniformLocation(prog, "u_enable_bloom")
        self.loc_bloom_intensity = GL.glGetUniformLocation(prog, "u_bloom_intensity")
        self.loc_exposure = GL.glGetUniformLocation(prog, "u_exposure")
        self.loc_display_mode = GL.glGetUniformLocation(prog, "u_display_mode")
        self.loc_view_mode = GL.glGetUniformLocation(prog, "u_view_mode")
        self.loc_ocio_enabled = GL.glGetUniformLocation(prog, "u_ocio_enabled")
        self.loc_ocio_lut3d = GL.glGetUniformLocation(prog, "u_ocio_lut3d")
        self.loc_has_ocio_lut = GL.glGetUniformLocation(prog, "u_has_ocio_lut")


class SSSSShader(GLShaderProgramMixin):
    """Jimenez Separable Subsurface Scattering (H + V bilateral RGB-MFP pass on demodulated diffuse irradiance ONLY)."""

    FS_CODE = (
        """
    #version 450 core
    in vec2 v_uv;
    out vec4 out_diff;
"""
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + """
    layout(std430, binding = 0) readonly buffer MaterialSSBO {
        GPUMaterial u_materials[];
    };

    uniform sampler2D u_src_tex;
    uniform sampler2D u_gbuf_rt2;
    uniform usampler2D u_gbuf_rt3_id;
    uniform sampler2D u_gbuf_depth;

    uniform mat4 u_proj;
    uniform mat4 u_inv_proj;
    uniform vec2 u_texel_size;
    uniform vec2 u_blur_dir;
    uniform int u_is_ortho;
    uniform float u_sss_world_scale;

    vec3 reconstruct_view_pos(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return vp.xyz / max(abs(vp.w), 1e-6);
    }

    float linear_eye_depth(vec2 uv, float depth) {
        return abs(reconstruct_view_pos(uv, depth).z);
    }

    void main() {
        vec4 center_val = textureLod(u_src_tex, v_uv, 0.0);
        float depth = textureLod(u_gbuf_depth, v_uv, 0.0).r;
        if (depth >= 0.99999) {
            out_diff = center_val;
            return;
        }
        float sss = clamp(textureLod(u_gbuf_rt2, v_uv, 0.0).z, 0.0, 1.0);
        if (sss <= 0.005) {
            out_diff = center_val;
            return;
        }

        uint mat_id = texelFetch(u_gbuf_rt3_id, ivec2(gl_FragCoord.xy), 0).x;
        GPUMaterial mat = u_materials[mat_id];
        vec3 sss_col = clamp(mat.sss_col_trans.rgb, vec3(0.05), vec3(2.0));
        vec3 raw_rad = vec3(mat.rgamma_td_sradxy.z, mat.rgamma_td_sradxy.w, mat.sss_radz_pad.x);
        vec3 mfp_rgb = clamp(raw_rad * mix(vec3(1.0), sss_col, 0.65), vec3(0.02), vec3(4.0));
        float max_mfp = max(max(mfp_rgb.r, mfp_rgb.g), mfp_rgb.b);
        vec3 norm_sig = clamp((mfp_rgb / max(max_mfp, 1e-4)) * 0.48, vec3(0.06), vec3(0.55));

        vec3 P_v = reconstruct_view_pos(v_uv, depth);
        float c_z = abs(P_v.z);
        float world_rad = max_mfp * max(u_sss_world_scale, 0.005) * sss;
        vec4 p_off = u_proj * vec4(P_v + vec3(world_rad, 0.0, 0.0), 1.0);
        vec2 uv_off = (p_off.xy / max(abs(p_off.w), 1e-6)) * 0.5 + 0.5;
        float rad_uv_x = abs(uv_off.x - v_uv.x);
        float aspect = u_texel_size.y / max(u_texel_size.x, 1e-6);
        vec2 max_step_uv = clamp(
            vec2(rad_uv_x, rad_uv_x * aspect),
            u_texel_size * 1.5,
            vec2(0.045)
        );
        vec2 dir_uv = u_blur_dir * max_step_uv;
        float z_sigma = max(c_z * 0.035, 0.03);

        vec3 acc = center_val.rgb;
        vec3 w_sum = vec3(1.0);
        for (int k = -5; k <= 5; k++) {
            if (k == 0) continue;
            float t = float(k) / 5.0;
            vec2 suv = clamp(v_uv + dir_uv * t, vec2(0.001), vec2(0.999));
            float sd = textureLod(u_gbuf_depth, suv, 0.0).r;
            if (sd >= 0.99995) continue;
            float s_sss = clamp(textureLod(u_gbuf_rt2, suv, 0.0).z, 0.0, 1.0);
            if (s_sss <= 0.005) continue;
            float sz = linear_eye_depth(suv, sd);
            float dz = (sz - c_z) / z_sigma;
            float w_z = exp(-0.5 * dz * dz) * smoothstep(0.0, 0.25, s_sss);
            vec3 w_rgb = exp(-0.5 * (t * t) / (norm_sig * norm_sig)) * w_z;
            vec3 s_col = max(textureLod(u_src_tex, suv, 0.0).rgb, vec3(0.0));
            acc += s_col * w_rgb;
            w_sum += w_rgb;
        }
        vec3 blurred = acc / max(w_sum, vec3(1e-5));
        // Subtle subsurface color scatter tint on high-radius diffuse lobe
        vec3 sss_res = mix(center_val.rgb, blurred * mix(vec3(1.0), sss_col, 0.25), sss);
        out_diff = vec4(max(sss_res, vec3(0.0)), center_val.a);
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
        prog = _compile_shader_program(_FULLSCREEN_QUAD_VS, self.FS_CODE, {0: "in_pos"}, "SSSSShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_src_tex", "u_gbuf_rt2", "u_gbuf_rt3_id", "u_gbuf_depth",
            "u_proj", "u_inv_proj", "u_texel_size", "u_blur_dir",
            "u_is_ortho", "u_sss_world_scale",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (("u_src_tex", 0), ("u_gbuf_rt2", 1), ("u_gbuf_rt3_id", 2), ("u_gbuf_depth", 3)):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


class TAAResolveShader(GLShaderProgramMixin):
    """#version 450 core Karis-tonemapped TAA resolve with YCoCg variance clamp & RCAS sharpening."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec2 in_pos;
    out vec2 v_uv;
    void main() {
        v_uv = in_pos * 0.5 + 0.5;
        gl_Position = vec4(in_pos, 0.0, 1.0);
    }
    """

    FS_CODE = """
    #version 450 core
    in vec2 v_uv;
    layout(location = 0) out vec4 out_hdr;

    uniform sampler2D u_curr_tex;
    uniform sampler2D u_hist_tex;
    uniform sampler2D u_vel_tex;
    uniform sampler2D u_depth_tex;
    uniform vec2 u_texel_size;
    uniform int u_history_valid;
    uniform float u_sharpness;
    uniform int u_frame_idx;

    vec3 sanitize_hdr(vec3 c) {
        bvec3 bad = bvec3(isnan(c.x) || isinf(c.x), isnan(c.y) || isinf(c.y), isnan(c.z) || isinf(c.z));
        vec3 safe = mix(c, vec3(0.0), bad);
        return clamp(safe, vec3(0.0), vec3(65504.0));
    }

    float luma_rgb(vec3 c) {
        return max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    }

    vec3 karis_forward(vec3 c) {
        vec3 clamped = sanitize_hdr(c);
        return clamped / (1.0 + luma_rgb(clamped));
    }

    vec3 karis_inverse(vec3 c) {
        vec3 clamped = sanitize_hdr(c);
        return sanitize_hdr(clamped / max(1.0 - luma_rgb(clamped), 1e-4));
    }

    vec3 rgb_to_ycocg(vec3 c) {
        float y  = dot(c, vec3( 0.25, 0.50,  0.25));
        float co = dot(c, vec3( 0.50, 0.00, -0.50));
        float cg = dot(c, vec3(-0.25, 0.50, -0.25));
        return vec3(y, co, cg);
    }

    vec3 ycocg_to_rgb(vec3 ycc) {
        float y = ycc.x;
        float co = ycc.y;
        float cg = ycc.z;
        return max(vec3(y + co - cg, y + cg, y - co - cg), vec3(0.0));
    }

    vec3 sample_history_catmull_rom(vec2 uv) {
        vec2 tex_size = 1.0 / max(u_texel_size, vec2(1e-6));
        vec2 sample_pos = uv * tex_size;
        vec2 tc1 = floor(sample_pos - 0.5) + 0.5;
        vec2 f = sample_pos - tc1;
        vec2 f2 = f * f;
        vec2 f3 = f2 * f;

        vec2 w0 = -0.5 * f3 + f2 - 0.5 * f;
        vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
        vec2 w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
        vec2 w3 = 0.5 * f3 - 0.5 * f2;

        vec2 w12 = w1 + w2;
        vec2 offset12 = w2 / max(w12, vec2(1e-5));

        vec2 tc0 = (tc1 - 1.0) * u_texel_size;
        vec2 tc3 = (tc1 + 2.0) * u_texel_size;
        vec2 tc12 = (tc1 + offset12) * u_texel_size;

        vec3 s10 = karis_forward(textureLod(u_hist_tex, clamp(vec2(tc12.x, tc0.y),  vec2(0.0005), vec2(0.9995)), 0.0).rgb);
        vec3 s01 = karis_forward(textureLod(u_hist_tex, clamp(vec2(tc0.x,  tc12.y), vec2(0.0005), vec2(0.9995)), 0.0).rgb);
        vec3 s11 = karis_forward(textureLod(u_hist_tex, clamp(vec2(tc12.x, tc12.y), vec2(0.0005), vec2(0.9995)), 0.0).rgb);
        vec3 s21 = karis_forward(textureLod(u_hist_tex, clamp(vec2(tc3.x,  tc12.y), vec2(0.0005), vec2(0.9995)), 0.0).rgb);
        vec3 s12 = karis_forward(textureLod(u_hist_tex, clamp(vec2(tc12.x, tc3.y),  vec2(0.0005), vec2(0.9995)), 0.0).rgb);

        float cw10 = w12.x * w0.y;
        float cw01 = w0.x  * w12.y;
        float cw11 = w12.x * w12.y;
        float cw21 = w3.x  * w12.y;
        float cw12 = w12.x * w3.y;
        float wsum = max(cw10 + cw01 + cw11 + cw21 + cw12, 1e-5);
        return max((s10 * cw10 + s01 * cw01 + s11 * cw11 + s21 * cw21 + s12 * cw12) / wsum, vec3(0.0));
    }

    vec3 clip_to_aabb(vec3 q, vec3 mean_ycc, vec3 min_ycc, vec3 max_ycc) {
        vec3 center = 0.5 * (max_ycc + min_ycc);
        vec3 extents = max(0.5 * (max_ycc - min_ycc), vec3(1e-4));
        vec3 v_clip = q - center;
        vec3 v_unit = v_clip / extents;
        vec3 a_unit = abs(v_unit);
        float max_unit = max(a_unit.x, max(a_unit.y, a_unit.z));
        if (max_unit > 1.0) {
            return center + v_clip / max_unit;
        }
        return q;
    }

    void main() {
        vec4 curr_rgba = textureLod(u_curr_tex, v_uv, 0.0);
        vec3 curr_rgb = sanitize_hdr(curr_rgba.rgb);
        float curr_a = (isnan(curr_rgba.a) || isinf(curr_rgba.a)) ? 1.0 : clamp(curr_rgba.a, 0.0, 1.0);
        vec3 curr_k = karis_forward(curr_rgb);

        // 3x3 neighborhood YCoCg moments + closest-depth velocity dilation
        vec3 m1 = vec3(0.0);
        vec3 m2 = vec3(0.0);
        float best_depth = 2.0;
        vec2 best_vel_uv = v_uv;
        vec3 n_k = curr_k;
        vec3 s_k = curr_k;
        vec3 w_k = curr_k;
        vec3 e_k = curr_k;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * u_texel_size, vec2(0.0005), vec2(0.9995));
                vec3 sk = karis_forward(textureLod(u_curr_tex, suv, 0.0).rgb);
                if (dx == 0 && dy == -1) s_k = sk;
                if (dx == 0 && dy ==  1) n_k = sk;
                if (dx == -1 && dy == 0) w_k = sk;
                if (dx ==  1 && dy == 0) e_k = sk;
                vec3 ycc = rgb_to_ycocg(sk);
                m1 += ycc;
                m2 += ycc * ycc;
                float d = textureLod(u_depth_tex, suv, 0.0).r;
                if (d < best_depth) {
                    best_depth = d;
                    best_vel_uv = suv;
                }
            }
        }
        m1 /= 9.0;
        m2 /= 9.0;
        vec3 std_dev = sqrt(max(m2 - m1 * m1, vec3(0.0)));

        // Pass-through on first frame or invalid history so HDR values are untouched (still NaN/Inf sanitized)
        if (u_history_valid == 0) {
            out_hdr = vec4(curr_rgb, curr_a);
            return;
        }

        // Optional RCAS local contrast sharpening on current Karis-weighted sample (bounded away from luma=1.0 singularity)
        float sharp = clamp(u_sharpness, 0.0, 1.0);
        vec3 curr_sharp_k = curr_k;
        if (sharp > 1e-4) {
            float mn_l = min(luma_rgb(curr_k), min(min(luma_rgb(n_k), luma_rgb(s_k)), min(luma_rgb(w_k), luma_rgb(e_k))));
            float mx_l = max(luma_rgb(curr_k), max(max(luma_rgb(n_k), luma_rgb(s_k)), max(luma_rgb(w_k), luma_rgb(e_k))));
            float peak = -0.18 * sharp;
            float amp = clamp(min(mn_l, max(1.0 - mx_l, 0.0)) / max(mx_l, 1e-4), 0.0, 1.0);
            float w_rcas = sqrt(amp) * peak;
            curr_sharp_k = max((curr_k + w_rcas * (n_k + s_k + w_k + e_k)) / max(1.0 + 4.0 * w_rcas, 1e-4), vec3(0.0));
            float l_sharp = luma_rgb(curr_sharp_k);
            float l_cap = max(luma_rgb(curr_k), 0.985);
            if (l_sharp > l_cap && l_sharp > 1e-5) {
                curr_sharp_k *= (l_cap / l_sharp);
            }
        }

        vec2 vel = textureLod(u_vel_tex, best_vel_uv, 0.0).rg;
        if (any(isnan(vel)) || any(isinf(vel))) {
            vel = vec2(0.0);
        }
        vec2 prev_uv = v_uv - vel;
        if (prev_uv.x <= 0.0005 || prev_uv.x >= 0.9995 || prev_uv.y <= 0.0005 || prev_uv.y >= 0.9995) {
            out_hdr = vec4(karis_inverse(curr_sharp_k), curr_a);
            return;
        }

        vec3 hist_k = sample_history_catmull_rom(prev_uv);
        vec3 hist_ycc = rgb_to_ycocg(hist_k);
        float speed_px = length(vel / max(u_texel_size, vec2(1e-6)));
        float gamma = mix(1.35, 0.85, clamp(speed_px * 0.12, 0.0, 1.0));
        vec3 min_ycc = m1 - gamma * std_dev;
        vec3 max_ycc = m1 + gamma * std_dev;
        vec3 clamped_hist_k = ycocg_to_rgb(clip_to_aabb(hist_ycc, m1, min_ycc, max_ycc));

        float static_w = clamp(1.0 - 1.0 / float(min(u_frame_idx + 1, 8)), 0.50, 0.875);
        float hist_weight = mix(static_w, 0.68, clamp(speed_px * 0.10, 0.0, 1.0));
        vec3 resolved_k = mix(curr_sharp_k, clamped_hist_k, hist_weight);
        out_hdr = vec4(karis_inverse(resolved_k), curr_a);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.locs = {}

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(self.VS_CODE, self.FS_CODE, {0: "in_pos"}, "TAAResolveShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_curr_tex", "u_hist_tex", "u_vel_tex", "u_depth_tex",
            "u_texel_size", "u_history_valid", "u_sharpness", "u_frame_idx",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        GL.glUseProgram(prog)
        for u_name, unit in (("u_curr_tex", 0), ("u_hist_tex", 1), ("u_vel_tex", 2), ("u_depth_tex", 3)):
            if self.locs[u_name] != -1:
                GL.glUniform1i(self.locs[u_name], unit)
        GL.glUseProgram(0)


