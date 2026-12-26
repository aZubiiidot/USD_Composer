"""Cook-Torrance GGX PBR shader with IBL, shadow atlas, and USD/MaterialX textures."""

from __future__ import annotations
from typing import Optional
from OpenGL import GL
from usd_composer.renderer.math_culling import GLShaderProgramMixin


class PBRShader(GLShaderProgramMixin):
    """Compiles and manages a Cook-Torrance GGX GLSL PBR shader program."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_normal;
    in vec2 in_uv;
    in vec4 in_tangent;
    in vec3 in_color;
    in vec4 in_inst_col0;
    in vec4 in_inst_col1;
    in vec4 in_inst_col2;
    in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform mat3 u_normal_mat;
    uniform int u_use_instancing;

    centroid out vec3 v_world_pos;
    centroid out vec3 v_world_normal;
    centroid out vec2 v_uv;
    out vec3 v_color;
    centroid out mat3 v_tbn;

    mat3 transpose3(mat3 m) {
        return mat3(
            m[0][0], m[1][0], m[2][0],
            m[0][1], m[1][1], m[2][1],
            m[0][2], m[1][2], m[2][2]
        );
    }

    mat3 inverse3(mat3 m) {
        float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
        float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
        float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];
        float b01 = a22 * a11 - a12 * a21;
        float b11 = -a22 * a10 + a12 * a20;
        float b21 = a21 * a10 - a11 * a20;
        float det = a00 * b01 + a01 * b11 + a02 * b21;
        if (abs(det) < 1e-8) {
            return mat3(1.0);
        }
        float inv_det = 1.0 / det;
        return mat3(
            b01 * inv_det, (-a22 * a01 + a02 * a21) * inv_det, (a12 * a01 - a02 * a11) * inv_det,
            b11 * inv_det, (a22 * a00 - a02 * a20) * inv_det, (-a12 * a00 + a02 * a10) * inv_det,
            b21 * inv_det, (-a21 * a00 + a01 * a20) * inv_det, (a11 * a00 - a01 * a10) * inv_det
        );
    }

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        mat3 norm_mat = (u_use_instancing == 1)
            ? transpose3(inverse3(mat3(model_mat)))
            : u_normal_mat;

        vec4 world_p = model_mat * vec4(in_position, 1.0);
        v_world_pos = world_p.xyz;

        vec3 n_raw = norm_mat * in_normal;
        vec3 N = (dot(n_raw, n_raw) > 1e-10) ? normalize(n_raw) : vec3(0.0, 1.0, 0.0);
        vec3 t_raw = mat3(model_mat) * in_tangent.xyz;
        vec3 t_ortho = t_raw - dot(t_raw, N) * N;
        vec3 T = (dot(t_ortho, t_ortho) > 1e-10) ? normalize(t_ortho) : vec3(1.0, 0.0, 0.0);
        if (abs(dot(T, N)) > 0.99) {
            vec3 up_ref = (abs(N.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            T = normalize(cross(up_ref, N));
        }
        float h_sign = (in_tangent.w < 0.0) ? -1.0 : 1.0;
        vec3 B = normalize(cross(N, T)) * h_sign;
        v_tbn = mat3(T, B, N);

        v_world_normal = N;
        v_uv = in_uv;
        v_color = in_color;

        gl_Position = u_proj * u_view * world_p;
    }
    """

    FS_CODE = """
    #version 330 core
    centroid in vec3 v_world_pos;
    centroid in vec3 v_world_normal;
    centroid in vec2 v_uv;
    in vec3 v_color;
    centroid in mat3 v_tbn;
    out vec4 frag_color;

    uniform vec3 u_eye_pos;
    uniform vec3 u_base_color;
    uniform float u_roughness;
    uniform float u_metallic;
    uniform float u_opacity;
    uniform float u_transmission;
    uniform vec3 u_transmission_color;
    uniform float u_ior;
    uniform float u_subsurface;
    uniform vec3 u_subsurface_color;

    uniform int u_has_diffuse_map;
    uniform sampler2D u_diffuse_map;
    uniform int u_diffuse_is_srgb;
    uniform int u_diffuse_colorspace; // 0 = sRGB encoded, 1 = Linear Rec.709, 2 = ACEScg, 3 = ACES2065-1
    uniform int u_alpha_cutout;

    uniform int u_has_normal_map;
    uniform int u_normal_is_bc5;
    uniform sampler2D u_normal_map;

    uniform int u_has_roughness_map;
    uniform sampler2D u_roughness_map;

    uniform int u_has_metallic_map;
    uniform sampler2D u_metallic_map;
    uniform int u_has_opacity_map;
    uniform sampler2D u_opacity_map;
    uniform float u_normal_scale;
    uniform vec4 u_base_remap;
    uniform float u_base_gamma;
    uniform vec4 u_rough_remap;
    uniform float u_rough_gamma;
    uniform int u_rough_gamma_encode;
    uniform int u_rough_is_srgb;

    // Lighting mode: 0 = Scene Lights, 1 = Headlight, 2 = Unlit
    uniform int u_lighting_mode;
    // Color mode: 0 = ACES, 1 = sRGB, 2 = Raw (legacy)
    uniform int u_color_mode;
    // OCIO Display & View modes
    uniform int u_display_mode; // 0 = sRGB - Display, 1 = Display P3, 2 = Rec.1886 Rec.709, 3 = Raw
    uniform int u_view_mode;    // 0 = ACES 2.0 SDR, 1 = Un-tone-mapped, 2 = Raw
    uniform int u_ocio_enabled; // 1 = enabled, 0 = disabled
    uniform sampler3D u_ocio_lut3d;
    uniform int u_has_ocio_lut;
    uniform float u_exposure;
    uniform int u_enable_diffuse;
    uniform int u_enable_specular;
    uniform int u_enable_shadows;

    // Shadow Atlas (2x2 tiles in dynamic NxN texture for up to 4 lights)
    uniform sampler2D u_shadow_atlas;
    uniform mat4 u_light_vp[4];
    uniform int u_light_has_shadow[4];
    uniform int u_light_is_dome_virtual[4];
    uniform float u_shadow_world_texel[4];
    uniform vec2 u_shadow_tile_offsets[4];
    uniform float u_shadow_pcf_radius;
    uniform float u_shadow_normal_bias;
    uniform float u_shadow_atlas_size;
    uniform int u_shadow_mode;           // 0 = Off, 1 = PCF, 2 = PCSS
    uniform vec4 u_shadow_pcss_params[4]; // near, far, light_uv_spread, is_ortho

    // Scene lights (prioritized Top-16 for Draft forward PBR)
    uniform int u_num_lights;
    uniform int u_light_types[16];
    uniform vec3 u_light_pos[16];
    uniform vec3 u_light_dir[16];
    uniform vec3 u_light_right[16];
    uniform vec3 u_light_up[16];
    uniform vec2 u_light_size[16];
    uniform vec3 u_light_color[16];
    uniform float u_light_intensity[16];
    uniform float u_light_cone_angle[16];
    uniform float u_light_cone_softness[16];
    uniform float u_light_diffuse[16];
    uniform float u_light_specular[16];
    uniform vec3 u_light_shadow_color[16];
    uniform float u_light_focus[16];
    uniform vec3 u_light_focus_tint[16];
    uniform int u_light_shadow_slot[16];

    // Dome / Environment Light
    uniform int u_has_authored_lights;
    uniform int u_has_dome_light;
    uniform vec3 u_dome_color;
    uniform float u_dome_intensity;
    uniform mat3 u_dome_rot_mat;
    uniform int u_has_dome_map;
    uniform sampler2D u_dome_map;
    uniform int u_dome_format;     // 0 = latlong, 1 = mirroredBall, 2 = angular
    uniform int u_dome_colorspace; // 0 = sRGB, 1 = Linear Rec.709, 2 = ACEScg, 3 = ACES2065-1
    uniform float u_dome_ibl_scale;

    const float PI = 3.14159265359;

    // Rec.709 to ACEScg (AP1) matrix (GLSL column-major)
    const mat3 M_Rec709_to_ACEScg = mat3(
        0.613097, 0.070194, 0.020616,
        0.339523, 0.916354, 0.109570,
        0.047379, 0.013452, 0.869814
    );

    // ACEScg (AP1) to Rec.709 matrix (GLSL column-major)
    const mat3 M_ACEScg_to_Rec709 = mat3(
        1.70505, -0.13026, -0.02401,
       -0.62420,  1.14080, -0.12897,
       -0.08085, -0.01054,  1.15298
    );

    // ACES2065-1 (AP0) to Rec.709 matrix (GLSL column-major)
    const mat3 M_ACES2065_to_Rec709 = mat3(
        2.52169, -0.27854, -0.01594,
       -1.16723,  1.30470, -0.11974,
       -0.35446, -0.02616,  1.13568
    );

    // Rec.709 to Display P3 matrix (GLSL column-major)
    const mat3 M_Rec709_to_P3 = mat3(
        0.822462, 0.033194, 0.017083,
        0.177538, 0.966806, 0.072397,
        0.000000, 0.000000, 0.910520
    );

    vec3 linear_to_srgb(vec3 c) {
        vec3 c_lo = c * 12.92;
        vec3 c_hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
        return clamp(mix(c_lo, c_hi, step(vec3(0.0031308), c)), 0.0, 1.0);
    }

    vec3 linear_to_rec1886(vec3 c) {
        return clamp(pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)), 0.0, 1.0);
    }

    vec3 ACEScg_to_sRGB(vec3 color) {
        // Hill ACES RRT+ODT (expects Linear Rec.709 -> outputs Linear Rec.709) + sRGB EOTF
        const mat3 ACESInputMat = mat3(
            0.59719, 0.07600, 0.02840,
            0.35458, 0.90834, 0.13383,
            0.04823, 0.01566, 0.83777
        );
        const mat3 ACESOutputMat = mat3(
             1.60475, -0.10208, -0.00327,
            -0.53108,  1.10813, -0.07276,
            -0.07367, -0.00605,  1.07602
        );
        vec3 v = ACESInputMat * color;
        vec3 a = v * (v + 0.0245786) - 0.000090537;
        vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
        return linear_to_srgb(clamp(ACESOutputMat * (a / b), 0.0, 1.0));
    }

    vec3 apply_ocio_lut(vec3 lin_rec709) {
        vec3 ev = clamp((log2(max(lin_rec709, vec3(0.0)) + 0.0009765625) + 10.0) / 16.0, vec3(0.0), vec3(1.0));
        vec3 uvw = (ev * 32.0 + 0.5) / 33.0;
        return texture(u_ocio_lut3d, uvw).rgb;
    }

    vec3 apply_display_eotf(vec3 lin_color) {
        if (u_display_mode == 1) {
            vec3 p3_lin = max(M_Rec709_to_P3 * lin_color, vec3(0.0));
            return linear_to_srgb(p3_lin);
        } else if (u_display_mode == 2) {
            return linear_to_rec1886(lin_color);
        } else if (u_display_mode == 3) {
            return clamp(lin_color, 0.0, 1.0);
        }
        return linear_to_srgb(lin_color);
    }

    vec3 convert_dome_color(vec3 col) {
        if (u_dome_colorspace == 0) {
            return pow(max(col, vec3(0.0)), vec3(2.2));
        } else if (u_dome_colorspace == 2) {
            return max(M_ACEScg_to_Rec709 * col, vec3(0.0));
        } else if (u_dome_colorspace == 3) {
            return max(M_ACES2065_to_Rec709 * col, vec3(0.0));
        }
        return col;
    }

    vec2 dome_dir_to_uv_pbr(vec3 r_dir, int fmt) {
        if (fmt == 1) {
            float denom = sqrt(max(2.0 * (1.0 + r_dir.z), 1e-6));
            vec2 m = vec2(-r_dir.x, r_dir.y) / denom;
            return clamp(vec2(0.5) + m * 0.5, vec2(0.0005), vec2(0.9995));
        }
        if (fmt == 2) {
            float theta = acos(clamp(r_dir.z, -1.0, 1.0));
            float r = (theta / PI) * 0.5;
            vec2 p = vec2(-r_dir.x, r_dir.y);
            float plen = length(p);
            vec2 d2 = (plen > 1e-6) ? (p / plen) : vec2(0.0);
            return clamp(vec2(0.5) + d2 * r, vec2(0.0005), vec2(0.9995));
        }
        float phi = (abs(r_dir.x) < 1e-6 && abs(r_dir.z) < 1e-6) ? 0.0 : atan(-r_dir.x, r_dir.z);
        float theta = asin(clamp(r_dir.y, -1.0, 1.0));
        return vec2(phi / (2.0 * PI) + 0.5, theta / PI + 0.5);
    }

    float linearize_shadow_depth(float d01, vec4 pcss_p) {
        float n = max(pcss_p.x, 0.001);
        float f = max(pcss_p.y, n + 0.1);
        if (pcss_p.w > 0.5) {
            return n + clamp(d01, 0.0, 1.0) * (f - n);
        }
        float z_ndc = clamp(d01, 0.0, 1.0) * 2.0 - 1.0;
        return (2.0 * n * f) / max(f + n - z_ndc * (f - n), 1e-4);
    }

    float sample_shadow(int idx, vec3 world_pos, vec3 N, vec3 L, float NdotL) {
        float graze = 1.0 - clamp(NdotL, 0.0, 1.0);
        float n_bias = max(u_shadow_normal_bias, 0.5);
        vec3 biased_pos = world_pos
            + N * (u_shadow_world_texel[idx] * (n_bias + 8.0 * graze * graze))
            + L * (u_shadow_world_texel[idx] * (n_bias + 6.0 * graze));
        vec4 lp = u_light_vp[idx] * vec4(biased_pos, 1.0);
        if (lp.w <= 0.0001) return 1.0;
        vec3 ndc = lp.xyz / lp.w;
        vec3 proj_coords = ndc * 0.5 + 0.5;
        if (proj_coords.z > 1.0 || proj_coords.x < 0.0 || proj_coords.x > 1.0 || proj_coords.y < 0.0 || proj_coords.y > 1.0) {
            return 1.0;
        }
        vec2 tile_off = u_shadow_tile_offsets[idx];
        vec2 sub_uv = clamp(proj_coords.xy * 0.5, vec2(0.002), vec2(0.498));
        vec2 atlas_uv = tile_off + sub_uv;
        float atlas_sz = max(u_shadow_atlas_size, 512.0);
        float bias = (u_light_is_dome_virtual[idx] == 1)
            ? 0.0003
            : max(0.0025 * (1.0 - NdotL), 0.0004);
        if (u_shadow_mode == 2 || u_light_is_dome_virtual[idx] == 1) {
            // 16-tap Vogel-disk PCSS with strict 2x2 tile clamping
            float ang = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
            float ca = cos(ang);
            float sa = sin(ang);
            mat2 rot = mat2(ca, -sa, sa, ca);
            vec4 pcss_p = u_shadow_pcss_params[idx];
            float rad = max(u_shadow_pcf_radius, 0.5) / atlas_sz;
            if (u_shadow_mode == 2) {
                float z_recv = linearize_shadow_depth(proj_coords.z - bias, pcss_p);
                float search_r = (pcss_p.w > 0.5)
                    ? clamp(pcss_p.z * 6.0, 2.0 / atlas_sz, 0.03)
                    : clamp(pcss_p.z * max(z_recv - pcss_p.x, 0.05) / max(z_recv, 0.1), 2.0 / atlas_sz, 0.035);
                float b_sum = 0.0;
                int b_cnt = 0;
                for (int k = 0; k < 16; k++) {
                    float fk = float(k) + 0.5;
                    float r_f = sqrt(fk / 16.0);
                    float th = fk * 2.39996323;
                    vec2 off = rot * (vec2(cos(th), sin(th)) * r_f) * search_r;
                    vec2 suv = tile_off + clamp(sub_uv + off, vec2(0.002), vec2(0.498));
                    float sd = texture(u_shadow_atlas, suv).r;
                    if (proj_coords.z - bias > sd) {
                        b_sum += linearize_shadow_depth(sd, pcss_p);
                        b_cnt++;
                    }
                }
                if (b_cnt == 0) return 1.0;
                float avg_b = b_sum / float(b_cnt);
                float dist_b = max(z_recv - avg_b, 0.0);
                float penumbra = (pcss_p.w > 0.5)
                    ? (pcss_p.z * dist_b * 2.0)
                    : (pcss_p.z * dist_b / max(avg_b, 0.05));
                rad = clamp(penumbra * (max(u_shadow_pcf_radius, 0.5) / 8.0), 1.0 / atlas_sz, 0.045);
            }
            float shadow = 0.0;
            for (int k = 0; k < 16; k++) {
                float fk = float(k) + 0.5;
                float r_f = sqrt(fk / 16.0);
                float th = fk * 2.39996323;
                vec2 off = rot * (vec2(cos(th), sin(th)) * r_f) * rad;
                vec2 suv = tile_off + clamp(sub_uv + off, vec2(0.002), vec2(0.498));
                float pcf_d = texture(u_shadow_atlas, suv).r;
                shadow += (proj_coords.z - bias > pcf_d) ? 0.0 : 1.0;
            }
            return shadow / 16.0;
        }
        float texel = 2.0 / atlas_sz;
        float shadow = 0.0;
        for (int sx = -1; sx <= 1; sx++) {
            for (int sy = -1; sy <= 1; sy++) {
                vec2 suv = tile_off + clamp(sub_uv + vec2(float(sx), float(sy)) * texel, vec2(0.002), vec2(0.498));
                float pcf_d = texture(u_shadow_atlas, suv).r;
                shadow += (proj_coords.z - bias > pcf_d) ? 0.0 : 1.0;
            }
        }
        return shadow / 9.0;
    }

    float DistributionGGX(vec3 N, vec3 H, float roughness) {
        float a = roughness * roughness;
        float a2 = a * a;
        float NdotH = max(dot(N, H), 0.0);
        float NdotH2 = NdotH * NdotH;
        float num = a2;
        float denom = (NdotH2 * (a2 - 1.0) + 1.0);
        denom = PI * denom * denom;
        return num / max(denom, 0.0000001);
    }

    float GeometrySchlickGGX(float NdotV, float roughness) {
        float r = (roughness + 1.0);
        float k = (r * r) / 8.0;
        float num = NdotV;
        float denom = NdotV * (1.0 - k) + k;
        return num / max(denom, 0.0000001);
    }

    float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
        float NdotV = max(dot(N, V), 0.0);
        float NdotL = max(dot(N, L), 0.0);
        float ggx2 = GeometrySchlickGGX(NdotV, roughness);
        float ggx1 = GeometrySchlickGGX(NdotL, roughness);
        return ggx1 * ggx2;
    }

    vec3 fresnelSchlick(float cosTheta, vec3 F0) {
        return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    }

    vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
        return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    }

    float srgb_to_lin_scalar(float c) {
        if (c <= 0.04045) return c / 12.92;
        return pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    }

    float lin_to_srgb_scalar(float c) {
        if (c <= 0.0031308) return 12.92 * max(c, 0.0);
        return 1.055 * pow(max(c, 0.0), 0.4166667) - 0.055;
    }

    vec3 apply_remap_vec3(vec3 v, vec4 r) {
        float denom = r.y - r.x;
        if (abs(denom) < 1e-6) return v;
        vec3 t = clamp((v - vec3(r.x)) / denom, 0.0, 1.0);
        return mix(vec3(r.z), vec3(r.w), t);
    }

    float apply_remap_float(float v, vec4 r) {
        float denom = r.y - r.x;
        if (abs(denom) < 1e-6) return v;
        float t = clamp((v - r.x) / denom, 0.0, 1.0);
        return mix(r.z, r.w, t);
    }

    vec2 EnvBRDFApprox(float roughness, float NoV) {
        const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
        const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
        vec4 r = roughness * c0 + c1;
        float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
        vec2 AB = vec2(-1.04, 1.04) * a004 + r.zw;
        return AB;
    }

    void main() {
        float op_mask = clamp(u_opacity, 0.0, 1.0);
        if (u_has_opacity_map == 1) {
            op_mask *= texture(u_opacity_map, v_uv, -0.75).r;
        }
        if (u_alpha_cutout == 1 && op_mask < 0.55) {
            discard;
        }

        vec3 albedo = u_base_color * v_color;
        if (u_has_diffuse_map == 1) {
            vec4 tex_col = texture(u_diffuse_map, v_uv);
            if (u_alpha_cutout == 1 && u_has_opacity_map == 0 && tex_col.a < 0.50) {
                discard;
            }
            vec3 lin_tex = tex_col.rgb;
            if (u_diffuse_colorspace == 0 || (u_diffuse_colorspace == 0 && u_diffuse_is_srgb == 1)) {
                // sRGB Encoded Rec.709 -> Linear Rec.709
                lin_tex = pow(max(tex_col.rgb, vec3(0.0)), vec3(2.2));
            } else if (u_diffuse_colorspace == 2) {
                // ACEScg -> Linear Rec.709
                lin_tex = max(M_ACEScg_to_Rec709 * tex_col.rgb, vec3(0.0));
            } else if (u_diffuse_colorspace == 3) {
                // ACES2065-1 -> Linear Rec.709
                lin_tex = max(M_ACES2065_to_Rec709 * tex_col.rgb, vec3(0.0));
            }
            if (abs(u_base_gamma - 1.0) > 1e-3 && u_base_gamma > 0.01) {
                lin_tex = pow(max(lin_tex, vec3(0.0)), vec3(u_base_gamma));
            }
            lin_tex = apply_remap_vec3(lin_tex, u_base_remap);
            albedo *= lin_tex;
        }

        // 1. Unlit Mode: output linearized albedo transformed to active display & view
        if (u_lighting_mode == 2) {
            vec3 unlit_color = albedo * 1.8;
            if (u_ocio_enabled == 1) {
                if (u_has_ocio_lut == 1) {
                    unlit_color = apply_ocio_lut(unlit_color);
                } else if (u_view_mode == 0) {
                    unlit_color = ACEScg_to_sRGB(unlit_color);
                } else if (u_view_mode == 1) {
                    unlit_color = apply_display_eotf(unlit_color);
                }
            }
            frag_color = vec4(clamp(unlit_color, 0.0, 1.0), 1.0);
            return;
        }

        float roughness = u_roughness;
        if (u_has_roughness_map == 1) {
            float r_raw = texture(u_roughness_map, v_uv).r;
            float r_in = (u_rough_is_srgb == 1) ? srgb_to_lin_scalar(r_raw) : r_raw;
            if (abs(u_rough_gamma - 1.0) > 1e-3 && u_rough_gamma > 0.01) {
                r_in = pow(max(r_in, 0.0), u_rough_gamma);
            }
            float r_remapped = apply_remap_float(r_in, u_rough_remap);
            if (u_rough_gamma_encode == 1) {
                roughness = lin_to_srgb_scalar(r_remapped);
            } else {
                roughness = r_remapped;
            }
        }
        roughness = clamp(roughness, 0.04, 1.0);

        float metallic = u_metallic;
        if (u_has_metallic_map == 1) {
            metallic *= texture(u_metallic_map, v_uv).r;
        }
        metallic = clamp(metallic, 0.0, 1.0);

        vec3 N_geom_orig = (dot(v_world_normal, v_world_normal) > 1e-10) ? normalize(v_world_normal) : vec3(0.0, 1.0, 0.0);
        vec3 V = (dot(u_eye_pos - v_world_pos, u_eye_pos - v_world_pos) > 1e-12)
            ? normalize(u_eye_pos - v_world_pos)
            : vec3(0.0, 0.0, 1.0);
        // Keep authored front orientation across smooth grazing bevels; only flip genuine reverse faces (never depend on CW/CCW gl_FrontFacing)
        float face_sign = (dot(N_geom_orig, V) < -0.45) ? -1.0 : 1.0;
        vec3 N_geom = N_geom_orig * face_sign;
        vec3 N = N_geom;
        if (u_has_normal_map == 1) {
            vec3 n_samp = texture(u_normal_map, v_uv).rgb;
            vec3 n_tex;
            if (u_normal_is_bc5 == 1) {
                n_tex.xy = n_samp.xy * 2.0 - 1.0;
                n_tex.z = sqrt(max(1e-6, 1.0 - dot(n_tex.xy, n_tex.xy)));
            } else {
                n_tex = n_samp * 2.0 - 1.0;
            }
            n_tex.xy *= u_normal_scale;
            if (dot(n_tex, n_tex) > 1e-8) {
                n_tex = normalize(n_tex);
                vec3 n_mapped = v_tbn[0] * n_tex.x + v_tbn[1] * n_tex.y + (v_tbn[2] * face_sign) * n_tex.z;
                if (dot(n_mapped, n_mapped) > 1e-8) {
                    N = normalize(n_mapped);
                }
            }
        }
        // Clamp grazing normal-map & smooth bevel normals softly above geometric & view horizon (prevents black edges)
        float ndotg_raw = dot(N, N_geom);
        if (ndotg_raw < 0.08) {
            N = normalize(N + N_geom * (0.08 - ndotg_raw));
        }
        float ndotv_raw = dot(N, V);
        if (ndotv_raw < 0.08) {
            N = normalize(N + V * (0.08 - ndotv_raw));
        }

        float eff_ior = (u_ior > 0.99) ? u_ior : 1.5;
        float f0_diel = pow((eff_ior - 1.0) / max(eff_ior + 1.0, 1.001), 2.0);
        vec3 F0 = mix(vec3(f0_diel), albedo, metallic);
        vec3 Lo = vec3(0.0);
        float dome_shadow_vis = 1.0;
        int has_dome_shadow = 0;
        vec3 dome_L = vec3(0.0, 1.0, 0.0);
        int has_dome_dir = 0;

        // Lighting Evaluation
        if (u_lighting_mode == 1) {
            // Headlight mode: Camera Key Light + Angle Top Fill Light + Ambient
            vec3 l_dir[2];
            vec3 l_col[2];
            l_dir[0] = V;
            l_col[0] = vec3(4.5);
            l_dir[1] = normalize(V + vec3(0.5, 0.8, 0.2));
            l_col[1] = vec3(2.4);

            for (int i = 0; i < 2; i++) {
                vec3 L = l_dir[i];
                vec3 H = normalize(V + L);
                float NdotL = max(dot(N, L), 0.0);
                if (NdotL > 0.0) {
                    float NDF = DistributionGGX(N, H, roughness);
                    float G = GeometrySmith(N, V, L, roughness);
                    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                    vec3 numerator = NDF * G * F;
                    float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001;
                    vec3 specular = numerator / denominator;
                    vec3 kS = F;
                    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
                    vec3 diff_term = (u_enable_diffuse == 1) ? (kD * albedo / PI) : vec3(0.0);
                    vec3 spec_term = (u_enable_specular == 1) ? specular : vec3(0.0);
                    float sh = (i == 0 && u_enable_shadows == 1 && u_light_has_shadow[0] == 1) ? sample_shadow(0, v_world_pos, N_geom, L, NdotL) : 1.0;
                    Lo += (diff_term + spec_term) * l_col[i] * NdotL * sh;
                }
            }
            if (u_enable_diffuse == 1) {
                Lo += vec3(0.65) * albedo; // ambient base fill
            }
        } else {
            // Scene Lights mode (u_lighting_mode == 0)
            if (u_has_authored_lights == 0) {
                // Soft neutral default light if no lights were authored in scene yet
                vec3 L = normalize(V + vec3(0.4, 0.7, 0.3));
                vec3 H = normalize(V + L);
                float NdotL = max(dot(N, L), 0.0);
                float NDF = DistributionGGX(N, H, roughness);
                float G = GeometrySmith(N, V, L, roughness);
                vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                vec3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
                vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                vec3 diff_term = (u_enable_diffuse == 1) ? (kD * albedo / PI) : vec3(0.0);
                vec3 spec_term = (u_enable_specular == 1) ? specular : vec3(0.0);
                float sh = (u_enable_shadows == 1 && u_light_has_shadow[0] == 1) ? sample_shadow(0, v_world_pos, N_geom, L, NdotL) : 1.0;
                Lo += (diff_term + spec_term) * vec3(4.8) * NdotL * sh;
                if (u_enable_diffuse == 1) {
                    Lo += vec3(0.60) * albedo;
                }
            } else {
                for (int i = 0; i < 16; i++) {
                    if (i >= u_num_lights) break;
                    int ltype = u_light_types[i];
                    vec3 L = vec3(0.0, 1.0, 0.0);
                    vec3 L_spec = vec3(0.0, 1.0, 0.0);
                    float atten = 1.0;
                    float emission_cos = 1.0;

                    if (ltype == 0) {
                        // 0 = Distant Light (Directional, infinite distance)
                        L = normalize(-u_light_dir[i]);
                        L_spec = L;
                    } else if (ltype == 1) {
                        // 1 = Sphere Light (Area Sphere with Karis highlight expansion)
                        float r = max(u_light_size[i].x, 0.001);
                        vec3 to_light = u_light_pos[i] - v_world_pos;
                        float dist = length(to_light);
                        L = to_light / max(dist, 0.0001);

                        vec3 R = reflect(-V, N);
                        vec3 center_to_ray = dot(to_light, R) * R - to_light;
                        vec3 closest_pt = to_light + center_to_ray * clamp(r / max(length(center_to_ray), 0.0001), 0.0, 1.0);
                        L_spec = normalize(closest_pt);

                        float l_area = max(4.0 * PI * r * r, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.25);
                    } else if (ltype == 2) {
                        // 2 = Rect Light (Rectangle area light emitting along -Z / light_dir)
                        vec3 fwd = normalize(u_light_dir[i]);
                        vec3 r_axis = normalize(u_light_right[i]);
                        vec3 u_axis = normalize(u_light_up[i]);
                        float hw = max(u_light_size[i].x * 0.5, 0.001);
                        float hh = max(u_light_size[i].y * 0.5, 0.001);

                        vec3 to_light = u_light_pos[i] - v_world_pos;
                        // Forward hemisphere emission test: points behind rectangle receive NO light!
                        float cos_emit = dot(normalize(-to_light), fwd);
                        if (cos_emit <= 0.0) {
                            continue;
                        }
                        emission_cos = cos_emit;

                        // Diffuse: sample from closest point on rectangle surface
                        float px = clamp(dot(-to_light, r_axis), -hw, hw);
                        float py = clamp(dot(-to_light, u_axis), -hh, hh);
                        vec3 pt_diff = u_light_pos[i] + r_axis * px + u_axis * py;
                        vec3 to_pt_diff = pt_diff - v_world_pos;
                        float dist = length(to_pt_diff);
                        L = to_pt_diff / max(dist, 0.0001);

                        // Specular: reflection ray intersection with rectangle plane, clamped to rect bounds
                        vec3 R = reflect(-V, N);
                        float denom = dot(R, -fwd);
                        vec3 pt_spec = pt_diff;
                        if (abs(denom) > 0.0001) {
                            float t_hit = dot(u_light_pos[i] - v_world_pos, -fwd) / denom;
                            if (t_hit > 0.0) {
                                vec3 hit_p = v_world_pos + R * t_hit;
                                float hx = clamp(dot(hit_p - u_light_pos[i], r_axis), -hw, hw);
                                float hy = clamp(dot(hit_p - u_light_pos[i], u_axis), -hh, hh);
                                pt_spec = u_light_pos[i] + r_axis * hx + u_axis * hy;
                            }
                        }
                        L_spec = normalize(pt_spec - v_world_pos);

                        float l_area = max(u_light_size[i].x * u_light_size[i].y, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else if (ltype == 3) {
                        // 3 = Disk Light (Circular area light in XY emitting along -Z / light_dir)
                        vec3 fwd = normalize(u_light_dir[i]);
                        vec3 r_axis = normalize(u_light_right[i]);
                        vec3 u_axis = normalize(u_light_up[i]);
                        float r = max(u_light_size[i].x, 0.001);

                        vec3 to_light = u_light_pos[i] - v_world_pos;
                        float cos_emit = dot(normalize(-to_light), fwd);
                        if (cos_emit <= 0.0) {
                            continue;
                        }
                        emission_cos = cos_emit;

                        // Diffuse: clamp to circular disk
                        vec2 lp = vec2(dot(-to_light, r_axis), dot(-to_light, u_axis));
                        float lp_len = length(lp);
                        if (lp_len > r) {
                            lp = (lp / lp_len) * r;
                        }
                        vec3 pt_diff = u_light_pos[i] + r_axis * lp.x + u_axis * lp.y;
                        vec3 to_pt_diff = pt_diff - v_world_pos;
                        float dist = length(to_pt_diff);
                        L = to_pt_diff / max(dist, 0.0001);

                        // Specular: reflection ray intersection with disk plane, clamped to radius
                        vec3 R = reflect(-V, N);
                        float denom = dot(R, -fwd);
                        vec3 pt_spec = pt_diff;
                        if (abs(denom) > 0.0001) {
                            float t_hit = dot(u_light_pos[i] - v_world_pos, -fwd) / denom;
                            if (t_hit > 0.0) {
                                vec3 hit_p = v_world_pos + R * t_hit;
                                vec2 hit_lp = vec2(dot(hit_p - u_light_pos[i], r_axis), dot(hit_p - u_light_pos[i], u_axis));
                                float h_len = length(hit_lp);
                                if (h_len > r) {
                                    hit_lp = (hit_lp / h_len) * r;
                                }
                                pt_spec = u_light_pos[i] + r_axis * hit_lp.x + u_axis * hit_lp.y;
                            }
                        }
                        L_spec = normalize(pt_spec - v_world_pos);

                        float l_area = max(PI * u_light_size[i].x * u_light_size[i].x, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else if (ltype == 4) {
                        // 4 = Cylinder Light (Tubular line segment light along local X axis)
                        vec3 axis = normalize(u_light_right[i]);
                        float hlen = max(u_light_size[i].y * 0.5, 0.001);

                        vec3 to_center = v_world_pos - u_light_pos[i];
                        float t_seg = clamp(dot(to_center, axis), -hlen, hlen);
                        vec3 pt_diff = u_light_pos[i] + axis * t_seg;
                        vec3 to_pt = pt_diff - v_world_pos;
                        float dist = length(to_pt);
                        L = to_pt / max(dist, 0.0001);

                        // Specular: closest point on cylinder line segment to reflection ray R
                        vec3 R = reflect(-V, N);
                        vec3 p0 = u_light_pos[i] - axis * hlen;
                        vec3 d_seg = axis * (hlen * 2.0);
                        vec3 w0 = p0 - v_world_pos;
                        float a_dot = dot(d_seg, d_seg);
                        float b_dot = dot(d_seg, R);
                        float c_dot = dot(R, R);
                        float d_val = dot(d_seg, w0);
                        float e_val = dot(R, w0);
                        float denom = a_dot * c_dot - b_dot * b_dot;
                        float s_cyl = 0.5;
                        if (abs(denom) > 0.0001) {
                            s_cyl = clamp((b_dot * e_val - c_dot * d_val) / denom, 0.0, 1.0);
                        }
                        vec3 pt_spec = p0 + d_seg * s_cyl;
                        L_spec = normalize(pt_spec - v_world_pos);

                        float l_area = max(2.0 * PI * max(u_light_size[i].x, 0.001) * max(u_light_size[i].y, 0.01), 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.25);
                    }

                    // UsdLux.ShapingAPI spotlight cone attenuation & focus
                    vec3 focus_tint_mul = vec3(1.0);
                    if (ltype > 0) {
                        vec3 spot_dir = normalize(u_light_dir[i]);
                        vec3 p_to_l = normalize(u_light_pos[i] - v_world_pos);
                        float cos_theta = dot(-p_to_l, spot_dir);
                        if (u_light_cone_angle[i] < 179.9) {
                            float outer_rad = radians(clamp(u_light_cone_angle[i], 0.1, 179.9));
                            float cos_outer = cos(outer_rad);
                            float soft = clamp(u_light_cone_softness[i], 0.0, 1.0);
                            float cos_inner = cos(outer_rad * (1.0 - soft));
                            float spot_atten = smoothstep(cos_outer, max(cos_inner, cos_outer + 0.0001), cos_theta);
                            emission_cos *= spot_atten;
                        }
                        if (u_light_focus[i] > 1e-4) {
                            float fw = pow(max(cos_theta, 0.0), u_light_focus[i]);
                            focus_tint_mul = mix(u_light_focus_tint[i], vec3(1.0), fw);
                        }
                    }

                    vec3 h_sum = V + L_spec;
                    float h_len2 = dot(h_sum, h_sum);
                    vec3 H = (h_len2 > 1e-8) ? (h_sum * inversesqrt(h_len2)) : N;
                    float NdotL = max(dot(N, L), 0.0);
                    float NdotL_spec = max(dot(N, L_spec), 0.0);
                    int sh_slot = u_light_shadow_slot[i];
                    float sh_raw = (sh_slot >= 0 && sh_slot < 4 && u_enable_shadows == 1 && u_light_has_shadow[sh_slot] == 1) ? sample_shadow(sh_slot, v_world_pos, N_geom, L, NdotL) : 1.0;
                    vec3 sh_col = (sh_slot >= 0 && sh_slot < 4 && u_enable_shadows == 1 && u_light_has_shadow[sh_slot] == 1)
                        ? mix(u_light_shadow_color[i], vec3(1.0), sh_raw)
                        : vec3(1.0);
                    if (sh_slot >= 0 && sh_slot < 4 && u_enable_shadows == 1 && u_light_has_shadow[sh_slot] == 1 && u_light_is_dome_virtual[sh_slot] == 1) {
                        dome_shadow_vis = min(dome_shadow_vis, sh_raw);
                        has_dome_shadow = 1;
                        if (has_dome_dir == 0) {
                            dome_L = L;
                            has_dome_dir = 1;
                        }
                    }
                    if (NdotL > 0.0 || NdotL_spec > 0.0) {
                        float term_fade = smoothstep(0.0, 0.22, NdotL);
                        float NDF = DistributionGGX(N, H, roughness);
                        float G = GeometrySmith(N, V, L_spec, roughness);
                        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                        vec3 numerator = NDF * G * F;
                        float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL_spec + 0.0001;
                        vec3 specular = numerator / denominator;
                        vec3 kS = F;
                        vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
                        float d_mult = max(u_light_diffuse[i], 0.0);
                        float s_mult = max(u_light_specular[i], 0.0);
                        vec3 diff_term = (u_enable_diffuse == 1) ? (kD * albedo / PI * NdotL * d_mult) : vec3(0.0);
                        vec3 spec_term = (u_enable_specular == 1) ? (specular * NdotL_spec * s_mult) : vec3(0.0);
                        vec3 sh = sh_col * term_fade;
                        float virt_scale = (sh_slot >= 0 && sh_slot < 4 && u_light_is_dome_virtual[sh_slot] == 1) ? 0.55 : 1.0;
                        vec3 flux = u_light_color[i] * focus_tint_mul * (u_light_intensity[i] * PI * virt_scale * atten * emission_cos) * sh;
                        Lo += (diff_term + spec_term) * flux;
                    }
                }
            }

            // Ambient / Dome Light IBL (Image-Based Lighting)
            if (u_has_dome_light != 0 && u_dome_intensity > 0.00001) {
                vec3 ambient_tint = u_dome_color * u_dome_intensity;
                if (u_has_dome_map == 1) {
                    // 1. Diffuse irradiance: Houdini Karma DomeLight convention + texture:format
                    vec3 rot_N = normalize(u_dome_rot_mat * N);
                    vec2 uv_N = dome_dir_to_uv_pbr(rot_N, u_dome_format);
                    vec3 dome_diff = convert_dome_color(textureLod(u_dome_map, uv_N, 9.5).rgb);

                    // 2. Specular reflection: mip level dynamically driven by roughness
                    vec3 R = reflect(-V, N);
                    vec3 rot_R = normalize(u_dome_rot_mat * R);
                    vec2 uv_R = dome_dir_to_uv_pbr(rot_R, u_dome_format);
                    float max_lod = 9.0;
                    float spec_lod = roughness * (1.7 - 0.7 * roughness) * max_lod;

                    // Multi-tap specular IBL sampling for true GGX-like roughness blur
                    vec3 dome_spec = vec3(0.0);
                    if (roughness > 0.06) {
                        float blur_rad = roughness * 0.025;
                        vec2 off1 = vec2(blur_rad, blur_rad * 0.5);
                        vec2 off2 = vec2(-blur_rad, blur_rad * 0.5);
                        vec2 off3 = vec2(0.0, -blur_rad);
                        dome_spec += 0.40 * convert_dome_color(textureLod(u_dome_map, uv_R, spec_lod).rgb);
                        dome_spec += 0.20 * convert_dome_color(textureLod(u_dome_map, uv_R + off1, spec_lod).rgb);
                        dome_spec += 0.20 * convert_dome_color(textureLod(u_dome_map, uv_R + off2, spec_lod).rgb);
                        dome_spec += 0.20 * convert_dome_color(textureLod(u_dome_map, uv_R + off3, spec_lod).rgb);
                    } else {
                        dome_spec = convert_dome_color(textureLod(u_dome_map, uv_R, spec_lod).rgb);
                    }

                    // Physical split-sum BRDF approximation & roughness-dependent Fresnel
                    vec3 F_ibl = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
                    vec2 envBRDF = EnvBRDFApprox(roughness, max(dot(N, V), 0.0));
                    float ibl_occ = (u_enable_shadows == 1 && has_dome_shadow == 1) ? mix(0.58, 1.0, dome_shadow_vis) : 1.0;
                    vec3 dome_spec_eff = dome_spec;
                    if (u_enable_shadows == 1 && has_dome_shadow == 1 && dome_shadow_vis < 0.999) {
                        // Compress extreme HDR sun peaks in shadowed regions so occluded sun does not leak through walls/roofs
                        float max_c = max(max(dome_spec.r, dome_spec.g), dome_spec.b);
                        vec3 dome_spec_clamped = dome_spec / (1.0 + max_c * 0.85);
                        float spec_sun_align = (has_dome_dir == 1) ? smoothstep(0.15, 0.85, max(dot(R, dome_L), 0.0)) : 0.0;
                        float dir_atten = 1.0 - 0.80 * spec_sun_align;
                        vec3 dome_spec_shadowed = dome_spec_clamped * dir_atten * 0.55;
                        dome_spec_eff = mix(dome_spec_shadowed, dome_spec, dome_shadow_vis);
                    }
                    vec3 specularIBL = (u_enable_specular == 1) ? (dome_spec_eff * (F_ibl * envBRDF.x + envBRDF.y) * 0.45) : vec3(0.0);
                    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                    vec3 diffuseIBL = (u_enable_diffuse == 1) ? (kD_ibl * dome_diff * albedo * (u_dome_ibl_scale * 0.40) * ibl_occ) : vec3(0.0);

                    Lo += ambient_tint * (diffuseIBL + specularIBL);
                } else if (u_enable_diffuse == 1) {
                    vec3 ambient = ambient_tint * (vec3(0.55) + vec3(0.25) * max(N.y, 0.0)) * albedo;
                    Lo += ambient;
                }
            } else if (u_enable_diffuse == 1) {
                Lo += albedo * 0.015;
            }
        }

        vec3 color = Lo;
        float trans_eff = clamp(u_transmission * (1.0 - metallic), 0.0, 1.0);
        if (u_subsurface > 0.01 && u_enable_diffuse == 1) {
            float rim_sss = 0.35 + 0.65 * pow(1.0 - max(dot(N, V), 0.0), 1.5);
            color += u_subsurface_color * (0.18 * clamp(u_subsurface, 0.0, 1.0) * rim_sss);
        }
        float out_alpha = clamp(op_mask, 0.0, 1.0);
        if (trans_eff > 0.01 && u_alpha_cutout == 0) {
            float F_glass = clamp(f0_diel + (1.0 - f0_diel) * pow(1.0 - max(dot(N, V), 0.0), 5.0), 0.0, 1.0);
            float glass_alpha = mix(0.12, 0.42, F_glass);
            vec3 sheen = max(u_transmission_color, vec3(0.25)) * (F_glass * 0.24 * trans_eff);
            color = mix(color, color * max(u_transmission_color, vec3(0.12)) + u_transmission_color * 0.04, trans_eff * 0.50) + sheen;
            out_alpha = clamp(out_alpha * mix(1.0, glass_alpha, trans_eff), 0.04, 1.0);
        }

        // Viewport Display Transform & Tonemapping
        color *= exp2(u_exposure);
        if (u_ocio_enabled == 0 || u_view_mode == 2) {
            // Raw linear un-transformed
            frag_color = vec4(clamp(color, 0.0, 1.0), out_alpha);
            return;
        }

        if (u_has_ocio_lut == 1) {
            color = apply_ocio_lut(color);
        } else if (u_view_mode == 0) {
            // ACES SDR fallback (single Linear Rec.709 -> AP1 + Hill RRT/ODT + EOTF)
            vec3 sdr_srgb = ACEScg_to_sRGB(color);
            if (u_display_mode == 1) {
                vec3 lin_sdr = pow(max(sdr_srgb, vec3(0.0)), vec3(2.2));
                color = linear_to_srgb(M_Rec709_to_P3 * lin_sdr);
            } else if (u_display_mode == 2) {
                vec3 lin_sdr = pow(max(sdr_srgb, vec3(0.0)), vec3(2.2));
                color = linear_to_rec1886(lin_sdr);
            } else {
                color = sdr_srgb;
            }
        } else if (u_view_mode == 1) {
            color = apply_display_eotf(color);
        } else {
            color = clamp(color, 0.0, 1.0);
        }

        if (!(color.r >= 0.0 && color.g >= 0.0 && color.b >= 0.0)) {
            color = vec3(0.0);
        }
        frag_color = vec4(clamp(color, 0.0, 1.0), out_alpha);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.attrib_pos = -1
        self.attrib_norm = -1
        self.attrib_uv = -1
        self.attrib_tangent = -1
        self.attrib_color = -1
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_norm_mat = -1
        self.loc_use_instancing = -1
        self.loc_eye_pos = -1
        self.loc_base_color = -1
        self.loc_roughness = -1
        self.loc_metallic = -1
        self.loc_opacity = -1
        self.loc_transmission = -1
        self.loc_transmission_color = -1
        self.loc_ior = -1
        self.loc_subsurface = -1
        self.loc_subsurface_color = -1
        self.loc_has_diffuse = -1
        self.loc_diffuse_is_srgb = -1
        self.loc_has_normal = -1
        self.loc_has_roughness = -1
        self.loc_has_metallic = -1
        self.loc_has_opacity = -1
        self.loc_normal_scale = -1
        self.loc_base_remap = -1
        self.loc_base_gamma = -1
        self.loc_rough_remap = -1
        self.loc_rough_gamma = -1
        self.loc_rough_gamma_encode = -1

        # Lighting & Color uniform locations
        self.loc_lighting_mode = -1
        self.loc_color_mode = -1
        self.loc_display_mode = -1
        self.loc_view_mode = -1
        self.loc_ocio_enabled = -1
        self.loc_ocio_lut3d = -1
        self.loc_has_ocio_lut = -1
        self.loc_exposure = -1
        self.loc_diffuse_colorspace = -1
        self.loc_alpha_cutout = -1
        self.loc_has_authored_lights = -1
        self.loc_has_dome_light = -1
        self.loc_num_lights = -1
        self.loc_dome_color = -1
        self.loc_dome_intensity = -1
        self.loc_dome_rot_mat = -1
        self.loc_has_dome_map = -1
        self.loc_dome_map = -1
        self.loc_dome_format = -1
        self.loc_dome_colorspace = -1
        self.loc_dome_ibl_scale = -1
        self.loc_light_is_dome_virtual = []
        self.loc_shadow_world_texel = []
        self.loc_shadow_pcf_radius = -1
        self.loc_shadow_normal_bias = -1
        self.loc_shadow_atlas_size = -1
        self.loc_shadow_mode = -1
        self.loc_shadow_pcss_params = []
        self.loc_light_types = []
        self.loc_light_pos = []
        self.loc_light_dir = []
        self.loc_light_right = []
        self.loc_light_up = []
        self.loc_light_size = []
        self.loc_light_color = []
        self.loc_light_intensity = []
        self.loc_light_cone_angle = []
        self.loc_light_cone_softness = []
        self.loc_light_diffuse = []
        self.loc_light_specular = []
        self.loc_light_shadow_color = []
        self.loc_light_focus = []
        self.loc_light_focus_tint = []
        self.loc_light_shadow_slot = []

    def init_gl(self):
        if self.program is not None:
            return
        vs = None
        fs = None
        prog = None
        linked = False
        try:
            vs = GL.glCreateShader(GL.GL_VERTEX_SHADER)
            GL.glShaderSource(vs, self.VS_CODE)
            GL.glCompileShader(vs)
            if not GL.glGetShaderiv(vs, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(vs)
                print(f"[PBRShader VS Error]: {log}")
                return

            fs = GL.glCreateShader(GL.GL_FRAGMENT_SHADER)
            GL.glShaderSource(fs, self.FS_CODE)
            GL.glCompileShader(fs)
            if not GL.glGetShaderiv(fs, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(fs)
                print(f"[PBRShader FS Error]: {log}")
                return

            prog = GL.glCreateProgram()
            GL.glAttachShader(prog, vs)
            GL.glAttachShader(prog, fs)
            GL.glBindAttribLocation(prog, 0, "in_position")
            GL.glBindAttribLocation(prog, 1, "in_normal")
            GL.glBindAttribLocation(prog, 2, "in_uv")
            GL.glBindAttribLocation(prog, 3, "in_tangent")
            GL.glBindAttribLocation(prog, 4, "in_color")
            GL.glBindAttribLocation(prog, 5, "in_inst_col0")
            GL.glBindAttribLocation(prog, 6, "in_inst_col1")
            GL.glBindAttribLocation(prog, 7, "in_inst_col2")
            GL.glBindAttribLocation(prog, 8, "in_inst_col3")
            GL.glLinkProgram(prog)
            if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
                log = GL.glGetProgramInfoLog(prog)
                print(f"[PBRShader Link Error]: {log}")
                return

            linked = True
            self.program = prog
            self.is_valid = True

            # Query locations
            self.attrib_pos = GL.glGetAttribLocation(prog, "in_position")
            self.attrib_norm = GL.glGetAttribLocation(prog, "in_normal")
            self.attrib_uv = GL.glGetAttribLocation(prog, "in_uv")
            self.attrib_tangent = GL.glGetAttribLocation(prog, "in_tangent")
            self.attrib_color = GL.glGetAttribLocation(prog, "in_color")

            self.loc_model = GL.glGetUniformLocation(prog, "u_model")
            self.loc_view = GL.glGetUniformLocation(prog, "u_view")
            self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
            self.loc_norm_mat = GL.glGetUniformLocation(prog, "u_normal_mat")
            self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
            self.loc_eye_pos = GL.glGetUniformLocation(prog, "u_eye_pos")
            self.loc_base_color = GL.glGetUniformLocation(prog, "u_base_color")
            self.loc_roughness = GL.glGetUniformLocation(prog, "u_roughness")
            self.loc_metallic = GL.glGetUniformLocation(prog, "u_metallic")
            self.loc_opacity = GL.glGetUniformLocation(prog, "u_opacity")
            self.loc_transmission = GL.glGetUniformLocation(prog, "u_transmission")
            self.loc_transmission_color = GL.glGetUniformLocation(prog, "u_transmission_color")
            self.loc_ior = GL.glGetUniformLocation(prog, "u_ior")
            self.loc_subsurface = GL.glGetUniformLocation(prog, "u_subsurface")
            self.loc_subsurface_color = GL.glGetUniformLocation(prog, "u_subsurface_color")

            self.loc_has_diffuse = GL.glGetUniformLocation(prog, "u_has_diffuse_map")
            self.loc_diffuse_is_srgb = GL.glGetUniformLocation(prog, "u_diffuse_is_srgb")
            self.loc_diffuse_colorspace = GL.glGetUniformLocation(prog, "u_diffuse_colorspace")
            self.loc_alpha_cutout = GL.glGetUniformLocation(prog, "u_alpha_cutout")
            self.loc_has_normal = GL.glGetUniformLocation(prog, "u_has_normal_map")
            self.loc_has_roughness = GL.glGetUniformLocation(prog, "u_has_roughness_map")
            self.loc_has_metallic = GL.glGetUniformLocation(prog, "u_has_metallic_map")
            self.loc_has_opacity = GL.glGetUniformLocation(prog, "u_has_opacity_map")
            self.loc_normal_scale = GL.glGetUniformLocation(prog, "u_normal_scale")
            self.loc_base_remap = GL.glGetUniformLocation(prog, "u_base_remap")
            self.loc_base_gamma = GL.glGetUniformLocation(prog, "u_base_gamma")
            self.loc_rough_remap = GL.glGetUniformLocation(prog, "u_rough_remap")
            self.loc_rough_gamma = GL.glGetUniformLocation(prog, "u_rough_gamma")
            self.loc_rough_gamma_encode = GL.glGetUniformLocation(prog, "u_rough_gamma_encode")
            self.loc_rough_is_srgb = GL.glGetUniformLocation(prog, "u_rough_is_srgb")

            self.loc_lighting_mode = GL.glGetUniformLocation(prog, "u_lighting_mode")
            self.loc_color_mode = GL.glGetUniformLocation(prog, "u_color_mode")
            self.loc_display_mode = GL.glGetUniformLocation(prog, "u_display_mode")
            self.loc_view_mode = GL.glGetUniformLocation(prog, "u_view_mode")
            self.loc_ocio_enabled = GL.glGetUniformLocation(prog, "u_ocio_enabled")
            self.loc_ocio_lut3d = GL.glGetUniformLocation(prog, "u_ocio_lut3d")
            self.loc_has_ocio_lut = GL.glGetUniformLocation(prog, "u_has_ocio_lut")
            self.loc_exposure = GL.glGetUniformLocation(prog, "u_exposure")
            self.loc_has_authored_lights = GL.glGetUniformLocation(prog, "u_has_authored_lights")
            self.loc_has_dome_light = GL.glGetUniformLocation(prog, "u_has_dome_light")
            self.loc_num_lights = GL.glGetUniformLocation(prog, "u_num_lights")
            self.loc_dome_color = GL.glGetUniformLocation(prog, "u_dome_color")
            self.loc_dome_intensity = GL.glGetUniformLocation(prog, "u_dome_intensity")
            self.loc_dome_rot_mat = GL.glGetUniformLocation(prog, "u_dome_rot_mat")
            self.loc_has_dome_map = GL.glGetUniformLocation(prog, "u_has_dome_map")
            self.loc_dome_map = GL.glGetUniformLocation(prog, "u_dome_map")
            self.loc_dome_format = GL.glGetUniformLocation(prog, "u_dome_format")
            self.loc_dome_colorspace = GL.glGetUniformLocation(prog, "u_dome_colorspace")
            self.loc_dome_ibl_scale = GL.glGetUniformLocation(prog, "u_dome_ibl_scale")

            self.loc_light_types = [GL.glGetUniformLocation(prog, f"u_light_types[{i}]") for i in range(16)]
            self.loc_light_pos = [GL.glGetUniformLocation(prog, f"u_light_pos[{i}]") for i in range(16)]
            self.loc_light_dir = [GL.glGetUniformLocation(prog, f"u_light_dir[{i}]") for i in range(16)]
            self.loc_light_right = [GL.glGetUniformLocation(prog, f"u_light_right[{i}]") for i in range(16)]
            self.loc_light_up = [GL.glGetUniformLocation(prog, f"u_light_up[{i}]") for i in range(16)]
            self.loc_light_size = [GL.glGetUniformLocation(prog, f"u_light_size[{i}]") for i in range(16)]
            self.loc_light_color = [GL.glGetUniformLocation(prog, f"u_light_color[{i}]") for i in range(16)]
            self.loc_light_intensity = [GL.glGetUniformLocation(prog, f"u_light_intensity[{i}]") for i in range(16)]
            self.loc_light_cone_angle = [GL.glGetUniformLocation(prog, f"u_light_cone_angle[{i}]") for i in range(16)]
            self.loc_light_cone_softness = [GL.glGetUniformLocation(prog, f"u_light_cone_softness[{i}]") for i in range(16)]
            self.loc_light_diffuse = [GL.glGetUniformLocation(prog, f"u_light_diffuse[{i}]") for i in range(16)]
            self.loc_light_specular = [GL.glGetUniformLocation(prog, f"u_light_specular[{i}]") for i in range(16)]
            self.loc_light_shadow_color = [GL.glGetUniformLocation(prog, f"u_light_shadow_color[{i}]") for i in range(16)]
            self.loc_light_focus = [GL.glGetUniformLocation(prog, f"u_light_focus[{i}]") for i in range(16)]
            self.loc_light_focus_tint = [GL.glGetUniformLocation(prog, f"u_light_focus_tint[{i}]") for i in range(16)]
            self.loc_light_shadow_slot = [GL.glGetUniformLocation(prog, f"u_light_shadow_slot[{i}]") for i in range(16)]
            self.loc_enable_diffuse = GL.glGetUniformLocation(prog, "u_enable_diffuse")
            self.loc_enable_specular = GL.glGetUniformLocation(prog, "u_enable_specular")
            self.loc_enable_shadows = GL.glGetUniformLocation(prog, "u_enable_shadows")
            self.loc_light_vp = [GL.glGetUniformLocation(prog, f"u_light_vp[{i}]") for i in range(4)]
            self.loc_light_has_shadow = [GL.glGetUniformLocation(prog, f"u_light_has_shadow[{i}]") for i in range(4)]
            self.loc_light_is_dome_virtual = [GL.glGetUniformLocation(prog, f"u_light_is_dome_virtual[{i}]") for i in range(4)]
            self.loc_shadow_world_texel = [GL.glGetUniformLocation(prog, f"u_shadow_world_texel[{i}]") for i in range(4)]
            self.loc_shadow_tile_offsets = [GL.glGetUniformLocation(prog, f"u_shadow_tile_offsets[{i}]") for i in range(4)]
            self.loc_shadow_pcf_radius = GL.glGetUniformLocation(prog, "u_shadow_pcf_radius")
            self.loc_shadow_normal_bias = GL.glGetUniformLocation(prog, "u_shadow_normal_bias")
            self.loc_shadow_atlas_size = GL.glGetUniformLocation(prog, "u_shadow_atlas_size")
            self.loc_shadow_mode = GL.glGetUniformLocation(prog, "u_shadow_mode")
            self.loc_shadow_pcss_params = [GL.glGetUniformLocation(prog, f"u_shadow_pcss_params[{i}]") for i in range(4)]

            GL.glUseProgram(prog)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_diffuse_map"), 0)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_normal_map"), 1)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_roughness_map"), 2)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_metallic_map"), 3)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_dome_map"), 4)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_shadow_atlas"), 5)
            op_map_loc = GL.glGetUniformLocation(prog, "u_opacity_map")
            if op_map_loc != -1:
                GL.glUniform1i(op_map_loc, 7)
            GL.glUniform1f(self.loc_normal_scale, 1.0)
            GL.glUniform4f(self.loc_base_remap, 0.0, 1.0, 0.0, 1.0)
            GL.glUniform1f(self.loc_base_gamma, 1.0)
            GL.glUniform4f(self.loc_rough_remap, 0.0, 1.0, 0.0, 1.0)
            if self.loc_rough_gamma != -1:
                GL.glUniform1f(self.loc_rough_gamma, 1.0)
            GL.glUniform1i(self.loc_rough_gamma_encode, 0)
            GL.glUseProgram(0)

        except Exception as e:
            print(f"[PBRShader Exception]: {e}")
        finally:
            for sh in (vs, fs):
                if sh:
                    try:
                        GL.glDeleteShader(int(sh))
                    except Exception:
                        pass
            if not linked:
                if prog:
                    try:
                        GL.glDeleteProgram(int(prog))
                    except Exception:
                        pass
                self.is_valid = False
