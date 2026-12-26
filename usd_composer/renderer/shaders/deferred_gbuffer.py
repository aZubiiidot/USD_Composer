"""OpenGL 4.5 Core Slim G-Buffer, Sky MRT, and Forward HDR Translucent shaders."""

from __future__ import annotations

from typing import Optional
from OpenGL import GL

from usd_composer.renderer.math_culling import GLShaderProgramMixin, _compile_shader_program
from usd_composer.renderer.shaders.common_glsl import (
    GLSL_COLOR_MATRICES,
    GLSL_DIELECTRIC_AND_SSS_HELPERS,
    GLSL_DISPLAY_TRANSFORMS,
    GLSL_MATERIAL_LIGHT_STRUCTS,
    GLSL_OCTAHEDRAL,
    GLSL_PROCEDURAL_3D,
    GLSL_SAFE_MATH,
    GLSL_SH_EVAL,
    build_udim_glsl_helpers,
)


def _build_gbuffer_fs(cutout_pass: bool) -> str:
    udim_glsl = build_udim_glsl_helpers(2)
    cutout_block = (
        """
        if (op_mask < 0.55) {
            discard;
        }
        if (has_diff && mat.tex1.x < 0 && mat.udim1.x < 0 && diff_tex_sample.a < 0.50) {
            discard;
        }
        """
        if cutout_pass
        else ""
    )
    return (
        """
    #version 450 core
    centroid in vec3 v_world_pos;
    centroid in vec3 v_world_normal;
    centroid in vec2 v_uv;
    in vec3 v_color;
    centroid in mat3 v_tbn;
    in vec4 v_cur_clip_unj;
    in vec4 v_prev_clip_unj;
    flat in uint v_mat_id;

    layout(location = 0) out vec4 out_rt0;           // albedo.rgb, metallic
    layout(location = 1) out vec4 out_rt1;           // oct_encode(view_N).xy, roughness, ao_material
    layout(location = 2) out vec4 out_rt2;           // coat_weight, coat_roughness, subsurface, specular_weight
    layout(location = 3) out uvec2 out_rt3_id;       // material_id, pick_id
    layout(location = 4) out vec2 out_rt4_vel;       // unjittered UV velocity (cur - prev)
    layout(location = 5) out vec4 out_rt5_spec_em;   // emissive (or unlit output)
"""
        + GLSL_COLOR_MATRICES
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + GLSL_PROCEDURAL_3D
        + udim_glsl
        + """
    layout(std430, binding = 0) readonly buffer MaterialSSBO {
        GPUMaterial u_materials[];
    };

    uniform sampler2DArray u_tex_array;
    uniform int u_has_tex_array;
    uniform sampler2DArray u_norm_array;
    uniform int u_has_norm_array;
    uniform sampler2DArray u_scalar_array;
    uniform int u_has_scalar_array;
    uniform int u_show_textures;
    uniform mat4 u_view;
    uniform vec3 u_eye_pos;
    uniform int u_lighting_mode; // 0=Scene, 1=Headlight, 2=Unlit
    uniform uint u_pick_id;

    float srgb_to_lin_scalar(float c) {
        if (c <= 0.04045) return c / 12.92;
        return pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    }

    vec3 srgb_to_lin_vec3(vec3 c) {
        return vec3(
            srgb_to_lin_scalar(c.r),
            srgb_to_lin_scalar(c.g),
            srgb_to_lin_scalar(c.b)
        );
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

    void main() {
        GPUMaterial mat = u_materials[v_mat_id];
        int flags = mat.tex1.z;
        int cs_idx = mat.tex1.w;
        bool is_srgb_diff = ((flags & 8) != 0);
        bool rough_gamma_enc = ((flags & 16) != 0);
        bool rough_is_srgb = ((flags & 32) != 0);
        bool is_double_sided = ((flags & 2) != 0);
        bool flip_tan_v = ((flags & 64) != 0);
        bool flip_tan_u = ((flags & 128) != 0);
        bool rough_is_scalar = ((flags & 512) != 0);
        bool metal_is_scalar = ((flags & 1024) != 0);
        bool op_is_scalar = ((flags & 2048) != 0);
        bool norm_is_bc5 = ((flags & 4096) != 0);
        int orm_mask = mat.udim1.z;
        int r_swiz = (orm_mask >> 2) & 7;
        int m_swiz = (orm_mask >> 5) & 7;
        int op_swiz = (orm_mask >> 8) & 7;
        int d_swiz = (orm_mask >> 11) & 7;
        int p3d_swiz = (mat.proc3d_cfg.z >> 3) & 7;

        vec2 mat_uv = apply_mdl_uv_xform(v_uv, mat.uv_xform0, mat.uv_xform1);
        vec2 uv_ddx = dFdx(mat_uv);
        vec2 uv_ddy = dFdy(mat_uv);

        bool can_tex = (u_show_textures == 1 && (u_has_tex_array == 1 || u_has_norm_array == 1 || u_has_scalar_array == 1));
        vec3 N_geom_orig = safe_normalize(v_world_normal, vec3(0.0, 1.0, 0.0));
        int p3d_mode = mat.proc3d_cfg.x;
        int p3d_mask = mat.proc3d_cfg.y;
        vec3 p3d_val = (p3d_mode > 0)
            ? eval_mtlx_proc3d(mat, v_world_pos, N_geom_orig, mat_uv, u_tex_array, u_has_tex_array)
            : vec3(1.0);

        bool has_diff = (u_show_textures == 1 && u_has_tex_array == 1) && (mat.tex0.x >= 0 || mat.udim0.x >= 0);
        vec4 diff_tex_sample = vec4(1.0);
        if (has_diff && ((p3d_mask & 1) == 0)) {
            diff_tex_sample = sample_udim_tex(u_tex_array, mat.tex0.x, mat.udim0.x, mat_uv, uv_ddx, uv_ddy, 0.0);
            if (d_swiz > 0) {
                diff_tex_sample.rgb = vec3(extract_swizzle_chan(diff_tex_sample, d_swiz, 0));
            }
        }

        float op_mask = clamp(mat.metal_ior_spec_op.w, 0.0, 1.0);
        if (p3d_mode > 0 && ((p3d_mask & 16) != 0)) {
            op_mask *= clamp(extract_swizzle_chan(vec4(p3d_val, 1.0), p3d_swiz, 0), 0.0, 1.0);
        } else if (can_tex && (mat.tex1.x >= 0 || mat.udim1.x >= 0)) {
            if (op_is_scalar && u_has_scalar_array == 1) {
                op_mask *= extract_swizzle_chan(sample_udim_tex(u_scalar_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.75), op_swiz, 0);
            } else if (u_has_tex_array == 1) {
                op_mask *= extract_swizzle_chan(sample_udim_tex(u_tex_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.75), op_swiz, 0);
            }
        }
"""
        + cutout_block
        + """
        vec3 albedo = mat.base_rough.rgb * v_color;
        if (p3d_mode > 0 && ((p3d_mask & 1) != 0)) {
            vec3 p3d_rgb = (d_swiz > 0)
                ? vec3(extract_swizzle_chan(vec4(p3d_val, 1.0), d_swiz, 0))
                : p3d_val;
            vec3 p3d_lin = (p3d_mode == 6) ? srgb_to_lin_vec3(max(p3d_rgb, vec3(0.0))) : max(p3d_rgb, vec3(0.0));
            albedo = p3d_lin * v_color;
        } else if (has_diff) {
            vec3 lin_tex = diff_tex_sample.rgb;
            if (cs_idx == 0) {
                lin_tex = srgb_to_lin_vec3(max(diff_tex_sample.rgb, vec3(0.0)));
            } else if (cs_idx == 2) {
                lin_tex = max(M_ACEScg_to_Rec709 * diff_tex_sample.rgb, vec3(0.0));
            } else if (cs_idx == 3) {
                lin_tex = max(M_ACES2065_to_Rec709 * diff_tex_sample.rgb, vec3(0.0));
            }
            float b_gamma = mat.em_col_bgamma.w;
            if (abs(b_gamma - 1.0) > 1e-3 && b_gamma > 0.01) {
                lin_tex = pow(max(lin_tex, vec3(0.0)), vec3(b_gamma));
            }
            lin_tex = apply_remap_vec3(lin_tex, mat.base_remap);
            albedo *= lin_tex;
        }
        albedo = clamp(albedo, vec3(0.0), vec3(1.0));

        float roughness = mat.base_rough.w;
        if (p3d_mode > 0 && ((p3d_mask & 2) != 0)) {
            roughness = extract_swizzle_chan(vec4(p3d_val, 1.0), p3d_swiz, 0);
        } else if (can_tex && (mat.tex0.z >= 0 || mat.udim0.z >= 0) && ((rough_is_scalar && u_has_scalar_array == 1) || (!rough_is_scalar && u_has_tex_array == 1))) {
            vec4 r_samp = rough_is_scalar
                ? sample_udim_tex(u_scalar_array, mat.tex0.z, mat.udim0.z, mat_uv, uv_ddx, uv_ddy, 0.0)
                : sample_udim_tex(u_tex_array, mat.tex0.z, mat.udim0.z, mat_uv, uv_ddx, uv_ddy, 0.0);
            float r_raw = extract_swizzle_chan(r_samp, r_swiz, ((orm_mask & 1) != 0) ? 1 : 0);
            float r_in = rough_is_srgb ? srgb_to_lin_scalar(r_raw) : r_raw;
            float r_gamma = mat.rgamma_td_sradxy.x;
            if (abs(r_gamma - 1.0) > 1e-3 && r_gamma > 0.01) {
                r_in = pow(max(r_in, 0.0), r_gamma);
            }
            float r_remapped = apply_remap_float(r_in, mat.rough_remap);
            roughness = rough_gamma_enc ? lin_to_srgb_scalar(r_remapped) : r_remapped;
        }
        roughness = clamp(roughness, 0.04, 1.0);

        float metallic = mat.metal_ior_spec_op.x;
        if (p3d_mode > 0 && ((p3d_mask & 4) != 0)) {
            metallic = extract_swizzle_chan(vec4(p3d_val, 1.0), p3d_swiz, 0);
        } else if (can_tex && (mat.tex0.w >= 0 || mat.udim0.w >= 0) && ((metal_is_scalar && u_has_scalar_array == 1) || (!metal_is_scalar && u_has_tex_array == 1))) {
            vec4 m_samp = metal_is_scalar
                ? sample_udim_tex(u_scalar_array, mat.tex0.w, mat.udim0.w, mat_uv, uv_ddx, uv_ddy, 0.0)
                : sample_udim_tex(u_tex_array, mat.tex0.w, mat.udim0.w, mat_uv, uv_ddx, uv_ddy, 0.0);
            metallic *= extract_swizzle_chan(m_samp, m_swiz, ((orm_mask & 2) != 0) ? 2 : 0);
        }
        metallic = clamp(metallic, 0.0, 1.0);

        vec3 V = safe_normalize(u_eye_pos - v_world_pos, vec3(0.0, 0.0, 1.0));
        float face_sign = is_double_sided
            ? ((dot(N_geom_orig, V) < 0.0) ? -1.0 : 1.0)
            : ((dot(N_geom_orig, V) < -0.45) ? -1.0 : 1.0);
        vec3 N_geom = N_geom_orig * face_sign;
        vec3 N = N_geom;
        if (p3d_mode > 0 && ((p3d_mask & 8) != 0)) {
            // True 3D screen-space procedural bump (zero UV seams)
            float h_val = extract_swizzle_chan(vec4(p3d_val, 1.0), p3d_swiz, 0) * mat.proc3d_range.w;
            vec3 dpdx = dFdx(v_world_pos);
            vec3 dpdy = dFdy(v_world_pos);
            vec3 r1 = cross(dpdy, N_geom);
            vec3 r2 = cross(N_geom, dpdx);
            float det = dot(dpdx, r1);
            if (abs(det) > 1e-8) {
                vec3 surf_grad = sign(det) * (dFdx(h_val) * r1 + dFdy(h_val) * r2);
                N = safe_normalize(abs(det) * N_geom - surf_grad, N_geom);
            }
        } else if (can_tex && (mat.tex0.y >= 0 || mat.udim0.y >= 0) && ((norm_is_bc5 && u_has_norm_array == 1) || (!norm_is_bc5 && u_has_tex_array == 1))) {
            vec3 n_samp = norm_is_bc5
                ? sample_udim_tex(u_norm_array, mat.tex0.y, mat.udim0.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb
                : sample_udim_tex(u_tex_array, mat.tex0.y, mat.udim0.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb;
            vec3 n_tex;
            if (norm_is_bc5) {
                n_tex.xy = n_samp.xy * 2.0 - 1.0;
                n_tex.z = sqrt(max(1e-6, 1.0 - dot(n_tex.xy, n_tex.xy)));
            } else {
                n_tex = n_samp * 2.0 - 1.0;
            }
            if (flip_tan_u) n_tex.x = -n_tex.x;
            if (flip_tan_v) n_tex.y = -n_tex.y;
            n_tex.xy *= mat.spec_col_nscale.w;
            if (dot(n_tex, n_tex) > 1e-8) {
                n_tex = normalize(n_tex);
                vec3 n_mapped = v_tbn[0] * n_tex.x + v_tbn[1] * n_tex.y + (v_tbn[2] * face_sign) * n_tex.z;
                if (dot(n_mapped, n_mapped) > 1e-8) {
                    N = normalize(n_mapped);
                }
            }
        }
        float ndotg_raw = dot(N, N_geom);
        if (ndotg_raw < 0.08) {
            N = normalize(N + N_geom * (0.08 - ndotg_raw));
        }
        float ndotv_raw = dot(N, V);
        if (ndotv_raw < 0.08) {
            N = normalize(N + V * (0.08 - ndotv_raw));
        }

        vec3 view_N = safe_normalize(mat3(u_view) * N, vec3(0.0, 0.0, 1.0));

        vec2 cur_uv = (v_cur_clip_unj.xy / max(abs(v_cur_clip_unj.w), 1e-5)) * 0.5 + 0.5;
        vec2 prev_uv = (v_prev_clip_unj.xy / max(abs(v_prev_clip_unj.w), 1e-5)) * 0.5 + 0.5;
        vec2 vel = cur_uv - prev_uv;

        vec3 emissive = mat.em_col_bgamma.rgb * mat.trans_col_em_w.w;
        if (p3d_mode > 0 && ((p3d_mask & 32) != 0)) {
            emissive = max(p3d_val, vec3(0.0)) * max(mat.trans_col_em_w.w, 1.0);
        } else if (can_tex && (mat.tex1.y >= 0 || mat.udim1.y >= 0)) {
            vec3 em_raw = max(sample_udim_tex(u_tex_array, mat.tex1.y, mat.udim1.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb, vec3(0.0));
            emissive *= srgb_to_lin_vec3(em_raw);
        }
        if (u_lighting_mode == 2) {
            emissive = albedo * 1.8;
            albedo = vec3(0.0);
        }

        out_rt0 = vec4(albedo, metallic);
        out_rt1 = vec4(oct_encode(view_N), roughness, 1.0);
        out_rt2 = vec4(
            clamp(mat.coat_col_w.w, 0.0, 1.0),
            clamp(mat.coat_r_ior_sss_a.x, 0.04, 1.0),
            clamp(mat.coat_r_ior_sss_a.z, 0.0, 1.0),
            max(mat.metal_ior_spec_op.z, 0.0)
        );
        out_rt3_id = uvec2(v_mat_id, u_pick_id);
        out_rt4_vel = vel;
        out_rt5_spec_em = vec4(clamp(emissive, vec3(0.0), vec3(65000.0)), 1.0);
    }
    """
    )


class DeferredGBufferShader(GLShaderProgramMixin):
    """Core 4.5 G-Buffer shader with optional hardware Early-Z opaque / cutout separation."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec3 in_position;
    layout(location = 1) in vec3 in_normal;
    layout(location = 2) in vec2 in_uv;
    layout(location = 3) in vec4 in_tangent;
    layout(location = 4) in vec3 in_color;
    layout(location = 5) in vec4 in_inst_col0;
    layout(location = 6) in vec4 in_inst_col1;
    layout(location = 7) in vec4 in_inst_col2;
    layout(location = 8) in vec4 in_inst_col3;
    layout(location = 9) in vec3 in_prev_pos;
    layout(location = 10) in vec4 in_prev_inst_col0;
    layout(location = 11) in vec4 in_prev_inst_col1;
    layout(location = 12) in vec4 in_prev_inst_col2;
    layout(location = 13) in vec4 in_prev_inst_col3;
    layout(location = 14) in uint in_material_id;

    uniform mat4 u_model;
    uniform mat4 u_prev_model;
    uniform mat4 u_view;
    uniform mat4 u_prev_view;
    uniform mat4 u_proj;
    uniform mat4 u_proj_unjittered;
    uniform mat4 u_prev_proj_unjittered;
    uniform mat3 u_normal_mat;
    uniform int u_use_instancing;
    uniform int u_use_prev_instancing;
    uniform int u_use_prev_pos;
    uniform int u_use_vertex_mat_id;
    uniform uint u_material_id;

    centroid out vec3 v_world_pos;
    centroid out vec3 v_obj_pos;
    centroid out vec3 v_world_normal;
    centroid out vec2 v_uv;
    out vec3 v_color;
    centroid out mat3 v_tbn;
    out vec4 v_cur_clip_unj;
    out vec4 v_prev_clip_unj;
    flat out uint v_mat_id;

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
        if (abs(det) < 1e-8) return mat3(1.0);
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
        mat4 prev_model_mat = (u_use_instancing == 1)
            ? ((u_use_prev_instancing == 1)
                ? mat4(in_prev_inst_col0, in_prev_inst_col1, in_prev_inst_col2, in_prev_inst_col3)
                : model_mat)
            : u_prev_model;
        mat3 norm_mat = (u_use_instancing == 1)
            ? transpose3(inverse3(mat3(model_mat)))
            : u_normal_mat;

        vec4 world_p = model_mat * vec4(in_position, 1.0);
        vec3 prev_local = (u_use_prev_pos == 1) ? in_prev_pos : in_position;
        vec4 prev_world_p = prev_model_mat * vec4(prev_local, 1.0);

        v_world_pos = world_p.xyz;
        v_obj_pos = in_position;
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
        v_mat_id = (u_use_vertex_mat_id == 1) ? in_material_id : u_material_id;

        v_cur_clip_unj = u_proj_unjittered * u_view * world_p;
        v_prev_clip_unj = u_prev_proj_unjittered * u_prev_view * prev_world_p;
        gl_Position = u_proj * u_view * world_p;
    }
    """

    def __init__(self, cutout_pass: bool = False):
        self.cutout_pass = bool(cutout_pass)
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_prev_model = -1
        self.loc_view = -1
        self.loc_prev_view = -1
        self.loc_proj = -1
        self.loc_proj_unjittered = -1
        self.loc_prev_proj_unjittered = -1
        self.loc_norm_mat = -1
        self.loc_use_instancing = -1
        self.loc_use_prev_instancing = -1
        self.loc_use_prev_pos = -1
        self.loc_use_vertex_mat_id = -1
        self.loc_material_id = -1
        self.loc_pick_id = -1
        self.loc_eye_pos = -1
        self.loc_lighting_mode = -1
        self.loc_show_textures = -1
        self.loc_has_tex_array = -1
        self.loc_tex_array = -1

    def init_gl(self):
        if self.program is not None:
            return
        name = "DeferredGBufferCutout" if self.cutout_pass else "DeferredGBufferOpaque"
        fs = _build_gbuffer_fs(self.cutout_pass)
        prog = _compile_shader_program(
            self.VS_CODE,
            fs,
            {
                0: "in_position",
                1: "in_normal",
                2: "in_uv",
                3: "in_tangent",
                4: "in_color",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
                9: "in_prev_pos",
                10: "in_prev_inst_col0",
                11: "in_prev_inst_col1",
                12: "in_prev_inst_col2",
                13: "in_prev_inst_col3",
                14: "in_material_id",
            },
            name,
        )
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_prev_model = GL.glGetUniformLocation(prog, "u_prev_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_prev_view = GL.glGetUniformLocation(prog, "u_prev_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_proj_unjittered = GL.glGetUniformLocation(prog, "u_proj_unjittered")
        self.loc_prev_proj_unjittered = GL.glGetUniformLocation(prog, "u_prev_proj_unjittered")
        self.loc_norm_mat = GL.glGetUniformLocation(prog, "u_normal_mat")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_prev_instancing = GL.glGetUniformLocation(prog, "u_use_prev_instancing")
        self.loc_use_prev_pos = GL.glGetUniformLocation(prog, "u_use_prev_pos")
        self.loc_use_vertex_mat_id = GL.glGetUniformLocation(prog, "u_use_vertex_mat_id")
        self.loc_material_id = GL.glGetUniformLocation(prog, "u_material_id")
        self.loc_pick_id = GL.glGetUniformLocation(prog, "u_pick_id")
        self.loc_eye_pos = GL.glGetUniformLocation(prog, "u_eye_pos")
        self.loc_lighting_mode = GL.glGetUniformLocation(prog, "u_lighting_mode")
        self.loc_show_textures = GL.glGetUniformLocation(prog, "u_show_textures")
        self.loc_has_tex_array = GL.glGetUniformLocation(prog, "u_has_tex_array")
        self.loc_tex_array = GL.glGetUniformLocation(prog, "u_tex_array")
        self.loc_has_norm_array = GL.glGetUniformLocation(prog, "u_has_norm_array")
        self.loc_norm_array = GL.glGetUniformLocation(prog, "u_norm_array")
        self.loc_has_scalar_array = GL.glGetUniformLocation(prog, "u_has_scalar_array")
        self.loc_scalar_array = GL.glGetUniformLocation(prog, "u_scalar_array")
        GL.glUseProgram(prog)
        if self.loc_tex_array != -1:
            GL.glUniform1i(self.loc_tex_array, 0)
        if self.loc_norm_array != -1:
            GL.glUniform1i(self.loc_norm_array, 6)
        if self.loc_scalar_array != -1:
            GL.glUniform1i(self.loc_scalar_array, 7)
        GL.glUseProgram(0)


class SkyGBufferShader(GLShaderProgramMixin):
    """Renders DomeLight linear HDR background into G-Buffer RT5 + translation-free sky velocity into RT4."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec3 in_position;
    uniform mat4 u_view_no_trans;
    uniform mat4 u_prev_view_no_trans;
    uniform mat4 u_proj;
    uniform mat4 u_proj_unjittered;
    uniform mat4 u_prev_proj_unjittered;

    out vec3 v_ray_dir;
    out vec4 v_cur_clip_unj;
    out vec4 v_prev_clip_unj;

    void main() {
        v_ray_dir = in_position;
        v_cur_clip_unj = u_proj_unjittered * u_view_no_trans * vec4(in_position, 1.0);
        v_prev_clip_unj = u_prev_proj_unjittered * u_prev_view_no_trans * vec4(in_position, 1.0);
        vec4 pos = u_proj * u_view_no_trans * vec4(in_position, 1.0);
        gl_Position = pos.xyww;
    }
    """

    FS_CODE = (
        """
    #version 450 core
    in vec3 v_ray_dir;
    in vec4 v_cur_clip_unj;
    in vec4 v_prev_clip_unj;

    layout(location = 0) out vec4 out_rt0;
    layout(location = 1) out vec4 out_rt1;
    layout(location = 2) out vec4 out_rt2;
    layout(location = 3) out uvec2 out_rt3_id;
    layout(location = 4) out vec2 out_rt4_vel;
    layout(location = 5) out vec4 out_rt5_spec_em;

    uniform sampler2D u_sky_map;
    uniform vec3 u_sky_color;
    uniform float u_sky_intensity;
    uniform mat3 u_sky_rot_mat;
    uniform int u_has_sky_map;
    uniform int u_dome_format;
    uniform int u_dome_colorspace;
"""
        + GLSL_COLOR_MATRICES
        + GLSL_SAFE_MATH
        + """
    vec3 convert_sky_color(vec3 col) {
        if (u_dome_colorspace == 0) {
            return pow(max(col, vec3(0.0)), vec3(2.2));
        } else if (u_dome_colorspace == 2) {
            return max(M_ACEScg_to_Rec709 * col, vec3(0.0));
        } else if (u_dome_colorspace == 3) {
            return max(M_ACES2065_to_Rec709 * col, vec3(0.0));
        }
        return col;
    }

    void main() {
        vec3 dir = safe_normalize(v_ray_dir, vec3(0.0, 0.0, 1.0));
        vec3 r_dir = safe_normalize(u_sky_rot_mat * dir, dir);
        vec3 col = u_sky_color * u_sky_intensity;
        if (u_has_sky_map == 1) {
            vec2 uv = dome_dir_to_uv(r_dir, u_dome_format);
            col *= convert_sky_color(texture(u_sky_map, uv).rgb);
        }
        vec2 cur_uv = (v_cur_clip_unj.xy / max(abs(v_cur_clip_unj.w), 1e-5)) * 0.5 + 0.5;
        vec2 prev_uv = (v_prev_clip_unj.xy / max(abs(v_prev_clip_unj.w), 1e-5)) * 0.5 + 0.5;

        out_rt0 = vec4(0.0);
        out_rt1 = vec4(0.0);
        out_rt2 = vec4(0.0);
        out_rt3_id = uvec2(0u, 0u);
        out_rt4_vel = cur_uv - prev_uv;
        out_rt5_spec_em = vec4(clamp(col, vec3(0.0), vec3(65000.0)), 1.0);
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_view_no_trans = -1
        self.loc_prev_view_no_trans = -1
        self.loc_proj = -1
        self.loc_proj_unjittered = -1
        self.loc_prev_proj_unjittered = -1
        self.loc_sky_map = -1
        self.loc_sky_color = -1
        self.loc_sky_intensity = -1
        self.loc_sky_rot_mat = -1
        self.loc_has_sky_map = -1
        self.loc_dome_format = -1
        self.loc_dome_colorspace = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(self.VS_CODE, self.FS_CODE, {0: "in_position"}, "SkyGBufferShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_view_no_trans = GL.glGetUniformLocation(prog, "u_view_no_trans")
        self.loc_prev_view_no_trans = GL.glGetUniformLocation(prog, "u_prev_view_no_trans")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_proj_unjittered = GL.glGetUniformLocation(prog, "u_proj_unjittered")
        self.loc_prev_proj_unjittered = GL.glGetUniformLocation(prog, "u_prev_proj_unjittered")
        self.loc_sky_map = GL.glGetUniformLocation(prog, "u_sky_map")
        self.loc_sky_color = GL.glGetUniformLocation(prog, "u_sky_color")
        self.loc_sky_intensity = GL.glGetUniformLocation(prog, "u_sky_intensity")
        self.loc_sky_rot_mat = GL.glGetUniformLocation(prog, "u_sky_rot_mat")
        self.loc_has_sky_map = GL.glGetUniformLocation(prog, "u_has_sky_map")
        self.loc_dome_format = GL.glGetUniformLocation(prog, "u_dome_format")
        self.loc_dome_colorspace = GL.glGetUniformLocation(prog, "u_dome_colorspace")
        GL.glUseProgram(prog)
        if self.loc_sky_map != -1:
            GL.glUniform1i(self.loc_sky_map, 0)
        GL.glUseProgram(0)


class RefractionBackDepthShader(GLShaderProgramMixin):
    """Core 4.5 depth-only shader for solid glass backface pre-pass (thickness computation)."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec3 in_position;
    layout(location = 5) in vec4 in_inst_col0;
    layout(location = 6) in vec4 in_inst_col1;
    layout(location = 7) in vec4 in_inst_col2;
    layout(location = 8) in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform int u_use_instancing;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        gl_Position = u_proj * u_view * model_mat * vec4(in_position, 1.0);
    }
    """

    FS_CODE = """
    #version 450 core
    void main() {
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_use_instancing = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "RefractionBackDepthShader",
        )
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")


class HDRTranslucentShader(GLShaderProgramMixin):
    """Linear HDR forward pass with Snell Screen-Space Refraction & Beer-Lambert thickness absorption."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec3 in_position;
    layout(location = 1) in vec3 in_normal;
    layout(location = 2) in vec2 in_uv;
    layout(location = 3) in vec4 in_tangent;
    layout(location = 4) in vec3 in_color;
    layout(location = 5) in vec4 in_inst_col0;
    layout(location = 6) in vec4 in_inst_col1;
    layout(location = 7) in vec4 in_inst_col2;
    layout(location = 8) in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform mat3 u_normal_mat;
    uniform int u_use_instancing;

    out vec3 v_world_pos;
    out vec3 v_world_normal;
    out vec2 v_uv;
    out vec3 v_color;
    out mat3 v_tbn;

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
        if (abs(det) < 1e-8) return mat3(1.0);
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
        vec4 wp = model_mat * vec4(in_position, 1.0);
        v_world_pos = wp.xyz;
        vec3 n_raw = norm_mat * in_normal;
        vec3 N = (dot(n_raw, n_raw) > 1e-10) ? normalize(n_raw) : vec3(0.0, 1.0, 0.0);
        vec3 t_raw = mat3(model_mat) * in_tangent.xyz;
        vec3 T = (dot(t_raw, t_raw) > 1e-10) ? normalize(t_raw - dot(t_raw, N) * N) : vec3(1.0, 0.0, 0.0);
        float h_sign = (in_tangent.w < 0.0) ? -1.0 : 1.0;
        vec3 B = normalize(cross(N, T)) * h_sign;
        v_tbn = mat3(T, B, N);
        v_world_normal = N;
        v_uv = in_uv;
        v_color = in_color;
        gl_Position = u_proj * u_view * wp;
    }
    """

    FS_CODE = (
        """
    #version 450 core
    in vec3 v_world_pos;
    in vec3 v_world_normal;
    in vec2 v_uv;
    in vec3 v_color;
    in mat3 v_tbn;
    out vec4 out_hdr_color;
"""
        + GLSL_COLOR_MATRICES
        + GLSL_SAFE_MATH
        + GLSL_DIELECTRIC_AND_SSS_HELPERS
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + GLSL_SH_EVAL
        + build_udim_glsl_helpers(2)
        + """
    float srgb_to_lin_scalar(float c) {
        if (c <= 0.04045) return c / 12.92;
        return pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    }

    vec3 srgb_to_lin_vec3(vec3 c) {
        return vec3(
            srgb_to_lin_scalar(c.r),
            srgb_to_lin_scalar(c.g),
            srgb_to_lin_scalar(c.b)
        );
    }

    layout(std430, binding = 0) readonly buffer MaterialSSBO {
        GPUMaterial u_materials[];
    };
    layout(std430, binding = 1) readonly buffer LightSSBO {
        GPULight u_lights[];
    };
    layout(std430, binding = 3) readonly buffer ClusterGridSSBO {
        uvec2 u_cluster_grid[];
    };
    layout(std430, binding = 4) readonly buffer ClusterIndexSSBO {
        uint u_cluster_indices[];
    };

    uniform uint u_material_id;
    uniform int u_num_lights;
    uniform ivec3 u_cluster_dims;
    uniform int u_lighting_mode; // 0=Scene, 1=Headlight, 2=Unlit
    uniform int u_has_authored_lights;
    uniform int u_enable_diffuse;
    uniform int u_enable_specular;
    uniform vec3 u_eye_pos;

    uniform sampler2DArray u_tex_array;
    uniform int u_has_tex_array;
    uniform sampler2DArray u_norm_array;
    uniform int u_has_norm_array;
    uniform sampler2DArray u_scalar_array;
    uniform int u_has_scalar_array;
    uniform int u_show_textures;

    uniform samplerCube u_prefilter_cube;
    uniform sampler2D u_brdf_lut;
    uniform sampler2D u_scene_refract_tex;
    uniform sampler2D u_refract_backdepth_tex;
    uniform sampler2D u_gbuf_depth_tex;
    uniform int u_enable_refraction;
    uniform int u_has_back_depth;
    uniform float u_refract_max_mip;
    uniform ivec2 u_viewport_size;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform mat4 u_inv_proj;
    uniform int u_is_backface;
    uniform int u_is_ortho;
    uniform float u_meters_per_unit;
    uniform float u_batch_extent;

    uniform int u_has_dome_light;
    uniform int u_has_dome_ibl;
    uniform vec3 u_dome_color;
    uniform float u_dome_intensity;
    uniform mat3 u_dome_rot_mat;
    uniform float u_prefilter_max_mip;
    uniform vec3 u_sh_coeffs[9];

    float DistributionGGX(vec3 N, vec3 H, float roughness) {
        float a = roughness * roughness;
        float a2 = a * a;
        float NdotH = max(dot(N, H), 0.0);
        float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
        return a2 / max(PI * denom * denom, 1e-7);
    }

    float GeometrySchlickGGX(float NdotV, float roughness) {
        float r = roughness + 1.0;
        float k = (r * r) / 8.0;
        return NdotV / max(NdotV * (1.0 - k) + k, 1e-7);
    }

    float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
        return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
               GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
    }

    vec3 fresnelSchlick(float cosTheta, vec3 F0) {
        return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    }

    float linear_eye_z(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        return abs(vp.z / max(abs(vp.w), 1e-6));
    }

    float apply_remap_float(float v, vec4 r) {
        float denom = r.y - r.x;
        if (abs(denom) < 1e-6) return v;
        return mix(r.z, r.w, clamp((v - r.x) / denom, 0.0, 1.0));
    }

    void main() {
        GPUMaterial mat = u_materials[u_material_id];
        int flags = mat.tex1.z;
        bool flip_tan_v = ((flags & 64) != 0);
        bool flip_tan_u = ((flags & 128) != 0);
        bool rough_is_scalar = ((flags & 512) != 0);
        bool metal_is_scalar = ((flags & 1024) != 0);
        bool op_is_scalar = ((flags & 2048) != 0);
        bool norm_is_bc5 = ((flags & 4096) != 0);
        int orm_mask = mat.udim1.z;
        vec2 mat_uv = apply_mdl_uv_xform(v_uv, mat.uv_xform0, mat.uv_xform1);
        vec2 uv_ddx = dFdx(mat_uv);
        vec2 uv_ddy = dFdy(mat_uv);

        bool can_tex = (u_show_textures == 1 && (u_has_tex_array == 1 || u_has_norm_array == 1 || u_has_scalar_array == 1));
        vec3 albedo = mat.base_rough.rgb * v_color;
        if (can_tex && u_has_tex_array == 1 && (mat.tex0.x >= 0 || mat.udim0.x >= 0)) {
            vec3 t = sample_udim_tex(u_tex_array, mat.tex0.x, mat.udim0.x, mat_uv, uv_ddx, uv_ddy, 0.0).rgb;
            int cs_idx = mat.tex1.w;
            if (cs_idx == 0) t = pow(max(t, vec3(0.0)), vec3(2.2));
            else if (cs_idx == 2) t = max(M_ACEScg_to_Rec709 * t, vec3(0.0));
            else if (cs_idx == 3) t = max(M_ACES2065_to_Rec709 * t, vec3(0.0));
            albedo *= t;
        }
        albedo = clamp(albedo, vec3(0.0), vec3(1.0));
        if (u_lighting_mode == 2) {
            out_hdr_color = vec4(albedo * 1.8, clamp(mat.metal_ior_spec_op.w, 0.04, 1.0));
            return;
        }

        float roughness = mat.base_rough.w;
        if (can_tex && (mat.tex0.z >= 0 || mat.udim0.z >= 0) && ((rough_is_scalar && u_has_scalar_array == 1) || (!rough_is_scalar && u_has_tex_array == 1))) {
            vec4 r_samp = rough_is_scalar
                ? sample_udim_tex(u_scalar_array, mat.tex0.z, mat.udim0.z, mat_uv, uv_ddx, uv_ddy, 0.0)
                : sample_udim_tex(u_tex_array, mat.tex0.z, mat.udim0.z, mat_uv, uv_ddx, uv_ddy, 0.0);
            float r_raw = ((orm_mask & 1) != 0) ? r_samp.g : r_samp.r;
            roughness = apply_remap_float(r_raw, mat.rough_remap);
        }
        roughness = clamp(roughness, 0.04, 1.0);

        float metallic = mat.metal_ior_spec_op.x;
        if (can_tex && (mat.tex0.w >= 0 || mat.udim0.w >= 0) && ((metal_is_scalar && u_has_scalar_array == 1) || (!metal_is_scalar && u_has_tex_array == 1))) {
            vec4 m_samp = metal_is_scalar
                ? sample_udim_tex(u_scalar_array, mat.tex0.w, mat.udim0.w, mat_uv, uv_ddx, uv_ddy, 0.0)
                : sample_udim_tex(u_tex_array, mat.tex0.w, mat.udim0.w, mat_uv, uv_ddx, uv_ddy, 0.0);
            metallic *= (((orm_mask & 2) != 0) ? m_samp.b : m_samp.r);
        }
        metallic = clamp(metallic, 0.0, 1.0);

        float eff_ior = max(mat.metal_ior_spec_op.y, 1.0);
        float f0_diel = pow((eff_ior - 1.0) / max(eff_ior + 1.0, 1.001), 2.0);
        vec3 spec_tint = mat.spec_col_nscale.rgb * mat.metal_ior_spec_op.z;
        vec3 F0 = mix(vec3(f0_diel) * spec_tint, albedo, metallic);

        vec3 N_orig = safe_normalize(v_world_normal, vec3(0.0, 1.0, 0.0));
        vec3 V = safe_normalize(u_eye_pos - v_world_pos, vec3(0.0, 0.0, 1.0));
        float face_sign = (dot(N_orig, V) < 0.0) ? -1.0 : 1.0;
        vec3 N = N_orig * face_sign;
        if (can_tex && (mat.tex0.y >= 0 || mat.udim0.y >= 0) && ((norm_is_bc5 && u_has_norm_array == 1) || (!norm_is_bc5 && u_has_tex_array == 1))) {
            vec3 n_samp = norm_is_bc5
                ? sample_udim_tex(u_norm_array, mat.tex0.y, mat.udim0.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb
                : sample_udim_tex(u_tex_array, mat.tex0.y, mat.udim0.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb;
            vec3 n_tex;
            if (norm_is_bc5) {
                n_tex.xy = n_samp.xy * 2.0 - 1.0;
                n_tex.z = sqrt(max(1e-6, 1.0 - dot(n_tex.xy, n_tex.xy)));
            } else {
                n_tex = n_samp * 2.0 - 1.0;
            }
            if (flip_tan_u) n_tex.x = -n_tex.x;
            if (flip_tan_v) n_tex.y = -n_tex.y;
            n_tex.xy *= mat.spec_col_nscale.w;
            if (dot(n_tex, n_tex) > 1e-8) {
                n_tex = normalize(n_tex);
                N = safe_normalize(v_tbn[0] * n_tex.x + v_tbn[1] * n_tex.y + (v_tbn[2] * face_sign) * n_tex.z, N);
            }
        }
        float ndv_raw = dot(N, V);
        if (ndv_raw < 0.05) {
            N = safe_normalize(N + V * (0.05 - ndv_raw), N);
        }
        float NdotV = max(dot(N, V), 0.05);
        vec3 R = reflect(-V, N);

        vec3 diff_Lo = vec3(0.0);
        vec3 spec_Lo = vec3(0.0);
        int lcnt = (u_lighting_mode == 1 || u_has_authored_lights == 0) ? 0 : min(u_num_lights, 512);
        if (u_lighting_mode == 1 || u_has_authored_lights == 0) {
            vec3 L = safe_normalize(V + vec3(0.4, 0.7, 0.3), V);
            vec3 H = safe_normalize(V + L, N);
            float NdotL = max(dot(N, L), 0.0);
            float D = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);
            vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
            vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
            vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
            if (u_enable_diffuse == 1) diff_Lo += (kD * albedo / PI) * vec3(4.5) * NdotL;
            if (u_enable_specular == 1) spec_Lo += spec * vec3(4.5) * NdotL;
        } else if (lcnt > 0 && u_cluster_dims.x > 0 && u_cluster_dims.y > 0 && u_cluster_dims.z > 0) {
            ivec2 px = ivec2(gl_FragCoord.xy);
            vec2 frag_uv = vec2(gl_FragCoord.xy) / vec2(max(u_viewport_size, ivec2(1)));
            int tx = clamp(px.x / 16, 0, u_cluster_dims.x - 1);
            int ty = clamp(px.y / 16, 0, u_cluster_dims.y - 1);
            vec4 c_vpn = u_inv_proj * vec4(0.0, 0.0, -1.0, 1.0);
            vec4 c_vpf = u_inv_proj * vec4(0.0, 0.0,  1.0, 1.0);
            float c_zn = max(abs(c_vpn.z / max(abs(c_vpn.w), 1e-6)), 1e-3);
            float c_zf = max(abs(c_vpf.z / max(abs(c_vpf.w), 1e-6)), c_zn * 1.1);
            float c_lin_z = linear_eye_z(frag_uv, gl_FragCoord.z);
            bool c_ortho = (u_is_ortho == 1 || abs(u_inv_proj[2][3]) < 1e-6);
            float slice_t = c_ortho
                ? clamp((c_lin_z - c_zn) / max(c_zf - c_zn, 1e-3), 0.0, 0.9999)
                : clamp(log(max(c_lin_z, c_zn) / c_zn) / log(max(c_zf / c_zn, 1.001)), 0.0, 0.9999);
            int tz = clamp(int(slice_t * float(u_cluster_dims.z)), 0, u_cluster_dims.z - 1);
            uint c_idx = uint((tz * u_cluster_dims.y + ty) * u_cluster_dims.x + tx);
            uvec2 grid_info = u_cluster_grid[c_idx];
            for (uint ci = 0u; ci < grid_info.y; ci++) {
                uint li = u_cluster_indices[grid_info.x + ci];
                GPULight lg = u_lights[li];
                int lt = int(lg.pos_type.w + 0.5);
                vec3 L;
                float atten = 1.0;
                float emit_cos = 1.0;
                float win_atten = 1.0;
                if (lt == 0) {
                    L = safe_normalize(-lg.dir_intensity.xyz, vec3(0.0, 1.0, 0.0));
                } else {
                    vec3 to_l = lg.pos_type.xyz - v_world_pos;
                    float dist = length(to_l);
                    float r_cut = light_cutoff_radius(lg, u_meters_per_unit);
                    if (r_cut <= 1e-5 || dist >= r_cut) continue;
                    float ext_l = light_extent(lg);
                    win_atten = light_window_atten(max(dist - ext_l, 0.0), max(r_cut - ext_l, 1e-4));
                    if (win_atten <= 1e-5) continue;
                    L = to_l / max(dist, 1e-4);
                    float l_area = 0.0;
                    if (lt == 1) {
                        float lr = max(lg.right_sx.w, 0.0);
                        l_area = 4.0 * PI * lr * lr;
                        atten = 1.0 / max(dist * dist + l_area * 0.25, 0.005);
                    } else if (lt == 2) {
                        vec3 fwd = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                        emit_cos = max(dot(-L, fwd), 0.0);
                        if (emit_cos <= 0.0) continue;
                        l_area = max(lg.right_sx.w * lg.up_sy.w, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else if (lt == 3) {
                        vec3 fwd = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                        emit_cos = max(dot(-L, fwd), 0.0);
                        if (emit_cos <= 0.0) continue;
                        l_area = max(PI * lg.right_sx.w * lg.right_sx.w, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else {
                        vec3 axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                        float hlen = max(lg.up_sy.w * 0.5, 0.001);
                        float t_seg = clamp(dot(v_world_pos - lg.pos_type.xyz, axis), -hlen, hlen);
                        vec3 to_seg = (lg.pos_type.xyz + axis * t_seg) - v_world_pos;
                        dist = length(to_seg);
                        L = to_seg / max(dist, 1e-4);
                        l_area = max(2.0 * PI * max(lg.right_sx.w, 0.001) * max(lg.up_sy.w, 0.01), 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.25);
                    }
                    if (lg.color_cone.w < 179.9) {
                        vec3 spot_dir = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                        float cos_theta = dot(-L, spot_dir);
                        float outer_rad = radians(clamp(lg.color_cone.w, 0.1, 179.9));
                        float cos_outer = cos(outer_rad);
                        if (cos_theta <= cos_outer) continue;
                        float cos_inner = cos(outer_rad * (1.0 - clamp(lg.soft_sh_virt_pad.x, 0.0, 1.0)));
                        emit_cos *= smoothstep(cos_outer, max(cos_inner, cos_outer + 0.0001), cos_theta);
                    }
                }
                vec3 H = safe_normalize(V + L, N);
                float NdotL = max(dot(N, L), 0.0);
                if (NdotL > 0.0 && emit_cos > 0.0) {
                    float D = DistributionGGX(N, H, roughness);
                    float G = GeometrySmith(N, V, L, roughness);
                    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
                    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                    vec3 focus_tint_mul = vec3(1.0);
                    if (lt > 0 && lg.soft_sh_virt_pad.w > 1e-4) {
                        vec3 spot_dir = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                        float fw = pow(max(dot(-L, spot_dir), 0.0), lg.soft_sh_virt_pad.w);
                        focus_tint_mul = mix(lg.focus_tint_pad.rgb, vec3(1.0), fw);
                    }
                    vec3 flux = lg.color_cone.rgb * focus_tint_mul * (lg.dir_intensity.w * PI * atten * emit_cos * win_atten);
                    if (u_enable_diffuse == 1) diff_Lo += (kD * albedo / PI) * flux * NdotL * max(lg.shcol_diff.w, 0.0);
                    if (u_enable_specular == 1) spec_Lo += spec * flux * NdotL * max(lg.spec_tex_ies_pad.x, 0.0);
                }
            }
        }

        if (u_lighting_mode == 0) {
            vec2 brdf = texture(u_brdf_lut, vec2(NdotV, roughness)).rg;
            vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(1.0 - NdotV, 5.0);
            if (u_has_dome_light != 0 && u_dome_intensity > 1e-5) {
                vec3 tint = u_dome_color * u_dome_intensity;
                if (u_has_dome_ibl == 1) {
                    vec3 rot_N = u_dome_rot_mat * N;
                    vec3 rot_R = u_dome_rot_mat * R;
                    vec3 irrad = eval_sh_l2_irradiance(rot_N, u_sh_coeffs);
                    vec3 pre = textureLod(u_prefilter_cube, rot_R, roughness * u_prefilter_max_mip).rgb;
                    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                    if (u_enable_diffuse == 1) diff_Lo += tint * kD_ibl * albedo * (irrad / PI);
                    if (u_enable_specular == 1) spec_Lo += tint * pre * (F_ibl * brdf.x + brdf.y);
                } else {
                    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                    if (u_enable_diffuse == 1) diff_Lo += tint * kD_ibl * albedo;
                    if (u_enable_specular == 1) spec_Lo += tint * (F_ibl * brdf.x + brdf.y);
                }
            } else if (u_enable_specular == 1 && clamp(mat.sss_col_trans.w * (1.0 - metallic), 0.0, 1.0) > 0.01) {
                // Match OptiX default studio sky gradient for dielectric Fresnel reflection on glass rims without DomeLight
                vec3 studio_sky = mix(vec3(0.18, 0.20, 0.24), vec3(0.92, 0.96, 1.02), clamp(0.5 + 0.5 * R.y, 0.0, 1.0));
                spec_Lo += studio_sky * (F_ibl * brdf.x + brdf.y);
            }
        }

        vec3 emissive = mat.em_col_bgamma.rgb * mat.trans_col_em_w.w;
        if (can_tex && (mat.tex1.y >= 0 || mat.udim1.y >= 0)) {
            vec3 em_raw = max(sample_udim_tex(u_tex_array, mat.tex1.y, mat.udim1.y, mat_uv, uv_ddx, uv_ddy, 0.0).rgb, vec3(0.0));
            emissive *= srgb_to_lin_vec3(em_raw);
        }

        float op_mask = clamp(mat.metal_ior_spec_op.w, 0.0, 1.0);
        if (can_tex && (mat.tex1.x >= 0 || mat.udim1.x >= 0)) {
            if (op_is_scalar && u_has_scalar_array == 1) {
                op_mask *= sample_udim_tex(u_scalar_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.75).r;
            } else if (u_has_tex_array == 1) {
                op_mask *= sample_udim_tex(u_tex_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.75).r;
            }
        }
        if (op_mask < 0.004) {
            discard;
        }
        float trans_eff = clamp(mat.sss_col_trans.w * (1.0 - metallic), 0.0, 1.0);
        vec3 trans_col = mat.trans_col_em_w.rgb;
        bool is_thin_walled = ((mat.tex1.z & 4) != 0);
        float t_depth = mat.rgamma_td_sradxy.y;
        float out_alpha = op_mask;
        vec3 Lo = diff_Lo * (1.0 - trans_eff) + spec_Lo + emissive;

        if (trans_eff > 0.01) {
            // Frontface and exposed interior walls receive incident rays from air -> glass (eta = 1 / IOR),
            // avoiding the bogus 41.8-deg TIR blackout caused by passing eff_ior directly.
            float f_eta = 1.0 / max(eff_ior, 1.001);
            float F_glass = fresnel_dielectric(NdotV, f_eta);
            if (u_enable_refraction == 1) {
                vec2 cur_uv = clamp(gl_FragCoord.xy / max(vec2(u_viewport_size), vec2(1.0)), vec2(0.001), vec2(0.999));
                float front_z = linear_eye_z(cur_uv, gl_FragCoord.z);
                float mpu = max(u_meters_per_unit, 1e-4);
                float inv_mpu = 1.0 / mpu;
                float max_obj_t = (u_batch_extent > 1e-4) ? max(u_batch_extent, 0.05 * inv_mpu) : (50.0 * inv_mpu);
                bool thin_eff = is_thin_walled || (u_is_backface == 1);
                float thickness = thin_eff ? (0.02 * inv_mpu) : min(0.08 * inv_mpu, max_obj_t * 0.5);
                if (!thin_eff && u_has_back_depth == 1) {
                    float back_d = texelFetch(u_refract_backdepth_tex, ivec2(gl_FragCoord.xy), 0).r;
                    if (back_d < 0.99999 && back_d > gl_FragCoord.z) {
                        float back_z = linear_eye_z(cur_uv, back_d);
                        thickness = clamp(abs(back_z - front_z), 0.01 * inv_mpu, min(max_obj_t, 50.0 * inv_mpu));
                    }
                }
                float thickness_m = thickness * mpu;
                vec3 transmittance;
                if (t_depth > 0.01) {
                    vec3 sigma_a = -log(max(trans_col, vec3(1e-4))) / t_depth;
                    transmittance = exp(-sigma_a * thickness_m);
                } else if (thin_eff) {
                    transmittance = mix(vec3(1.0), max(trans_col, vec3(0.02)), 0.35);
                } else {
                    transmittance = pow(max(trans_col, vec3(0.02)), vec3(clamp(thickness_m * 0.85, 0.12, 4.5)));
                }

                vec3 P_v = (u_view * vec4(v_world_pos, 1.0)).xyz;
                vec3 N_v = safe_normalize(mat3(u_view) * N, vec3(0.0, 0.0, 1.0));
                vec3 V_v = (u_is_ortho == 1) ? vec3(0.0, 0.0, 1.0) : safe_normalize(-P_v, vec3(0.0, 0.0, 1.0));
                if (dot(N_v, V_v) < 0.05) {
                    N_v = safe_normalize(N_v + V_v * (0.05 - dot(N_v, V_v)), V_v);
                }
                float eta = 1.0 / max(eff_ior, 1.001);
                vec3 R_refr_raw = refract(-V_v, N_v, eta);
                bool hit_tir = (dot(R_refr_raw, R_refr_raw) < 1e-4);
                vec3 R_refr = hit_tir ? reflect(-V_v, N_v) : R_refr_raw;
                float offset_dist = thin_eff ? (0.06 * inv_mpu) : clamp(thickness * 0.55, 0.06 * inv_mpu, 1.6 * inv_mpu);
                vec4 r_clip = u_proj * vec4(P_v + R_refr * offset_dist, 1.0);
                vec2 raw_uv = (r_clip.w > 1e-4) ? ((r_clip.xy / r_clip.w) * 0.5 + 0.5) : vec2(-1.0);
                bool offscreen = (r_clip.w <= 1e-4) || any(lessThan(raw_uv, vec2(0.002))) || any(greaterThan(raw_uv, vec2(0.998)));
                vec2 refr_uv = offscreen ? cur_uv : clamp(raw_uv, vec2(0.002), vec2(0.998));
                float fg_d = textureLod(u_gbuf_depth_tex, refr_uv, 0.0).r;
                if (fg_d < gl_FragCoord.z - 0.0005) {
                    refr_uv = cur_uv;
                }
                float lod = clamp(roughness * u_refract_max_mip, 0.0, u_refract_max_mip);
                vec3 bg_hdr = max(textureLod(u_scene_refract_tex, refr_uv, lod).rgb, vec3(0.0));
                if ((hit_tir || offscreen) && u_has_dome_ibl == 1) {
                    vec3 R_dir_w = safe_normalize(transpose(mat3(u_view)) * R_refr, R);
                    vec3 dome_fb = textureLod(u_prefilter_cube, u_dome_rot_mat * R_dir_w, lod).rgb * u_dome_color * u_dome_intensity;
                    bg_hdr = mix(bg_hdr, max(dome_fb, vec3(0.0)), hit_tir ? 0.85 : 0.50);
                }
                Lo += bg_hdr * transmittance * (1.0 - F_glass) * trans_eff;
                if (u_is_backface == 1) {
                    // Expose interior glass faces rather than darkening to 0.25*spec, while keeping frontface blend smooth
                    out_alpha = (trans_eff >= 0.95) ? clamp(mix(op_mask, 1.0, trans_eff), 0.04, 1.0) : clamp(op_mask * 0.5, 0.04, 1.0);
                } else {
                    out_alpha = clamp(mix(op_mask, 1.0, trans_eff), 0.04, 1.0);
                }
            } else {
                float glass_alpha = mix(0.12, 0.42, F_glass);
                vec3 sheen = max(trans_col, vec3(0.25)) * (F_glass * 0.24 * trans_eff);
                Lo = mix(Lo, Lo * max(trans_col, vec3(0.12)) + trans_col * 0.04, trans_eff * 0.50) + sheen;
                out_alpha = clamp(out_alpha * mix(1.0, glass_alpha, trans_eff), 0.04, 1.0);
            }
        }
        out_hdr_color = vec4(clamp(Lo, vec3(0.0), vec3(65000.0)), out_alpha);
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_norm_mat = -1
        self.loc_use_instancing = -1
        self.loc_material_id = -1
        self.loc_num_lights = -1
        self.loc_cluster_dims = -1
        self.loc_lighting_mode = -1
        self.loc_has_authored_lights = -1
        self.loc_enable_diffuse = -1
        self.loc_enable_specular = -1
        self.loc_eye_pos = -1
        self.loc_has_tex_array = -1
        self.loc_tex_array = -1
        self.loc_show_textures = -1
        self.loc_prefilter_cube = -1
        self.loc_brdf_lut = -1
        self.loc_scene_refract_tex = -1
        self.loc_refract_backdepth_tex = -1
        self.loc_gbuf_depth_tex = -1
        self.loc_enable_refraction = -1
        self.loc_has_back_depth = -1
        self.loc_refract_max_mip = -1
        self.loc_viewport_size = -1
        self.loc_inv_proj = -1
        self.loc_is_backface = -1
        self.loc_is_ortho = -1
        self.loc_meters_per_unit = -1
        self.loc_batch_extent = -1
        self.loc_has_dome_light = -1
        self.loc_has_dome_ibl = -1
        self.loc_dome_color = -1
        self.loc_dome_intensity = -1
        self.loc_dome_rot_mat = -1
        self.loc_prefilter_max_mip = -1
        self.loc_sh_coeffs = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                1: "in_normal",
                2: "in_uv",
                3: "in_tangent",
                4: "in_color",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "HDRTranslucentShader",
        )
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_norm_mat = GL.glGetUniformLocation(prog, "u_normal_mat")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_material_id = GL.glGetUniformLocation(prog, "u_material_id")
        self.loc_num_lights = GL.glGetUniformLocation(prog, "u_num_lights")
        self.loc_cluster_dims = GL.glGetUniformLocation(prog, "u_cluster_dims")
        self.loc_lighting_mode = GL.glGetUniformLocation(prog, "u_lighting_mode")
        self.loc_has_authored_lights = GL.glGetUniformLocation(prog, "u_has_authored_lights")
        self.loc_enable_diffuse = GL.glGetUniformLocation(prog, "u_enable_diffuse")
        self.loc_enable_specular = GL.glGetUniformLocation(prog, "u_enable_specular")
        self.loc_eye_pos = GL.glGetUniformLocation(prog, "u_eye_pos")
        self.loc_has_tex_array = GL.glGetUniformLocation(prog, "u_has_tex_array")
        self.loc_tex_array = GL.glGetUniformLocation(prog, "u_tex_array")
        self.loc_has_norm_array = GL.glGetUniformLocation(prog, "u_has_norm_array")
        self.loc_norm_array = GL.glGetUniformLocation(prog, "u_norm_array")
        self.loc_has_scalar_array = GL.glGetUniformLocation(prog, "u_has_scalar_array")
        self.loc_scalar_array = GL.glGetUniformLocation(prog, "u_scalar_array")
        self.loc_show_textures = GL.glGetUniformLocation(prog, "u_show_textures")
        self.loc_prefilter_cube = GL.glGetUniformLocation(prog, "u_prefilter_cube")
        self.loc_brdf_lut = GL.glGetUniformLocation(prog, "u_brdf_lut")
        self.loc_scene_refract_tex = GL.glGetUniformLocation(prog, "u_scene_refract_tex")
        self.loc_refract_backdepth_tex = GL.glGetUniformLocation(prog, "u_refract_backdepth_tex")
        self.loc_gbuf_depth_tex = GL.glGetUniformLocation(prog, "u_gbuf_depth_tex")
        self.loc_enable_refraction = GL.glGetUniformLocation(prog, "u_enable_refraction")
        self.loc_has_back_depth = GL.glGetUniformLocation(prog, "u_has_back_depth")
        self.loc_refract_max_mip = GL.glGetUniformLocation(prog, "u_refract_max_mip")
        self.loc_viewport_size = GL.glGetUniformLocation(prog, "u_viewport_size")
        self.loc_inv_proj = GL.glGetUniformLocation(prog, "u_inv_proj")
        self.loc_is_backface = GL.glGetUniformLocation(prog, "u_is_backface")
        self.loc_is_ortho = GL.glGetUniformLocation(prog, "u_is_ortho")
        self.loc_meters_per_unit = GL.glGetUniformLocation(prog, "u_meters_per_unit")
        self.loc_batch_extent = GL.glGetUniformLocation(prog, "u_batch_extent")
        self.loc_has_dome_light = GL.glGetUniformLocation(prog, "u_has_dome_light")
        self.loc_has_dome_ibl = GL.glGetUniformLocation(prog, "u_has_dome_ibl")
        self.loc_dome_color = GL.glGetUniformLocation(prog, "u_dome_color")
        self.loc_dome_intensity = GL.glGetUniformLocation(prog, "u_dome_intensity")
        self.loc_dome_rot_mat = GL.glGetUniformLocation(prog, "u_dome_rot_mat")
        self.loc_prefilter_max_mip = GL.glGetUniformLocation(prog, "u_prefilter_max_mip")
        self.loc_sh_coeffs = GL.glGetUniformLocation(prog, "u_sh_coeffs")
        GL.glUseProgram(prog)
        for loc, unit in (
            (self.loc_tex_array, 0),
            (self.loc_prefilter_cube, 1),
            (self.loc_brdf_lut, 2),
            (self.loc_scene_refract_tex, 3),
            (self.loc_refract_backdepth_tex, 4),
            (self.loc_gbuf_depth_tex, 5),
            (self.loc_norm_array, 6),
            (self.loc_scalar_array, 7),
        ):
            if loc != -1:
                GL.glUniform1i(loc, unit)
        GL.glUseProgram(0)
