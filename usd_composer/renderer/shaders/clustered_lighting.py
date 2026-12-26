"""OpenGL 4.5 Clustered Light Culling + Deferred Lighting Compute Shaders (Split Diffuse/Spec + Coat + IBL)."""

from __future__ import annotations

from typing import Optional
from OpenGL import GL

from usd_composer.renderer.math_culling import GLShaderProgramMixin
from usd_composer.renderer.shaders.common_glsl import (
    GLSL_MATERIAL_LIGHT_STRUCTS,
    GLSL_OCTAHEDRAL,
    GLSL_SAFE_MATH,
    GLSL_SH_EVAL,
)


def _compile_cs_program(src: str, name: str) -> Optional[int]:
    if not hasattr(GL, "glDispatchCompute"):
        return None
    sh = None
    prog = None
    linked = False
    try:
        sh = int(GL.glCreateShader(GL.GL_COMPUTE_SHADER))
        GL.glShaderSource(sh, src)
        GL.glCompileShader(sh)
        if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(sh)
            print(f"[{name} Compile Error]: {log}")
            return None
        prog = int(GL.glCreateProgram())
        GL.glAttachShader(prog, sh)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(prog)
            print(f"[{name} Link Error]: {log}")
            return None
        linked = True
        return prog
    except Exception as e:
        print(f"[{name} Setup Error]: {e}")
        return None
    finally:
        if sh:
            try:
                GL.glDeleteShader(int(sh))
            except Exception:
                pass
        if not linked and prog:
            try:
                GL.glDeleteProgram(int(prog))
            except Exception:
                pass


class ClusterBuildComputeShader(GLShaderProgramMixin):
    """Assigns local lights (up to 512) to 16x16x24 screen-space view clusters with physical culling."""

    NUM_SLICES = 24
    TILE_SIZE = 16
    MAX_LIGHTS_PER_CLUSTER = 64

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
"""
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + """
    layout(std430, binding = 1) readonly buffer LightSSBO {
        GPULight u_lights[];
    };
    layout(std430, binding = 2) writeonly buffer ClusterGridSSBO {
        uvec2 u_cluster_grid[]; // .x = offset, .y = count
    };
    layout(std430, binding = 3) buffer ClusterIndexSSBO {
        uint u_cluster_indices[];
    };

    uniform int u_num_lights;
    uniform ivec2 u_viewport_size;
    uniform ivec3 u_cluster_dims; // tiles_x, tiles_y, 24
    uniform mat4 u_view;
    uniform mat4 u_inv_proj;
    uniform float u_near_z;
    uniform float u_far_z;
    uniform float u_meters_per_unit;

    vec3 ndc_to_view(vec3 ndc) {
        vec4 p = u_inv_proj * vec4(ndc, 1.0);
        return p.xyz / max(abs(p.w), 1e-6);
    }

    float sphere_aabb_dist2(vec3 c, vec3 bmin, vec3 bmax) {
        vec3 q = clamp(c, bmin, bmax) - c;
        return dot(q, q);
    }

    float eval_light_cluster_score(GPULight lg, vec3 l_view, vec3 c_box) {
        int lt = int(lg.pos_type.w + 0.5);
        float max_c = max(max(lg.color_cone.r, lg.color_cone.g), lg.color_cone.b);
        float p = max(max_c * lg.dir_intensity.w, 0.0);
        if (lt == 0) return 1e20 + p;
        vec3 dv = c_box - l_view;
        return p / max(dot(dv, dv), 1.0);
    }

    void main() {
        uvec3 gid = gl_GlobalInvocationID;
        if (int(gid.x) >= u_cluster_dims.x || int(gid.y) >= u_cluster_dims.y || int(gid.z) >= u_cluster_dims.z) {
            return;
        }
        uint c_idx = (gid.z * uint(u_cluster_dims.y) + gid.y) * uint(u_cluster_dims.x) + gid.x;

        vec2 tile_ndc_min = (vec2(gid.xy) * 16.0 / vec2(u_viewport_size)) * 2.0 - 1.0;
        vec2 tile_ndc_max = (min(vec2(gid.xy + 1u) * 16.0, vec2(u_viewport_size)) / vec2(u_viewport_size)) * 2.0 - 1.0;
        vec4 vp_n = u_inv_proj * vec4(0.0, 0.0, -1.0, 1.0);
        vec4 vp_f = u_inv_proj * vec4(0.0, 0.0,  1.0, 1.0);
        float z_near = max(abs(vp_n.z / max(abs(vp_n.w), 1e-6)), 1e-3);
        float z_far  = max(abs(vp_f.z / max(abs(vp_f.w), 1e-6)), z_near * 1.1);
        float z0_t = float(gid.z) / float(u_cluster_dims.z);
        float z1_t = float(gid.z + 1u) / float(u_cluster_dims.z);
        bool is_ortho = (abs(u_inv_proj[2][3]) < 1e-6);

        vec3 bmin = vec3(1e20);
        vec3 bmax = vec3(-1e20);
        if (is_ortho) {
            float vz0 = mix(-z_near, -z_far, z0_t);
            float vz1 = mix(-z_near, -z_far, z1_t);
            vec3 c0 = ndc_to_view(vec3(tile_ndc_min, 0.0));
            vec3 c1 = ndc_to_view(vec3(tile_ndc_max, 0.0));
            bmin = vec3(min(c0.x, c1.x), min(c0.y, c1.y), min(vz0, vz1));
            bmax = vec3(max(c0.x, c1.x), max(c0.y, c1.y), max(vz0, vz1));
        } else {
            float z_ratio = max(z_far / z_near, 1.001);
            float vz0 = z_near * pow(z_ratio, z0_t);
            float vz1 = z_near * pow(z_ratio, z1_t);
            for (int iy = 0; iy < 2; iy++) {
                float ny = (iy == 0) ? tile_ndc_min.y : tile_ndc_max.y;
                for (int ix = 0; ix < 2; ix++) {
                    float nx = (ix == 0) ? tile_ndc_min.x : tile_ndc_max.x;
                    vec3 vp_far = ndc_to_view(vec3(nx, ny, 1.0));
                    vec3 ray_z = vp_far / max(abs(vp_far.z), 1e-5);
                    ray_z.z = -1.0;
                    vec3 p0 = ray_z * vz0;
                    vec3 p1 = ray_z * vz1;
                    bmin = min(bmin, min(p0, p1));
                    bmax = max(bmax, max(p0, p1));
                }
            }
        }
        vec3 c_box = 0.5 * (bmin + bmax);
        vec3 e_box = max(0.5 * (bmax - bmin), vec3(0.0));
        float r_box = length(e_box);
        mat3 view3 = mat3(u_view);

        uint base_off = c_idx * 64u;
        uint cnt = 0u;
        int min_slot = -1;
        float min_score = 1e30;
        int n_l = min(u_num_lights, 512);
        for (int i = 0; i < n_l; i++) {
            GPULight lg = u_lights[i];
            int lt = int(lg.pos_type.w + 0.5);
            vec3 l_view = vec3(0.0);
            if (lt != 0) {
                float r_cut = light_cutoff_radius(lg, u_meters_per_unit);
                if (r_cut <= 1e-5) continue;
                l_view = (u_view * vec4(lg.pos_type.xyz, 1.0)).xyz;
                if (sphere_aabb_dist2(l_view, bmin, bmax) > r_cut * r_cut) {
                    continue;
                }
                vec3 fwd_v = view3 * lg.dir_intensity.xyz;
                float flen = length(fwd_v);
                fwd_v = (flen > 1e-6) ? (fwd_v / flen) : vec3(0.0, -1.0, 0.0);
                // Rect / Disk half-space culling: emit only into +fwd_v half-space
                if (lt == 2 || lt == 3) {
                    float max_signed = dot(c_box - l_view, fwd_v) + dot(abs(fwd_v), e_box);
                    if (max_signed <= 0.0) continue;
                }
                // Spotlight bounding-sphere vs cone culling (< 89 deg)
                if (lg.color_cone.w < 89.0) {
                    float cone_rad = radians(clamp(lg.color_cone.w, 0.1, 89.0));
                    vec3 v_box = c_box - l_view;
                    float len_v = length(v_box);
                    if (len_v > r_box) {
                        float proj_d = dot(v_box, fwd_v);
                        if (proj_d <= -r_box) continue;
                        float p_perp = length(v_box - fwd_v * proj_d);
                        if (p_perp * cos(cone_rad) - proj_d * sin(cone_rad) > r_box + 1e-3) {
                            continue;
                        }
                    }
                }
            }
            if (cnt < 64u) {
                u_cluster_indices[base_off + cnt] = uint(i);
                cnt++;
            } else {
                // Keep brightest/closest 64 lights on dense cluster overflow
                if (min_slot < 0) {
                    min_slot = 0;
                    min_score = 1e30;
                    for (uint k = 0u; k < 64u; k++) {
                        uint ki = u_cluster_indices[base_off + k];
                        GPULight kl = u_lights[ki];
                        vec3 kl_v = (u_view * vec4(kl.pos_type.xyz, 1.0)).xyz;
                        float ks = eval_light_cluster_score(kl, kl_v, c_box);
                        if (ks < min_score) {
                            min_score = ks;
                            min_slot = int(k);
                        }
                    }
                }
                float cand_s = eval_light_cluster_score(lg, l_view, c_box);
                if (cand_s > min_score && min_slot >= 0) {
                    u_cluster_indices[base_off + uint(min_slot)] = uint(i);
                    min_slot = 0;
                    min_score = 1e30;
                    for (uint k = 0u; k < 64u; k++) {
                        uint ki = u_cluster_indices[base_off + k];
                        GPULight kl = u_lights[ki];
                        vec3 kl_v = (u_view * vec4(kl.pos_type.xyz, 1.0)).xyz;
                        float ks = eval_light_cluster_score(kl, kl_v, c_box);
                        if (ks < min_score) {
                            min_score = ks;
                            min_slot = int(k);
                        }
                    }
                }
            }
        }
        u_cluster_grid[c_idx] = uvec2(base_off, cnt);
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_num_lights = -1
        self.loc_viewport_size = -1
        self.loc_cluster_dims = -1
        self.loc_view = -1
        self.loc_inv_proj = -1
        self.loc_meters_per_unit = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_cs_program(self.CS_CODE, "ClusterBuildComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.loc_num_lights = GL.glGetUniformLocation(prog, "u_num_lights")
        self.loc_viewport_size = GL.glGetUniformLocation(prog, "u_viewport_size")
        self.loc_cluster_dims = GL.glGetUniformLocation(prog, "u_cluster_dims")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_inv_proj = GL.glGetUniformLocation(prog, "u_inv_proj")
        self.loc_meters_per_unit = GL.glGetUniformLocation(prog, "u_meters_per_unit")


class ClusteredLightingComputeShader(GLShaderProgramMixin):
    """Evaluates clustered direct lights (Turquin Multi-Scattering GGX + Clear Coat) + IBL into Split HDR outputs."""

    CS_CODE = (
        """
    #version 450 core
    layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

    layout(rgba16f, binding = 0) writeonly uniform image2D u_out_diff_irrad;
    layout(rgba16f, binding = 1) uniform image2D u_out_spec_emissive;
"""
        + GLSL_SAFE_MATH
        + GLSL_OCTAHEDRAL
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + GLSL_SH_EVAL
        + """
    layout(std430, binding = 0) readonly buffer MaterialSSBO {
        GPUMaterial u_materials[];
    };
    layout(std430, binding = 1) readonly buffer LightSSBO {
        GPULight u_lights[];
    };
    layout(std430, binding = 2) readonly buffer ClusterGridSSBO {
        uvec2 u_cluster_grid[];
    };
    layout(std430, binding = 3) readonly buffer ClusterIndexSSBO {
        uint u_cluster_indices[];
    };

    uniform sampler2D u_gbuf_rt0;
    uniform sampler2D u_gbuf_rt1;
    uniform sampler2D u_gbuf_rt2;
    uniform usampler2D u_gbuf_rt3_id;
    uniform sampler2D u_gbuf_depth;

    uniform samplerCube u_prefilter_cube;
    uniform sampler2D u_brdf_lut;
    uniform sampler2D u_shadow_atlas;
    uniform sampler2D u_gtao_tex;
    uniform int u_use_gtao;
    uniform int u_enable_specular_occlusion;
    uniform sampler2D u_ltc1_tex;
    uniform sampler2D u_ltc2_tex;
    uniform int u_use_ltc_lights;
    uniform sampler2D u_ssr_tex;
    uniform int u_use_ssr;
    uniform sampler2D u_ssgi_tex;
    uniform int u_use_ssgi;
    uniform float u_ssgi_intensity;
    uniform sampler2DArray u_rect_tex_array;
    uniform int u_has_rect_tex_array;
    uniform sampler2D u_ies_lut;
    uniform int u_has_ies_lut;
    uniform int u_ies_count;

    uniform ivec2 u_viewport_size;
    uniform ivec3 u_cluster_dims;
    uniform mat4 u_inv_proj;
    uniform mat4 u_inv_view;
    uniform vec3 u_eye_pos;

    uniform int u_lighting_mode; // 0=Scene, 1=Headlight, 2=Unlit
    uniform int u_has_authored_lights;
    uniform int u_num_lights;
    uniform float u_meters_per_unit;
    uniform int u_enable_diffuse;
    uniform int u_enable_specular;
    uniform int u_enable_shadows;

    uniform int u_has_dome_light;
    uniform int u_has_dome_ibl;
    uniform vec3 u_dome_color;
    uniform float u_dome_intensity;
    uniform mat3 u_dome_rot_mat;
    uniform float u_prefilter_max_mip;
    uniform vec3 u_sh_coeffs[9];

    uniform mat4 u_light_vp[4];
    uniform int u_light_has_shadow[4];
    uniform int u_light_is_dome_virtual[4];
    uniform float u_shadow_world_texel[4];
    uniform vec2 u_shadow_tile_offsets[4];
    uniform float u_shadow_pcf_radius;
    uniform float u_shadow_normal_bias;
    uniform float u_shadow_atlas_size;
    uniform int u_shadow_mode;
    uniform int u_interactive_fast;
    uniform float u_shadow_frame_jitter;
    uniform vec4 u_shadow_pcss_params[4];

    const float PI = 3.14159265359;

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

    vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
        return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    }

    vec3 gtao_multi_bounce(float vis, vec3 albedo) {
        vec3 a = 2.0404 * albedo - 0.3324;
        vec3 b = -4.7951 * albedo + 0.6417;
        vec3 c = 2.7552 * albedo + 0.6903;
        return max(vec3(vis), ((vis * a + b) * vis + c) * vis);
    }

    float linearize_z_cl(vec2 uv_p, float d_p) {
        vec4 vp = u_inv_proj * vec4(uv_p * 2.0 - 1.0, d_p * 2.0 - 1.0, 1.0);
        return abs(vp.z / max(abs(vp.w), 1e-5));
    }

    vec4 sample_bilateral_halfres(sampler2D tex, vec2 uv, float cz) {
        ivec2 ts = textureSize(tex, 0);
        if (ts.x >= u_viewport_size.x && ts.y >= u_viewport_size.y) {
            return textureLod(tex, uv, 0.0);
        }
        vec2 fcoord = uv * vec2(ts) - 0.5;
        vec2 base = floor(fcoord);
        vec2 frac_uv = clamp(fcoord - base, 0.0, 1.0);
        vec2 inv_ts = 1.0 / vec2(max(ts, ivec2(1)));
        float sigma_z = max(cz * 0.04, 0.02);
        vec4 acc = vec4(0.0);
        float w_sum = 0.0;
        for (int j = 0; j < 2; j++) {
            for (int i = 0; i < 2; i++) {
                vec2 suv = clamp((base + vec2(float(i), float(j)) + 0.5) * inv_ts, vec2(0.001), vec2(0.999));
                float sd = textureLod(u_gbuf_depth, suv, 0.0).r;
                if (sd >= 0.99999) continue;
                float sz = linearize_z_cl(suv, sd);
                float dz = abs(sz - cz) / sigma_z;
                float w_z = exp(-dz * dz * 0.5);
                float wx = (i == 0) ? (1.0 - frac_uv.x) : frac_uv.x;
                float wy = (j == 0) ? (1.0 - frac_uv.y) : frac_uv.y;
                float w = max(wx * wy, 1e-4) * w_z;
                acc += textureLod(tex, suv, 0.0) * w;
                w_sum += w;
            }
        }
        return (w_sum > 1e-5) ? (acc / w_sum) : textureLod(tex, uv, 0.0);
    }

    vec3 ltc_integrate_edge_vec(vec3 v1, vec3 v2) {
        float x = dot(v1, v2);
        float y = abs(x);
        float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
        float b = 3.4175940 + (4.1616724 + y) * y;
        float v = a / b;
        float theta_sintheta = (x > 0.0) ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v;
        return cross(v1, v2) * theta_sintheta;
    }

    // Pure-register Heitz 2016 ClipQuadToHorizon + LTC polygon integration (zero stack arrays / local memory spill!)
    float ltc_evaluate_quad(mat3 M, vec3 c0, vec3 c1, vec3 c2, vec3 c3) {
        vec3 L0 = M * c0;
        vec3 L1 = M * c1;
        vec3 L2 = M * c2;
        vec3 L3 = M * c3;
        vec3 L4 = L3;
        int n = 0;

        int cfg = 0;
        if (L0.z > 0.0) cfg += 1;
        if (L1.z > 0.0) cfg += 2;
        if (L2.z > 0.0) cfg += 4;
        if (L3.z > 0.0) cfg += 8;

        if (cfg == 0) {
            return 0.0;
        } else if (cfg == 1) {
            n = 3;
            L1 = -L1.z * L0 + L0.z * L1;
            L2 = -L3.z * L0 + L0.z * L3;
        } else if (cfg == 2) {
            n = 3;
            L0 = -L0.z * L1 + L1.z * L0;
            L2 = -L2.z * L1 + L1.z * L2;
        } else if (cfg == 3) {
            n = 4;
            L2 = -L2.z * L1 + L1.z * L2;
            L3 = -L3.z * L0 + L0.z * L3;
        } else if (cfg == 4) {
            n = 3;
            L0 = -L3.z * L2 + L2.z * L3;
            L1 = -L1.z * L2 + L2.z * L1;
        } else if (cfg == 5) {
            return 0.0;
        } else if (cfg == 6) {
            n = 4;
            L0 = -L0.z * L1 + L1.z * L0;
            L3 = -L3.z * L2 + L2.z * L3;
        } else if (cfg == 7) {
            n = 5;
            L4 = -L3.z * L0 + L0.z * L3;
            L3 = -L3.z * L2 + L2.z * L3;
        } else if (cfg == 8) {
            n = 3;
            L0 = -L0.z * L3 + L3.z * L0;
            L1 = -L2.z * L3 + L3.z * L2;
            L2 = L3;
        } else if (cfg == 9) {
            n = 4;
            L1 = -L1.z * L0 + L0.z * L1;
            L2 = -L2.z * L3 + L3.z * L2;
        } else if (cfg == 10) {
            return 0.0;
        } else if (cfg == 11) {
            n = 5;
            L4 = L3;
            L3 = -L2.z * L3 + L3.z * L2;
            L2 = -L2.z * L1 + L1.z * L2;
        } else if (cfg == 12) {
            n = 4;
            L1 = -L1.z * L2 + L2.z * L1;
            L0 = -L0.z * L3 + L3.z * L0;
        } else if (cfg == 13) {
            n = 5;
            L4 = L3;
            L3 = L2;
            L2 = -L1.z * L2 + L2.z * L1;
            L1 = -L1.z * L0 + L0.z * L1;
        } else if (cfg == 14) {
            n = 5;
            L4 = -L0.z * L3 + L3.z * L0;
            L0 = -L0.z * L1 + L1.z * L0;
        } else {
            n = 4;
        }

        if (n == 3) L3 = L0;
        if (n == 4) L4 = L0;

        L0 = safe_normalize(L0, vec3(0.0, 0.0, 1.0));
        L1 = safe_normalize(L1, vec3(0.0, 0.0, 1.0));
        L2 = safe_normalize(L2, vec3(0.0, 0.0, 1.0));
        L3 = safe_normalize(L3, vec3(0.0, 0.0, 1.0));
        L4 = safe_normalize(L4, vec3(0.0, 0.0, 1.0));

        vec3 sum = ltc_integrate_edge_vec(L0, L1);
        sum += ltc_integrate_edge_vec(L1, L2);
        sum += ltc_integrate_edge_vec(L2, L3);
        if (n >= 4) sum += ltc_integrate_edge_vec(L3, L4);
        if (n == 5) sum += ltc_integrate_edge_vec(L4, L0);
        return abs(sum.z);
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

    float sample_shadow_cs(int idx, vec3 world_pos, vec3 N, vec3 L, float NdotL, vec2 frag_xy) {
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
        float atlas_sz = max(u_shadow_atlas_size, 512.0);
        float bias = (u_light_is_dome_virtual[idx] == 1)
            ? 0.0003
            : max(0.0025 * (1.0 - NdotL), 0.0004);
        if (u_interactive_fast == 1) {
            float ang = (fract(52.9829189 * fract(dot(frag_xy, vec2(0.06711056, 0.00583715)))) + u_shadow_frame_jitter) * 6.2831853;
            float ca = cos(ang);
            float sa = sin(ang);
            mat2 rot = mat2(ca, -sa, sa, ca);
            float rad = 2.0 / atlas_sz;
            float shadow = 0.0;
            const vec2 k_offsets[4] = vec2[4](
                vec2(-0.5, -0.5),
                vec2( 0.5, -0.5),
                vec2(-0.5,  0.5),
                vec2( 0.5,  0.5)
            );
            for (int k = 0; k < 4; k++) {
                vec2 off = (rot * k_offsets[k]) * rad;
                vec2 suv = tile_off + clamp(sub_uv + off, vec2(0.002), vec2(0.498));
                float pcf_d = textureLod(u_shadow_atlas, suv, 0.0).r;
                shadow += (proj_coords.z - bias > pcf_d) ? 0.0 : 1.0;
            }
            return shadow * 0.25;
        }
        if (u_shadow_mode == 2 || u_light_is_dome_virtual[idx] == 1) {
            float ang = (fract(52.9829189 * fract(dot(frag_xy, vec2(0.06711056, 0.00583715)))) + u_shadow_frame_jitter) * 6.2831853;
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
                    float sd = textureLod(u_shadow_atlas, suv, 0.0).r;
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
                float pcf_d = textureLod(u_shadow_atlas, suv, 0.0).r;
                shadow += (proj_coords.z - bias > pcf_d) ? 0.0 : 1.0;
            }
            return shadow / 16.0;
        }
        float texel = 2.0 / atlas_sz;
        float shadow = 0.0;
        for (int sx = -1; sx <= 1; sx++) {
            for (int sy = -1; sy <= 1; sy++) {
                vec2 suv = tile_off + clamp(sub_uv + vec2(float(sx), float(sy)) * texel, vec2(0.002), vec2(0.498));
                float pcf_d = textureLod(u_shadow_atlas, suv, 0.0).r;
                shadow += (proj_coords.z - bias > pcf_d) ? 0.0 : 1.0;
            }
        }
        return shadow / 9.0;
    }

    void main() {
        ivec2 px = ivec2(gl_GlobalInvocationID.xy);
        if (px.x >= u_viewport_size.x || px.y >= u_viewport_size.y) return;

        float depth = texelFetch(u_gbuf_depth, px, 0).r;
        if (depth >= 0.99999) {
            imageStore(u_out_diff_irrad, px, vec4(0.0));
            return;
        }

        if (u_lighting_mode == 2) {
            // Unlit color was placed directly into tex_spec_emissive during G-Buffer pass
            imageStore(u_out_diff_irrad, px, vec4(0.0));
            return;
        }

        vec4 rt0 = texelFetch(u_gbuf_rt0, px, 0);
        vec4 rt1 = texelFetch(u_gbuf_rt1, px, 0);
        vec4 rt2 = texelFetch(u_gbuf_rt2, px, 0);
        uvec2 rt3 = texelFetch(u_gbuf_rt3_id, px, 0).xy;
        GPUMaterial mat = u_materials[rt3.x];

        vec2 uv = (vec2(px) + 0.5) / vec2(u_viewport_size);
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = u_inv_proj * ndc;
        vec3 view_pos = vp.xyz / max(abs(vp.w), 1e-6);
        vec3 world_pos = (u_inv_view * vec4(view_pos, 1.0)).xyz;

        vec3 view_N = oct_decode(rt1.xy);
        vec3 N = safe_normalize(mat3(u_inv_view) * view_N, vec3(0.0, 1.0, 0.0));
        vec3 V = safe_normalize(u_eye_pos - world_pos, vec3(0.0, 0.0, 1.0));
        float NdotV = max(dot(N, V), 0.05);
        vec3 R = reflect(-V, N);

        vec3 albedo = rt0.rgb;
        float metallic = clamp(rt0.a, 0.0, 1.0);
        float roughness = clamp(rt1.z, 0.04, 1.0);
        float ao_mat = clamp(rt1.w, 0.0, 1.0);
        float coat_weight = clamp(rt2.x, 0.0, 1.0);
        float coat_rough = clamp(rt2.y, 0.04, 1.0);
        float specular_weight = max(rt2.w, 0.0);

        float eff_ior = (mat.metal_ior_spec_op.y > 0.99) ? mat.metal_ior_spec_op.y : 1.5;
        float f0_diel = pow((eff_ior - 1.0) / max(eff_ior + 1.0, 1.001), 2.0);
        vec3 F0 = mix(vec3(f0_diel) * mat.spec_col_nscale.rgb * specular_weight, albedo, metallic);

        // Turquin (2019) Multi-Scattering GGX energy compensation
        vec2 brdf_lut = textureLod(u_brdf_lut, vec2(NdotV, roughness), 0.0).rg;
        float E_ss = clamp(brdf_lut.r + brdf_lut.g, 0.05, 1.0);
        vec3 F0_ms = 1.0 + F0 * (1.0 / E_ss - 1.0);
        vec3 FssEss = F0 * brdf_lut.x + brdf_lut.y;
        vec3 F_ms = FssEss * F0_ms;

        // Clear Coat Fresnel
        float coat_ior = max(mat.coat_r_ior_sss_a.y, 1.0);
        float coat_f0 = pow((coat_ior - 1.0) / max(coat_ior + 1.0, 1.001), 2.0);
        vec3 coat_color = mat.coat_col_w.rgb;
        float F_coat_v = coat_f0 + (1.0 - coat_f0) * pow(1.0 - NdotV, 5.0);
        float base_coat_atten = 1.0 - coat_weight * F_coat_v;

        vec3 diff_irrad = vec3(0.0);
        vec3 spec_rad = vec3(0.0);
        vec3 coat_rad = vec3(0.0);

        if (u_lighting_mode == 1) {
            // Headlight mode (key + fill, linear physical scale)
            vec3 l_dir[2];
            vec3 l_col[2];
            l_dir[0] = V;
            l_col[0] = vec3(4.5);
            l_dir[1] = normalize(V + vec3(0.5, 0.8, 0.2));
            l_col[1] = vec3(2.4);
            for (int i = 0; i < 2; i++) {
                vec3 L = l_dir[i];
                vec3 H = safe_normalize(V + L, N);
                float NdotL = max(dot(N, L), 0.0);
                if (NdotL > 0.0) {
                    float D = DistributionGGX(N, H, roughness);
                    float G = GeometrySmith(N, V, L, roughness);
                    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                    vec3 spec = ((D * G * F) / max(4.0 * NdotV * NdotL, 1e-4)) * F0_ms;
                    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                    float sh = (i == 0 && u_enable_shadows == 1 && u_light_has_shadow[0] == 1)
                        ? sample_shadow_cs(0, world_pos, N, L, NdotL, vec2(px) + 0.5)
                        : 1.0;
                    if (u_enable_diffuse == 1) {
                        diff_irrad += (kD * base_coat_atten / PI) * l_col[i] * NdotL * sh;
                    }
                    if (u_enable_specular == 1) {
                        spec_rad += spec * base_coat_atten * l_col[i] * NdotL * sh;
                        if (coat_weight > 0.005) {
                            float Dc = DistributionGGX(N, H, coat_rough);
                            float Gc = GeometrySmith(N, V, L, coat_rough);
                            float Fc = coat_f0 + (1.0 - coat_f0) * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0);
                            float c_spec = (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL, 1e-4);
                            coat_rad += coat_color * (coat_weight * c_spec) * l_col[i] * NdotL * sh;
                        }
                    }
                }
            }
            if (u_enable_diffuse == 1) {
                diff_irrad += vec3(0.65) * (1.0 - metallic) * base_coat_atten;
            }
        } else if (u_has_authored_lights == 0) {
            vec3 L = safe_normalize(V + vec3(0.4, 0.7, 0.3), V);
            vec3 H = safe_normalize(V + L, N);
            float NdotL = max(dot(N, L), 0.0);
            float D = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);
            vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
            vec3 spec = ((D * G * F) / max(4.0 * NdotV * NdotL, 1e-4)) * F0_ms;
            vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
            float sh = (u_enable_shadows == 1 && u_light_has_shadow[0] == 1)
                ? sample_shadow_cs(0, world_pos, N, L, NdotL, vec2(px) + 0.5)
                : 1.0;
            if (u_enable_diffuse == 1) {
                diff_irrad += ((kD / PI) * vec3(4.8) * NdotL * sh + vec3(0.60) * (1.0 - metallic)) * base_coat_atten;
            }
            if (u_enable_specular == 1) {
                spec_rad += spec * base_coat_atten * vec3(4.8) * NdotL * sh;
            }
        } else {
            // Scene Lights from Clustered Light Grid
            float dome_shadow_vis = 1.0;
            int has_dome_shadow = 0;
            vec3 dome_L = vec3(0.0, 1.0, 0.0);

            int tx = clamp(px.x / 16, 0, u_cluster_dims.x - 1);
            int ty = clamp(px.y / 16, 0, u_cluster_dims.y - 1);
            vec4 c_vpn = u_inv_proj * vec4(0.0, 0.0, -1.0, 1.0);
            vec4 c_vpf = u_inv_proj * vec4(0.0, 0.0,  1.0, 1.0);
            float c_zn = max(abs(c_vpn.z / max(abs(c_vpn.w), 1e-6)), 1e-3);
            float c_zf = max(abs(c_vpf.z / max(abs(c_vpf.w), 1e-6)), c_zn * 1.1);
            float c_lin_z = linearize_z_cl(uv, depth);
            bool c_ortho = (abs(u_inv_proj[2][3]) < 1e-6);
            float slice_t = c_ortho
                ? clamp((c_lin_z - c_zn) / max(c_zf - c_zn, 1e-3), 0.0, 0.9999)
                : clamp(log(max(c_lin_z, c_zn) / c_zn) / log(max(c_zf / c_zn, 1.001)), 0.0, 0.9999);
            int tz = clamp(int(slice_t * float(u_cluster_dims.z)), 0, u_cluster_dims.z - 1);
            uint c_idx = uint((tz * u_cluster_dims.y + ty) * u_cluster_dims.x + tx);
            uvec2 grid_info = u_cluster_grid[c_idx];

            mat3 world_to_tan = mat3(1.0);
            if (u_use_ltc_lights == 1) {
                vec3 T1_ltc = safe_normalize(V - N * dot(V, N), vec3(1.0, 0.0, 0.0));
                vec3 T2_ltc = cross(N, T1_ltc);
                world_to_tan = transpose(mat3(T1_ltc, T2_ltc, N));
            }
            for (uint ci = 0u; ci < grid_info.y; ci++) {
                uint li = u_cluster_indices[grid_info.x + ci];
                GPULight lg = u_lights[li];
                float l_diff_m = max(lg.shcol_diff.w, 0.0);
                float l_spec_m = max(lg.spec_tex_ies_pad.x, 0.0);
                if ((u_enable_diffuse == 0 || l_diff_m <= 0.0) && (u_enable_specular == 0 || l_spec_m <= 0.0)) {
                    continue;
                }
                int ltype = int(lg.pos_type.w + 0.5);
                vec3 L = vec3(0.0, 1.0, 0.0);
                vec3 L_spec = L;
                float atten = 1.0;
                float emission_cos = 1.0;
                float win_atten = 1.0;

                if (ltype == 0) {
                    L = safe_normalize(-lg.dir_intensity.xyz, vec3(0.0, 1.0, 0.0));
                    L_spec = L;
                } else {
                    vec3 to_light_c = lg.pos_type.xyz - world_pos;
                    float dist_c = length(to_light_c);
                    float r_cut = light_cutoff_radius(lg, u_meters_per_unit);
                    if (r_cut <= 1e-5 || dist_c >= r_cut) continue;
                    float ext_l = light_extent(lg);
                    win_atten = light_window_atten(max(dist_c - ext_l, 0.0), max(r_cut - ext_l, 1e-4));
                    if (win_atten <= 1e-5) continue;

                    vec3 fwd = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                    if ((ltype == 2 || ltype == 3) && dot(world_pos - lg.pos_type.xyz, fwd) <= 0.0) {
                        continue;
                    }
                    float cos_theta = 1.0;
                    if (lg.color_cone.w < 179.9) {
                        vec3 p_to_l = safe_normalize(to_light_c, fwd);
                        cos_theta = dot(-p_to_l, fwd);
                        float outer_rad = radians(clamp(lg.color_cone.w, 0.1, 179.9));
                        float cos_outer = cos(outer_rad);
                        if (cos_theta <= cos_outer) continue;
                        float soft = clamp(lg.soft_sh_virt_pad.x, 0.0, 1.0);
                        float cos_inner = cos(outer_rad * (1.0 - soft));
                        emission_cos *= smoothstep(cos_outer, max(cos_inner, cos_outer + 0.0001), cos_theta);
                    }

                    if (ltype == 1) {
                        float r = max(lg.right_sx.w, 0.001);
                        L = to_light_c / max(dist_c, 0.0001);
                        vec3 center_to_ray = dot(to_light_c, R) * R - to_light_c;
                        vec3 closest_pt = to_light_c + center_to_ray * clamp(r / max(length(center_to_ray), 0.0001), 0.0, 1.0);
                        L_spec = safe_normalize(closest_pt, L);
                        float l_area = max(4.0 * PI * r * r, 0.005);
                        atten = 1.0 / (dist_c * dist_c + l_area * 0.25);
                    } else if (ltype == 2) {
                        vec3 r_axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                        vec3 u_axis = safe_normalize(lg.up_sy.xyz, vec3(0.0, 1.0, 0.0));
                        float hw = max(lg.right_sx.w * 0.5, 0.001);
                        float hh = max(lg.up_sy.w * 0.5, 0.001);
                        float cos_emit = dot(safe_normalize(-to_light_c, fwd), fwd);
                        if (cos_emit <= 0.0) continue;
                        emission_cos *= cos_emit;
                        float px_r = clamp(dot(-to_light_c, r_axis), -hw, hw);
                        float py_r = clamp(dot(-to_light_c, u_axis), -hh, hh);
                        vec3 pt_diff = lg.pos_type.xyz + r_axis * px_r + u_axis * py_r;
                        vec3 to_pt_diff = pt_diff - world_pos;
                        float dist = length(to_pt_diff);
                        L = to_pt_diff / max(dist, 0.0001);
                        float denom_r = dot(R, -fwd);
                        vec3 pt_spec = pt_diff;
                        if (abs(denom_r) > 0.0001) {
                            float t_hit = dot(lg.pos_type.xyz - world_pos, -fwd) / denom_r;
                            if (t_hit > 0.0) {
                                vec3 hit_p = world_pos + R * t_hit;
                                pt_spec = lg.pos_type.xyz
                                    + r_axis * clamp(dot(hit_p - lg.pos_type.xyz, r_axis), -hw, hw)
                                    + u_axis * clamp(dot(hit_p - lg.pos_type.xyz, u_axis), -hh, hh);
                            }
                        }
                        L_spec = safe_normalize(pt_spec - world_pos, L);
                        float l_area = max(lg.right_sx.w * lg.up_sy.w, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else if (ltype == 3) {
                        vec3 r_axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                        vec3 u_axis = safe_normalize(lg.up_sy.xyz, vec3(0.0, 1.0, 0.0));
                        float r = max(lg.right_sx.w, 0.001);
                        float cos_emit = dot(safe_normalize(-to_light_c, fwd), fwd);
                        if (cos_emit <= 0.0) continue;
                        emission_cos *= cos_emit;
                        vec2 lp_d = vec2(dot(-to_light_c, r_axis), dot(-to_light_c, u_axis));
                        float lp_len = length(lp_d);
                        if (lp_len > r) lp_d = (lp_d / lp_len) * r;
                        vec3 pt_diff = lg.pos_type.xyz + r_axis * lp_d.x + u_axis * lp_d.y;
                        vec3 to_pt_diff = pt_diff - world_pos;
                        float dist = length(to_pt_diff);
                        L = to_pt_diff / max(dist, 0.0001);
                        float denom_d = dot(R, -fwd);
                        vec3 pt_spec = pt_diff;
                        if (abs(denom_d) > 0.0001) {
                            float t_hit = dot(lg.pos_type.xyz - world_pos, -fwd) / denom_d;
                            if (t_hit > 0.0) {
                                vec3 hit_p = world_pos + R * t_hit;
                                vec2 h_lp = vec2(dot(hit_p - lg.pos_type.xyz, r_axis), dot(hit_p - lg.pos_type.xyz, u_axis));
                                float h_len = length(h_lp);
                                if (h_len > r) h_lp = (h_lp / h_len) * r;
                                pt_spec = lg.pos_type.xyz + r_axis * h_lp.x + u_axis * h_lp.y;
                            }
                        }
                        L_spec = safe_normalize(pt_spec - world_pos, L);
                        float l_area = max(PI * r * r, 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.5);
                    } else {
                        vec3 axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                        float hlen = max(lg.up_sy.w * 0.5, 0.001);
                        float t_seg = clamp(dot(world_pos - lg.pos_type.xyz, axis), -hlen, hlen);
                        vec3 pt_diff = lg.pos_type.xyz + axis * t_seg;
                        vec3 to_pt = pt_diff - world_pos;
                        float dist = length(to_pt);
                        L = to_pt / max(dist, 0.0001);

                        vec3 p0 = lg.pos_type.xyz - axis * hlen;
                        vec3 d_seg = axis * (hlen * 2.0);
                        vec3 w0 = p0 - world_pos;
                        float a_dot = dot(d_seg, d_seg);
                        float b_dot = dot(d_seg, R);
                        float c_dot = dot(R, R);
                        float d_val = dot(d_seg, w0);
                        float e_val = dot(R, w0);
                        float denom_c = a_dot * c_dot - b_dot * b_dot;
                        float s_cyl = 0.5;
                        if (abs(denom_c) > 0.0001) {
                            s_cyl = clamp((b_dot * e_val - c_dot * d_val) / denom_c, 0.0, 1.0);
                        }
                        L_spec = safe_normalize((p0 + d_seg * s_cyl) - world_pos, L);

                        float r_cyl = max(lg.right_sx.w, 0.001);
                        float l_area = max(2.0 * PI * r_cyl * max(lg.up_sy.w, 0.01), 0.005);
                        atten = 1.0 / (dist * dist + l_area * 0.25);
                    }
                }

                vec3 l_shaping_tint = vec3(1.0);
                if (ltype > 0) {
                    vec3 spot_dir = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                    vec3 p_to_l = safe_normalize(lg.pos_type.xyz - world_pos, spot_dir);
                    float cos_theta_s = dot(-p_to_l, spot_dir);
                    if (lg.soft_sh_virt_pad.w > 1e-4) {
                        float fw = pow(max(cos_theta_s, 0.0), lg.soft_sh_virt_pad.w);
                        l_shaping_tint *= mix(lg.focus_tint_pad.rgb, vec3(1.0), fw);
                    }
                    if (u_has_ies_lut == 1 && u_ies_count > 0 && lg.spec_tex_ies_pad.z >= 0.0) {
                        float ang_u = clamp(acos(clamp(cos_theta_s, -1.0, 1.0)) / PI, 0.0, 1.0);
                        float row_v = (floor(lg.spec_tex_ies_pad.z + 0.5) + 0.5) / float(u_ies_count);
                        emission_cos *= max(textureLod(u_ies_lut, vec2(ang_u, row_v), 0.0).r, 0.0);
                    }
                }
                if (emission_cos <= 1e-5) continue;
                if (ltype == 2 && u_has_rect_tex_array == 1 && lg.spec_tex_ies_pad.y >= 0.0) {
                    vec3 r_axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                    vec3 u_axis = safe_normalize(lg.up_sy.xyz, vec3(0.0, 1.0, 0.0));
                    vec3 to_l = lg.pos_type.xyz - world_pos;
                    vec2 rect_uv = vec2(
                        clamp(dot(-to_l, r_axis) / max(lg.right_sx.w, 1e-4) + 0.5, 0.02, 0.98),
                        clamp(dot(-to_l, u_axis) / max(lg.up_sy.w, 1e-4) + 0.5, 0.02, 0.98)
                    );
                    float dist_l = length(to_l);
                    float tex_lod = clamp(log2(max(dist_l / max(max(lg.right_sx.w, lg.up_sy.w), 0.01), 1.0)) * 1.5, 0.0, 5.0);
                    l_shaping_tint *= max(textureLod(u_rect_tex_array, vec3(rect_uv, floor(lg.spec_tex_ies_pad.y + 0.5)), tex_lod).rgb, vec3(0.0));
                }

                float NdotL = max(dot(N, L), 0.0);
                float NdotL_spec = max(dot(N, L_spec), 0.0);
                if ((u_use_ltc_lights == 0 || (ltype != 2 && ltype != 3)) && NdotL <= 0.0 && NdotL_spec <= 0.0) {
                    continue;
                }
                int sh_slot = int(round(lg.soft_sh_virt_pad.y));
                float sh_raw = (sh_slot >= 0 && sh_slot < 4 && u_enable_shadows == 1 && u_light_has_shadow[sh_slot] == 1)
                    ? sample_shadow_cs(sh_slot, world_pos, N, L, NdotL, vec2(px) + 0.5)
                    : 1.0;
                vec3 sh_col = (sh_slot >= 0 && sh_slot < 4 && u_enable_shadows == 1 && u_light_has_shadow[sh_slot] == 1)
                    ? mix(lg.shcol_diff.rgb, vec3(1.0), sh_raw)
                    : vec3(1.0);
                if (sh_slot >= 0 && u_enable_shadows == 1 && lg.soft_sh_virt_pad.z > 0.5) {
                    dome_shadow_vis = min(dome_shadow_vis, sh_raw);
                    has_dome_shadow = 1;
                    dome_L = L;
                }

                if (u_use_ltc_lights == 1 && (ltype == 2 || ltype == 3)) {
                    vec3 fwd = safe_normalize(lg.dir_intensity.xyz, vec3(0.0, -1.0, 0.0));
                    vec3 r_axis = safe_normalize(lg.right_sx.xyz, vec3(1.0, 0.0, 0.0));
                    vec3 u_axis = safe_normalize(lg.up_sy.xyz, vec3(0.0, 1.0, 0.0));
                    float hw = 0.001;
                    float hh = 0.001;
                    float l_area = 1.0;
                    if (ltype == 2) {
                        hw = max(lg.right_sx.w * 0.5, 0.001);
                        hh = max(lg.up_sy.w * 0.5, 0.001);
                        l_area = max(lg.right_sx.w * lg.up_sy.w, 1e-4);
                    } else {
                        float r = max(lg.right_sx.w, 0.001);
                        // Equal-area square half-extent sqrt(pi)/2 * r (zero array spills)
                        hw = r * 0.8862269;
                        hh = hw;
                        l_area = max(PI * r * r, 1e-4);
                    }
                    vec3 c0 = world_to_tan * ((lg.pos_type.xyz - r_axis * hw - u_axis * hh) - world_pos);
                    vec3 c1 = world_to_tan * ((lg.pos_type.xyz + r_axis * hw - u_axis * hh) - world_pos);
                    vec3 c2 = world_to_tan * ((lg.pos_type.xyz + r_axis * hw + u_axis * hh) - world_pos);
                    vec3 c3 = world_to_tan * ((lg.pos_type.xyz - r_axis * hw + u_axis * hh) - world_pos);

                    float spot_cone = 1.0;
                    if (lg.color_cone.w < 179.9) {
                        vec3 p_to_l = safe_normalize(lg.pos_type.xyz - world_pos, fwd);
                        float cos_theta = dot(-p_to_l, fwd);
                        float outer_rad = radians(clamp(lg.color_cone.w, 0.1, 179.9));
                        float cos_outer = cos(outer_rad);
                        float cos_inner = cos(outer_rad * (1.0 - clamp(lg.soft_sh_virt_pad.x, 0.0, 1.0)));
                        spot_cone = smoothstep(cos_outer, max(cos_inner, cos_outer + 0.0001), cos_theta);
                    }
                    if (u_has_ies_lut == 1 && u_ies_count > 0 && lg.spec_tex_ies_pad.z >= 0.0) {
                        vec3 p_to_l = safe_normalize(lg.pos_type.xyz - world_pos, fwd);
                        float cos_theta = dot(-p_to_l, fwd);
                        float ang_u = clamp(acos(clamp(cos_theta, -1.0, 1.0)) / PI, 0.0, 1.0);
                        float row_v = (floor(lg.spec_tex_ies_pad.z + 0.5) + 0.5) / float(u_ies_count);
                        spot_cone *= max(textureLod(u_ies_lut, vec2(ang_u, row_v), 0.0).r, 0.0);
                    }
                    vec2 ltc_uv = vec2(roughness, sqrt(clamp(1.0 - NdotV, 0.0, 1.0))) * (63.0 / 64.0) + (0.5 / 64.0);
                    vec4 t1 = textureLod(u_ltc1_tex, ltc_uv, 0.0);
                    vec4 t2 = textureLod(u_ltc2_tex, ltc_uv, 0.0);
                    mat3 Minv = mat3(
                        vec3(t1.x, 0.0, t1.z),
                        vec3(0.0,  1.0, 0.0),
                        vec3(t1.y, 0.0, t1.w)
                    );
                    vec3 ltc_rad = lg.color_cone.rgb * l_shaping_tint * ((lg.dir_intensity.w / max(l_area, 1e-4)) * PI * spot_cone * win_atten) * sh_col;
                    if (u_enable_diffuse == 1 && l_diff_m > 0.0) {
                        float ltc_diff = ltc_evaluate_quad(mat3(1.0), c0, c1, c2, c3);
                        vec3 kD_ltc = max(vec3(1.0) - fresnelSchlickRoughness(NdotV, F0, roughness), vec3(0.0)) * (1.0 - metallic);
                        diff_irrad += kD_ltc * base_coat_atten * ltc_diff * ltc_rad * l_diff_m;
                    }
                    if (u_enable_specular == 1 && l_spec_m > 0.0) {
                        float ltc_spec = ltc_evaluate_quad(Minv, c0, c1, c2, c3);
                        vec3 schlick_ltc = max(F0 * t2.x + (vec3(1.0) - F0) * t2.y, vec3(0.0));
                        spec_rad += schlick_ltc * F0_ms * ltc_spec * base_coat_atten * ltc_rad * l_spec_m;
                        if (coat_weight > 0.005) {
                            vec2 c_uv = vec2(coat_rough, sqrt(clamp(1.0 - NdotV, 0.0, 1.0))) * (63.0 / 64.0) + (0.5 / 64.0);
                            vec4 ct1 = textureLod(u_ltc1_tex, c_uv, 0.0);
                            vec4 ct2 = textureLod(u_ltc2_tex, c_uv, 0.0);
                            mat3 cMinv = mat3(
                                vec3(ct1.x, 0.0, ct1.z),
                                vec3(0.0,   1.0, 0.0),
                                vec3(ct1.y, 0.0, ct1.w)
                            );
                            float c_ltc = ltc_evaluate_quad(cMinv, c0, c1, c2, c3);
                            float c_f = coat_f0 * ct2.x + (1.0 - coat_f0) * ct2.y;
                            coat_rad += coat_color * (coat_weight * max(c_f, 0.0) * c_ltc) * ltc_rad * l_spec_m;
                        }
                    }
                } else if (NdotL > 0.0 || NdotL_spec > 0.0) {
                    vec3 H = safe_normalize(V + L_spec, N);
                    float D = DistributionGGX(N, H, roughness);
                    float G = GeometrySmith(N, V, L_spec, roughness);
                    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
                    vec3 spec = ((D * G * F) / max(4.0 * NdotV * NdotL_spec, 1e-4)) * F0_ms;
                    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
                    vec3 sh_eff = sh_col * smoothstep(0.0, 0.22, NdotL);
                    vec3 flux = lg.color_cone.rgb * l_shaping_tint * (lg.dir_intensity.w * PI * atten * emission_cos * win_atten) * sh_eff;
                    if (u_enable_diffuse == 1 && l_diff_m > 0.0) {
                        diff_irrad += (kD * base_coat_atten / PI) * flux * NdotL * l_diff_m;
                    }
                    if (u_enable_specular == 1 && l_spec_m > 0.0) {
                        spec_rad += spec * base_coat_atten * flux * NdotL_spec * l_spec_m;
                        if (coat_weight > 0.005) {
                            float Dc = DistributionGGX(N, H, coat_rough);
                            float Gc = GeometrySmith(N, V, L_spec, coat_rough);
                            float Fc = coat_f0 + (1.0 - coat_f0) * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0);
                            float c_spec = (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL_spec, 1e-4);
                            coat_rad += coat_color * (coat_weight * c_spec) * flux * NdotL_spec * l_spec_m;
                        }
                    }
                }
            }

            // Physical DomeLight IBL (1:1 energy parity with RTX - zero arbitrary 0.40/0.45 hacks!)
            if (u_has_dome_light != 0 && u_dome_intensity > 1e-5) {
                vec3 ambient_tint = u_dome_color * u_dome_intensity;
                vec3 F_ibl = fresnelSchlickRoughness(NdotV, F0, roughness);
                vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                float ibl_occ = (u_enable_shadows == 1 && has_dome_shadow == 1) ? mix(0.55, 1.0, dome_shadow_vis) : 1.0;

                float center_z = linearize_z_cl(uv, depth);
                vec3 diff_N = N;
                vec3 ao_diff_mb = vec3(1.0);
                float ao_spec = 1.0;
                float ao_coat_spec = 1.0;
                if (u_use_gtao == 1) {
                    vec4 gtao_val = sample_bilateral_halfres(u_gtao_tex, uv, center_z);
                    float ao_vis = clamp(gtao_val.a, 0.0, 1.0);
                    vec3 bent_N = safe_normalize(mat3(u_inv_view) * gtao_val.rgb, N);
                    diff_N = safe_normalize(mix(bent_N, N, ao_vis), N);
                    ao_diff_mb = gtao_multi_bounce(ao_vis, albedo);
                    if (u_enable_specular_occlusion == 1) {
                        ao_spec = clamp(pow(NdotV + ao_vis, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao_vis, 0.0, 1.0);
                        ao_coat_spec = clamp(pow(NdotV + ao_vis, exp2(-16.0 * coat_rough - 1.0)) - 1.0 + ao_vis, 0.0, 1.0);
                    } else {
                        ao_spec = mix(1.0, ao_vis, 0.35 * roughness);
                        ao_coat_spec = mix(1.0, ao_vis, 0.35 * coat_rough);
                    }
                }

                vec4 ssr_val = (u_use_ssr == 1) ? textureLod(u_ssr_tex, uv, 0.0) : vec4(0.0);
                vec4 ssgi_val = (u_use_ssgi == 1) ? sample_bilateral_halfres(u_ssgi_tex, uv, center_z) : vec4(0.0);
                float ssr_conf = clamp(ssr_val.a, 0.0, 1.0);
                float ssgi_frac = clamp(ssgi_val.a, 0.0, 1.0);
                vec3 ssgi_rad = max(ssgi_val.rgb, vec3(0.0)) * max(u_ssgi_intensity, 0.0);

                if (u_has_dome_ibl == 1) {
                    vec3 rot_N = u_dome_rot_mat * diff_N;
                    vec3 rot_R = u_dome_rot_mat * R;
                    vec3 sh_irrad = eval_sh_l2_irradiance(rot_N, u_sh_coeffs);
                    vec3 prefilter = textureLod(u_prefilter_cube, rot_R, roughness * u_prefilter_max_mip).rgb;
                    if (u_enable_diffuse == 1) {
                        vec3 diff_ibl_term = ambient_tint * (sh_irrad / PI) * ao_diff_mb;
                        vec3 diff_indirect = (u_use_ssgi == 1)
                            ? (ssgi_rad + (1.0 - ssgi_frac) * diff_ibl_term)
                            : diff_ibl_term;
                        diff_irrad += kD_ibl * diff_indirect * base_coat_atten * ibl_occ * ao_mat;
                    }
                    if (u_enable_specular == 1) {
                        vec3 ibl_spec_term = ambient_tint * prefilter * ao_spec;
                        vec3 spec_indirect = (u_use_ssr == 1)
                            ? mix(ibl_spec_term, ssr_val.rgb, ssr_conf)
                            : ibl_spec_term;
                        spec_rad += spec_indirect * F_ms * base_coat_atten * ao_mat;
                        if (coat_weight > 0.005) {
                            vec2 coat_brdf = textureLod(u_brdf_lut, vec2(NdotV, coat_rough), 0.0).rg;
                            vec3 coat_pre = textureLod(u_prefilter_cube, rot_R, coat_rough * u_prefilter_max_mip).rgb;
                            float F_coat_spec = coat_f0 * coat_brdf.x + coat_brdf.y;
                            coat_rad += ambient_tint * coat_pre * coat_color * (coat_weight * F_coat_spec) * ao_mat * ao_coat_spec;
                        }
                    }
                } else {
                    // Uniform DomeLight: integral of L=1 over hemisphere is PI irradiance -> albedo*(1/PI)*PI
                    if (u_enable_diffuse == 1) {
                        vec3 diff_ibl_term = ambient_tint * ao_diff_mb;
                        vec3 diff_indirect = (u_use_ssgi == 1)
                            ? (ssgi_rad + (1.0 - ssgi_frac) * diff_ibl_term)
                            : diff_ibl_term;
                        diff_irrad += kD_ibl * diff_indirect * base_coat_atten * ibl_occ * ao_mat;
                    }
                    if (u_enable_specular == 1) {
                        vec3 ibl_spec_term = ambient_tint * ao_spec;
                        vec3 spec_indirect = (u_use_ssr == 1)
                            ? mix(ibl_spec_term, ssr_val.rgb, ssr_conf)
                            : ibl_spec_term;
                        spec_rad += spec_indirect * F_ms * base_coat_atten * ao_mat;
                        if (coat_weight > 0.005) {
                            vec2 coat_brdf = textureLod(u_brdf_lut, vec2(NdotV, coat_rough), 0.0).rg;
                            float F_coat_spec = coat_f0 * coat_brdf.x + coat_brdf.y;
                            coat_rad += ambient_tint * coat_color * (coat_weight * F_coat_spec) * ao_mat * ao_coat_spec;
                        }
                    }
                }
            } else {
                vec3 ao_fallback = (u_use_gtao == 1)
                    ? gtao_multi_bounce(clamp(textureLod(u_gtao_tex, uv, 0.0).a, 0.0, 1.0), albedo)
                    : vec3(1.0);
                if (u_enable_diffuse == 1) {
                    vec3 base_amb = vec3(0.015) * ao_fallback;
                    if (u_use_ssgi == 1) {
                        vec4 ssgi_val = textureLod(u_ssgi_tex, uv, 0.0);
                        diff_irrad += (max(ssgi_val.rgb, vec3(0.0)) * max(u_ssgi_intensity, 0.0) + (1.0 - clamp(ssgi_val.a, 0.0, 1.0)) * base_amb) * (1.0 - metallic) * base_coat_atten * ao_mat;
                    } else {
                        diff_irrad += base_amb * (1.0 - metallic);
                    }
                }
                if (u_enable_specular == 1 && u_use_ssr == 1) {
                    vec4 ssr_val = textureLod(u_ssr_tex, uv, 0.0);
                    spec_rad += max(ssr_val.rgb, vec3(0.0)) * clamp(ssr_val.a, 0.0, 1.0) * F_ms * base_coat_atten * ao_mat;
                }
            }
        }

        imageStore(u_out_diff_irrad, px, vec4(clamp(diff_irrad, vec3(0.0), vec3(65000.0)), 1.0));
        vec4 prev_se = imageLoad(u_out_spec_emissive, px);
        vec3 total_se = prev_se.rgb + spec_rad + coat_rad;
        imageStore(u_out_spec_emissive, px, vec4(clamp(total_se, vec3(0.0), vec3(65000.0)), 1.0));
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
        prog = _compile_cs_program(self.CS_CODE, "ClusteredLightingComputeShader")
        if not prog:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        names = [
            "u_gbuf_rt0", "u_gbuf_rt1", "u_gbuf_rt2", "u_gbuf_rt3_id", "u_gbuf_depth",
            "u_prefilter_cube", "u_brdf_lut", "u_shadow_atlas", "u_gtao_tex", "u_use_gtao", "u_enable_specular_occlusion",
            "u_ltc1_tex", "u_ltc2_tex", "u_use_ltc_lights",
            "u_ssr_tex", "u_use_ssr", "u_ssgi_tex", "u_use_ssgi", "u_ssgi_intensity",
            "u_rect_tex_array", "u_has_rect_tex_array", "u_ies_lut", "u_has_ies_lut", "u_ies_count",
            "u_viewport_size", "u_cluster_dims", "u_inv_proj", "u_inv_view", "u_eye_pos",
            "u_lighting_mode", "u_has_authored_lights", "u_num_lights", "u_meters_per_unit",
            "u_enable_diffuse", "u_enable_specular", "u_enable_shadows",
            "u_has_dome_light", "u_has_dome_ibl", "u_dome_color", "u_dome_intensity",
            "u_dome_rot_mat", "u_prefilter_max_mip", "u_sh_coeffs",
            "u_shadow_pcf_radius", "u_shadow_normal_bias", "u_shadow_atlas_size", "u_shadow_mode", "u_interactive_fast", "u_shadow_frame_jitter",
        ]
        self.locs = {n: GL.glGetUniformLocation(prog, n) for n in names}
        for i in range(4):
            self.locs[f"u_light_vp[{i}]"] = GL.glGetUniformLocation(prog, f"u_light_vp[{i}]")
            self.locs[f"u_light_has_shadow[{i}]"] = GL.glGetUniformLocation(prog, f"u_light_has_shadow[{i}]")
            self.locs[f"u_light_is_dome_virtual[{i}]"] = GL.glGetUniformLocation(prog, f"u_light_is_dome_virtual[{i}]")
            self.locs[f"u_shadow_world_texel[{i}]"] = GL.glGetUniformLocation(prog, f"u_shadow_world_texel[{i}]")
            self.locs[f"u_shadow_tile_offsets[{i}]"] = GL.glGetUniformLocation(prog, f"u_shadow_tile_offsets[{i}]")
            self.locs[f"u_shadow_pcss_params[{i}]"] = GL.glGetUniformLocation(prog, f"u_shadow_pcss_params[{i}]")
        GL.glUseProgram(prog)
        for u_name, unit in (
            ("u_gbuf_rt0", 0),
            ("u_gbuf_rt1", 1),
            ("u_gbuf_rt2", 2),
            ("u_gbuf_rt3_id", 3),
            ("u_gbuf_depth", 4),
            ("u_prefilter_cube", 5),
            ("u_brdf_lut", 6),
            ("u_shadow_atlas", 7),
            ("u_gtao_tex", 8),
            ("u_ltc1_tex", 9),
            ("u_ltc2_tex", 10),
            ("u_ssr_tex", 11),
            ("u_ssgi_tex", 12),
            ("u_rect_tex_array", 13),
            ("u_ies_lut", 14),
        ):
            loc = self.locs.get(u_name, -1)
            if loc != -1:
                GL.glUniform1i(loc, unit)
        GL.glUseProgram(0)
