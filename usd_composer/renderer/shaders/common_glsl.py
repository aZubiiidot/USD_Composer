"""Shared GLSL utility snippets for color management, safe vector math, and BRDF."""

from __future__ import annotations


GLSL_COLOR_MATRICES = """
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
"""

GLSL_SAFE_MATH = """
    vec3 safe_normalize(vec3 v, vec3 fallback) {
        float l2 = dot(v, v);
        if (l2 > 1e-12) {
            return v * inversesqrt(l2);
        }
        return fallback;
    }

    vec3 safe_pow(vec3 x, vec3 e) {
        return pow(max(x, vec3(1e-6)), e);
    }

    float safe_pow_s(float x, float e) {
        return pow(max(x, 1e-6), e);
    }

    // Maps local dome ray direction (+Z front center, +Y up) to equirectangular/probe UVs.
    // fmt: 0=latlong, 1=mirroredBall, 2=angular
    vec2 dome_dir_to_uv(vec3 r_dir, int fmt) {
        const float d_pi = 3.14159265359;
        if (fmt == 1) {
            float denom = sqrt(max(2.0 * (1.0 + r_dir.z), 1e-6));
            vec2 m = vec2(-r_dir.x, r_dir.y) / denom;
            return clamp(vec2(0.5) + m * 0.5, vec2(0.0005), vec2(0.9995));
        }
        if (fmt == 2) {
            float theta = acos(clamp(r_dir.z, -1.0, 1.0));
            float r = (theta / d_pi) * 0.5;
            vec2 p = vec2(-r_dir.x, r_dir.y);
            float plen = length(p);
            vec2 dir2d = (plen > 1e-6) ? (p / plen) : vec2(0.0);
            return clamp(vec2(0.5) + dir2d * r, vec2(0.0005), vec2(0.9995));
        }
        float len2 = length(r_dir.xz);
        float phi = (len2 > 1e-6) ? atan(-r_dir.x, r_dir.z) : 0.0;
        float theta = asin(clamp(r_dir.y, -1.0, 1.0));
        return vec2(phi / (2.0 * d_pi) + 0.5, theta / d_pi + 0.5);
    }

    float safe_atan2(float y, float x) {
        if (abs(x) < 1e-6 && abs(y) < 1e-6) {
            return 0.0;
        }
        return atan(y, x);
    }
"""

GLSL_DISPLAY_TRANSFORMS = """
    vec3 linear_to_srgb(vec3 c) {
        vec3 sc = max(c, vec3(0.0));
        vec3 c_lo = sc * 12.92;
        vec3 c_hi = 1.055 * pow(max(sc, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
        return clamp(mix(c_lo, c_hi, step(vec3(0.0031308), sc)), 0.0, 1.0);
    }

    vec3 linear_to_rec1886(vec3 c) {
        return clamp(pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)), 0.0, 1.0);
    }

    vec3 ACEScg_to_sRGB(vec3 color) {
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
            return pow(max(col, vec3(1e-6)), vec3(2.2));
        } else if (u_dome_colorspace == 2) {
            return max(M_ACEScg_to_Rec709 * col, vec3(0.0));
        } else if (u_dome_colorspace == 3) {
            return max(M_ACES2065_to_Rec709 * col, vec3(0.0));
        }
        return col;
    }

    vec3 apply_viewport_display_transform(vec3 color) {
        if (u_ocio_enabled == 0 || u_view_mode == 2) {
            return clamp(color, 0.0, 1.0);
        }
        if (u_has_ocio_lut == 1) {
            return apply_ocio_lut(color);
        }
        if (u_view_mode == 0) {
            vec3 sdr_srgb = ACEScg_to_sRGB(color);
            if (u_display_mode == 1) {
                vec3 lin_sdr = pow(max(sdr_srgb, vec3(1e-6)), vec3(2.2));
                return linear_to_srgb(M_Rec709_to_P3 * lin_sdr);
            } else if (u_display_mode == 2) {
                vec3 lin_sdr = pow(max(sdr_srgb, vec3(1e-6)), vec3(2.2));
                return linear_to_rec1886(lin_sdr);
            }
            return sdr_srgb;
        }
        if (u_view_mode == 1) {
            return apply_display_eotf(color);
        }
        return clamp(color, 0.0, 1.0);
    }
"""

GLSL_DIELECTRIC_AND_SSS_HELPERS = """
    // Exact unpolarized dielectric Fresnel reflectance (handles TIR and eta > 1 or < 1).
    float fresnel_dielectric(float cos_theta_i, float eta) {
        float c = clamp(cos_theta_i, -1.0, 1.0);
        if (c < 0.0) {
            eta = 1.0 / max(eta, 1e-4);
            c = -c;
        }
        float sin2_t = eta * eta * max(0.0, 1.0 - c * c);
        if (sin2_t >= 1.0) {
            return 1.0; // Total Internal Reflection
        }
        float cos_t = sqrt(max(0.0, 1.0 - sin2_t));
        float r_par = (c - eta * cos_t) / max(c + eta * cos_t, 1e-5);
        float r_perp = (eta * c - cos_t) / max(eta * c + cos_t, 1e-5);
        return clamp(0.5 * (r_par * r_par + r_perp * r_perp), 0.0, 1.0);
    }

    // Chiang et al. (2016) / Van de Hulst mapping from surface diffuse SSS albedo A -> single-scatter alpha.
    vec3 chiang_single_scatter_albedo(vec3 A) {
        vec3 Ac = clamp(A, vec3(0.0), vec3(0.999));
        return clamp(
            vec3(1.0) - exp(-5.09406 * Ac + 2.61188 * Ac * Ac - 4.31805 * Ac * Ac * Ac),
            vec3(0.0),
            vec3(0.995)
        );
    }

    // Henyey-Greenstein phase sampling for volumetric random-walk SSS.
    vec3 sample_henyey_greenstein(vec3 wi, float g, vec2 xi) {
        float cos_t;
        if (abs(g) < 1e-3) {
            cos_t = 1.0 - 2.0 * xi.x;
        } else {
            float g2 = g * g;
            float sq = (1.0 - g2) / max(1.0 - g + 2.0 * g * xi.x, 1e-5);
            cos_t = clamp((1.0 + g2 - sq * sq) / (2.0 * g), -1.0, 1.0);
        }
        float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        float phi = 2.0 * 3.14159265359 * xi.y;
        vec3 w = normalize(wi);
        vec3 up = (abs(w.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 t = normalize(cross(up, w));
        vec3 b = cross(w, t);
        return normalize(t * (cos(phi) * sin_t) + b * (sin(phi) * sin_t) + w * cos_t);
    }
"""

GLSL_OCTAHEDRAL = """
    vec2 oct_wrap(vec2 v) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        return (1.0 - abs(v.yx)) * s;
    }

    vec2 oct_encode(vec3 n) {
        n /= (abs(n.x) + abs(n.y) + abs(n.z) + 1e-8);
        n.xy = n.z >= 0.0 ? n.xy : oct_wrap(n.xy);
        return n.xy * 0.5 + 0.5;
    }

    vec3 oct_decode(vec2 f) {
        f = f * 2.0 - 1.0;
        vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
        float t = clamp(-n.z, 0.0, 1.0);
        n.x += (n.x >= 0.0) ? -t : t;
        n.y += (n.y >= 0.0) ? -t : t;
        return normalize(n);
    }
"""

GLSL_MATERIAL_LIGHT_STRUCTS = """
    struct GPUMaterial {
        vec4 base_rough;        // rgb = base_color*weight, w = roughness
        vec4 metal_ior_spec_op; // x = metallic, y = ior, z = specular_weight, w = opacity
        vec4 spec_col_nscale;   // rgb = specular_color, w = normal_scale
        vec4 coat_col_w;        // rgb = coat_color, w = coat_weight
        vec4 coat_r_ior_sss_a;  // x = coat_roughness, y = coat_ior, z = subsurface, w = sss_anisotropy
        vec4 sss_col_trans;     // rgb = subsurface_color, w = transmission
        vec4 trans_col_em_w;    // rgb = transmission_color, w = emission_weight
        vec4 em_col_bgamma;     // rgb = emission_color, w = base_gamma
        vec4 base_remap;
        vec4 rough_remap;
        vec4 rgamma_td_sradxy;  // x = rough_gamma, y = transmission_depth, zw = sss_radius.xy
        vec4 sss_radz_pad;      // x = sss_radius.z
        ivec4 tex0;             // diff_layer, norm_layer, rough_layer, metal_layer
        ivec4 tex1;             // op_layer, emissive_layer, flags_int, diffuse_colorspace_int
        ivec4 udim0;            // diff_udim_off, norm_udim_off, rough_udim_off, metal_udim_off (-1 = non-UDIM)
        ivec4 udim1;            // op_udim_off, emissive_udim_off, orm_mask_flags, pad
        vec4 uv_xform0;         // xy = translate, zw = scale
        vec4 uv_xform1;         // x = rotate_deg, yzw = pad
        ivec4 proc3d_cfg;       // x = mode (0=none,1=Perlin,2=Cell,3=Worley,4=Fractal,5=Noise3D_RGB,6=Triplanar), y = chan_mask, z = flags(b0=clamp,b1=solid), w = octaves
        vec4 proc3d_freq;       // xyz = freq, w = jitter
        vec4 proc3d_offset;     // xyz = offset, w = lacunarity
        vec4 proc3d_amp;        // xyz = amplitude, w = diminish
        vec4 proc3d_range;      // x = pivot, y = outmin, z = outmax, w = blend_or_bumpscale
        ivec4 proc3d_tri_tex;   // x = filex_layer, y = filey_layer, z = filez_layer, w = upaxis(0=X,1=Y,2=Z)
    };

    struct GPULight {
        vec4 pos_type;          // xyz = position, w = light_type (0=Distant,1=Sphere,2=Rect,3=Disk,4=Cylinder)
        vec4 dir_intensity;     // xyz = direction, w = intensity
        vec4 right_sx;          // xyz = right, w = size.x
        vec4 up_sy;             // xyz = up, w = size.y
        vec4 color_cone;        // rgb = color, w = cone_angle
        vec4 soft_sh_virt_pad;  // x = cone_softness, y = shadow_slot (-1 if none), z = is_dome_virtual, w = cone_focus
        vec4 shcol_diff;        // rgb = shadow_color, w = diffuse_mult
        vec4 spec_tex_ies_pad;  // x = specular_mult, y = rect_tex_layer (-1 if none), z = angle_deg_or_ies_slot, w = treat_flags
        vec4 focus_tint_pad;    // rgb = focus_tint, w = unused
    };

    float light_extent(GPULight lg) {
        int lt = int(lg.pos_type.w + 0.5);
        if (lt == 1 || lt == 3) return max(lg.right_sx.w, 0.0);
        if (lt == 2) return 0.5 * length(vec2(max(lg.right_sx.w, 0.0), max(lg.up_sy.w, 0.0)));
        if (lt == 4) return 0.5 * max(lg.up_sy.w, 0.0) + max(lg.right_sx.w, 0.0);
        return 0.0;
    }

    float light_cutoff_radius(GPULight lg, float mpu) {
        int lt = int(lg.pos_type.w + 0.5);
        if (lt == 0) return 1e9;
        float eff_mpu = max(mpu, 1e-4);
        float max_c = max(max(lg.color_cone.r, lg.color_cone.g), lg.color_cone.b);
        float power = max(max_c * lg.dir_intensity.w, 0.0);
        if (power <= 1e-7) return 0.0;
        float ext = light_extent(lg);
        float r_phot = clamp(sqrt(power / 0.03), 0.35 / eff_mpu, 250.0 / eff_mpu);
        return r_phot + ext;
    }

    float light_window_atten(float dist_to_surf, float r_phot) {
        if (r_phot <= 1e-5) return 0.0;
        float ratio = clamp(dist_to_surf / r_phot, 0.0, 1.0);
        float r2 = ratio * ratio;
        float w = max(1.0 - r2 * r2, 0.0);
        return w * w;
    }
"""

GLSL_SH_EVAL = """
    vec3 eval_sh_l2_irradiance(vec3 N, vec3 sh[9]) {
        vec3 res = vec3(0.0);
        res += sh[0] * 0.28209479;
        res += sh[1] * (0.48860251 * N.y);
        res += sh[2] * (0.48860251 * N.z);
        res += sh[3] * (0.48860251 * N.x);
        res += sh[4] * (1.09254843 * N.x * N.y);
        res += sh[5] * (1.09254843 * N.y * N.z);
        res += sh[6] * (0.31539157 * (3.0 * N.z * N.z - 1.0));
        res += sh[7] * (1.09254843 * N.x * N.z);
        res += sh[8] * (0.54627422 * (N.x * N.x - N.y * N.y));
        return max(res, vec3(0.0));
    }
"""


def build_udim_glsl_helpers(binding_idx: int = 2) -> str:
    """Returns GLSL UDIM LUT & seam-free sampling helpers (Fragment textureGrad vs Compute textureLod)."""
    return f"""
    layout(std430, binding = {int(binding_idx)}) readonly buffer UdimLutSSBO {{
        int b_udim_lut[];
    }};

    vec2 apply_mdl_uv_xform(vec2 uv, vec4 x0, vec4 x1) {{
        if (abs(x0.x) < 1e-6 && abs(x0.y) < 1e-6 && abs(x0.z - 1.0) < 1e-6 && abs(x0.w - 1.0) < 1e-6 && abs(x1.x) < 1e-6) {{
            return uv;
        }}
        vec2 p = uv - vec2(0.5);
        float ang = radians(x1.x);
        if (abs(ang) > 1e-6) {{
            float c = cos(ang);
            float s = sin(ang);
            p = vec2(c * p.x - s * p.y, s * p.x + c * p.y);
        }}
        p = p * x0.zw + vec2(0.5) + x0.xy;
        return p;
    }}

    int resolve_udim_layer(int fallback_layer, int udim_off, vec2 uv) {{
        if (udim_off < 0) return fallback_layer;
        int u_stride = max(b_udim_lut[udim_off], 1);
        int v_rows = max(b_udim_lut[udim_off + 1], 1);
        int tu = int(floor(uv.x));
        int tv = int(floor(uv.y));
        if (tu < 0 || tu >= u_stride || tv < 0 || tv >= v_rows) return fallback_layer;
        return b_udim_lut[udim_off + 2 + tv * u_stride + tu];
    }}

    vec4 sample_udim_tex(sampler2DArray tex_arr, int fallback_layer, int udim_off, vec2 uv, vec2 ddx, vec2 ddy, float lod_bias) {{
        int lyr = resolve_udim_layer(fallback_layer, udim_off, uv);
        if (lyr < 0) return vec4(0.0, 0.0, 0.0, 1.0);
        vec2 s_uv = (udim_off >= 0) ? fract(uv) : uv;
    #ifdef COMPUTE_SHADER
        return textureLod(tex_arr, vec3(s_uv, float(lyr)), 0.0);
    #else
        vec2 b_scale = (abs(lod_bias) > 1e-4) ? vec2(exp2(lod_bias)) : vec2(1.0);
        return textureGrad(tex_arr, vec3(s_uv, float(lyr)), ddx * b_scale, ddy * b_scale);
    #endif
    }}
"""


GLSL_PROCEDURAL_3D = """
    // --- Official ASWF MaterialX 3D Noise & Triplanar Reference Math (from lib/mx_noise.glsl) ---
    uint _mx_rotl32(uint x, int k) {
        return (x << k) | (x >> (32 - k));
    }

    void _mx_bjmix(inout uint a, inout uint b, inout uint c) {
        a -= c; a ^= _mx_rotl32(c, 4);  c += b;
        b -= a; b ^= _mx_rotl32(a, 6);  a += c;
        c -= b; c ^= _mx_rotl32(b, 8);  b += a;
        a -= c; a ^= _mx_rotl32(c, 16); c += b;
        b -= a; b ^= _mx_rotl32(a, 19); a += c;
        c -= b; c ^= _mx_rotl32(b, 4);  b += a;
    }

    uint _mx_bjfinal(uint a, uint b, uint c) {
        c ^= b; c -= _mx_rotl32(b, 14);
        a ^= c; a -= _mx_rotl32(c, 11);
        b ^= a; b -= _mx_rotl32(a, 25);
        c ^= b; c -= _mx_rotl32(b, 16);
        a ^= c; a -= _mx_rotl32(c, 4);
        b ^= a; b -= _mx_rotl32(a, 14);
        c ^= b; c -= _mx_rotl32(b, 24);
        return c;
    }

    uint _mx_hash_int3(int x, int y, int z) {
        uint seed = 0xdeadbeefu + (3u << 2u) + 13u;
        return _mx_bjfinal(seed + uint(x), seed + uint(y), seed + uint(z));
    }

    uvec3 _mx_hash_vec3(int x, int y, int z) {
        uint h = _mx_hash_int3(x, y, z);
        uint a = 0xdeadbeefu + (3u << 2u) + 13u + uint(x);
        uint b = 0xdeadbeefu + (3u << 2u) + 13u + uint(y);
        uint c = 0xdeadbeefu + (3u << 2u) + 13u + uint(z);
        _mx_bjmix(a, b, c);
        return uvec3(h, _mx_bjfinal(a + 1u, b, c), _mx_bjfinal(a + 2u, b, c));
    }

    float _mx_bits_to_01(uint bits) {
        return float(bits) / 4294967295.0;
    }

    float _mx_fade(float t) {
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    }

    float _mx_grad3(uint hash, float x, float y, float z) {
        uint h = hash & 15u;
        float u = (h < 8u) ? x : y;
        float v = (h < 4u) ? y : (((h == 12u) || (h == 14u)) ? x : z);
        return (((h & 1u) != 0u) ? -u : u) + (((h & 2u) != 0u) ? -v : v);
    }

    float mx_perlin_noise_3d(vec3 p) {
        int X = int(floor(p.x));
        int Y = int(floor(p.y));
        int Z = int(floor(p.z));
        float fx = p.x - float(X);
        float fy = p.y - float(Y);
        float fz = p.z - float(Z);
        float u = _mx_fade(fx);
        float v = _mx_fade(fy);
        float w = _mx_fade(fz);
        float c000 = _mx_grad3(_mx_hash_int3(X,     Y,     Z    ), fx,       fy,       fz      );
        float c100 = _mx_grad3(_mx_hash_int3(X + 1, Y,     Z    ), fx - 1.0, fy,       fz      );
        float c010 = _mx_grad3(_mx_hash_int3(X,     Y + 1, Z    ), fx,       fy - 1.0, fz      );
        float c110 = _mx_grad3(_mx_hash_int3(X + 1, Y + 1, Z    ), fx - 1.0, fy - 1.0, fz      );
        float c001 = _mx_grad3(_mx_hash_int3(X,     Y,     Z + 1), fx,       fy,       fz - 1.0);
        float c101 = _mx_grad3(_mx_hash_int3(X + 1, Y,     Z + 1), fx - 1.0, fy,       fz - 1.0);
        float c011 = _mx_grad3(_mx_hash_int3(X,     Y + 1, Z + 1), fx,       fy - 1.0, fz - 1.0);
        float c111 = _mx_grad3(_mx_hash_int3(X + 1, Y + 1, Z + 1), fx - 1.0, fy - 1.0, fz - 1.0);
        float res = mix(
            mix(mix(c000, c100, u), mix(c010, c110, u), v),
            mix(mix(c001, c101, u), mix(c011, c111, u), v),
            w
        );
        return 0.9820 * res; // Official MaterialX 3D gradient normalization factor, range [-1, 1]
    }

    float mx_cell_noise_3d(vec3 p) {
        return _mx_bits_to_01(_mx_hash_int3(int(floor(p.x)), int(floor(p.y)), int(floor(p.z))));
    }

    float mx_worley_noise_3d(vec3 p, float jitter, bool solid_style) {
        int ix = int(floor(p.x));
        int iy = int(floor(p.y));
        int iz = int(floor(p.z));
        vec3 f = p - vec3(float(ix), float(iy), float(iz));
        float min_d2 = 1e6;
        ivec3 best_cell = ivec3(ix, iy, iz);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    uvec3 hv = _mx_hash_vec3(ix + dx, iy + dy, iz + dz);
                    vec3 rnd = vec3(_mx_bits_to_01(hv.x), _mx_bits_to_01(hv.y), _mx_bits_to_01(hv.z));
                    vec3 pt = vec3(0.5) + jitter * (rnd - vec3(0.5));
                    vec3 diff = vec3(float(dx), float(dy), float(dz)) + pt - f;
                    float d2 = dot(diff, diff);
                    if (d2 < min_d2) {
                        min_d2 = d2;
                        best_cell = ivec3(ix + dx, iy + dy, iz + dz);
                    }
                }
            }
        }
        if (solid_style) {
            return _mx_bits_to_01(_mx_hash_int3(best_cell.x, best_cell.y, best_cell.z));
        }
        return sqrt(min_d2);
    }

    float mx_fractal_noise_3d(vec3 p, int octaves, float lacunarity, float diminish) {
        float result = 0.0;
        float amp = 1.0;
        int oct = clamp(octaves, 1, 8);
        for (int i = 0; i < oct; ++i) {
            result += amp * mx_perlin_noise_3d(p);
            amp *= diminish;
            p *= lacunarity;
        }
        return result;
    }

    float extract_swizzle_chan(vec4 c, int swiz_code, int default_ch) {
        int ch = (swiz_code > 0) ? (swiz_code - 1) : default_ch;
        if (ch == 1) return c.g;
        if (ch == 2) return c.b;
        if (ch == 3) return c.a;
        return c.r;
    }

    vec3 eval_mtlx_proc3d(GPUMaterial mat, vec3 world_pos, vec3 world_norm, vec2 mat_uv, sampler2DArray tex_arr, int has_tex_arr) {
        int mode = mat.proc3d_cfg.x;
        if (mode <= 0) return vec3(1.0);

        vec3 freq = mat.proc3d_freq.xyz;
        vec3 off = mat.proc3d_offset.xyz;
        vec3 amp = mat.proc3d_amp.xyz;
        float jitter = clamp(mat.proc3d_freq.w, 0.0, 1.0);
        float lac = max(mat.proc3d_offset.w, 1.0);
        float dim = clamp(mat.proc3d_amp.w, 0.0, 1.0);
        float pivot = mat.proc3d_range.x;
        float outmin = mat.proc3d_range.y;
        float outmax = mat.proc3d_range.z;
        float blend_p = max(mat.proc3d_range.w, 0.02);
        int flags = mat.proc3d_cfg.z;
        bool do_clamp = ((flags & 1) != 0);
        bool worley_solid = ((flags & 2) != 0);
        bool is_unified = ((flags & 4) != 0);
        int octaves = mat.proc3d_cfg.w;

        // Mode 7: Razor-sharp Analytic Box-Filtered Checkerboard (resolution-independent at any tiling)
        if (mode == 7) {
            vec2 p = mat_uv * freq.xy + off.xy;
            vec2 fw = max(fwidth(p), vec2(1e-5));
            vec2 i = 2.0 * (abs(fract((p - 0.5 * fw) * 0.5) - 0.5) - abs(fract((p + 0.5 * fw) * 0.5) - 0.5)) / fw;
            float chk = clamp(0.5 - 0.5 * i.x * i.y, 0.0, 1.0);
            vec3 c1 = amp;
            vec3 c2 = vec3(pivot, outmin, outmax);
            return max(mix(c1, c2, chk), vec3(0.0));
        }

        // Mode 8: Razor-sharp Analytic RampLR/TB & SplitLR/TB
        if (mode == 8) {
            int sub = mat.proc3d_tri_tex.w;
            float coord = ((sub & 1) == 0) ? clamp(mat_uv.x, 0.0, 1.0) : clamp(mat_uv.y, 0.0, 1.0);
            float t = (sub >= 2) ? step(mat.proc3d_range.w, coord) : coord;
            vec3 c1 = amp;
            vec3 c2 = vec3(pivot, outmin, outmax);
            return max(mix(c1, c2, t), vec3(0.0));
        }

        // Mode 6: Official MaterialX 3D Triplanar Projection
        if (mode == 6) {
            vec3 n = abs(world_norm);
            int upaxis = mat.proc3d_tri_tex.w;
            vec3 p = world_pos * freq + off;
            vec3 w = pow(max(n, vec3(1e-4)), vec3(1.0 / blend_p));
            w /= max(w.x + w.y + w.z, 1e-6);

            vec2 uvx = (upaxis == 2) ? p.yz : p.zy;
            vec2 uvy = (upaxis == 0) ? p.yz : p.xz;
            vec2 uvz = p.xy;

            int lx = mat.proc3d_tri_tex.x;
            int ly = mat.proc3d_tri_tex.y;
            int lz = mat.proc3d_tri_tex.z;
            int fallback_l = (ly >= 0) ? ly : ((lx >= 0) ? lx : lz);
            if (lx < 0) lx = fallback_l;
            if (ly < 0) ly = fallback_l;
            if (lz < 0) lz = fallback_l;

            vec3 cx = (has_tex_arr == 1 && lx >= 0) ? texture(tex_arr, vec3(uvx, float(lx))).rgb : mat.base_rough.rgb;
            vec3 cy = (has_tex_arr == 1 && ly >= 0) ? texture(tex_arr, vec3(uvy, float(ly))).rgb : mat.base_rough.rgb;
            vec3 cz = (has_tex_arr == 1 && lz >= 0) ? texture(tex_arr, vec3(uvz, float(lz))).rgb : mat.base_rough.rgb;
            vec3 col = cx * w.x + cy * w.y + cz * w.z;
            return outmin + col * (outmax - outmin);
        }

        vec3 p = world_pos * freq + off;
        vec3 res = vec3(0.0);

        if (mode == 5) {
            // Official MaterialX ND_noise3d: mx_perlin_noise(p) * amplitude + pivot
            vec3 n3 = vec3(
                mx_perlin_noise_3d(p),
                mx_perlin_noise_3d(p + vec3(19.3, 7.1, 3.7)),
                mx_perlin_noise_3d(p + vec3(37.1, 23.9, 11.3))
            );
            res = n3 * amp + vec3(pivot);
        } else if (mode == 4 && !is_unified) {
            // Official MaterialX ND_fractal3d: mx_fractal_noise_3d(p, oct, lac, dim) * amplitude
            float fn = mx_fractal_noise_3d(p, octaves, lac, dim);
            res = vec3(fn) * amp + vec3(pivot);
        } else {
            // Official MaterialX NG_unifiednoise3d / cellnoise3d / worleynoise3d
            float raw = 0.0;
            if (mode == 1) {
                raw = mx_perlin_noise_3d(p) * 0.5 + 0.5;
            } else if (mode == 2) {
                raw = mx_cell_noise_3d(p);
            } else if (mode == 3) {
                raw = mx_worley_noise_3d(p, jitter, worley_solid);
            } else {
                raw = mx_fractal_noise_3d(p, octaves, lac, dim) * 0.5 + 0.5;
            }
            float mapped = outmin + raw * (outmax - outmin);
            res = vec3(mapped) * amp + vec3(pivot);
        }

        if (do_clamp) {
            res = clamp(res, vec3(min(outmin, outmax)), vec3(max(outmin, outmax)));
        }
        return max(res, vec3(0.0));
    }
"""



