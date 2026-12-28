#include <optix.h>
#include "pt_types.h"
#include "restir_di.cuh"
#include "restir_gi.cuh"
#ifdef UC_HAS_MDL
#include <mi/neuraylib/target_code_types.h>
#endif

extern "C" {
__constant__ uc_optix::OptixLaunchParams params;
}

namespace {

static constexpr float kPI = 3.14159265359f;

__forceinline__ __device__ float3 f3(const float4& v) { return make_float3(v.x, v.y, v.z); }
__forceinline__ __device__ float3 operator+(const float3& a, const float3& b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__forceinline__ __device__ float3 operator-(const float3& a, const float3& b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__forceinline__ __device__ float3 operator-(const float3& a) { return make_float3(-a.x, -a.y, -a.z); }
__forceinline__ __device__ float3 operator*(const float3& a, const float3& b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
__forceinline__ __device__ float3 operator*(const float3& a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__forceinline__ __device__ float3 operator*(float s, const float3& a) { return make_float3(a.x * s, a.y * s, a.z * s); }
__forceinline__ __device__ float3 operator/(const float3& a, float s) { float inv = 1.0f / s; return make_float3(a.x * inv, a.y * inv, a.z * inv); }
__forceinline__ __device__ float3& operator+=(float3& a, const float3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__forceinline__ __device__ float3& operator*=(float3& a, const float3& b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
__forceinline__ __device__ float3& operator*=(float3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
__forceinline__ __device__ float3& operator/=(float3& a, float s) { float inv = 1.0f / s; a.x *= inv; a.y *= inv; a.z *= inv; return a; }

__forceinline__ __device__ float dot3(const float3& a, const float3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__forceinline__ __device__ float3 cross3(const float3& a, const float3& b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__forceinline__ __device__ float3 normalize3(const float3& v) {
    float l2 = dot3(v, v);
    return (l2 > 1e-16f) ? (v * rsqrtf(l2)) : make_float3(0.0f, 1.0f, 0.0f);
}
__forceinline__ __device__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__forceinline__ __device__ float3 clamp3(const float3& v, float lo, float hi) {
    return make_float3(clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi));
}
__forceinline__ __device__ float3 mix3(const float3& a, const float3& b, float t) {
    return a * (1.0f - t) + b * t;
}
__forceinline__ __device__ float max3(const float3& v) { return fmaxf(v.x, fmaxf(v.y, v.z)); }
__forceinline__ __device__ float fractf(float x) { return x - floorf(x); }

__forceinline__ __device__ uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__forceinline__ __device__ float randf(uint32_t& rng) {
    rng = pcg_hash(rng);
    return static_cast<float>(rng) * 2.3283064365386963e-10f;
}

__forceinline__ __device__ float2 rand2(uint32_t& rng) {
    return make_float2(randf(rng), randf(rng));
}

__forceinline__ __device__ float3 transform_norm(uint32_t inst_id, const float3& n_obj) {
    const uc_optix::InstXformData& xf = params.inst_xforms[inst_id];
    float3 nw = make_float3(
        dot3(f3(xf.norm_m3_rows[0]), n_obj),
        dot3(f3(xf.norm_m3_rows[1]), n_obj),
        dot3(f3(xf.norm_m3_rows[2]), n_obj)
    );
    return normalize3(nw);
}

__forceinline__ __device__ float3 transform_tan(uint32_t inst_id, const float3& t_obj) {
    const uc_optix::InstXformData& xf = params.inst_xforms[inst_id];
    return f3(xf.world_m3_cols[0]) * t_obj.x + f3(xf.world_m3_cols[1]) * t_obj.y + f3(xf.world_m3_cols[2]) * t_obj.z;
}

__forceinline__ __device__ float srgb_to_lin_scalar(float c) {
    if (c <= 0.04045f) return c / 12.92f;
    return powf(fmaxf((c + 0.055f) / 1.055f, 0.0f), 2.4f);
}
__forceinline__ __device__ float3 srgb_to_lin_vec3(const float3& c) {
    return make_float3(srgb_to_lin_scalar(c.x), srgb_to_lin_scalar(c.y), srgb_to_lin_scalar(c.z));
}
__forceinline__ __device__ float lin_to_srgb_scalar(float c) {
    if (c <= 0.0031308f) return 12.92f * fmaxf(c, 0.0f);
    return 1.055f * powf(fmaxf(c, 0.0f), 0.4166667f) - 0.055f;
}

__forceinline__ __device__ float2 apply_mdl_uv_xform(float2 uv, const float4& m12, const float4& m13) {
    float uv_rot = m12.w;
    float2 uv_tr = make_float2(m12.y, m12.z);
    float2 uv_sc = make_float2(fabsf(m13.x) > 1e-6f ? m13.x : 1.0f, fabsf(m13.y) > 1e-6f ? m13.y : 1.0f);
    if (uv_tr.x == 0.0f && uv_tr.y == 0.0f && uv_rot == 0.0f && uv_sc.x == 1.0f && uv_sc.y == 1.0f) {
        return uv;
    }
    float rad = uv_rot * 0.017453292519943295f;
    float c = cosf(rad);
    float s = sinf(rad);
    float2 ruv = make_float2(uv.x * c - uv.y * s, uv.x * s + uv.y * c);
    return make_float2(ruv.x * uv_sc.x + uv_tr.x, ruv.y * uv_sc.y + uv_tr.y);
}

__forceinline__ __device__ int resolve_optix_udim_slot(int slot, float2& in_out_uv) {
    if (slot <= -1000 && params.udim_lut != nullptr && params.udim_lut_size >= 4u) {
        int offset = (-slot) - 1000;
        if (offset >= 0 && static_cast<uint32_t>(offset + 2) <= params.udim_lut_size) {
            int cols = params.udim_lut[offset];
            int rows = params.udim_lut[offset + 1];
            float u = fmaxf(in_out_uv.x, 0.0f);
            float v = fmaxf(in_out_uv.y, 0.0f);
            int tile_u = min(max(static_cast<int>(floorf(u)), 0), max(cols - 1, 0));
            int tile_v = min(max(static_cast<int>(floorf(v)), 0), max(rows - 1, 0));
            int lut_idx = offset + 2 + tile_v * cols + tile_u;
            if (static_cast<uint32_t>(lut_idx) < params.udim_lut_size) {
                in_out_uv = make_float2(clampf(u - static_cast<float>(tile_u), 0.0f, 1.0f), clampf(v - static_cast<float>(tile_v), 0.0f, 1.0f));
                return params.udim_lut[lut_idx];
            }
        }
        return -1;
    }
    return slot;
}

__forceinline__ __device__ bool has_tex_slot(int slot) {
    return (params.show_textures != 0u) && ((slot >= 0) || (slot <= -1000));
}

__forceinline__ __device__ float3 sample_diff_tex(int slot, float2 uv) {
    if (!has_tex_slot(slot)) return make_float3(1.0f, 1.0f, 1.0f);
    int r_slot = resolve_optix_udim_slot(slot, uv);
    if (r_slot < 0) return make_float3(1.0f, 1.0f, 1.0f);
    if (params.tile_texs != nullptr && static_cast<uint32_t>(r_slot) < params.num_tile_texs) {
        cudaTextureObject_t tobj = params.tile_texs[r_slot];
        if (tobj) {
            float4 c = tex2D<float4>(tobj, uv.x, uv.y);
            return srgb_to_lin_vec3(make_float3(fmaxf(c.x, 0.0f), fmaxf(c.y, 0.0f), fmaxf(c.z, 0.0f)));
        }
    }
    if (params.has_diff_array == 1) {
        float4 c = tex2DLayered<float4>(params.diff_tex_array, uv.x, uv.y, r_slot);
        return srgb_to_lin_vec3(make_float3(fmaxf(c.x, 0.0f), fmaxf(c.y, 0.0f), fmaxf(c.z, 0.0f)));
    }
    return make_float3(1.0f, 1.0f, 1.0f);
}

__forceinline__ __device__ float sample_diff_alpha(int slot, float2 uv) {
    if (!has_tex_slot(slot)) return 1.0f;
    int r_slot = resolve_optix_udim_slot(slot, uv);
    if (r_slot < 0) return 1.0f;
    if (params.tile_texs != nullptr && static_cast<uint32_t>(r_slot) < params.num_tile_texs) {
        cudaTextureObject_t tobj = params.tile_texs[r_slot];
        if (tobj) return tex2D<float4>(tobj, uv.x, uv.y).w;
    }
    if (params.has_diff_array == 1) {
        float4 c = tex2DLayered<float4>(params.diff_tex_array, uv.x, uv.y, r_slot);
        return c.w;
    }
    return 1.0f;
}

__forceinline__ __device__ float3 sample_norm_tex(int slot, float2 uv) {
    if (!has_tex_slot(slot)) return make_float3(0.0f, 0.0f, 1.0f);
    int r_slot = resolve_optix_udim_slot(slot, uv);
    if (r_slot < 0) return make_float3(0.0f, 0.0f, 1.0f);
    if (params.tile_texs != nullptr && params.num_tile_texs > params.tile_norm_offset) {
        uint32_t t_idx = params.tile_norm_offset + static_cast<uint32_t>(r_slot);
        if (t_idx < params.num_tile_texs) {
            cudaTextureObject_t tobj = params.tile_texs[t_idx];
            if (tobj) {
                float4 c = tex2D<float4>(tobj, uv.x, uv.y);
                float nx = c.x * 2.0f - 1.0f;
                float ny = c.y * 2.0f - 1.0f;
                float nz = (params.tile_is_bc5 != nullptr && params.tile_is_bc5[t_idx] != 0)
                    ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
                    : (c.z * 2.0f - 1.0f);
                return make_float3(nx, ny, nz);
            }
        }
    }
    if (params.has_norm_array == 1) {
        float4 c = tex2DLayered<float4>(params.norm_tex_array, uv.x, uv.y, r_slot);
        float nx = c.x * 2.0f - 1.0f;
        float ny = c.y * 2.0f - 1.0f;
        float nz = (params.norm_array_is_bc5 != 0)
            ? sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny))
            : (c.z * 2.0f - 1.0f);
        return make_float3(nx, ny, nz);
    }
    return make_float3(0.0f, 0.0f, 1.0f);
}

__forceinline__ __device__ float extract_swizzle_chan4(const float4& c, int swiz_code, int default_ch) {
    int ch = (swiz_code > 0) ? (swiz_code - 1) : default_ch;
    if (ch == 1) return c.y;
    if (ch == 2) return c.z;
    if (ch == 3) return c.w;
    return c.x;
}

__forceinline__ __device__ float sample_rough_tex(int slot, float2 uv, float fallback_r, int orm_channel = 0, int swiz_code = 0) {
    if (!has_tex_slot(slot)) return fallback_r;
    int r_slot = resolve_optix_udim_slot(slot, uv);
    if (r_slot < 0) return fallback_r;
    if (params.tile_texs != nullptr && params.num_tile_texs > params.tile_rough_offset) {
        uint32_t t_idx = params.tile_rough_offset + static_cast<uint32_t>(r_slot);
        if (t_idx < params.num_tile_texs) {
            cudaTextureObject_t tobj = params.tile_texs[t_idx];
            if (tobj) {
                float4 c = tex2D<float4>(tobj, uv.x, uv.y);
                return extract_swizzle_chan4(c, swiz_code, orm_channel);
            }
        }
    }
    if (params.has_rough_array == 1) {
        float4 c = tex2DLayered<float4>(params.rough_tex_array, uv.x, uv.y, r_slot);
        return extract_swizzle_chan4(c, swiz_code, orm_channel);
    }
    return fallback_r;
}

__forceinline__ __device__ float sample_opacity_tex(int slot, float2 uv, int swiz_code = 0) {
    if (!has_tex_slot(slot)) return 1.0f;
    int r_slot = resolve_optix_udim_slot(slot, uv);
    if (r_slot < 0) return 1.0f;
    if (params.tile_texs != nullptr && params.num_tile_texs > params.tile_opacity_offset) {
        uint32_t t_idx = params.tile_opacity_offset + static_cast<uint32_t>(r_slot);
        if (t_idx < params.num_tile_texs) {
            cudaTextureObject_t tobj = params.tile_texs[t_idx];
            if (tobj) {
                float4 c = tex2D<float4>(tobj, uv.x, uv.y);
                return extract_swizzle_chan4(c, swiz_code, 0);
            }
        }
    }
    if (params.has_opacity_array == 1) {
        float4 c = tex2DLayered<float4>(params.opacity_tex_array, uv.x, uv.y, r_slot);
        return extract_swizzle_chan4(c, swiz_code, 0);
    }
    return 1.0f;
}

__forceinline__ __device__ float3 apply_remap_vec3(const float3& v, const float4& r) {
    float denom = r.y - r.x;
    if (fabsf(denom) < 1e-6f) return v;
    return make_float3(
        r.z + (r.w - r.z) * clampf((v.x - r.x) / denom, 0.0f, 1.0f),
        r.z + (r.w - r.z) * clampf((v.y - r.x) / denom, 0.0f, 1.0f),
        r.z + (r.w - r.z) * clampf((v.z - r.x) / denom, 0.0f, 1.0f)
    );
}

__forceinline__ __device__ float apply_remap_float(float v, const float4& r) {
    float denom = r.y - r.x;
    if (fabsf(denom) < 1e-6f) return v;
    return r.z + (r.w - r.z) * clampf((v - r.x) / denom, 0.0f, 1.0f);
}

__forceinline__ __device__ float3 mul_dome_rot(const float3& d) {
    // Column-major / row-major: match GLSL (u_dome_rot_mat * d) where u_dome_rot_mat was uploaded row-major with transpose=GL_FALSE
    return make_float3(
        params.dome_rot_rows[0].x * d.x + params.dome_rot_rows[1].x * d.y + params.dome_rot_rows[2].x * d.z,
        params.dome_rot_rows[0].y * d.x + params.dome_rot_rows[1].y * d.y + params.dome_rot_rows[2].y * d.z,
        params.dome_rot_rows[0].z * d.x + params.dome_rot_rows[1].z * d.y + params.dome_rot_rows[2].z * d.z
    );
}

__forceinline__ __device__ float3 mul_dome_rot_T(const float3& d) {
    return make_float3(
        dot3(f3(params.dome_rot_rows[0]), d),
        dot3(f3(params.dome_rot_rows[1]), d),
        dot3(f3(params.dome_rot_rows[2]), d)
    );
}

__forceinline__ __device__ float3 convert_dome_color(const float3& col) {
    if (params.dome_colorspace == 0) {
        return make_float3(powf(fmaxf(col.x, 0.0f), 2.2f), powf(fmaxf(col.y, 0.0f), 2.2f), powf(fmaxf(col.z, 0.0f), 2.2f));
    }
    if (params.dome_colorspace == 2) {
        float3 out = make_float3(
            1.70505f * col.x - 0.62420f * col.y - 0.08085f * col.z,
           -0.13026f * col.x + 1.14080f * col.y - 0.01054f * col.z,
           -0.02401f * col.x - 0.12897f * col.y + 1.15298f * col.z
        );
        return make_float3(fmaxf(out.x, 0.0f), fmaxf(out.y, 0.0f), fmaxf(out.z, 0.0f));
    }
    if (params.dome_colorspace == 3) {
        float3 out = make_float3(
            2.52169f * col.x - 1.16723f * col.y - 0.35446f * col.z,
           -0.27854f * col.x + 1.30470f * col.y - 0.02616f * col.z,
           -0.01594f * col.x - 0.11974f * col.y + 1.13568f * col.z
        );
        return make_float3(fmaxf(out.x, 0.0f), fmaxf(out.y, 0.0f), fmaxf(out.z, 0.0f));
    }
    return make_float3(fmaxf(col.x, 0.0f), fmaxf(col.y, 0.0f), fmaxf(col.z, 0.0f));
}

__forceinline__ __device__ float2 dome_dir_to_uv(const float3& rot_d, int32_t fmt) {
    if (fmt == 1) {
        float denom = sqrtf(fmaxf(2.0f * (1.0f + rot_d.z), 1e-6f));
        float u = clampf(0.5f + 0.5f * (-rot_d.x / denom), 0.0005f, 0.9995f);
        float v = clampf(0.5f + 0.5f * (rot_d.y / denom), 0.0005f, 0.9995f);
        return make_float2(u, v);
    }
    if (fmt == 2) {
        float theta = acosf(clampf(rot_d.z, -1.0f, 1.0f));
        float r = (theta / kPI) * 0.5f;
        float plen = sqrtf(rot_d.x * rot_d.x + rot_d.y * rot_d.y);
        float dx2 = (plen > 1e-6f) ? (-rot_d.x / plen) : 0.0f;
        float dy2 = (plen > 1e-6f) ? (rot_d.y / plen) : 0.0f;
        return make_float2(
            clampf(0.5f + dx2 * r, 0.0005f, 0.9995f),
            clampf(0.5f + dy2 * r, 0.0005f, 0.9995f)
        );
    }
    float u = atan2f(-rot_d.x, rot_d.z) / (2.0f * kPI) + 0.5f;
    float v = asinf(clampf(rot_d.y, -1.0f, 1.0f)) / kPI + 0.5f;
    return make_float2(u, v);
}

__forceinline__ __device__ float3 sample_dome(const float3& dir) {
    if (params.has_dome_light == 0) return make_float3(0.0f, 0.0f, 0.0f);
    float3 dc = f3(params.sky_color) * params.sky_color.w;
    if (params.has_dome_map == 1) {
        float3 rot_d = normalize3(mul_dome_rot(dir));
        float2 uv = dome_dir_to_uv(rot_d, params.dome_format);
        float4 t = tex2D<float4>(params.dome_map_tex, uv.x, uv.y);
        return convert_dome_color(f3(t)) * dc;
    }
    return dc;
}

__forceinline__ __device__ float4 fetch_cdf(int ix, int iy) {
    float u = (static_cast<float>(ix) + 0.5f) / 512.0f;
    float v = (static_cast<float>(iy) + 0.5f) / 256.0f;
    return tex2D<float4>(params.dome_cdf_tex, u, v);
}

__forceinline__ __device__ void sample_dome_importance(float2 xi, float3& dir_w, float3& rad, float& pdf_sr) {
    int lo_y = 0, hi_y = 255;
    for (int k = 0; k < 8; ++k) {
        int mid = (lo_y + hi_y) >> 1;
        float c = fetch_cdf(0, mid).y;
        if (c <= xi.y) lo_y = mid + 1;
        else hi_y = mid;
    }
    lo_y = max(0, min(lo_y, 255));
    float cy0 = (lo_y > 0) ? fetch_cdf(0, lo_y - 1).y : 0.0f;
    float cy1 = fetch_cdf(0, lo_y).y;
    float fy = clampf((xi.y - cy0) / fmaxf(cy1 - cy0, 1e-7f), 0.0f, 1.0f);

    int lo_x = 0, hi_x = 511;
    for (int k = 0; k < 9; ++k) {
        int mid = (lo_x + hi_x) >> 1;
        float c = fetch_cdf(mid, lo_y).x;
        if (c <= xi.x) lo_x = mid + 1;
        else hi_x = mid;
    }
    lo_x = max(0, min(lo_x, 511));
    float cx0 = (lo_x > 0) ? fetch_cdf(lo_x - 1, lo_y).x : 0.0f;
    float cx1 = fetch_cdf(lo_x, lo_y).x;
    float fx = clampf((xi.x - cx0) / fmaxf(cx1 - cx0, 1e-7f), 0.0f, 1.0f);

    float u_env = (static_cast<float>(lo_x) + fx) / 512.0f;
    float v_env = (static_cast<float>(lo_y) + fy) / 256.0f;
    float phi = (u_env - 0.5f) * 2.0f * kPI;
    float lat = (v_env - 0.5f) * kPI;
    float clat = cosf(lat);
    float3 rot_d = make_float3(-clat * sinf(phi), sinf(lat), clat * cosf(phi));
    dir_w = normalize3(mul_dome_rot_T(rot_d));
    float2 map_uv = (params.dome_format != 0) ? dome_dir_to_uv(rot_d, params.dome_format) : make_float2(u_env, v_env);
    float4 t = tex2D<float4>(params.dome_map_tex, map_uv.x, map_uv.y);
    rad = convert_dome_color(f3(t)) * (f3(params.sky_color) * params.sky_color.w);
    pdf_sr = fmaxf(fetch_cdf(lo_x, lo_y).z, 1e-5f);
}

__forceinline__ __device__ float dome_env_pdf(const float3& dir_w) {
    float3 rot_d = normalize3(mul_dome_rot(dir_w));
    float u = atan2f(-rot_d.x, rot_d.z) / (2.0f * kPI) + 0.5f;
    float v = asinf(clampf(rot_d.y, -1.0f, 1.0f)) / kPI + 0.5f;
    int ix = max(0, min(static_cast<int>(u * 512.0f), 511));
    int iy = max(0, min(static_cast<int>(v * 256.0f), 255));
    return fmaxf(fetch_cdf(ix, iy).z, 1e-5f);
}

__forceinline__ __device__ void build_onb(const float3& N, float3& T, float3& B) {
    float3 up = (fabsf(N.y) < 0.999f) ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
    T = normalize3(cross3(up, N));
    B = cross3(N, T);
}

__forceinline__ __device__ float3 sample_cosine_hemisphere(const float3& N, float2 r2) {
    float phi = 2.0f * kPI * r2.x;
    float cos_t = sqrtf(fmaxf(0.0f, 1.0f - r2.y));
    float sin_t = sqrtf(fmaxf(0.0f, r2.y));
    float3 T, B;
    build_onb(N, T, B);
    return normalize3(T * (cosf(phi) * sin_t) + B * (sinf(phi) * sin_t) + N * cos_t);
}

__forceinline__ __device__ float3 sample_ggx_half(const float3& N, float roughness, float2 r2) {
    float a = roughness * roughness;
    float phi = 2.0f * kPI * r2.x;
    float denom = 1.0f + (a * a - 1.0f) * r2.y;
    float cos_t = sqrtf(fmaxf(0.0f, (1.0f - r2.y) / fmaxf(denom, 1e-6f)));
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float3 T, B;
    build_onb(N, T, B);
    return normalize3(T * (cosf(phi) * sin_t) + B * (sinf(phi) * sin_t) + N * cos_t);
}

__forceinline__ __device__ float DistributionGGX(const float3& N, const float3& H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = fmaxf(dot3(N, H), 0.0f);
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(kPI * d * d, 1e-5f);
}

__forceinline__ __device__ float lambda_ggx(float cosT, float alpha) {
    float c2 = cosT * cosT;
    float tan2 = fmaxf((1.0f - c2) / fmaxf(c2, 1e-6f), 0.0f);
    return 0.5f * (sqrtf(1.0f + alpha * alpha * tan2) - 1.0f);
}

__forceinline__ __device__ float GeometrySmithGGX(const float3& N, const float3& V, const float3& L, float roughness) {
    float alpha = roughness * roughness;
    return 1.0f / (1.0f + lambda_ggx(fmaxf(dot3(N, V), 1e-4f), alpha) + lambda_ggx(fmaxf(dot3(N, L), 1e-4f), alpha));
}

__forceinline__ __device__ float eval_brdf_pdf(const float3& N, const float3& V, const float3& L, float roughness, float spec_prob) {
    float ndl = fmaxf(dot3(N, L), 0.0f);
    if (ndl <= 0.0f) return 1e-6f;
    float3 H = normalize3(V + L);
    float ndh = fmaxf(dot3(N, H), 0.0f);
    float vdh = fmaxf(dot3(V, H), 1e-4f);
    float D = DistributionGGX(N, H, roughness);
    float pdf_spec = (D * ndh) / fmaxf(4.0f * vdh, 1e-4f);
    float pdf_diff = ndl / kPI;
    return fmaxf(spec_prob * pdf_spec + (1.0f - spec_prob) * pdf_diff, 1e-6f);
}

__forceinline__ __device__ float3 fresnelSchlick(float cosT, const float3& F0) {
    float omc = clampf(1.0f - cosT, 0.0f, 1.0f);
    float p5 = omc * omc * omc * omc * omc;
    return make_float3(F0.x + (1.0f - F0.x) * p5, F0.y + (1.0f - F0.y) * p5, F0.z + (1.0f - F0.z) * p5);
}

__forceinline__ __device__ float fresnel_dielectric(float cosI, float eta) {
    float sinT2 = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
    if (sinT2 >= 1.0f) return 1.0f;
    float cosT = sqrtf(fmaxf(0.0f, 1.0f - sinT2));
    float r0 = (cosI - eta * cosT) / fmaxf(cosI + eta * cosT, 1e-5f);
    float r1 = (eta * cosI - cosT) / fmaxf(eta * cosI + cosT, 1e-5f);
    return 0.5f * (r0 * r0 + r1 * r1);
}

__forceinline__ __device__ bool refract_vec(const float3& I, const float3& N, float eta, float3& out_T) {
    float NdotI = dot3(N, I);
    float k = 1.0f - eta * eta * (1.0f - NdotI * NdotI);
    if (k < 0.0f) {
        out_T = make_float3(0.0f, 0.0f, 0.0f);
        return false;
    }
    out_T = normalize3(eta * I - (eta * NdotI + sqrtf(k)) * N);
    return true;
}

__forceinline__ __device__ float3 reflect_vec(const float3& I, const float3& N) {
    return I - 2.0f * dot3(N, I) * N;
}

__forceinline__ __device__ float3 chiang_single_scatter_albedo(const float3& A) {
    float3 a = clamp3(A, 0.0f, 0.9999f);
    auto f = [](float x) {
        float s = 4.09712f + 4.20863f * x - sqrtf(fmaxf(9.59217f + 41.6808f * x + 17.7126f * x * x, 0.0f));
        return clampf(1.0f - s * s, 0.0f, 0.999f);
    };
    return make_float3(f(a.x), f(a.y), f(a.z));
}

__forceinline__ __device__ float3 sample_henyey_greenstein(const float3& rd, float g, float2 xi) {
    float cosT;
    if (fabsf(g) < 1e-3f) {
        cosT = 1.0f - 2.0f * xi.x;
    } else {
        float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi.x);
        cosT = (1.0f + g * g - sq * sq) / (2.0f * g);
    }
    float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    float phi = 2.0f * kPI * xi.y;
    float3 T, B;
    build_onb(rd, T, B);
    return normalize3(T * (cosf(phi) * sinT) + B * (sinf(phi) * sinT) + rd * cosT);
}

__forceinline__ __device__ bool trace_closest(
    const float3& ro, const float3& rd,
    float& hit_t, uint32_t& hit_tri, float2& bary, uint32_t& inst_id, uint32_t& proto_id
) {
    if (params.show_meshes == 0u || params.traversable == 0ULL) return false;
    uint32_t p0 = __float_as_uint(-1.0f);
    uint32_t p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;
    optixTraverse(
        params.traversable,
        ro, rd,
        0.0f, 1e16f, 0.0f,
        OptixVisibilityMask(0xFF),
        OPTIX_RAY_FLAG_NONE,
        uc_optix::RAY_TYPE_RADIANCE,
        uc_optix::RAY_TYPE_COUNT,
        uc_optix::RAY_TYPE_RADIANCE,
        p0, p1, p2, p3, p4, p5
    );
    optixReorder();
    optixInvoke(p0, p1, p2, p3, p4, p5);
    hit_t = __uint_as_float(p0);
    if (hit_t < 0.0f) return false;
    hit_tri = p1;
    bary = make_float2(__uint_as_float(p2), __uint_as_float(p3));
    inst_id = p4;
    proto_id = p5;
    return true;
}

__forceinline__ __device__ float3 trace_shadow(const float3& ro, const float3& rd, float max_t) {
    if (params.show_meshes == 0u || params.enable_shadows == 0 || params.traversable == 0ULL) return make_float3(1.0f, 1.0f, 1.0f);
    uint32_t p0 = __float_as_uint(1.0f);
    uint32_t p1 = __float_as_uint(1.0f);
    uint32_t p2 = __float_as_uint(1.0f);
    optixTrace(
        params.traversable,
        ro, rd,
        0.0f, max_t, 0.0f,
        OptixVisibilityMask(0xFF),
        OPTIX_RAY_FLAG_NONE,
        uc_optix::RAY_TYPE_SHADOW,
        uc_optix::RAY_TYPE_COUNT,
        uc_optix::RAY_TYPE_SHADOW,
        p0, p1, p2
    );
    return make_float3(__uint_as_float(p0), __uint_as_float(p1), __uint_as_float(p2));
}

__forceinline__ __device__ float3 unpack_spec_color_rgb8(float packed_f) {
    int p = __float2int_rn(packed_f);
    float r = static_cast<float>((p >> 16) & 255) / 255.0f;
    float g = static_cast<float>((p >> 8) & 255) / 255.0f;
    float b = static_cast<float>(p & 255) / 255.0f;
    return clamp3(make_float3(r, g, b), 0.0f, 1.0f);
}

__forceinline__ __device__ float3 eval_emission_mat12(const float4* m, float2 uv) {
    float3 em = f3(m[11]);
    int em_slot = __float2int_rn(m[11].w);
    if (has_tex_slot(em_slot)) {
        em *= sample_diff_tex(em_slot, uv);
    }
    return make_float3(fmaxf(em.x, 0.0f), fmaxf(em.y, 0.0f), fmaxf(em.z, 0.0f));
}

// --- Official ASWF MaterialX 3D Noise & Triplanar Reference Math (from lib/mx_noise.glsl) ---
__device__ uint32_t _cu_mx_rotl32(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

__device__ void _cu_mx_bjmix(uint32_t& a, uint32_t& b, uint32_t& c) {
    a -= c; a ^= _cu_mx_rotl32(c, 4);  c += b;
    b -= a; b ^= _cu_mx_rotl32(a, 6);  a += c;
    c -= b; c ^= _cu_mx_rotl32(b, 8);  b += a;
    a -= c; a ^= _cu_mx_rotl32(c, 16); c += b;
    b -= a; b ^= _cu_mx_rotl32(a, 19); a += c;
    c -= b; c ^= _cu_mx_rotl32(b, 4);  b += a;
}

__device__ uint32_t _cu_mx_bjfinal(uint32_t a, uint32_t b, uint32_t c) {
    c ^= b; c -= _cu_mx_rotl32(b, 14);
    a ^= c; a -= _cu_mx_rotl32(c, 11);
    b ^= a; b -= _cu_mx_rotl32(a, 25);
    c ^= b; c -= _cu_mx_rotl32(b, 16);
    a ^= c; a -= _cu_mx_rotl32(c, 4);
    b ^= a; b -= _cu_mx_rotl32(a, 14);
    c ^= b; c -= _cu_mx_rotl32(b, 24);
    return c;
}

__device__ uint32_t _cu_mx_hash_int3(int x, int y, int z) {
    uint32_t seed = 0xdeadbeefu + (3u << 2u) + 13u;
    return _cu_mx_bjfinal(seed + static_cast<uint32_t>(x), seed + static_cast<uint32_t>(y), seed + static_cast<uint32_t>(z));
}

__device__ uint3 _cu_mx_hash_vec3(int x, int y, int z) {
    uint32_t h = _cu_mx_hash_int3(x, y, z);
    uint32_t a = 0xdeadbeefu + (3u << 2u) + 13u + static_cast<uint32_t>(x);
    uint32_t b = 0xdeadbeefu + (3u << 2u) + 13u + static_cast<uint32_t>(y);
    uint32_t c = 0xdeadbeefu + (3u << 2u) + 13u + static_cast<uint32_t>(z);
    _cu_mx_bjmix(a, b, c);
    return make_uint3(h, _cu_mx_bjfinal(a + 1u, b, c), _cu_mx_bjfinal(a + 2u, b, c));
}

__device__ float _cu_mx_bits_to_01(uint32_t bits) {
    return static_cast<float>(bits) / 4294967295.0f;
}

__device__ float _cu_mx_fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ float _cu_mx_grad3(uint32_t hash, float x, float y, float z) {
    uint32_t h = hash & 15u;
    float u = (h < 8u) ? x : y;
    float v = (h < 4u) ? y : (((h == 12u) || (h == 14u)) ? x : z);
    return (((h & 1u) != 0u) ? -u : u) + (((h & 2u) != 0u) ? -v : v);
}

__noinline__ __device__ float cu_mx_perlin_noise_3d(const float3& p) {
    int X = static_cast<int>(floorf(p.x));
    int Y = static_cast<int>(floorf(p.y));
    int Z = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(X);
    float fy = p.y - static_cast<float>(Y);
    float fz = p.z - static_cast<float>(Z);
    float u = _cu_mx_fade(fx);
    float v = _cu_mx_fade(fy);
    float w = _cu_mx_fade(fz);
    float acc = 0.0f;
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        int dx = i & 1;
        int dy = (i >> 1) & 1;
        int dz = (i >> 2) & 1;
        float wx = dx ? u : (1.0f - u);
        float wy = dy ? v : (1.0f - v);
        float wz = dz ? w : (1.0f - w);
        float g = _cu_mx_grad3(
            _cu_mx_hash_int3(X + dx, Y + dy, Z + dz),
            fx - static_cast<float>(dx),
            fy - static_cast<float>(dy),
            fz - static_cast<float>(dz)
        );
        acc += g * (wx * wy * wz);
    }
    return 0.9820f * acc;
}

__device__ float cu_mx_cell_noise_3d(const float3& p) {
    return _cu_mx_bits_to_01(_cu_mx_hash_int3(static_cast<int>(floorf(p.x)), static_cast<int>(floorf(p.y)), static_cast<int>(floorf(p.z))));
}

__noinline__ __device__ float cu_mx_worley_noise_3d(const float3& p, float jitter, bool solid_style) {
    int ix = static_cast<int>(floorf(p.x));
    int iy = static_cast<int>(floorf(p.y));
    int iz = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(ix);
    float fy = p.y - static_cast<float>(iy);
    float fz = p.z - static_cast<float>(iz);
    float min_d2 = 1e6f;
    int bx = ix, by = iy, bz = iz;
    #pragma unroll 1
    for (int dx = -1; dx <= 1; ++dx) {
        #pragma unroll 1
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll 1
            for (int dz = -1; dz <= 1; ++dz) {
                int cx = ix + dx, cy = iy + dy, cz = iz + dz;
                uint3 hv = _cu_mx_hash_vec3(cx, cy, cz);
                float px = static_cast<float>(dx) + 0.5f + jitter * (_cu_mx_bits_to_01(hv.x) - 0.5f) - fx;
                float py = static_cast<float>(dy) + 0.5f + jitter * (_cu_mx_bits_to_01(hv.y) - 0.5f) - fy;
                float pz = static_cast<float>(dz) + 0.5f + jitter * (_cu_mx_bits_to_01(hv.z) - 0.5f) - fz;
                float d2 = px * px + py * py + pz * pz;
                if (d2 < min_d2) {
                    min_d2 = d2;
                    bx = cx; by = cy; bz = cz;
                }
            }
        }
    }
    if (solid_style) return _cu_mx_bits_to_01(_cu_mx_hash_int3(bx, by, bz));
    return sqrtf(min_d2);
}

__noinline__ __device__ float cu_mx_fractal_noise_3d(float3 p, int octaves, float lacunarity, float diminish) {
    float result = 0.0f;
    float amp = 1.0f;
    int oct = max(1, min(8, octaves));
    #pragma unroll 1
    for (int i = 0; i < oct; ++i) {
        result += amp * cu_mx_perlin_noise_3d(p);
        amp *= diminish;
        p = make_float3(p.x * lacunarity, p.y * lacunarity, p.z * lacunarity);
    }
    return result;
}

__noinline__ __device__ float3 eval_mtlx_proc3d_cuda(const float4* m, const float3& world_pos, const float3& world_norm, const float2& mat_uv) {
    int mode = __float2int_rn(m[14].x);
    if (mode <= 0) return make_float3(1.0f, 1.0f, 1.0f);
    int flags = __float2int_rn(m[14].z);
    int octaves = __float2int_rn(m[14].w);
    float3 freq = f3(m[15]);
    float jitter = clampf(m[15].w, 0.0f, 1.0f);
    float3 off = f3(m[16]);
    float lac = fmaxf(m[16].w, 1.0f);
    float3 amp = f3(m[17]);
    float dim = clampf(m[17].w, 0.0f, 1.0f);
    float pivot = m[18].x;
    float outmin = m[18].y;
    float outmax = m[18].z;
    float blend_p = fmaxf(m[18].w, 0.02f);
    bool do_clamp = (flags & 1) != 0;
    bool worley_solid = (flags & 2) != 0;
    bool is_unified = (flags & 4) != 0;

    if (mode == 7) {
        float px = mat_uv.x * freq.x + off.x;
        float py = mat_uv.y * freq.y + off.y;
        int parity = (static_cast<int>(floorf(px)) + static_cast<int>(floorf(py))) & 1;
        float3 c = (parity == 0) ? amp : make_float3(pivot, outmin, outmax);
        return make_float3(fmaxf(c.x, 0.0f), fmaxf(c.y, 0.0f), fmaxf(c.z, 0.0f));
    }

    if (mode == 8) {
        int sub = __float2int_rn(m[19].w);
        float coord = ((sub & 1) == 0) ? clampf(mat_uv.x, 0.0f, 1.0f) : clampf(mat_uv.y, 0.0f, 1.0f);
        float t = (sub >= 2) ? ((coord >= m[18].w) ? 1.0f : 0.0f) : coord;
        float3 c2 = make_float3(pivot, outmin, outmax);
        float3 c = amp + (c2 - amp) * t;
        return make_float3(fmaxf(c.x, 0.0f), fmaxf(c.y, 0.0f), fmaxf(c.z, 0.0f));
    }

    if (mode == 6) {
        float3 n = make_float3(fabsf(world_norm.x), fabsf(world_norm.y), fabsf(world_norm.z));
        float inv_b = 1.0f / blend_p;
        float w[3] = {
            powf(fmaxf(n.x, 1e-4f), inv_b),
            powf(fmaxf(n.y, 1e-4f), inv_b),
            powf(fmaxf(n.z, 1e-4f), inv_b)
        };
        float wsum = fmaxf(w[0] + w[1] + w[2], 1e-6f);

        float3 p = make_float3(world_pos.x * freq.x + off.x, world_pos.y * freq.y + off.y, world_pos.z * freq.z + off.z);
        int upaxis = __float2int_rn(m[19].w);
        float2 uvs[3] = {
            (upaxis == 2) ? make_float2(p.y, p.z) : make_float2(p.z, p.y),
            (upaxis == 0) ? make_float2(p.y, p.z) : make_float2(p.x, p.z),
            make_float2(p.x, p.y)
        };

        int slots[3] = { __float2int_rn(m[19].x), __float2int_rn(m[19].y), __float2int_rn(m[19].z) };
        int fb = has_tex_slot(slots[1]) ? slots[1] : (has_tex_slot(slots[0]) ? slots[0] : slots[2]);
        float3 col = make_float3(0.0f, 0.0f, 0.0f);
        #pragma unroll 1
        for (int a = 0; a < 3; ++a) {
            int s = has_tex_slot(slots[a]) ? slots[a] : fb;
            float3 ca = has_tex_slot(s) ? sample_diff_tex(s, uvs[a]) : f3(m[0]);
            col = col + ca * (w[a] / wsum);
        }
        return make_float3(
            outmin + col.x * (outmax - outmin),
            outmin + col.y * (outmax - outmin),
            outmin + col.z * (outmax - outmin)
        );
    }

    float3 p = make_float3(world_pos.x * freq.x + off.x, world_pos.y * freq.y + off.y, world_pos.z * freq.z + off.z);
    float3 res = make_float3(0.0f, 0.0f, 0.0f);
    if (mode == 5) {
        float3 offs[3] = {
            make_float3(0.0f, 0.0f, 0.0f),
            make_float3(19.3f, 7.1f, 3.7f),
            make_float3(37.1f, 23.9f, 11.3f)
        };
        float nv[3];
        #pragma unroll 1
        for (int c = 0; c < 3; ++c) {
            nv[c] = cu_mx_perlin_noise_3d(p + offs[c]);
        }
        res = make_float3(nv[0] * amp.x + pivot, nv[1] * amp.y + pivot, nv[2] * amp.z + pivot);
    } else if (mode == 4 && !is_unified) {
        float fn = cu_mx_fractal_noise_3d(p, octaves, lac, dim);
        res = make_float3(fn * amp.x + pivot, fn * amp.y + pivot, fn * amp.z + pivot);
    } else {
        float raw = 0.0f;
        if (mode == 1) raw = cu_mx_perlin_noise_3d(p) * 0.5f + 0.5f;
        else if (mode == 2) raw = cu_mx_cell_noise_3d(p);
        else if (mode == 3) raw = cu_mx_worley_noise_3d(p, jitter, worley_solid);
        else raw = cu_mx_fractal_noise_3d(p, octaves, lac, dim) * 0.5f + 0.5f;
        float mapped = outmin + raw * (outmax - outmin);
        res = make_float3(mapped * amp.x + pivot, mapped * amp.y + pivot, mapped * amp.z + pivot);
    }
    if (do_clamp) {
        float lo = fminf(outmin, outmax), hi = fmaxf(outmin, outmax);
        res = clamp3(res, lo, hi);
    }
    return make_float3(fmaxf(res.x, 0.0f), fmaxf(res.y, 0.0f), fmaxf(res.z, 0.0f));
}

__forceinline__ __device__ void sample_optix_light_geometry(
    const uc_optix::OptixLight& lt,
    const float3& P,
    uint32_t& rng,
    float3& out_L,
    float3& out_pos_or_dir,
    float& out_dist,
    float3& out_light_rad
) {
    bool is_dome_sun = (lt.is_dome_virtual != 0);
    float atten = 1.0f;
    float3 l_tint = f3(lt.color_size);

    if (lt.type == 0) {
        float3 ldir = normalize3(-f3(lt.dir));
        float half_ang = is_dome_sun ? 0.045f : (0.5f * clampf(lt.radius, 0.0f, 90.0f) * (kPI / 180.0f));
        if (half_ang > 1e-4f) {
            float3 lT, lB;
            build_onb(ldir, lT, lB);
            float rr = sqrtf(randf(rng)) * tanf(half_ang);
            float ph = 2.0f * kPI * randf(rng);
            ldir = normalize3(ldir + (lT * cosf(ph) + lB * sinf(ph)) * rr);
        }
        out_L = ldir;
        out_pos_or_dir = ldir;
        out_dist = 1e6f;
    } else if (lt.type == 2) {
        float2 j = rand2(rng);
        float3 lpos = f3(lt.pos) + f3(lt.right) * ((j.x - 0.5f) * fmaxf(lt.color_size.w, 0.001f))
                                 + f3(lt.up) * ((j.y - 0.5f) * fmaxf(lt.spot_size.x, 0.001f));
        if (params.has_rect_tex_array == 1 && lt.spot_size.w >= 0.0f) {
            int r_slot = static_cast<int>(rintf(lt.spot_size.w));
            float4 rt = tex2DLayered<float4>(params.rect_tex_array, j.x, j.y, r_slot);
            l_tint = make_float3(l_tint.x * fmaxf(rt.x, 0.0f), l_tint.y * fmaxf(rt.y, 0.0f), l_tint.z * fmaxf(rt.z, 0.0f));
        }
        float3 to_l = lpos - P;
        out_dist = sqrtf(fmaxf(dot3(to_l, to_l), 1e-12f));
        out_L = to_l / fmaxf(out_dist, 1e-5f);
        float emit_cos = fmaxf(dot3(-out_L, normalize3(f3(lt.dir))), 0.0f);
        atten = emit_cos / fmaxf(out_dist * out_dist, 0.005f);
        out_pos_or_dir = lpos;
    } else if (lt.type == 3) {
        float rr = sqrtf(randf(rng)) * fmaxf(lt.color_size.w, lt.radius);
        float ph = 2.0f * kPI * randf(rng);
        float3 lpos = f3(lt.pos) + (f3(lt.right) * cosf(ph) + f3(lt.up) * sinf(ph)) * rr;
        float3 to_l = lpos - P;
        out_dist = sqrtf(fmaxf(dot3(to_l, to_l), 1e-12f));
        out_L = to_l / fmaxf(out_dist, 1e-5f);
        float emit_cos = fmaxf(dot3(-out_L, normalize3(f3(lt.dir))), 0.0f);
        atten = emit_cos / fmaxf(out_dist * out_dist, 0.005f);
        out_pos_or_dir = lpos;
    } else if (lt.type == 4) {
        float3 axis = normalize3(f3(lt.right));
        float hlen = 0.5f * fmaxf(lt.spot_size.x, 0.001f);
        float t_seg = (randf(rng) - 0.5f) * 2.0f * hlen;
        float3 lpos = f3(lt.pos) + axis * t_seg;
        float rad = fmaxf(lt.radius, 0.0f);
        if (rad > 1e-4f) {
            float3 lT = normalize3(f3(lt.up));
            float3 lB = normalize3(cross3(axis, lT));
            float rr = sqrtf(randf(rng)) * rad;
            float ph = 2.0f * kPI * randf(rng);
            lpos += (lT * cosf(ph) + lB * sinf(ph)) * rr;
        }
        float3 to_l = lpos - P;
        out_dist = sqrtf(fmaxf(dot3(to_l, to_l), 1e-12f));
        out_L = to_l / fmaxf(out_dist, 1e-5f);
        atten = 1.0f / fmaxf(out_dist * out_dist, 0.005f);
        out_pos_or_dir = lpos;
    } else {
        float3 lpos = f3(lt.pos);
        float rad = fmaxf(lt.radius, 0.0f);
        if (rad > 1e-4f) {
            float3 lT, lB;
            build_onb(normalize3(P - lpos), lT, lB);
            float rr = sqrtf(randf(rng)) * rad;
            float ph = 2.0f * kPI * randf(rng);
            lpos += (lT * cosf(ph) + lB * sinf(ph)) * rr;
        }
        float3 to_l = lpos - P;
        out_dist = sqrtf(fmaxf(dot3(to_l, to_l), 1e-12f));
        out_L = to_l / fmaxf(out_dist, 1e-5f);
        atten = 1.0f / fmaxf(out_dist * out_dist, 0.005f);
        out_pos_or_dir = lpos;
    }

    // UsdLux.ShapingAPI cone + focus + focusTint + IES across ALL local light types
    if (lt.type > 0 && atten > 0.0f) {
        float3 spot_dir = normalize3(f3(lt.dir));
        float3 p_to_l = normalize3(f3(lt.pos) - P);
        float cos_theta = dot3(-p_to_l, spot_dir);
        if (lt.spot_size.y < 179.9f) {
            float outer_rad = clampf(lt.spot_size.y, 0.1f, 179.9f) * (kPI / 180.0f);
            float cos_outer = cosf(outer_rad);
            float cos_inner = cosf(outer_rad * (1.0f - clampf(lt.spot_size.z, 0.0f, 1.0f)));
            float t_cone = clampf((cos_theta - cos_outer) / fmaxf(fmaxf(cos_inner, cos_outer + 0.0001f) - cos_outer, 1e-5f), 0.0f, 1.0f);
            atten *= t_cone * t_cone * (3.0f - 2.0f * t_cone);
        }
        if (lt.up.w > 1e-4f) {
            float fw = powf(fmaxf(cos_theta, 0.0f), lt.up.w);
            l_tint = make_float3(
                lt.focus_tint.x + (1.0f - lt.focus_tint.x) * fw,
                lt.focus_tint.y + (1.0f - lt.focus_tint.y) * fw,
                lt.focus_tint.z + (1.0f - lt.focus_tint.z) * fw
            ) * l_tint;
        }
        if (params.has_ies_lut == 1 && params.ies_count > 0u && lt.shadow_focus.w >= 0.0f) {
            float ang_u = clampf(acosf(clampf(cos_theta, -1.0f, 1.0f)) / kPI, 0.0f, 1.0f);
            float row_v = (floorf(lt.shadow_focus.w + 0.5f) + 0.5f) / static_cast<float>(params.ies_count);
            float ies_val = tex2D<float>(params.ies_lut_tex, ang_u, row_v);
            atten *= fmaxf(ies_val, 0.0f);
        }
    }

    float i_scale = is_dome_sun ? 0.85f : kPI;
    out_light_rad = l_tint * (lt.intensity * i_scale * atten);
}

__forceinline__ __device__ float3 eval_optix_light_shadow(
    const uc_optix::OptixLight& lt, const float3& ro, const float3& L, float max_t
) {
    if (lt.pos.w < 0.5f || params.enable_shadows == 0) {
        return make_float3(1.0f, 1.0f, 1.0f);
    }
    float3 raw = trace_shadow(ro, L, max_t);
    float3 sc = f3(lt.shadow_focus);
    return make_float3(
        sc.x + (1.0f - sc.x) * raw.x,
        sc.y + (1.0f - sc.y) * raw.y,
        sc.z + (1.0f - sc.z) * raw.z
    );
}

__forceinline__ __device__ uint32_t sample_optix_light_cdf(float u, float& out_pmf) {
    const uint32_t nl = params.num_lights;
    if (nl == 0u || !params.d_light_cdf || params.light_cdf_valid == 0u) {
        out_pmf = (nl > 0u) ? (1.0f / static_cast<float>(nl)) : 1.0f;
        return (nl > 0u) ? min(static_cast<uint32_t>(clampf(u, 0.0f, 0.99999994f) * static_cast<float>(nl)), nl - 1u) : 0u;
    }
    float u_c = clampf(u, 1e-7f, 0.99999994f);
    uint32_t lo = 0u;
    uint32_t hi = nl;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (params.d_light_cdf[mid] <= u_c) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float c0 = params.d_light_cdf[lo];
    float c1 = params.d_light_cdf[lo + 1u];
    out_pmf = fmaxf(c1 - c0, 1e-7f);
    return lo;
}

__forceinline__ __device__ float3 eval_direct_nee(
    const float3& P, const float3& geom_face_N, const float3& N, const float3& V, float hit_t,
    const float3& base_col, float roughness, float metallic, const float3& F0,
    float spec_prob, float diff_weight, uint32_t& rng,
    float coat_w = 0.0f, float coat_r = 0.1f, float coat_ior = 1.5f,
    const float3& coat_col = make_float3(1.0f, 1.0f, 1.0f)
) {
    float3 direct_Lo = make_float3(0.0f, 0.0f, 0.0f);
    float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
    float coat_f0 = 0.04f;
    float base_coat_atten = 1.0f;
    if (coat_w > 0.005f) {
        float cr0 = (fmaxf(coat_ior, 1.0f) - 1.0f) / fmaxf(coat_ior + 1.0f, 1.001f);
        coat_f0 = cr0 * cr0;
        float omv = clampf(1.0f - fmaxf(dot3(N, V), 0.0f), 0.0f, 1.0f);
        float Fc_v = coat_f0 + (1.0f - coat_f0) * (omv * omv * omv * omv * omv);
        base_coat_atten = 1.0f - clampf(coat_w, 0.0f, 1.0f) * Fc_v;
    }

    if (params.lighting_mode == 1) {
        if (params.has_dome_light != 0 && params.has_dome_cdf == 1 && params.has_dome_map == 1 && params.sky_color.w > 1e-5f) {
            float3 L_env, L_rad;
            float pdf_env;
            sample_dome_importance(rand2(rng), L_env, L_rad, pdf_env);
            float ndl = fmaxf(dot3(N, L_env), 0.0f);
            if (ndl > 0.0005f && dot3(geom_face_N, L_env) > -0.1f) {
                float3 sh_vis = trace_shadow(P + geom_face_N * eps_s, L_env, 1e6f);
                if (max3(sh_vis) > 0.002f) {
                    float3 H = normalize3(V + L_env);
                    float NDF = DistributionGGX(N, H, roughness);
                    float G = GeometrySmithGGX(N, V, L_env, roughness);
                    float3 F = fresnelSchlick(fmaxf(dot3(H, V), 0.0f), F0);
                    float3 spec = (F * (NDF * G)) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                    float3 kD = (make_float3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
                    float3 diff = (params.enable_diffuse == 1) ? ((kD * diff_weight * base_col) / kPI) : make_float3(0.0f, 0.0f, 0.0f);
                    float3 sp = (params.enable_specular == 1) ? spec : make_float3(0.0f, 0.0f, 0.0f);
                    float pdf_brdf = eval_brdf_pdf(N, V, L_env, roughness, spec_prob);
                    float w_nee = (pdf_env * pdf_env) / fmaxf(pdf_env * pdf_env + pdf_brdf * pdf_brdf, 1e-8f);
                    float3 coat_term = make_float3(0.0f, 0.0f, 0.0f);
                    if (coat_w > 0.005f && params.enable_specular == 1) {
                        float cr = clampf(coat_r, 0.04f, 1.0f);
                        float Dc = DistributionGGX(N, H, cr);
                        float Gc = GeometrySmithGGX(N, V, L_env, cr);
                        float omh = clampf(1.0f - fmaxf(dot3(H, V), 0.0f), 0.0f, 1.0f);
                        float Fc = coat_f0 + (1.0f - coat_f0) * (omh * omh * omh * omh * omh);
                        float c_sp = (Dc * Gc * Fc) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                        coat_term = coat_col * (coat_w * c_sp);
                    }
                    direct_Lo += ((diff + sp) * base_coat_atten + coat_term) * ndl * L_rad * sh_vis * (w_nee / fmaxf(pdf_env, 1e-5f));
                }
            }
        }

        const uint32_t nl = (params.d_lights != nullptr) ? params.num_lights : 0u;
        const bool use_cdf = (nl > 8u && params.d_light_cdf != nullptr && params.light_cdf_valid != 0u);
        const uint32_t n_iters = use_cdf ? 4u : nl;
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t li = iter;
            float nee_w = 1.0f;
            if (use_cdf) {
                float u_s = (static_cast<float>(iter) + randf(rng)) / static_cast<float>(n_iters);
                float pmf = 1.0f;
                li = sample_optix_light_cdf(u_s, pmf);
                nee_w = 1.0f / (static_cast<float>(n_iters) * pmf);
            }
            const uc_optix::OptixLight& lt = params.d_lights[li];
            float3 L, pos_or_dir, l_rad;
            float dist_to_l = 1e6f;
            sample_optix_light_geometry(lt, P, rng, L, pos_or_dir, dist_to_l, l_rad);

            float ndl = fmaxf(dot3(N, L), 0.0f);
            if (ndl > 0.0005f && dot3(geom_face_N, L) > -0.1f && max3(l_rad) > 0.0f) {
                float3 sh_vis = eval_optix_light_shadow(lt, P + geom_face_N * eps_s, L, dist_to_l - 0.01f);
                if (max3(sh_vis) > 0.002f) {
                    float3 H = normalize3(V + L);
                    float NDF = DistributionGGX(N, H, roughness);
                    float G = GeometrySmithGGX(N, V, L, roughness);
                    float3 F = fresnelSchlick(fmaxf(dot3(H, V), 0.0f), F0);
                    float3 spec = (F * (NDF * G)) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                    float3 kD = (make_float3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
                    float d_mult = fmaxf(lt.dir.w, 0.0f);
                    float s_mult = fmaxf(lt.right.w, 0.0f);
                    float3 diff = (params.enable_diffuse == 1) ? (((kD * diff_weight * base_col) / kPI) * d_mult) : make_float3(0.0f, 0.0f, 0.0f);
                    float3 sp = (params.enable_specular == 1) ? (spec * s_mult) : make_float3(0.0f, 0.0f, 0.0f);
                    float3 coat_term = make_float3(0.0f, 0.0f, 0.0f);
                    if (coat_w > 0.005f && params.enable_specular == 1 && s_mult > 0.0f) {
                        float cr = clampf(coat_r, 0.04f, 1.0f);
                        float Dc = DistributionGGX(N, H, cr);
                        float Gc = GeometrySmithGGX(N, V, L, cr);
                        float omh = clampf(1.0f - fmaxf(dot3(H, V), 0.0f), 0.0f, 1.0f);
                        float Fc = coat_f0 + (1.0f - coat_f0) * (omh * omh * omh * omh * omh);
                        float c_sp = (Dc * Gc * Fc) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                        coat_term = coat_col * (coat_w * c_sp * s_mult);
                    }
                    direct_Lo += ((diff + sp) * base_coat_atten + coat_term) * ndl * l_rad * sh_vis * nee_w;
                }
            }
        }
    } else if (params.lighting_mode == 0 && params.has_dome_light == 0) {
        float3 key_dir = normalize3(make_float3(0.45f, 0.78f, 0.42f));
        float ndl = fmaxf(dot3(N, key_dir), 0.0f);
        if (ndl > 0.001f) {
            float3 sh_vis = trace_shadow(P + geom_face_N * eps_s, key_dir, 1e5f);
            if (max3(sh_vis) > 0.002f) {
                float3 H = normalize3(V + key_dir);
                float NDF = DistributionGGX(N, H, roughness);
                float G = GeometrySmithGGX(N, V, key_dir, roughness);
                float3 F = fresnelSchlick(fmaxf(dot3(H, V), 0.0f), F0);
                float3 spec = (F * (NDF * G)) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                float3 kD = (make_float3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
                float3 diff = (params.enable_diffuse == 1) ? ((kD * diff_weight * base_col) / kPI) : make_float3(0.0f, 0.0f, 0.0f);
                float3 sp = (params.enable_specular == 1) ? spec : make_float3(0.0f, 0.0f, 0.0f);
                float3 coat_term = make_float3(0.0f, 0.0f, 0.0f);
                if (coat_w > 0.005f && params.enable_specular == 1) {
                    float cr = clampf(coat_r, 0.04f, 1.0f);
                    float Dc = DistributionGGX(N, H, cr);
                    float Gc = GeometrySmithGGX(N, V, key_dir, cr);
                    float omh = clampf(1.0f - fmaxf(dot3(H, V), 0.0f), 0.0f, 1.0f);
                    float Fc = coat_f0 + (1.0f - coat_f0) * (omh * omh * omh * omh * omh);
                    float c_sp = (Dc * Gc * Fc) / fmaxf(4.0f * fmaxf(dot3(N, V), 0.0f) * ndl, 1e-4f);
                    coat_term = coat_col * (coat_w * c_sp);
                }
                direct_Lo += ((diff + sp) * base_coat_atten + coat_term) * ndl * 1.4f * sh_vis;
            }
        }
    }
    return direct_Lo;
}

#ifdef UC_HAS_MDL
__forceinline__ __device__ float3 eval_direct_nee_mdl(
    const uc_optix::UcMdlMaterialRecord& rec,
    mi::neuraylib::Shading_state_material& mdl_state,
    const mi::neuraylib::Resource_data& res_data,
    const float3& P, const float3& geom_face_N, const float3& V, float hit_t,
    const float3& ior1, const float3& ior2,
    uint32_t& rng
) {
    float3 direct_Lo = make_float3(0.0f, 0.0f, 0.0f);
    if (rec.bsdf_evaluate_idx < 0) return direct_Lo;
    const float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
    const float3 N = make_float3(mdl_state.normal.x, mdl_state.normal.y, mdl_state.normal.z);

    auto eval_mdl_bsdf_ds = [&](const float3& L, float3& out_diff, float3& out_spec, float& out_pdf) {
        mi::neuraylib::Bsdf_evaluate_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_RGB> ed = {};
        ed.ior1 = ior1;
        ed.ior2 = ior2;
        ed.k1 = V;
        ed.k2 = L;
        ed.flags = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
        optixDirectCall<void>(
            static_cast<unsigned int>(rec.bsdf_evaluate_idx),
            &ed, &mdl_state, &res_data, reinterpret_cast<const char*>(rec.arg_block_ptr)
        );
        out_diff = make_float3(ed.bsdf_diffuse.x, ed.bsdf_diffuse.y, ed.bsdf_diffuse.z);
        out_spec = make_float3(ed.bsdf_glossy.x, ed.bsdf_glossy.y, ed.bsdf_glossy.z);
        out_pdf = ed.pdf;
    };

    if (params.lighting_mode == 1) {
        if (params.has_dome_light != 0 && params.has_dome_cdf == 1 && params.has_dome_map == 1 && params.sky_color.w > 1e-5f) {
            float3 L_env, L_rad;
            float pdf_env = 0.0f;
            sample_dome_importance(rand2(rng), L_env, L_rad, pdf_env);
            if (dot3(geom_face_N, L_env) > -0.1f && pdf_env > 1e-6f) {
                float3 sh_vis = trace_shadow(P + geom_face_N * eps_s, L_env, 1e6f);
                if (max3(sh_vis) > 0.002f) {
                    float3 b_diff, b_spec; float pdf_brdf = 0.0f;
                    eval_mdl_bsdf_ds(L_env, b_diff, b_spec, pdf_brdf);
                    float3 bsdf_val = b_diff + b_spec;
                    float w_nee = (pdf_env * pdf_env) / fmaxf(pdf_env * pdf_env + pdf_brdf * pdf_brdf, 1e-8f);
                    direct_Lo += bsdf_val * L_rad * sh_vis * (w_nee / fmaxf(pdf_env, 1e-5f));
                }
            }
        }

        const uint32_t nl = (params.d_lights != nullptr) ? params.num_lights : 0u;
        const bool use_cdf = (nl > 8u && params.d_light_cdf != nullptr && params.light_cdf_valid != 0u);
        const uint32_t n_iters = use_cdf ? 4u : nl;
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t li = iter;
            float nee_w = 1.0f;
            if (use_cdf) {
                float u_s = (static_cast<float>(iter) + randf(rng)) / static_cast<float>(n_iters);
                float pmf = 1.0f;
                li = sample_optix_light_cdf(u_s, pmf);
                nee_w = 1.0f / (static_cast<float>(n_iters) * pmf);
            }
            const uc_optix::OptixLight& lt = params.d_lights[li];
            float3 L, pos_or_dir, l_rad;
            float dist_to_l = 1e6f;
            sample_optix_light_geometry(lt, P, rng, L, pos_or_dir, dist_to_l, l_rad);

            if ((dot3(geom_face_N, L) > -0.1f || rec.thin_walled) && max3(l_rad) > 0.0f) {
                float3 ro_s = P + ((dot3(geom_face_N, L) >= 0.0f) ? geom_face_N : -geom_face_N) * eps_s;
                float3 sh_vis = eval_optix_light_shadow(lt, ro_s, L, dist_to_l - 0.01f);
                if (max3(sh_vis) > 0.002f) {
                    float3 b_diff, b_spec; float dummy_pdf = 0.0f;
                    eval_mdl_bsdf_ds(L, b_diff, b_spec, dummy_pdf);
                    float3 bsdf_val = b_diff * fmaxf(lt.dir.w, 0.0f) + b_spec * fmaxf(lt.right.w, 0.0f);
                    direct_Lo += bsdf_val * l_rad * sh_vis * nee_w;
                }
            }
        }
    } else if (params.lighting_mode == 0 && params.has_dome_light == 0) {
        float3 key_dir = normalize3(make_float3(0.45f, 0.78f, 0.42f));
        if (dot3(N, key_dir) > 0.001f) {
            float3 sh_vis = trace_shadow(P + geom_face_N * eps_s, key_dir, 1e5f);
            if (max3(sh_vis) > 0.002f) {
                float3 b_diff, b_spec; float dummy_pdf = 0.0f;
                eval_mdl_bsdf_ds(key_dir, b_diff, b_spec, dummy_pdf);
                direct_Lo += (b_diff + b_spec) * 1.4f * sh_vis;
            }
        }
    }
    return direct_Lo;
}
#endif

__forceinline__ __device__ float3 trace_path(
    const float3& ro_in, const float3& rd_in, uint32_t& rng,
    float3& first_N, float& first_t, float3& first_alb, float& first_hit_mask,
    uint32_t& first_tri, float2& first_bary, uint32_t& first_inst_id, uint32_t& first_proto_id,
    bool start_secondary = false, int max_b_override = -1, float init_brdf_pdf = 1.0f,
    bool start_from_hit = false, float pre_hit_t = -1.0f, uint32_t pre_hit_tri = 0u,
    float2 pre_bary = make_float2(0.0f, 0.0f), uint32_t pre_inst_id = 0u, uint32_t pre_proto_id = 0u
) {
    float3 radiance = make_float3(0.0f, 0.0f, 0.0f);
    float3 throughput = make_float3(1.0f, 1.0f, 1.0f);
    float3 ro = ro_in;
    float3 rd = rd_in;

    first_N = make_float3(0.0f, 1.0f, 0.0f);
    first_t = -1.0f;
    first_alb = make_float3(0.0f, 0.0f, 0.0f);
    first_hit_mask = 0.0f;
    first_tri = 0u;
    first_bary = make_float2(0.0f, 0.0f);
    first_inst_id = 0u;
    first_proto_id = 0u;

    int max_b = (max_b_override > 0) ? max_b_override : max(static_cast<int>(params.max_bounces), 1);
    int diff_bounces = 0;
    int trans_bounces = 0;
    float last_brdf_pdf = init_brdf_pdf;
    bool in_glass = false;
    float3 glass_sigma_a = make_float3(0.0f, 0.0f, 0.0f);

    int max_steps = max_b + 24;
    for (int iter = 0; iter <= max_steps; ++iter) {
        float hit_t = -1.0f;
        uint32_t hit_tri = 0, inst_id = 0, proto_id = 0;
        float2 bary = make_float2(0.0f, 0.0f);

        bool got_hit = false;
        if (iter == 0 && start_from_hit && pre_hit_t > 0.0f) {
            hit_t = pre_hit_t;
            hit_tri = pre_hit_tri;
            bary = pre_bary;
            inst_id = pre_inst_id;
            proto_id = pre_proto_id;
            got_hit = true;
        } else {
            got_hit = trace_closest(ro, rd, hit_t, hit_tri, bary, inst_id, proto_id);
        }
        if (!got_hit) {
            float3 sky = make_float3(0.0f, 0.0f, 0.0f);
            bool is_primary = (!start_secondary && diff_bounces == 0 && trans_bounces == 0);
            if (is_primary) {
                sky = (params.show_dome_bg == 1 && params.has_dome_light != 0) ? sample_dome(rd) : f3(params.bg_color);
            } else {
                if (params.has_dome_light != 0) {
                    if (params.has_dome_cdf == 1 && params.has_dome_map == 1) {
                        sky = sample_dome(rd);
                        float pdf_e = dome_env_pdf(rd);
                        float w_mis = (last_brdf_pdf * last_brdf_pdf) / fmaxf(last_brdf_pdf * last_brdf_pdf + pdf_e * pdf_e, 1e-8f);
                        sky *= w_mis;
                    } else {
                        sky = sample_dome(rd);
                        float dome_cap = fmaxf(8.0f * fmaxf(params.sky_color.w, 0.1f), 1.0f);
                        float sm = max3(sky);
                        if (sm > dome_cap) sky *= dome_cap / sm;
                    }
                } else if (params.lighting_mode == 0) {
                    sky = mix3(make_float3(0.18f, 0.20f, 0.24f), make_float3(0.92f, 0.96f, 1.02f), 0.5f + 0.5f * rd.y);
                }
            }
            if (diff_bounces > 0 && params.firefly_clamp > 0.1f) {
                float m = max3(sky);
                if (m > params.firefly_clamp * 2.0f) sky *= (params.firefly_clamp * 2.0f) / m;
            }
            radiance += throughput * sky;
            break;
        }

        if (in_glass) {
            const float mpu = (params.meters_per_unit > 1e-4f) ? params.meters_per_unit : 1.0f;
            const float hit_t_m = fmaxf(hit_t, 0.0f) * mpu;
            throughput *= make_float3(
                expf(-glass_sigma_a.x * hit_t_m),
                expf(-glass_sigma_a.y * hit_t_m),
                expf(-glass_sigma_a.z * hit_t_m)
            );
        }

        const uc_optix::ProtoGeomData& pg = params.proto_geoms[proto_id];
        float w = 1.0f - bary.x - bary.y;
        uint32_t i0 = hit_tri * 3u;
        float4 v0 = pg.v4[i0], v1 = pg.v4[i0 + 1u], v2 = pg.v4[i0 + 2u];
        float4 n0 = pg.n4[i0], n1 = pg.n4[i0 + 1u], n2 = pg.n4[i0 + 2u];
        float4 t0 = pg.t4[i0], t1 = pg.t4[i0 + 1u], t2 = pg.t4[i0 + 2u];

        float3 P = ro + rd * hit_t;
        float3 N_geo = normalize3(f3(n0) * w + f3(n1) * bary.x + f3(n2) * bary.y);
        float3 tri_cross = cross3(f3(v1) - f3(v0), f3(v2) - f3(v0));
        float3 n_avg = f3(n0) + f3(n1) + f3(n2);
        float3 tri_N_raw = (dot3(tri_cross, tri_cross) > 1e-12f) ? normalize3(tri_cross) : N_geo;
        if (dot3(tri_N_raw, n_avg) < 0.0f) tri_N_raw = -tri_N_raw;
        N_geo = transform_norm(inst_id, N_geo);
        tri_N_raw = transform_norm(inst_id, tri_N_raw);

        float2 uv = make_float2(
            w * v0.w + bary.x * v1.w + bary.y * v2.w,
            w * n0.w + bary.x * n1.w + bary.y * n2.w
        );

#ifdef UC_HAS_MDL
        if (pg.mdl_mat_slot >= 0
            && pg.mdl_mat_slot < static_cast<int32_t>(params.num_mdl_materials)
            && params.mdl_materials != nullptr
            && params.mdl_tex_handler != nullptr) {
            const uc_optix::UcMdlMaterialRecord& mdl_rec = params.mdl_materials[pg.mdl_mat_slot];
            if (mdl_rec.bsdf_init_idx >= 0 && mdl_rec.bsdf_sample_idx >= 0 && mdl_rec.bsdf_evaluate_idx >= 0) {
                float nd_tri = dot3(tri_N_raw, -rd);
                float nd_geo = dot3(N_geo, -rd);
                bool entering = in_glass
                    ? ((nd_tri > 0.08f) && (nd_geo > 0.05f))
                    : ((nd_tri >= 0.0f) || (nd_geo >= -0.08f && dot3(tri_N_raw, N_geo) > 0.2f));
                float3 geom_face_N = entering ? tri_N_raw : -tri_N_raw;
                if (dot3(geom_face_N, -rd) < 0.0f) {
                    geom_face_N = (dot3(N_geo, -rd) >= 0.0f)
                        ? N_geo
                        : normalize3(geom_face_N - rd * (dot3(geom_face_N, -rd) - 0.05f));
                }
                float3 N_mdl = entering ? N_geo : -N_geo;
                float3 T_w, B_w;
                float3 T_interp = transform_tan(inst_id, f3(t0) * w + f3(t1) * bary.x + f3(t2) * bary.y);
                if (dot3(T_interp, T_interp) > 1e-6f) {
                    T_w = normalize3(T_interp - N_mdl * dot3(T_interp, N_mdl));
                    float h_sign = ((w * t0.w + bary.x * t1.w + bary.y * t2.w) < 0.0f) ? -1.0f : 1.0f;
                    B_w = cross3(N_mdl, T_w) * h_sign;
                } else {
                    build_onb(N_mdl, T_w, B_w);
                }

                float2 uv1 = uv;
                if (pg.has_uv1 != 0 && pg.uv1 != nullptr) {
                    float2 u1_0 = pg.uv1[i0], u1_1 = pg.uv1[i0 + 1u], u1_2 = pg.uv1[i0 + 2u];
                    uv1 = make_float2(
                        w * u1_0.x + bary.x * u1_1.x + bary.y * u1_2.x,
                        w * u1_0.y + bary.x * u1_1.y + bary.y * u1_2.y
                    );
                }

                mi::neuraylib::tct_float3 tc_arr[2] = {
                    make_float3(uv.x, uv.y, 0.0f),
                    make_float3(uv1.x, uv1.y, 0.0f)
                };
                mi::neuraylib::tct_float3 tu_arr[2] = { T_w, T_w };
                mi::neuraylib::tct_float3 tv_arr[2] = { B_w, B_w };
                mi::neuraylib::tct_float4_a16 text_res[16] = {};

                mi::neuraylib::Shading_state_material mdl_state = {};
                mdl_state.normal = N_mdl;
                mdl_state.geom_normal = geom_face_N;
                mdl_state.position = P;
                mdl_state.animation_time = 0.0f;
                mdl_state.text_coords = tc_arr;
                mdl_state.tangent_u = tu_arr;
                mdl_state.tangent_v = tv_arr;
                mdl_state.text_results = text_res;
                mdl_state.ro_data_segment = reinterpret_cast<const char*>(mdl_rec.ro_data_ptr);
                {
                    const uc_optix::InstXformData& xf_mdl = params.inst_xforms[inst_id];
                    mdl_state.world_to_object = reinterpret_cast<const mi::neuraylib::tct_float4_a16*>(xf_mdl.world_to_obj_rows);
                    mdl_state.object_to_world = reinterpret_cast<const mi::neuraylib::tct_float4_a16*>(xf_mdl.obj_to_world_rows);
                }
                mdl_state.object_id = static_cast<mi::neuraylib::tct_int>(inst_id);
                mdl_state.meters_per_scene_unit = (params.meters_per_unit > 1e-5f) ? params.meters_per_unit : 1.0f;

                mi::neuraylib::Resource_data res_data;
                res_data.shared_data = nullptr;
                res_data.texture_handler = reinterpret_cast<const mi::neuraylib::Texture_handler_base*>(params.mdl_tex_handler);

                const char* mdl_arg_block = reinterpret_cast<const char*>(mdl_rec.arg_block_ptr);

                float cut_op = mdl_rec.cutout_const;
                if (mdl_rec.cutout_idx >= 0) {
                    optixDirectCall<void>(
                        static_cast<unsigned int>(mdl_rec.cutout_idx),
                        &cut_op, &mdl_state, &res_data, mdl_arg_block
                    );
                }
                if (cut_op < 0.99f && randf(rng) > clampf(cut_op, 0.0f, 1.0f)) {
                    ro = P + rd * fmaxf(hit_t * 0.0005f, 0.002f);
                    continue;
                }

                optixDirectCall<void>(
                    static_cast<unsigned int>(mdl_rec.bsdf_init_idx),
                    &mdl_state, &res_data, mdl_arg_block
                );

                float3 N = normalize3(make_float3(mdl_state.normal.x, mdl_state.normal.y, mdl_state.normal.z));
                float ndg = dot3(N, geom_face_N);
                if (ndg < 0.05f) N = normalize3(N + geom_face_N * (0.05f - ndg));
                float ndv_n = dot3(N, -rd);
                if (ndv_n < 0.05f) N = normalize3(N + (-rd) * (0.05f - ndv_n));
                mdl_state.normal = N;

                float3 em_int = make_float3(0.0f, 0.0f, 0.0f);
                if (mdl_rec.emit_int_idx >= 0) {
                    float em_rgb[3] = {0.0f, 0.0f, 0.0f};
                    optixDirectCall<void>(
                        static_cast<unsigned int>(mdl_rec.emit_int_idx),
                        em_rgb, &mdl_state, &res_data, mdl_arg_block
                    );
                    em_int = make_float3(fmaxf(em_rgb[0], 0.0f), fmaxf(em_rgb[1], 0.0f), fmaxf(em_rgb[2], 0.0f));
                } else if (mdl_rec.emit_const_pad.w > 0.5f) {
                    em_int = make_float3(
                        fmaxf(mdl_rec.emit_const_pad.x, 0.0f),
                        fmaxf(mdl_rec.emit_const_pad.y, 0.0f),
                        fmaxf(mdl_rec.emit_const_pad.z, 0.0f)
                    );
                }
                if (em_int.x > 0.0f || em_int.y > 0.0f || em_int.z > 0.0f) {
                    if (mdl_rec.edf_init_idx >= 0 && mdl_rec.edf_evaluate_idx >= 0) {
                        mi::neuraylib::tct_float4_a16 edf_tex_res[16] = {};
                        mi::neuraylib::Shading_state_material edf_state = mdl_state;
                        edf_state.text_results = edf_tex_res;
                        optixDirectCall<void>(
                            static_cast<unsigned int>(mdl_rec.edf_init_idx),
                            &edf_state, &res_data, mdl_arg_block
                        );
                        mi::neuraylib::Edf_evaluate_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_RGB> edf_ev = {};
                        edf_ev.k1 = -rd;
                        optixDirectCall<void>(
                            static_cast<unsigned int>(mdl_rec.edf_evaluate_idx),
                            &edf_ev, &edf_state, &res_data, mdl_arg_block
                        );
                        radiance += throughput * em_int * make_float3(
                            fmaxf(edf_ev.edf.x, 0.0f),
                            fmaxf(edf_ev.edf.y, 0.0f),
                            fmaxf(edf_ev.edf.z, 0.0f)
                        );
                    } else {
                        radiance += throughput * em_int;
                    }
                }

                float3 ior1 = (entering || mdl_rec.thin_walled)
                    ? make_float3(1.0f, 1.0f, 1.0f)
                    : make_float3(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR, MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR, MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR);
                float3 ior2 = (entering || mdl_rec.thin_walled)
                    ? make_float3(MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR, MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR, MI_NEURAYLIB_BSDF_USE_MATERIAL_IOR)
                    : make_float3(1.0f, 1.0f, 1.0f);
                float3 V = -rd;

                if (first_hit_mask < 0.5f) {
                    first_N = N;
                    first_t = hit_t;
                    first_tri = hit_tri;
                    first_bary = bary;
                    first_inst_id = inst_id;
                    first_proto_id = proto_id;
                    float3 est_alb = make_float3(0.5f, 0.5f, 0.5f);
                    if (mdl_rec.bsdf_aux_idx >= 0) {
                        mi::neuraylib::Bsdf_auxiliary_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_RGB> aux = {};
                        aux.ior1 = ior1;
                        aux.ior2 = ior2;
                        aux.k1 = V;
                        aux.flags = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
                        optixDirectCall<void>(
                            static_cast<unsigned int>(mdl_rec.bsdf_aux_idx),
                            &aux, &mdl_state, &res_data, mdl_arg_block
                        );
                        float ax = aux.albedo_diffuse.x + aux.albedo_glossy.x;
                        float ay = aux.albedo_diffuse.y + aux.albedo_glossy.y;
                        float az = aux.albedo_diffuse.z + aux.albedo_glossy.z;
                        if (isfinite(ax) && isfinite(ay) && isfinite(az)) {
                            est_alb = make_float3(fmaxf(ax, 0.0f), fmaxf(ay, 0.0f), fmaxf(az, 0.0f));
                        }
                        if (isfinite(aux.normal.x) && isfinite(aux.normal.y) && isfinite(aux.normal.z)) {
                            float nlen2 = aux.normal.x * aux.normal.x + aux.normal.y * aux.normal.y + aux.normal.z * aux.normal.z;
                            if (nlen2 > 1e-8f) {
                                float inv_l = rsqrtf(nlen2);
                                first_N = make_float3(aux.normal.x * inv_l, aux.normal.y * inv_l, aux.normal.z * inv_l);
                            }
                        }
                    } else {
                        mi::neuraylib::Bsdf_evaluate_data<mi::neuraylib::DF_HSM_NONE, mi::neuraylib::TCCM_RGB> ea = {};
                        ea.ior1 = ior1;
                        ea.ior2 = ior2;
                        ea.k1 = V;
                        ea.k2 = N;
                        ea.flags = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
                        optixDirectCall<void>(
                            static_cast<unsigned int>(mdl_rec.bsdf_evaluate_idx),
                            &ea, &mdl_state, &res_data, mdl_arg_block
                        );
                        est_alb = make_float3(
                            (ea.bsdf_diffuse.x + ea.bsdf_glossy.x) * kPI,
                            (ea.bsdf_diffuse.y + ea.bsdf_glossy.y) * kPI,
                            (ea.bsdf_diffuse.z + ea.bsdf_glossy.z) * kPI
                        );
                    }
                    first_alb = clamp3(est_alb, 0.03f, 1.0f);
                    first_hit_mask = 1.0f;
                    if (params.lighting_mode == 2) {
                        radiance = first_alb * 1.8f;
                        break;
                    }
                }

                float3 direct_Lo = eval_direct_nee_mdl(mdl_rec, mdl_state, res_data, P, geom_face_N, V, hit_t, ior1, ior2, rng);
                if (params.firefly_clamp > 0.1f) {
                    float nee_cap = (diff_bounces > 0 || trans_bounces > 0)
                        ? ((params.interactive_mode != 0u) ? fminf(params.firefly_clamp, 4.0f) : params.firefly_clamp)
                        : ((params.interactive_mode != 0u) ? (fminf(params.firefly_clamp, 4.0f) * 1.5f) : (params.firefly_clamp * 2.5f));
                    float dm = max3(direct_Lo);
                    if (dm > nee_cap) direct_Lo *= nee_cap / dm;
                }
                radiance += throughput * direct_Lo;

                mi::neuraylib::Bsdf_sample_data<mi::neuraylib::TCCM_RGB> sd = {};
                sd.ior1 = ior1;
                sd.ior2 = ior2;
                sd.k1 = V;
                sd.xi = make_float4(randf(rng), randf(rng), randf(rng), randf(rng));
                sd.flags = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
                optixDirectCall<void>(
                    static_cast<unsigned int>(mdl_rec.bsdf_sample_idx),
                    &sd, &mdl_state, &res_data, mdl_arg_block
                );
                if (sd.event_type == mi::neuraylib::BSDF_EVENT_ABSORB
                    || (sd.bsdf_over_pdf.x <= 1e-6f && sd.bsdf_over_pdf.y <= 1e-6f && sd.bsdf_over_pdf.z <= 1e-6f)) {
                    break;
                }

                bool is_trans = (sd.event_type & mi::neuraylib::BSDF_EVENT_TRANSMISSION) != 0;
                bool is_spec_refl = (!is_trans) && (trans_bounces > 0) && ((sd.event_type & mi::neuraylib::BSDF_EVENT_SPECULAR) != 0);
                if (is_trans || is_spec_refl) {
                    if (trans_bounces >= 16) break;
                    trans_bounces++;
                    if (is_trans) {
                        in_glass = mdl_rec.thin_walled ? in_glass : entering;
                    }
                } else {
                    if (diff_bounces >= max_b) break;
                    diff_bounces++;
                }

                float max_bw = (params.interactive_mode != 0u) ? 3.0f : 5.0f;
                float3 bw = clamp3(make_float3(sd.bsdf_over_pdf.x, sd.bsdf_over_pdf.y, sd.bsdf_over_pdf.z), 0.0f, max_bw);
                throughput *= bw;
                last_brdf_pdf = (sd.event_type & mi::neuraylib::BSDF_EVENT_SPECULAR) ? 1e4f : fmaxf(sd.pdf, 1e-5f);

                if (diff_bounces >= 2 || trans_bounces >= 6) {
                    float p_rr = clampf(max3(throughput), is_trans ? 0.10f : 0.05f, 0.98f);
                    if (randf(rng) > p_rr) break;
                    throughput /= p_rr;
                }
                float eps_m = is_trans ? clampf(hit_t * 1e-5f, 5e-5f, 0.001f) : fmaxf(hit_t * 0.0005f, 0.002f);
                ro = P + (is_trans ? -geom_face_N : geom_face_N) * eps_m;
                rd = normalize3(make_float3(sd.k2.x, sd.k2.y, sd.k2.z));
                continue;
            }
        }
#endif

        const float4* m = pg.mats9;
        float4 m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3], m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7], m8 = m[8];
        float4 m9 = m[9], m10 = m[10];
        uv = apply_mdl_uv_xform(uv, m[12], m[13]);
        int diff_slot = __float2int_rn(m1.y);
        int norm_slot = __float2int_rn(m1.z);
        int rough_slot = __float2int_rn(m1.w);
        int op_slot = __float2int_rn(m8.w);
        int mat_flags = __float2int_rn(m5.w);
        int metal_slot = __float2int_rn(m[12].x);
        int orm_mask = __float2int_rn(m[13].z);
        int r_swiz = (orm_mask >> 2) & 7;
        int m_swiz = (orm_mask >> 5) & 7;
        int op_swiz = (orm_mask >> 8) & 7;
        int d_swiz = (orm_mask >> 11) & 7;
        int p3d_swiz = (__float2int_rn(m[14].z) >> 3) & 7;
        bool is_cutout = (mat_flags & 4) != 0;
        bool flip_tan_v = (mat_flags & 8) != 0;
        bool flip_tan_u = (mat_flags & 16) != 0;

        float mat_opacity = clampf(m2.w, 0.0f, 1.0f);
        if (has_tex_slot(op_slot)) {
            mat_opacity *= sample_opacity_tex(op_slot, uv, op_swiz);
        } else if (is_cutout && has_tex_slot(diff_slot)) {
            mat_opacity *= sample_diff_alpha(diff_slot, uv);
        }
        // Fallback cutout continuation (normally handled in hardware __anyhit__cutout!)
        if (!is_cutout && !has_tex_slot(op_slot) && mat_opacity < 0.99f && randf(rng) > mat_opacity) {
            throughput *= mix3(make_float3(1.0f, 1.0f, 1.0f), clamp3(f3(m0), 0.25f, 1.0f), 0.30f);
            ro = P + rd * fmaxf(hit_t * 0.0005f, 0.002f);
            continue;
        }

        float3 N = N_geo;
        if (has_tex_slot(norm_slot)) {
            float3 T_interp = transform_tan(inst_id, f3(t0) * w + f3(t1) * bary.x + f3(t2) * bary.y);
            if (dot3(T_interp, T_interp) > 1e-6f) {
                float3 T = normalize3(T_interp - N_geo * dot3(T_interp, N_geo));
                float h_sign = ((w * t0.w + bary.x * t1.w + bary.y * t2.w) < 0.0f) ? -1.0f : 1.0f;
                float3 B = cross3(N_geo, T) * h_sign;
                float3 n_tex = sample_norm_tex(norm_slot, uv);
                if (flip_tan_u) n_tex.x = -n_tex.x;
                if (flip_tan_v) n_tex.y = -n_tex.y;
                n_tex.x *= m2.x;
                n_tex.y *= m2.x;
                n_tex = normalize3(n_tex);
                N = normalize3(T * n_tex.x + B * n_tex.y + N_geo * n_tex.z);
            }
        }
        float nd_tri = dot3(tri_N_raw, -rd);
        float nd_geo = dot3(N_geo, -rd);
        bool entering = in_glass
            ? ((nd_tri > 0.08f) && (nd_geo > 0.05f))
            : ((nd_tri >= 0.0f) || (nd_geo >= -0.08f && dot3(tri_N_raw, N_geo) > 0.2f));
        float3 geom_face_N = entering ? tri_N_raw : -tri_N_raw;
        if (dot3(geom_face_N, -rd) < 0.0f) {
            geom_face_N = (dot3(N_geo, -rd) >= 0.0f)
                ? N_geo
                : normalize3(geom_face_N - rd * (dot3(geom_face_N, -rd) - 0.05f));
        }
        if (!entering) N = -N;
        float ndg = dot3(N, geom_face_N);
        if (ndg < 0.05f) N = normalize3(N + geom_face_N * (0.05f - ndg));
        float ndv_n = dot3(N, -rd);
        if (ndv_n < 0.05f) N = normalize3(N + (-rd) * (0.05f - ndv_n));

        int p3d_mode = __float2int_rn(m[14].x);
        int p3d_mask = __float2int_rn(m[14].y);
        float3 p3d_val = (p3d_mode > 0) ? eval_mtlx_proc3d_cuda(m, P, N_geo, uv) : make_float3(1.0f, 1.0f, 1.0f);

        float3 base_col = f3(m0);
        if (p3d_mode > 0 && ((p3d_mask & 1) != 0)) {
            if (d_swiz > 0) {
                float bs = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), d_swiz, 0);
                base_col = make_float3(bs, bs, bs);
            } else {
                base_col = p3d_val;
            }
        } else if (has_tex_slot(diff_slot)) {
            float3 tex_lin = sample_diff_tex(diff_slot, uv);
            if (d_swiz > 0) {
                float ds = extract_swizzle_chan4(make_float4(tex_lin.x, tex_lin.y, tex_lin.z, 1.0f), d_swiz, 0);
                tex_lin = make_float3(ds, ds, ds);
            }
            if (m2.y > 1.01f || m2.y < 0.99f) {
                tex_lin = make_float3(powf(fmaxf(tex_lin.x, 0.0f), m2.y), powf(fmaxf(tex_lin.y, 0.0f), m2.y), powf(fmaxf(tex_lin.z, 0.0f), m2.y));
            }
            base_col *= apply_remap_vec3(tex_lin, m3);
        }
        base_col = clamp3(base_col, 0.0f, 1.0f);

        float roughness = m0.w;
        if (p3d_mode > 0 && ((p3d_mask & 2) != 0)) {
            roughness = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), p3d_swiz, 0);
        } else if (has_tex_slot(rough_slot)) {
            float r_raw = sample_rough_tex(rough_slot, uv, roughness, (orm_mask & 1) ? 1 : 0, r_swiz);
            int rough_raw_code = __float2int_rn(m2.z);
            int r_flags = rough_raw_code & 15;
            int rg_code = rough_raw_code >> 4;
            float r_gamma = (rg_code > 0) ? (static_cast<float>(rg_code) / 100.0f) : 1.0f;
            bool r_gamma_enc = (r_flags & 1) != 0;
            bool r_is_srgb = (r_flags & 2) != 0;
            float r_in = r_is_srgb ? srgb_to_lin_scalar(r_raw) : r_raw;
            if (fabsf(r_gamma - 1.0f) > 1e-3f && r_gamma > 0.01f) {
                r_in = powf(fmaxf(r_in, 0.0f), r_gamma);
            }
            float r_remapped = apply_remap_float(r_in, m4);
            roughness = r_gamma_enc ? lin_to_srgb_scalar(r_remapped) : r_remapped;
        }
        roughness = clampf(roughness, 0.04f, 1.0f);
        float metallic = m1.x;
        if (p3d_mode > 0 && ((p3d_mask & 4) != 0)) {
            metallic = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), p3d_swiz, 0);
        } else if (has_tex_slot(metal_slot)) {
            metallic *= sample_rough_tex(metal_slot, uv, metallic, (orm_mask & 2) ? 2 : 0, m_swiz);
        }
        metallic = clampf(metallic, 0.0f, 1.0f);

        float coat_w = clampf(m9.w, 0.0f, 1.0f);
        float3 coat_col = clamp3(f3(m9), 0.0f, 1.0f);
        float coat_r = clampf(m10.x, 0.04f, 1.0f);
        float coat_ior = fmaxf(m10.y, 1.0f);
        float spec_w = fmaxf(m10.z, 0.0f);
        float3 spec_col = unpack_spec_color_rgb8(m10.w);
        radiance += throughput * eval_emission_mat12(m, uv);

        float mat_ior = fmaxf(m5.x, 1.0f);
        float mat_trans = clampf(m5.y, 0.0f, 1.0f) * (1.0f - metallic);
        float mat_trans_depth = fmaxf(m5.z, 0.0f);
        bool mat_thin = (mat_flags & 1) != 0;
        float3 trans_color = clamp3(f3(m6), 0.001f, 1.0f);
        float mat_sss = clampf(m6.w, 0.0f, 1.0f) * (1.0f - metallic) * (1.0f - mat_trans);
        float3 sss_mfp = make_float3(fmaxf(m7.x, 0.002f), fmaxf(m7.y, 0.002f), fmaxf(m7.z, 0.002f));
        float sss_g = clampf(m7.w, -0.9f, 0.9f);
        float3 sss_color = clamp3(f3(m8), 0.0f, 1.0f);

        if (first_hit_mask < 0.5f) {
            first_N = N;
            first_t = hit_t;
            first_tri = hit_tri;
            first_bary = bary;
            first_inst_id = inst_id;
            first_proto_id = proto_id;
            float3 alb_eff = mix3(base_col, sss_color, mat_sss);
            alb_eff = mix3(alb_eff, trans_color, mat_trans * 0.85f);
            float3 alb_met = mix3(alb_eff, make_float3(1.0f, 1.0f, 1.0f), metallic * 0.35f);
            first_alb = make_float3(fmaxf(alb_met.x, 0.03f), fmaxf(alb_met.y, 0.03f), fmaxf(alb_met.z, 0.03f));
            first_hit_mask = 1.0f;
            if (params.lighting_mode == 2) {
                radiance = base_col * 1.8f;
                break;
            }
        }

        float3 V = -rd;
        float r0_s = (mat_ior - 1.0f) / fmaxf(mat_ior + 1.0f, 1.001f);
        float f0_diel = r0_s * r0_s;
        float3 F0 = mix3(make_float3(f0_diel, f0_diel, f0_diel) * spec_col * spec_w, base_col, metallic);
        float omv = clampf(1.0f - fmaxf(dot3(N, V), 0.0f), 0.0f, 1.0f);
        float omv5 = omv * omv * omv * omv * omv;
        float3 F_max = make_float3(fmaxf(1.0f - roughness, F0.x), fmaxf(1.0f - roughness, F0.y), fmaxf(1.0f - roughness, F0.z));
        float3 F_V = F0 + (F_max - F0) * omv5;
        float lumF = dot3(F_V, make_float3(0.2126f, 0.7152f, 0.0722f));
        float lumD = dot3(mix3(base_col, sss_color, mat_sss) * (1.0f - metallic), make_float3(0.2126f, 0.7152f, 0.0722f));
        float spec_prob = clampf(lumF / fmaxf(lumF + lumD, 1e-4f), 0.04f, 0.95f);
        if (params.enable_specular == 0) spec_prob = 0.0f;
        if (params.enable_diffuse == 0 && params.enable_specular == 1) spec_prob = 1.0f;

        float diff_weight = (1.0f - mat_trans) * (1.0f - mat_sss * 0.85f);
        float3 direct_Lo = eval_direct_nee(
            P, geom_face_N, N, V, hit_t,
            base_col, roughness, metallic, F0, spec_prob, diff_weight, rng,
            coat_w, coat_r, coat_ior, coat_col
        );
        if (params.firefly_clamp > 0.1f) {
            float nee_cap = (diff_bounces > 0 || trans_bounces > 0)
                ? ((params.interactive_mode != 0u) ? fminf(params.firefly_clamp, 4.0f) : params.firefly_clamp)
                : ((params.interactive_mode != 0u) ? (fminf(params.firefly_clamp, 4.0f) * 1.5f) : (params.firefly_clamp * 2.5f));
            float dm = max3(direct_Lo);
            if (dm > nee_cap) direct_Lo *= nee_cap / dm;
        }
        radiance += throughput * direct_Lo;

        // Transmission / Glass
        if (mat_trans > 0.01f && randf(rng) < mat_trans) {
            if (trans_bounces >= 16) break;
            trans_bounces++;
            float eps_tr = clampf(hit_t * 1e-5f, 5e-5f, 0.001f);
            float eta = mat_thin ? (1.0f / mat_ior) : (entering ? (1.0f / mat_ior) : mat_ior);
            float3 H = (roughness < 0.06f) ? N : sample_ggx_half(N, roughness, rand2(rng));
            if (dot3(H, V) < 0.0f) H = -H;
            float VdotH = clampf(dot3(V, H), 0.0f, 1.0f);
            float NdotV = fmaxf(dot3(N, V), 1e-4f);
            float NdotH = fmaxf(dot3(N, H), 1e-4f);
            float F_d = fresnel_dielectric(VdotH, eta);
            float3 refr_dir;
            bool ok_refr = refract_vec(-V, H, eta, refr_dir);

            if (!ok_refr || randf(rng) < F_d) {
                float3 refl_dir = reflect_vec(-V, H);
                if (dot3(geom_face_N, refl_dir) <= 0.0f) {
                    refl_dir = normalize3(refl_dir - geom_face_N * (dot3(geom_face_N, refl_dir) - 0.02f));
                }
                if (roughness >= 0.06f) {
                    float G = GeometrySmithGGX(N, V, refl_dir, roughness);
                    throughput *= clampf((G * VdotH) / fmaxf(NdotV * NdotH, 1e-4f), 0.0f, 2.5f);
                }
                ro = P + geom_face_N * eps_tr;
                rd = normalize3(refl_dir);
            } else if (mat_thin) {
                float3 thin_dir = (roughness < 0.06f) ? rd : normalize3(rd + (H - N) * (roughness * 0.45f));
                throughput *= trans_color;
                in_glass = false;
                glass_sigma_a = make_float3(0.0f, 0.0f, 0.0f);
                ro = P - geom_face_N * eps_tr;
                rd = thin_dir;
            } else {
                if (roughness >= 0.06f) {
                    float G = GeometrySmithGGX(N, V, -refr_dir, roughness);
                    throughput *= clampf((G * VdotH) / fmaxf(NdotV * NdotH, 1e-4f), 0.0f, 2.5f);
                }
                if (entering) {
                    in_glass = true;
                    if (mat_trans_depth > 0.01f) {
                        glass_sigma_a = make_float3(
                            -logf(trans_color.x) / mat_trans_depth,
                            -logf(trans_color.y) / mat_trans_depth,
                            -logf(trans_color.z) / mat_trans_depth
                        );
                    } else {
                        glass_sigma_a = make_float3(0.0f, 0.0f, 0.0f);
                        throughput *= trans_color;
                    }
                } else {
                    in_glass = false;
                    glass_sigma_a = make_float3(0.0f, 0.0f, 0.0f);
                }
                ro = P - geom_face_N * eps_tr;
                rd = normalize3(refr_dir);
            }
            last_brdf_pdf = (roughness < 0.08f) ? 1e4f : eval_brdf_pdf(N, V, rd, roughness, 1.0f);
            if (trans_bounces >= 6) {
                float p_rr = clampf(max3(throughput), 0.1f, 0.98f);
                if (randf(rng) > p_rr) break;
                throughput /= p_rr;
            }
            continue;
        }

        if (diff_bounces >= max_b) break;

        float3 next_dir;
        if (randf(rng) < spec_prob) {
            float3 H = sample_ggx_half(N, roughness, rand2(rng));
            next_dir = reflect_vec(-V, H);
            if (dot3(N, next_dir) <= 0.005f) {
                next_dir = normalize3(next_dir + N * (0.02f - dot3(N, next_dir)));
            }
            float VdotH = fmaxf(dot3(V, H), 0.005f);
            float NdotV = fmaxf(dot3(N, V), 0.005f);
            float NdotH = fmaxf(dot3(N, H), 0.005f);
            float3 F_H = fresnelSchlick(VdotH, F0);
            float G = GeometrySmithGGX(N, V, next_dir, roughness);
            float3 bw = (F_H * (G * VdotH)) / fmaxf(spec_prob * NdotV * NdotH, 1e-4f);
            throughput *= clamp3(bw, 0.0f, 3.0f);
            last_brdf_pdf = eval_brdf_pdf(N, V, next_dir, roughness, spec_prob);
        } else if (mat_sss > 0.01f && params.enable_diffuse == 1 && randf(rng) < mat_sss) {
            const float mpu = (params.meters_per_unit > 1e-4f) ? params.meters_per_unit : 1.0f;
            float3 alpha_s = chiang_single_scatter_albedo(sss_color);
            // Convert 1/m extinction to 1/scene_unit so hit_t/d_free in scene units matches meters physically
            float3 sigma_t = make_float3(mpu / sss_mfp.x, mpu / sss_mfp.y, mpu / sss_mfp.z);
            float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
            float3 sss_ro = P - geom_face_N * eps_s;
            float3 sss_rd = sample_cosine_hemisphere(-geom_face_N, rand2(rng));
            throughput *= (make_float3(1.0f, 1.0f, 1.0f) - F_V) / fmaxf(1.0f - spec_prob, 1e-4f);

            bool exited = false;
            for (int s_step = 0; s_step < 12; ++s_step) {
                int ch = min(2, max(0, static_cast<int>(randf(rng) * 3.0f)));
                float st_c = (ch == 0) ? sigma_t.x : ((ch == 1) ? sigma_t.y : sigma_t.z);
                float d_free = -logf(fmaxf(1.0f - randf(rng), 1e-5f)) / fmaxf(st_c, 1e-4f);

                float sss_t = -1.0f;
                uint32_t sss_tri = 0, sss_inst = 0, sss_proto = 0;
                float2 sss_bary = make_float2(0.0f, 0.0f);
                bool hit_wall = trace_closest(sss_ro, sss_rd, sss_t, sss_tri, sss_bary, sss_inst, sss_proto);
                if (hit_wall && sss_t <= d_free) {
                    float3 T_seg = make_float3(expf(-sigma_t.x * sss_t), expf(-sigma_t.y * sss_t), expf(-sigma_t.z * sss_t));
                    float pdf_exit = (T_seg.x + T_seg.y + T_seg.z) / 3.0f;
                    throughput *= T_seg / fmaxf(pdf_exit, 1e-5f);

                    const uc_optix::ProtoGeomData& spg = params.proto_geoms[sss_proto];
                    uint32_t ei0 = sss_tri * 3u;
                    float ew = 1.0f - sss_bary.x - sss_bary.y;
                    float3 out_N = normalize3(f3(spg.n4[ei0]) * ew + f3(spg.n4[ei0 + 1u]) * sss_bary.x + f3(spg.n4[ei0 + 2u]) * sss_bary.y);
                    out_N = transform_norm(sss_inst, out_N);
                    if (dot3(out_N, sss_rd) < 0.0f) out_N = -out_N;
                    float3 P_exit = sss_ro + sss_rd * sss_t;

                    float3 exit_nee = eval_direct_nee(
                        P_exit, out_N, out_N, -sss_rd, sss_t,
                        make_float3(1.0f, 1.0f, 1.0f), 0.5f, 0.0f, make_float3(0.04f, 0.04f, 0.04f), 0.0f, 1.0f, rng
                    );
                    radiance += throughput * exit_nee;
                    ro = P_exit + out_N * eps_s;
                    next_dir = sample_cosine_hemisphere(out_N, rand2(rng));
                    last_brdf_pdf = fmaxf(dot3(out_N, next_dir) / kPI, 1e-6f);
                    exited = true;
                    break;
                }
                if (!hit_wall) break;
                float3 T_seg = make_float3(expf(-sigma_t.x * d_free), expf(-sigma_t.y * d_free), expf(-sigma_t.z * d_free));
                float pdf_scat = dot3(sigma_t * T_seg, make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f));
                throughput *= (alpha_s * sigma_t * T_seg) / fmaxf(pdf_scat, 1e-5f);
                sss_ro += sss_rd * d_free;
                sss_rd = sample_henyey_greenstein(sss_rd, sss_g, rand2(rng));
                if (s_step >= 2) {
                    float p_rr = clampf(max3(throughput), 0.05f, 0.95f);
                    if (randf(rng) > p_rr) break;
                    throughput /= p_rr;
                }
            }
            if (!exited) break;
            diff_bounces++;
            rd = normalize3(next_dir);
            continue;
        } else {
            next_dir = sample_cosine_hemisphere(N, rand2(rng));
            if (dot3(N, next_dir) <= 0.001f) break;
            float3 kD = (make_float3(1.0f, 1.0f, 1.0f) - F_V) * (1.0f - metallic);
            throughput *= (kD * base_col) / fmaxf(1.0f - spec_prob, 1e-4f);
            last_brdf_pdf = eval_brdf_pdf(N, V, next_dir, roughness, spec_prob);
        }

        if (dot3(geom_face_N, next_dir) < 0.0f) {
            next_dir = normalize3(next_dir - geom_face_N * (dot3(geom_face_N, next_dir) - 0.02f));
        }

        diff_bounces++;
        if (diff_bounces >= 2) {
            float p_rr = clampf(max3(throughput), 0.05f, 0.95f);
            if (randf(rng) > p_rr) break;
            throughput /= p_rr;
        }
        ro = P + geom_face_N * fmaxf(hit_t * 0.0005f, 0.002f);
        rd = normalize3(next_dir);
    }

    if (params.firefly_clamp > 0.1f && first_hit_mask > 0.5f) {
        float lum = dot3(radiance, make_float3(0.2126f, 0.7152f, 0.0722f));
        float lim = (params.interactive_mode != 0u)
            ? fminf(fmaxf(params.firefly_clamp * 2.0f, 6.0f), 12.0f)
            : fmaxf(params.firefly_clamp * 6.0f, 20.0f);
        if (lum > lim) radiance *= lim / lum;
    }
    return make_float3(fmaxf(radiance.x, 0.0f), fmaxf(radiance.y, 0.0f), fmaxf(radiance.z, 0.0f));
}

__forceinline__ __device__ float3 reconstruct_prev_surface_P(
    int px, int py, uint32_t dim_x, uint32_t dim_y,
    float prev_t, const float3& fallback_P
) {
    if (params.prev_eye_pos.w < 0.5f || prev_t <= 0.0f || !isfinite(prev_t)) {
        return fallback_P;
    }
    float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(dim_x);
    float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(dim_y);
    float ndc_x = u * 2.0f - 1.0f;
    float ndc_y = v * 2.0f - 1.0f;
    float4 re;
    re.x = ndc_x * params.prev_inv_proj[0].x + ndc_y * params.prev_inv_proj[1].x - params.prev_inv_proj[2].x + params.prev_inv_proj[3].x;
    re.y = ndc_x * params.prev_inv_proj[0].y + ndc_y * params.prev_inv_proj[1].y - params.prev_inv_proj[2].y + params.prev_inv_proj[3].y;
    re.z = ndc_x * params.prev_inv_proj[0].z + ndc_y * params.prev_inv_proj[1].z - params.prev_inv_proj[2].z + params.prev_inv_proj[3].z;
    re.w = ndc_x * params.prev_inv_proj[0].w + ndc_y * params.prev_inv_proj[1].w - params.prev_inv_proj[2].w + params.prev_inv_proj[3].w;
    if (params.is_ortho != 0) {
        float inv_w = (fabsf(re.w) > 1e-6f) ? (1.0f / re.w) : 1.0f;
        float ex = re.x * inv_w;
        float ey = re.y * inv_w;
        float ez = re.z * inv_w;
        float3 prev_ro = make_float3(
            ex * params.prev_inv_view[0].x + ey * params.prev_inv_view[1].x + ez * params.prev_inv_view[2].x + params.prev_inv_view[3].x,
            ex * params.prev_inv_view[0].y + ey * params.prev_inv_view[1].y + ez * params.prev_inv_view[2].y + params.prev_inv_view[3].y,
            ex * params.prev_inv_view[0].z + ey * params.prev_inv_view[1].z + ez * params.prev_inv_view[2].z + params.prev_inv_view[3].z
        );
        float3 prev_rd = normalize3(make_float3(-params.prev_inv_view[2].x, -params.prev_inv_view[2].y, -params.prev_inv_view[2].z));
        return prev_ro + prev_rd * prev_t;
    }
    float3 prev_ro = f3(params.prev_eye_pos);
    float4 rw;
    rw.x = re.x * params.prev_inv_view[0].x + re.y * params.prev_inv_view[1].x - params.prev_inv_view[2].x;
    rw.y = re.x * params.prev_inv_view[0].y + re.y * params.prev_inv_view[1].y - params.prev_inv_view[2].y;
    rw.z = re.x * params.prev_inv_view[0].z + re.y * params.prev_inv_view[1].z - params.prev_inv_view[2].z;
    float3 prev_rd = normalize3(f3(rw));
    return prev_ro + prev_rd * prev_t;
}

__forceinline__ __device__ void compute_camera_ray(
    uint32_t px, uint32_t py, float res_w, float res_h, float jx, float jy,
    float& out_u, float& out_v, float3& out_ro, float3& out_rd, float& out_re_z
) {
    out_u = (static_cast<float>(px) + 0.5f + jx) / res_w;
    out_v = (static_cast<float>(py) + 0.5f + jy) / res_h;
    float ndc_x = out_u * 2.0f - 1.0f;
    float ndc_y = out_v * 2.0f - 1.0f;
    float4 re;
    re.x = ndc_x * params.inv_proj[0].x + ndc_y * params.inv_proj[1].x - params.inv_proj[2].x + params.inv_proj[3].x;
    re.y = ndc_x * params.inv_proj[0].y + ndc_y * params.inv_proj[1].y - params.inv_proj[2].y + params.inv_proj[3].y;
    re.z = ndc_x * params.inv_proj[0].z + ndc_y * params.inv_proj[1].z - params.inv_proj[2].z + params.inv_proj[3].z;
    re.w = ndc_x * params.inv_proj[0].w + ndc_y * params.inv_proj[1].w - params.inv_proj[2].w + params.inv_proj[3].w;
    if (params.is_ortho != 0) {
        float inv_w = (fabsf(re.w) > 1e-6f) ? (1.0f / re.w) : 1.0f;
        float ex = re.x * inv_w;
        float ey = re.y * inv_w;
        float ez = re.z * inv_w;
        out_re_z = ez;
        out_ro = make_float3(
            ex * params.inv_view[0].x + ey * params.inv_view[1].x + ez * params.inv_view[2].x + params.inv_view[3].x,
            ex * params.inv_view[0].y + ey * params.inv_view[1].y + ez * params.inv_view[2].y + params.inv_view[3].y,
            ex * params.inv_view[0].z + ey * params.inv_view[1].z + ez * params.inv_view[2].z + params.inv_view[3].z
        );
        out_rd = normalize3(make_float3(-params.inv_view[2].x, -params.inv_view[2].y, -params.inv_view[2].z));
        return;
    }
    out_re_z = -1.0f;
    out_ro = f3(params.eye_pos);
    float4 rw;
    rw.x = re.x * params.inv_view[0].x + re.y * params.inv_view[1].x - params.inv_view[2].x;
    rw.y = re.x * params.inv_view[0].y + re.y * params.inv_view[1].y - params.inv_view[2].y;
    rw.z = re.x * params.inv_view[0].z + re.y * params.inv_view[1].z - params.inv_view[2].z;
    out_rd = normalize3(f3(rw));
}

__forceinline__ __device__ void write_pixel_motion(
    uint32_t out_i, uint32_t dim_x, uint32_t dim_y,
    float mv_u0, float mv_v0, const float3& mv_ro, const float3& mv_rd, float mv_re_z,
    float mv_t, float mv_hit, uint32_t mv_tri, const float2& mv_bary,
    uint32_t mv_inst, uint32_t mv_proto, const float3& mv_N
) {
    if (params.motion_out == nullptr) return;
    if (params.prev_eye_pos.w < 0.5f) {
        params.motion_out[out_i] = uc_optix::pack_h4(0.0f, 0.0f, mv_t, (mv_hit > 0.5f) ? 1.0f : 0.0f);
        return;
    }
    float res_w = static_cast<float>(dim_x);
    float res_h = static_cast<float>(dim_y);
    float3 p_prev_w;
    if (mv_hit > 0.5f) {
        const uc_optix::ProtoGeomData& mpg = params.proto_geoms[mv_proto];
        const float4* pv = (mpg.prev_v4 != nullptr) ? mpg.prev_v4 : mpg.v4;
        uint32_t mi0 = mv_tri * 3u;
        float mw = 1.0f - mv_bary.x - mv_bary.y;
        float3 p_prev_l = f3(pv[mi0]) * mw + f3(pv[mi0 + 1u]) * mv_bary.x + f3(pv[mi0 + 2u]) * mv_bary.y;
        const uc_optix::InstXformData& mxf = params.inst_xforms[mv_inst];
        p_prev_w = make_float3(
            mxf.prev_world_rows[0].x * p_prev_l.x + mxf.prev_world_rows[0].y * p_prev_l.y + mxf.prev_world_rows[0].z * p_prev_l.z + mxf.prev_world_rows[0].w,
            mxf.prev_world_rows[1].x * p_prev_l.x + mxf.prev_world_rows[1].y * p_prev_l.y + mxf.prev_world_rows[1].z * p_prev_l.z + mxf.prev_world_rows[1].w,
            mxf.prev_world_rows[2].x * p_prev_l.x + mxf.prev_world_rows[2].y * p_prev_l.y + mxf.prev_world_rows[2].z * p_prev_l.z + mxf.prev_world_rows[2].w
        );
    } else {
        p_prev_w = mv_ro + mv_rd * 10000.0f;
    }
    float4 clip_p;
    clip_p.x = p_prev_w.x * params.prev_view_proj[0].x + p_prev_w.y * params.prev_view_proj[1].x + p_prev_w.z * params.prev_view_proj[2].x + params.prev_view_proj[3].x;
    clip_p.y = p_prev_w.x * params.prev_view_proj[0].y + p_prev_w.y * params.prev_view_proj[1].y + p_prev_w.z * params.prev_view_proj[2].y + params.prev_view_proj[3].y;
    clip_p.w = p_prev_w.x * params.prev_view_proj[0].w + p_prev_w.y * params.prev_view_proj[1].w + p_prev_w.z * params.prev_view_proj[2].w + params.prev_view_proj[3].w;

    float reproj_ok = 0.0f;
    float mv_u = 0.0f, mv_v = 0.0f;
    if (clip_p.w > 1e-5f) {
        float pu = (clip_p.x / clip_p.w) * 0.5f + 0.5f;
        float pv = (clip_p.y / clip_p.w) * 0.5f + 0.5f;
        mv_u = pu - mv_u0;
        mv_v = pv - mv_v0;
        if (pu >= 0.0f && pu < 1.0f && pv >= 0.0f && pv < 1.0f && params.prev_normal_depth_out != nullptr) {
            int px = min(max(static_cast<int>(floorf(pu * res_w)), 0), static_cast<int>(dim_x) - 1);
            int py = min(max(static_cast<int>(floorf(pv * res_h)), 0), static_cast<int>(dim_y) - 1);
            uint2 pg_pk = params.prev_normal_depth_out[static_cast<uint32_t>(py) * dim_x + static_cast<uint32_t>(px)];
            float pg_w = __uint_as_float(pg_pk.y);
            if (mv_hit > 0.5f) {
                if (pg_w > 0.0f) {
                    float3 prev_N = uc_optix::unpack_oct_snorm16(pg_pk.x);
                    float3 dv = p_prev_w - f3(params.prev_eye_pos);
                    float exp_t = (params.is_ortho != 0) ? fmaxf(dot3(dv, mv_rd) + mv_re_z, 0.02f) : sqrtf(dot3(dv, dv));
                    float rel_d = fabsf(pg_w - exp_t) / fmaxf(exp_t, 0.25f);
                    if (dot3(mv_N, prev_N) > 0.80f && rel_d < 0.12f) {
                        reproj_ok = 1.0f;
                    }
                }
            } else if (pg_w < 0.0f) {
                reproj_ok = 1.0f;
            }
        }
    }
    params.motion_out[out_i] = uc_optix::pack_h4(mv_u, mv_v, mv_t, reproj_ok);
}

__forceinline__ __device__ void write_pixel_progressive(
    uint32_t out_i, uint32_t sc, uint32_t spf,
    const float4& prev_data, const float4& prev_a,
    const float3& sample_rad, float cur_cov,
    const float3& prim_N, float prim_t, const float3& prim_alb, float prim_hit
) {
    float n_cur = static_cast<float>(sc + spf);
    float w = static_cast<float>(spf) / n_cur;
    float cov = (sc == 0u) ? cur_cov : (prev_a.w * (1.0f - w) + cur_cov * w);
    float3 prev_rad = f3(prev_data);
    float3 safe_s = uc_optix::safe_vec3_di(sample_rad);
    float3 final_rad = (sc == 0u) ? safe_s : mix3(prev_rad, safe_s, w);

    float accum_state = 0.0f;
    if (sc > 0u) {
        float lum_new = uc_optix::di_lum(safe_s);
        float lum_old = uc_optix::di_lum(prev_rad);
        float lum_cur = uc_optix::di_lum(final_rad);
        float p_new = sqrtf(lum_new / (1.0f + lum_new));
        float p_old = sqrtf(lum_old / (1.0f + lum_old));
        float p_cur = sqrtf(lum_cur / (1.0f + lum_cur));
        float m2_prev = fmaxf(prev_data.w, 0.0f);
        bool is_sil = (cov > 0.001f && cov < 0.999f);
        float m2_new = is_sil ? m2_prev : fmaxf(0.0f, m2_prev + static_cast<float>(spf) * (p_new - p_old) * (p_new - p_cur));
        accum_state = m2_new;

        if (params.adaptive_sampling == 1u && params.interactive_mode == 0u) {
            if (cov < 0.001f && m2_new < 1e-6f && (sc + spf) >= 4u) {
                accum_state = -n_cur;
            } else if (is_sil) {
                if ((sc + spf) >= max(params.adaptive_min_samples, 24u)) {
                    accum_state = -n_cur;
                }
            } else if ((sc + spf) >= params.adaptive_min_samples) {
                float variance = m2_new / fmaxf(n_cur - 1.0f, 1.0f);
                float std_err = sqrtf(variance / fmaxf(n_cur, 1.0f));
                float rel_err = std_err / fmaxf(p_cur, 0.25f);
                if (rel_err < params.adaptive_threshold) {
                    accum_state = -n_cur;
                }
            }
        }
    }

    const bool rad_ok = isfinite(final_rad.x) && isfinite(final_rad.y) && isfinite(final_rad.z);
    if (!rad_ok) {
        final_rad = make_float3(0.0f, 0.0f, 0.0f);
    }
    params.color_out[out_i] = make_float4(final_rad.x, final_rad.y, final_rad.z, isfinite(accum_state) ? accum_state : 0.0f);
    if (sc == 0u) {
        params.normal_depth_out[out_i] = make_float4(prim_N.x * 0.5f + 0.5f, prim_N.y * 0.5f + 0.5f, prim_N.z * 0.5f + 0.5f, prim_t);
    } else if (prim_hit > 0.5f) {
        float4 prev_g = params.normal_depth_out[out_i];
        if (prev_g.w < 0.0f) {
            params.normal_depth_out[out_i] = make_float4(prim_N.x * 0.5f + 0.5f, prim_N.y * 0.5f + 0.5f, prim_N.z * 0.5f + 0.5f, prim_t);
        } else if (sc < 8u && fabsf(prev_g.w - prim_t) < fmaxf(prim_t * 0.05f, 0.05f)) {
            float3 avg_n = normalize3(mix3(f3(prev_g) * 2.0f - make_float3(1.0f, 1.0f, 1.0f), prim_N, w));
            params.normal_depth_out[out_i] = make_float4(avg_n.x * 0.5f + 0.5f, avg_n.y * 0.5f + 0.5f, avg_n.z * 0.5f + 0.5f, prev_g.w * (1.0f - w) + prim_t * w);
        }
    }
    float3 blended_a = f3(prev_a);
    if (prim_hit > 0.5f) {
        blended_a = (sc == 0u || prev_a.w < 0.001f) ? prim_alb : mix3(f3(prev_a), prim_alb, w);
    }
    if (!isfinite(blended_a.x) || !isfinite(blended_a.y) || !isfinite(blended_a.z)) {
        blended_a = make_float3(0.0f, 0.0f, 0.0f);
    }
    params.albedo_out[out_i] = make_float4(blended_a.x, blended_a.y, blended_a.z, cov);
}

__forceinline__ __device__ void sample_di_emitter(
    int emitter_idx, const float3& P, const float3& N, const float3& V,
    float roughness, float spec_prob, uint32_t& rng,
    uc_optix::ReSTIRDIReservoir& out_cand
) {
    out_cand = uc_optix::di_make_empty();
    if (emitter_idx == -1) {
        float3 L_env, L_rad;
        float pdf_env;
        sample_dome_importance(rand2(rng), L_env, L_rad, pdf_env);
        float pdf_brdf = eval_brdf_pdf(N, V, L_env, roughness, spec_prob);
        float w_nee = (pdf_env * pdf_env) / fmaxf(pdf_env * pdf_env + pdf_brdf * pdf_brdf, 1e-8f);
        float3 rad_weighted = (L_rad * w_nee) / fmaxf(pdf_env, 1e-5f);
        out_cand.pos_type = make_float4(L_env.x, L_env.y, L_env.z, -1.0f);
        out_cand.rad_dist = make_float4(rad_weighted.x, rad_weighted.y, rad_weighted.z, 1e6f);
        return;
    }
    if (!params.d_lights || emitter_idx < 0 || static_cast<uint32_t>(emitter_idx) >= params.num_lights) {
        out_cand = uc_optix::di_make_empty();
        return;
    }
    const uc_optix::OptixLight& lt = params.d_lights[emitter_idx];
    float3 L_tmp, pos_or_dir, rad_e;
    float dist_to_l = 1e6f;
    sample_optix_light_geometry(lt, P, rng, L_tmp, pos_or_dir, dist_to_l, rad_e);
    out_cand.pos_type = make_float4(pos_or_dir.x, pos_or_dir.y, pos_or_dir.z, static_cast<float>(emitter_idx));
    out_cand.rad_dist = make_float4(rad_e.x, rad_e.y, rad_e.z, dist_to_l);
}

__forceinline__ __device__ void decode_hit_material(
    const float3& ro, const float3& rd, float hit_t,
    uint32_t hit_tri, const float2& bary, uint32_t inst_id, uint32_t proto_id,
    float3& out_P, float3& out_N, float3& out_geom_N, float3& out_base_col,
    float& out_rough, float& out_met, float& out_trans, float& out_sss,
    float3& out_sss_col, float3& out_trans_col, float& out_opacity,
    float& out_ior, float& out_spec_prob, float3& out_F0, float3& out_F_V, float3& out_alb_eff,
    float3* out_emission = nullptr
) {
    const uc_optix::ProtoGeomData& pg = params.proto_geoms[proto_id];
    float w = 1.0f - bary.x - bary.y;
    uint32_t i0 = hit_tri * 3u;
    float4 v0 = pg.v4[i0], v1 = pg.v4[i0 + 1u], v2 = pg.v4[i0 + 2u];
    float4 n0 = pg.n4[i0], n1 = pg.n4[i0 + 1u], n2 = pg.n4[i0 + 2u];
    float4 t0 = pg.t4[i0], t1 = pg.t4[i0 + 1u], t2 = pg.t4[i0 + 2u];

    out_P = ro + rd * hit_t;
    float3 N_geo = normalize3(f3(n0) * w + f3(n1) * bary.x + f3(n2) * bary.y);
    float3 tri_cross = cross3(f3(v1) - f3(v0), f3(v2) - f3(v0));
    float3 n_avg = f3(n0) + f3(n1) + f3(n2);
    float3 tri_N_raw = (dot3(tri_cross, tri_cross) > 1e-12f) ? normalize3(tri_cross) : N_geo;
    if (dot3(tri_N_raw, n_avg) < 0.0f) tri_N_raw = -tri_N_raw;
    N_geo = transform_norm(inst_id, N_geo);
    tri_N_raw = transform_norm(inst_id, tri_N_raw);

    float2 uv = make_float2(
        w * v0.w + bary.x * v1.w + bary.y * v2.w,
        w * n0.w + bary.x * n1.w + bary.y * n2.w
    );

    const float4* m = pg.mats9;
    float4 m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3], m4 = m[4], m5 = m[5], m6 = m[6], m8 = m[8];
    float4 m10 = m[10];
    uv = apply_mdl_uv_xform(uv, m[12], m[13]);
    int diff_slot = __float2int_rn(m1.y);
    int norm_slot = __float2int_rn(m1.z);
    int rough_slot = __float2int_rn(m1.w);
    int op_slot = __float2int_rn(m8.w);
    int mat_flags = __float2int_rn(m5.w);
    int metal_slot = __float2int_rn(m[12].x);
    int orm_mask = __float2int_rn(m[13].z);
    int r_swiz = (orm_mask >> 2) & 7;
    int m_swiz = (orm_mask >> 5) & 7;
    int op_swiz = (orm_mask >> 8) & 7;
    int d_swiz = (orm_mask >> 11) & 7;
    int p3d_swiz = (__float2int_rn(m[14].z) >> 3) & 7;
    bool is_cutout = (mat_flags & 4) != 0;
    bool flip_tan_v = (mat_flags & 8) != 0;
    bool flip_tan_u = (mat_flags & 16) != 0;

    out_opacity = clampf(m2.w, 0.0f, 1.0f);
    if (has_tex_slot(op_slot)) out_opacity *= sample_opacity_tex(op_slot, uv, op_swiz);
    else if (is_cutout && has_tex_slot(diff_slot)) out_opacity *= sample_diff_alpha(diff_slot, uv);

    out_N = N_geo;
    if (has_tex_slot(norm_slot)) {
        float3 T_interp = transform_tan(inst_id, f3(t0) * w + f3(t1) * bary.x + f3(t2) * bary.y);
        if (dot3(T_interp, T_interp) > 1e-6f) {
            float3 T = normalize3(T_interp - N_geo * dot3(T_interp, N_geo));
            float h_sign = ((w * t0.w + bary.x * t1.w + bary.y * t2.w) < 0.0f) ? -1.0f : 1.0f;
            float3 B = cross3(N_geo, T) * h_sign;
            float3 n_tex = sample_norm_tex(norm_slot, uv);
            if (flip_tan_u) n_tex.x = -n_tex.x;
            if (flip_tan_v) n_tex.y = -n_tex.y;
            n_tex.x *= m2.x;
            n_tex.y *= m2.x;
            n_tex = normalize3(n_tex);
            out_N = normalize3(T * n_tex.x + B * n_tex.y + N_geo * n_tex.z);
        }
    }
    bool entering = (dot3(tri_N_raw, -rd) >= 0.0f);
    out_geom_N = entering ? tri_N_raw : -tri_N_raw;
    if (!entering) out_N = -out_N;
    float ndg = dot3(out_N, out_geom_N);
    if (ndg < 0.05f) out_N = normalize3(out_N + out_geom_N * (0.05f - ndg));
    float ndv_n = dot3(out_N, -rd);
    if (ndv_n < 0.05f) out_N = normalize3(out_N + (-rd) * (0.05f - ndv_n));

    int p3d_mode = __float2int_rn(m[14].x);
    int p3d_mask = __float2int_rn(m[14].y);
    float3 p3d_val = (p3d_mode > 0) ? eval_mtlx_proc3d_cuda(m, out_P, out_geom_N, uv) : make_float3(1.0f, 1.0f, 1.0f);

    out_base_col = f3(m0);
    if (p3d_mode > 0 && ((p3d_mask & 1) != 0)) {
        if (d_swiz > 0) {
            float bs = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), d_swiz, 0);
            out_base_col = make_float3(bs, bs, bs);
        } else {
            out_base_col = p3d_val;
        }
    } else if (has_tex_slot(diff_slot)) {
        float3 tex_lin = sample_diff_tex(diff_slot, uv);
        if (d_swiz > 0) {
            float ds = extract_swizzle_chan4(make_float4(tex_lin.x, tex_lin.y, tex_lin.z, 1.0f), d_swiz, 0);
            tex_lin = make_float3(ds, ds, ds);
        }
        if (m2.y > 1.01f || m2.y < 0.99f) {
            tex_lin = make_float3(powf(fmaxf(tex_lin.x, 0.0f), m2.y), powf(fmaxf(tex_lin.y, 0.0f), m2.y), powf(fmaxf(tex_lin.z, 0.0f), m2.y));
        }
        out_base_col *= apply_remap_vec3(tex_lin, m3);
    }
    out_base_col = clamp3(out_base_col, 0.0f, 1.0f);

    out_rough = m0.w;
    if (p3d_mode > 0 && ((p3d_mask & 2) != 0)) {
        out_rough = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), p3d_swiz, 0);
    } else if (has_tex_slot(rough_slot)) {
        float r_raw = sample_rough_tex(rough_slot, uv, out_rough, (orm_mask & 1) ? 1 : 0, r_swiz);
        int rough_raw_code = __float2int_rn(m2.z);
        int r_flags = rough_raw_code & 15;
        int rg_code = rough_raw_code >> 4;
        float r_gamma = (rg_code > 0) ? (static_cast<float>(rg_code) / 100.0f) : 1.0f;
        bool r_gamma_enc = (r_flags & 1) != 0;
        bool r_is_srgb = (r_flags & 2) != 0;
        float r_in = r_is_srgb ? srgb_to_lin_scalar(r_raw) : r_raw;
        if (fabsf(r_gamma - 1.0f) > 1e-3f && r_gamma > 0.01f) r_in = powf(fmaxf(r_in, 0.0f), r_gamma);
        float r_remapped = apply_remap_float(r_in, m4);
        out_rough = r_gamma_enc ? lin_to_srgb_scalar(r_remapped) : r_remapped;
    }
    out_rough = clampf(out_rough, 0.04f, 1.0f);
    out_met = m1.x;
    if (p3d_mode > 0 && ((p3d_mask & 4) != 0)) {
        out_met = extract_swizzle_chan4(make_float4(p3d_val.x, p3d_val.y, p3d_val.z, 1.0f), p3d_swiz, 0);
    } else if (has_tex_slot(metal_slot)) out_met *= sample_rough_tex(metal_slot, uv, out_met, (orm_mask & 2) ? 2 : 0, m_swiz);
    out_met = clampf(out_met, 0.0f, 1.0f);
    out_ior = fmaxf(m5.x, 1.0f);
    out_trans = clampf(m5.y, 0.0f, 1.0f) * (1.0f - out_met);
    out_trans_col = clamp3(f3(m6), 0.001f, 1.0f);
    out_sss = clampf(m6.w, 0.0f, 1.0f) * (1.0f - out_met) * (1.0f - out_trans);
    out_sss_col = clamp3(f3(m8), 0.0f, 1.0f);

    float spec_w = fmaxf(m10.z, 0.0f);
    float3 spec_col = unpack_spec_color_rgb8(m10.w);
    if (out_emission) {
        *out_emission = eval_emission_mat12(m, uv);
    }

    float3 V = -rd;
    float r0_s = (out_ior - 1.0f) / fmaxf(out_ior + 1.0f, 1.001f);
    float f0_diel = r0_s * r0_s;
    out_F0 = mix3(make_float3(f0_diel, f0_diel, f0_diel) * spec_col * spec_w, out_base_col, out_met);
    float omv = clampf(1.0f - fmaxf(dot3(out_N, V), 0.0f), 0.0f, 1.0f);
    float omv5 = omv * omv * omv * omv * omv;
    float3 F_max = make_float3(fmaxf(1.0f - out_rough, out_F0.x), fmaxf(1.0f - out_rough, out_F0.y), fmaxf(1.0f - out_rough, out_F0.z));
    out_F_V = out_F0 + (F_max - out_F0) * omv5;
    float lumF = dot3(out_F_V, make_float3(0.2126f, 0.7152f, 0.0722f));
    float lumD = dot3(mix3(out_base_col, out_sss_col, out_sss) * (1.0f - out_met), make_float3(0.2126f, 0.7152f, 0.0722f));
    out_spec_prob = clampf(lumF / fmaxf(lumF + lumD, 1e-4f), 0.04f, 0.95f);
    if (params.enable_specular == 0) out_spec_prob = 0.0f;
    if (params.enable_diffuse == 0 && params.enable_specular == 1) out_spec_prob = 1.0f;

    float3 alb_eff = mix3(out_base_col, out_sss_col, out_sss);
    alb_eff = mix3(alb_eff, out_trans_col, out_trans * 0.85f);
    float3 alb_met = mix3(alb_eff, make_float3(1.0f, 1.0f, 1.0f), out_met * 0.35f);
    out_alb_eff = make_float3(fmaxf(alb_met.x, 0.03f), fmaxf(alb_met.y, 0.03f), fmaxf(alb_met.z, 0.03f));
}

}  // namespace

extern "C" __global__ void __raygen__pt() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    if (idx.x >= dim.x || idx.y >= dim.y) return;

    const uint32_t out_i = idx.y * dim.x + idx.x;
    const uint32_t sc = params.sample_index;

    float4 prev_data = (sc > 0u) ? params.color_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 prev_a = (sc > 0u) ? params.albedo_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (params.adaptive_sampling == 1u && params.interactive_mode == 0u && sc > 0u && prev_data.w < -0.5f) {
        return;
    }

    if (params.active_pixels_out) {
        atomicAdd(params.active_pixels_out, 1u);
    }

    uint32_t seed_in = idx.x * 1973u + idx.y * 9277u + (sc + 1u) * 26699u + static_cast<uint32_t>(params.frame_seed * 65536.0f);
    uint32_t rng = pcg_hash(seed_in);

    uint32_t spf = max(params.spf, 1u);
    float3 rad_sum = make_float3(0.0f, 0.0f, 0.0f);
    float3 prim_N = make_float3(0.0f, 1.0f, 0.0f);
    float prim_t = -1.0f;
    float3 prim_alb = make_float3(0.0f, 0.0f, 0.0f);
    float prim_hit = 0.0f;
    uint32_t mv_tri = 0u, mv_inst = 0u, mv_proto = 0u;
    float2 mv_bary = make_float2(0.0f, 0.0f);
    float3 mv_N = make_float3(0.0f, 1.0f, 0.0f);
    float3 mv_ro = f3(params.eye_pos);
    float3 mv_rd = make_float3(0.0f, 0.0f, -1.0f);
    float mv_re_z = -1.0f;
    float mv_t = -1.0f;
    float mv_hit = 0.0f;
    float mv_u0 = 0.5f, mv_v0 = 0.5f;
    uint32_t hit_cnt = 0;

    float qx = fractf(sinf(idx.x * 12.9898f + idx.y * 78.233f) * 43758.5453f);
    float qy = fractf(sinf(idx.x * 39.3468f + idx.y * 11.135f) * 24634.6345f);
    float res_w = static_cast<float>(dim.x);
    float res_h = static_cast<float>(dim.y);

    for (uint32_t s = 0; s < spf; ++s) {
        float jx = (sc == 0u && s == 0u) ? 0.0f : (fractf(qx + static_cast<float>(sc + s) * 0.7548776662f) - 0.5f);
        float jy = (sc == 0u && s == 0u) ? 0.0f : (fractf(qy + static_cast<float>(sc + s) * 0.5698402910f) - 0.5f);
        float u = 0.5f, v = 0.5f, re_z = -1.0f;
        float3 ro = f3(params.eye_pos), rd = make_float3(0.0f, 0.0f, -1.0f);
        compute_camera_ray(idx.x, idx.y, res_w, res_h, jx, jy, u, v, ro, rd, re_z);

        float3 fN, fAlb;
        float ft, fHit;
        uint32_t fTri = 0u, fInst = 0u, fProto = 0u;
        float2 fBary = make_float2(0.0f, 0.0f);
        rad_sum += trace_path(ro, rd, rng, fN, ft, fAlb, fHit, fTri, fBary, fInst, fProto);
        if (fHit > 0.5f) ++hit_cnt;
        if (s == 0u) {
            mv_tri = fTri; mv_bary = fBary; mv_inst = fInst; mv_proto = fProto;
            mv_N = fN; mv_ro = ro; mv_rd = rd; mv_re_z = re_z; mv_t = ft; mv_hit = fHit;
            mv_u0 = (static_cast<float>(idx.x) + 0.5f) / res_w;
            mv_v0 = (static_cast<float>(idx.y) + 0.5f) / res_h;
        }
        if (s == 0u || (prim_hit < 0.5f && fHit > 0.5f)) {
            prim_N = fN; prim_t = ft; prim_alb = fAlb; prim_hit = fHit;
        }
    }

    write_pixel_motion(
        out_i, dim.x, dim.y, mv_u0, mv_v0, mv_ro, mv_rd, mv_re_z,
        mv_t, mv_hit, mv_tri, mv_bary, mv_inst, mv_proto, mv_N
    );

    float3 sample_rad = uc_optix::safe_vec3_di(rad_sum / static_cast<float>(spf));
    float n_cur = static_cast<float>(sc + spf);
    float w = static_cast<float>(spf) / n_cur;
    float cur_cov = static_cast<float>(hit_cnt) / static_cast<float>(spf);
    float cov = (sc == 0u) ? cur_cov : (prev_a.w * (1.0f - w) + cur_cov * w);
    float3 prev_rad = f3(prev_data);
    if (!isfinite(prev_rad.x) || !isfinite(prev_rad.y) || !isfinite(prev_rad.z)) {
        prev_rad = make_float3(0.0f, 0.0f, 0.0f);
    }
    float3 final_rad = (sc == 0u) ? sample_rad : mix3(prev_rad, sample_rad, w);

    float accum_state = 0.0f;
    if (sc > 0u) {
        float lum_new = fmaxf(dot3(sample_rad, make_float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        float lum_old = fmaxf(dot3(prev_rad, make_float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        float lum_cur = fmaxf(dot3(final_rad, make_float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        float p_new = sqrtf(lum_new / (1.0f + lum_new));
        float p_old = sqrtf(lum_old / (1.0f + lum_old));
        float p_cur = sqrtf(lum_cur / (1.0f + lum_cur));
        float m2_prev = fmaxf(prev_data.w, 0.0f);
        bool is_sil = (cov > 0.001f && cov < 0.999f);
        float m2_new = is_sil ? m2_prev : fmaxf(0.0f, m2_prev + static_cast<float>(spf) * (p_new - p_old) * (p_new - p_cur));
        accum_state = m2_new;

        if (params.adaptive_sampling == 1u && params.interactive_mode == 0u) {
            if (cov < 0.001f && m2_new < 1e-6f && (sc + spf) >= 4u) {
                accum_state = -n_cur;
            } else if (is_sil) {
                if ((sc + spf) >= max(params.adaptive_min_samples, 24u)) {
                    accum_state = -n_cur;
                }
            } else if ((sc + spf) >= params.adaptive_min_samples) {
                float variance = m2_new / fmaxf(n_cur - 1.0f, 1.0f);
                float std_err = sqrtf(variance / fmaxf(n_cur, 1.0f));
                float rel_err = std_err / fmaxf(p_cur, 0.25f);
                if (rel_err < params.adaptive_threshold) {
                    accum_state = -n_cur;
                }
            }
        }
    }

    const bool rad_ok = isfinite(final_rad.x) && isfinite(final_rad.y) && isfinite(final_rad.z);
    if (!rad_ok) {
        final_rad = make_float3(0.0f, 0.0f, 0.0f);
    }
    params.color_out[out_i] = make_float4(final_rad.x, final_rad.y, final_rad.z, isfinite(accum_state) ? accum_state : 0.0f);
    if (sc == 0u) {
        params.normal_depth_out[out_i] = make_float4(prim_N.x * 0.5f + 0.5f, prim_N.y * 0.5f + 0.5f, prim_N.z * 0.5f + 0.5f, prim_t);
    } else if (prim_hit > 0.5f) {
        float4 prev_g = params.normal_depth_out[out_i];
        if (prev_g.w < 0.0f) {
            params.normal_depth_out[out_i] = make_float4(prim_N.x * 0.5f + 0.5f, prim_N.y * 0.5f + 0.5f, prim_N.z * 0.5f + 0.5f, prim_t);
        } else if (sc < 8u && fabsf(prev_g.w - prim_t) < fmaxf(prim_t * 0.05f, 0.05f)) {
            float3 avg_n = normalize3(mix3(f3(prev_g) * 2.0f - make_float3(1.0f, 1.0f, 1.0f), prim_N, w));
            params.normal_depth_out[out_i] = make_float4(avg_n.x * 0.5f + 0.5f, avg_n.y * 0.5f + 0.5f, avg_n.z * 0.5f + 0.5f, prev_g.w * (1.0f - w) + prim_t * w);
        }
    }
    float3 blended_a = f3(prev_a);
    if (prim_hit > 0.5f) {
        blended_a = (sc == 0u || prev_a.w < 0.001f) ? prim_alb : mix3(f3(prev_a), prim_alb, w);
    }
    if (!isfinite(blended_a.x) || !isfinite(blended_a.y) || !isfinite(blended_a.z)) {
        blended_a = make_float3(0.0f, 0.0f, 0.0f);
    }
    params.albedo_out[out_i] = make_float4(blended_a.x, blended_a.y, blended_a.z, cov);
}

extern "C" __global__ void __miss__radiance() {
    optixSetPayload_0(__float_as_uint(-1.0f));
}

extern "C" __global__ void __closesthit__radiance() {
    const auto* sbt = reinterpret_cast<const uc_optix::HitGroupSbtData*>(optixGetSbtDataPointer());
    const float2 bc = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(__float_as_uint(bc.x));
    optixSetPayload_3(__float_as_uint(bc.y));
    optixSetPayload_4(optixGetInstanceId());
    optixSetPayload_5(sbt->material_id);
}

__forceinline__ __device__ float eval_cutout_opacity(
    const uc_optix::ProtoGeomData& pg,
    uint32_t tri,
    const float2& bc,
    uint32_t inst_id,
    bool force_diff_alpha_check
) {
#ifdef UC_HAS_MDL
    if (pg.mdl_mat_slot >= 0
        && pg.mdl_mat_slot < static_cast<int32_t>(params.num_mdl_materials)
        && params.mdl_materials != nullptr) {
        const uc_optix::UcMdlMaterialRecord& mdl_rec = params.mdl_materials[pg.mdl_mat_slot];
        if (mdl_rec.cutout_idx < 0) {
            return clampf(mdl_rec.cutout_const, 0.0f, 1.0f);
        }
        if (params.show_textures == 0u && mdl_rec.cutout_tex_idx > 0) {
            return 1.0f;
        }
        if (params.mdl_tex_handler != nullptr) {
            const float w = 1.0f - bc.x - bc.y;
            const uint32_t i0 = tri * 3u;
            const float2 uv_raw = make_float2(
                w * pg.v4[i0].w + bc.x * pg.v4[i0 + 1u].w + bc.y * pg.v4[i0 + 2u].w,
                w * pg.n4[i0].w + bc.x * pg.n4[i0 + 1u].w + bc.y * pg.n4[i0 + 2u].w
            );

            // Fast path: direct 2D texture lookup cutout on UV0 (skips Shading_state_material & optixDirectCall)
            if (params.show_textures != 0u
                && mdl_rec.cutout_tex_idx > 0
                && static_cast<uint32_t>(mdl_rec.cutout_tex_idx) < params.mdl_tex_handler->num_mdl_textures
                && params.mdl_tex_handler->mdl_textures != nullptr) {
                const uc_optix::UcMdlTextureEntry& te = params.mdl_tex_handler->mdl_textures[mdl_rec.cutout_tex_idx];
                if (te.cuda_tex_obj != 0ull && te.udim_lut_offset < 0) {
                    const float4 c = tex2D<float4>(
                        static_cast<cudaTextureObject_t>(te.cuda_tex_obj), uv_raw.x, uv_raw.y
                    );
                    const int ch = mdl_rec.cutout_tex_chan;
                    const float v = (ch == 3) ? c.w : ((ch == 2) ? c.z : ((ch == 1) ? c.y : c.x));
                    return clampf(v, 0.0f, 1.0f);
                }
            }

            mi::neuraylib::tct_float3 tc_arr[2] = {
                make_float3(uv_raw.x, uv_raw.y, 0.0f),
                make_float3(uv_raw.x, uv_raw.y, 0.0f)
            };
            mi::neuraylib::tct_float4_a16 text_res[16] = {};
            mi::neuraylib::Shading_state_material mdl_state = {};
            mdl_state.text_coords = tc_arr;
            mdl_state.text_results = text_res;
            mdl_state.ro_data_segment = reinterpret_cast<const char*>(mdl_rec.ro_data_ptr);
            mdl_state.object_id = static_cast<mi::neuraylib::tct_int>(inst_id);
            mdl_state.meters_per_scene_unit = (params.meters_per_unit > 1e-5f) ? params.meters_per_unit : 1.0f;

            // Only build expensive N/T/B, P_w, inst_xforms, and uv1 when cutout DAG reads non-UV0 state
            mi::neuraylib::tct_float3 tu_arr[2] = {};
            mi::neuraylib::tct_float3 tv_arr[2] = {};
            if (mdl_rec.cutout_uv0_only == 0) {
                float3 ro_w = optixGetWorldRayOrigin();
                float3 rd_w = optixGetWorldRayDirection();
                float hit_t = optixGetRayTmax();
                float3 P_w = ro_w + rd_w * hit_t;
                float4 n0 = pg.n4[i0], n1 = pg.n4[i0 + 1u], n2 = pg.n4[i0 + 2u];
                float4 t0 = pg.t4[i0], t1 = pg.t4[i0 + 1u], t2 = pg.t4[i0 + 2u];
                float3 N_w = transform_norm(inst_id, normalize3(f3(n0) * w + f3(n1) * bc.x + f3(n2) * bc.y));
                if (dot3(N_w, -rd_w) < 0.0f) N_w = -N_w;
                float3 T_w, B_w;
                float3 T_interp = transform_tan(inst_id, f3(t0) * w + f3(t1) * bc.x + f3(t2) * bc.y);
                if (dot3(T_interp, T_interp) > 1e-6f) {
                    T_w = normalize3(T_interp - N_w * dot3(T_interp, N_w));
                    float h_sign = ((w * t0.w + bc.x * t1.w + bc.y * t2.w) < 0.0f) ? -1.0f : 1.0f;
                    B_w = cross3(N_w, T_w) * h_sign;
                } else {
                    build_onb(N_w, T_w, B_w);
                }
                if (pg.has_uv1 != 0 && pg.uv1 != nullptr) {
                    float2 u1_0 = pg.uv1[i0], u1_1 = pg.uv1[i0 + 1u], u1_2 = pg.uv1[i0 + 2u];
                    tc_arr[1] = make_float3(
                        w * u1_0.x + bc.x * u1_1.x + bc.y * u1_2.x,
                        w * u1_0.y + bc.x * u1_1.y + bc.y * u1_2.y,
                        0.0f
                    );
                }
                tu_arr[0] = T_w; tu_arr[1] = T_w;
                tv_arr[0] = B_w; tv_arr[1] = B_w;
                mdl_state.normal = N_w;
                mdl_state.geom_normal = N_w;
                mdl_state.position = P_w;
                mdl_state.tangent_u = tu_arr;
                mdl_state.tangent_v = tv_arr;
                const uc_optix::InstXformData& xf_mdl = params.inst_xforms[inst_id];
                mdl_state.world_to_object = reinterpret_cast<const mi::neuraylib::tct_float4_a16*>(xf_mdl.world_to_obj_rows);
                mdl_state.object_to_world = reinterpret_cast<const mi::neuraylib::tct_float4_a16*>(xf_mdl.obj_to_world_rows);
            }
            mi::neuraylib::Resource_data res_data = {};
            res_data.texture_handler = reinterpret_cast<const mi::neuraylib::Texture_handler_base*>(params.mdl_tex_handler);
            float cut_op = mdl_rec.cutout_const;
            optixDirectCall<void>(
                static_cast<unsigned int>(mdl_rec.cutout_idx),
                &cut_op, &mdl_state, &res_data, reinterpret_cast<const char*>(mdl_rec.arg_block_ptr)
            );
            return clampf(cut_op, 0.0f, 1.0f);
        }
        return clampf(mdl_rec.cutout_const, 0.0f, 1.0f);
    }
#endif

    const float4* m = pg.mats9;
    int diff_slot = __float2int_rn(m[1].y);
    int op_slot = __float2int_rn(m[8].w);
    int mat_flags = __float2int_rn(m[5].w);
    bool is_cutout = (mat_flags & 4) != 0;

    float w = 1.0f - bc.x - bc.y;
    uint32_t i0 = tri * 3u;
    float2 uv_raw = make_float2(
        w * pg.v4[i0].w + bc.x * pg.v4[i0 + 1u].w + bc.y * pg.v4[i0 + 2u].w,
        w * pg.n4[i0].w + bc.x * pg.n4[i0 + 1u].w + bc.y * pg.n4[i0 + 2u].w
    );
    float op = clampf(m[2].w, 0.0f, 1.0f);
    float2 uv = apply_mdl_uv_xform(uv_raw, m[12], m[13]);
    if (has_tex_slot(op_slot)) {
        int op_swiz = (__float2int_rn(m[13].z) >> 8) & 7;
        op *= sample_opacity_tex(op_slot, uv, op_swiz);
    } else if ((force_diff_alpha_check || is_cutout) && has_tex_slot(diff_slot)) {
        op *= sample_diff_alpha(diff_slot, uv);
    }
    return op;
}

extern "C" __global__ void __anyhit__cutout() {
    const auto* sbt = reinterpret_cast<const uc_optix::HitGroupSbtData*>(optixGetSbtDataPointer());
    const uc_optix::ProtoGeomData& pg = params.proto_geoms[sbt->material_id];
#ifdef UC_HAS_MDL
    if (pg.mdl_mat_slot >= 0
        && pg.mdl_mat_slot < static_cast<int32_t>(params.num_mdl_materials)
        && params.mdl_materials != nullptr) {
        const uc_optix::UcMdlMaterialRecord& mdl_rec = params.mdl_materials[pg.mdl_mat_slot];
        if (mdl_rec.cutout_idx < 0) {
            if (mdl_rec.cutout_const >= 0.99f) return;
            if (mdl_rec.cutout_const < 0.55f) {
                optixIgnoreIntersection();
            }
            return;
        }
        float op_mdl = eval_cutout_opacity(pg, optixGetPrimitiveIndex(), optixGetTriangleBarycentrics(), optixGetInstanceId(), true);
        if (op_mdl < 0.55f) {
            optixIgnoreIntersection();
        }
        return;
    }
#endif
    const float4* m = pg.mats9;
    int op_slot = __float2int_rn(m[8].w);
    int mat_flags = __float2int_rn(m[5].w);
    bool is_cutout = (mat_flags & 4) != 0;
    if (!is_cutout && !has_tex_slot(op_slot)) return;

    float op = eval_cutout_opacity(pg, optixGetPrimitiveIndex(), optixGetTriangleBarycentrics(), optixGetInstanceId(), true);
    if (op < 0.55f) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __miss__shadow() {
    // Keep existing visibility accumulated in p0, p1, p2 and terminate shadow loop
}

extern "C" __global__ void __anyhit__shadow_cutout() {
    const auto* sbt = reinterpret_cast<const uc_optix::HitGroupSbtData*>(optixGetSbtDataPointer());
    const uc_optix::ProtoGeomData& pg = params.proto_geoms[sbt->material_id];
    const float4* m = pg.mats9;
    int op_slot = __float2int_rn(m[8].w);
    int mat_flags = __float2int_rn(m[5].w);
    bool is_cutout = (mat_flags & 4) != 0;
    float op_base = clampf(m[2].w, 0.0f, 1.0f);
    float tr_base = clampf(m[5].y, 0.0f, 1.0f);

#ifdef UC_HAS_MDL
    if (pg.mdl_mat_slot >= 0
        && pg.mdl_mat_slot < static_cast<int32_t>(params.num_mdl_materials)
        && params.mdl_materials != nullptr) {
        const uc_optix::UcMdlMaterialRecord& mdl_rec = params.mdl_materials[pg.mdl_mat_slot];
        if (mdl_rec.cutout_idx < 0) {
            if (mdl_rec.cutout_const < 0.55f) {
                optixIgnoreIntersection();
                return;
            }
            if (mdl_rec.cutout_const >= 0.99f && tr_base <= 0.01f) {
                optixSetPayload_0(__float_as_uint(0.0f));
                optixSetPayload_1(__float_as_uint(0.0f));
                optixSetPayload_2(__float_as_uint(0.0f));
                optixTerminateRay();
                return;
            }
        } else {
            is_cutout = true;
        }
    } else
#endif
    if (!is_cutout && !has_tex_slot(op_slot) && op_base >= 0.99f && tr_base <= 0.01f) {
        // Pure opaque shadow hit fast-path: zero vertex/UV reads
        optixSetPayload_0(__float_as_uint(0.0f));
        optixSetPayload_1(__float_as_uint(0.0f));
        optixSetPayload_2(__float_as_uint(0.0f));
        optixTerminateRay();
        return;
    }

    uint32_t tri = optixGetPrimitiveIndex();
    float2 bc = optixGetTriangleBarycentrics();
    uint32_t inst_id = optixGetInstanceId();

    float op = eval_cutout_opacity(pg, tri, bc, inst_id, false);

    if (is_cutout) {
        if (op < 0.55f) {
            optixIgnoreIntersection();
            return;
        }
    } else if (op < 0.01f) {
        optixIgnoreIntersection();
        return;
    }

    if (tr_base <= 0.01f && op >= 0.99f) {
        optixSetPayload_0(__float_as_uint(0.0f));
        optixSetPayload_1(__float_as_uint(0.0f));
        optixSetPayload_2(__float_as_uint(0.0f));
        optixTerminateRay();
        return;
    }

    float w = 1.0f - bc.x - bc.y;
    uint32_t i0 = tri * 3u;
    float2 uv = make_float2(
        w * pg.v4[i0].w + bc.x * pg.v4[i0 + 1u].w + bc.y * pg.v4[i0 + 2u].w,
        w * pg.n4[i0].w + bc.x * pg.n4[i0 + 1u].w + bc.y * pg.n4[i0 + 2u].w
    );
    uv = apply_mdl_uv_xform(uv, m[12], m[13]);
    int metal_slot = __float2int_rn(m[12].x);

    float3 vis = make_float3(
        __uint_as_float(optixGetPayload_0()),
        __uint_as_float(optixGetPayload_1()),
        __uint_as_float(optixGetPayload_2())
    );
    float metallic = clampf(m[1].x, 0.0f, 1.0f);
    if (has_tex_slot(metal_slot)) {
        int orm_mask = __float2int_rn(m[13].z);
        int m_swiz = (orm_mask >> 5) & 7;
        metallic *= sample_rough_tex(metal_slot, uv, metallic, (orm_mask & 2) ? 2 : 0, m_swiz);
        metallic = clampf(metallic, 0.0f, 1.0f);
    }
    float tr = tr_base * (1.0f - metallic);

    if (tr > 0.01f) {
        float3 n_tri = normalize3(f3(pg.n4[i0]) * w + f3(pg.n4[i0 + 1u]) * bc.x + f3(pg.n4[i0 + 2u]) * bc.y);
        n_tri = transform_norm(inst_id, n_tri);
        float3 rd = optixGetWorldRayDirection();
        bool s_enter = dot3(n_tri, rd) < 0.0f;
        bool s_thin = (mat_flags & 1) != 0;
        // Solid glass attenuates once on entry (or thin_walled once per sheet); skip second hit on exit
        if (!s_enter && !s_thin) {
            optixIgnoreIntersection();
            return;
        }
        float ior_s = fmaxf(m[5].x, 1.0f);
        float f_s = fresnel_dielectric(fabsf(dot3(n_tri, rd)), s_enter ? (1.0f / ior_s) : ior_s);
        float3 t_col_raw = clamp3(f3(m[6]), 0.02f, 1.0f);
        float t_depth = fmaxf(m[5].z, 0.0f);
        float3 t_col = t_col_raw;
        if (t_depth > 0.02f && !s_thin) {
            float mpu_s = (params.meters_per_unit > 1e-4f) ? params.meters_per_unit : 1.0f;
            float est_d_m = clampf(0.85f * mpu_s, 0.25f, 1.25f);
            float opt_pow = clampf(est_d_m / t_depth, 0.15f, 3.0f);
            t_col = make_float3(
                powf(t_col_raw.x, opt_pow),
                powf(t_col_raw.y, opt_pow),
                powf(t_col_raw.z, opt_pow)
            );
        }
        float pass_w = tr * (1.0f - f_s) * op + (1.0f - op);
        vis *= mix3(make_float3(1.0f, 1.0f, 1.0f), t_col, op) * pass_w;
        optixSetPayload_0(__float_as_uint(vis.x));
        optixSetPayload_1(__float_as_uint(vis.y));
        optixSetPayload_2(__float_as_uint(vis.z));
        if (max3(vis) >= 0.005f) optixIgnoreIntersection();
        else optixTerminateRay();
        return;
    }

    if (op < 0.99f && !is_cutout) {
        vis *= mix3(make_float3(1.0f, 1.0f, 1.0f), clamp3(f3(m[0]), 0.25f, 1.0f), 0.30f) * (1.0f - op);
        optixSetPayload_0(__float_as_uint(vis.x));
        optixSetPayload_1(__float_as_uint(vis.y));
        optixSetPayload_2(__float_as_uint(vis.z));
        if (max3(vis) >= 0.005f) optixIgnoreIntersection();
        else optixTerminateRay();
        return;
    }

    optixSetPayload_0(__float_as_uint(0.0f));
    optixSetPayload_1(__float_as_uint(0.0f));
    optixSetPayload_2(__float_as_uint(0.0f));
    optixTerminateRay();
}

extern "C" __global__ void __closesthit__shadow() {
    optixSetPayload_0(__float_as_uint(0.0f));
    optixSetPayload_1(__float_as_uint(0.0f));
    optixSetPayload_2(__float_as_uint(0.0f));
}

// =========================================================================
// Minifazis 5.2: ReSTIR DI + ReSTIR GI Pass 1 (Initial Candidates + 1-Bounce GI)
// =========================================================================
extern "C" __global__ void __raygen__restir_init() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    if (idx.x >= dim.x || idx.y >= dim.y) return;

    const uint32_t out_i = idx.y * dim.x + idx.x;
    const uint32_t sc = params.sample_index;
    const uint32_t spf = max(params.spf, 1u);

    float4 prev_data = (sc > 0u) ? params.color_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 prev_a = (sc > 0u) ? params.albedo_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (params.adaptive_sampling == 1u && params.interactive_mode == 0u && sc > 0u && prev_data.w < -0.5f) {
        if (params.restir_surfaces) {
            uc_optix::ReSTIRSurface empty_s = {};
            params.restir_surfaces[out_i] = empty_s;
        }
        return;
    }

    if (params.active_pixels_out) {
        atomicAdd(params.active_pixels_out, 1u);
    }

    uint32_t seed_in = idx.x * 1973u + idx.y * 9277u + (params.restir_frame_index + 1u) * 26699u + static_cast<uint32_t>(params.frame_seed * 65536.0f);
    uint32_t rng = pcg_hash(seed_in);
    float res_w = static_cast<float>(dim.x);
    float res_h = static_cast<float>(dim.y);

    float qx = fractf(sinf(idx.x * 12.9898f + idx.y * 78.233f) * 43758.5453f);
    float qy = fractf(sinf(idx.x * 39.3468f + idx.y * 11.135f) * 24634.6345f);
    float jx = (sc == 0u) ? 0.0f : (fractf(qx + static_cast<float>(sc) * 0.7548776662f) - 0.5f);
    float jy = (sc == 0u) ? 0.0f : (fractf(qy + static_cast<float>(sc) * 0.5698402910f) - 0.5f);
    float u0 = 0.5f, v0 = 0.5f, re_z = -1.0f;
    float3 ro = f3(params.eye_pos), rd = make_float3(0.0f, 0.0f, -1.0f);
    compute_camera_ray(idx.x, idx.y, res_w, res_h, jx, jy, u0, v0, ro, rd, re_z);
    float cu_unj = (static_cast<float>(idx.x) + 0.5f) / res_w;
    float cv_unj = (static_cast<float>(idx.y) + 0.5f) / res_h;

    float hit_t = -1.0f;
    uint32_t hit_tri = 0u, inst_id = 0u, proto_id = 0u;
    float2 bary = make_float2(0.0f, 0.0f);
    bool hit = trace_closest(ro, rd, hit_t, hit_tri, bary, inst_id, proto_id);

    if (!hit) {
        write_pixel_motion(out_i, dim.x, dim.y, cu_unj, cv_unj, ro, rd, re_z, -1.0f, 0.0f, 0u, bary, 0u, 0u, make_float3(0.0f, 1.0f, 0.0f));
        float3 sky = (params.show_dome_bg == 1 && params.has_dome_light != 0) ? sample_dome(rd) : f3(params.bg_color);
        write_pixel_progressive(out_i, params.restir_accum_count, 1u, prev_data, prev_a, sky, 0.0f, make_float3(0.0f, 1.0f, 0.0f), -1.0f, make_float3(0.0f, 0.0f, 0.0f), 0.0f);
        if (params.demod_out) params.demod_out[out_i] = uc_optix::pack_h4(sky.x, sky.y, sky.z, 1.0f);
        if (params.spec_albedo_out) params.spec_albedo_out[out_i] = uc_optix::pack_h4(0.0f, 0.0f, 0.0f, 1.0f);
        if (params.restir_surfaces) { uc_optix::ReSTIRSurface es = {}; params.restir_surfaces[out_i] = es; }
        if (params.di_init) params.di_init[out_i] = uc_optix::di_make_empty();
        if (params.gi_init) params.gi_init[out_i] = uc_optix::gi_make_empty();
        if (params.di_res_out) params.di_res_out[out_i] = uc_optix::di_make_empty();
        if (params.gi_res_out) params.gi_res_out[out_i] = uc_optix::gi_make_empty();
        return;
    }

    float3 P, N, geom_N, base_col, sss_col, trans_col, F0, F_V, alb_eff;
    float roughness, metallic, mat_trans, mat_sss, mat_opacity, mat_ior, spec_prob;
    float3 prim_em = make_float3(0.0f, 0.0f, 0.0f);
    decode_hit_material(
        ro, rd, hit_t, hit_tri, bary, inst_id, proto_id,
        P, N, geom_N, base_col, roughness, metallic, mat_trans, mat_sss,
        sss_col, trans_col, mat_opacity, mat_ior, spec_prob, F0, F_V, alb_eff, &prim_em
    );

    write_pixel_motion(out_i, dim.x, dim.y, cu_unj, cv_unj, ro, rd, re_z, hit_t, 1.0f, hit_tri, bary, inst_id, proto_id, N);

    // Non-opaque, transmissive, SSS, unlit, or native MDL PTX pixels delegate directly to full path tracer
    if (params.lighting_mode == 2 || mat_trans > 0.01f || mat_sss > 0.01f || mat_opacity < 0.99f
        || params.proto_geoms[proto_id].mdl_mat_slot >= 0) {
        float3 rad_sum = make_float3(0.0f, 0.0f, 0.0f);
        float3 prim_N = N, prim_alb = alb_eff;
        float prim_t = hit_t, prim_hit = 1.0f;
        uint32_t hit_cnt = 0u;
        for (uint32_t s = 0; s < spf; ++s) {
            float3 sN, sAlb;
            float st, sHit;
            uint32_t sTri = 0u, sInst = 0u, sProto = 0u;
            float2 sBary = make_float2(0.0f, 0.0f);
            if (s == 0u) {
                rad_sum += trace_path(
                    ro, rd, rng, sN, st, sAlb, sHit, sTri, sBary, sInst, sProto,
                    false, -1, 1.0f, true, hit_t, hit_tri, bary, inst_id, proto_id
                );
            } else {
                float ju = fractf(qx + static_cast<float>(sc + s) * 0.7548776662f) - 0.5f;
                float jv = fractf(qy + static_cast<float>(sc + s) * 0.5698402910f) - 0.5f;
                float su, sv, sre_z; float3 sro, srd;
                compute_camera_ray(idx.x, idx.y, res_w, res_h, ju, jv, su, sv, sro, srd, sre_z);
                rad_sum += trace_path(sro, srd, rng, sN, st, sAlb, sHit, sTri, sBary, sInst, sProto);
            }
            if (sHit > 0.5f) ++hit_cnt;
            if (s == 0u) { prim_N = sN; prim_t = st; prim_alb = sAlb; prim_hit = sHit; }
        }
        float3 sample_rad = rad_sum / static_cast<float>(spf);
        write_pixel_progressive(out_i, sc, spf, prev_data, prev_a, sample_rad, static_cast<float>(hit_cnt) / static_cast<float>(spf), prim_N, prim_t, prim_alb, prim_hit);
        if (params.demod_out) {
            float3 alb_out = make_float3(
                fmaxf(f3(params.albedo_out[out_i]).x, 0.03f),
                fmaxf(f3(params.albedo_out[out_i]).y, 0.03f),
                fmaxf(f3(params.albedo_out[out_i]).z, 0.03f)
            );
            float3 cur_col = f3(params.color_out[out_i]);
            float3 rad_for_demod = (sc > 0u) ? cur_col : sample_rad;
            float3 dm = uc_optix::safe_vec3_di(make_float3(
                rad_for_demod.x / alb_out.x,
                rad_for_demod.y / alb_out.y,
                rad_for_demod.z / alb_out.z
            ));
            float dm_lum = uc_optix::di_lum(dm);
            float max_dm_l = (params.interactive_mode != 0u) ? 32.0f : 96.0f;
            if (dm_lum > max_dm_l && isfinite(dm_lum)) {
                dm *= max_dm_l / dm_lum;
            }
            params.demod_out[out_i] = uc_optix::pack_h4(dm.x, dm.y, dm.z, 1.0f);
        }
        if (params.spec_albedo_out) params.spec_albedo_out[out_i] = uc_optix::pack_h4(F_V.x, F_V.y, F_V.z, roughness);
        if (params.restir_surfaces) { uc_optix::ReSTIRSurface es = {}; params.restir_surfaces[out_i] = es; }
        if (params.di_init) params.di_init[out_i] = uc_optix::di_make_empty();
        if (params.gi_init) params.gi_init[out_i] = uc_optix::gi_make_empty();
        if (params.di_res_out) params.di_res_out[out_i] = uc_optix::di_make_empty();
        if (params.gi_res_out) params.gi_res_out[out_i] = uc_optix::gi_make_empty();
        return;
    }

    // Store opaque surface record for Reuse pass
    const float4* hit_m = params.proto_geoms[proto_id].mats9;
    float coat_w = clampf(hit_m[9].w, 0.0f, 1.0f);
    float3 coat_col = clamp3(f3(hit_m[9]), 0.0f, 1.0f);
    float coat_r = clampf(hit_m[10].x, 0.04f, 1.0f);
    float coat_ior = fmaxf(hit_m[10].y, 1.0f);
    uc_optix::ReSTIRSurface surf = uc_optix::make_restir_surface(
        P, N, geom_N, roughness, metallic, spec_prob, 1.0f, 1.0f,
        base_col, F0, prim_em, coat_col, coat_w, coat_r, coat_ior
    );
    params.restir_surfaces[out_i] = surf;
    if (params.spec_albedo_out) params.spec_albedo_out[out_i] = uc_optix::pack_h4(F_V.x, F_V.y, F_V.z, roughness);

    // Update primary albedo & G-buffer immediately
    const uint32_t r_sc = params.restir_accum_count;
    float w_a = 1.0f / static_cast<float>(r_sc + 1u);
    float3 blended_a = (r_sc == 0u || prev_a.w < 0.001f) ? alb_eff : mix3(f3(prev_a), alb_eff, w_a);
    params.albedo_out[out_i] = make_float4(blended_a.x, blended_a.y, blended_a.z, 1.0f);
    if (r_sc == 0u) {
        params.normal_depth_out[out_i] = make_float4(N.x * 0.5f + 0.5f, N.y * 0.5f + 0.5f, N.z * 0.5f + 0.5f, hit_t);
    } else if (r_sc < 8u) {
        float4 pg = params.normal_depth_out[out_i];
        if (pg.w < 0.0f || fabsf(pg.w - hit_t) < fmaxf(hit_t * 0.05f, 0.05f)) {
            params.normal_depth_out[out_i] = make_float4(N.x * 0.5f + 0.5f, N.y * 0.5f + 0.5f, N.z * 0.5f + 0.5f, hit_t);
        }
    }

    float3 V = -rd;
    // --- ReSTIR DI Candidate RIS ---
    uc_optix::ReSTIRDIReservoir di_res = uc_optix::di_make_empty();
    if (params.lighting_mode == 1u) {
        uint32_t nl = (params.d_lights != nullptr) ? params.num_lights : 0u;
        uint32_t has_dome_cdf_imp = (params.has_dome_light != 0 && params.has_dome_cdf == 1 && params.has_dome_map == 1 && params.sky_color.w > 1e-5f) ? 1u : 0u;
        uint32_t total_em = nl + has_dome_cdf_imp;
        if (total_em > 0u) {
            uint32_t m_cand = (total_em <= 8u) ? total_em : 8u;
            float dome_prob = (nl > 0u) ? (has_dome_cdf_imp ? 0.15f : 0.0f) : 1.0f;
            float win_phat = 0.0f;
            int win_e_id = -2;
            float3 win_L = make_float3(0.0f, 1.0f, 0.0f);
            float win_dist = 1e6f;
            float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
            for (uint32_t ci = 0; ci < m_cand; ++ci) {
                int e_id = -1;
                float sel_prob = 1.0f;
                if (total_em <= 8u) {
                    e_id = (has_dome_cdf_imp && ci == nl) ? -1 : static_cast<int>(ci);
                    sel_prob = 1.0f;
                } else {
                    float u_sel = (static_cast<float>(ci) + randf(rng)) / static_cast<float>(m_cand);
                    if (has_dome_cdf_imp && u_sel < dome_prob) {
                        e_id = -1;
                        sel_prob = dome_prob;
                    } else {
                        float u_l = (u_sel - dome_prob) / fmaxf(1.0f - dome_prob, 1e-6f);
                        float pmf_l = 1.0f;
                        uint32_t li = sample_optix_light_cdf(u_l, pmf_l);
                        e_id = static_cast<int>(li);
                        sel_prob = (1.0f - dome_prob) * pmf_l;
                    }
                }
                uc_optix::ReSTIRDIReservoir cand;
                sample_di_emitter(e_id, P, N, V, roughness, spec_prob, rng, cand);
                float ld_m = (e_id >= 0 && static_cast<uint32_t>(e_id) < nl) ? params.d_lights[e_id].dir.w : 1.0f;
                float ls_m = (e_id >= 0 && static_cast<uint32_t>(e_id) < nl) ? params.d_lights[e_id].right.w : 1.0f;
                float3 cL, cContrib;
                float cDist = 0.0f;
                float p_hat = uc_optix::di_eval_target_pdf(cand, surf, V, params.enable_diffuse, params.enable_specular, cL, cDist, cContrib, ld_m, ls_m);
                float ris_w = (p_hat > 0.0f) ? (p_hat / fmaxf(sel_prob, 1e-7f)) : 0.0f;
                if (uc_optix::di_update_reservoir(di_res, cand, ris_w, 1.0f, randf(rng))) {
                    win_phat = p_hat;
                    win_e_id = e_id;
                    win_L = cL;
                    win_dist = cDist;
                }
            }
            if (total_em <= 8u) di_res.stats.w = 1.0f;
            uc_optix::di_finalize_reservoir(di_res, win_phat);
            // Winner-only initial shadow ray (1 trace_shadow per pixel instead of up to 8)
            if (di_res.stats.y > 0.0f && win_e_id >= -1) {
                float3 vis = make_float3(1.0f, 1.0f, 1.0f);
                if (win_e_id >= 0 && static_cast<uint32_t>(win_e_id) < nl) {
                    if (params.d_lights[win_e_id].pos.w >= 0.5f && params.enable_shadows == 1) {
                        vis = eval_optix_light_shadow(params.d_lights[win_e_id], P + geom_N * eps_s, win_L, fmaxf(win_dist - 0.01f, 0.02f));
                    }
                } else if (params.enable_shadows == 1) {
                    vis = trace_shadow(P + geom_N * eps_s, win_L, fmaxf(win_dist - 0.01f, 0.02f));
                }
                if (max3(vis) <= 0.002f) {
                    di_res.stats.x = 0.0f;
                    di_res.stats.y = 0.0f;
                    di_res.stats.z = 0.0f;
                }
            }
        }
    } else if (params.lighting_mode == 0u && params.has_dome_light == 0) {
        // Headlight virtual candidate
        uc_optix::ReSTIRDIReservoir hc = uc_optix::di_make_empty();
        float3 kd_dir = normalize3(make_float3(0.45f, 0.78f, 0.42f));
        hc.pos_type = make_float4(kd_dir.x, kd_dir.y, kd_dir.z, -1.0f);
        hc.rad_dist = make_float4(1.4f, 1.4f, 1.4f, 1e6f);
        float3 cL, cContrib; float cDist;
        float ph = uc_optix::di_eval_target_pdf(hc, surf, V, params.enable_diffuse, params.enable_specular, cL, cDist, cContrib);
        uc_optix::di_update_reservoir(di_res, hc, ph, 1.0f, 0.0f);
        uc_optix::di_finalize_reservoir(di_res, ph);
        if (di_res.stats.y > 0.0f) {
            float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
            float3 vis = trace_shadow(P + geom_N * eps_s, cL, 1e5f);
            if (max3(vis) <= 0.002f) { di_res.stats.x = 0.0f; di_res.stats.y = 0.0f; }
        }
    }
    if (params.di_init) params.di_init[out_i] = di_res;

    // --- ReSTIR GI 1-Bounce RIS (1 ray on interactive/heavy frames, up to 2 on fast stationary) ---
    uc_optix::ReSTIRGIReservoir gi_res = uc_optix::gi_make_empty();
    uint32_t gi_spp = (params.interactive_mode == 0u && params.spf >= 3u) ? 2u : 1u;
    float win_ph_gi = 0.0f;
    for (uint32_t gs = 0u; gs < gi_spp; ++gs) {
        float3 next_dir;
        if (randf(rng) < spec_prob) {
            float3 H = sample_ggx_half(N, roughness, rand2(rng));
            next_dir = reflect_vec(-V, H);
            if (dot3(N, next_dir) <= 0.005f) {
                next_dir = normalize3(next_dir + N * (0.02f - dot3(N, next_dir)));
            }
        } else {
            next_dir = sample_cosine_hemisphere(N, rand2(rng));
        }
        float brdf_pdf = eval_brdf_pdf(N, V, next_dir, roughness, spec_prob);
        if (dot3(geom_N, next_dir) < 0.0f) {
            next_dir = normalize3(next_dir - geom_N * (dot3(geom_N, next_dir) - 0.02f));
        }
        if (dot3(geom_N, next_dir) <= 0.001f || dot3(N, next_dir) <= 0.001f) {
            gi_res.state.z += 1.0f;
            continue;
        }
        float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
        float gi_t = -1.0f;
        uint32_t gi_tri = 0u, gi_inst = 0u, gi_proto = 0u;
        float2 gi_bary = make_float2(0.0f, 0.0f);
        float3 x_s, n_s, L_s = make_float3(0.0f, 0.0f, 0.0f);

        if (trace_closest(P + geom_N * eps_s, next_dir, gi_t, gi_tri, gi_bary, gi_inst, gi_proto)) {
            float3 ggn, gbc, gsc, gtc, gf0, gfv, gae;
            float3 gi_em = make_float3(0.0f, 0.0f, 0.0f);
            float gr, gm, gtr, gss, gop, gio, gsp;
            decode_hit_material(
                P + geom_N * eps_s, next_dir, gi_t, gi_tri, gi_bary, gi_inst, gi_proto,
                x_s, n_s, ggn, gbc, gr, gm, gtr, gss, gsc, gtc, gop, gio, gsp, gf0, gfv, gae, &gi_em
            );
            float g_diff_w = (1.0f - gtr) * (1.0f - gss * 0.85f);
            L_s = gi_em + eval_direct_nee(x_s, ggn, n_s, -next_dir, gi_t, gbc, gr, gm, gf0, gsp, g_diff_w, rng);
            if (params.max_bounces >= 2u) {
                float3 sN2, sAlb2; float st2, sHit2;
                uint32_t tri2 = 0u, inst2 = 0u, proto2 = 0u; float2 bary2 = make_float2(0.0f, 0.0f);
                float3 d2 = make_float3(0.0f, 0.0f, 0.0f);
                float3 tp2 = make_float3(0.0f, 0.0f, 0.0f);
                bool d2_ok = false;
                if (randf(rng) < gsp) {
                    float3 H2 = sample_ggx_half(n_s, gr, rand2(rng));
                    d2 = reflect_vec(next_dir, H2);
                    if (dot3(n_s, d2) > 0.005f && dot3(ggn, d2) > 0.001f) {
                        float VdotH2 = fmaxf(dot3(-next_dir, H2), 0.005f);
                        float NdotV2 = fmaxf(dot3(n_s, -next_dir), 0.005f);
                        float NdotH2 = fmaxf(dot3(n_s, H2), 0.005f);
                        float3 F_H2 = fresnelSchlick(VdotH2, gf0);
                        float G2 = GeometrySmithGGX(n_s, -next_dir, d2, gr);
                        tp2 = clamp3((F_H2 * (G2 * VdotH2)) / fmaxf(gsp * NdotV2 * NdotH2, 1e-4f), 0.0f, 3.0f);
                        d2_ok = true;
                    }
                } else {
                    d2 = sample_cosine_hemisphere(n_s, rand2(rng));
                    if (dot3(n_s, d2) > 0.001f && dot3(ggn, d2) > 0.001f) {
                        float3 kD_s = (make_float3(1.0f, 1.0f, 1.0f) - gfv) * (1.0f - gm) * g_diff_w;
                        tp2 = (kD_s * gbc) / fmaxf(1.0f - gsp, 1e-4f);
                        d2_ok = true;
                    }
                }
                if (d2_ok) {
                    float d2_pdf = eval_brdf_pdf(n_s, -next_dir, d2, gr, gsp);
                    float3 rad2 = trace_path(
                        x_s + ggn * fmaxf(gi_t * 0.0005f, 0.002f), d2, rng,
                        sN2, st2, sAlb2, sHit2, tri2, bary2, inst2, proto2,
                        true, max(static_cast<int>(params.max_bounces) - 1, 1), d2_pdf
                    );
                    L_s += tp2 * uc_optix::safe_vec3_di(rad2);
                }
            }
            if (params.firefly_clamp > 0.1f) {
                float lm = max3(L_s);
                if (lm > params.firefly_clamp * 2.0f) L_s *= (params.firefly_clamp * 2.0f) / lm;
            }
        } else {
            x_s = P + next_dir * 10000.0f;
            n_s = -next_dir;
            if (params.has_dome_light != 0) {
                if (params.has_dome_cdf == 1 && params.has_dome_map == 1) {
                    L_s = sample_dome(next_dir);
                    float pdf_e = dome_env_pdf(next_dir);
                    float w_mis = (brdf_pdf * brdf_pdf) / fmaxf(brdf_pdf * brdf_pdf + pdf_e * pdf_e, 1e-8f);
                    L_s *= w_mis;
                } else {
                    L_s = sample_dome(next_dir);
                    float dome_cap = fmaxf(8.0f * fmaxf(params.sky_color.w, 0.1f), 1.0f);
                    float sm = max3(L_s);
                    if (sm > dome_cap) L_s *= dome_cap / sm;
                }
            } else if (params.lighting_mode == 0u) {
                L_s = mix3(make_float3(0.18f, 0.20f, 0.24f), make_float3(0.92f, 0.96f, 1.02f), 0.5f + 0.5f * next_dir.y);
            }
            if (params.firefly_clamp > 0.1f) {
                float lm = max3(L_s);
                if (lm > params.firefly_clamp * 2.0f) L_s *= (params.firefly_clamp * 2.0f) / lm;
            }
        }
        L_s = uc_optix::safe_vec3_di(L_s);
        uc_optix::ReSTIRGIReservoir cand_gi;
        cand_gi.x_s_valid = make_float4(x_s.x, x_s.y, x_s.z, 1.0f);
        uc_optix::gi_set_n_rad(cand_gi, n_s, L_s);
        uc_optix::gi_set_wsum(cand_gi, 0.0f);
        float3 gL, gContrib; float gDist = 0.0f;
        float ph_gi = uc_optix::gi_eval_target_and_contrib(cand_gi, surf, V, params.enable_diffuse, params.enable_specular, gL, gDist, gContrib);
        cand_gi.state = make_float4(0.0f, ph_gi, 1.0f, brdf_pdf);
        float ris_w_gi = (ph_gi > 0.0f) ? (ph_gi / fmaxf(brdf_pdf, 1e-4f)) : 0.0f;
        if (uc_optix::gi_update_reservoir(gi_res, cand_gi, ris_w_gi, 1.0f, randf(rng))) {
            win_ph_gi = ph_gi;
        }
    }
    uc_optix::gi_finalize_reservoir(gi_res, win_ph_gi);
    if (params.gi_init) params.gi_init[out_i] = gi_res;
}

// =========================================================================
// Minifazis 5.2: ReSTIR DI + ReSTIR GI Pass 2 (Temporal + Spatial Reuse + Final Shade)
// =========================================================================
extern "C" __global__ void __raygen__restir_reuse() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    if (idx.x >= dim.x || idx.y >= dim.y) return;

    const uint32_t out_i = idx.y * dim.x + idx.x;
    const uc_optix::ReSTIRSurface surf = params.restir_surfaces[out_i];
    if (uc_optix::surf_valid(surf) < 0.5f) return;

    const uint32_t sc = params.sample_index;
    const uint32_t spf = max(params.spf, 1u);
    float4 prev_data = (sc > 0u) ? params.color_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 prev_a = (sc > 0u) ? params.albedo_out[out_i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float3 P = uc_optix::surf_P(surf);
    float3 N = uc_optix::surf_N(surf);
    float3 geom_N = uc_optix::surf_gN(surf);
    const float3 ortho_V = normalize3(make_float3(params.inv_view[2].x, params.inv_view[2].y, params.inv_view[2].z));
    float3 V = (params.is_ortho != 0) ? ortho_V : normalize3(f3(params.eye_pos) - P);
    float hit_t = params.normal_depth_out[out_i].w;
    if (hit_t <= 0.0f) hit_t = sqrtf(fmaxf(dot3(f3(params.eye_pos) - P, f3(params.eye_pos) - P), 1e-6f));

    uint32_t seed_in = idx.x * 3571u + idx.y * 8191u + (params.restir_frame_index + 17u) * 41299u + static_cast<uint32_t>(params.frame_seed * 65536.0f);
    uint32_t rng = pcg_hash(seed_in);

    const bool is_inter = (params.interactive_mode != 0u);
    const float di_m_cap = is_inter ? uc_optix::RESTIR_DI_MAX_M_INTERACTIVE : uc_optix::RESTIR_DI_MAX_M;
    const float di_w_cap = is_inter ? 24.0f : 500.0f;
    const float gi_w_cap = is_inter ? 16.0f : 250.0f;
    const float gi_jac_cap = is_inter ? 1.5f : 3.0f;

    uc_optix::ReSTIRDIReservoir di_acc = params.di_init[out_i];
    uc_optix::ReSTIRGIReservoir gi_acc = params.gi_init[out_i];
    float z_di_base = fmaxf(di_acc.stats.w, 1.0f);
    float z_gi_base = fmaxf(gi_acc.state.z, 1.0f);

    // 1. Temporal Reuse (skip on stationary reset sc == 0 so light/material edits start fresh)
    bool allow_temporal = is_inter || (sc > 0u);
    if (allow_temporal && params.prev_eye_pos.w >= 0.5f && params.motion_out != nullptr && params.di_res_in != nullptr && params.gi_res_in != nullptr) {
        float4 mv = uc_optix::unpack_h4(params.motion_out[out_i]);
        if (mv.w > 0.5f) {
            float cu = (static_cast<float>(idx.x) + 0.5f) / static_cast<float>(dim.x);
            float cv = (static_cast<float>(idx.y) + 0.5f) / static_cast<float>(dim.y);
            int px = min(max(static_cast<int>(floorf((cu + mv.x) * static_cast<float>(dim.x))), 0), static_cast<int>(dim.x) - 1);
            int py = min(max(static_cast<int>(floorf((cv + mv.y) * static_cast<float>(dim.y))), 0), static_cast<int>(dim.y) - 1);
            uint32_t p_idx = static_cast<uint32_t>(py) * dim.x + static_cast<uint32_t>(px);

            bool temp_surf_ok = true;
            float3 prev_P = P;
            if (params.prev_normal_depth_out != nullptr) {
                uint2 pg_pk = params.prev_normal_depth_out[p_idx];
                float prev_t = __uint_as_float(pg_pk.y);
                float3 prev_N_surf = uc_optix::unpack_oct_snorm16(pg_pk.x);
                float rel_d = fabsf(hit_t - prev_t) / fmaxf(hit_t, 0.25f);
                temp_surf_ok = (prev_t > 0.0f && isfinite(prev_t) && dot3(N, prev_N_surf) >= 0.85f && rel_d <= 0.15f);
                if (temp_surf_ok) {
                    prev_P = reconstruct_prev_surface_P(px, py, dim.x, dim.y, prev_t, P);
                }
            }

            if (temp_surf_ok) {
                // Temporal DI (tighter M/W caps during interactive camera motion)
                uc_optix::ReSTIRDIReservoir p_di = params.di_res_in[p_idx];
                if (p_di.stats.w > 0.0f) {
                    float m_hist = fminf(p_di.stats.w, di_m_cap);
                    float w_t = 0.0f;
                    if (static_cast<int>(rintf(p_di.pos_type.w)) >= -1 && p_di.stats.y > 0.0f) {
                        int te_id = static_cast<int>(rintf(p_di.pos_type.w));
                        bool has_te_lt = (params.d_lights != nullptr && te_id >= 0 && static_cast<uint32_t>(te_id) < params.num_lights);
                        float td_m = has_te_lt ? params.d_lights[te_id].dir.w : 1.0f;
                        float ts_m = has_te_lt ? params.d_lights[te_id].right.w : 1.0f;
                        float3 tL, tC; float tD = 0.0f;
                        float ph_t = uc_optix::di_eval_target_pdf(p_di, surf, V, params.enable_diffuse, params.enable_specular, tL, tD, tC, td_m, ts_m);
                        if (ph_t > 0.0f && isfinite(ph_t)) {
                            w_t = ph_t * fminf(p_di.stats.y, di_w_cap) * m_hist;
                        }
                    }
                    uc_optix::di_update_reservoir(di_acc, p_di, w_t, m_hist, randf(rng));
                    z_di_base += m_hist;
                }

                // Temporal GI (disabled in interactive motion to prevent firefly lag/trailing; real prev_P Jacobian when stationary)
                uc_optix::ReSTIRGIReservoir p_gi = params.gi_res_in[p_idx];
                if (!is_inter && p_gi.state.z > 0.0f) {
                    float gm_hist = fminf(p_gi.state.z, uc_optix::RESTIR_GI_MAX_M);
                    float w_gt = 0.0f;
                    if (p_gi.x_s_valid.w > 0.5f && p_gi.state.x > 0.0f) {
                        float3 gL, gC; float gD = 0.0f;
                        float ph_gt = uc_optix::gi_eval_target_and_contrib(p_gi, surf, V, params.enable_diffuse, params.enable_specular, gL, gD, gC);
                        float jac = (gD > 5000.0f) ? 1.0f : uc_optix::gi_compute_jacobian(P, prev_P, f3(p_gi.x_s_valid), uc_optix::gi_get_n(p_gi), gi_jac_cap);
                        if (ph_gt > 0.0f && jac > 0.0f && isfinite(ph_gt * jac)) {
                            w_gt = ph_gt * jac * fminf(p_gi.state.x, gi_w_cap) * gm_hist;
                        }
                    }
                    uc_optix::gi_update_reservoir(gi_acc, p_gi, w_gt, gm_hist, randf(rng));
                    z_gi_base += gm_hist;
                }
            }
        }
    }

    // 2. Spatial Reuse (3 neighbors within radius 6 px, unbiased Z MIS visibility normalization)
    uint32_t sp_n_idx[3] = {0u, 0u, 0u};
    float sp_m_di[3] = {0.0f, 0.0f, 0.0f};
    float sp_m_gi[3] = {0.0f, 0.0f, 0.0f};
    int sp_cnt = 0;

    const int radius = 6;
    for (int k = 0; k < 3; ++k) {
        float ang = randf(rng) * 2.0f * kPI;
        float rad_k = (0.25f + 0.75f * randf(rng)) * static_cast<float>(radius);
        int nx = static_cast<int>(idx.x) + static_cast<int>(rintf(cosf(ang) * rad_k));
        int ny = static_cast<int>(idx.y) + static_cast<int>(rintf(sinf(ang) * rad_k));
        if (nx < 0 || ny < 0 || nx >= static_cast<int>(dim.x) || ny >= static_cast<int>(dim.y)) continue;
        uint32_t n_idx = static_cast<uint32_t>(ny) * dim.x + static_cast<uint32_t>(nx);
        if (n_idx == out_i) continue;

        const uc_optix::ReSTIRSurface n_surf = params.restir_surfaces[n_idx];
        if (uc_optix::surf_valid(n_surf) < 0.5f) continue;
        if (dot3(N, uc_optix::surf_N(n_surf)) < 0.90f) continue;
        if (fabsf(uc_optix::surf_rough(surf) - uc_optix::surf_rough(n_surf)) > 0.25f) continue;
        if (fabsf(uc_optix::surf_met(surf) - uc_optix::surf_met(n_surf)) > 0.25f) continue;
        float n_depth = params.normal_depth_out[n_idx].w;
        if (n_depth <= 0.0f || fabsf(hit_t - n_depth) / fmaxf(hit_t, 0.25f) > 0.08f) continue;

        sp_n_idx[sp_cnt] = n_idx;

        uc_optix::ReSTIRDIReservoir n_di = params.di_init[n_idx];
        if (n_di.stats.w > 0.0f) {
            float m_s = fminf(n_di.stats.w, 4.0f);
            float w_s = 0.0f;
            if (static_cast<int>(rintf(n_di.pos_type.w)) >= -1 && n_di.stats.y > 0.0f) {
                int se_id = static_cast<int>(rintf(n_di.pos_type.w));
                bool has_se_lt = (params.d_lights != nullptr && se_id >= 0 && static_cast<uint32_t>(se_id) < params.num_lights);
                float sd_m = has_se_lt ? params.d_lights[se_id].dir.w : 1.0f;
                float ss_m = has_se_lt ? params.d_lights[se_id].right.w : 1.0f;
                float3 sL, sC; float sD = 0.0f;
                float ph_s = uc_optix::di_eval_target_pdf(n_di, surf, V, params.enable_diffuse, params.enable_specular, sL, sD, sC, sd_m, ss_m);
                if (ph_s > 0.0f && isfinite(ph_s)) {
                    w_s = ph_s * fminf(n_di.stats.y, di_w_cap) * m_s;
                }
            }
            uc_optix::di_update_reservoir(di_acc, n_di, w_s, m_s, randf(rng));
            sp_m_di[sp_cnt] = m_s;
        }

        uc_optix::ReSTIRGIReservoir n_gi = params.gi_init[n_idx];
        if (n_gi.state.z > 0.0f) {
            float gm_s = fminf(n_gi.state.z, 2.0f);
            float w_gs = 0.0f;
            if (n_gi.x_s_valid.w > 0.5f && n_gi.state.x > 0.0f) {
                float3 gL, gC; float gD = 0.0f;
                float ph_gs = uc_optix::gi_eval_target_and_contrib(n_gi, surf, V, params.enable_diffuse, params.enable_specular, gL, gD, gC);
                float jac_s = (gD > 5000.0f) ? 1.0f : uc_optix::gi_compute_jacobian(P, uc_optix::surf_P(n_surf), f3(n_gi.x_s_valid), uc_optix::gi_get_n(n_gi), gi_jac_cap);
                if (ph_gs > 0.0f && jac_s > 0.0f && isfinite(ph_gs * jac_s)) {
                    w_gs = ph_gs * jac_s * fminf(n_gi.state.x, gi_w_cap) * gm_s;
                }
            }
            uc_optix::gi_update_reservoir(gi_acc, n_gi, w_gs, gm_s, randf(rng));
            sp_m_gi[sp_cnt] = gm_s;
        }
        sp_cnt++;
    }

    // 3. Finalize with Unbiased Spatial Visibility Z MIS + Trace Final Visibility Rays
    float eps_s = fmaxf(hit_t * 0.0005f, 0.002f);
    float3 total_rad = uc_optix::surf_em(surf);

    int di_e = static_cast<int>(rintf(di_acc.pos_type.w));
    bool has_di_lt = (params.d_lights != nullptr && di_e >= 0 && static_cast<uint32_t>(di_e) < params.num_lights);
    float di_dm = has_di_lt ? params.d_lights[di_e].dir.w : 1.0f;
    float di_sm = has_di_lt ? params.d_lights[di_e].right.w : 1.0f;
    float3 diL, diC; float diD = 0.0f;
    float di_ph = uc_optix::di_eval_target_pdf(di_acc, surf, V, params.enable_diffuse, params.enable_specular, diL, diD, diC, di_dm, di_sm);
    if (di_acc.stats.x > 0.0f && di_ph > 0.0f) {
        float3 sh_di = has_di_lt
            ? eval_optix_light_shadow(params.d_lights[di_e], P + geom_N * eps_s, diL, fmaxf(diD - 0.01f, 0.02f))
            : trace_shadow(P + geom_N * eps_s, diL, fmaxf(diD - 0.01f, 0.02f));
        if (max3(sh_di) > 0.002f) {
            float z_di = z_di_base;
            for (int k = 0; k < sp_cnt; ++k) {
                if (sp_m_di[k] <= 0.0f) continue;
                const uc_optix::ReSTIRSurface ns = params.restir_surfaces[sp_n_idx[k]];
                float3 nP = uc_optix::surf_P(ns);
                float3 ngN = uc_optix::surf_gN(ns);
                float3 nV = (params.is_ortho != 0) ? ortho_V : normalize3(f3(params.eye_pos) - nP);
                float3 nL, nC; float nD = 0.0f;
                if (uc_optix::di_eval_target_pdf(di_acc, ns, nV, params.enable_diffuse, params.enable_specular, nL, nD, nC, di_dm, di_sm) > 0.0f) {
                    float nd = params.normal_depth_out[sp_n_idx[k]].w;
                    float neps = fmaxf(nd * 0.0005f, 0.002f);
                    float3 nsh = has_di_lt
                        ? eval_optix_light_shadow(params.d_lights[di_e], nP + ngN * neps, nL, fmaxf(nD - 0.01f, 0.02f))
                        : trace_shadow(nP + ngN * neps, nL, fmaxf(nD - 0.01f, 0.02f));
                    if (max3(nsh) > 0.002f) z_di += sp_m_di[k];
                }
            }
            di_acc.stats.w = z_di;
            uc_optix::di_finalize_reservoir(di_acc, di_ph, di_w_cap);
            total_rad += uc_optix::safe_vec3_di(diC * di_acc.stats.y * sh_di);
        } else {
            di_acc.stats.x = 0.0f;
            di_acc.stats.y = 0.0f;
            di_acc.stats.z = 0.0f;
        }
    } else {
        di_acc.stats.x = 0.0f;
        di_acc.stats.y = 0.0f;
        di_acc.stats.z = 0.0f;
    }
    di_acc.stats.w = fminf(di_acc.stats.w, di_m_cap);
    params.di_res_out[out_i] = di_acc;

    float3 giL, giC; float giD = 0.0f;
    float gi_ph = uc_optix::gi_eval_target_and_contrib(gi_acc, surf, V, params.enable_diffuse, params.enable_specular, giL, giD, giC);
    if (uc_optix::gi_get_wsum(gi_acc) > 0.0f && gi_ph > 0.0f) {
        float max_gd = (giD > 5000.0f) ? 1e6f : fmaxf(giD - eps_s * 2.0f, 0.02f);
        float3 sh_gi = trace_shadow(P + geom_N * eps_s, giL, max_gd);
        if (max3(sh_gi) > 0.002f) {
            float z_gi = z_gi_base;
            float3 gi_n_s = uc_optix::gi_get_n(gi_acc);
            for (int k = 0; k < sp_cnt; ++k) {
                if (sp_m_gi[k] <= 0.0f) continue;
                const uc_optix::ReSTIRSurface ns = params.restir_surfaces[sp_n_idx[k]];
                float3 nP = uc_optix::surf_P(ns);
                float3 ngN = uc_optix::surf_gN(ns);
                float3 nsN = uc_optix::surf_N(ns);
                float3 nV = (params.is_ortho != 0) ? ortho_V : normalize3(f3(params.eye_pos) - nP);
                float3 nL, nC; float nD = 0.0f;
                if (uc_optix::gi_eval_target_and_contrib(gi_acc, ns, nV, params.enable_diffuse, params.enable_specular, nL, nD, nC) > 0.0f) {
                    if (dot3(ngN, nL) > 0.001f && dot3(nsN, nL) > 0.001f) {
                        float jac_k = (nD > 5000.0f) ? 1.0f : uc_optix::gi_compute_jacobian(P, nP, f3(gi_acc.x_s_valid), gi_n_s, gi_jac_cap);
                        if (jac_k > 0.0f) {
                            float nd = params.normal_depth_out[sp_n_idx[k]].w;
                            float neps = fmaxf(nd * 0.0005f, 0.002f);
                            float max_ngd = (nD > 5000.0f) ? 1e6f : fmaxf(nD - neps * 2.0f, 0.02f);
                            float3 nsh = trace_shadow(nP + ngN * neps, nL, max_ngd);
                            if (max3(nsh) > 0.002f) z_gi += sp_m_gi[k];
                        }
                    }
                }
            }
            gi_acc.state.z = z_gi;
            uc_optix::gi_finalize_reservoir(gi_acc, gi_ph, gi_w_cap);
            total_rad += uc_optix::safe_vec3_di(giC * gi_acc.state.x * sh_gi);
        } else {
            uc_optix::gi_set_wsum(gi_acc, 0.0f);
            gi_acc.state.x = 0.0f;
            gi_acc.state.y = 0.0f;
        }
    } else {
        uc_optix::gi_set_wsum(gi_acc, 0.0f);
        gi_acc.state.x = 0.0f;
        gi_acc.state.y = 0.0f;
    }
    gi_acc.state.z = fminf(gi_acc.state.z, uc_optix::RESTIR_GI_MAX_M);
    params.gi_res_out[out_i] = gi_acc;

    if (params.firefly_clamp > 0.1f) {
        float lum = uc_optix::di_lum(total_rad);
        float lim = is_inter
            ? fminf(fmaxf(params.firefly_clamp * 1.5f, 4.0f), 12.0f)
            : fmaxf(params.firefly_clamp * 2.5f, 16.0f);
        if (lum > lim && isfinite(lum)) total_rad *= lim / lum;
    }
    total_rad = uc_optix::safe_vec3_di(total_rad);

    // Demodulated irradiance for 5.3 CUDA SVGF (protect against dark albedos and cap extreme demod spikes)
    if (params.demod_out) {
        float3 alb_eff = make_float3(fmaxf(f3(params.albedo_out[out_i]).x, 0.03f), fmaxf(f3(params.albedo_out[out_i]).y, 0.03f), fmaxf(f3(params.albedo_out[out_i]).z, 0.03f));
        float3 demod = make_float3(total_rad.x / alb_eff.x, total_rad.y / alb_eff.y, total_rad.z / alb_eff.z);
        demod = uc_optix::safe_vec3_di(demod);
        float demod_l = uc_optix::di_lum(demod);
        float max_dem_l = is_inter ? 32.0f : 96.0f;
        if (demod_l > max_dem_l && isfinite(demod_l)) {
            demod *= max_dem_l / demod_l;
        }
        params.demod_out[out_i] = uc_optix::pack_h4(demod.x, demod.y, demod.z, 1.0f);
    }

    write_pixel_progressive(out_i, params.restir_accum_count, 1u, prev_data, prev_a, total_rad, 1.0f, N, hit_t, f3(params.albedo_out[out_i]), 1.0f);
}
