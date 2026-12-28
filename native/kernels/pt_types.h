#pragma once

#include <stdint.h>
#include <vector_types.h>
#include "mdl_tex_types.h"

#ifndef __CUDACC__
#include <stddef.h>
#else
#include <cuda_fp16.h>
#endif

namespace uc_optix {

static constexpr uint32_t OPTIX_SBT_ALIGN = 16u;

enum RayType : uint32_t {
    RAY_TYPE_RADIANCE = 0u,
    RAY_TYPE_SHADOW   = 1u,
    RAY_TYPE_COUNT    = 2u,
};

struct __align__(16) ProtoGeomData {
    float4* v4;         // [num_tris * 3] xyz = pos, w = u
    float4* prev_v4;    // [num_tris * 3] previous-frame pos (nullptr for static meshes)
    float4* n4;         // [num_tris * 3] xyz = smooth normal, w = v
    float4* t4;         // [num_tris * 3] xyz = tangent, w = tangent sign
    float4* mats9;      // [14] MaterialX/OpenPBR 14-vec4 IR block
    const float2* uv1;  // [num_tris * 3] optional secondary UV channel (st1), nullptr if absent
    uint32_t num_tris;
    int32_t  mdl_mat_slot;  // -1 if standard IR PBR/Glass; >=0 index into params.mdl_materials[]
    int32_t  has_uv1;       // 1 if uv1 buffer is bound, else 0
    int32_t  pg_pad0;
};

struct __align__(16) InstXformData {
    float4 world_m3_cols[3];     // columns of upper 3x3 world matrix (for tangent)
    float4 norm_m3_rows[3];      // rows of inv(world_m3) (for normal)
    float4 prev_world_rows[3];   // rows of previous-frame 3x4 world transform
    float4 world_to_obj_rows[4]; // 4x4 row-major world->object transform for MDL state
    float4 obj_to_world_rows[4]; // 4x4 row-major object->world transform for MDL state
};

struct __align__(16) OptixLight {
    int32_t type;             // 0=distant, 1=point/sphere, 2=rect, 3=disk, 4=cyl, 5=spot
    int32_t is_dome_virtual;
    float intensity;
    float radius;             // Sphere/Disk/Cyl radius or Distant angular diameter (deg)

    float4 pos;               // xyz, w = cast_shadows (1.0 or 0.0)
    float4 dir;               // xyz, w = diffuse_mult
    float4 right;             // xyz, w = specular_mult
    float4 up;                // xyz, w = shaping:focus
    float4 color_size;        // rgb = color, w = size.x
    float4 spot_size;         // x = size.y, y = cone_angle_deg, z = cone_softness, w = rect_tex_slot (-1 if none)
    float4 shadow_focus;      // rgb = shadow:color, w = ies_row_slot (-1 if none)
    float4 focus_tint;        // rgb = shaping:focusTint, w = unused
};

// Minifazis 5.2: ReSTIR DI & GI Reservoir Structures
struct __align__(16) ReSTIRDIReservoir {
    float4 pos_type;   // xyz = sample world pos (or dir if distant/dome), w = encoded emitter index (-2=empty, -1=dome, >=0=lights[idx])
    float4 rad_dist;   // rgb = incident L_e * atten * intensity, w = distance to sample (1e6 if distant/dome)
    float4 stats;      // x = W_sum, y = W, z = p_hat, w = M (clamped sample count)
};

// Packed 48-byte ReSTIR GI Reservoir (exact float3 hit pos & float weights, oct16 normal, fp16 outgoing radiance)
struct __align__(16) ReSTIRGIReservoir {
    float4 x_s_valid;  // xyz = secondary hit pos, w = 1.0 if valid surface GI sample else 0.0
    float4 state;      // x = W, y = p_hat, z = M, w = sample_pdf
    uint4  n_rad_wsum; // x = oct_snorm16(n_s), y = half2(L_s.rg), z = half(L_s.b), w = __float_as_uint(W_sum)
};

// Packed 64-byte ReSTIR Surface G-buffer record (exact float3 world P, oct16 normals, fp16 BRDF/emission terms)
struct __align__(16) ReSTIRSurface {
    float3 P;
    uint16_t rough_h;
    uint16_t met_h;
    uint32_t oct_n;
    uint32_t oct_gn;
    uint16_t spec_prob_h;
    uint16_t valid_h;
    uint16_t diff_w_h;
    uint16_t coat_w_h;
    uint16_t base_r_h;
    uint16_t base_g_h;
    uint16_t base_b_h;
    uint16_t coat_r_h;
    uint16_t f0_r_h;
    uint16_t f0_g_h;
    uint16_t f0_b_h;
    uint16_t coat_ior_h;
    uint16_t em_r_h;
    uint16_t em_g_h;
    uint16_t em_b_h;
    uint16_t _pad0_h;
    uint16_t coat_rcol_h;
    uint16_t coat_gcol_h;
    uint16_t coat_bcol_h;
    uint16_t _pad1_h;
};

static_assert(sizeof(ReSTIRGIReservoir) == 48u, "ReSTIRGIReservoir must be 48 bytes");
static_assert(sizeof(ReSTIRSurface) == 64u, "ReSTIRSurface must be 64 bytes");

#ifdef __CUDACC__
__forceinline__ __device__ float clamp_half_f(float v) {
    if (!isfinite(v)) return 0.0f;
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__forceinline__ __device__ uint16_t f2h_u16(float v) {
    return __half_as_ushort(__float2half_rn(clamp_half_f(v)));
}

__forceinline__ __device__ float h2f_u16(uint16_t h) {
    float v = __half2float(__ushort_as_half(h));
    return isfinite(v) ? v : 0.0f;
}

__forceinline__ __device__ ushort4 pack_h4(float x, float y, float z, float w) {
    return make_ushort4(f2h_u16(x), f2h_u16(y), f2h_u16(z), f2h_u16(w));
}

__forceinline__ __device__ ushort4 pack_h4(const float4& v) {
    return pack_h4(v.x, v.y, v.z, v.w);
}

__forceinline__ __device__ float4 unpack_h4(const ushort4& h) {
    return make_float4(h2f_u16(h.x), h2f_u16(h.y), h2f_u16(h.z), h2f_u16(h.w));
}

__forceinline__ __device__ uint32_t pack_oct_snorm16(float3 n) {
    float l2 = n.x * n.x + n.y * n.y + n.z * n.z;
    if (!isfinite(l2) || l2 <= 1e-16f) {
        n = make_float3(0.0f, 1.0f, 0.0f);
    } else {
        float inv = rsqrtf(l2);
        n = make_float3(n.x * inv, n.y * inv, n.z * inv);
    }
    float inv_l1 = 1.0f / fmaxf(fabsf(n.x) + fabsf(n.y) + fabsf(n.z), 1e-6f);
    float ox = n.x * inv_l1;
    float oy = n.y * inv_l1;
    if (n.z < 0.0f) {
        float nx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = nx;
        oy = ny;
    }
    int32_t ix = max(-32767, min(32767, __float2int_rn(fminf(fmaxf(ox, -1.0f), 1.0f) * 32767.0f)));
    int32_t iy = max(-32767, min(32767, __float2int_rn(fminf(fmaxf(oy, -1.0f), 1.0f) * 32767.0f)));
    return (static_cast<uint32_t>(static_cast<uint16_t>(ix)) & 0xFFFFu)
         | ((static_cast<uint32_t>(static_cast<uint16_t>(iy)) & 0xFFFFu) << 16u);
}

__forceinline__ __device__ float3 unpack_oct_snorm16(uint32_t packed) {
    int16_t ix = static_cast<int16_t>(packed & 0xFFFFu);
    int16_t iy = static_cast<int16_t>((packed >> 16u) & 0xFFFFu);
    float ox = static_cast<float>(ix) * (1.0f / 32767.0f);
    float oy = static_cast<float>(iy) * (1.0f / 32767.0f);
    float nz = 1.0f - fabsf(ox) - fabsf(oy);
    if (nz < 0.0f) {
        float nx = ox;
        float ny = oy;
        ox = (1.0f - fabsf(ny)) * ((nx >= 0.0f) ? 1.0f : -1.0f);
        oy = (1.0f - fabsf(nx)) * ((ny >= 0.0f) ? 1.0f : -1.0f);
    }
    float3 n = make_float3(ox, oy, nz);
    float l2 = n.x * n.x + n.y * n.y + n.z * n.z;
    if (l2 <= 1e-16f) return make_float3(0.0f, 1.0f, 0.0f);
    float inv = rsqrtf(l2);
    return make_float3(n.x * inv, n.y * inv, n.z * inv);
}

__forceinline__ __device__ ReSTIRSurface make_restir_surface(
    const float3& P, const float3& N, const float3& gN,
    float rough, float met, float spec_prob, float diff_w, float valid,
    const float3& base_col, const float3& F0, const float3& em,
    const float3& coat_col, float coat_w, float coat_r, float coat_ior
) {
    ReSTIRSurface s;
    s.P = P;
    s.rough_h = f2h_u16(rough);
    s.met_h = f2h_u16(met);
    s.oct_n = pack_oct_snorm16(N);
    s.oct_gn = pack_oct_snorm16(gN);
    s.spec_prob_h = f2h_u16(spec_prob);
    s.valid_h = f2h_u16(valid);
    s.diff_w_h = f2h_u16(diff_w);
    s.coat_w_h = f2h_u16(coat_w);
    s.base_r_h = f2h_u16(base_col.x);
    s.base_g_h = f2h_u16(base_col.y);
    s.base_b_h = f2h_u16(base_col.z);
    s.coat_r_h = f2h_u16(coat_r);
    s.f0_r_h = f2h_u16(F0.x);
    s.f0_g_h = f2h_u16(F0.y);
    s.f0_b_h = f2h_u16(F0.z);
    s.coat_ior_h = f2h_u16(coat_ior);
    s.em_r_h = f2h_u16(em.x);
    s.em_g_h = f2h_u16(em.y);
    s.em_b_h = f2h_u16(em.z);
    s._pad0_h = 0u;
    s.coat_rcol_h = f2h_u16(coat_col.x);
    s.coat_gcol_h = f2h_u16(coat_col.y);
    s.coat_bcol_h = f2h_u16(coat_col.z);
    s._pad1_h = 0u;
    return s;
}

__forceinline__ __device__ float3 surf_P(const ReSTIRSurface& s) { return s.P; }
__forceinline__ __device__ float3 surf_N(const ReSTIRSurface& s) { return unpack_oct_snorm16(s.oct_n); }
__forceinline__ __device__ float3 surf_gN(const ReSTIRSurface& s) { return unpack_oct_snorm16(s.oct_gn); }
__forceinline__ __device__ float surf_rough(const ReSTIRSurface& s) { return h2f_u16(s.rough_h); }
__forceinline__ __device__ float surf_met(const ReSTIRSurface& s) { return h2f_u16(s.met_h); }
__forceinline__ __device__ float surf_spec_prob(const ReSTIRSurface& s) { return h2f_u16(s.spec_prob_h); }
__forceinline__ __device__ float surf_valid(const ReSTIRSurface& s) { return h2f_u16(s.valid_h); }
__forceinline__ __device__ float surf_diff_w(const ReSTIRSurface& s) { return h2f_u16(s.diff_w_h); }
__forceinline__ __device__ float surf_coat_w(const ReSTIRSurface& s) { return h2f_u16(s.coat_w_h); }
__forceinline__ __device__ float surf_coat_r(const ReSTIRSurface& s) { return h2f_u16(s.coat_r_h); }
__forceinline__ __device__ float surf_coat_ior(const ReSTIRSurface& s) { return h2f_u16(s.coat_ior_h); }
__forceinline__ __device__ float3 surf_base_col(const ReSTIRSurface& s) {
    return make_float3(h2f_u16(s.base_r_h), h2f_u16(s.base_g_h), h2f_u16(s.base_b_h));
}
__forceinline__ __device__ float3 surf_F0(const ReSTIRSurface& s) {
    return make_float3(h2f_u16(s.f0_r_h), h2f_u16(s.f0_g_h), h2f_u16(s.f0_b_h));
}
__forceinline__ __device__ float3 surf_em(const ReSTIRSurface& s) {
    return make_float3(h2f_u16(s.em_r_h), h2f_u16(s.em_g_h), h2f_u16(s.em_b_h));
}
__forceinline__ __device__ float3 surf_coat_col(const ReSTIRSurface& s) {
    return make_float3(h2f_u16(s.coat_rcol_h), h2f_u16(s.coat_gcol_h), h2f_u16(s.coat_bcol_h));
}

__forceinline__ __device__ void gi_set_n_rad(ReSTIRGIReservoir& r, const float3& n_s, const float3& L_s) {
    r.n_rad_wsum.x = pack_oct_snorm16(n_s);
    r.n_rad_wsum.y = static_cast<uint32_t>(f2h_u16(L_s.x))
                   | (static_cast<uint32_t>(f2h_u16(L_s.y)) << 16u);
    r.n_rad_wsum.z = static_cast<uint32_t>(f2h_u16(L_s.z));
}

__forceinline__ __device__ float3 gi_get_n(const ReSTIRGIReservoir& r) {
    return unpack_oct_snorm16(r.n_rad_wsum.x);
}

__forceinline__ __device__ float3 gi_get_rad(const ReSTIRGIReservoir& r) {
    uint16_t hx = static_cast<uint16_t>(r.n_rad_wsum.y & 0xFFFFu);
    uint16_t hy = static_cast<uint16_t>((r.n_rad_wsum.y >> 16u) & 0xFFFFu);
    uint16_t hz = static_cast<uint16_t>(r.n_rad_wsum.z & 0xFFFFu);
    return make_float3(h2f_u16(hx), h2f_u16(hy), h2f_u16(hz));
}

__forceinline__ __device__ float gi_get_wsum(const ReSTIRGIReservoir& r) {
    float v = __uint_as_float(r.n_rad_wsum.w);
    return isfinite(v) ? v : 0.0f;
}

__forceinline__ __device__ void gi_set_wsum(ReSTIRGIReservoir& r, float wsum) {
    r.n_rad_wsum.w = __float_as_uint(wsum);
}

__forceinline__ __device__ float gi_add_wsum(ReSTIRGIReservoir& r, float weight) {
    float next = gi_get_wsum(r) + weight;
    r.n_rad_wsum.w = __float_as_uint(next);
    return next;
}
#endif

struct __align__(16) OptixLaunchParams {
    float4* color_out;
    float4* albedo_out;
    float4* normal_depth_out;

    uint32_t width;
    uint32_t height;
    uint32_t sample_index;
    uint32_t max_bounces;

    float4 eye_pos;       // xyz = camera world origin, w = time_code
    float4 inv_view[4];   // 4x4 row-major inverse view matrix rows
    float4 inv_proj[4];   // 4x4 row-major inverse projection matrix rows

    uint64_t traversable; // OptixTraversableHandle for IAS/GAS
    float4 sky_color;     // rgb = dome_color, w = dome_intensity

    // Extended PBR / Path Tracer state (Minifazis 4.2)
    uint32_t spf;
    uint32_t adaptive_sampling;
    uint32_t adaptive_min_samples;
    float adaptive_threshold;

    float firefly_clamp;
    float frame_seed;
    uint32_t interactive_mode;
    uint32_t lighting_mode;   // 0=headlight, 1=scene lights, 2=unlit

    int32_t has_dome_light;
    int32_t has_dome_map;
    int32_t has_dome_cdf;
    int32_t dome_colorspace;  // 0=sRGB, 1=linear, 2=ACEScg, 3=ACES2065-1

    int32_t show_dome_bg;
    int32_t enable_shadows;
    int32_t enable_diffuse;
    int32_t enable_specular;

    float4 bg_color;          // rgb = fallback background
    float4 dome_rot_rows[3];  // rows of 3x3 dome rotation matrix

    cudaTextureObject_t diff_tex_array;
    cudaTextureObject_t norm_tex_array;
    cudaTextureObject_t rough_tex_array;
    cudaTextureObject_t opacity_tex_array;
    cudaTextureObject_t dome_map_tex;
    cudaTextureObject_t dome_cdf_tex;

    int32_t has_diff_array;
    int32_t has_norm_array;
    int32_t has_rough_array;
    int32_t has_opacity_array;

    const ProtoGeomData* proto_geoms;
    const InstXformData* inst_xforms;
    const OptixLight* d_lights;
    const float* d_light_cdf;
    uint32_t num_lights;
    uint32_t light_cdf_valid;
    uint32_t* active_pixels_out;

    // Minifazis 5.1: Motion Vectors & Temporal Disocclusion Buffers
    ushort4* motion_out;             // fp16x4: xy = prev_uv - cur_uv, z = cur_hit_t, w = reproj_valid (0/1)
    uint2* prev_normal_depth_out;    // packed: x = oct_snorm16(prev_N), y = __float_as_uint(prev_depth)
    float4 prev_view_proj[4];        // previous frame row-vector View * Proj matrix rows
    float4 prev_eye_pos;             // xyz = prev camera pos, w = has_prev_frame (0/1)

    // Minifazis 5.2: ReSTIR DI + ReSTIR GI Buffers & Controls
    uint32_t enable_restir;
    uint32_t restir_frame_index;
    int32_t dome_format;      // 0=latlong, 1=mirroredBall, 2=angular
    uint32_t ies_count;       // number of rows in ies_lut_tex
    const ReSTIRDIReservoir* di_res_in;
    ReSTIRDIReservoir* di_init;
    ReSTIRDIReservoir* di_res_out;
    const ReSTIRGIReservoir* gi_res_in;
    ReSTIRGIReservoir* gi_init;
    ReSTIRGIReservoir* gi_res_out;
    ReSTIRSurface* restir_surfaces;
    ushort4* demod_out;              // fp16x4 demodulated total irradiance (for 5.3 CUDA SVGF)
    ushort4* spec_albedo_out;        // fp16x4: rgb = specular F_V / albedo, w = roughness (for 5.3 SVGF / DLSS-RR)

    // Stage physical scale (meters per scene unit, e.g. 0.01 for cm)
    float meters_per_unit;
    uint32_t tile_norm_offset;
    uint32_t tile_rough_offset;
    uint32_t tile_opacity_offset;

    // MDL-2B: Per-tile native CUDA texture objects (mixed 1K/2K/4K, R8/RGBA8/BCn) & UDIM LUT
    const cudaTextureObject_t* tile_texs;
    const int32_t* udim_lut;
    uint32_t num_tile_texs;
    uint32_t udim_lut_size;
    const uint8_t* tile_is_bc5;
    uint32_t norm_array_is_bc5;
    uint32_t restir_accum_count;

    // MDL-4B: compiled MDL CUDA PTX materials & texture runtime handler
    const UcMdlMaterialRecord* mdl_materials;
    uint32_t num_mdl_materials;
    int32_t is_ortho;
    const UcMdlTexHandler* mdl_tex_handler;

    // UsdLux Minifazis 1: RectLight texture array + IES 1D profile LUT
    cudaTextureObject_t rect_tex_array;
    cudaTextureObject_t ies_lut_tex;
    int32_t has_rect_tex_array;
    int32_t has_ies_lut;

    // Package 5A: Viewport Show menu parity flags
    uint32_t show_textures;
    uint32_t show_meshes;

    // Package 5B: Previous camera inverse transforms for temporal GI Jacobian reconstruction
    float4 prev_inv_view[4];
    float4 prev_inv_proj[4];
};

struct alignas(OPTIX_SBT_ALIGN) RayGenSbtData {
    uint32_t pad[4];
};

struct alignas(OPTIX_SBT_ALIGN) MissSbtData {
    float4 bg_color;
};

struct alignas(OPTIX_SBT_ALIGN) HitGroupSbtData {
    uint32_t material_id;  // prototype index in params.proto_geoms[]
    uint32_t pad[3];
};

struct alignas(OPTIX_SBT_ALIGN) MdlCallableSbtData {
    uint32_t pad[4];
};

}  // namespace uc_optix
