#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <mi/neuraylib/target_code_types.h>
#include "mdl_tex_types.h"

using namespace mi::neuraylib;

namespace {

constexpr float UC_PI = 3.14159265358979323846f;
constexpr float UC_TWO_PI = 6.28318530717958647692f;
constexpr float UC_ONE_OVER_PI = 0.31830988618379067154f;
constexpr float UC_TWO_OVER_PI = 0.63661977236758134308f;
constexpr float UC_HALF_OVER_PI = 0.15915494309189533577f;

__device__ __forceinline__ float srgb_to_lin_scalar(float c) {
    if (c <= 0.04045f) return c / 12.92f;
    return powf(fmaxf((c + 0.055f) / 1.055f, 0.0f), 2.4f);
}

__device__ __forceinline__ const uc_optix::UcMdlTexHandler* as_uc_handler(
    Texture_handler_base const* self_base
) {
    return reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
}

__device__ __forceinline__ float wrap_coord(
    float c,
    Tex_wrap_mode mode,
    bool& out_clipped
) {
    switch (mode) {
        case TEX_WRAP_CLAMP:
            return fminf(fmaxf(c, 0.0f), 1.0f);
        case TEX_WRAP_REPEAT:
            return c - floorf(c);
        case TEX_WRAP_MIRRORED_REPEAT: {
            float fl = floorf(c);
            float f = c - fl;
            int ifl = static_cast<int>(fl);
            return (ifl & 1) ? (1.0f - f) : f;
        }
        case TEX_WRAP_CLIP:
            if (c < 0.0f || c > 1.0f) {
                out_clipped = true;
                return 0.0f;
            }
            return c;
        default:
            return c - floorf(c);
    }
}

__device__ __forceinline__ bool resolve_2d_tex_and_uv(
    const uc_optix::UcMdlTexHandler* h,
    tct_uint texture_idx,
    float u_in,
    float v_in,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    cudaTextureObject_t& out_obj,
    float& out_u,
    float& out_v
) {
    out_obj = 0;
    out_u = 0.0f;
    out_v = 0.0f;
    if (!h || h->disable_textures != 0u || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        return false;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];

    if (e.udim_lut_offset >= 0 && h->udim_lut && h->tile_texs) {
        float fu = floorf(u_in);
        float fv = floorf(v_in);
        int iu = static_cast<int>(fu);
        int iv = static_cast<int>(fv);
        if (iu < 0 || iu >= 10 || iv < 0 || iv >= 10) {
            return false;
        }
        uint32_t lidx = static_cast<uint32_t>(e.udim_lut_offset + iv * 10 + iu);
        if (lidx >= h->udim_lut_size) {
            return false;
        }
        int32_t slot = h->udim_lut[lidx];
        if (slot < 0 || static_cast<uint32_t>(slot) >= h->num_tile_texs) {
            return false;
        }
        out_obj = static_cast<cudaTextureObject_t>(h->tile_texs[slot]);
        if (!out_obj) {
            return false;
        }
        out_u = u_in - fu;
        out_v = v_in - fv;
        if (crop_u) out_u = crop_u[0] + out_u * (crop_u[1] - crop_u[0]);
        if (crop_v) out_v = crop_v[0] + out_v * (crop_v[1] - crop_v[0]);
        return true;
    }

    if (!e.cuda_tex_obj) {
        return false;
    }
    bool clipped = false;
    float u = wrap_coord(u_in, wrap_u, clipped);
    float v = wrap_coord(v_in, wrap_v, clipped);
    if (clipped) {
        return false;
    }
    if (crop_u) u = crop_u[0] + u * (crop_u[1] - crop_u[0]);
    if (crop_v) v = crop_v[0] + v * (crop_v[1] - crop_v[0]);
    out_obj = static_cast<cudaTextureObject_t>(e.cuda_tex_obj);
    out_u = u;
    out_v = v;
    return true;
}

__device__ __forceinline__ bool resolve_3d_tex_and_uvw(
    const uc_optix::UcMdlTexHandler* h,
    tct_uint texture_idx,
    tct_float const coord[3],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    Tex_wrap_mode wrap_w,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float const crop_w[2],
    cudaTextureObject_t& out_obj,
    float& out_u,
    float& out_v,
    float& out_w
) {
    out_obj = 0;
    out_u = 0.0f;
    out_v = 0.0f;
    out_w = 0.0f;
    if (!h || h->disable_textures != 0u || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        return false;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    if (!e.cuda_tex_obj) {
        return false;
    }
    bool clipped = false;
    float u = wrap_coord(coord[0], wrap_u, clipped);
    float v = wrap_coord(coord[1], wrap_v, clipped);
    float w = wrap_coord(coord[2], wrap_w, clipped);
    if (clipped) {
        return false;
    }
    if (crop_u) u = crop_u[0] + u * (crop_u[1] - crop_u[0]);
    if (crop_v) v = crop_v[0] + v * (crop_v[1] - crop_v[0]);
    if (crop_w) w = crop_w[0] + w * (crop_w[1] - crop_w[0]);
    out_obj = static_cast<cudaTextureObject_t>(e.cuda_tex_obj);
    out_u = u;
    out_v = v;
    out_w = w;
    return true;
}

}  // namespace

extern "C" {

__device__ void tex_lookup_float4_2d(
    tct_float result[4],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[2],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    cudaTextureObject_t obj = 0;
    float u = 0.0f, v = 0.0f;
    if (!resolve_2d_tex_and_uv(h, texture_idx, coord[0], coord[1], wrap_u, wrap_v, crop_u, crop_v, obj, u, v)) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    float4 c = tex2D<float4>(obj, u, v);
    if (h->mdl_textures && texture_idx < h->num_mdl_textures) {
        const uc_optix::UcMdlTextureEntry& te = h->mdl_textures[texture_idx];
        if (te.is_bc5 != 0) {
            float nx = c.x * 2.0f - 1.0f;
            float ny = c.y * 2.0f - 1.0f;
            float nz = sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny));
            result[0] = c.x;
            result[1] = c.y;
            result[2] = 0.5f + 0.5f * nz;
            result[3] = 1.0f;
            return;
        }
        if (te.udim_lut_offset >= 0 && te.is_linear == 0) {
            c.x = srgb_to_lin_scalar(fmaxf(c.x, 0.0f));
            c.y = srgb_to_lin_scalar(fmaxf(c.y, 0.0f));
            c.z = srgb_to_lin_scalar(fmaxf(c.z, 0.0f));
        }
    }
    result[0] = c.x; result[1] = c.y; result[2] = c.z; result[3] = c.w;
}

__device__ void tex_lookup_deriv_float4_2d(
    tct_float result[4],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_deriv_float2 const* coord,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float c[2] = { coord ? coord->val.x : 0.0f, coord ? coord->val.y : 0.0f };
    tex_lookup_float4_2d(result, self_base, texture_idx, c, wrap_u, wrap_v, crop_u, crop_v, frame);
}

__device__ void tex_lookup_float3_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[2],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_lookup_deriv_float3_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_deriv_float2 const* coord,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_deriv_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_texel_float4_2d(
    tct_float result[4],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[2],
    tct_int const uv_tile[2],
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    if (!h || h->disable_textures != 0u || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    cudaTextureObject_t obj = static_cast<cudaTextureObject_t>(e.cuda_tex_obj);
    int w = e.width;
    int ht = e.height;
    if (e.udim_lut_offset >= 0 && h->udim_lut && h->tile_texs && uv_tile) {
        int iu = uv_tile[0], iv = uv_tile[1];
        if (iu >= 0 && iu < 10 && iv >= 0 && iv < 10) {
            uint32_t lidx = static_cast<uint32_t>(e.udim_lut_offset + iv * 10 + iu);
            if (lidx < h->udim_lut_size) {
                int32_t slot = h->udim_lut[lidx];
                if (slot >= 0 && static_cast<uint32_t>(slot) < h->num_tile_texs) {
                    obj = static_cast<cudaTextureObject_t>(h->tile_texs[slot]);
                    if (h->tile_dims) {
                        w = h->tile_dims[slot * 2];
                        ht = h->tile_dims[slot * 2 + 1];
                    }
                }
            }
        }
    }
    if (!obj || w <= 0 || ht <= 0) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    float u = (static_cast<float>(coord[0]) + 0.5f) / static_cast<float>(w);
    float v = (static_cast<float>(coord[1]) + 0.5f) / static_cast<float>(ht);
    float4 c = tex2D<float4>(obj, u, v);
    if (h->mdl_textures && texture_idx < h->num_mdl_textures) {
        const uc_optix::UcMdlTextureEntry& te = h->mdl_textures[texture_idx];
        if (te.is_bc5 != 0) {
            float nx = c.x * 2.0f - 1.0f;
            float ny = c.y * 2.0f - 1.0f;
            float nz = sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny));
            result[0] = c.x;
            result[1] = c.y;
            result[2] = 0.5f + 0.5f * nz;
            result[3] = 1.0f;
            return;
        }
        if (te.udim_lut_offset >= 0 && te.is_linear == 0) {
            c.x = srgb_to_lin_scalar(fmaxf(c.x, 0.0f));
            c.y = srgb_to_lin_scalar(fmaxf(c.y, 0.0f));
            c.z = srgb_to_lin_scalar(fmaxf(c.z, 0.0f));
        }
    }
    result[0] = c.x; result[1] = c.y; result[2] = c.z; result[3] = c.w;
}

__device__ void tex_lookup_float2_2d(
    tct_float result[2],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[2],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1];
}

__device__ void tex_lookup_deriv_float2_2d(
    tct_float result[2],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_deriv_float2 const* coord,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_deriv_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1];
}

__device__ tct_float tex_lookup_float_2d(
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[2],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    return r4[0];
}

__device__ tct_float tex_lookup_deriv_float_2d(
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_deriv_float2 const* coord,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_deriv_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    return r4[0];
}

__device__ void tex_lookup_color_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[2],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_lookup_deriv_color_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_deriv_float2 const* coord,
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_deriv_float4_2d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, crop_u, crop_v, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_texel_float3_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[2],
    tct_int const uv_tile[2],
    tct_float frame
) {
    float r4[4];
    tex_texel_float4_2d(r4, self_base, texture_idx, coord, uv_tile, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_texel_color_2d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[2],
    tct_int const uv_tile[2],
    tct_float frame
) {
    float r4[4];
    tex_texel_float4_2d(r4, self_base, texture_idx, coord, uv_tile, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ void tex_texel_float2_2d(
    tct_float result[2],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[2],
    tct_int const uv_tile[2],
    tct_float frame
) {
    float r4[4];
    tex_texel_float4_2d(r4, self_base, texture_idx, coord, uv_tile, frame);
    result[0] = r4[0]; result[1] = r4[1];
}

__device__ tct_float tex_texel_float_2d(
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[2],
    tct_int const uv_tile[2],
    tct_float frame
) {
    float r4[4];
    tex_texel_float4_2d(r4, self_base, texture_idx, coord, uv_tile, frame);
    return r4[0];
}

__device__ void tex_lookup_float4_3d(
    tct_float result[4],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[3],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    Tex_wrap_mode wrap_w,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float const crop_w[2],
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    cudaTextureObject_t obj = 0;
    float u = 0.0f, v = 0.0f, w = 0.0f;
    if (!resolve_3d_tex_and_uvw(h, texture_idx, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, obj, u, v, w)) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    float4 c = tex3D<float4>(obj, u, v, w);
    result[0] = c.x; result[1] = c.y; result[2] = c.z; result[3] = c.w;
}

__device__ void tex_lookup_float3_3d(
    tct_float result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[3],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    Tex_wrap_mode wrap_w,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float const crop_w[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_3d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame);
    result[0] = r4[0]; result[1] = r4[1]; result[2] = r4[2];
}

__device__ tct_float tex_lookup_float_3d(
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float const coord[3],
    Tex_wrap_mode wrap_u,
    Tex_wrap_mode wrap_v,
    Tex_wrap_mode wrap_w,
    tct_float const crop_u[2],
    tct_float const crop_v[2],
    tct_float const crop_w[2],
    tct_float frame
) {
    float r4[4];
    tex_lookup_float4_3d(r4, self_base, texture_idx, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame);
    return r4[0];
}

__device__ void tex_texel_float4_3d(
    tct_float result[4],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const coord[3],
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    if (!h || h->disable_textures != 0u || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    cudaTextureObject_t obj = static_cast<cudaTextureObject_t>(e.cuda_tex_obj);
    if (!obj || e.width <= 0 || e.height <= 0 || e.depth <= 0) {
        result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
        return;
    }
    float u = (static_cast<float>(coord[0]) + 0.5f) / static_cast<float>(e.width);
    float v = (static_cast<float>(coord[1]) + 0.5f) / static_cast<float>(e.height);
    float w = (static_cast<float>(coord[2]) + 0.5f) / static_cast<float>(e.depth);
    float4 c = tex3D<float4>(obj, u, v, w);
    result[0] = c.x; result[1] = c.y; result[2] = c.z; result[3] = c.w;
}

__device__ void tex_lookup_float4_cube(
    tct_float result[4], Texture_handler_base const*, tct_uint, tct_float const[3]
) {
    result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f; result[3] = 0.0f;
}

__device__ void tex_lookup_float3_cube(
    tct_float result[3], Texture_handler_base const*, tct_uint, tct_float const[3]
) {
    result[0] = 0.0f; result[1] = 0.0f; result[2] = 0.0f;
}

__device__ void tex_resolution_2d(
    tct_int result[2],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_int const uv_tile[2],
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    if (!h || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        result[0] = 0; result[1] = 0;
        return;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    if (e.udim_lut_offset >= 0 && h->udim_lut && h->tile_dims && uv_tile) {
        int iu = uv_tile[0], iv = uv_tile[1];
        if (iu >= 0 && iu < 10 && iv >= 0 && iv < 10) {
            uint32_t lidx = static_cast<uint32_t>(e.udim_lut_offset + iv * 10 + iu);
            if (lidx < h->udim_lut_size) {
                int32_t slot = h->udim_lut[lidx];
                if (slot >= 0 && static_cast<uint32_t>(slot) < h->num_tile_texs) {
                    result[0] = h->tile_dims[slot * 2];
                    result[1] = h->tile_dims[slot * 2 + 1];
                    return;
                }
            }
        }
    }
    result[0] = e.width;
    result[1] = e.height;
}

__device__ void tex_resolution_3d(
    tct_int result[3],
    Texture_handler_base const* self_base,
    tct_uint texture_idx,
    tct_float /*frame*/
) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    if (!h || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) {
        result[0] = 0; result[1] = 0; result[2] = 0;
        return;
    }
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    result[0] = e.width; result[1] = e.height; result[2] = e.depth;
}

__device__ tct_bool tex_texture_isvalid(Texture_handler_base const* self_base, tct_uint texture_idx) {
    const auto* h = reinterpret_cast<const uc_optix::UcMdlTexHandler*>(self_base);
    if (!h || h->disable_textures != 0u || !h->mdl_textures || texture_idx == 0u || texture_idx >= h->num_mdl_textures) return false;
    const uc_optix::UcMdlTextureEntry& e = h->mdl_textures[texture_idx];
    return (e.cuda_tex_obj != 0ull) || (e.udim_lut_offset >= 0);
}

__device__ void tex_frame(tct_int result[2], Texture_handler_base const*, tct_uint) {
    result[0] = 0; result[1] = 0;
}

__device__ __forceinline__ uint32_t uc_sample_cdf(
    const float* cdf,
    uint32_t cdf_size,
    float xi
) {
    uint32_t li = 0u;
    uint32_t ri = cdf_size - 1u;
    uint32_t m = (li + ri) / 2u;
    while (ri > li) {
        if (xi < cdf[m]) {
            ri = m;
        } else {
            li = m + 1u;
        }
        m = (li + ri) / 2u;
    }
    return m;
}

__device__ __forceinline__ float3 uc_bsdf_compute_uvw(
    tct_float const theta_phi_in[2],
    tct_float const theta_phi_out[2]
) {
    float u = theta_phi_out[1] - theta_phi_in[1];
    if (u < 0.0f) u += UC_TWO_PI;
    if (u > UC_PI) u = UC_TWO_PI - u;
    u *= UC_ONE_OVER_PI;

    const float v = theta_phi_out[0] * UC_TWO_OVER_PI;
    const float w = theta_phi_in[0] * UC_TWO_OVER_PI;
    return make_float3(u, v, w);
}

__device__ __forceinline__ void uc_bsdf_measurement_albedo_part(
    float result[2],
    const uc_optix::UcMdlTexHandler* h,
    uint32_t bsdf_measurement_idx,
    tct_float const theta_phi[2],
    Mbsdf_part part
) {
    const uc_optix::UcMdlBsdfMeasurementEntry& bm = h->bsdf_measurements[bsdf_measurement_idx];
    const uint32_t p = static_cast<uint32_t>(part);
    if (p > 1u || bm.has_data[p] == 0u || !bm.albedo_data[p]) {
        return;
    }
    const uint32_t res_x = bm.res_theta[p];
    if (res_x < 1u) {
        return;
    }
    uint32_t idx_theta = static_cast<uint32_t>(theta_phi[0] * UC_TWO_OVER_PI * static_cast<float>(res_x));
    if (idx_theta >= res_x) {
        idx_theta = res_x - 1u;
    }
    const float* albedos = reinterpret_cast<const float*>(bm.albedo_data[p]);
    result[0] = albedos[idx_theta];
    result[1] = bm.max_albedo[p];
}

__device__ tct_float df_light_profile_power(Texture_handler_base const* self_base, tct_uint light_profile_idx) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return 0.0f;
    }
    const auto& lp = h->light_profiles[light_profile_idx];
    return lp.valid ? lp.total_power : 0.0f;
}

__device__ tct_float df_light_profile_maximum(Texture_handler_base const* self_base, tct_uint light_profile_idx) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return 0.0f;
    }
    const auto& lp = h->light_profiles[light_profile_idx];
    return lp.valid ? lp.candela_multiplier : 0.0f;
}

__device__ tct_bool df_light_profile_isvalid(Texture_handler_base const* self_base, tct_uint light_profile_idx) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return false;
    }
    return h->light_profiles[light_profile_idx].valid != 0u;
}

__device__ tct_float df_light_profile_evaluate(
    Texture_handler_base const* self_base,
    tct_uint light_profile_idx,
    tct_float const theta_phi[2]
) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return 0.0f;
    }
    const auto& lp = h->light_profiles[light_profile_idx];
    if (!lp.valid || !lp.eval_tex_obj) {
        return 0.0f;
    }

    float u = (theta_phi[0] - lp.theta_start) * lp.theta_inv_delta * lp.inv_res_theta;

    float phi = (theta_phi[1] > 0.0f) ? theta_phi[1] : (UC_TWO_PI + theta_phi[1]);
    phi = phi - lp.phi_start - floorf((phi - lp.phi_start) * UC_HALF_OVER_PI) * UC_TWO_PI;
    float v = phi * lp.phi_inv_delta * lp.inv_res_phi;

    u += 0.5f * lp.inv_res_theta;
    v += 0.5f * lp.inv_res_phi;

    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
        return 0.0f;
    }
    return tex2D<float>(static_cast<cudaTextureObject_t>(lp.eval_tex_obj), u, v) * lp.candela_multiplier;
}

__device__ void df_light_profile_sample(
    tct_float r[3],
    Texture_handler_base const* self_base,
    tct_uint light_profile_idx,
    tct_float const xi[3]
) {
    r[0] = -1.0f;
    r[1] = -1.0f;
    r[2] = 0.0f;

    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return;
    }
    const auto& lp = h->light_profiles[light_profile_idx];
    if (!lp.valid || !lp.cdf_data || lp.res_theta < 2u || lp.res_phi < 2u) {
        return;
    }

    float xi0 = xi[0];
    const float* cdf_data_theta = reinterpret_cast<const float*>(lp.cdf_data);
    const uint32_t idx_theta = uc_sample_cdf(cdf_data_theta, lp.res_theta - 1u, xi0);

    float prob_theta = cdf_data_theta[idx_theta];
    if (idx_theta > 0u) {
        const float tmp = cdf_data_theta[idx_theta - 1u];
        prob_theta -= tmp;
        xi0 -= tmp;
    }
    if (prob_theta <= 0.0f) {
        return;
    }
    xi0 = fminf(fmaxf(xi0 / prob_theta, 0.0f), 1.0f);

    float xi1 = xi[1];
    const float* cdf_data_phi = cdf_data_theta
        + (lp.res_theta - 1u)
        + (idx_theta * (lp.res_phi - 1u));
    const uint32_t idx_phi = uc_sample_cdf(cdf_data_phi, lp.res_phi - 1u, xi1);

    float prob_phi = cdf_data_phi[idx_phi];
    if (idx_phi > 0u) {
        const float tmp = cdf_data_phi[idx_phi - 1u];
        prob_phi -= tmp;
        xi1 -= tmp;
    }
    if (prob_phi <= 0.0f) {
        return;
    }
    xi1 = fminf(fmaxf(xi1 / prob_phi, 0.0f), 1.0f);

    const float cos_theta_0 = cosf(lp.theta_start + static_cast<float>(idx_theta) * lp.theta_delta);
    const float cos_theta_1 = cosf(lp.theta_start + static_cast<float>(idx_theta + 1u) * lp.theta_delta);
    const float dcos = cos_theta_0 - cos_theta_1;
    if (dcos <= 0.0f || lp.phi_delta <= 0.0f) {
        return;
    }

    const float cos_theta = fminf(fmaxf((1.0f - xi1) * cos_theta_0 + xi1 * cos_theta_1, -1.0f), 1.0f);
    r[0] = acosf(cos_theta);
    float phi_out = lp.phi_start + (static_cast<float>(idx_phi) + xi0) * lp.phi_delta;
    if (phi_out > UC_TWO_PI) phi_out -= UC_TWO_PI;
    if (phi_out > UC_PI) phi_out = -UC_TWO_PI + phi_out;
    r[1] = phi_out;
    r[2] = prob_theta * prob_phi / (lp.phi_delta * dcos);
}

__device__ tct_float df_light_profile_pdf(
    Texture_handler_base const* self_base,
    tct_uint light_profile_idx,
    tct_float const theta_phi[2]
) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->light_profiles || light_profile_idx == 0u || light_profile_idx >= h->num_light_profiles) {
        return 0.0f;
    }
    const auto& lp = h->light_profiles[light_profile_idx];
    if (!lp.valid || !lp.cdf_data || lp.res_theta < 2u || lp.res_phi < 2u) {
        return 0.0f;
    }

    const float theta = theta_phi[0] - lp.theta_start;
    const int idx_theta = static_cast<int>(theta * lp.theta_inv_delta);

    float phi = (theta_phi[1] > 0.0f) ? theta_phi[1] : (UC_TWO_PI + theta_phi[1]);
    phi = phi - lp.phi_start - floorf((phi - lp.phi_start) * UC_HALF_OVER_PI) * UC_TWO_PI;
    const int idx_phi = static_cast<int>(phi * lp.phi_inv_delta);

    if (idx_theta < 0 || idx_theta > static_cast<int>(lp.res_theta) - 2 ||
        idx_phi < 0 || idx_phi > static_cast<int>(lp.res_phi) - 2) {
        return 0.0f;
    }

    const float* cdf_data_theta = reinterpret_cast<const float*>(lp.cdf_data);
    float prob_theta = cdf_data_theta[idx_theta];
    if (idx_theta > 0) {
        prob_theta -= cdf_data_theta[idx_theta - 1];
    }

    const float* cdf_data_phi = cdf_data_theta
        + (lp.res_theta - 1u)
        + (static_cast<uint32_t>(idx_theta) * (lp.res_phi - 1u));
    float prob_phi = cdf_data_phi[idx_phi];
    if (idx_phi > 0) {
        prob_phi -= cdf_data_phi[idx_phi - 1];
    }

    const float cos_theta_0 = cosf(lp.theta_start + static_cast<float>(idx_theta) * lp.theta_delta);
    const float cos_theta_1 = cosf(lp.theta_start + static_cast<float>(idx_theta + 1) * lp.theta_delta);
    const float dcos = cos_theta_0 - cos_theta_1;
    if (dcos <= 0.0f || lp.phi_delta <= 0.0f) {
        return 0.0f;
    }
    return fmaxf(prob_theta, 0.0f) * fmaxf(prob_phi, 0.0f) / (lp.phi_delta * dcos);
}

__device__ tct_bool df_bsdf_measurement_isvalid(
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx
) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return false;
    }
    const auto& bm = h->bsdf_measurements[bsdf_measurement_idx];
    return (bm.has_data[0] != 0u || bm.has_data[1] != 0u);
}

__device__ void df_bsdf_measurement_resolution(
    tct_uint r[3],
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx,
    Mbsdf_part part
) {
    r[0] = 0u; r[1] = 0u; r[2] = 0u;
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return;
    }
    const auto& bm = h->bsdf_measurements[bsdf_measurement_idx];
    const uint32_t p = static_cast<uint32_t>(part);
    if (p > 1u || bm.has_data[p] == 0u) {
        return;
    }
    r[0] = bm.res_theta[p];
    r[1] = bm.res_phi[p];
    r[2] = bm.num_channels[p];
}

__device__ void df_bsdf_measurement_evaluate(
    tct_float r[3],
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx,
    tct_float const theta_phi_in[2],
    tct_float const theta_phi_out[2],
    Mbsdf_part part
) {
    r[0] = 0.0f; r[1] = 0.0f; r[2] = 0.0f;
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return;
    }
    const auto& bm = h->bsdf_measurements[bsdf_measurement_idx];
    const uint32_t p = static_cast<uint32_t>(part);
    if (p > 1u || bm.has_data[p] == 0u || !bm.eval_tex_obj[p]) {
        return;
    }

    const float3 uvw = uc_bsdf_compute_uvw(theta_phi_in, theta_phi_out);
    const cudaTextureObject_t tex = static_cast<cudaTextureObject_t>(bm.eval_tex_obj[p]);
    if (bm.num_channels[p] == 3u) {
        const float4 s = tex3D<float4>(tex, uvw.x, uvw.y, uvw.z);
        r[0] = s.x;
        r[1] = s.y;
        r[2] = s.z;
    } else {
        const float s = tex3D<float>(tex, uvw.x, uvw.y, uvw.z);
        r[0] = s;
        r[1] = s;
        r[2] = s;
    }
}

__device__ void df_bsdf_measurement_sample(
    tct_float r[3],
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx,
    tct_float const theta_phi_out[2],
    tct_float const xi[3],
    Mbsdf_part part
) {
    r[0] = -1.0f;
    r[1] = -1.0f;
    r[2] = 0.0f;

    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return;
    }
    const auto& bm = h->bsdf_measurements[bsdf_measurement_idx];
    const uint32_t p = static_cast<uint32_t>(part);
    if (p > 1u || bm.has_data[p] == 0u || !bm.sample_data[p]) {
        return;
    }

    const uint32_t res_x = bm.res_theta[p];
    const uint32_t res_y = bm.res_phi[p];
    if (res_x < 1u || res_y < 1u) {
        return;
    }

    const float* sample_data = reinterpret_cast<const float*>(bm.sample_data[p]);
    uint32_t idx_theta_out = static_cast<uint32_t>(theta_phi_out[0] * UC_TWO_OVER_PI * static_cast<float>(res_x));
    if (idx_theta_out >= res_x) {
        idx_theta_out = res_x - 1u;
    }

    float xi0 = xi[0];
    const float* cdf_theta = sample_data + idx_theta_out * res_x;
    const uint32_t idx_theta_in = uc_sample_cdf(cdf_theta, res_x, xi0);

    float prob_theta = cdf_theta[idx_theta_in];
    if (idx_theta_in > 0u) {
        const float tmp = cdf_theta[idx_theta_in - 1u];
        prob_theta -= tmp;
        xi0 -= tmp;
    }
    if (prob_theta <= 0.0f) {
        return;
    }
    xi0 = fminf(fmaxf(xi0 / prob_theta, 0.0f), 1.0f);

    float xi1 = xi[1];
    const float* cdf_phi = sample_data
        + (res_x * res_x)
        + (idx_theta_out * res_x + idx_theta_in) * res_y;

    const bool flip = (xi1 > 0.5f);
    if (flip) {
        xi1 = 1.0f - xi1;
    }
    xi1 *= 2.0f;

    const uint32_t idx_phi = uc_sample_cdf(cdf_phi, res_y, xi1);
    float prob_phi = cdf_phi[idx_phi];
    if (idx_phi > 0u) {
        const float tmp = cdf_phi[idx_phi - 1u];
        prob_phi -= tmp;
        xi1 -= tmp;
    }
    if (prob_phi <= 0.0f) {
        return;
    }
    xi1 = fminf(fmaxf(xi1 / prob_phi, 0.0f), 1.0f);

    const float s_theta = 0.5f * UC_PI * bm.inv_res_theta[p];
    const float s_phi = UC_PI * bm.inv_res_phi[p];
    const float cos_theta_0 = cosf(static_cast<float>(idx_theta_in) * s_theta);
    const float cos_theta_1 = cosf(static_cast<float>(idx_theta_in + 1u) * s_theta);
    const float dcos = cos_theta_0 - cos_theta_1;
    if (dcos <= 0.0f || s_phi <= 0.0f) {
        return;
    }

    const float cos_theta = fminf(fmaxf(cos_theta_0 * (1.0f - xi1) + cos_theta_1 * xi1, -1.0f), 1.0f);
    r[0] = acosf(cos_theta);
    float phi_out = (static_cast<float>(idx_phi) + xi0) * s_phi;
    if (flip) {
        phi_out = UC_TWO_PI - phi_out;
    }
    phi_out += (theta_phi_out[1] > 0.0f) ? theta_phi_out[1] : (UC_TWO_PI + theta_phi_out[1]);
    if (phi_out > UC_TWO_PI) phi_out -= UC_TWO_PI;
    if (phi_out > UC_PI) phi_out = -UC_TWO_PI + phi_out;
    r[1] = phi_out;
    r[2] = prob_theta * prob_phi * 0.5f / (s_phi * dcos);
}

__device__ tct_float df_bsdf_measurement_pdf(
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx,
    tct_float const theta_phi_in[2],
    tct_float const theta_phi_out[2],
    Mbsdf_part part
) {
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return 0.0f;
    }
    const auto& bm = h->bsdf_measurements[bsdf_measurement_idx];
    const uint32_t p = static_cast<uint32_t>(part);
    if (p > 1u || bm.has_data[p] == 0u || !bm.sample_data[p]) {
        return 0.0f;
    }

    const uint32_t res_x = bm.res_theta[p];
    const uint32_t res_y = bm.res_phi[p];
    if (res_x < 1u || res_y < 1u) {
        return 0.0f;
    }

    const float* sample_data = reinterpret_cast<const float*>(bm.sample_data[p]);
    const float3 uvw = uc_bsdf_compute_uvw(theta_phi_in, theta_phi_out);
    uint32_t idx_theta_in = static_cast<uint32_t>(uvw.z * static_cast<float>(res_x));
    uint32_t idx_theta_out = static_cast<uint32_t>(uvw.y * static_cast<float>(res_x));
    uint32_t idx_phi = static_cast<uint32_t>(uvw.x * static_cast<float>(res_y));
    if (idx_theta_in >= res_x) idx_theta_in = res_x - 1u;
    if (idx_theta_out >= res_x) idx_theta_out = res_x - 1u;
    if (idx_phi >= res_y) idx_phi = res_y - 1u;

    const float* cdf_theta = sample_data + idx_theta_out * res_x;
    float prob_theta = cdf_theta[idx_theta_in];
    if (idx_theta_in > 0u) {
        prob_theta -= cdf_theta[idx_theta_in - 1u];
    }

    const float* cdf_phi = sample_data
        + (res_x * res_x)
        + (idx_theta_out * res_x + idx_theta_in) * res_y;
    float prob_phi = cdf_phi[idx_phi];
    if (idx_phi > 0u) {
        prob_phi -= cdf_phi[idx_phi - 1u];
    }

    const float s_theta = 0.5f * UC_PI * bm.inv_res_theta[p];
    const float s_phi = UC_PI * bm.inv_res_phi[p];
    const float cos_theta_0 = cosf(static_cast<float>(idx_theta_in) * s_theta);
    const float cos_theta_1 = cosf(static_cast<float>(idx_theta_in + 1u) * s_theta);
    const float dcos = cos_theta_0 - cos_theta_1;
    if (dcos <= 0.0f || s_phi <= 0.0f) {
        return 0.0f;
    }
    return fmaxf(prob_theta, 0.0f) * fmaxf(prob_phi, 0.0f) * 0.5f / (s_phi * dcos);
}

__device__ void df_bsdf_measurement_albedos(
    tct_float r[4],
    Texture_handler_base const* self_base,
    tct_uint bsdf_measurement_idx,
    tct_float const theta_phi[2]
) {
    r[0] = 0.0f; r[1] = 0.0f; r[2] = 0.0f; r[3] = 0.0f;
    const auto* h = as_uc_handler(self_base);
    if (!h || !h->bsdf_measurements || bsdf_measurement_idx == 0u || bsdf_measurement_idx >= h->num_bsdf_measurements) {
        return;
    }
    uc_bsdf_measurement_albedo_part(&r[0], h, bsdf_measurement_idx, theta_phi, MBSDF_DATA_REFLECTION);
    uc_bsdf_measurement_albedo_part(&r[2], h, bsdf_measurement_idx, theta_phi, MBSDF_DATA_TRANSMISSION);
}

__device__ void adapt_normal(
    tct_float result[3], Texture_handler_base const*, Shading_state_material*, tct_float const normal[3]
) {
    result[0] = normal[0]; result[1] = normal[1]; result[2] = normal[2];
}
__device__ void adapt_normal_deriv(
    tct_float result[3], Texture_handler_base const*, Shading_state_material_with_derivs*, tct_float const normal[3]
) {
    result[0] = normal[0]; result[1] = normal[1]; result[2] = normal[2];
}

__device__ tct_bool scene_data_isvalid(Texture_handler_base const*, Shading_state_material*, tct_uint) { return false; }
__device__ tct_float scene_data_lookup_float(Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float def, tct_bool) { return def; }
__device__ void scene_data_lookup_float2(tct_float r[2], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float const def[2], tct_bool) {
    r[0] = def[0]; r[1] = def[1];
}
__device__ void scene_data_lookup_float3(tct_float r[3], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float const def[3], tct_bool) {
    r[0] = def[0]; r[1] = def[1]; r[2] = def[2];
}
__device__ void scene_data_lookup_float4(tct_float r[4], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float const def[4], tct_bool) {
    r[0] = def[0]; r[1] = def[1]; r[2] = def[2]; r[3] = def[3];
}
__device__ tct_int scene_data_lookup_int(Texture_handler_base const*, Shading_state_material*, tct_uint, tct_int def, tct_bool) { return def; }
__device__ void scene_data_lookup_int2(tct_int r[2], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_int const def[2], tct_bool) {
    r[0] = def[0]; r[1] = def[1];
}
__device__ void scene_data_lookup_int3(tct_int r[3], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_int const def[3], tct_bool) {
    r[0] = def[0]; r[1] = def[1]; r[2] = def[2];
}
__device__ void scene_data_lookup_int4(tct_int r[4], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_int const def[4], tct_bool) {
    r[0] = def[0]; r[1] = def[1]; r[2] = def[2]; r[3] = def[3];
}
__device__ void scene_data_lookup_color(tct_float r[3], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float const def[3], tct_bool) {
    r[0] = def[0]; r[1] = def[1]; r[2] = def[2];
}
__device__ void scene_data_lookup_float4x4(tct_float r[16], Texture_handler_base const*, Shading_state_material*, tct_uint, tct_float const def[16], tct_bool) {
    for (int i = 0; i < 16; ++i) r[i] = def[i];
}
__device__ void scene_data_lookup_float_deriv(tct_deriv_float* r, Texture_handler_base const*, Shading_state_material_with_derivs*, tct_uint, tct_deriv_float const* def, tct_bool) { *r = *def; }
__device__ void scene_data_lookup_float2_deriv(tct_deriv_float2* r, Texture_handler_base const*, Shading_state_material_with_derivs*, tct_uint, tct_deriv_float2 const* def, tct_bool) { *r = *def; }
__device__ void scene_data_lookup_float3_deriv(tct_deriv_float3* r, Texture_handler_base const*, Shading_state_material_with_derivs*, tct_uint, tct_deriv_float3 const* def, tct_bool) { *r = *def; }
__device__ void scene_data_lookup_float4_deriv(tct_deriv_float4* r, Texture_handler_base const*, Shading_state_material_with_derivs*, tct_uint, tct_deriv_float4 const* def, tct_bool) { *r = *def; }
__device__ void scene_data_lookup_color_deriv(tct_deriv_float3* r, Texture_handler_base const*, Shading_state_material_with_derivs*, tct_uint, tct_deriv_float3 const* def, tct_bool) { *r = *def; }

}  // extern "C"
