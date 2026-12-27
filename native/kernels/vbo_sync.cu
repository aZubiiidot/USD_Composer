#include <stdint.h>
#include <vector_types.h>
#include "pt_types.h"

extern "C" __global__ void copy_vbo_pos_norm_kernel(
    const float* __restrict__ vbo_pos,
    const float* __restrict__ vbo_norm,
    float4* __restrict__ dst_v4,
    float4* __restrict__ dst_n4,
    uint32_t num_verts
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    uint32_t b = i * 3u;
    float4 ov = dst_v4[i];
    float4 on = dst_n4[i];
    dst_v4[i] = make_float4(vbo_pos[b], vbo_pos[b + 1u], vbo_pos[b + 2u], ov.w);
    if (vbo_norm) {
        dst_n4[i] = make_float4(vbo_norm[b], vbo_norm[b + 1u], vbo_norm[b + 2u], on.w);
    }
}

__device__ __forceinline__ float clean_hdr_f(float x, float max_val) {
    if (!isfinite(x)) return (x > 0.0f) ? max_val : 0.0f;
    return fminf(fmaxf(x, 0.0f), max_val);
}

extern "C" __global__ void oidn_prepare_aovs_kernel(
    const float4* __restrict__ src_col,
    const float4* __restrict__ src_alb,
    const float4* __restrict__ src_gbuf,
    float* __restrict__ dst_col_f3,
    float* __restrict__ dst_alb_f3,
    float* __restrict__ dst_nrm_f3,
    uint32_t num_pixels
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pixels) return;

    float4 c = src_col[i];
    float4 a = src_alb[i];
    float4 g = src_gbuf[i];

    uint32_t o = i * 3u;
    dst_col_f3[o] = clean_hdr_f(c.x, 65504.0f);
    dst_col_f3[o + 1u] = clean_hdr_f(c.y, 65504.0f);
    dst_col_f3[o + 2u] = clean_hdr_f(c.z, 65504.0f);

    float cov = isfinite(a.w) ? fminf(fmaxf(a.w, 0.0f), 1.0f) : 0.0f;
    if (cov > 0.02f) {
        dst_alb_f3[o] = isfinite(a.x) ? fminf(fmaxf(a.x, 0.0f), 1.0f) : 0.0f;
        dst_alb_f3[o + 1u] = isfinite(a.y) ? fminf(fmaxf(a.y, 0.0f), 1.0f) : 0.0f;
        dst_alb_f3[o + 2u] = isfinite(a.z) ? fminf(fmaxf(a.z, 0.0f), 1.0f) : 0.0f;
    } else {
        dst_alb_f3[o] = 0.0f;
        dst_alb_f3[o + 1u] = 0.0f;
        dst_alb_f3[o + 2u] = 0.0f;
    }

    bool valid_depth = isfinite(g.w) && g.w > 0.0f;
    if (valid_depth) {
        float nx = isfinite(g.x) ? (g.x * 2.0f - 1.0f) : 0.0f;
        float ny = isfinite(g.y) ? (g.y * 2.0f - 1.0f) : 0.0f;
        float nz = isfinite(g.z) ? (g.z * 2.0f - 1.0f) : 0.0f;
        float l2 = nx * nx + ny * ny + nz * nz;
        if (l2 > 1e-8f) {
            float inv_l = rsqrtf(l2);
            dst_nrm_f3[o] = nx * inv_l;
            dst_nrm_f3[o + 1u] = ny * inv_l;
            dst_nrm_f3[o + 2u] = nz * inv_l;
        } else {
            dst_nrm_f3[o] = 0.0f;
            dst_nrm_f3[o + 1u] = 0.0f;
            dst_nrm_f3[o + 2u] = 0.0f;
        }
    } else {
        dst_nrm_f3[o] = 0.0f;
        dst_nrm_f3[o + 1u] = 0.0f;
        dst_nrm_f3[o + 2u] = 0.0f;
    }
}

extern "C" __global__ void oidn_unpack_rgba_kernel(
    const float* __restrict__ src_out_f3,
    ushort4* __restrict__ dst_out_h4,
    uint32_t num_pixels
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pixels) return;
    uint32_t o = i * 3u;
    dst_out_h4[i] = uc_optix::pack_h4(
        fmaxf(src_out_f3[o], 0.0f),
        fmaxf(src_out_f3[o + 1u], 0.0f),
        fmaxf(src_out_f3[o + 2u], 0.0f),
        1.0f
    );
}

extern "C" __global__ void pack_prev_normal_depth_kernel(
    const float4* __restrict__ src_gbuf,
    uint2* __restrict__ dst_prev_nd,
    uint32_t num_pixels
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pixels) return;
    float4 g = src_gbuf[i];
    float3 n = make_float3(g.x * 2.0f - 1.0f, g.y * 2.0f - 1.0f, g.z * 2.0f - 1.0f);
    dst_prev_nd[i] = make_uint2(uc_optix::pack_oct_snorm16(n), __float_as_uint(g.w));
}
