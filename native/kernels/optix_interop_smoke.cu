#include <optix.h>
#include "pt_types.h"

extern "C" {
__constant__ uc_optix::OptixLaunchParams params;
}

static __forceinline__ __device__ float3 mul_row_mat4_pt(const float4 m[4], const float4& v) {
    return make_float3(
        v.x * m[0].x + v.y * m[1].x + v.z * m[2].x + v.w * m[3].x,
        v.x * m[0].y + v.y * m[1].y + v.z * m[2].y + v.w * m[3].y,
        v.x * m[0].z + v.y * m[1].z + v.z * m[2].z + v.w * m[3].z
    );
}

static __forceinline__ __device__ float3 normalize3(const float3& v) {
    float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len2 > 1e-16f) {
        float inv = rsqrtf(len2);
        return make_float3(v.x * inv, v.y * inv, v.z * inv);
    }
    return make_float3(0.0f, 1.0f, 0.0f);
}

extern "C" __global__ void __raygen__smoke_rg() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    if (idx.x >= dim.x || idx.y >= dim.y) return;

    const float u = (static_cast<float>(idx.x) + 0.5f) / static_cast<float>(dim.x);
    const float v = (static_cast<float>(idx.y) + 0.5f) / static_cast<float>(dim.y);
    const float ndc_x = u * 2.0f - 1.0f;
    const float ndc_y = v * 2.0f - 1.0f;

    // Intersect analytically against ground plane if ray aims downward, or sky gradient otherwise
    const float4 clip_pt = make_float4(ndc_x, ndc_y, -1.0f, 1.0f);
    float4 view_pt;
    view_pt.x = clip_pt.x * params.inv_proj[0].x + clip_pt.y * params.inv_proj[1].x + clip_pt.z * params.inv_proj[2].x + params.inv_proj[3].x;
    view_pt.y = clip_pt.x * params.inv_proj[0].y + clip_pt.y * params.inv_proj[1].y + clip_pt.z * params.inv_proj[2].y + params.inv_proj[3].y;
    view_pt.z = clip_pt.x * params.inv_proj[0].z + clip_pt.y * params.inv_proj[1].z + clip_pt.z * params.inv_proj[2].z + params.inv_proj[3].z;
    view_pt.w = clip_pt.x * params.inv_proj[0].w + clip_pt.y * params.inv_proj[1].w + clip_pt.z * params.inv_proj[2].w + params.inv_proj[3].w;
    if (fabsf(view_pt.w) > 1e-8f) {
        const float inv_w = 1.0f / view_pt.w;
        view_pt.x *= inv_w;
        view_pt.y *= inv_w;
        view_pt.z *= inv_w;
    }
    view_pt.w = 1.0f;
    const float3 world_near = mul_row_mat4_pt(params.inv_view, view_pt);
    const float3 eye = make_float3(params.eye_pos.x, params.eye_pos.y, params.eye_pos.z);
    const float3 dir = normalize3(make_float3(world_near.x - eye.x, world_near.y - eye.y, world_near.z - eye.z));

    const uint32_t out_i = idx.y * dim.x + idx.x;
    const float sky_t = fmaxf(0.0f, fminf(1.0f, dir.y * 0.5f + 0.5f));
    const float3 c_grad = make_float3(
        params.sky_color.x * (0.35f + 0.65f * sky_t) + 0.15f * u,
        params.sky_color.y * (0.35f + 0.65f * sky_t) + 0.10f * v,
        params.sky_color.z * (0.45f + 0.55f * sky_t) + 0.25f * (1.0f - sky_t)
    );

    params.color_out[out_i] = make_float4(c_grad.x, c_grad.y, c_grad.z, 1.0f);
    params.albedo_out[out_i] = make_float4(u, v, 0.5f, 1.0f);
    params.normal_depth_out[out_i] = make_float4(dir.x, dir.y, dir.z, 100.0f);
}

extern "C" __global__ void __miss__smoke_ms() {
}

extern "C" __global__ void __closesthit__smoke_ch() {
}
