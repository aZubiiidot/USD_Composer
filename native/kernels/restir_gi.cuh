#pragma once

#include "pt_types.h"
#include "restir_di.cuh"

namespace uc_optix {

static constexpr float RESTIR_GI_MAX_M = 12.0f;

__forceinline__ __device__ ReSTIRGIReservoir gi_make_empty() {
    ReSTIRGIReservoir r;
    r.x_s_valid = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    r.n_s_lum = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    r.rad_wsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    r.state = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return r;
}

__forceinline__ __device__ float gi_compute_jacobian(
    const float3& x_v_cur,
    const float3& x_v_other,
    const float3& x_s,
    const float3& n_s
) {
    float3 d_cur = make_float3(x_v_cur.x - x_s.x, x_v_cur.y - x_s.y, x_v_cur.z - x_s.z);
    float3 d_oth = make_float3(x_v_other.x - x_s.x, x_v_other.y - x_s.y, x_v_other.z - x_s.z);
    float dist2_cur = di_dot3(d_cur, d_cur);
    float dist2_oth = di_dot3(d_oth, d_oth);
    if (!isfinite(dist2_cur) || !isfinite(dist2_oth) || dist2_cur < 1e-6f || dist2_oth < 1e-6f) {
        return 0.0f;
    }
    float3 w_cur = make_float3(d_cur.x * rsqrtf(dist2_cur), d_cur.y * rsqrtf(dist2_cur), d_cur.z * rsqrtf(dist2_cur));
    float3 w_oth = make_float3(d_oth.x * rsqrtf(dist2_oth), d_oth.y * rsqrtf(dist2_oth), d_oth.z * rsqrtf(dist2_oth));

    float cos_cur = fabsf(di_dot3(n_s, w_cur));
    float cos_oth = fabsf(di_dot3(n_s, w_oth));
    if (cos_oth < 0.05f || cos_cur < 0.02f) {
        return 0.0f;
    }
    float jac = (cos_cur / fmaxf(cos_oth, 1e-4f)) * (dist2_oth / fmaxf(dist2_cur, 1e-4f));
    if (!isfinite(jac)) return 0.0f;
    return fminf(fmaxf(jac, 0.0f), 8.0f);
}

__forceinline__ __device__ float gi_eval_target_and_contrib(
    const ReSTIRGIReservoir& r,
    const ReSTIRSurface& surf,
    const float3& V,
    int enable_diff,
    int enable_spec,
    float3& out_L,
    float& out_dist,
    float3& out_contrib
) {
    if (r.x_s_valid.w < 0.5f) {
        out_L = make_float3(0.0f, 1.0f, 0.0f);
        out_dist = 0.0f;
        out_contrib = make_float3(0.0f, 0.0f, 0.0f);
        return 0.0f;
    }
    float3 P = make_float3(surf.p_rough.x, surf.p_rough.y, surf.p_rough.z);
    float3 to_s = make_float3(r.x_s_valid.x - P.x, r.x_s_valid.y - P.y, r.x_s_valid.z - P.z);
    float d2 = di_dot3(to_s, to_s);
    if (!isfinite(d2) || d2 < 1e-6f) {
        out_L = make_float3(0.0f, 1.0f, 0.0f);
        out_dist = 0.0f;
        out_contrib = make_float3(0.0f, 0.0f, 0.0f);
        return 0.0f;
    }
    out_dist = sqrtf(d2);
    float inv_d = 1.0f / out_dist;
    out_L = make_float3(to_s.x * inv_d, to_s.y * inv_d, to_s.z * inv_d);

    float3 bsdf_cos = di_eval_brdf_cos(surf, V, out_L, enable_diff, enable_spec);
    float3 L_s = safe_vec3_di(make_float3(r.rad_wsum.x, r.rad_wsum.y, r.rad_wsum.z));
    out_contrib = safe_vec3_di(make_float3(bsdf_cos.x * L_s.x, bsdf_cos.y * L_s.y, bsdf_cos.z * L_s.z));
    float lum = di_lum(out_contrib);
    return (isfinite(lum) && lum > 0.0f) ? lum : 0.0f;
}

__forceinline__ __device__ bool gi_update_reservoir(
    ReSTIRGIReservoir& res,
    const ReSTIRGIReservoir& cand,
    float weight,
    float cand_m,
    float rand_u
) {
    if (!isfinite(weight) || weight <= 0.0f || cand_m <= 0.0f) {
        res.state.z += fmaxf(cand_m, 0.0f);
        return false;
    }
    res.rad_wsum.w += weight;
    res.state.z += cand_m;
    float prob = weight / fmaxf(res.rad_wsum.w, 1e-12f);
    if (rand_u < prob) {
        res.x_s_valid = cand.x_s_valid;
        res.n_s_lum = cand.n_s_lum;
        res.rad_wsum.x = cand.rad_wsum.x;
        res.rad_wsum.y = cand.rad_wsum.y;
        res.rad_wsum.z = cand.rad_wsum.z;
        res.state.y = cand.state.y;
        res.state.w = cand.state.w;
        return true;
    }
    return false;
}

__forceinline__ __device__ void gi_finalize_reservoir(ReSTIRGIReservoir& res, float target_p) {
    res.state.y = (isfinite(target_p) && target_p > 0.0f) ? target_p : 0.0f;
    float denom = res.state.y * fmaxf(res.state.z, 1.0f);
    float w_out = (res.state.y > 1e-8f && isfinite(res.rad_wsum.w)) ? (res.rad_wsum.w / fmaxf(denom, 1e-12f)) : 0.0f;
    res.state.x = (isfinite(w_out) && w_out > 0.0f) ? fminf(w_out, 250.0f) : 0.0f;
}

}  // namespace uc_optix
