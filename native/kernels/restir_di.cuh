#pragma once

#include "pt_types.h"

namespace uc_optix {

static constexpr float RESTIR_DI_MAX_M = 20.0f;

__forceinline__ __device__ float di_lum(const float3& c) {
    float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return isfinite(lum) ? fmaxf(lum, 0.0f) : 0.0f;
}

__forceinline__ __device__ float3 safe_vec3_di(const float3& v) {
    return make_float3(
        isfinite(v.x) ? fmaxf(v.x, 0.0f) : 0.0f,
        isfinite(v.y) ? fmaxf(v.y, 0.0f) : 0.0f,
        isfinite(v.z) ? fmaxf(v.z, 0.0f) : 0.0f
    );
}

__forceinline__ __device__ float di_dist_ggx(const float3& N, const float3& H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = fmaxf(N.x * H.x + N.y * H.y + N.z * H.z, 0.0f);
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(3.14159265359f * d * d, 1e-5f);
}

__forceinline__ __device__ float di_lambda_ggx(float cosT, float alpha) {
    float c2 = cosT * cosT;
    float tan2 = fmaxf((1.0f - c2) / fmaxf(c2, 1e-6f), 0.0f);
    return 0.5f * (sqrtf(1.0f + alpha * alpha * tan2) - 1.0f);
}

__forceinline__ __device__ float di_geom_smith(const float3& N, const float3& V, const float3& L, float roughness) {
    float alpha = roughness * roughness;
    float ndv = fmaxf(N.x * V.x + N.y * V.y + N.z * V.z, 1e-4f);
    float ndl = fmaxf(N.x * L.x + N.y * L.y + N.z * L.z, 1e-4f);
    return 1.0f / (1.0f + di_lambda_ggx(ndv, alpha) + di_lambda_ggx(ndl, alpha));
}

__forceinline__ __device__ float3 di_fresnel_schlick(float cosT, const float3& F0) {
    float omc = fminf(fmaxf(1.0f - cosT, 0.0f), 1.0f);
    float p5 = omc * omc * omc * omc * omc;
    return make_float3(F0.x + (1.0f - F0.x) * p5, F0.y + (1.0f - F0.y) * p5, F0.z + (1.0f - F0.z) * p5);
}

__forceinline__ __device__ float3 di_norm3(const float3& v) {
    float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (!isfinite(l2) || l2 <= 1e-16f) return make_float3(0.0f, 1.0f, 0.0f);
    float inv = rsqrtf(l2);
    return make_float3(v.x * inv, v.y * inv, v.z * inv);
}

__forceinline__ __device__ float di_dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__forceinline__ __device__ float3 di_eval_brdf_cos(
    const ReSTIRSurface& surf,
    const float3& V,
    const float3& L,
    int enable_diff,
    int enable_spec
) {
    float ndl = di_dot3(make_float3(surf.n_met.x, surf.n_met.y, surf.n_met.z), L);
    float gndl = di_dot3(make_float3(surf.gn_spec.x, surf.gn_spec.y, surf.gn_spec.z), L);
    if (ndl <= 0.0005f || gndl <= -0.1f) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }

    float3 N = make_float3(surf.n_met.x, surf.n_met.y, surf.n_met.z);
    float3 base_col = make_float3(surf.alb_dw.x, surf.alb_dw.y, surf.alb_dw.z);
    float3 F0 = make_float3(surf.f0_valid.x, surf.f0_valid.y, surf.f0_valid.z);
    float roughness = surf.p_rough.w;
    float metallic = surf.n_met.w;
    float diff_w = surf.alb_dw.w;

    float3 H = di_norm3(make_float3(V.x + L.x, V.y + L.y, V.z + L.z));
    float NDF = di_dist_ggx(N, H, roughness);
    float G = di_geom_smith(N, V, L, roughness);
    float3 F = di_fresnel_schlick(fmaxf(di_dot3(H, V), 0.0f), F0);
    float denom = fmaxf(4.0f * fmaxf(di_dot3(N, V), 0.0f) * ndl, 1e-4f);

    float3 spec = (enable_spec != 0)
        ? make_float3((F.x * NDF * G) / denom, (F.y * NDF * G) / denom, (F.z * NDF * G) / denom)
        : make_float3(0.0f, 0.0f, 0.0f);
    float inv_pi = 1.0f / 3.14159265359f;
    float3 diff = (enable_diff != 0)
        ? make_float3(
            ((1.0f - F.x) * (1.0f - metallic) * diff_w * base_col.x) * inv_pi,
            ((1.0f - F.y) * (1.0f - metallic) * diff_w * base_col.y) * inv_pi,
            ((1.0f - F.z) * (1.0f - metallic) * diff_w * base_col.z) * inv_pi
        )
        : make_float3(0.0f, 0.0f, 0.0f);

    float coat_w = fminf(fmaxf(surf.coat_col_w.w, 0.0f), 1.0f);
    float base_coat_atten = 1.0f;
    float3 coat_term = make_float3(0.0f, 0.0f, 0.0f);
    if (coat_w > 0.005f) {
        float coat_ior = fmaxf(surf.em_pad.w, 1.0f);
        float cr0 = (coat_ior - 1.0f) / fmaxf(coat_ior + 1.0f, 1.001f);
        float coat_f0 = cr0 * cr0;
        float omv = fminf(fmaxf(1.0f - fmaxf(di_dot3(N, V), 0.0f), 0.0f), 1.0f);
        float Fc_v = coat_f0 + (1.0f - coat_f0) * (omv * omv * omv * omv * omv);
        base_coat_atten = 1.0f - coat_w * Fc_v;
        if (enable_spec != 0) {
            float coat_r = fminf(fmaxf(surf.coat_r_pad.x, 0.04f), 1.0f);
            float Dc = di_dist_ggx(N, H, coat_r);
            float Gc = di_geom_smith(N, V, L, coat_r);
            float omh = fminf(fmaxf(1.0f - fmaxf(di_dot3(H, V), 0.0f), 0.0f), 1.0f);
            float Fc = coat_f0 + (1.0f - coat_f0) * (omh * omh * omh * omh * omh);
            float c_sp = (Dc * Gc * Fc) / denom;
            coat_term = make_float3(
                surf.coat_col_w.x * coat_w * c_sp,
                surf.coat_col_w.y * coat_w * c_sp,
                surf.coat_col_w.z * coat_w * c_sp
            );
        }
    }

    return make_float3(
        fmaxf(((diff.x + spec.x) * base_coat_atten + coat_term.x) * ndl, 0.0f),
        fmaxf(((diff.y + spec.y) * base_coat_atten + coat_term.y) * ndl, 0.0f),
        fmaxf(((diff.z + spec.z) * base_coat_atten + coat_term.z) * ndl, 0.0f)
    );
}

__forceinline__ __device__ void di_compute_sample_dir_rad(
    const ReSTIRDIReservoir& r,
    const float3& P,
    float3& out_L,
    float& out_dist,
    float3& out_rad
) {
    int emitter = static_cast<int>(rintf(r.pos_type.w));
    out_rad = safe_vec3_di(make_float3(r.rad_dist.x, r.rad_dist.y, r.rad_dist.z));
    if (emitter == -1) {
        // Distant dome direction stored directly in pos_type.xyz
        out_L = di_norm3(make_float3(r.pos_type.x, r.pos_type.y, r.pos_type.z));
        out_dist = 1e6f;
        return;
    }
    if (emitter >= 0 && r.rad_dist.w > 5e4f) {
        // Distant light direction stored in pos_type.xyz
        out_L = di_norm3(make_float3(r.pos_type.x, r.pos_type.y, r.pos_type.z));
        out_dist = 1e6f;
        return;
    }
    // Positional emitter: pos_type.xyz is world point on emitter
    float3 to_l = make_float3(r.pos_type.x - P.x, r.pos_type.y - P.y, r.pos_type.z - P.z);
    float d2 = di_dot3(to_l, to_l);
    out_dist = sqrtf(fmaxf(d2, 1e-12f));
    float inv_d = 1.0f / fmaxf(out_dist, 1e-5f);
    out_L = make_float3(to_l.x * inv_d, to_l.y * inv_d, to_l.z * inv_d);
}

__forceinline__ __device__ float di_eval_target_pdf(
    const ReSTIRDIReservoir& r,
    const ReSTIRSurface& surf,
    const float3& V,
    int enable_diff,
    int enable_spec,
    float3& out_L,
    float& out_dist,
    float3& out_contrib,
    float light_diff_mult = 1.0f,
    float light_spec_mult = 1.0f
) {
    int emitter = static_cast<int>(rintf(r.pos_type.w));
    if (emitter < -1) {
        out_L = make_float3(0.0f, 1.0f, 0.0f);
        out_dist = 0.0f;
        out_contrib = make_float3(0.0f, 0.0f, 0.0f);
        return 0.0f;
    }
    float3 P = make_float3(surf.p_rough.x, surf.p_rough.y, surf.p_rough.z);
    float3 rad_e;
    di_compute_sample_dir_rad(r, P, out_L, out_dist, rad_e);
    float3 bsdf_cos = di_eval_brdf_cos(
        surf, V, out_L,
        (enable_diff != 0 && light_diff_mult > 0.0f) ? 1 : 0,
        (enable_spec != 0 && light_spec_mult > 0.0f) ? 1 : 0
    );
    // Note: if diff/spec multipliers differ from 1.0, eval_brdf_cos only runs binary flags here,
    // while emitter radiance in rad_e or caller can modulate; scaling diff vs spec independently:
    if (fabsf(light_diff_mult - light_spec_mult) > 1e-4f) {
        float3 d_part = di_eval_brdf_cos(surf, V, out_L, (enable_diff != 0) ? 1 : 0, 0);
        float3 s_part = di_eval_brdf_cos(surf, V, out_L, 0, (enable_spec != 0) ? 1 : 0);
        bsdf_cos = make_float3(
            d_part.x * fmaxf(light_diff_mult, 0.0f) + s_part.x * fmaxf(light_spec_mult, 0.0f),
            d_part.y * fmaxf(light_diff_mult, 0.0f) + s_part.y * fmaxf(light_spec_mult, 0.0f),
            d_part.z * fmaxf(light_diff_mult, 0.0f) + s_part.z * fmaxf(light_spec_mult, 0.0f)
        );
    } else if (fabsf(light_diff_mult - 1.0f) > 1e-4f) {
        float lm = fmaxf(light_diff_mult, 0.0f);
        bsdf_cos = make_float3(bsdf_cos.x * lm, bsdf_cos.y * lm, bsdf_cos.z * lm);
    }
    out_contrib = make_float3(bsdf_cos.x * rad_e.x, bsdf_cos.y * rad_e.y, bsdf_cos.z * rad_e.z);
    out_contrib = safe_vec3_di(out_contrib);
    float target_p = di_lum(out_contrib);
    return (isfinite(target_p) && target_p > 0.0f) ? target_p : 0.0f;
}

__forceinline__ __device__ ReSTIRDIReservoir di_make_empty() {
    ReSTIRDIReservoir r;
    r.pos_type = make_float4(0.0f, 1.0f, 0.0f, -2.0f);
    r.rad_dist = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    r.stats = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return r;
}

__forceinline__ __device__ bool di_update_reservoir(
    ReSTIRDIReservoir& res,
    const ReSTIRDIReservoir& cand,
    float weight,
    float cand_m,
    float rand_u
) {
    if (!isfinite(weight) || weight <= 0.0f || cand_m <= 0.0f) {
        res.stats.w += fmaxf(cand_m, 0.0f);
        return false;
    }
    res.stats.x += weight;
    res.stats.w += cand_m;
    float prob = weight / fmaxf(res.stats.x, 1e-12f);
    if (rand_u < prob) {
        res.pos_type = cand.pos_type;
        res.rad_dist = cand.rad_dist;
        res.stats.z = cand.stats.z;
        return true;
    }
    return false;
}

__forceinline__ __device__ void di_finalize_reservoir(ReSTIRDIReservoir& res, float target_p) {
    res.stats.z = (isfinite(target_p) && target_p > 0.0f) ? target_p : 0.0f;
    float denom = res.stats.z * fmaxf(res.stats.w, 1.0f);
    float w_out = (res.stats.z > 1e-8f && isfinite(res.stats.x)) ? (res.stats.x / fmaxf(denom, 1e-12f)) : 0.0f;
    res.stats.y = (isfinite(w_out) && w_out > 0.0f) ? fminf(w_out, 500.0f) : 0.0f;
}

}  // namespace uc_optix
