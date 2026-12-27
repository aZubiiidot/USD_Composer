#include <stdint.h>
#include <math.h>
#include <vector_types.h>
#include "pt_types.h"

__device__ __forceinline__ float svgf_luma(const float3& c) {
    float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return isfinite(l) ? fmaxf(l, 0.0f) : 0.0f;
}

__device__ __forceinline__ float3 svgf_safe3(const float3& v) {
    return make_float3(
        isfinite(v.x) ? fmaxf(v.x, 0.0f) : 0.0f,
        isfinite(v.y) ? fmaxf(v.y, 0.0f) : 0.0f,
        isfinite(v.z) ? fmaxf(v.z, 0.0f) : 0.0f
    );
}

__device__ __forceinline__ float3 svgf_f3(const float4& v) {
    return make_float3(v.x, v.y, v.z);
}

__device__ __forceinline__ float3 svgf_decode_norm(const float4& g) {
    float nx = g.x * 2.0f - 1.0f;
    float ny = g.y * 2.0f - 1.0f;
    float nz = g.z * 2.0f - 1.0f;
    float l2 = nx * nx + ny * ny + nz * nz;
    if (!isfinite(l2) || l2 <= 1e-8f) return make_float3(0.0f, 1.0f, 0.0f);
    float inv = rsqrtf(l2);
    return make_float3(nx * inv, ny * inv, nz * inv);
}

__device__ __forceinline__ float3 svgf_fetch_demod(
    uint32_t idx,
    const ushort4* __restrict__ demod_opt,
    const float4* __restrict__ color_in,
    const float4* __restrict__ albedo_in,
    int has_demod
) {
    if (has_demod != 0 && demod_opt != nullptr) {
        return svgf_safe3(svgf_f3(uc_optix::unpack_h4(demod_opt[idx])));
    }
    float4 c = color_in[idx];
    float4 a = albedo_in[idx];
    if (a.w <= 0.02f) {
        return svgf_safe3(svgf_f3(c));
    }
    float ax = fmaxf(isfinite(a.x) ? a.x : 0.1f, 0.03f);
    float ay = fmaxf(isfinite(a.y) ? a.y : 0.1f, 0.03f);
    float az = fmaxf(isfinite(a.z) ? a.z : 0.1f, 0.03f);
    return svgf_safe3(make_float3(c.x / ax, c.y / ay, c.z / az));
}

// Pass 1: Temporal Reprojection + Neighborhood Variance Clamping + Moment Tracking
extern "C" __global__ void svgf_temporal_accumulate_kernel(
    const ushort4* __restrict__ demod_opt,
    const float4* __restrict__ color_in,
    const float4* __restrict__ albedo_in,
    const float4* __restrict__ gbuf_in,
    const ushort4* __restrict__ motion_in,
    const ushort4* __restrict__ hist_illum_in,
    const float2* __restrict__ hist_moments_in,
    ushort4* __restrict__ hist_illum_out,
    float2* __restrict__ hist_moments_out,
    ushort4* __restrict__ ping_out,
    uint32_t width,
    uint32_t height,
    int has_demod,
    int has_prev_frame,
    int reset_history
) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    uint32_t idx = y * width + x;
    float3 cur_demod = svgf_fetch_demod(idx, demod_opt, color_in, albedo_in, has_demod);
    float4 cur_g = gbuf_in[idx];
    float4 cur_a = albedo_in[idx];
    float4 mv = (motion_in != nullptr) ? uc_optix::unpack_h4(motion_in[idx]) : make_float4(0.0f, 0.0f, -1.0f, 0.0f);

    float lum = svgf_luma(cur_demod);
    float2 cur_mom = make_float2(lum, lum * lum);

    // Compute 3x3 spatial moments & min/max envelope for anti-ghosting clamp + fallback variance
    float3 sum1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum2 = make_float3(0.0f, 0.0f, 0.0f);
    float m_cnt = 0.0f;
    float lum_m1 = 0.0f, lum_m2 = 0.0f;
    float3 cur_N = svgf_decode_norm(cur_g);
    float cur_z = cur_g.w;

    for (int dy = -1; dy <= 1; ++dy) {
        int ny = static_cast<int>(y) + dy;
        if (ny < 0 || ny >= static_cast<int>(height)) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = static_cast<int>(x) + dx;
            if (nx < 0 || nx >= static_cast<int>(width)) continue;
            uint32_t n_idx = static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx);
            float4 ng = gbuf_in[n_idx];
            if ((cur_z > 0.0f && ng.w <= 0.0f) || (cur_z <= 0.0f && ng.w > 0.0f)) continue;
            if (cur_z > 0.0f) {
                float3 nN = svgf_decode_norm(ng);
                float nd = cur_N.x * nN.x + cur_N.y * nN.y + cur_N.z * nN.z;
                if (nd < 0.7f) continue;
            }
            float3 ndemod = svgf_fetch_demod(n_idx, demod_opt, color_in, albedo_in, has_demod);
            float nl = svgf_luma(ndemod);
            sum1.x += ndemod.x; sum1.y += ndemod.y; sum1.z += ndemod.z;
            sum2.x += ndemod.x * ndemod.x; sum2.y += ndemod.y * ndemod.y; sum2.z += ndemod.z * ndemod.z;
            lum_m1 += nl;
            lum_m2 += nl * nl;
            m_cnt += 1.0f;
        }
    }
    m_cnt = fmaxf(m_cnt, 1.0f);
    float3 box_mean = make_float3(sum1.x / m_cnt, sum1.y / m_cnt, sum1.z / m_cnt);
    float3 box_std = make_float3(
        sqrtf(fmaxf(sum2.x / m_cnt - box_mean.x * box_mean.x, 0.0f)),
        sqrtf(fmaxf(sum2.y / m_cnt - box_mean.y * box_mean.y, 0.0f)),
        sqrtf(fmaxf(sum2.z / m_cnt - box_mean.z * box_mean.z, 0.0f))
    );
    float spatial_var = fmaxf((lum_m2 / m_cnt) - (lum_m1 / m_cnt) * (lum_m1 / m_cnt), 0.0f);

    float3 out_illum = cur_demod;
    float2 out_mom = cur_mom;
    float hist_len = 1.0f;
    float out_var = spatial_var;

    if (has_prev_frame != 0 && reset_history == 0 && mv.w > 0.5f && cur_a.w > 0.02f) {
        float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width) + mv.x;
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height) + mv.y;
        float fx = u * static_cast<float>(width) - 0.5f;
        float fy = v * static_cast<float>(height) - 0.5f;
        int x0 = static_cast<int>(floorf(fx));
        int y0 = static_cast<int>(floorf(fy));
        float wx = fx - static_cast<float>(x0);
        float wy = fy - static_cast<float>(y0);

        float w_sum = 0.0f;
        float3 h_col = make_float3(0.0f, 0.0f, 0.0f);
        float2 h_mom = make_float2(0.0f, 0.0f);
        float h_n = 0.0f;

        for (int oy = 0; oy <= 1; ++oy) {
            int sy = y0 + oy;
            if (sy < 0 || sy >= static_cast<int>(height)) continue;
            float wy_i = (oy == 0) ? (1.0f - wy) : wy;
            for (int ox = 0; ox <= 1; ++ox) {
                int sx = x0 + ox;
                if (sx < 0 || sx >= static_cast<int>(width)) continue;
                float wx_i = (ox == 0) ? (1.0f - wx) : wx;
                float bw = wx_i * wy_i;
                if (bw <= 1e-4f) continue;

                uint32_t s_idx = static_cast<uint32_t>(sy) * width + static_cast<uint32_t>(sx);
                float4 hc = uc_optix::unpack_h4(hist_illum_in[s_idx]);
                if (hc.w <= 0.0f || !isfinite(hc.x) || !isfinite(hc.y) || !isfinite(hc.z)) continue;
                float2 hm = hist_moments_in[s_idx];

                h_col.x += hc.x * bw;
                h_col.y += hc.y * bw;
                h_col.z += hc.z * bw;
                h_mom.x += hm.x * bw;
                h_mom.y += hm.y * bw;
                h_n += hc.w * bw;
                w_sum += bw;
            }
        }

        if (w_sum > 0.05f) {
            float inv_w = 1.0f / w_sum;
            h_col = make_float3(h_col.x * inv_w, h_col.y * inv_w, h_col.z * inv_w);
            h_mom = make_float2(h_mom.x * inv_w, h_mom.y * inv_w);
            h_n = h_n * inv_w;

            // Soft 3x3 neighborhood clamping prevents ghosting on fast moving lights/shadows
            float3 clamp_lo = make_float3(
                fmaxf(0.0f, box_mean.x - 2.5f * box_std.x - 0.02f),
                fmaxf(0.0f, box_mean.y - 2.5f * box_std.y - 0.02f),
                fmaxf(0.0f, box_mean.z - 2.5f * box_std.z - 0.02f)
            );
            float3 clamp_hi = make_float3(
                box_mean.x + 2.5f * box_std.x + 0.05f,
                box_mean.y + 2.5f * box_std.y + 0.05f,
                box_mean.z + 2.5f * box_std.z + 0.05f
            );
            h_col.x = fminf(fmaxf(h_col.x, clamp_lo.x), clamp_hi.x);
            h_col.y = fminf(fmaxf(h_col.y, clamp_lo.y), clamp_hi.y);
            h_col.z = fminf(fmaxf(h_col.z, clamp_lo.z), clamp_hi.z);

            hist_len = fminf(h_n + 1.0f, 32.0f);
            float alpha = fmaxf(0.05f, 1.0f / hist_len);
            out_illum = make_float3(
                h_col.x * (1.0f - alpha) + cur_demod.x * alpha,
                h_col.y * (1.0f - alpha) + cur_demod.y * alpha,
                h_col.z * (1.0f - alpha) + cur_demod.z * alpha
            );
            out_mom = make_float2(
                h_mom.x * (1.0f - alpha) + cur_mom.x * alpha,
                h_mom.y * (1.0f - alpha) + cur_mom.y * alpha
            );
            float t_var = fmaxf(out_mom.y - out_mom.x * out_mom.x, 0.0f);
            out_var = (hist_len < 4.0f) ? fmaxf(t_var, spatial_var * (4.0f - hist_len) * 0.25f) : t_var;
        }
    }

    out_illum = svgf_safe3(out_illum);
    out_var = isfinite(out_var) ? fmaxf(out_var, 0.0f) : 0.0f;
    hist_illum_out[idx] = uc_optix::pack_h4(out_illum.x, out_illum.y, out_illum.z, hist_len);
    hist_moments_out[idx] = out_mom;
    ping_out[idx] = uc_optix::pack_h4(out_illum.x, out_illum.y, out_illum.z, out_var);
}

// Pass 2: 5-Pass Variance-Guided À-Trous Edge-Stopping Filter
extern "C" __global__ void svgf_atrous_step_kernel(
    const ushort4* __restrict__ src_illum_var,
    const float4* __restrict__ gbuf_in,
    const float4* __restrict__ albedo_in,
    const ushort4* __restrict__ spec_albedo_in,
    ushort4* __restrict__ dst_illum_var,
    uint32_t width,
    uint32_t height,
    int step_size
) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    uint32_t idx = y * width + x;
    ushort4 c_iv_pk = src_illum_var[idx];
    float4 c_iv = uc_optix::unpack_h4(c_iv_pk);
    float4 c_a = albedo_in[idx];
    if (c_a.w <= 0.02f) {
        dst_illum_var[idx] = c_iv_pk;
        return;
    }

    float4 c_g = gbuf_in[idx];
    float c_z = c_g.w;
    if (c_z <= 0.0f) {
        dst_illum_var[idx] = c_iv_pk;
        return;
    }

    float3 c_N = svgf_decode_norm(c_g);
    float c_lum = svgf_luma(svgf_f3(c_iv));
    float c_rough = (spec_albedo_in != nullptr) ? fminf(fmaxf(uc_optix::h2f_u16(spec_albedo_in[idx].w), 0.0f), 1.0f) : 1.0f;

    // Filter variance locally across 3x3 Gaussian tap
    static constexpr float kGauss[3] = {1.0f / 4.0f, 1.0f / 8.0f, 1.0f / 16.0f};
    float f_var = 0.0f;
    float f_var_w = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = min(max(static_cast<int>(y) + dy, 0), static_cast<int>(height) - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(max(static_cast<int>(x) + dx, 0), static_cast<int>(width) - 1);
            float kw = kGauss[abs(dx) + abs(dy)];
            float qv = uc_optix::h2f_u16(src_illum_var[static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx)].w);
            f_var += kw * (isfinite(qv) ? fmaxf(qv, 0.0f) : 0.0f);
            f_var_w += kw;
        }
    }
    f_var = f_var / fmaxf(f_var_w, 1e-4f);
    float phi_l = 4.0f * sqrtf(fmaxf(f_var, 1e-5f)) + 0.025f;

    // 5x5 À-Trous B-spline kernel weights
    static constexpr float h[3] = {3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    float sum_w = 0.0f;
    float3 sum_c = make_float3(0.0f, 0.0f, 0.0f);
    float sum_v = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        int ny = static_cast<int>(y) + dy * step_size;
        if (ny < 0 || ny >= static_cast<int>(height)) continue;
        float hy = h[abs(dy)];
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = static_cast<int>(x) + dx * step_size;
            if (nx < 0 || nx >= static_cast<int>(width)) continue;
            float kernel_w = hy * h[abs(dx)];
            uint32_t q_idx = static_cast<uint32_t>(ny) * width + static_cast<uint32_t>(nx);
            float4 q_a = albedo_in[q_idx];
            if (q_a.w <= 0.02f) continue;

            float4 q_g = gbuf_in[q_idx];
            float q_z = q_g.w;
            if (q_z <= 0.0f) continue;

            float3 q_N = svgf_decode_norm(q_g);
            float nd = fmaxf(c_N.x * q_N.x + c_N.y * q_N.y + c_N.z * q_N.z, 0.0f);
            float w_n = powf(nd, 64.0f);

            float dz = fabsf(c_z - q_z);
            float sigma_z = fmaxf(c_z * 0.04f, 0.02f) * static_cast<float>(max(step_size, 1));
            float w_z = expf(-dz / sigma_z);

            float4 q_iv = uc_optix::unpack_h4(src_illum_var[q_idx]);
            float q_lum = svgf_luma(svgf_f3(q_iv));
            float w_l = expf(-fabsf(c_lum - q_lum) / phi_l);
            float w_r = 1.0f;
            if (spec_albedo_in != nullptr) {
                float q_rough = fminf(fmaxf(uc_optix::h2f_u16(spec_albedo_in[q_idx].w), 0.0f), 1.0f);
                w_r = expf(-fabsf(c_rough - q_rough) / 0.15f);
            }
            float alb_diff = fabsf(c_a.x - q_a.x) + fabsf(c_a.y - q_a.y) + fabsf(c_a.z - q_a.z);
            float w_alb = expf(-alb_diff / 0.18f);

            float w = kernel_w * w_n * w_z * w_l * w_r * w_alb;
            if (!isfinite(w) || w <= 1e-6f) continue;

            float3 qc = svgf_safe3(svgf_f3(q_iv));
            float qv = isfinite(q_iv.w) ? fmaxf(q_iv.w, 0.0f) : 0.0f;
            sum_c.x += qc.x * w;
            sum_c.y += qc.y * w;
            sum_c.z += qc.z * w;
            sum_v += qv * w * w;
            sum_w += w;
        }
    }

    if (sum_w <= 1e-5f) {
        dst_illum_var[idx] = c_iv_pk;
        return;
    }
    float inv_w = 1.0f / sum_w;
    float3 out_c = svgf_safe3(make_float3(sum_c.x * inv_w, sum_c.y * inv_w, sum_c.z * inv_w));
    float out_v = isfinite(sum_v) ? fmaxf(sum_v * inv_w * inv_w, 0.0f) : 0.0f;
    dst_illum_var[idx] = uc_optix::pack_h4(out_c.x, out_c.y, out_c.z, out_v);
}

// Pass 3: Remodulate Filtered Irradiance by Albedo + Preserve Background
extern "C" __global__ void svgf_remodulate_kernel(
    const ushort4* __restrict__ filtered_demod,
    const float4* __restrict__ albedo_in,
    const float4* __restrict__ raw_color_in,
    ushort4* __restrict__ svgf_rgba_out,
    uint32_t num_pixels
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pixels) return;

    float4 a = albedo_in[i];
    if (a.w <= 0.02f) {
        float3 bg = svgf_safe3(svgf_f3(raw_color_in[i]));
        svgf_rgba_out[i] = uc_optix::pack_h4(bg.x, bg.y, bg.z, 1.0f);
        return;
    }

    float3 dem = svgf_safe3(svgf_f3(uc_optix::unpack_h4(filtered_demod[i])));
    float ax = fmaxf(isfinite(a.x) ? a.x : 0.1f, 0.03f);
    float ay = fmaxf(isfinite(a.y) ? a.y : 0.1f, 0.03f);
    float az = fmaxf(isfinite(a.z) ? a.z : 0.1f, 0.03f);
    float3 out_rgb = svgf_safe3(make_float3(dem.x * ax, dem.y * ay, dem.z * az));
    svgf_rgba_out[i] = uc_optix::pack_h4(out_rgb.x, out_rgb.y, out_rgb.z, 1.0f);
}
