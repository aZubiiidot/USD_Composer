#include "mesh_decimator.hpp"
#include "native_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace uc_lod {

namespace {

struct ClusterKey {
    int32_t gx;
    int32_t gy;
    int32_t gz;
    int32_t udim_tu;
    int32_t udim_tv;
    int32_t uv_qu;
    int32_t uv_qv;
    int32_t n_sec;

    bool operator==(const ClusterKey& o) const noexcept {
        return gx == o.gx && gy == o.gy && gz == o.gz &&
               udim_tu == o.udim_tu && udim_tv == o.udim_tv &&
               uv_qu == o.uv_qu && uv_qv == o.uv_qv &&
               n_sec == o.n_sec;
    }
};

struct ClusterKeyHash {
    size_t operator()(const ClusterKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](int32_t v) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
            h *= 1099511628211ULL;
        };
        mix(k.gx);
        mix(k.gy);
        mix(k.gz);
        mix(k.udim_tu);
        mix(k.udim_tv);
        mix(k.uv_qu);
        mix(k.uv_qv);
        mix(k.n_sec);
        return static_cast<size_t>(h);
    }
};

inline int32_t compute_normal_sector(float nx, float ny, float nz) noexcept {
    if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
        return 0;
    }
    const float ax = std::fabs(nx);
    const float ay = std::fabs(ny);
    const float az = std::fabs(nz);
    if (ax < 1e-6f && ay < 1e-6f && az < 1e-6f) {
        return 0;
    }
    if (ax >= ay && ax >= az) {
        return (nx >= 0.0f) ? 0 : 1;
    }
    if (ay >= ax && ay >= az) {
        return (ny >= 0.0f) ? 2 : 3;
    }
    return (nz >= 0.0f) ? 4 : 5;
}

inline uint64_t pack_sorted_tri(int32_t a, int32_t b, int32_t c) noexcept {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    // Support up to 21 bits per cluster index (~2M clusters)
    return (static_cast<uint64_t>(static_cast<uint32_t>(a) & 0x1FFFFFu) << 42) |
           (static_cast<uint64_t>(static_cast<uint32_t>(b) & 0x1FFFFFu) << 21) |
           static_cast<uint64_t>(static_cast<uint32_t>(c) & 0x1FFFFFu);
}

struct ClusterAccum {
    double px = 0.0, py = 0.0, pz = 0.0;
    double du = 0.0, dv = 0.0;
    double u1 = 0.0, v1 = 0.0;
    int32_t udim_tu = 0;
    int32_t udim_tv = 0;
    uint32_t count = 0;
};

struct ClusteringPassOut {
    std::vector<float> cluster_pts;
    std::vector<float> cluster_uvs;
    std::vector<float> cluster_uvs1;
    std::vector<int32_t> tri_idx;
    size_t n_tris_out = 0;
};

ClusteringPassOut run_clustering_pass(
    const float* verts,
    const float* smooth_norms,
    const float* uvs,
    const float* uvs1,
    size_t n_verts,
    bool has_uv,
    bool has_uv1,
    float bmin_x,
    float bmin_y,
    float bmin_z,
    float cell_size,
    float uv_bins,
    bool use_normal_sectors
) {
    ClusteringPassOut res;
    const size_t n_tris = n_verts / 3;
    const float inv_cell = 1.0f / std::max(cell_size, 1e-6f);

    std::unordered_map<ClusterKey, int32_t, ClusterKeyHash> key_to_id;
    key_to_id.reserve(std::min<size_t>(n_verts / 2 + 16, 1 << 20));
    std::vector<ClusterAccum> accums;
    accums.reserve(std::min<size_t>(n_verts / 2 + 16, 1 << 20));

    std::vector<int32_t> corner_cluster(n_verts, 0);

    for (size_t t = 0; t < n_tris; ++t) {
        const size_t vbase = t * 3;
        int32_t tri_tu = 0;
        int32_t tri_tv = 0;
        if (has_uv) {
            float su = 0.0f, sv = 0.0f;
            int valid_cnt = 0;
            for (size_t k = 0; k < 3; ++k) {
                const float uu = uvs[(vbase + k) * 2];
                const float vv = uvs[(vbase + k) * 2 + 1];
                if (std::isfinite(uu) && std::isfinite(vv)) {
                    su += uu;
                    sv += vv;
                    valid_cnt += 1;
                }
            }
            if (valid_cnt > 0) {
                const float cu = su / static_cast<float>(valid_cnt);
                const float cv = sv / static_cast<float>(valid_cnt);
                tri_tu = static_cast<int32_t>(std::floor(cu));
                tri_tv = static_cast<int32_t>(std::floor(cv));
            }
        }

        for (size_t k = 0; k < 3; ++k) {
            const size_t v = vbase + k;
            const float px = std::isfinite(verts[v * 3]) ? verts[v * 3] : 0.0f;
            const float py = std::isfinite(verts[v * 3 + 1]) ? verts[v * 3 + 1] : 0.0f;
            const float pz = std::isfinite(verts[v * 3 + 2]) ? verts[v * 3 + 2] : 0.0f;

            const int32_t gx = static_cast<int32_t>(std::floor((px - bmin_x) * inv_cell));
            const int32_t gy = static_cast<int32_t>(std::floor((py - bmin_y) * inv_cell));
            const int32_t gz = static_cast<int32_t>(std::floor((pz - bmin_z) * inv_cell));

            int32_t u_tu = 0, u_tv = 0, uv_qu = 0, uv_qv = 0;
            float loc_u = 0.0f, loc_v = 0.0f;
            if (has_uv) {
                const float uu = std::isfinite(uvs[v * 2]) ? uvs[v * 2] : 0.0f;
                const float vv = std::isfinite(uvs[v * 2 + 1]) ? uvs[v * 2 + 1] : 0.0f;
                u_tu = tri_tu;
                u_tv = tri_tv;
                loc_u = uu - static_cast<float>(tri_tu);
                loc_v = vv - static_cast<float>(tri_tv);
                // Preserve UV seams cleanly at higher poly counts while allowing coarse targets to merge
                uv_qu = static_cast<int32_t>(std::floor(loc_u * uv_bins));
                uv_qv = static_cast<int32_t>(std::floor(loc_v * uv_bins));
            }

            int32_t n_sec = 0;
            if (use_normal_sectors && smooth_norms != nullptr) {
                n_sec = compute_normal_sector(
                    smooth_norms[v * 3],
                    smooth_norms[v * 3 + 1],
                    smooth_norms[v * 3 + 2]
                );
            }

            const ClusterKey ck{gx, gy, gz, u_tu, u_tv, uv_qu, uv_qv, n_sec};
            auto [it, inserted] = key_to_id.emplace(ck, static_cast<int32_t>(accums.size()));
            int32_t cid = it->second;
            if (inserted) {
                ClusterAccum ca;
                ca.udim_tu = u_tu;
                ca.udim_tv = u_tv;
                accums.push_back(ca);
            }
            ClusterAccum& a = accums[static_cast<size_t>(cid)];
            a.px += static_cast<double>(px);
            a.py += static_cast<double>(py);
            a.pz += static_cast<double>(pz);
            if (has_uv) {
                a.du += static_cast<double>(loc_u);
                a.dv += static_cast<double>(loc_v);
            }
            if (has_uv1) {
                const float u1v = std::isfinite(uvs1[v * 2]) ? uvs1[v * 2] : 0.0f;
                const float v1v = std::isfinite(uvs1[v * 2 + 1]) ? uvs1[v * 2 + 1] : 0.0f;
                a.u1 += static_cast<double>(u1v);
                a.v1 += static_cast<double>(v1v);
            }
            a.count += 1;
            corner_cluster[v] = cid;
        }
    }

    const size_t n_clusters = accums.size();
    res.cluster_pts.resize(n_clusters * 3);
    if (has_uv) {
        res.cluster_uvs.resize(n_clusters * 2);
    }
    if (has_uv1) {
        res.cluster_uvs1.resize(n_clusters * 2);
    }

    for (size_t c = 0; c < n_clusters; ++c) {
        const ClusterAccum& a = accums[c];
        const double inv_cnt = (a.count > 0) ? (1.0 / static_cast<double>(a.count)) : 1.0;
        res.cluster_pts[c * 3]     = static_cast<float>(a.px * inv_cnt);
        res.cluster_pts[c * 3 + 1] = static_cast<float>(a.py * inv_cnt);
        res.cluster_pts[c * 3 + 2] = static_cast<float>(a.pz * inv_cnt);
        if (has_uv) {
            res.cluster_uvs[c * 2]     = static_cast<float>(static_cast<double>(a.udim_tu) + a.du * inv_cnt);
            res.cluster_uvs[c * 2 + 1] = static_cast<float>(static_cast<double>(a.udim_tv) + a.dv * inv_cnt);
        }
        if (has_uv1) {
            res.cluster_uvs1[c * 2]     = static_cast<float>(a.u1 * inv_cnt);
            res.cluster_uvs1[c * 2 + 1] = static_cast<float>(a.v1 * inv_cnt);
        }
    }

    res.tri_idx.reserve(n_verts);
    std::unordered_set<uint64_t> emitted_tris;
    if (n_clusters < (1u << 21)) {
        emitted_tris.reserve(n_tris / 2 + 16);
    }

    for (size_t t = 0; t < n_tris; ++t) {
        const int32_t c0 = corner_cluster[t * 3];
        const int32_t c1 = corner_cluster[t * 3 + 1];
        const int32_t c2 = corner_cluster[t * 3 + 2];
        if (c0 == c1 || c1 == c2 || c2 == c0) {
            continue;
        }
        const float* p0 = &res.cluster_pts[static_cast<size_t>(c0) * 3];
        const float* p1 = &res.cluster_pts[static_cast<size_t>(c1) * 3];
        const float* p2 = &res.cluster_pts[static_cast<size_t>(c2) * 3];
        const double e1x = static_cast<double>(p1[0] - p0[0]);
        const double e1y = static_cast<double>(p1[1] - p0[1]);
        const double e1z = static_cast<double>(p1[2] - p0[2]);
        const double e2x = static_cast<double>(p2[0] - p0[0]);
        const double e2y = static_cast<double>(p2[1] - p0[1]);
        const double e2z = static_cast<double>(p2[2] - p0[2]);
        const double cx = e1y * e2z - e1z * e2y;
        const double cy = e1z * e2x - e1x * e2z;
        const double cz = e1x * e2y - e1y * e2x;
        const double cross_len_sq = cx * cx + cy * cy + cz * cz;
        if (cross_len_sq < 1e-24 || !std::isfinite(cross_len_sq)) {
            continue;
        }
        if (n_clusters < (1u << 21)) {
            if (!emitted_tris.insert(pack_sorted_tri(c0, c1, c2)).second) {
                continue;
            }
        }
        res.tri_idx.push_back(c0);
        res.tri_idx.push_back(c1);
        res.tri_idx.push_back(c2);
    }

    res.n_tris_out = res.tri_idx.size() / 3;
    return res;
}

}  // namespace

bool decimate_triangulated_mesh(
    const float* verts,
    const float* smooth_norms,
    const float* uvs,
    const float* uvs1,
    size_t n_verts,
    bool has_authored_uvs,
    bool is_left_handed,
    size_t target_tris,
    DecimateResult& out
) {
    out = DecimateResult{};
    const size_t n_tris = n_verts / 3;
    out.orig_tris = n_tris;
    out.final_tris = n_tris;

    if (verts == nullptr || n_tris < 12 || target_tris == 0 || n_tris <= target_tris) {
        return false;
    }

    float minx = std::numeric_limits<float>::max();
    float miny = std::numeric_limits<float>::max();
    float minz = std::numeric_limits<float>::max();
    float maxx = -std::numeric_limits<float>::max();
    float maxy = -std::numeric_limits<float>::max();
    float maxz = -std::numeric_limits<float>::max();
    for (size_t i = 0; i < n_verts; ++i) {
        const float px = verts[i * 3];
        const float py = verts[i * 3 + 1];
        const float pz = verts[i * 3 + 2];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
        if (px < minx) minx = px;
        if (py < miny) miny = py;
        if (pz < minz) minz = pz;
        if (px > maxx) maxx = px;
        if (py > maxy) maxy = py;
        if (pz > maxz) maxz = pz;
    }
    const float ex = std::max(maxx - minx, 1e-4f);
    const float ey = std::max(maxy - miny, 1e-4f);
    const float ez = std::max(maxz - minz, 1e-4f);
    const float max_ext = std::max(ex, std::max(ey, ez));
    if (!std::isfinite(max_ext) || max_ext <= 1e-5f) {
        return false;
    }

    const bool use_uv = has_authored_uvs && (uvs != nullptr);
    const bool use_uv1 = (uvs1 != nullptr);

    // Surface area heuristic: ~ sqrt(target_tris) grid cells along largest extent
    double cells_along_max = std::clamp(std::sqrt(static_cast<double>(target_tris)) * 0.95, 4.0, 2048.0);
    float cell_size = static_cast<float>(static_cast<double>(max_ext) / cells_along_max);
    float uv_bins = (target_tris >= 8000) ? 32.0f
                  : ((target_tris >= 2500) ? 16.0f
                  : ((target_tris >= 800) ? 8.0f
                  : ((target_tris >= 250) ? 4.0f : 2.0f)));
    bool use_n_sec = (target_tris >= 400);

    ClusteringPassOut best;
    double best_score = std::numeric_limits<double>::max();
    for (int iter = 0; iter < 5; ++iter) {
        ClusteringPassOut cur = run_clustering_pass(
            verts, smooth_norms, uvs, uvs1, n_verts,
            use_uv, use_uv1, minx, miny, minz, cell_size, uv_bins, use_n_sec
        );
        if (cur.n_tris_out > 0 && cur.n_tris_out < n_tris) {
            const double cur_ratio = static_cast<double>(cur.n_tris_out) / static_cast<double>(target_tris);
            const double score = (cur_ratio >= 1.0) ? cur_ratio : (1.15 / std::max(cur_ratio, 0.05));
            if (best.n_tris_out == 0 || score < best_score) {
                best = std::move(cur);
                best_score = score;
            }
            if (cur_ratio >= 0.55 && cur_ratio <= 1.25) {
                break;
            }
            if (iter >= 2 && cur_ratio > 1.5) {
                uv_bins = std::max(1.0f, uv_bins * 0.5f);
                if (iter >= 3 && cur_ratio > 2.0) {
                    use_n_sec = false;
                }
            }
            // Adjust cell size proportionally with sqrt(cur_ratio)
            const double adj = std::clamp(std::sqrt(cur_ratio), 0.35, 3.2);
            cell_size = static_cast<float>(std::max(1e-6, static_cast<double>(cell_size) * adj));
        } else if (cur.n_tris_out == 0) {
            cell_size *= 0.4f;
        } else {
            uv_bins = std::max(1.0f, uv_bins * 0.5f);
            cell_size *= 1.8f;
        }
    }

    if (best.n_tris_out == 0 || best.n_tris_out >= n_tris) {
        return false;
    }

    const size_t out_tris = best.n_tris_out;
    const size_t out_n_verts = out_tris * 3;
    const size_t n_clusters = best.cluster_pts.size() / 3;

    out.pts = std::move(best.cluster_pts);
    out.tri_idx = std::move(best.tri_idx);
    out.final_tris = out_tris;
    out.applied = true;

    out.verts.resize(out_n_verts * 3);
    out.uvs.resize(out_n_verts * 2);
    if (use_uv1) {
        out.uvs1.resize(out_n_verts * 2);
    }

    float ominx = std::numeric_limits<float>::max();
    float ominy = std::numeric_limits<float>::max();
    float ominz = std::numeric_limits<float>::max();
    float omaxx = -std::numeric_limits<float>::max();
    float omaxy = -std::numeric_limits<float>::max();
    float omaxz = -std::numeric_limits<float>::max();

    for (size_t i = 0; i < out_n_verts; ++i) {
        const size_t cid = static_cast<size_t>(out.tri_idx[i]);
        const float px = out.pts[cid * 3];
        const float py = out.pts[cid * 3 + 1];
        const float pz = out.pts[cid * 3 + 2];
        out.verts[i * 3]     = px;
        out.verts[i * 3 + 1] = py;
        out.verts[i * 3 + 2] = pz;
        if (px < ominx) ominx = px;
        if (py < ominy) ominy = py;
        if (pz < ominz) ominz = pz;
        if (px > omaxx) omaxx = px;
        if (py > omaxy) omaxy = py;
        if (pz > omaxz) omaxz = pz;

        if (use_uv) {
            out.uvs[i * 2]     = best.cluster_uvs[cid * 2];
            out.uvs[i * 2 + 1] = best.cluster_uvs[cid * 2 + 1];
        } else {
            out.uvs[i * 2]     = px * 0.5f;
            out.uvs[i * 2 + 1] = py * 0.5f;
        }
        if (use_uv1) {
            out.uvs1[i * 2]     = best.cluster_uvs1[cid * 2];
            out.uvs1[i * 2 + 1] = best.cluster_uvs1[cid * 2 + 1];
        }
    }
    out.p_min[0] = ominx; out.p_min[1] = ominy; out.p_min[2] = ominz;
    out.p_max[0] = omaxx; out.p_max[1] = omaxy; out.p_max[2] = omaxz;

    // Triangle perimeter wireframe lines [out_tris * 6 * 3]
    out.wire_lines.resize(out_tris * 6 * 3);
    for (size_t t = 0; t < out_tris; ++t) {
        const float* p0 = &out.verts[(t * 3 + 0) * 3];
        const float* p1 = &out.verts[(t * 3 + 1) * 3];
        const float* p2 = &out.verts[(t * 3 + 2) * 3];
        float* dst = &out.wire_lines[t * 18];
        std::memcpy(dst + 0,  p0, 3 * sizeof(float));
        std::memcpy(dst + 3,  p1, 3 * sizeof(float));
        std::memcpy(dst + 6,  p1, 3 * sizeof(float));
        std::memcpy(dst + 9,  p2, 3 * sizeof(float));
        std::memcpy(dst + 12, p2, 3 * sizeof(float));
        std::memcpy(dst + 15, p0, 3 * sizeof(float));
    }

    // Recompute normals & tangents strictly using shared mesh_accel kernels
    std::vector<float> fn, v_norms_unit;
    uc_native::compute_tri_and_angle_normals_raw(
        out.pts.data(), n_clusters, out.tri_idx.data(), out_n_verts, is_left_handed,
        fn, out.flat_norms, v_norms_unit
    );

    out.smooth_norms.resize(out_n_verts * 3);
    for (size_t i = 0; i < out_n_verts; ++i) {
        const size_t cid = static_cast<size_t>(out.tri_idx[i]);
        float nx = v_norms_unit[cid * 3];
        float ny = v_norms_unit[cid * 3 + 1];
        float nz = v_norms_unit[cid * 3 + 2];
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
            nx = 0.0f; ny = 1.0f; nz = 0.0f;
        }
        out.smooth_norms[i * 3]     = nx;
        out.smooth_norms[i * 3 + 1] = ny;
        out.smooth_norms[i * 3 + 2] = nz;
    }

    uc_native::compute_welded_tangents_raw(
        out.verts.data(), out.uvs.data(), fn.data(), out.tri_idx.data(),
        out_n_verts, n_clusters,
        out.tangents, out.tangent_signs
    );

    // Guarantee 0 NaN/Inf on flat_norms & tangents
    for (size_t i = 0; i < out_n_verts; ++i) {
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(out.flat_norms[i * 3 + k])) {
                out.flat_norms[i * 3 + k] = (k == 1) ? 1.0f : 0.0f;
            }
            if (!std::isfinite(out.tangents[i * 3 + k])) {
                out.tangents[i * 3 + k] = (k == 0) ? 1.0f : 0.0f;
            }
        }
        if (!std::isfinite(out.tangent_signs[i])) {
            out.tangent_signs[i] = 1.0f;
        }
    }

    return true;
}

nb::dict decimate_mesh_arrays(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> smooth_norms,
    nb::object uvs_obj,
    nb::object uvs1_obj,
    bool has_authored_uvs,
    bool is_left_handed,
    size_t target_tris
) {
    if (verts.shape(1) != 3) {
        throw std::runtime_error("verts must have shape (N, 3)");
    }
    const size_t n_verts = verts.shape(0);
    const float* n_ptr = nullptr;
    if (smooth_norms.shape(0) == n_verts && smooth_norms.shape(1) == 3) {
        n_ptr = smooth_norms.data();
    }

    const float* uv_ptr = nullptr;
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> uv_arr;
    if (!uvs_obj.is_none()) {
        uv_arr = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(uvs_obj);
        if (uv_arr.shape(0) == n_verts && uv_arr.shape(1) == 2) {
            uv_ptr = uv_arr.data();
        }
    }

    const float* uv1_ptr = nullptr;
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> uv1_arr;
    if (!uvs1_obj.is_none()) {
        uv1_arr = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(uvs1_obj);
        if (uv1_arr.shape(0) == n_verts && uv1_arr.shape(1) == 2) {
            uv1_ptr = uv1_arr.data();
        }
    }

    DecimateResult res;
    const bool ok = decimate_triangulated_mesh(
        verts.data(), n_ptr, uv_ptr, uv1_ptr, n_verts,
        has_authored_uvs && (uv_ptr != nullptr), is_left_handed, target_tris, res
    );

    nb::dict out;
    out["applied"] = ok && res.applied;
    out["orig_tris"] = res.orig_tris;
    out["final_tris"] = res.final_tris;
    if (ok && res.applied) {
        const size_t ov = res.final_tris * 3;
        const size_t nw = res.wire_lines.size() / 3;
        out["verts"] = uc_native::make_owned_2d(std::move(res.verts), ov, 3);
        out["smooth_norms"] = uc_native::make_owned_2d(std::move(res.smooth_norms), ov, 3);
        out["flat_norms"] = uc_native::make_owned_2d(std::move(res.flat_norms), ov, 3);
        out["uvs"] = uc_native::make_owned_2d(std::move(res.uvs), ov, 2);
        if (!res.uvs1.empty()) {
            out["uvs1"] = uc_native::make_owned_2d(std::move(res.uvs1), ov, 2);
        } else {
            out["uvs1"] = nb::none();
        }
        out["tangents"] = uc_native::make_owned_2d(std::move(res.tangents), ov, 3);
        out["tangent_signs"] = uc_native::make_owned_1d(std::move(res.tangent_signs));
        out["wire_lines"] = uc_native::make_owned_2d(std::move(res.wire_lines), nw, 3);
        out["tri_idx"] = uc_native::make_owned_1d(std::move(res.tri_idx));
        out["pts"] = uc_native::make_owned_2d(std::move(res.pts), res.pts.size() / 3, 3);
    }
    return out;
}

}  // namespace uc_lod
