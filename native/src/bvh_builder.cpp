#include "native_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uc_native {

namespace {

inline uint64_t expand_bits_17(uint32_t v) {
    // Spread 17 bits into positions 0, 3, 6, ..., 48
    uint64_t x = v & 0x1FFFFu;
    x = (x | (x << 32)) & 0x1F00000000FFFFull;
    x = (x | (x << 16)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

inline uint64_t morton51(uint32_t qx, uint32_t qy, uint32_t qz) {
    return expand_bits_17(qx) | (expand_bits_17(qy) << 1) | (expand_bits_17(qz) << 2);
}

void radix_sort_pairs(std::vector<uint64_t>& keys, std::vector<int32_t>& vals) {
    const size_t n = keys.size();
    if (n <= 1) return;
    if (n <= 256) {
        std::vector<int32_t> perm(n);
        for (size_t i = 0; i < n; ++i) perm[i] = static_cast<int32_t>(i);
        std::sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) {
            return keys[a] < keys[b];
        });
        std::vector<uint64_t> tk(n);
        std::vector<int32_t> tv(n);
        for (size_t i = 0; i < n; ++i) {
            tk[i] = keys[perm[i]];
            tv[i] = vals[perm[i]];
        }
        keys.swap(tk);
        vals.swap(tv);
        return;
    }

    // 7 passes of 8-bit LSD radix sort cover 56 bits (all 51 Morton bits!)
    std::vector<uint64_t> tmp_k(n);
    std::vector<int32_t> tmp_v(n);
    uint64_t* src_k = keys.data();
    int32_t* src_v = vals.data();
    uint64_t* dst_k = tmp_k.data();
    int32_t* dst_v = tmp_v.data();

    for (int pass = 0; pass < 7; ++pass) {
        const int shift = pass * 8;
        size_t counts[256] = {};
        for (size_t i = 0; i < n; ++i) {
            counts[(src_k[i] >> shift) & 0xFFu]++;
        }
        size_t offsets[256];
        size_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            offsets[b] = sum;
            sum += counts[b];
        }
        for (size_t i = 0; i < n; ++i) {
            uint8_t bucket = static_cast<uint8_t>((src_k[i] >> shift) & 0xFFu);
            size_t pos = offsets[bucket]++;
            dst_k[pos] = src_k[i];
            dst_v[pos] = src_v[i];
        }
        std::swap(src_k, dst_k);
        std::swap(src_v, dst_v);
    }
    if (src_k != keys.data()) {
        keys.swap(tmp_k);
        vals.swap(tmp_v);
    }
}

}  // namespace

std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>
> compute_tri_aabbs(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts
) {
    if (verts.shape(1) != 3) {
        throw std::invalid_argument("compute_tri_aabbs: verts must have shape (N, 3)");
    }
    const size_t n_verts = verts.shape(0);
    const size_t n_tris = n_verts / 3;
    std::vector<float> tri_mins(n_tris * 3);
    std::vector<float> tri_maxs(n_tris * 3);
    std::vector<float> tri_cents(n_tris * 3);

    const float* v_ptr = verts.data();
    float* min_ptr = tri_mins.data();
    float* max_ptr = tri_maxs.data();
    float* cen_ptr = tri_cents.data();

    const int64_t nt_i64 = static_cast<int64_t>(n_tris);
    #pragma omp parallel for schedule(static) if(nt_i64 >= 2048)
    for (int64_t t = 0; t < nt_i64; ++t) {
        const int64_t b = t * 9;
        const float x0 = v_ptr[b],     y0 = v_ptr[b + 1], z0 = v_ptr[b + 2];
        const float x1 = v_ptr[b + 3], y1 = v_ptr[b + 4], z1 = v_ptr[b + 5];
        const float x2 = v_ptr[b + 6], y2 = v_ptr[b + 7], z2 = v_ptr[b + 8];

        const float minx = std::min(x0, std::min(x1, x2)) - 1e-4f;
        const float miny = std::min(y0, std::min(y1, y2)) - 1e-4f;
        const float minz = std::min(z0, std::min(z1, z2)) - 1e-4f;
        const float maxx = std::max(x0, std::max(x1, x2)) + 1e-4f;
        const float maxy = std::max(y0, std::max(y1, y2)) + 1e-4f;
        const float maxz = std::max(z0, std::max(z1, z2)) + 1e-4f;

        const int64_t tb = t * 3;
        min_ptr[tb] = minx; min_ptr[tb + 1] = miny; min_ptr[tb + 2] = minz;
        max_ptr[tb] = maxx; max_ptr[tb + 1] = maxy; max_ptr[tb + 2] = maxz;
        cen_ptr[tb]     = 0.5f * (minx + maxx);
        cen_ptr[tb + 1] = 0.5f * (miny + maxy);
        cen_ptr[tb + 2] = 0.5f * (minz + maxz);
    }

    return {
        make_owned_2d(std::move(tri_mins), n_tris, 3),
        make_owned_2d(std::move(tri_maxs), n_tris, 3),
        make_owned_2d(std::move(tri_cents), n_tris, 3),
    };
}

std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, int32_t>,
    int32_t,
    nb::ndarray<nb::numpy, int32_t>,
    std::vector<nb::ndarray<nb::numpy, int32_t>>
> build_lbvh_with_meta(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> tri_mins,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> tri_maxs,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> tri_cents,
    int32_t max_leaf
) {
    if (tri_mins.shape(1) != 3 || tri_maxs.shape(1) != 3 || tri_cents.shape(1) != 3) {
        throw std::invalid_argument("build_lbvh_with_meta: bounds/centroids must have shape (N, 3)");
    }
    if (tri_maxs.shape(0) != tri_mins.shape(0) || tri_cents.shape(0) != tri_mins.shape(0)) {
        throw std::invalid_argument("build_lbvh_with_meta: array lengths must match");
    }
    const int32_t num_tris = static_cast<int32_t>(tri_mins.shape(0));
    max_leaf = std::max<int32_t>(1, max_leaf);
    if (num_tris >= (1 << 23)) {
        throw std::runtime_error("build_lbvh_with_meta triangle count exceeds exact float32 node-index limit");
    }
    if (num_tris <= 0) {
        return {
            make_owned_2d(std::vector<float>{}, 0, 4),
            make_owned_1d(std::vector<int32_t>{}),
            0,
            make_owned_1d(std::vector<int32_t>{}),
            {},
        };
    }

    const float* tmin_p = tri_mins.data();
    const float* tmax_p = tri_maxs.data();
    const float* tcen_p = tri_cents.data();

    if (num_tris <= max_leaf) {
        float bmin[3] = {1e30f, 1e30f, 1e30f};
        float bmax[3] = {-1e30f, -1e30f, -1e30f};
        for (int32_t t = 0; t < num_tris; ++t) {
            for (int k = 0; k < 3; ++k) {
                bmin[k] = std::min(bmin[k], tmin_p[t * 3 + k]);
                bmax[k] = std::max(bmax[k], tmax_p[t * 3 + k]);
            }
        }
        std::vector<float> bvh(8);
        bvh[0] = bmin[0]; bvh[1] = bmin[1]; bvh[2] = bmin[2]; bvh[3] = 0.0f;
        bvh[4] = bmax[0]; bvh[5] = bmax[1]; bvh[6] = bmax[2]; bvh[7] = static_cast<float>(num_tris);
        std::vector<int32_t> order(num_tris);
        for (int32_t i = 0; i < num_tris; ++i) order[i] = i;
        std::vector<int32_t> lns = {0};
        return {
            make_owned_2d(std::move(bvh), 2, 4),
            make_owned_1d(std::move(order)),
            1,
            make_owned_1d(std::move(lns)),
            {},
        };
    }

    // 1. Centroid bounds (parallel per-thread reduction)
    int max_thr = 1;
    #ifdef _OPENMP
    max_thr = std::max(1, omp_get_max_threads());
    #endif
    std::vector<float> thr_min(max_thr * 3, 1e30f);
    std::vector<float> thr_max(max_thr * 3, -1e30f);

    const int64_t nt_i64 = static_cast<int64_t>(num_tris);
    #pragma omp parallel if(nt_i64 >= 4096)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        float lmin[3] = {1e30f, 1e30f, 1e30f};
        float lmax[3] = {-1e30f, -1e30f, -1e30f};
        #pragma omp for schedule(static) nowait
        for (int64_t t = 0; t < nt_i64; ++t) {
            const float cx = tcen_p[t * 3], cy = tcen_p[t * 3 + 1], cz = tcen_p[t * 3 + 2];
            lmin[0] = std::min(lmin[0], cx); lmin[1] = std::min(lmin[1], cy); lmin[2] = std::min(lmin[2], cz);
            lmax[0] = std::max(lmax[0], cx); lmax[1] = std::max(lmax[1], cy); lmax[2] = std::max(lmax[2], cz);
        }
        thr_min[tid * 3] = lmin[0]; thr_min[tid * 3 + 1] = lmin[1]; thr_min[tid * 3 + 2] = lmin[2];
        thr_max[tid * 3] = lmax[0]; thr_max[tid * 3 + 1] = lmax[1]; thr_max[tid * 3 + 2] = lmax[2];
    }
    float cmin[3] = {1e30f, 1e30f, 1e30f};
    float cmax[3] = {-1e30f, -1e30f, -1e30f};
    for (int t = 0; t < max_thr; ++t) {
        for (int k = 0; k < 3; ++k) {
            cmin[k] = std::min(cmin[k], thr_min[t * 3 + k]);
            cmax[k] = std::max(cmax[k], thr_max[t * 3 + k]);
        }
    }
    const float inv_ext[3] = {
        131071.0f / std::max(cmax[0] - cmin[0], 1e-6f),
        131071.0f / std::max(cmax[1] - cmin[1], 1e-6f),
        131071.0f / std::max(cmax[2] - cmin[2], 1e-6f),
    };

    // 2. 51-bit Morton codes + O(N) radix sort
    std::vector<uint64_t> codes(num_tris);
    std::vector<int32_t> order(num_tris);
    uint64_t* code_p = codes.data();
    int32_t* ord_p = order.data();

    #pragma omp parallel for schedule(static) if(nt_i64 >= 4096)
    for (int64_t t = 0; t < nt_i64; ++t) {
        const float nx = std::clamp((tcen_p[t * 3]     - cmin[0]) * inv_ext[0], 0.0f, 131070.99f);
        const float ny = std::clamp((tcen_p[t * 3 + 1] - cmin[1]) * inv_ext[1], 0.0f, 131070.99f);
        const float nz = std::clamp((tcen_p[t * 3 + 2] - cmin[2]) * inv_ext[2], 0.0f, 131070.99f);
        code_p[t] = morton51(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny), static_cast<uint32_t>(nz));
        ord_p[t] = static_cast<int32_t>(t);
    }
    radix_sort_pairs(codes, order);
    code_p = codes.data();
    ord_p = order.data();

    // 3. Top-down BFS binary radix/median split
    const int32_t max_nodes = std::max(1, 2 * num_tris);
    const int32_t max_depth = 28;
    std::vector<float> bvh(static_cast<size_t>(max_nodes) * 8);

    struct LevelRec {
        std::vector<int32_t> pn;
        std::vector<int32_t> ln;
        std::vector<int32_t> rn;
    };
    std::vector<LevelRec> levels;
    std::vector<int32_t> leaf_nids;
    std::vector<int32_t> leaf_starts;
    std::vector<int32_t> leaf_counts;
    leaf_nids.reserve(num_tris);
    leaf_starts.reserve(num_tris);
    leaf_counts.reserve(num_tris);

    struct Task { int32_t nid, st, en; };
    std::vector<Task> cur_tasks = {{0, 0, num_tris}};
    std::vector<Task> next_tasks;
    int32_t next_free_id = 1;
    int32_t depth = 0;

    while (!cur_tasks.empty()) {
        LevelRec lvl;
        next_tasks.clear();
        for (const Task& tk : cur_tasks) {
            const int32_t cnt = tk.en - tk.st;
            if (depth >= max_depth || cnt <= max_leaf) {
                bvh[tk.nid * 8 + 3] = static_cast<float>(tk.st);
                bvh[tk.nid * 8 + 7] = static_cast<float>(cnt);
                leaf_nids.push_back(tk.nid);
                leaf_starts.push_back(tk.st);
                leaf_counts.push_back(cnt);
            } else {
                const uint64_t cf = code_p[tk.st];
                const uint64_t cl = code_p[tk.en - 1];
                int32_t split = (tk.st + tk.en) >> 1;
                if (cf != cl) {
                    const uint64_t diff = cf ^ cl;
                    const int bit_pos = 63 - std::countl_zero(diff);
                    const uint64_t mask_b = 1ull << bit_pos;
                    const uint64_t target = (cf & (~((mask_b << 1) - 1ull))) | mask_b;
                    int32_t lo = tk.st, hi = tk.en;
                    while (lo < hi) {
                        int32_t mid = (lo + hi) >> 1;
                        if (code_p[mid] < target) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo > tk.st && lo < tk.en) {
                        split = lo;
                    }
                }
                const int32_t lid = next_free_id;
                const int32_t rid = next_free_id + 1;
                next_free_id += 2;
                bvh[tk.nid * 8 + 3] = static_cast<float>(lid);
                bvh[tk.nid * 8 + 7] = static_cast<float>(-rid);
                lvl.pn.push_back(tk.nid);
                lvl.ln.push_back(lid);
                lvl.rn.push_back(rid);
                next_tasks.push_back({lid, tk.st, split});
                next_tasks.push_back({rid, split, tk.en});
            }
        }
        if (!lvl.pn.empty()) {
            levels.push_back(std::move(lvl));
        }
        cur_tasks.swap(next_tasks);
        ++depth;
    }

    // 4. Parallel leaf AABB build
    const int64_t n_leaves = static_cast<int64_t>(leaf_nids.size());
    #pragma omp parallel for schedule(static) if(n_leaves >= 1024)
    for (int64_t i = 0; i < n_leaves; ++i) {
        const int32_t nid = leaf_nids[i];
        const int32_t st = leaf_starts[i];
        const int32_t cnt = leaf_counts[i];
        float bmin[3] = {1e30f, 1e30f, 1e30f};
        float bmax[3] = {-1e30f, -1e30f, -1e30f};
        for (int32_t j = 0; j < cnt; ++j) {
            const int32_t tri = ord_p[st + j];
            const int32_t tb = tri * 3;
            bmin[0] = std::min(bmin[0], tmin_p[tb]);
            bmin[1] = std::min(bmin[1], tmin_p[tb + 1]);
            bmin[2] = std::min(bmin[2], tmin_p[tb + 2]);
            bmax[0] = std::max(bmax[0], tmax_p[tb]);
            bmax[1] = std::max(bmax[1], tmax_p[tb + 1]);
            bmax[2] = std::max(bmax[2], tmax_p[tb + 2]);
        }
        const int64_t nb = static_cast<int64_t>(nid) * 8;
        bvh[nb]     = bmin[0]; bvh[nb + 1] = bmin[1]; bvh[nb + 2] = bmin[2];
        bvh[nb + 4] = bmax[0]; bvh[nb + 5] = bmax[1]; bvh[nb + 6] = bmax[2];
    }

    // 5. Bottom-up internal node AABB refit + build rev_levels output
    std::vector<nb::ndarray<nb::numpy, int32_t>> rev_levels;
    rev_levels.reserve(levels.size());
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        const int64_t n_lvl = static_cast<int64_t>(it->pn.size());
        const int32_t* pn_p = it->pn.data();
        const int32_t* ln_p = it->ln.data();
        const int32_t* rn_p = it->rn.data();
        #pragma omp parallel for schedule(static) if(n_lvl >= 1024)
        for (int64_t i = 0; i < n_lvl; ++i) {
            const int64_t pb = static_cast<int64_t>(pn_p[i]) * 8;
            const int64_t lb = static_cast<int64_t>(ln_p[i]) * 8;
            const int64_t rb = static_cast<int64_t>(rn_p[i]) * 8;
            bvh[pb]     = std::min(bvh[lb],     bvh[rb]);
            bvh[pb + 1] = std::min(bvh[lb + 1], bvh[rb + 1]);
            bvh[pb + 2] = std::min(bvh[lb + 2], bvh[rb + 2]);
            bvh[pb + 4] = std::max(bvh[lb + 4], bvh[rb + 4]);
            bvh[pb + 5] = std::max(bvh[lb + 5], bvh[rb + 5]);
            bvh[pb + 6] = std::max(bvh[lb + 6], bvh[rb + 6]);
        }
        rev_levels.push_back(make_owned_1d(std::move(it->pn)));
    }

    bvh.resize(static_cast<size_t>(next_free_id) * 8);
    return {
        make_owned_2d(std::move(bvh), static_cast<size_t>(next_free_id) * 2, 4),
        make_owned_1d(std::move(order)),
        next_free_id,
        make_owned_1d(std::move(leaf_nids)),
        std::move(rev_levels),
    };
}

}  // namespace uc_native
