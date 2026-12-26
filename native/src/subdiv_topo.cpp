#include "native_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uc_native {

namespace {

inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

struct U64HashTable {
    std::vector<uint64_t> keys;
    std::vector<int32_t> vals;
    size_t mask = 0;

    explicit U64HashTable(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        keys.assign(cap, std::numeric_limits<uint64_t>::max());
        vals.assign(cap, -1);
        mask = cap - 1;
    }

    int32_t get_or_insert(uint64_t k, int32_t next_id, bool& inserted) {
        size_t idx = static_cast<size_t>(hash_u64(k)) & mask;
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) {
                inserted = false;
                return vals[idx];
            }
            if (cur == std::numeric_limits<uint64_t>::max()) {
                keys[idx] = k;
                vals[idx] = next_id;
                inserted = true;
                return next_id;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct UvWeldKey {
    int32_t v;
    int32_t ux;
    int32_t uy;
};

struct UvWeldTable {
    std::vector<UvWeldKey> keys;
    std::vector<int32_t> vals;
    std::vector<uint8_t> used;
    size_t mask = 0;

    explicit UvWeldTable(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        keys.resize(cap);
        vals.assign(cap, -1);
        used.assign(cap, 0);
        mask = cap - 1;
    }

    static inline uint64_t hash_key(int32_t v, int32_t ux, int32_t uy) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(v)) * 0x9e3779b97f4a7c15ull;
        h ^= hash_u64((static_cast<uint64_t>(static_cast<uint32_t>(ux)) << 32) | static_cast<uint32_t>(uy));
        return hash_u64(h);
    }

    int32_t get_or_insert(int32_t v, int32_t ux, int32_t uy, int32_t next_id, bool& inserted) {
        size_t idx = static_cast<size_t>(hash_key(v, ux, uy)) & mask;
        while (true) {
            if (!used[idx]) {
                used[idx] = 1;
                keys[idx] = {v, ux, uy};
                vals[idx] = next_id;
                inserted = true;
                return next_id;
            }
            const UvWeldKey& ck = keys[idx];
            if (ck.v == v && ck.ux == ux && ck.uy == uy) {
                inserted = false;
                return vals[idx];
            }
            idx = (idx + 1) & mask;
        }
    }
};

inline std::string to_lower_str(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

}  // namespace

nb::ndarray<nb::numpy, float> subdivide_fvar_uvs_cc(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> fv_uvs,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> face_ids,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> face_sizes,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> next_c,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> prev_c,
    bool catmull_clark,
    const std::string& fvar_linear_mode
) {
    if (fv_uvs.shape(1) != 2) {
        throw std::invalid_argument("subdivide_fvar_uvs_cc: fv_uvs must have shape (M, 2)");
    }
    const size_t m_corners = fv_uvs.shape(0);
    const size_t n_f = face_sizes.shape(0);
    if (indices.shape(0) != m_corners || face_ids.shape(0) != m_corners
        || next_c.shape(0) != m_corners || prev_c.shape(0) != m_corners) {
        throw std::invalid_argument("subdivide_fvar_uvs_cc: corner array lengths must match fv_uvs");
    }
    std::vector<float> out(m_corners * 8, 0.0f);  // (m_corners * 4, 2)
    if (m_corners == 0 || n_f == 0) {
        return make_owned_2d(std::move(out), m_corners * 4, 2);
    }

    const float* uv_p = fv_uvs.data();
    const int32_t* idx_p = indices.data();
    const int32_t* fid_p = face_ids.data();
    const int32_t* fsz_p = face_sizes.data();
    const int32_t* nxt_p = next_c.data();
    const int32_t* prv_p = prev_c.data();

    for (size_t f = 0; f < n_f; ++f) {
        if (fsz_p[f] <= 0) {
            throw std::invalid_argument("subdivide_fvar_uvs_cc: face_sizes must be positive");
        }
    }
    for (size_t c = 0; c < m_corners; ++c) {
        if (fid_p[c] < 0 || static_cast<size_t>(fid_p[c]) >= n_f
            || nxt_p[c] < 0 || static_cast<size_t>(nxt_p[c]) >= m_corners
            || prv_p[c] < 0 || static_cast<size_t>(prv_p[c]) >= m_corners
            || idx_p[c] < 0) {
            throw std::invalid_argument("subdivide_fvar_uvs_cc: corner index out of bounds");
        }
    }

    // Face-center UVs
    std::vector<double> u_f_sum(n_f * 2, 0.0);
    for (size_t c = 0; c < m_corners; ++c) {
        const int32_t f = fid_p[c];
        u_f_sum[f * 2]     += uv_p[c * 2];
        u_f_sum[f * 2 + 1] += uv_p[c * 2 + 1];
    }
    std::vector<float> u_f(n_f * 2, 0.0f);
    for (size_t f = 0; f < n_f; ++f) {
        const double inv_s = 1.0 / std::max(static_cast<double>(fsz_p[f]), 1.0);
        u_f[f * 2]     = static_cast<float>(u_f_sum[f * 2] * inv_s);
        u_f[f * 2 + 1] = static_cast<float>(u_f_sum[f * 2 + 1] * inv_s);
    }

    std::string mode = to_lower_str(fvar_linear_mode.empty() ? "cornersPlus1" : fvar_linear_mode);
    float* out_p = out.data();

    if (!catmull_clark || mode == "all") {
        const int64_t mc = static_cast<int64_t>(m_corners);
        #pragma omp parallel for schedule(static) if(mc >= 4096)
        for (int64_t c = 0; c < mc; ++c) {
            const int32_t nc = nxt_p[c];
            const int32_t pc = prv_p[c];
            const int32_t f = fid_p[c];
            const float u0 = uv_p[c * 2], v0 = uv_p[c * 2 + 1];
            const int64_t ob = c * 8;
            out_p[ob]     = u0;
            out_p[ob + 1] = v0;
            out_p[ob + 2] = 0.5f * (u0 + uv_p[nc * 2]);
            out_p[ob + 3] = 0.5f * (v0 + uv_p[nc * 2 + 1]);
            out_p[ob + 4] = u_f[f * 2];
            out_p[ob + 5] = u_f[f * 2 + 1];
            out_p[ob + 6] = 0.5f * (u0 + uv_p[pc * 2]);
            out_p[ob + 7] = 0.5f * (v0 + uv_p[pc * 2 + 1]);
        }
        return make_owned_2d(std::move(out), m_corners * 4, 2);
    }

    // 1. Weld corners sharing BOTH 3D vertex ID and quantized UV coordinate (preserves seams)
    UvWeldTable weld_tbl(m_corners);
    std::vector<int32_t> uv_v_idx(m_corners);
    std::vector<float> uv_pts;
    uv_pts.reserve(m_corners * 2);
    int32_t n_uv = 0;

    for (size_t c = 0; c < m_corners; ++c) {
        const int32_t vid = idx_p[c];
        const float u = uv_p[c * 2];
        const float v = uv_p[c * 2 + 1];
        const int32_t ux = static_cast<int32_t>(std::llround(static_cast<double>(u) * 10000.0));
        const int32_t uy = static_cast<int32_t>(std::llround(static_cast<double>(v) * 10000.0));
        bool inserted = false;
        int32_t id = weld_tbl.get_or_insert(vid, ux, uy, n_uv, inserted);
        if (inserted) {
            uv_pts.push_back(u);
            uv_pts.push_back(v);
            ++n_uv;
        }
        uv_v_idx[c] = id;
    }

    // 2. Deduplicate UV edges
    U64HashTable edge_tbl(m_corners);
    std::vector<int32_t> inv_uv_e(m_corners);
    std::vector<int32_t> uv_eu;
    std::vector<int32_t> uv_ev;
    std::vector<int32_t> first_e;
    std::vector<int32_t> uv_e_cnt;
    uv_eu.reserve(m_corners);
    uv_ev.reserve(m_corners);
    first_e.reserve(m_corners);
    uv_e_cnt.reserve(m_corners);
    int32_t n_uv_e = 0;

    for (size_t c = 0; c < m_corners; ++c) {
        const int32_t a = uv_v_idx[c];
        const int32_t b = uv_v_idx[nxt_p[c]];
        const uint64_t emin = static_cast<uint64_t>(std::min(a, b));
        const uint64_t emax = static_cast<uint64_t>(std::max(a, b));
        const uint64_t key = (emin << 32) | emax;
        bool inserted = false;
        const int32_t eid = edge_tbl.get_or_insert(key, n_uv_e, inserted);
        if (inserted) {
            uv_eu.push_back(static_cast<int32_t>(emin));
            uv_ev.push_back(static_cast<int32_t>(emax));
            first_e.push_back(static_cast<int32_t>(c));
            uv_e_cnt.push_back(0);
            ++n_uv_e;
        }
        inv_uv_e[c] = eid;
        uv_e_cnt[eid]++;
    }

    // 3. UV edge points
    std::vector<double> e_sum(static_cast<size_t>(n_uv_e) * 2, 0.0);
    for (size_t c = 0; c < m_corners; ++c) {
        const int32_t eid = inv_uv_e[c];
        const int32_t a = uv_v_idx[c];
        const int32_t b = uv_v_idx[nxt_p[c]];
        const int32_t f = fid_p[c];
        const double mid_u = 0.5 * (uv_pts[a * 2] + uv_pts[b * 2]);
        const double mid_v = 0.5 * (uv_pts[a * 2 + 1] + uv_pts[b * 2 + 1]);
        e_sum[eid * 2]     += 0.5 * (mid_u + u_f[f * 2]);
        e_sum[eid * 2 + 1] += 0.5 * (mid_v + u_f[f * 2 + 1]);
    }

    std::vector<float> uv_e_pts(static_cast<size_t>(n_uv_e) * 2);
    std::vector<uint8_t> uv_non_man(static_cast<size_t>(n_uv), 0);
    for (int32_t e = 0; e < n_uv_e; ++e) {
        const int32_t cnt = uv_e_cnt[e];
        if (cnt != 2) {
            const int32_t fc = first_e[e];
            const int32_t a = uv_v_idx[fc];
            const int32_t b = uv_v_idx[nxt_p[fc]];
            uv_e_pts[e * 2]     = 0.5f * (uv_pts[a * 2] + uv_pts[b * 2]);
            uv_e_pts[e * 2 + 1] = 0.5f * (uv_pts[a * 2 + 1] + uv_pts[b * 2 + 1]);
            uv_non_man[uv_eu[e]] = 1;
            uv_non_man[uv_ev[e]] = 1;
        } else {
            uv_e_pts[e * 2]     = static_cast<float>(e_sum[e * 2] * 0.5);
            uv_e_pts[e * 2 + 1] = static_cast<float>(e_sum[e * 2 + 1] * 0.5);
        }
    }

    // 4. Catmull-Clark smoothed UV vertices + boundary/corner rules
    std::vector<float> uv_sm = uv_pts;
    std::vector<int32_t> uv_val_f(n_uv, 0);
    std::vector<int32_t> uv_edge_val(n_uv, 0);
    std::vector<double> F_sum(static_cast<size_t>(n_uv) * 2, 0.0);
    std::vector<double> R_sum(static_cast<size_t>(n_uv) * 2, 0.0);

    for (size_t c = 0; c < m_corners; ++c) {
        const int32_t uv = uv_v_idx[c];
        const int32_t f = fid_p[c];
        uv_val_f[uv]++;
        F_sum[uv * 2]     += u_f[f * 2];
        F_sum[uv * 2 + 1] += u_f[f * 2 + 1];
    }
    for (int32_t e = 0; e < n_uv_e; ++e) {
        const int32_t u = uv_eu[e];
        const int32_t v = uv_ev[e];
        uv_edge_val[u]++;
        uv_edge_val[v]++;
        const double mu = 0.5 * (uv_pts[u * 2] + uv_pts[v * 2]);
        const double mv = 0.5 * (uv_pts[u * 2 + 1] + uv_pts[v * 2 + 1]);
        R_sum[u * 2] += mu; R_sum[u * 2 + 1] += mv;
        R_sum[v * 2] += mu; R_sum[v * 2 + 1] += mv;
    }

    for (int32_t uv = 0; uv < n_uv; ++uv) {
        const int32_t ev = uv_edge_val[uv];
        if (ev >= 3 && uv_val_f[uv] == ev && !uv_non_man[uv]) {
            const float n = static_cast<float>(ev);
            const float inv_n = 1.0f / n;
            const float fu = static_cast<float>(F_sum[uv * 2]) * inv_n;
            const float fv = static_cast<float>(F_sum[uv * 2 + 1]) * inv_n;
            const float ru = static_cast<float>(R_sum[uv * 2]) * inv_n;
            const float rv = static_cast<float>(R_sum[uv * 2 + 1]) * inv_n;
            uv_sm[uv * 2]     = (fu + 2.0f * ru + (n - 3.0f) * uv_pts[uv * 2]) * inv_n;
            uv_sm[uv * 2 + 1] = (fv + 2.0f * rv + (n - 3.0f) * uv_pts[uv * 2 + 1]) * inv_n;
        }
    }

    if (mode != "boundaries") {
        std::vector<int32_t> bnd_deg(n_uv, 0);
        std::vector<double> nbr_sum(static_cast<size_t>(n_uv) * 2, 0.0);
        std::vector<double> dir_sum(static_cast<size_t>(n_uv) * 2, 0.0);
        bool any_bnd = false;

        for (int32_t e = 0; e < n_uv_e; ++e) {
            if (uv_e_cnt[e] == 1) {
                any_bnd = true;
                const int32_t u = uv_eu[e];
                const int32_t v = uv_ev[e];
                bnd_deg[u]++;
                bnd_deg[v]++;
                nbr_sum[u * 2] += uv_pts[v * 2]; nbr_sum[u * 2 + 1] += uv_pts[v * 2 + 1];
                nbr_sum[v * 2] += uv_pts[u * 2]; nbr_sum[v * 2 + 1] += uv_pts[u * 2 + 1];
                if (mode == "cornersplus1") {
                    const double dx = uv_pts[v * 2] - uv_pts[u * 2];
                    const double dy = uv_pts[v * 2 + 1] - uv_pts[u * 2 + 1];
                    const double dl = std::max(std::sqrt(dx * dx + dy * dy), 1e-8);
                    const double ux = dx / dl, uy = dy / dl;
                    dir_sum[u * 2] += ux; dir_sum[u * 2 + 1] += uy;
                    dir_sum[v * 2] -= ux; dir_sum[v * 2 + 1] -= uy;
                }
            }
        }
        if (any_bnd) {
            const bool check_val = (mode == "cornersplus1" || mode == "cornersonly");
            const bool check_dir = (mode == "cornersplus1");
            for (int32_t uv = 0; uv < n_uv; ++uv) {
                if (bnd_deg[uv] == 2) {
                    if (check_val && uv_edge_val[uv] < 3) continue;
                    if (check_dir) {
                        const double dx = dir_sum[uv * 2];
                        const double dy = dir_sum[uv * 2 + 1];
                        if (dx * dx + dy * dy >= 1.0) continue;
                    }
                    uv_sm[uv * 2]     = 0.75f * uv_pts[uv * 2]     + 0.125f * static_cast<float>(nbr_sum[uv * 2]);
                    uv_sm[uv * 2 + 1] = 0.75f * uv_pts[uv * 2 + 1] + 0.125f * static_cast<float>(nbr_sum[uv * 2 + 1]);
                }
            }
        }
    }

    // 5. Output 4 split UV corners per input corner
    const int64_t mc = static_cast<int64_t>(m_corners);
    #pragma omp parallel for schedule(static) if(mc >= 4096)
    for (int64_t c = 0; c < mc; ++c) {
        const int32_t uv = uv_v_idx[c];
        const int32_t en = inv_uv_e[c];
        const int32_t ep = inv_uv_e[prv_p[c]];
        const int32_t f = fid_p[c];
        const int64_t ob = c * 8;
        out_p[ob]     = uv_sm[uv * 2];
        out_p[ob + 1] = uv_sm[uv * 2 + 1];
        out_p[ob + 2] = uv_e_pts[en * 2];
        out_p[ob + 3] = uv_e_pts[en * 2 + 1];
        out_p[ob + 4] = u_f[f * 2];
        out_p[ob + 5] = u_f[f * 2 + 1];
        out_p[ob + 6] = uv_e_pts[ep * 2];
        out_p[ob + 7] = uv_e_pts[ep * 2 + 1];
    }
    return make_owned_2d(std::move(out), m_corners * 4, 2);
}

std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, int32_t>,
    int32_t,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, uint8_t>,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>
> subdivide_quads_cc(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> pts,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> quads,
    bool catmull_clark,
    const std::string& interpolate_boundary
) {
    if (pts.shape(1) != 3 || quads.shape(1) != 4) {
        throw std::invalid_argument("subdivide_quads_cc: expected pts (V, 3) and quads (F, 4)");
    }
    const int32_t n_v = static_cast<int32_t>(pts.shape(0));
    const int32_t n_f = static_cast<int32_t>(quads.shape(0));
    const float* p_p = pts.data();
    const int32_t* q_p = quads.data();

    for (int32_t f = 0; f < n_f; ++f) {
        for (int s = 0; s < 4; ++s) {
            const int32_t vi = q_p[f * 4 + s];
            if (vi < 0 || vi >= n_v) {
                throw std::invalid_argument("subdivide_quads_cc: quad vertex index out of bounds [0, n_v)");
            }
        }
    }

    // 1. Face centers (parallel)
    std::vector<float> f_pts(static_cast<size_t>(n_f) * 3);
    const int64_t nf64 = static_cast<int64_t>(n_f);
    #pragma omp parallel for schedule(static) if(nf64 >= 2048)
    for (int64_t f = 0; f < nf64; ++f) {
        const int32_t i0 = q_p[f * 4], i1 = q_p[f * 4 + 1], i2 = q_p[f * 4 + 2], i3 = q_p[f * 4 + 3];
        f_pts[f * 3]     = 0.25f * (p_p[i0 * 3]     + p_p[i1 * 3]     + p_p[i2 * 3]     + p_p[i3 * 3]);
        f_pts[f * 3 + 1] = 0.25f * (p_p[i0 * 3 + 1] + p_p[i1 * 3 + 1] + p_p[i2 * 3 + 1] + p_p[i3 * 3 + 1]);
        f_pts[f * 3 + 2] = 0.25f * (p_p[i0 * 3 + 2] + p_p[i1 * 3 + 2] + p_p[i2 * 3 + 2] + p_p[i3 * 3 + 2]);
    }

    // 2. Deduplicate undirected edges matching Python's vstacked edge order:
    //    [0..n_f): (q0,q1), [n_f..2*n_f): (q1,q2), [2*n_f..3*n_f): (q2,q3), [3*n_f..4*n_f): (q3,q0)
    const size_t total_he = static_cast<size_t>(n_f) * 4;
    U64HashTable edge_tbl(total_he);
    std::vector<int32_t> inv_edge(total_he);
    std::vector<int32_t> e_cnt;
    std::vector<int32_t> first_occ;
    std::vector<int32_t> eu;
    std::vector<int32_t> ev;
    e_cnt.reserve(total_he);
    first_occ.reserve(total_he);
    eu.reserve(total_he);
    ev.reserve(total_he);
    int32_t n_e = 0;

    for (int s = 0; s < 4; ++s) {
        const int s_next = (s + 1) & 3;
        for (int32_t f = 0; f < n_f; ++f) {
            const int32_t a = q_p[f * 4 + s];
            const int32_t b = q_p[f * 4 + s_next];
            const int32_t emin = std::min(a, b);
            const int32_t emax = std::max(a, b);
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(emin)) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(emax));
            bool inserted = false;
            const int32_t eid = edge_tbl.get_or_insert(key, n_e, inserted);
            const int32_t he_idx = s * n_f + f;
            if (inserted) {
                eu.push_back(emin);
                ev.push_back(emax);
                first_occ.push_back(he_idx);
                e_cnt.push_back(0);
                ++n_e;
            }
            inv_edge[he_idx] = eid;
            e_cnt[eid]++;
        }
    }

    // Sort unique edges by (emin, emax) key to preserve deterministic index parity with np.unique
    if (n_e > 1) {
        std::vector<int32_t> perm(n_e);
        for (int32_t i = 0; i < n_e; ++i) perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) {
            if (eu[a] != eu[b]) return eu[a] < eu[b];
            return ev[a] < ev[b];
        });
        std::vector<int32_t> remap(n_e);
        std::vector<int32_t> s_eu(n_e), s_ev(n_e), s_fo(n_e), s_cnt(n_e);
        for (int32_t i = 0; i < n_e; ++i) {
            const int32_t o = perm[i];
            remap[o] = i;
            s_eu[i] = eu[o];
            s_ev[i] = ev[o];
            s_fo[i] = first_occ[o];
            s_cnt[i] = e_cnt[o];
        }
        eu.swap(s_eu);
        ev.swap(s_ev);
        first_occ.swap(s_fo);
        e_cnt.swap(s_cnt);
        for (size_t h = 0; h < total_he; ++h) {
            inv_edge[h] = remap[inv_edge[h]];
        }
    }

    // 3. Allocate new_pts = [v_sm (n_v), f_pts (n_f), e_pts (n_e)]
    const int32_t n_out_pts = n_v + n_f + n_e;
    std::vector<float> new_pts(static_cast<size_t>(n_out_pts) * 3);
    float* v_sm = new_pts.data();
    float* f_dst = new_pts.data() + static_cast<size_t>(n_v) * 3;
    float* e_pts = f_dst + static_cast<size_t>(n_f) * 3;
    std::memcpy(v_sm, p_p, static_cast<size_t>(n_v) * 3 * sizeof(float));
    std::memcpy(f_dst, f_pts.data(), static_cast<size_t>(n_f) * 3 * sizeof(float));

    std::vector<uint8_t> bnd(static_cast<size_t>(n_e), 0);

    if (catmull_clark) {
        // Vertex smoothing accumulators F_sum, R_sum, valence
        std::vector<int32_t> val(n_v, 0);
        std::vector<double> F_sum(static_cast<size_t>(n_v) * 3, 0.0);
        std::vector<double> R_sum(static_cast<size_t>(n_v) * 3, 0.0);
        for (int32_t f = 0; f < n_f; ++f) {
            const int32_t q[4] = {q_p[f * 4], q_p[f * 4 + 1], q_p[f * 4 + 2], q_p[f * 4 + 3]};
            const float fx = f_pts[f * 3], fy = f_pts[f * 3 + 1], fz = f_pts[f * 3 + 2];
            for (int c = 0; c < 4; ++c) {
                const int32_t vc = q[c];
                const int32_t vp = q[(c + 3) & 3];
                const int32_t vn = q[(c + 1) & 3];
                val[vc]++;
                F_sum[vc * 3]     += fx;
                F_sum[vc * 3 + 1] += fy;
                F_sum[vc * 3 + 2] += fz;
                // 0.5 * (e_prev + e_next) = 0.5 * p[vc] + 0.25 * (p[vp] + p[vn])
                R_sum[vc * 3]     += 0.5 * p_p[vc * 3]     + 0.25 * (p_p[vp * 3]     + p_p[vn * 3]);
                R_sum[vc * 3 + 1] += 0.5 * p_p[vc * 3 + 1] + 0.25 * (p_p[vp * 3 + 1] + p_p[vn * 3 + 1]);
                R_sum[vc * 3 + 2] += 0.5 * p_p[vc * 3 + 2] + 0.25 * (p_p[vp * 3 + 2] + p_p[vn * 3 + 2]);
            }
        }
        const int64_t nv64 = static_cast<int64_t>(n_v);
        #pragma omp parallel for schedule(static) if(nv64 >= 2048)
        for (int64_t v = 0; v < nv64; ++v) {
            const int32_t vl = val[v];
            if (vl >= 3) {
                const float n = static_cast<float>(vl);
                const float inv_n = 1.0f / n;
                for (int k = 0; k < 3; ++k) {
                    const float fa = static_cast<float>(F_sum[v * 3 + k]) * inv_n;
                    const float ra = static_cast<float>(R_sum[v * 3 + k]) * inv_n;
                    v_sm[v * 3 + k] = (fa + 2.0f * ra + (n - 3.0f) * p_p[v * 3 + k]) * inv_n;
                }
            }
        }

        // Edge points
        std::vector<double> e_sum(static_cast<size_t>(n_e) * 3, 0.0);
        for (int s = 0; s < 4; ++s) {
            const int s_next = (s + 1) & 3;
            for (int32_t f = 0; f < n_f; ++f) {
                const int32_t eid = inv_edge[s * n_f + f];
                const int32_t a = q_p[f * 4 + s];
                const int32_t b = q_p[f * 4 + s_next];
                for (int k = 0; k < 3; ++k) {
                    const double mid = 0.5 * (p_p[a * 3 + k] + p_p[b * 3 + k]);
                    e_sum[eid * 3 + k] += 0.5 * (mid + f_pts[f * 3 + k]);
                }
            }
        }

        std::vector<int32_t> edge_val(n_v, 0);
        std::vector<int32_t> bnd_deg(n_v, 0);
        std::vector<double> bnd_sum(static_cast<size_t>(n_v) * 3, 0.0);
        bool any_bnd = false;

        for (int32_t e = 0; e < n_e; ++e) {
            const int32_t u = eu[e], v = ev[e];
            edge_val[u]++;
            edge_val[v]++;
            const int32_t cnt = e_cnt[e];
            if (cnt == 1) {
                bnd[e] = 1;
                any_bnd = true;
                bnd_deg[u]++;
                bnd_deg[v]++;
                for (int k = 0; k < 3; ++k) {
                    e_pts[e * 3 + k] = 0.5f * (p_p[u * 3 + k] + p_p[v * 3 + k]);
                    bnd_sum[u * 3 + k] += p_p[v * 3 + k];
                    bnd_sum[v * 3 + k] += p_p[u * 3 + k];
                }
            } else {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                for (int k = 0; k < 3; ++k) {
                    e_pts[e * 3 + k] = static_cast<float>(e_sum[e * 3 + k]) * inv_c;
                }
            }
        }

        if (any_bnd) {
            const std::string ib = to_lower_str(interpolate_boundary.empty() ? "edgeAndCorner" : interpolate_boundary);
            for (int32_t v = 0; v < n_v; ++v) {
                if (bnd_deg[v] <= 0) continue;
                if (ib == "none") {
                    for (int k = 0; k < 3; ++k) v_sm[v * 3 + k] = p_p[v * 3 + k];
                } else {
                    const bool smooth = (bnd_deg[v] == 2) && (ib != "edgeandcorner" || edge_val[v] >= 3);
                    if (smooth) {
                        for (int k = 0; k < 3; ++k) {
                            v_sm[v * 3 + k] = 0.75f * p_p[v * 3 + k] + 0.125f * static_cast<float>(bnd_sum[v * 3 + k]);
                        }
                    } else {
                        for (int k = 0; k < 3; ++k) v_sm[v * 3 + k] = p_p[v * 3 + k];
                    }
                }
            }
        }
    } else {
        const int64_t ne64 = static_cast<int64_t>(n_e);
        #pragma omp parallel for schedule(static) if(ne64 >= 2048)
        for (int64_t e = 0; e < ne64; ++e) {
            const int32_t u = eu[e], v = ev[e];
            for (int k = 0; k < 3; ++k) {
                e_pts[e * 3 + k] = 0.5f * (p_p[u * 3 + k] + p_p[v * 3 + k]);
            }
        }
    }

    // 4. Build 4*n_f child quads matching Python order [sub_q0, sub_q1, sub_q2, sub_q3]
    const int32_t e_base = n_v + n_f;
    std::vector<int32_t> new_quads(static_cast<size_t>(n_f) * 16);
    int32_t* nq_p = new_quads.data();
    #pragma omp parallel for schedule(static) if(nf64 >= 2048)
    for (int64_t f = 0; f < nf64; ++f) {
        const int32_t q0 = q_p[f * 4], q1 = q_p[f * 4 + 1], q2 = q_p[f * 4 + 2], q3 = q_p[f * 4 + 3];
        const int32_t fi = n_v + static_cast<int32_t>(f);
        const int32_t ei01 = e_base + inv_edge[f];
        const int32_t ei12 = e_base + inv_edge[nf64 + f];
        const int32_t ei23 = e_base + inv_edge[2 * nf64 + f];
        const int32_t ei30 = e_base + inv_edge[3 * nf64 + f];

        const int64_t b0 = f * 4;
        nq_p[b0] = q0; nq_p[b0 + 1] = ei01; nq_p[b0 + 2] = fi; nq_p[b0 + 3] = ei30;
        const int64_t b1 = (nf64 + f) * 4;
        nq_p[b1] = ei01; nq_p[b1 + 1] = q1; nq_p[b1 + 2] = ei12; nq_p[b1 + 3] = fi;
        const int64_t b2 = (2 * nf64 + f) * 4;
        nq_p[b2] = fi; nq_p[b2 + 1] = ei12; nq_p[b2 + 2] = q2; nq_p[b2 + 3] = ei23;
        const int64_t b3 = (3 * nf64 + f) * 4;
        nq_p[b3] = ei30; nq_p[b3 + 1] = fi; nq_p[b3 + 2] = ei23; nq_p[b3 + 3] = q3;
    }

    return {
        make_owned_2d(std::move(new_pts), static_cast<size_t>(n_out_pts), 3),
        make_owned_2d(std::move(new_quads), static_cast<size_t>(n_f) * 4, 4),
        n_e,
        make_owned_1d(std::move(inv_edge)),
        make_owned_1d(std::move(e_cnt)),
        make_owned_1d(std::move(bnd)),
        make_owned_1d(std::move(first_occ)),
        make_owned_1d(std::move(eu)),
        make_owned_1d(std::move(ev)),
    };
}

}  // namespace uc_native
