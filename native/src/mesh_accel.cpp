#include "native_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uc_native {

void triangulate_mesh_raw(
    const int32_t* c_ptr,
    size_t n_faces,
    const int32_t* i_ptr,
    size_t n_indices,
    std::vector<int32_t>& tri_idx,
    std::vector<int32_t>& wire_idx,
    std::vector<int32_t>& fv_map
) {
    tri_idx.clear();
    wire_idx.clear();
    fv_map.clear();
    if (n_faces == 0 || n_indices == 0 || !c_ptr || !i_ptr) {
        return;
    }

    std::vector<int64_t> in_off(n_faces);
    std::vector<int64_t> tri_off(n_faces);
    std::vector<int64_t> wire_off(n_faces);

    int64_t cur_in = 0;
    int64_t cur_tri = 0;
    int64_t cur_wire = 0;
    for (size_t f = 0; f < n_faces; ++f) {
        const int64_t c = std::max<int64_t>(0, static_cast<int64_t>(c_ptr[f]));
        if (static_cast<uint64_t>(cur_in) > n_indices ||
            static_cast<uint64_t>(c) > (n_indices - static_cast<uint64_t>(cur_in))) {
            n_faces = f;
            break;
        }
        in_off[f] = cur_in;
        tri_off[f] = cur_tri;
        wire_off[f] = cur_wire;
        cur_in += c;
        if (c >= 3) {
            cur_tri += (c - 2) * 3;
            cur_wire += c * 2;
        }
    }

    if (n_faces == 0 || cur_tri == 0) {
        return;
    }

    tri_idx.assign(static_cast<size_t>(cur_tri), 0);
    wire_idx.assign(static_cast<size_t>(cur_wire), 0);
    fv_map.assign(static_cast<size_t>(cur_tri), 0);

    int32_t* tri_out = tri_idx.data();
    int32_t* wire_out = wire_idx.data();
    int32_t* fv_out = fv_map.data();

    const int64_t nf_i64 = static_cast<int64_t>(n_faces);
    #pragma omp parallel for schedule(static) if(nf_i64 >= 4096)
    for (int64_t f = 0; f < nf_i64; ++f) {
        const int64_t c = static_cast<int64_t>(c_ptr[f]);
        if (c < 3) continue;
        const int64_t io = in_off[f];
        if (io < 0 || static_cast<uint64_t>(io) + static_cast<uint64_t>(c) > n_indices) continue;

        const int64_t to = tri_off[f];
        const int64_t wo = wire_off[f];
        const int32_t v0 = i_ptr[io];

        for (int64_t k = 1; k < c - 1; ++k) {
            const int64_t base = to + (k - 1) * 3;
            tri_out[base]     = v0;
            tri_out[base + 1] = i_ptr[io + k];
            tri_out[base + 2] = i_ptr[io + k + 1];
            fv_out[base]      = static_cast<int32_t>(io);
            fv_out[base + 1]  = static_cast<int32_t>(io + k);
            fv_out[base + 2]  = static_cast<int32_t>(io + k + 1);
        }
        for (int64_t k = 0; k < c; ++k) {
            const int64_t wbase = wo + k * 2;
            wire_out[wbase]     = i_ptr[io + k];
            wire_out[wbase + 1] = i_ptr[io + ((k + 1) % c)];
        }
    }
}

std::tuple<
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>
> triangulate_mesh_arrays(
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indices
) {
    std::vector<int32_t> tri_idx, wire_idx, fv_map;
    triangulate_mesh_raw(
        counts.data(), counts.shape(0),
        indices.data(), indices.shape(0),
        tri_idx, wire_idx, fv_map
    );
    return {
        make_owned_1d(std::move(tri_idx)),
        make_owned_1d(std::move(wire_idx)),
        make_owned_1d(std::move(fv_map)),
    };
}

void compute_tri_and_angle_normals_raw(
    const float* p_ptr,
    size_t n_pts,
    const int32_t* t_ptr,
    size_t n_idx,
    bool is_left_handed,
    std::vector<float>& fn,
    std::vector<float>& flat_norms,
    std::vector<float>& v_norms_unit
) {
    const size_t n_tris = n_idx / 3;
    fn.assign(n_tris * 3, 0.0f);
    flat_norms.assign(n_tris * 9, 0.0f);
    v_norms_unit.assign(n_pts * 3, 0.0f);

    if (n_tris == 0 || n_pts == 0 || !p_ptr || !t_ptr) {
        return;
    }

    float* fn_ptr = fn.data();
    float* fl_ptr = flat_norms.data();
    const float flip = is_left_handed ? -1.0f : 1.0f;

    std::vector<double> corner_weights(n_tris * 3);
    double* cw_ptr = corner_weights.data();

    const int64_t nt_i64 = static_cast<int64_t>(n_tris);
    #pragma omp parallel for schedule(static) if(nt_i64 >= 2048)
    for (int64_t t = 0; t < nt_i64; ++t) {
        const int32_t i0 = t_ptr[t * 3];
        const int32_t i1 = t_ptr[t * 3 + 1];
        const int32_t i2 = t_ptr[t * 3 + 2];
        if (i0 < 0 || static_cast<size_t>(i0) >= n_pts
            || i1 < 0 || static_cast<size_t>(i1) >= n_pts
            || i2 < 0 || static_cast<size_t>(i2) >= n_pts) {
            const int64_t fb_off = t * 9;
            fl_ptr[fb_off + 2] = 1.0f;
            fl_ptr[fb_off + 5] = 1.0f;
            fl_ptr[fb_off + 8] = 1.0f;
            cw_ptr[t * 3] = 0.0;
            cw_ptr[t * 3 + 1] = 0.0;
            cw_ptr[t * 3 + 2] = 0.0;
            continue;
        }

        const float x0 = p_ptr[static_cast<size_t>(i0) * 3], y0 = p_ptr[static_cast<size_t>(i0) * 3 + 1], z0 = p_ptr[static_cast<size_t>(i0) * 3 + 2];
        const float x1 = p_ptr[static_cast<size_t>(i1) * 3], y1 = p_ptr[static_cast<size_t>(i1) * 3 + 1], z1 = p_ptr[static_cast<size_t>(i1) * 3 + 2];
        const float x2 = p_ptr[static_cast<size_t>(i2) * 3], y2 = p_ptr[static_cast<size_t>(i2) * 3 + 1], z2 = p_ptr[static_cast<size_t>(i2) * 3 + 2];

        const double e01x = x1 - x0, e01y = y1 - y0, e01z = z1 - z0;
        const double e02x = x2 - x0, e02y = y2 - y0, e02z = z2 - z0;
        const double e12x = x2 - x1, e12y = y2 - y1, e12z = z2 - z1;

        double nx = (e01y * e02z - e01z * e02y) * flip;
        double ny = (e01z * e02x - e01x * e02z) * flip;
        double nz = (e01x * e02y - e01y * e02x) * flip;
        double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        double inv_len = (len < 1e-12) ? 1.0 : (1.0 / len);

        const float fx = static_cast<float>(nx * inv_len);
        const float fy = static_cast<float>(ny * inv_len);
        const float fz = static_cast<float>(nz * inv_len);

        fn_ptr[t * 3] = fx; fn_ptr[t * 3 + 1] = fy; fn_ptr[t * 3 + 2] = fz;
        const int64_t fb = t * 9;
        fl_ptr[fb]     = fx; fl_ptr[fb + 1] = fy; fl_ptr[fb + 2] = fz;
        fl_ptr[fb + 3] = fx; fl_ptr[fb + 4] = fy; fl_ptr[fb + 5] = fz;
        fl_ptr[fb + 6] = fx; fl_ptr[fb + 7] = fy; fl_ptr[fb + 8] = fz;

        double l01 = std::sqrt(e01x * e01x + e01y * e01y + e01z * e01z);
        double l02 = std::sqrt(e02x * e02x + e02y * e02y + e02z * e02z);
        double l12 = std::sqrt(e12x * e12x + e12y * e12y + e12z * e12z);
        double il01 = (l01 < 1e-12) ? 1.0 : (1.0 / l01);
        double il02 = (l02 < 1e-12) ? 1.0 : (1.0 / l02);
        double il12 = (l12 < 1e-12) ? 1.0 : (1.0 / l12);

        double u01x = e01x * il01, u01y = e01y * il01, u01z = e01z * il01;
        double u02x = e02x * il02, u02y = e02y * il02, u02z = e02z * il02;
        double u12x = e12x * il12, u12y = e12y * il12, u12z = e12z * il12;

        double d0 = std::clamp(u01x * u02x + u01y * u02y + u01z * u02z, -1.0, 1.0);
        double d1 = std::clamp((-u01x) * u12x + (-u01y) * u12y + (-u01z) * u12z, -1.0, 1.0);
        double ang0 = std::acos(d0);
        double ang1 = std::acos(d1);
        double ang2 = std::max(3.14159265358979323846 - ang0 - ang1, 0.0);

        cw_ptr[t * 3] = ang0;
        cw_ptr[t * 3 + 1] = ang1;
        cw_ptr[t * 3 + 2] = ang2;
    }

    std::vector<double> acc(n_pts * 3, 0.0);
    for (size_t t = 0; t < n_tris; ++t) {
        const float fx = fn_ptr[t * 3], fy = fn_ptr[t * 3 + 1], fz = fn_ptr[t * 3 + 2];
        for (int c = 0; c < 3; ++c) {
            const int32_t vi = t_ptr[t * 3 + c];
            if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
                const double w = cw_ptr[t * 3 + c];
                acc[static_cast<size_t>(vi) * 3]     += fx * w;
                acc[static_cast<size_t>(vi) * 3 + 1] += fy * w;
                acc[static_cast<size_t>(vi) * 3 + 2] += fz * w;
            }
        }
    }

    bool any_bad = false;
    for (size_t v = 0; v < n_pts; ++v) {
        double ax = acc[v * 3], ay = acc[v * 3 + 1], az = acc[v * 3 + 2];
        double l = std::sqrt(ax * ax + ay * ay + az * az);
        if (l < 1e-8) {
            any_bad = true;
        } else {
            double il = 1.0 / l;
            v_norms_unit[v * 3]     = static_cast<float>(ax * il);
            v_norms_unit[v * 3 + 1] = static_cast<float>(ay * il);
            v_norms_unit[v * 3 + 2] = static_cast<float>(az * il);
        }
    }

    if (any_bad) {
        std::vector<double> fb(n_pts * 3, 0.0);
        for (size_t t = 0; t < n_tris; ++t) {
            const float fx = fn_ptr[t * 3], fy = fn_ptr[t * 3 + 1], fz = fn_ptr[t * 3 + 2];
            for (int c = 0; c < 3; ++c) {
                const int32_t vi = t_ptr[t * 3 + c];
                if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
                    fb[static_cast<size_t>(vi) * 3] += fx;
                    fb[static_cast<size_t>(vi) * 3 + 1] += fy;
                    fb[static_cast<size_t>(vi) * 3 + 2] += fz;
                }
            }
        }
        for (size_t v = 0; v < n_pts; ++v) {
            double ax = acc[v * 3], ay = acc[v * 3 + 1], az = acc[v * 3 + 2];
            double l = std::sqrt(ax * ax + ay * ay + az * az);
            if (l < 1e-8) {
                double fx = fb[v * 3], fy = fb[v * 3 + 1], fz = fb[v * 3 + 2];
                double fl = std::sqrt(fx * fx + fy * fy + fz * fz);
                double il = (fl < 1e-8) ? 1.0 : (1.0 / fl);
                v_norms_unit[v * 3]     = static_cast<float>(fx * il);
                v_norms_unit[v * 3 + 1] = static_cast<float>(fy * il);
                v_norms_unit[v * 3 + 2] = static_cast<float>(fz * il);
            }
        }
    }
}

std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>
> compute_tri_and_angle_normals(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> pts,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> tri_idx,
    bool is_left_handed
) {
    if (pts.shape(1) != 3) {
        throw std::invalid_argument("compute_tri_and_angle_normals: pts must have shape (N, 3)");
    }
    const size_t n_pts = pts.shape(0);
    const size_t n_idx = tri_idx.shape(0);
    const size_t n_tris = n_idx / 3;
    std::vector<float> fn, flat_norms, v_norms_unit;
    compute_tri_and_angle_normals_raw(
        pts.data(), n_pts, tri_idx.data(), n_idx, is_left_handed,
        fn, flat_norms, v_norms_unit
    );
    return {
        make_owned_2d(std::move(fn), n_tris, 3),
        make_owned_2d(std::move(flat_norms), n_tris * 3, 3),
        make_owned_2d(std::move(v_norms_unit), n_pts, 3),
    };
}

#ifdef _MSC_VER
#pragma float_control(precise, on, push)
#endif
void compute_welded_tangents_raw(
    const float* verts,
    const float* uvs,
    const float* fn,
    const int32_t* tri_idx,
    size_t n_verts,
    size_t n_pts,
    std::vector<float>& tangents,
    std::vector<float>& tangent_signs
) {
    const size_t n_tris = n_verts / 3;
    tangents.assign(n_verts * 3, 0.0f);
    tangent_signs.assign(n_verts, 1.0f);
    if (n_tris == 0 || n_pts == 0 || !verts || !uvs || !fn || !tri_idx) {
        return;
    }

    std::vector<float> tan_tri(n_tris * 3);
    std::vector<float> h_tri(n_tris);

    const int64_t nt_i64 = static_cast<int64_t>(n_tris);
    #pragma omp parallel for schedule(static) if(nt_i64 >= 2048)
    for (int64_t t = 0; t < nt_i64; ++t) {
        const int64_t vb = t * 9;
        const int64_t ub = t * 6;
        const float x0 = verts[vb],     y0 = verts[vb + 1], z0 = verts[vb + 2];
        const float x1 = verts[vb + 3], y1 = verts[vb + 4], z1 = verts[vb + 5];
        const float x2 = verts[vb + 6], y2 = verts[vb + 7], z2 = verts[vb + 8];

        const float e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        const float e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;

        const float du1 = uvs[ub + 2] - uvs[ub];
        const float dv1 = uvs[ub + 3] - uvs[ub + 1];
        const float du2 = uvs[ub + 4] - uvs[ub];
        const float dv2 = uvs[ub + 5] - uvs[ub + 1];

        const float det = du1 * dv2 - dv1 * du2;
        const float safe_det = (std::fabs(det) < 1e-8f) ? 1.0f : det;
        const float r = 1.0f / safe_det;

        float tx = (e1x * dv2 - e2x * dv1) * r;
        float ty = (e1y * dv2 - e2y * dv1) * r;
        float tz = (e1z * dv2 - e2z * dv1) * r;

        const float bx = (e2x * du1 - e1x * du2) * r;
        const float by = (e2y * du1 - e1y * du2) * r;
        const float bz = (e2z * du1 - e1z * du2) * r;

        const float tl = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tl < 1e-8f) {
            tx = 1.0f; ty = 0.0f; tz = 0.0f;
        } else {
            tx /= tl; ty /= tl; tz /= tl;
        }

        const float fnx = fn[t * 3], fny = fn[t * 3 + 1], fnz = fn[t * 3 + 2];
        const float cx = fny * tz - fnz * ty;
        const float cy = fnz * tx - fnx * tz;
        const float cz = fnx * ty - fny * tx;
        const float dot_b = cx * bx + cy * by + cz * bz;

        tan_tri[t * 3]     = tx;
        tan_tri[t * 3 + 1] = ty;
        tan_tri[t * 3 + 2] = tz;
        h_tri[t] = (dot_b < 0.0f) ? -1.0f : 1.0f;
    }

    std::vector<double> v_tan(n_pts * 3, 0.0);
    for (size_t t = 0; t < n_tris; ++t) {
        const float h = h_tri[t];
        const double wx = static_cast<double>(tan_tri[t * 3]) * static_cast<double>(h);
        const double wy = static_cast<double>(tan_tri[t * 3 + 1]) * static_cast<double>(h);
        const double wz = static_cast<double>(tan_tri[t * 3 + 2]) * static_cast<double>(h);
        for (int c = 0; c < 3; ++c) {
            const int32_t vi = tri_idx[t * 3 + c];
            if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
                v_tan[vi * 3]     += wx;
                v_tan[vi * 3 + 1] += wy;
                v_tan[vi * 3 + 2] += wz;
            }
        }
    }

    std::vector<float> v_tan_unit(n_pts * 3, 0.0f);
    for (size_t v = 0; v < n_pts; ++v) {
        const float vx = static_cast<float>(v_tan[v * 3]);
        const float vy = static_cast<float>(v_tan[v * 3 + 1]);
        const float vz = static_cast<float>(v_tan[v * 3 + 2]);
        const float l = std::sqrt(vx * vx + vy * vy + vz * vz);
        const float sl = (l < 1e-8f) ? 1.0f : l;
        v_tan_unit[v * 3]     = vx / sl;
        v_tan_unit[v * 3 + 1] = vy / sl;
        v_tan_unit[v * 3 + 2] = vz / sl;
    }

    #pragma omp parallel for schedule(static) if(nt_i64 >= 2048)
    for (int64_t t = 0; t < nt_i64; ++t) {
        const float tx = tan_tri[t * 3];
        const float ty = tan_tri[t * 3 + 1];
        const float tz = tan_tri[t * 3 + 2];
        const float h  = h_tri[t];
        for (int c = 0; c < 3; ++c) {
            const int64_t ci = t * 3 + c;
            const int32_t vi = tri_idx[ci];
            if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
                const float cx = v_tan_unit[static_cast<size_t>(vi) * 3]     * h;
                const float cy = v_tan_unit[static_cast<size_t>(vi) * 3 + 1] * h;
                const float cz = v_tan_unit[static_cast<size_t>(vi) * 3 + 2] * h;
                const float hemi = cx * tx + cy * ty + cz * tz;
                if (hemi > 0.25f) {
                    tangents[ci * 3]     = cx;
                    tangents[ci * 3 + 1] = cy;
                    tangents[ci * 3 + 2] = cz;
                } else {
                    tangents[ci * 3]     = tx;
                    tangents[ci * 3 + 1] = ty;
                    tangents[ci * 3 + 2] = tz;
                }
            } else {
                tangents[ci * 3]     = tx;
                tangents[ci * 3 + 1] = ty;
                tangents[ci * 3 + 2] = tz;
            }
            tangent_signs[ci] = h;
        }
    }
}
#ifdef _MSC_VER
#pragma float_control(pop)
#endif

nb::ndarray<nb::numpy, float> compute_tri_tangents(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> uvs
) {
    if (verts.shape(1) != 3 || uvs.shape(1) != 2) {
        throw std::invalid_argument("compute_tri_tangents: expected verts (N, 3) and uvs (N, 2)");
    }
    const size_t n_verts = verts.shape(0);
    std::vector<float> out(n_verts * 3, 0.0f);
    if (n_verts == 0 || (n_verts % 3) != 0 || uvs.shape(0) < n_verts) {
        return make_owned_2d(std::move(out), n_verts, 3);
    }

    const int64_t n_tris = static_cast<int64_t>(n_verts / 3);
    const float* v_ptr = verts.data();
    const float* uv_ptr = uvs.data();
    float* o_ptr = out.data();

    #pragma omp parallel for schedule(static) if(n_tris >= 2048)
    for (int64_t t = 0; t < n_tris; ++t) {
        const int64_t vb = t * 9;
        const int64_t ub = t * 6;
        const float x0 = v_ptr[vb],     y0 = v_ptr[vb + 1], z0 = v_ptr[vb + 2];
        const float x1 = v_ptr[vb + 3], y1 = v_ptr[vb + 4], z1 = v_ptr[vb + 5];
        const float x2 = v_ptr[vb + 6], y2 = v_ptr[vb + 7], z2 = v_ptr[vb + 8];

        const float e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        const float e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;

        const float du1 = uv_ptr[ub + 2] - uv_ptr[ub];
        const float dv1 = uv_ptr[ub + 3] - uv_ptr[ub + 1];
        const float du2 = uv_ptr[ub + 4] - uv_ptr[ub];
        const float dv2 = uv_ptr[ub + 5] - uv_ptr[ub + 1];

        float det = du1 * dv2 - dv1 * du2;
        if (std::fabs(det) < 1e-8f) det = 1.0f;
        const float inv_det = 1.0f / det;

        float tx = (e1x * dv2 - e2x * dv1) * inv_det;
        float ty = (e1y * dv2 - e2y * dv1) * inv_det;
        float tz = (e1z * dv2 - e2z * dv1) * inv_det;
        float tl = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tl >= 1e-8f) {
            const float itl = 1.0f / tl;
            tx *= itl; ty *= itl; tz *= itl;
        }
        o_ptr[vb]     = tx; o_ptr[vb + 1] = ty; o_ptr[vb + 2] = tz;
        o_ptr[vb + 3] = tx; o_ptr[vb + 4] = ty; o_ptr[vb + 5] = tz;
        o_ptr[vb + 6] = tx; o_ptr[vb + 7] = ty; o_ptr[vb + 8] = tz;
    }

    return make_owned_2d(std::move(out), n_verts, 3);
}

}  // namespace uc_native
