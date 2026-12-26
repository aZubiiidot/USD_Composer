#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace uc_native {

template <typename T>
inline nb::ndarray<nb::numpy, T> make_owned_1d(std::vector<T>&& vec) {
    auto* heap = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(heap->data(), {heap->size()}, owner);
}

template <typename T>
inline nb::ndarray<nb::numpy, T> make_owned_2d(std::vector<T>&& vec, size_t rows, size_t cols) {
    auto* heap = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(heap->data(), {rows, cols}, owner);
}

// mesh_accel.cpp
void triangulate_mesh_raw(
    const int32_t* c_ptr,
    size_t n_faces,
    const int32_t* i_ptr,
    size_t n_indices,
    std::vector<int32_t>& tri_idx,
    std::vector<int32_t>& wire_idx,
    std::vector<int32_t>& fv_map
);

void compute_tri_and_angle_normals_raw(
    const float* p_ptr,
    size_t n_pts,
    const int32_t* t_ptr,
    size_t n_idx,
    bool is_left_handed,
    std::vector<float>& fn,
    std::vector<float>& flat_norms,
    std::vector<float>& v_norms_unit
);

void compute_welded_tangents_raw(
    const float* verts,
    const float* uvs,
    const float* fn,
    const int32_t* tri_idx,
    size_t n_verts,
    size_t n_pts,
    std::vector<float>& tangents,
    std::vector<float>& tangent_signs
);

std::tuple<
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>,
    nb::ndarray<nb::numpy, int32_t>
> triangulate_mesh_arrays(
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indices
);

std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>
> compute_tri_and_angle_normals(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> pts,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> tri_idx,
    bool is_left_handed
);

nb::ndarray<nb::numpy, float> compute_tri_tangents(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> uvs
);

// bvh_builder.cpp
std::tuple<
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>,
    nb::ndarray<nb::numpy, float>
> compute_tri_aabbs(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts
);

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
);

// subdiv_topo.cpp
nb::ndarray<nb::numpy, float> subdivide_fvar_uvs_cc(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> fv_uvs,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> face_ids,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> face_sizes,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> next_c,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> prev_c,
    bool catmull_clark,
    const std::string& fvar_linear_mode
);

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
);

}  // namespace uc_native
