#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <vector>

namespace nb = nanobind;

namespace uc_lod {

struct DecimateResult {
    bool applied = false;
    size_t orig_tris = 0;
    size_t final_tris = 0;
    std::vector<float> pts;            // [n_clusters * 3]
    std::vector<int32_t> tri_idx;      // [final_tris * 3]
    std::vector<float> verts;          // [final_tris * 3 * 3]
    std::vector<float> smooth_norms;   // [final_tris * 3 * 3]
    std::vector<float> flat_norms;     // [final_tris * 3 * 3]
    std::vector<float> uvs;            // [final_tris * 3 * 2]
    std::vector<float> uvs1;           // [final_tris * 3 * 2] (when input has uvs1)
    std::vector<float> tangents;       // [final_tris * 3 * 3]
    std::vector<float> tangent_signs;  // [final_tris * 3]
    std::vector<float> wire_lines;     // [final_tris * 6 * 3]
    float p_min[3] = {0.0f, 0.0f, 0.0f};
    float p_max[3] = {0.0f, 0.0f, 0.0f};
};

// UDIM/UV-seam and sharp-normal aware quadric/clustering mesh decimator.
// Guarantees 0 cross-UDIM merges, 0 degenerate triangles, and freshly recomputed normals + tangents.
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
);

nb::dict decimate_mesh_arrays(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> verts,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> smooth_norms,
    nb::object uvs_obj,
    nb::object uvs1_obj,
    bool has_authored_uvs,
    bool is_left_handed,
    size_t target_tris
);

}  // namespace uc_lod
