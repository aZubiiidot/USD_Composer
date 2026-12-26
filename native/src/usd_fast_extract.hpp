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

namespace uc_usd {

nb::dict extract_stage_meshes(
    int64_t stage_id,
    double time_code,
    const std::vector<std::string>& prim_paths,
    const std::vector<std::string>& muted_anim_paths,
    bool build_triangulated,
    int subdiv_level,
    bool auto_subdiv_active,
    bool include_prototypes,
    bool auto_lod_enabled = false,
    size_t auto_lod_poly_budget = 8000000,
    size_t auto_lod_min_mesh_tris = 25000,
    size_t auto_lod_instanced_budget = 24000000
);

nb::dict extract_point_instancer(
    int64_t stage_id,
    const std::string& instancer_path,
    double time_code
);

std::tuple<
    nb::ndarray<nb::numpy, uint8_t>,
    nb::ndarray<nb::numpy, double>
> extract_xforms(
    int64_t stage_id,
    const std::vector<std::string>& prim_paths,
    double time_code
);

nb::dict extract_skinned_points(
    int64_t stage_id,
    const std::vector<std::string>& prim_paths,
    double time_code,
    const std::vector<std::string>& muted_anim_paths
);

}  // namespace uc_usd
