#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "usd_fast_extract.hpp"
#include "mesh_decimator.hpp"
#include "native_ops.hpp"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/layerOffset.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/propertySpec.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primFlags.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/stageCache.h>
#include <pxr/usd/usd/timeCode.h>
#include <pxr/usd/usdGeom/gprim.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvar.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdSkel/animMapper.h>
#include <pxr/usd/usdSkel/animQuery.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/blendShapeQuery.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdSkel/topology.h>
#include <pxr/usd/usdUtils/stageCache.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uc_usd {

namespace {

inline pxr::UsdTimeCode to_usd_tc(double time_code) {
    return std::isnan(time_code) ? pxr::UsdTimeCode::Default() : pxr::UsdTimeCode(time_code);
}

inline pxr::UsdStageRefPtr resolve_stage(int64_t stage_id) {
    const pxr::UsdStageCache::Id id =
        pxr::UsdStageCache::Id::FromLongInt(static_cast<long int>(stage_id));
    if (!id.IsValid()) {
        throw std::runtime_error("Invalid UsdUtils.StageCache ID");
    }
    pxr::UsdStageRefPtr stage = pxr::UsdUtilsStageCache::Get().Find(id);
    if (!stage) {
        throw std::runtime_error("Stage not found in UsdUtilsStageCache");
    }
    return stage;
}

class NativeSkelHelper {
public:
    explicit NativeSkelHelper(const std::vector<std::string>& muted_anim_paths) {
        for (const auto& p : muted_anim_paths) {
            if (!p.empty()) {
                muted_anims_.insert(p);
            }
        }
    }

    bool is_potentially_deforming(const pxr::UsdPrim& prim) {
        if (!prim || !prim.IsValid()) {
            return false;
        }
        if (!ensure_root_populated(prim)) {
            return false;
        }
        pxr::UsdSkelSkinningQuery sq = skel_cache_.GetSkinningQuery(prim);
        if (!sq) {
            return false;
        }
        if (sq.HasJointInfluences()) {
            return true;
        }
        pxr::VtTokenArray bs_order;
        return sq.GetBlendShapeOrder(&bs_order) && !bs_order.empty();
    }

    bool compute_skinned_points(
        const pxr::UsdPrim& prim,
        const pxr::UsdTimeCode& tc,
        const pxr::VtVec3fArray& raw_pts,
        pxr::VtVec3fArray& out_pts,
        pxr::UsdPrim& out_skel_prim,
        bool* out_used_joints = nullptr
    ) {
        if (out_used_joints) *out_used_joints = false;
        if (!prim || !prim.IsValid() || raw_pts.empty()) {
            return false;
        }
        if (!ensure_root_populated(prim)) {
            return false;
        }
        pxr::UsdSkelSkinningQuery sq = skel_cache_.GetSkinningQuery(prim);
        if (!sq) {
            return false;
        }
        const bool has_joints = sq.HasJointInfluences();
        pxr::VtTokenArray bs_order;
        const bool has_bs = sq.GetBlendShapeOrder(&bs_order) && !bs_order.empty();
        if (!has_joints && !has_bs) {
            return false;
        }
        pxr::UsdSkelSkeleton skel = pxr::UsdSkelBindingAPI(prim).GetInheritedSkeleton();
        if (!skel) {
            return false;
        }
        pxr::UsdPrim skel_prim = skel.GetPrim();
        if (!skel_prim || !skel_prim.IsValid()) {
            return false;
        }
        pxr::UsdSkelSkeletonQuery skel_query = skel_cache_.GetSkelQuery(skel);
        if (!skel_query) {
            return false;
        }

        const std::string skel_path = skel_prim.GetPath().GetString();
        bool anim_muted = false;
        if (!muted_anims_.empty()) {
            if (pxr::UsdSkelAnimQuery anim_q = skel_query.GetAnimQuery()) {
                if (pxr::UsdPrim anim_prim = anim_q.GetPrim(); anim_prim && anim_prim.IsValid()) {
                    anim_muted = muted_anims_.count(anim_prim.GetPath().GetString()) > 0;
                }
            }
        }

        auto& frame = get_frame_skel(skel_path, skel_query, tc, anim_muted);
        out_pts = raw_pts;  // COW copy detached on write below

        if (has_bs && !anim_muted && !frame.anim_weights.empty()) {
            pxr::VtFloatArray mesh_weights = frame.anim_weights;
            if (auto mapper = sq.GetBlendShapeMapper()) {
                pxr::VtFloatArray remapped;
                if (mapper->Remap(frame.anim_weights, &remapped)) {
                    mesh_weights = std::move(remapped);
                }
            }
            if (!mesh_weights.empty()) {
                pxr::UsdSkelBindingAPI skel_bind(prim);
                pxr::UsdSkelBlendShapeQuery bq(skel_bind);
                if (bq && bq.GetNumBlendShapes() > 0) {
                    const auto pt_indices = bq.ComputeBlendShapePointIndices();
                    const auto sub_offsets = bq.ComputeSubShapePointOffsets();
                    pxr::VtFloatArray sub_w;
                    pxr::VtUIntArray bs_idx;
                    pxr::VtUIntArray sub_idx;
                    if (bq.ComputeSubShapeWeights(mesh_weights, &sub_w, &bs_idx, &sub_idx)) {
                        bq.ComputeDeformedPoints(
                            sub_w, bs_idx, sub_idx, pt_indices, sub_offsets,
                            pxr::TfSpan<pxr::GfVec3f>(out_pts.data(), out_pts.size())
                        );
                    }
                }
            }
        }

        if (has_joints) {
            if (frame.xforms.empty()) {
                return false;
            }
            if (!sq.ComputeSkinnedPoints(frame.xforms, &out_pts, tc)) {
                return false;
            }
        }

        out_skel_prim = skel_prim;
        if (out_used_joints) *out_used_joints = has_joints;
        return true;
    }

private:
    struct FrameSkelData {
        pxr::VtMatrix4dArray xforms;
        pxr::VtFloatArray anim_weights;
        bool initialized = false;
    };

    bool ensure_root_populated(const pxr::UsdPrim& prim) {
        const std::string p_str = prim.GetPath().GetString();
        for (const auto& r : populated_roots_) {
            if (p_str == r || (p_str.size() > r.size() && p_str.compare(0, r.size(), r) == 0 && p_str[r.size()] == '/')) {
                return true;
            }
        }
        pxr::UsdPrim cur = prim.HasAPI<pxr::UsdSkelBindingAPI>() ? prim : prim.GetParent();
        while (cur && cur.IsValid() && !cur.IsPseudoRoot()) {
            if (cur.IsA<pxr::UsdSkelRoot>()) {
                const std::string r_path = cur.GetPath().GetString();
                if (populated_roots_.insert(r_path).second) {
                    skel_cache_.Populate(pxr::UsdSkelRoot(cur), pxr::UsdTraverseInstanceProxies());
                }
                return true;
            }
            cur = cur.GetParent();
        }
        return false;
    }

    FrameSkelData& get_frame_skel(
        const std::string& skel_path,
        const pxr::UsdSkelSkeletonQuery& skel_query,
        const pxr::UsdTimeCode& tc,
        bool anim_muted
    ) {
        const std::string key = anim_muted ? (skel_path + "|M") : skel_path;
        auto& entry = frame_cache_[key];
        if (entry.initialized) {
            return entry;
        }
        if (anim_muted) {
            const size_t n_j = skel_query.GetTopology().GetNumJoints();
            entry.xforms.assign(n_j, pxr::GfMatrix4d(1.0));
        } else {
            skel_query.ComputeSkinningTransforms(&entry.xforms, tc);
            if (pxr::UsdSkelAnimQuery anim_q = skel_query.GetAnimQuery()) {
                anim_q.ComputeBlendShapeWeights(&entry.anim_weights, tc);
            }
        }
        entry.initialized = true;
        return entry;
    }

    pxr::UsdSkelCache skel_cache_;
    std::unordered_set<std::string> populated_roots_;
    std::unordered_set<std::string> muted_anims_;
    std::unordered_map<std::string, FrameSkelData> frame_cache_;
};

bool read_vec2f_primvar(
    const pxr::UsdGeomPrimvar& pv,
    const pxr::UsdTimeCode& tc,
    std::vector<float>& out,
    bool& is_face_varying
) {
    out.clear();
    is_face_varying = false;
    if (!pv || !pv.HasValue()) {
        return false;
    }
    pxr::VtValue val;
    if (!pv.ComputeFlattened(&val, tc)) {
        return false;
    }
    is_face_varying = (pv.GetInterpolation() == pxr::UsdGeomTokens->faceVarying);
    if (val.IsHolding<pxr::VtVec2fArray>()) {
        const auto& arr = val.UncheckedGet<pxr::VtVec2fArray>();
        if (arr.empty()) return false;
        out.resize(arr.size() * 2);
        std::memcpy(out.data(), arr.cdata(), arr.size() * 2 * sizeof(float));
        return true;
    }
    if (val.IsHolding<pxr::VtVec2dArray>()) {
        const auto& arr = val.UncheckedGet<pxr::VtVec2dArray>();
        if (arr.empty()) return false;
        out.resize(arr.size() * 2);
        for (size_t i = 0; i < arr.size(); ++i) {
            out[i * 2] = static_cast<float>(arr[i][0]);
            out[i * 2 + 1] = static_cast<float>(arr[i][1]);
        }
        return true;
    }
    return false;
}

void map_uvs_from_raw(
    const std::vector<float>& raw_uv,
    bool uv_is_fv,
    size_t n_pts,
    size_t n_indices,
    const std::vector<int32_t>& tri_idx,
    const std::vector<int32_t>& fv_map,
    std::vector<float>& out_uvs
) {
    const size_t n_raw = raw_uv.size() / 2;
    const size_t n_verts = tri_idx.size();
    out_uvs.clear();
    if (n_raw == 0 || n_verts == 0) {
        return;
    }
    if ((uv_is_fv && n_raw == n_indices) || (!uv_is_fv && n_raw != n_pts && n_raw == n_indices)) {
        out_uvs.assign(n_verts * 2, 0.0f);
        for (size_t i = 0; i < n_verts; ++i) {
            const int32_t fi = fv_map[i];
            if (fi >= 0 && static_cast<size_t>(fi) < n_raw) {
                out_uvs[i * 2] = raw_uv[static_cast<size_t>(fi) * 2];
                out_uvs[i * 2 + 1] = raw_uv[static_cast<size_t>(fi) * 2 + 1];
            }
        }
    } else if ((!uv_is_fv && n_raw == n_pts) || n_raw == n_pts) {
        out_uvs.assign(n_verts * 2, 0.0f);
        for (size_t i = 0; i < n_verts; ++i) {
            const int32_t vi = tri_idx[i];
            if (vi >= 0 && static_cast<size_t>(vi) < n_raw) {
                out_uvs[i * 2] = raw_uv[static_cast<size_t>(vi) * 2];
                out_uvs[i * 2 + 1] = raw_uv[static_cast<size_t>(vi) * 2 + 1];
            }
        }
    }
}

struct ExtractedMeshData {
    std::string prim_path;
    std::string subdiv_scheme = "none";
    std::string interp_boundary = "edgeAndCorner";
    std::string fvar_linear_mode = "cornersPlus1";
    std::string normals_interp;
    std::string skel_path;
    double world_mat[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    float p_min[3] = {0.0f, 0.0f, 0.0f};
    float p_max[3] = {0.0f, 0.0f, 0.0f};
    float display_opacity = 1.0f;
    bool has_display_opacity = false;
    bool is_left_handed = false;
    bool double_sided = false;
    bool is_skinned = false;
    bool has_points_time_samples = false;
    bool uv_is_fv = false;
    bool uv1_is_fv = false;
    bool triangulated = false;
    bool lod_applied = false;
    size_t orig_tris = 0;
    size_t final_tris = 0;

    std::vector<float> pts;
    std::vector<int32_t> counts;
    std::vector<int32_t> indices;
    std::vector<float> raw_uvs;
    std::vector<float> raw_uvs1;
    std::vector<float> raw_norms;
    std::vector<float> raw_display_color;

    // Built geometry arrays when triangulated == true
    std::vector<int32_t> tri_idx;
    std::vector<int32_t> wire_idx;
    std::vector<int32_t> fv_map;
    std::vector<float> verts;
    std::vector<float> wire_lines;
    std::vector<float> uvs;
    std::vector<float> uvs1;
    std::vector<float> flat_norms;
    std::vector<float> smooth_norms;
    std::vector<float> tangents;
    std::vector<float> tangent_signs;
};

void build_mesh_geometry(ExtractedMeshData& m) {
    const size_t n_pts = m.pts.size() / 3;
    const size_t n_faces = m.counts.size();
    const size_t n_indices = m.indices.size();
    if (n_pts == 0 || n_faces == 0 || n_indices == 0) {
        return;
    }

    uc_native::triangulate_mesh_raw(
        m.counts.data(), n_faces,
        m.indices.data(), n_indices,
        m.tri_idx, m.wire_idx, m.fv_map
    );
    const size_t n_verts = m.tri_idx.size();
    const size_t n_wire = m.wire_idx.size();
    if (n_verts == 0 || n_pts == 0) {
        return;
    }

    m.verts.assign(n_verts * 3, 0.0f);
    for (size_t i = 0; i < n_verts; ++i) {
        const int32_t vi = m.tri_idx[i];
        if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
            m.verts[i * 3]     = m.pts[static_cast<size_t>(vi) * 3];
            m.verts[i * 3 + 1] = m.pts[static_cast<size_t>(vi) * 3 + 1];
            m.verts[i * 3 + 2] = m.pts[static_cast<size_t>(vi) * 3 + 2];
        }
    }

    m.wire_lines.assign(n_wire * 3, 0.0f);
    for (size_t i = 0; i < n_wire; ++i) {
        const int32_t vi = m.wire_idx[i];
        if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
            m.wire_lines[i * 3]     = m.pts[static_cast<size_t>(vi) * 3];
            m.wire_lines[i * 3 + 1] = m.pts[static_cast<size_t>(vi) * 3 + 1];
            m.wire_lines[i * 3 + 2] = m.pts[static_cast<size_t>(vi) * 3 + 2];
        }
    }

    // Primary UVs (st / uv) or planar XY fallback matching prim_extractors.py:2371-2375
    map_uvs_from_raw(m.raw_uvs, m.uv_is_fv, n_pts, n_indices, m.tri_idx, m.fv_map, m.uvs);
    if (m.uvs.size() != n_verts * 2) {
        m.uvs.resize(n_verts * 2);
        for (size_t i = 0; i < n_verts; ++i) {
            m.uvs[i * 2]     = m.verts[i * 3] * 0.5f;
            m.uvs[i * 2 + 1] = m.verts[i * 3 + 1] * 0.5f;
        }
    }

    // Optional secondary UVs (st1 / uv1)
    if (!m.raw_uvs1.empty()) {
        map_uvs_from_raw(m.raw_uvs1, m.uv1_is_fv, n_pts, n_indices, m.tri_idx, m.fv_map, m.uvs1);
    }

    // Flat & angle-weighted smooth normals (exact shared implementation)
    std::vector<float> fn, v_norms_unit;
    uc_native::compute_tri_and_angle_normals_raw(
        m.pts.data(), n_pts, m.tri_idx.data(), n_verts, m.is_left_handed,
        fn, m.flat_norms, v_norms_unit
    );

    m.smooth_norms.assign(n_verts * 3, 0.0f);
    for (size_t i = 0; i < n_verts; ++i) {
        const int32_t vi = m.tri_idx[i];
        if (vi >= 0 && static_cast<size_t>(vi) < n_pts) {
            m.smooth_norms[i * 3]     = v_norms_unit[static_cast<size_t>(vi) * 3];
            m.smooth_norms[i * 3 + 1] = v_norms_unit[static_cast<size_t>(vi) * 3 + 1];
            m.smooth_norms[i * 3 + 2] = v_norms_unit[static_cast<size_t>(vi) * 3 + 2];
        } else {
            m.smooth_norms[i * 3 + 2] = 1.0f;
        }
    }

    // Authored normals override when valid (keep deformed normals on skinned meshes)
    if (!m.is_skinned && !m.raw_norms.empty()) {
        const size_t n_rn = m.raw_norms.size() / 3;
        int mode = 0;  // 1: faceVarying, 2: vertex, 3: per-tri-vert
        if (m.normals_interp == "faceVarying" && n_rn == n_indices) {
            mode = 1;
        } else if (n_rn == n_pts) {
            mode = 2;
        } else if (n_rn == n_verts) {
            mode = 3;
        }
        if (mode != 0) {
            for (size_t i = 0; i < n_verts; ++i) {
                int64_t src_i = static_cast<int64_t>(i);
                if (mode == 1) src_i = static_cast<int64_t>(m.fv_map[i]);
                else if (mode == 2) src_i = static_cast<int64_t>(m.tri_idx[i]);
                if (src_i < 0 || static_cast<size_t>(src_i) >= n_rn) {
                    continue;
                }
                const size_t src = static_cast<size_t>(src_i);
                const float nx = m.raw_norms[src * 3];
                const float ny = m.raw_norms[src * 3 + 1];
                const float nz = m.raw_norms[src * 3 + 2];
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-8f) {
                    m.smooth_norms[i * 3]     = nx / len;
                    m.smooth_norms[i * 3 + 1] = ny / len;
                    m.smooth_norms[i * 3 + 2] = nz / len;
                }
            }
        }
    }

    uc_native::compute_welded_tangents_raw(
        m.verts.data(), m.uvs.data(), fn.data(), m.tri_idx.data(),
        n_verts, n_pts,
        m.tangents, m.tangent_signs
    );

    float minx = m.pts[0], miny = m.pts[1], minz = m.pts[2];
    float maxx = minx, maxy = miny, maxz = minz;
    for (size_t v = 1; v < n_pts; ++v) {
        const float px = m.pts[v * 3];
        const float py = m.pts[v * 3 + 1];
        const float pz = m.pts[v * 3 + 2];
        if (px < minx) minx = px;
        if (py < miny) miny = py;
        if (pz < minz) minz = pz;
        if (px > maxx) maxx = px;
        if (py > maxy) maxy = py;
        if (pz > maxz) maxz = pz;
    }
    m.p_min[0] = minx; m.p_min[1] = miny; m.p_min[2] = minz;
    m.p_max[0] = maxx; m.p_max[1] = maxy; m.p_max[2] = maxz;
    m.orig_tris = n_verts / 3;
    m.final_tris = m.orig_tris;
    m.triangulated = true;
}

inline uint64_t fnv1a_bytes(const void* data, size_t n_bytes, uint64_t seed = 14695981039346656037ULL) noexcept {
    if (!data || n_bytes == 0) return seed;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n_bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline void append_attr_spec_stack(const pxr::UsdAttribute& attr, const pxr::UsdTimeCode& tc, std::string& key) {
    if (!attr || !attr.IsValid() || !attr.HasAuthoredValue()) {
        key.push_back(';');
        return;
    }
    const auto stack = attr.GetPropertyStackWithLayerOffsets(tc);
    for (const auto& item : stack) {
        const auto& spec = item.first;
        if (!spec) continue;
        const uintptr_t lp = reinterpret_cast<uintptr_t>(spec->GetLayer().operator->());
        const double l_off = item.second.GetOffset();
        const double l_scl = item.second.GetScale();
        key.append(reinterpret_cast<const char*>(&lp), sizeof(lp));
        key.append(reinterpret_cast<const char*>(&l_off), sizeof(l_off));
        key.append(reinterpret_cast<const char*>(&l_scl), sizeof(l_scl));
        key.append(spec->GetPath().GetString());
        key.push_back('|');
    }
    key.push_back(';');
}

inline std::string build_property_source_key(const pxr::UsdPrim& prim, const pxr::UsdTimeCode& tc) {
    pxr::UsdGeomMesh mesh(prim);
    pxr::UsdGeomPrimvarsAPI pv_api(prim);
    std::string key;
    key.reserve(512);

    append_attr_spec_stack(mesh.GetPointsAttr(), tc, key);
    append_attr_spec_stack(mesh.GetFaceVertexCountsAttr(), tc, key);
    append_attr_spec_stack(mesh.GetFaceVertexIndicesAttr(), tc, key);

    pxr::UsdGeomPrimvar uv_pv = pv_api.GetPrimvar(pxr::TfToken("st"));
    if (!uv_pv || !uv_pv.HasValue()) uv_pv = pv_api.GetPrimvar(pxr::TfToken("uv"));
    if (uv_pv && uv_pv.HasValue()) {
        append_attr_spec_stack(uv_pv.GetAttr(), tc, key);
        append_attr_spec_stack(uv_pv.GetIndicesAttr(), tc, key);
        key.push_back(uv_pv.GetInterpolation() == pxr::UsdGeomTokens->faceVarying ? 'F' : 'V');
    } else {
        key.append(";;N");
    }

    pxr::UsdGeomPrimvar uv1_pv = pv_api.GetPrimvar(pxr::TfToken("st1"));
    if (!uv1_pv || !uv1_pv.HasValue()) uv1_pv = pv_api.GetPrimvar(pxr::TfToken("uv1"));
    if (uv1_pv && uv1_pv.HasValue()) {
        append_attr_spec_stack(uv1_pv.GetAttr(), tc, key);
        append_attr_spec_stack(uv1_pv.GetIndicesAttr(), tc, key);
        key.push_back(uv1_pv.GetInterpolation() == pxr::UsdGeomTokens->faceVarying ? 'F' : 'V');
    } else {
        key.append(";;N");
    }

    append_attr_spec_stack(mesh.GetNormalsAttr(), tc, key);
    if (pxr::UsdGeomPrimvar dc_pv = pv_api.GetPrimvar(pxr::TfToken("displayColor"))) {
        if (dc_pv.HasValue()) {
            append_attr_spec_stack(dc_pv.GetAttr(), tc, key);
            append_attr_spec_stack(dc_pv.GetIndicesAttr(), tc, key);
        } else {
            key.append(";;");
        }
    } else {
        key.append(";;");
    }

    append_attr_spec_stack(mesh.GetOrientationAttr(), tc, key);
    append_attr_spec_stack(mesh.GetDoubleSidedAttr(), tc, key);
    append_attr_spec_stack(mesh.GetSubdivisionSchemeAttr(), tc, key);
    append_attr_spec_stack(mesh.GetInterpolateBoundaryAttr(), tc, key);
    append_attr_spec_stack(mesh.GetFaceVaryingLinearInterpolationAttr(), tc, key);
    return key;
}

struct ContentKey {
    size_t n_pts = 0;
    size_t n_counts = 0;
    size_t n_indices = 0;
    size_t n_uvs = 0;
    size_t n_uvs1 = 0;
    size_t n_norms = 0;
    size_t n_dc = 0;
    float p0[3] = {0, 0, 0};
    float pm[3] = {0, 0, 0};
    float p1[3] = {0, 0, 0};
    uint64_t pts_hash = 0;
    uint64_t counts_hash = 0;
    uint64_t idx_hash = 0;
    uint64_t uv_hash = 0;
    uint64_t uv1_hash = 0;
    uint64_t norms_hash = 0;
    uint64_t dc_hash = 0;
    bool is_lh = false;
    bool double_sided = false;
    bool uv_fv = false;
    bool uv1_fv = false;
    std::string subdiv_scheme;
    std::string interp_boundary;
    std::string fvar_linear_mode;
    std::string normals_interp;

    bool operator==(const ContentKey& o) const noexcept {
        return n_pts == o.n_pts && n_counts == o.n_counts && n_indices == o.n_indices &&
               n_uvs == o.n_uvs && n_uvs1 == o.n_uvs1 && n_norms == o.n_norms && n_dc == o.n_dc &&
               p0[0] == o.p0[0] && p0[1] == o.p0[1] && p0[2] == o.p0[2] &&
               pm[0] == o.pm[0] && pm[1] == o.pm[1] && pm[2] == o.pm[2] &&
               p1[0] == o.p1[0] && p1[1] == o.p1[1] && p1[2] == o.p1[2] &&
               pts_hash == o.pts_hash && counts_hash == o.counts_hash && idx_hash == o.idx_hash &&
               uv_hash == o.uv_hash && uv1_hash == o.uv1_hash && norms_hash == o.norms_hash && dc_hash == o.dc_hash &&
               is_lh == o.is_lh && double_sided == o.double_sided && uv_fv == o.uv_fv && uv1_fv == o.uv1_fv &&
               subdiv_scheme == o.subdiv_scheme && interp_boundary == o.interp_boundary &&
               fvar_linear_mode == o.fvar_linear_mode && normals_interp == o.normals_interp;
    }
};

struct ContentKeyHash {
    size_t operator()(const ContentKey& c) const noexcept {
        uint64_t h = c.pts_hash ^ (c.counts_hash * 0x9E3779B97F4A7C15ULL);
        h ^= (c.idx_hash + 0x517CC1B727220A95ULL + (h << 6) + (h >> 2));
        h ^= (c.uv_hash + (h << 6) + (h >> 2));
        h ^= static_cast<uint64_t>(c.n_pts ^ (c.n_counts << 17) ^ (c.n_indices << 33));
        return static_cast<size_t>(h);
    }
};

inline ContentKey make_content_key(const ExtractedMeshData& m) {
    ContentKey ck;
    ck.n_pts = m.pts.size() / 3;
    ck.n_counts = m.counts.size();
    ck.n_indices = m.indices.size();
    ck.n_uvs = m.raw_uvs.size() / 2;
    ck.n_uvs1 = m.raw_uvs1.size() / 2;
    ck.n_norms = m.raw_norms.size() / 3;
    ck.n_dc = m.raw_display_color.size() / 3;
    if (ck.n_pts > 0) {
        ck.p0[0] = m.pts[0]; ck.p0[1] = m.pts[1]; ck.p0[2] = m.pts[2];
        const size_t mid = ck.n_pts / 2;
        ck.pm[0] = m.pts[mid * 3]; ck.pm[1] = m.pts[mid * 3 + 1]; ck.pm[2] = m.pts[mid * 3 + 2];
        ck.p1[0] = m.pts[(ck.n_pts - 1) * 3]; ck.p1[1] = m.pts[(ck.n_pts - 1) * 3 + 1]; ck.p1[2] = m.pts[(ck.n_pts - 1) * 3 + 2];
    }
    ck.pts_hash = fnv1a_bytes(m.pts.data(), m.pts.size() * sizeof(float));
    ck.counts_hash = fnv1a_bytes(m.counts.data(), m.counts.size() * sizeof(int32_t));
    ck.idx_hash = fnv1a_bytes(m.indices.data(), m.indices.size() * sizeof(int32_t));
    ck.uv_hash = fnv1a_bytes(m.raw_uvs.data(), m.raw_uvs.size() * sizeof(float));
    ck.uv1_hash = fnv1a_bytes(m.raw_uvs1.data(), m.raw_uvs1.size() * sizeof(float));
    ck.norms_hash = fnv1a_bytes(m.raw_norms.data(), m.raw_norms.size() * sizeof(float));
    ck.dc_hash = fnv1a_bytes(m.raw_display_color.data(), m.raw_display_color.size() * sizeof(float));
    ck.is_lh = m.is_left_handed;
    ck.double_sided = m.double_sided;
    ck.uv_fv = m.uv_is_fv;
    ck.uv1_fv = m.uv1_is_fv;
    ck.subdiv_scheme = m.subdiv_scheme;
    ck.interp_boundary = m.interp_boundary;
    ck.fvar_linear_mode = m.fvar_linear_mode;
    ck.normals_interp = m.normals_interp;
    return ck;
}

struct MeshInstanceRec {
    std::string prim_path;
    uint32_t proto_id = 0;
    double world_mat[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    float display_opacity = 1.0f;
    bool has_display_opacity = false;
    bool is_skinned = false;
    bool has_points_time_samples = false;
    std::string skel_path;
};

bool read_mesh_prim(
    const pxr::UsdPrim& prim,
    const pxr::UsdTimeCode& tc,
    pxr::UsdGeomXformCache& xform_cache,
    NativeSkelHelper& skel_helper,
    ExtractedMeshData& out
) {
    pxr::UsdGeomMesh mesh(prim);
    pxr::VtVec3fArray pts;
    pxr::VtIntArray counts;
    pxr::VtIntArray indices;
    const pxr::UsdAttribute pts_attr = mesh.GetPointsAttr();
    if (!pts_attr.Get(&pts, tc) || pts.empty()) {
        return false;
    }
    if (!mesh.GetFaceVertexCountsAttr().Get(&counts, tc) || counts.empty()) {
        return false;
    }
    if (!mesh.GetFaceVertexIndicesAttr().Get(&indices, tc) || indices.empty()) {
        return false;
    }

    out.prim_path = prim.GetPath().GetString();
    out.has_points_time_samples = (pts_attr.GetNumTimeSamples() > 1);

    pxr::UsdPrim skel_prim;
    pxr::VtVec3fArray skinned_pts;
    bool used_joints = false;
    if (skel_helper.compute_skinned_points(prim, tc, pts, skinned_pts, skel_prim, &used_joints)) {
        pts = std::move(skinned_pts);
        out.is_skinned = true;
        out.skel_path = skel_prim.GetPath().GetString();
        const pxr::GfMatrix4d mat = xform_cache.GetLocalToWorldTransform(used_joints ? skel_prim : prim);
        std::memcpy(out.world_mat, mat.GetArray(), 16 * sizeof(double));
    } else {
        const pxr::GfMatrix4d mat = xform_cache.GetLocalToWorldTransform(prim);
        std::memcpy(out.world_mat, mat.GetArray(), 16 * sizeof(double));
    }

    out.pts.resize(pts.size() * 3);
    std::memcpy(out.pts.data(), pts.cdata(), pts.size() * 3 * sizeof(float));

    out.counts.resize(counts.size());
    std::memcpy(out.counts.data(), counts.cdata(), counts.size() * sizeof(int32_t));

    out.indices.resize(indices.size());
    std::memcpy(out.indices.data(), indices.cdata(), indices.size() * sizeof(int32_t));

    pxr::TfToken tok;
    if (mesh.GetSubdivisionSchemeAttr().Get(&tok, tc) && !tok.IsEmpty()) {
        out.subdiv_scheme = tok.GetString();
    }
    if (mesh.GetOrientationAttr().Get(&tok, tc)) {
        out.is_left_handed = (tok == pxr::UsdGeomTokens->leftHanded);
    }
    bool ds = false;
    if (mesh.GetDoubleSidedAttr().Get(&ds, tc)) {
        out.double_sided = ds;
    }
    if (mesh.GetInterpolateBoundaryAttr().Get(&tok, tc) && !tok.IsEmpty()) {
        out.interp_boundary = tok.GetString();
    }
    if (mesh.GetFaceVaryingLinearInterpolationAttr().Get(&tok, tc) && !tok.IsEmpty()) {
        out.fvar_linear_mode = tok.GetString();
    }

    pxr::UsdGeomPrimvarsAPI pv_api(prim);
    pxr::UsdGeomPrimvar uv_pv = pv_api.GetPrimvar(pxr::TfToken("st"));
    if (!uv_pv || !uv_pv.HasValue()) {
        uv_pv = pv_api.GetPrimvar(pxr::TfToken("uv"));
    }
    read_vec2f_primvar(uv_pv, tc, out.raw_uvs, out.uv_is_fv);

    pxr::UsdGeomPrimvar uv1_pv = pv_api.GetPrimvar(pxr::TfToken("st1"));
    if (!uv1_pv || !uv1_pv.HasValue()) {
        uv1_pv = pv_api.GetPrimvar(pxr::TfToken("uv1"));
    }
    read_vec2f_primvar(uv1_pv, tc, out.raw_uvs1, out.uv1_is_fv);

    pxr::UsdAttribute n_attr = mesh.GetNormalsAttr();
    if (n_attr && n_attr.HasValue()) {
        pxr::VtVec3fArray rn;
        if (n_attr.Get(&rn, tc) && !rn.empty()) {
            out.raw_norms.resize(rn.size() * 3);
            std::memcpy(out.raw_norms.data(), rn.cdata(), rn.size() * 3 * sizeof(float));
            out.normals_interp = mesh.GetNormalsInterpolation().GetString();
        }
    }

    if (pxr::UsdGeomPrimvar dc_pv = pv_api.GetPrimvar(pxr::TfToken("displayColor"))) {
        if (dc_pv.HasValue()) {
            pxr::VtValue dc_val;
            if (dc_pv.ComputeFlattened(&dc_val, tc) && dc_val.IsHolding<pxr::VtVec3fArray>()) {
                const auto& dc = dc_val.UncheckedGet<pxr::VtVec3fArray>();
                if (dc.size() > 1) {
                    out.raw_display_color.resize(dc.size() * 3);
                    std::memcpy(out.raw_display_color.data(), dc.cdata(), dc.size() * 3 * sizeof(float));
                }
            }
        }
    }

    if (pxr::UsdAttribute do_attr = pxr::UsdGeomGprim(prim).GetDisplayOpacityAttr()) {
        if (do_attr.HasValue()) {
            pxr::VtFloatArray do_vals;
            if (do_attr.Get(&do_vals, tc) && !do_vals.empty()) {
                out.display_opacity = std::max(0.0f, std::min(1.0f, do_vals[0]));
                out.has_display_opacity = true;
            }
        }
    }

    return true;
}

std::string lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

bool mesh_needs_subdiv(const ExtractedMeshData& m, int subdiv_level, bool auto_subdiv_active, bool auto_budget_ok) {
    const std::string scheme = lower_ascii(m.subdiv_scheme);
    if (scheme != "catmullclark" && scheme != "loop" && scheme != "bilinear") {
        return false;
    }
    const size_t counts_len = m.counts.size();
    if (counts_len == 0 || counts_len > 100000) {
        return false;
    }
    int req = subdiv_level;
    if (req < 0) {
        req = (auto_subdiv_active && auto_budget_ok) ? 2 : 0;
    }
    return req > 0;
}

}  // namespace

nb::dict extract_stage_meshes(
    int64_t stage_id,
    double time_code,
    const std::vector<std::string>& prim_paths,
    const std::vector<std::string>& muted_anim_paths,
    bool build_triangulated,
    int subdiv_level,
    bool auto_subdiv_active,
    bool include_prototypes,
    bool auto_lod_enabled,
    size_t auto_lod_poly_budget,
    size_t auto_lod_min_mesh_tris,
    size_t auto_lod_instanced_budget
) {
    pxr::UsdStageRefPtr stage = resolve_stage(stage_id);
    const pxr::UsdTimeCode tc = to_usd_tc(time_code);
    pxr::UsdGeomXformCache xform_cache(tc);
    NativeSkelHelper skel_helper(muted_anim_paths);

    size_t cage_faces = 0;
    std::vector<pxr::UsdPrim> target_prims;
    std::unordered_set<std::string> seen_paths;
    std::vector<pxr::UsdGeomPointInstancer> pi_instancers;
    std::unordered_set<std::string> seen_pi_paths;
    std::vector<pxr::SdfPath> pi_root_paths;
    std::unordered_map<std::string, size_t> pi_extra_counts;
    std::unordered_set<std::string> pi_internal_proto_meshes;

    if (!prim_paths.empty()) {
        target_prims.reserve(prim_paths.size());
        for (const auto& p_str : prim_paths) {
            pxr::UsdPrim p = stage->GetPrimAtPath(pxr::SdfPath(p_str));
            if (p && p.IsValid() && p.IsActive() && p.IsA<pxr::UsdGeomMesh>()) {
                target_prims.push_back(p);
            }
        }
    } else {
        auto collect_range = [&](pxr::UsdPrimRange range) {
            for (auto it = range.begin(); it != range.end(); ++it) {
                const pxr::UsdPrim& prim = *it;
                if (!prim.IsActive()) {
                    continue;
                }
                if (prim.IsA<pxr::UsdGeomImageable>()) {
                    if (pxr::UsdGeomImageable(prim).ComputeVisibility(tc) == pxr::UsdGeomTokens->invisible) {
                        it.PruneChildren();
                        continue;
                    }
                }
                if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
                    const std::string pi_str = prim.GetPath().GetString();
                    if (seen_pi_paths.insert(pi_str).second) {
                        pi_instancers.emplace_back(prim);
                        pi_root_paths.push_back(prim.GetPath());
                    }
                }
                if (prim.IsA<pxr::UsdGeomMesh>()) {
                    const std::string p_str = prim.GetPath().GetString();
                    if (seen_paths.insert(p_str).second) {
                        target_prims.push_back(prim);
                    }
                }
            }
        };

        collect_range(pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies()));
        if (include_prototypes) {
            for (const auto& proto : stage->GetPrototypes()) {
                if (proto && proto.IsValid()) {
                    collect_range(pxr::UsdPrimRange(proto, pxr::UsdTraverseInstanceProxies()));
                }
            }
        }

        // Count active visible PointInstancer instances per prototype mesh before Auto-LOD
        for (const auto& instancer : pi_instancers) {
            pxr::SdfPathVector proto_targets;
            if (pxr::UsdRelationship rel = instancer.GetPrototypesRel()) {
                rel.GetTargets(&proto_targets);
            }
            pxr::VtIntArray proto_indices;
            instancer.GetProtoIndicesAttr().Get(&proto_indices, tc);
            if (proto_targets.empty() || proto_indices.empty()) {
                continue;
            }
            size_t n_pi = proto_indices.size();
            pxr::VtVec3fArray positions;
            if (instancer.GetPositionsAttr().Get(&positions, tc) && !positions.empty()) {
                n_pi = std::min(n_pi, positions.size());
            } else {
                continue;
            }
            const std::vector<bool> mask = instancer.ComputeMaskAtTime(tc);
            std::vector<size_t> per_target_count(proto_targets.size(), 0);
            for (size_t i = 0; i < n_pi; ++i) {
                if (!mask.empty() && i < mask.size() && !mask[i]) {
                    continue;
                }
                const int32_t pidx = proto_indices[i];
                if (pidx >= 0 && static_cast<size_t>(pidx) < proto_targets.size()) {
                    per_target_count[static_cast<size_t>(pidx)] += 1;
                }
            }

            for (size_t p_idx = 0; p_idx < proto_targets.size(); ++p_idx) {
                const size_t cnt = per_target_count[p_idx];
                if (cnt == 0) {
                    continue;
                }
                pxr::UsdPrim proto_prim = stage->GetPrimAtPath(proto_targets[p_idx]);
                if (!proto_prim || !proto_prim.IsValid() || !proto_prim.IsActive()) {
                    continue;
                }
                auto has_own_invisible = [&](const pxr::UsdPrim& p) -> bool {
                    if (!p || !p.IsA<pxr::UsdGeomImageable>()) return false;
                    pxr::UsdAttribute va = pxr::UsdGeomImageable(p).GetVisibilityAttr();
                    if (!va || !va.HasAuthoredValueOpinion()) return false;
                    pxr::TfToken tok;
                    return va.Get(&tok, tc) && tok == pxr::UsdGeomTokens->invisible;
                };
                if (has_own_invisible(proto_prim)) {
                    continue;
                }
                pxr::UsdPrimRange sub_range(proto_prim, pxr::UsdTraverseInstanceProxies());
                for (auto sub_it = sub_range.begin(); sub_it != sub_range.end(); ++sub_it) {
                    const pxr::UsdPrim& sub_prim = *sub_it;
                    if (!sub_prim.IsActive()) {
                        continue;
                    }
                    if (has_own_invisible(sub_prim)) {
                        sub_it.PruneChildren();
                        continue;
                    }
                    if (sub_prim.IsA<pxr::UsdGeomMesh>()) {
                        const pxr::SdfPath& sp = sub_prim.GetPath();
                        const std::string sp_str = sp.GetString();
                        if (seen_paths.insert(sp_str).second) {
                            target_prims.push_back(sub_prim);
                        }
                        pi_extra_counts[sp_str] += cnt;
                        for (const auto& pi_root : pi_root_paths) {
                            if (sp.HasPrefix(pi_root)) {
                                pi_internal_proto_meshes.insert(sp_str);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    std::vector<ExtractedMeshData> protos;
    protos.reserve(std::min<size_t>(target_prims.size(), 4096));
    std::vector<MeshInstanceRec> instances;
    instances.reserve(target_prims.size());

    std::unordered_map<std::string, uint32_t> proto_source_map;
    std::unordered_map<ContentKey, uint32_t, ContentKeyHash> proto_content_map;
    proto_source_map.reserve(target_prims.size());
    proto_content_map.reserve(target_prims.size());

    size_t source_dedup_hits = 0;
    size_t content_dedup_hits = 0;

    for (const auto& prim : target_prims) {
        pxr::UsdGeomMesh mesh(prim);
        const pxr::UsdAttribute pts_attr = mesh.GetPointsAttr();
        const bool is_dynamic =
            (pts_attr && pts_attr.GetNumTimeSamples() > 1) ||
            skel_helper.is_potentially_deforming(prim);

        std::string src_key;
        if (!is_dynamic) {
            // Point-read-free O(1) GetPropertyStack(tc) lookup BEFORE reading any geometry array
            src_key = build_property_source_key(prim, tc);
            auto it_src = proto_source_map.find(src_key);
            if (it_src != proto_source_map.end()) {
                const uint32_t pid = it_src->second;
                MeshInstanceRec irec;
                irec.prim_path = prim.GetPath().GetString();
                irec.proto_id = pid;
                const pxr::GfMatrix4d mat = xform_cache.GetLocalToWorldTransform(prim);
                std::memcpy(irec.world_mat, mat.GetArray(), 16 * sizeof(double));
                if (pxr::UsdAttribute do_attr = pxr::UsdGeomGprim(prim).GetDisplayOpacityAttr()) {
                    if (do_attr.HasValue()) {
                        pxr::VtFloatArray do_vals;
                        if (do_attr.Get(&do_vals, tc) && !do_vals.empty()) {
                            irec.display_opacity = std::max(0.0f, std::min(1.0f, do_vals[0]));
                            irec.has_display_opacity = true;
                        }
                    }
                }
                cage_faces += protos[pid].counts.size();
                instances.push_back(std::move(irec));
                source_dedup_hits += 1;
                continue;
            }
        }

        ExtractedMeshData md;
        if (!read_mesh_prim(prim, tc, xform_cache, skel_helper, md)) {
            continue;
        }

        uint32_t pid = 0;
        bool reused = false;
        if (!is_dynamic && !md.is_skinned && !md.has_points_time_samples) {
            const ContentKey ck = make_content_key(md);
            auto it_ck = proto_content_map.find(ck);
            if (it_ck != proto_content_map.end()) {
                pid = it_ck->second;
                reused = true;
                content_dedup_hits += 1;
                if (!src_key.empty()) {
                    proto_source_map.emplace(src_key, pid);
                }
            } else {
                pid = static_cast<uint32_t>(protos.size());
                if (!src_key.empty()) {
                    proto_source_map.emplace(src_key, pid);
                }
                proto_content_map.emplace(ck, pid);
            }
        } else {
            pid = static_cast<uint32_t>(protos.size());
        }

        MeshInstanceRec irec;
        irec.prim_path = md.prim_path;
        irec.proto_id = pid;
        std::memcpy(irec.world_mat, md.world_mat, 16 * sizeof(double));
        irec.display_opacity = md.display_opacity;
        irec.has_display_opacity = md.has_display_opacity;
        irec.is_skinned = md.is_skinned;
        irec.has_points_time_samples = md.has_points_time_samples;
        irec.skel_path = md.skel_path;

        if (!reused) {
            cage_faces += md.counts.size();
            protos.push_back(std::move(md));
        } else {
            cage_faces += protos[pid].counts.size();
        }
        instances.push_back(std::move(irec));
    }

    const bool auto_budget_ok = !(auto_subdiv_active && subdiv_level < 0 && cage_faces > 150000);

    if (build_triangulated && !protos.empty()) {
        std::vector<size_t> build_indices;
        build_indices.reserve(protos.size());
        for (size_t i = 0; i < protos.size(); ++i) {
            if (!mesh_needs_subdiv(protos[i], subdiv_level, auto_subdiv_active, auto_budget_ok)) {
                build_indices.push_back(i);
            }
        }

        const int64_t n_build = static_cast<int64_t>(build_indices.size());
        if (n_build > 0) {
            nb::gil_scoped_release gil_rel;
            if (n_build >= 4) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int64_t bi = 0; bi < n_build; ++bi) {
                    build_mesh_geometry(protos[build_indices[bi]]);
                }
            } else {
                for (size_t idx : build_indices) {
                    build_mesh_geometry(protos[idx]);
                }
            }
        }
    }

    auto estimate_proto_tris = [](const ExtractedMeshData& p) -> size_t {
        if (p.triangulated) return p.orig_tris;
        size_t t = 0;
        for (int32_t c : p.counts) {
            if (c >= 3) t += static_cast<size_t>(c - 2);
        }
        return t;
    };

    std::vector<size_t> proto_instance_counts(protos.size(), 0);
    size_t point_instancer_instances = 0;
    for (const auto& inst : instances) {
        if (inst.proto_id < proto_instance_counts.size()) {
            size_t add_cnt = 1;
            auto it_pi = pi_extra_counts.find(inst.prim_path);
            if (it_pi != pi_extra_counts.end() && it_pi->second > 0) {
                point_instancer_instances += it_pi->second;
                add_cnt = pi_internal_proto_meshes.count(inst.prim_path)
                    ? it_pi->second
                    : (1 + it_pi->second);
            }
            proto_instance_counts[inst.proto_id] += add_cnt;
        }
    }

    size_t unique_orig_tris = 0;
    size_t raw_total_tris = 0;
    for (size_t i = 0; i < protos.size(); ++i) {
        const size_t pt = estimate_proto_tris(protos[i]);
        const size_t cnt = std::max<size_t>(1, proto_instance_counts[i]);
        unique_orig_tris += pt;
        raw_total_tris += pt * cnt;
    }

    const bool exceed_unique = (auto_lod_poly_budget > 0 && unique_orig_tris > auto_lod_poly_budget);
    const bool exceed_instanced = (auto_lod_instanced_budget > 0 && raw_total_tris > auto_lod_instanced_budget);
    const bool extreme_scene = exceed_instanced && (raw_total_tris > auto_lod_instanced_budget * 2);

    size_t lod_meshes_count = 0;
    bool lod_applied_any = false;
    if (build_triangulated && auto_lod_enabled && (exceed_unique || exceed_instanced)) {
        std::vector<size_t> lod_indices;
        size_t fixed_unique_tris = 0;
        size_t fixed_inst_tris = 0;
        size_t cand_unique_tris = 0;
        size_t cand_inst_tris = 0;

        for (size_t i = 0; i < protos.size(); ++i) {
            const size_t pt = protos[i].triangulated ? protos[i].orig_tris : estimate_proto_tris(protos[i]);
            const size_t cnt = std::max<size_t>(1, proto_instance_counts[i]);
            const bool is_cand = protos[i].triangulated && (
                (pt > auto_lod_min_mesh_tris) ||
                (exceed_instanced && (pt * cnt > 50000) && (pt > 400)) ||
                (extreme_scene && (pt > 2500) && (pt * cnt > 12000))
            );
            if (is_cand) {
                lod_indices.push_back(i);
                cand_unique_tris += pt;
                cand_inst_tris += pt * cnt;
            } else {
                fixed_unique_tris += pt;
                fixed_inst_tris += pt * cnt;
            }
        }

        if (!lod_indices.empty() && cand_unique_tris > 0) {
            const size_t avail_unique = exceed_unique
                ? ((auto_lod_poly_budget > fixed_unique_tris)
                    ? (auto_lod_poly_budget - fixed_unique_tris)
                    : std::max<size_t>(cand_unique_tris / 10, 4000))
                : cand_unique_tris;
            const size_t raw_avail_inst = exceed_instanced
                ? ((auto_lod_instanced_budget > fixed_inst_tris)
                    ? (auto_lod_instanced_budget - fixed_inst_tris)
                    : std::max<size_t>(cand_inst_tris / 10, 4000))
                : cand_inst_tris;
            // Compensate for discrete grid-clustering headroom so final rendered tris land cleanly within budget
            const size_t avail_inst = exceed_instanced && extreme_scene
                ? std::max<size_t>((raw_avail_inst * 78) / 100, 4000)
                : raw_avail_inst;

            auto compute_proto_params = [&](size_t idx, double k) -> std::pair<double, size_t> {
                const size_t cnt = std::max<size_t>(1, proto_instance_counts[idx]);
                const size_t orig = std::max<size_t>(1, protos[idx].orig_tris);
                const size_t min_t = (cnt >= 1000) ? 64
                                   : ((cnt >= 200) ? 400
                                   : ((cnt >= 50) ? 800
                                   : ((cnt >= 10) ? 1500 : (extreme_scene ? 2500 : 4000))));
                const double floor_r = (cnt >= 1000) ? 0.004
                                     : ((cnt >= 20) ? 0.008
                                     : ((cnt >= 5) ? 0.015 : (extreme_scene ? 0.025 : 0.05)));
                const double min_r = std::min(1.0, std::max(floor_r, static_cast<double>(min_t) / static_cast<double>(orig)));
                const double weight = 1.0 / std::pow(static_cast<double>(cnt), 0.65);
                const double max_r = (exceed_unique && !exceed_instanced && cnt == 1) ? 0.90 : 1.0;
                const double r = std::clamp(k * weight, min_r, max_r);
                return {r, min_t};
            };

            // Solve for scale factor k via binary search so both unique and instanced budgets are respected
            double lo = 0.001, hi = 32.0;
            for (int iter = 0; iter < 28; ++iter) {
                const double mid = 0.5 * (lo + hi);
                double sum_u = 0.0;
                double sum_i = 0.0;
                for (size_t idx : lod_indices) {
                    const size_t cnt = std::max<size_t>(1, proto_instance_counts[idx]);
                    const double orig = static_cast<double>(protos[idx].orig_tris);
                    const double r = compute_proto_params(idx, mid).first;
                    const double t_est = orig * r;
                    sum_u += t_est;
                    sum_i += t_est * static_cast<double>(cnt);
                }
                const bool ok_u = !exceed_unique || (sum_u <= static_cast<double>(avail_unique));
                const bool ok_i = !exceed_instanced || (sum_i <= static_cast<double>(avail_inst));
                if (ok_u && ok_i) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const double best_k = lo;

            std::vector<size_t> active_lod_indices;
            std::vector<size_t> active_lod_targets;
            active_lod_indices.reserve(lod_indices.size());
            active_lod_targets.reserve(lod_indices.size());
            for (size_t idx : lod_indices) {
                const auto [r, min_t] = compute_proto_params(idx, best_k);
                if (r >= 0.96) {
                    continue;  // Keep 1x hero meshes untouched when instanced props absorb the budget
                }
                const size_t target_t = std::max<size_t>(
                    min_t,
                    static_cast<size_t>(std::llround(static_cast<double>(protos[idx].orig_tris) * r))
                );
                if (target_t < protos[idx].orig_tris) {
                    active_lod_indices.push_back(idx);
                    active_lod_targets.push_back(target_t);
                }
            }

            const int64_t n_lod = static_cast<int64_t>(active_lod_indices.size());
            if (n_lod > 0) {
                {
                    nb::gil_scoped_release gil_rel;
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int64_t li = 0; li < n_lod; ++li) {
                        ExtractedMeshData& pm = protos[active_lod_indices[li]];
                        const size_t target_t = active_lod_targets[li];
                        uc_lod::DecimateResult dec;
                        const float* uv_p = !pm.uvs.empty() ? pm.uvs.data() : nullptr;
                        const float* uv1_p = !pm.uvs1.empty() ? pm.uvs1.data() : nullptr;
                        const float* sn_p = !pm.smooth_norms.empty() ? pm.smooth_norms.data() : nullptr;
                        const bool has_auth_uv = !pm.raw_uvs.empty();
                        if (uc_lod::decimate_triangulated_mesh(
                                pm.verts.data(), sn_p, uv_p, uv1_p, pm.tri_idx.size(),
                                has_auth_uv, pm.is_left_handed, target_t, dec) && dec.applied) {
                            pm.pts = std::move(dec.pts);
                            pm.tri_idx = std::move(dec.tri_idx);
                            pm.counts.assign(dec.final_tris, 3);
                            pm.indices = pm.tri_idx;
                            pm.wire_idx.clear();
                            pm.fv_map.clear();
                            pm.verts = std::move(dec.verts);
                            pm.smooth_norms = std::move(dec.smooth_norms);
                            pm.flat_norms = std::move(dec.flat_norms);
                            pm.uvs = std::move(dec.uvs);
                            if (!dec.uvs1.empty()) {
                                pm.uvs1 = std::move(dec.uvs1);
                            }
                            pm.tangents = std::move(dec.tangents);
                            pm.tangent_signs = std::move(dec.tangent_signs);
                            pm.wire_lines = std::move(dec.wire_lines);
                            pm.p_min[0] = dec.p_min[0]; pm.p_min[1] = dec.p_min[1]; pm.p_min[2] = dec.p_min[2];
                            pm.p_max[0] = dec.p_max[0]; pm.p_max[1] = dec.p_max[1]; pm.p_max[2] = dec.p_max[2];
                            pm.lod_applied = true;
                            pm.final_tris = dec.final_tris;
                        }
                    }
                }
                for (size_t idx : active_lod_indices) {
                    if (protos[idx].lod_applied) {
                        lod_meshes_count += 1;
                        lod_applied_any = true;
                    }
                }
            }
        }
    }

    size_t unique_final_tris = 0;
    size_t instanced_final_tris = 0;
    for (size_t i = 0; i < protos.size(); ++i) {
        const size_t ft = protos[i].triangulated ? protos[i].final_tris : estimate_proto_tris(protos[i]);
        const size_t cnt = std::max<size_t>(1, proto_instance_counts[i]);
        unique_final_tris += ft;
        instanced_final_tris += ft * cnt;
    }

    // Export each unique prototype ONCE into protos_dict; share Python references cleanly
    nb::dict protos_dict;
    std::vector<nb::dict> py_protos(protos.size());
    for (size_t pid = 0; pid < protos.size(); ++pid) {
        auto& m = protos[pid];
        nb::dict d;
        const size_t n_pts = m.pts.size() / 3;
        const size_t n_uvs = m.raw_uvs.size() / 2;
        const size_t n_uvs1 = m.raw_uvs1.size() / 2;
        const size_t n_rn = m.raw_norms.size() / 3;
        const size_t n_dc = m.raw_display_color.size() / 3;

        d["proto_id"] = pid;
        d["pts"] = uc_native::make_owned_2d(std::move(m.pts), n_pts, 3);
        d["counts"] = uc_native::make_owned_1d(std::move(m.counts));
        d["indices"] = uc_native::make_owned_1d(std::move(m.indices));
        d["raw_uvs"] = (n_uvs > 0) ? nb::cast(uc_native::make_owned_2d(std::move(m.raw_uvs), n_uvs, 2)) : nb::none();
        d["uv_is_fv"] = m.uv_is_fv;
        d["raw_uvs1"] = (n_uvs1 > 0) ? nb::cast(uc_native::make_owned_2d(std::move(m.raw_uvs1), n_uvs1, 2)) : nb::none();
        d["uv1_is_fv"] = m.uv1_is_fv;
        d["raw_norms"] = (n_rn > 0) ? nb::cast(uc_native::make_owned_2d(std::move(m.raw_norms), n_rn, 3)) : nb::none();
        d["normals_interp"] = m.normals_interp;
        d["raw_display_color"] = (n_dc > 0) ? nb::cast(uc_native::make_owned_2d(std::move(m.raw_display_color), n_dc, 3)) : nb::none();
        d["subdiv_scheme"] = m.subdiv_scheme;
        d["interp_boundary"] = m.interp_boundary;
        d["fvar_linear_mode"] = m.fvar_linear_mode;
        d["is_left_handed"] = m.is_left_handed;
        d["double_sided"] = m.double_sided;
        d["lod_applied"] = m.lod_applied;
        d["orig_tris"] = m.orig_tris;
        d["final_tris"] = m.final_tris;

        d["triangulated"] = m.triangulated;
        if (m.triangulated) {
            const size_t n_verts = m.tri_idx.size();
            const size_t n_wire = m.wire_lines.size() / 3;
            d["tri_idx"] = uc_native::make_owned_1d(std::move(m.tri_idx));
            d["wire_idx"] = uc_native::make_owned_1d(std::move(m.wire_idx));
            d["fv_map"] = uc_native::make_owned_1d(std::move(m.fv_map));
            d["verts"] = uc_native::make_owned_2d(std::move(m.verts), n_verts, 3);
            d["wire_lines"] = uc_native::make_owned_2d(std::move(m.wire_lines), n_wire, 3);
            d["uvs"] = uc_native::make_owned_2d(std::move(m.uvs), n_verts, 2);
            d["uvs1"] = !m.uvs1.empty() ? nb::cast(uc_native::make_owned_2d(std::move(m.uvs1), n_verts, 2)) : nb::none();
            d["flat_norms"] = uc_native::make_owned_2d(std::move(m.flat_norms), n_verts, 3);
            d["smooth_norms"] = uc_native::make_owned_2d(std::move(m.smooth_norms), n_verts, 3);
            d["tangents"] = uc_native::make_owned_2d(std::move(m.tangents), n_verts, 3);
            d["tangent_signs"] = uc_native::make_owned_1d(std::move(m.tangent_signs));
            d["l_min"] = nb::make_tuple(static_cast<double>(m.p_min[0]), static_cast<double>(m.p_min[1]), static_cast<double>(m.p_min[2]));
            d["l_max"] = nb::make_tuple(static_cast<double>(m.p_max[0]), static_cast<double>(m.p_max[1]), static_cast<double>(m.p_max[2]));
        }

        py_protos[pid] = d;
        protos_dict[nb::cast(pid)] = d;
    }

    nb::dict meshes_dict;
    for (auto& inst : instances) {
        nb::dict idict;
        idict["proto_id"] = inst.proto_id;
        idict["proto"] = py_protos[inst.proto_id];
        idict["has_display_opacity"] = inst.has_display_opacity;
        idict["display_opacity"] = inst.display_opacity;
        idict["is_skinned"] = inst.is_skinned;
        idict["skel_path"] = inst.skel_path.empty() ? nb::none() : nb::cast(inst.skel_path);
        idict["has_points_time_samples"] = inst.has_points_time_samples;
        std::vector<double> wmat(inst.world_mat, inst.world_mat + 16);
        idict["world_mat"] = uc_native::make_owned_2d(std::move(wmat), 4, 4);
        meshes_dict[nb::cast(inst.prim_path)] = idict;
    }

    nb::dict stats_dict;
    stats_dict["total_instances"] = instances.size();
    stats_dict["unique_protos"] = protos.size();
    stats_dict["source_dedup_hits"] = source_dedup_hits;
    stats_dict["content_dedup_hits"] = content_dedup_hits;
    stats_dict["raw_total_tris"] = raw_total_tris;
    stats_dict["unique_orig_tris"] = unique_orig_tris;
    stats_dict["lod_total_tris"] = unique_final_tris;
    stats_dict["lod_instanced_tris"] = instanced_final_tris;
    stats_dict["lod_applied"] = lod_applied_any;
    stats_dict["lod_meshes_count"] = lod_meshes_count;
    stats_dict["point_instancer_instances"] = point_instancer_instances;

    nb::dict out;
    out["cage_faces"] = cage_faces;
    out["auto_budget_ok"] = auto_budget_ok;
    out["prototypes"] = protos_dict;
    out["meshes"] = meshes_dict;
    out["stats"] = stats_dict;
    return out;
}

nb::dict extract_point_instancer(
    int64_t stage_id,
    const std::string& instancer_path,
    double time_code
) {
    pxr::UsdStageRefPtr stage = resolve_stage(stage_id);
    const pxr::UsdTimeCode tc = to_usd_tc(time_code);
    pxr::UsdPrim prim = stage->GetPrimAtPath(pxr::SdfPath(instancer_path));
    nb::dict out;
    if (!prim || !prim.IsValid() || !prim.IsA<pxr::UsdGeomPointInstancer>()) {
        out["ok"] = false;
        return out;
    }

    pxr::UsdGeomPointInstancer instancer(prim);
    pxr::SdfPathVector proto_targets;
    if (pxr::UsdRelationship rel = instancer.GetPrototypesRel()) {
        rel.GetTargets(&proto_targets);
    }
    pxr::VtIntArray proto_indices;
    instancer.GetProtoIndicesAttr().Get(&proto_indices, tc);
    if (proto_targets.empty() || proto_indices.empty()) {
        out["ok"] = false;
        return out;
    }

    pxr::VtMatrix4dArray inst_local_mats;
    if (!instancer.ComputeInstanceTransformsAtTime(&inst_local_mats, tc, tc) || inst_local_mats.empty()) {
        out["ok"] = false;
        return out;
    }

    const std::vector<bool> mask = instancer.ComputeMaskAtTime(tc);
    std::vector<int32_t> vis_proto;
    if (!mask.empty() && mask.size() == proto_indices.size()) {
        vis_proto.reserve(proto_indices.size());
        for (size_t i = 0; i < proto_indices.size(); ++i) {
            if (mask[i]) {
                vis_proto.push_back(proto_indices[i]);
            }
        }
    } else {
        vis_proto.assign(proto_indices.cbegin(), proto_indices.cend());
    }

    const size_t n = std::min(vis_proto.size(), inst_local_mats.size());
    if (n == 0) {
        out["ok"] = false;
        return out;
    }

    pxr::UsdGeomXformCache xform_cache(tc);
    const pxr::GfMatrix4d iw_d = xform_cache.GetLocalToWorldTransform(prim);
    float iw[16];
    const double* iw_ptr = iw_d.GetArray();
    for (int k = 0; k < 16; ++k) {
        iw[k] = static_cast<float>(iw_ptr[k]);
    }

    // Group matrices per prototype index in C++ (mat = vis_l * iw, row-vector convention)
    std::unordered_map<int32_t, std::vector<float>> grouped;
    for (size_t i = 0; i < n; ++i) {
        const int32_t p_idx = vis_proto[i];
        if (p_idx < 0 || static_cast<size_t>(p_idx) >= proto_targets.size()) {
            continue;
        }
        auto& vec = grouped[p_idx];
        const size_t off = vec.size();
        vec.resize(off + 16);
        const double* lp = inst_local_mats[i].GetArray();
        float l[16];
        for (int k = 0; k < 16; ++k) {
            l[k] = static_cast<float>(lp[k]);
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                vec[off + r * 4 + c] =
                    l[r * 4 + 0] * iw[0 * 4 + c] +
                    l[r * 4 + 1] * iw[1 * 4 + c] +
                    l[r * 4 + 2] * iw[2 * 4 + c] +
                    l[r * 4 + 3] * iw[3 * 4 + c];
            }
        }
    }

    const bool has_animated =
        instancer.GetPositionsAttr().GetNumTimeSamples() > 1 ||
        instancer.GetOrientationsAttr().GetNumTimeSamples() > 1 ||
        instancer.GetScalesAttr().GetNumTimeSamples() > 1 ||
        instancer.GetProtoIndicesAttr().GetNumTimeSamples() > 1;

    nb::list groups_list;
    for (auto& kv : grouped) {
        const int32_t p_idx = kv.first;
        const size_t k_cnt = kv.second.size() / 16;
        if (k_cnt == 0) continue;
        float* heap = new float[kv.second.size()];
        std::memcpy(heap, kv.second.data(), kv.second.size() * sizeof(float));
        nb::capsule owner(heap, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        size_t shape[3] = {k_cnt, 4, 4};
        nb::ndarray<nb::numpy, float, nb::ndim<3>> mats_arr(heap, 3, shape, owner);
        groups_list.append(nb::make_tuple(p_idx, proto_targets[p_idx].GetString(), mats_arr));
    }

    out["ok"] = true;
    out["has_animated"] = has_animated;
    out["groups"] = groups_list;
    return out;
}

std::tuple<
    nb::ndarray<nb::numpy, uint8_t>,
    nb::ndarray<nb::numpy, double>
> extract_xforms(
    int64_t stage_id,
    const std::vector<std::string>& prim_paths,
    double time_code
) {
    pxr::UsdStageRefPtr stage = resolve_stage(stage_id);
    const pxr::UsdTimeCode tc = to_usd_tc(time_code);
    pxr::UsdGeomXformCache xform_cache(tc);

    const size_t n = prim_paths.size();
    std::vector<uint8_t> valid(n, 0);
    double* mats = new double[n * 16];
    std::memset(mats, 0, n * 16 * sizeof(double));

    for (size_t i = 0; i < n; ++i) {
        pxr::UsdPrim prim = stage->GetPrimAtPath(pxr::SdfPath(prim_paths[i]));
        if (!prim || !prim.IsValid() || !prim.IsActive()) {
            continue;
        }
        const pxr::GfMatrix4d mat = xform_cache.GetLocalToWorldTransform(prim);
        std::memcpy(mats + i * 16, mat.GetArray(), 16 * sizeof(double));
        valid[i] = 1;
    }

    nb::capsule owner(mats, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    size_t shape[3] = {n, 4, 4};
    return std::make_tuple(
        uc_native::make_owned_1d(std::move(valid)),
        nb::ndarray<nb::numpy, double>(mats, 3, shape, owner)
    );
}

nb::dict extract_skinned_points(
    int64_t stage_id,
    const std::vector<std::string>& prim_paths,
    double time_code,
    const std::vector<std::string>& muted_anim_paths
) {
    pxr::UsdStageRefPtr stage = resolve_stage(stage_id);
    const pxr::UsdTimeCode tc = to_usd_tc(time_code);
    NativeSkelHelper skel_helper(muted_anim_paths);

    nb::dict out;
    for (const auto& p_str : prim_paths) {
        pxr::UsdPrim prim = stage->GetPrimAtPath(pxr::SdfPath(p_str));
        if (!prim || !prim.IsValid() || !prim.IsActive() || !prim.IsA<pxr::UsdGeomMesh>()) {
            continue;
        }
        pxr::UsdGeomMesh mesh(prim);
        pxr::VtVec3fArray pts;
        if (!mesh.GetPointsAttr().Get(&pts, tc) || pts.empty()) {
            continue;
        }
        pxr::UsdPrim skel_prim;
        pxr::VtVec3fArray skinned_pts;
        if (skel_helper.compute_skinned_points(prim, tc, pts, skinned_pts, skel_prim)) {
            pts = std::move(skinned_pts);
        }
        const size_t n_pts = pts.size();
        std::vector<float> pts_vec(n_pts * 3);
        std::memcpy(pts_vec.data(), pts.cdata(), n_pts * 3 * sizeof(float));

        float minx = pts_vec[0], miny = pts_vec[1], minz = pts_vec[2];
        float maxx = minx, maxy = miny, maxz = minz;
        for (size_t v = 1; v < n_pts; ++v) {
            const float x = pts_vec[v * 3];
            const float y = pts_vec[v * 3 + 1];
            const float z = pts_vec[v * 3 + 2];
            if (x < minx) minx = x;
            if (y < miny) miny = y;
            if (z < minz) minz = z;
            if (x > maxx) maxx = x;
            if (y > maxy) maxy = y;
            if (z > maxz) maxz = z;
        }
        out[nb::cast(p_str)] = nb::make_tuple(
            uc_native::make_owned_2d(std::move(pts_vec), n_pts, 3),
            nb::make_tuple(static_cast<double>(minx), static_cast<double>(miny), static_cast<double>(minz)),
            nb::make_tuple(static_cast<double>(maxx), static_cast<double>(maxy), static_cast<double>(maxz))
        );
    }
    return out;
}

}  // namespace uc_usd
