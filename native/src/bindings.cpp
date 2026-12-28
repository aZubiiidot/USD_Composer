#include "dds_cache.hpp"
#include "gl_batch_dispatch.hpp"
#include "mesh_decimator.hpp"
#include "native_ops.hpp"
#include <algorithm>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#ifdef UC_HAS_OPTIX
#include "optix_internal.hpp"
#include <nanobind/stl/list.h>
#include <stdexcept>
#endif

#ifdef UC_HAS_MDL
#include "mdl_compiler.hpp"
#include <nanobind/stl/vector.h>
#include <stdexcept>
#endif

#ifdef UC_HAS_OPENUSD
#include "usd_fast_extract.hpp"
#endif

#ifdef UC_HAS_MATERIALX_SHADERGEN
#include "mtlx_shadergen.hpp"
#include <nanobind/stl/vector.h>
#endif

NB_MODULE(usd_composer_native, m) {
    m.doc() = "C++20 + OpenMP + AVX2 geometry, triangulation, tangent, LBVH, and OptiX interop for USDComposer";

    m.def(
        "triangulate_mesh_arrays",
        &uc_native::triangulate_mesh_arrays,
        nb::arg("counts"),
        nb::arg("indices")
    );

    m.def(
        "compute_tri_and_angle_normals",
        &uc_native::compute_tri_and_angle_normals,
        nb::arg("pts"),
        nb::arg("tri_idx"),
        nb::arg("is_left_handed")
    );

    m.def(
        "compute_tri_tangents",
        &uc_native::compute_tri_tangents,
        nb::arg("verts"),
        nb::arg("uvs")
    );

    m.def(
        "compute_tri_aabbs",
        &uc_native::compute_tri_aabbs,
        nb::arg("verts")
    );

    m.def(
        "build_lbvh_with_meta",
        &uc_native::build_lbvh_with_meta,
        nb::arg("tri_mins"),
        nb::arg("tri_maxs"),
        nb::arg("tri_cents"),
        nb::arg("max_leaf") = 4
    );

    m.def(
        "subdivide_fvar_uvs_cc",
        &uc_native::subdivide_fvar_uvs_cc,
        nb::arg("fv_uvs"),
        nb::arg("indices"),
        nb::arg("face_ids"),
        nb::arg("face_sizes"),
        nb::arg("next_c"),
        nb::arg("prev_c"),
        nb::arg("catmull_clark") = true,
        nb::arg("fvar_linear_mode") = "cornersPlus1"
    );

    m.def(
        "subdivide_quads_cc",
        &uc_native::subdivide_quads_cc,
        nb::arg("pts"),
        nb::arg("quads"),
        nb::arg("catmull_clark") = true,
        nb::arg("interpolate_boundary") = "edgeAndCorner"
    );

    m.def("has_optix_support", []() -> bool {
#ifdef UC_HAS_OPTIX
        return true;
#else
        return false;
#endif
    });

    m.def("get_cuda_mem_info", []() -> std::tuple<uint64_t, uint64_t> {
#ifdef UC_HAS_OPTIX
        size_t free_b = 0;
        size_t total_b = 0;
        cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
        if (err != cudaSuccess) {
            cudaGetLastError();
            cudaFree(0);
            err = cudaMemGetInfo(&free_b, &total_b);
        }
        if (err == cudaSuccess) {
            return std::make_tuple(static_cast<uint64_t>(free_b), static_cast<uint64_t>(total_b));
        }
        cudaGetLastError();
#endif
        return std::make_tuple(uint64_t(0), uint64_t(0));
    });

#ifdef UC_HAS_OPTIX
    nb::class_<uc_optix::OptixInteropSession>(m, "OptixInteropSession")
        .def(nb::init<>())
        .def("is_initialized", [](const uc_optix::OptixInteropSession& self) {
            return self.ctx_state().initialized();
        })
        .def("init_with_current_gl", [](uc_optix::OptixInteropSession& self, bool debug_validation) {
            std::string err;
            if (!self.init_with_current_gl(debug_validation, err)) {
                throw std::runtime_error(err);
            }
            const auto& cs = self.ctx_state();
            nb::dict info;
            info["device_name"] = cs.device_name();
            info["cuda_device"] = cs.cuda_device();
            info["cuda_driver_version"] = cs.cuda_driver_version();
            info["cuda_runtime_version"] = cs.cuda_runtime_version();
            info["optix_version"] = OPTIX_VERSION;
            info["ser_flags"] = cs.ser_flags();
            info["validation_enabled"] = cs.validation_enabled();
            info["optix_cache_location"] = cs.cache_location();
            return info;
        }, nb::arg("debug_validation") = false)
        .def("cleanup", &uc_optix::OptixInteropSession::cleanup)
        .def("ensure_linear_aovs", [](uc_optix::OptixInteropSession& self, uint32_t width, uint32_t height) {
            std::string err;
            if (!self.ensure_linear_aovs(width, height, err)) {
                throw std::runtime_error(err);
            }
            return std::make_tuple(self.color_dev_ptr(), self.albedo_dev_ptr(), self.normal_depth_dev_ptr());
        }, nb::arg("width"), nb::arg("height"))
        .def("motion_dev_ptr", &uc_optix::OptixInteropSession::motion_dev_ptr)
        .def("prev_normal_depth_dev_ptr", &uc_optix::OptixInteropSession::prev_normal_depth_dev_ptr)
        .def("demod_dev_ptr", &uc_optix::OptixInteropSession::demod_dev_ptr)
        .def("spec_albedo_dev_ptr", &uc_optix::OptixInteropSession::spec_albedo_dev_ptr)
        .def("svgf_out_dev_ptr", &uc_optix::OptixInteropSession::svgf_out_dev_ptr)
        .def("register_gl_image", [](uc_optix::OptixInteropSession& self, const std::string& slot, uint32_t tex_id, uint32_t width, uint32_t height) {
            std::string err;
            if (!self.register_gl_image(slot, tex_id, width, height, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("slot"), nb::arg("gl_tex_id"), nb::arg("width"), nb::arg("height"))
        .def("unregister_gl_image", &uc_optix::OptixInteropSession::unregister_gl_image, nb::arg("slot"))
        .def("release_transient_buffers", &uc_optix::OptixInteropSession::release_transient_buffers)
        .def("aov_vram_bytes", &uc_optix::OptixInteropSession::aov_vram_bytes)
        .def("copy_linear_to_gl_image", [](uc_optix::OptixInteropSession& self, const std::string& slot, uint64_t src_dev_ptr, uint32_t width, uint32_t height) {
            std::string err;
            if (!self.copy_linear_to_gl_image(slot, src_dev_ptr, width, height, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("slot"), nb::arg("src_dev_ptr"), nb::arg("width"), nb::arg("height"))
        .def("map_gl_buffer", [](uc_optix::OptixInteropSession& self, uint32_t gl_buf_id) {
            uint64_t ptr = 0;
            size_t bytes = 0;
            std::string err;
            if (!self.map_gl_buffer(gl_buf_id, ptr, bytes, err)) {
                throw std::runtime_error(err);
            }
            return std::make_tuple(ptr, bytes);
        }, nb::arg("gl_buf_id"))
        .def("unmap_gl_buffer", [](uc_optix::OptixInteropSession& self, uint32_t gl_buf_id) {
            std::string err;
            if (!self.unmap_gl_buffer(gl_buf_id, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("gl_buf_id"))
        .def("unregister_gl_buffer", &uc_optix::OptixInteropSession::unregister_gl_buffer, nb::arg("gl_buf_id"))
        .def("launch_interop_smoke", [](
            uc_optix::OptixInteropSession& self,
            const std::string& module_path,
            uint32_t color_tex_id,
            uint32_t albedo_tex_id,
            uint32_t gbuf_tex_id,
            uint32_t width,
            uint32_t height,
            nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> eye_pos,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> inv_view,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> inv_proj
        ) {
            if (eye_pos.shape(0) < 3 || inv_view.size() < 16 || inv_proj.size() < 16) {
                throw std::runtime_error("eye_pos(3), inv_view(4,4), inv_proj(4,4) shapes required");
            }
            std::string err;
            if (!self.launch_interop_smoke(
                module_path,
                color_tex_id,
                albedo_tex_id,
                gbuf_tex_id,
                width,
                height,
                eye_pos.data(),
                inv_view.data(),
                inv_proj.data(),
                err
            )) {
                throw std::runtime_error(err);
            }
        },
            nb::arg("module_path"),
            nb::arg("color_tex_id"),
            nb::arg("albedo_tex_id"),
            nb::arg("gbuf_tex_id"),
            nb::arg("width"),
            nb::arg("height"),
            nb::arg("eye_pos"),
            nb::arg("inv_view"),
            nb::arg("inv_proj")
        );

    auto m_scene_mgr = nb::class_<uc_optix::OptixSceneManager>(m, "OptixSceneManager")
        .def(nb::init<>())
        .def("init", [](uc_optix::OptixSceneManager& self, uc_optix::OptixInteropSession& sess, const std::string& pt_mod, const std::string& vbo_ptx) {
            std::string err;
            if (!self.init(&sess, pt_mod, vbo_ptx, err)) throw std::runtime_error(err);
        }, nb::arg("session"), nb::arg("pt_module_path"), nb::arg("vbo_sync_ptx_path"), nb::keep_alive<1, 2>())
        .def("cleanup", &uc_optix::OptixSceneManager::cleanup)
        .def("release_scene_vram", &uc_optix::OptixSceneManager::release_scene_vram)
        .def("prune_native_textures", &uc_optix::OptixSceneManager::prune_native_textures, nb::arg("active_keys"))
        .def("get_vram_usage", [](const uc_optix::OptixSceneManager& self) {
            auto u = self.get_vram_usage();
            nb::dict d;
            d["protos_bytes"] = u.protos_bytes;
            d["tiles_bytes"] = u.tiles_bytes;
            d["mdl_bytes"] = u.mdl_bytes;
            d["ias_bytes"] = u.ias_bytes;
            d["lights_bytes"] = u.lights_bytes;
            d["oidn_bytes"] = u.oidn_bytes;
            d["aov_bytes"] = u.aov_bytes;
            d["total_bytes"] = u.total_bytes;
            return d;
        })
        .def("proto_count", &uc_optix::OptixSceneManager::proto_count)
        .def("instance_count", &uc_optix::OptixSceneManager::instance_count)
        .def("ias_handle", &uc_optix::OptixSceneManager::ias_handle)
        .def("ser_flags", &uc_optix::OptixSceneManager::ser_flags)
        .def("remove_prototype", &uc_optix::OptixSceneManager::remove_prototype, nb::arg("proto_id"))
        .def("clear_prototypes", &uc_optix::OptixSceneManager::clear_prototypes);
        auto pack_mats20 = [](
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> mats_arr,
            float mats20_buf[80]
        ) -> const float* {
            const size_t m_rows = mats_arr.shape(0);
            const size_t m_cols = mats_arr.shape(1);
            if (m_cols != 4u || (m_rows != 9u && m_rows != 12u && m_rows != 14u && m_rows != 20u)) {
                throw nb::value_error("Prototype material buffer shape must be (9, 4), (12, 4), (14, 4), or (20, 4)");
            }
            if (m_rows == 20u) {
                return mats_arr.data();
            }
            std::memset(mats20_buf, 0, sizeof(float) * 80u);
            std::memcpy(mats20_buf, mats_arr.data(), m_rows * 4u * sizeof(float));
            if (m_rows == 9u) {
                mats20_buf[36] = 1.0f; mats20_buf[37] = 1.0f; mats20_buf[38] = 1.0f; mats20_buf[39] = 0.0f;
                mats20_buf[40] = 0.1f; mats20_buf[41] = 1.5f; mats20_buf[42] = 1.0f; mats20_buf[43] = 16777215.0f;
                mats20_buf[44] = 0.0f; mats20_buf[45] = 0.0f; mats20_buf[46] = 0.0f; mats20_buf[47] = -1.0f;
            }
            if (m_rows < 14u) {
                const int m_flags = static_cast<int>(std::lround(mats20_buf[23]));
                const int legacy_metal_slot = ((m_flags >> 8) & 255) - 1;
                mats20_buf[48] = static_cast<float>(legacy_metal_slot);
                mats20_buf[49] = 0.0f; mats20_buf[50] = 0.0f; mats20_buf[51] = 0.0f;
                mats20_buf[52] = 1.0f; mats20_buf[53] = 1.0f; mats20_buf[54] = 0.0f; mats20_buf[55] = 0.0f;
            }
            mats20_buf[76] = -1.0f; mats20_buf[77] = -1.0f; mats20_buf[78] = -1.0f; mats20_buf[79] = 1.0f;
            return mats20_buf;
        };
        m_scene_mgr.def("upload_prototype", [pack_mats20](
            uc_optix::OptixSceneManager& self,
            uint64_t proto_id,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> v4,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> n4,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> t4,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> mats9,
            uint32_t num_tris,
            bool is_deforming,
            int32_t mdl_mat_slot,
            nb::object uv1_obj
        ) {
            const size_t min_v = static_cast<size_t>(num_tris) * 3u;
            if (num_tris == 0u
                || v4.shape(1) != 4u || v4.shape(0) < min_v
                || n4.shape(1) != 4u || n4.shape(0) < min_v
                || t4.shape(1) != 4u || t4.shape(0) < min_v) {
                throw nb::value_error("Prototype geometry buffer shape mismatch (expected (>= num_tris*3, 4))");
            }
            float mats20_buf[80] = {};
            const float* m_ptr = pack_mats20(mats9, mats20_buf);
            const float* uv1_ptr = nullptr;
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> uv1_arr;
            if (!uv1_obj.is_none()) {
                uv1_arr = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(uv1_obj);
                if (uv1_arr.shape(1) != 2u || uv1_arr.shape(0) < min_v) {
                    throw nb::value_error("Prototype uv1 buffer shape mismatch (expected (>= num_tris*3, 2))");
                }
                uv1_ptr = uv1_arr.data();
            }
            std::string err;
            if (!self.upload_prototype(proto_id, v4.data(), n4.data(), t4.data(), m_ptr, num_tris, is_deforming, err, mdl_mat_slot, uv1_ptr)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("proto_id"), nb::arg("v4"), nb::arg("n4"), nb::arg("t4"), nb::arg("mats9"), nb::arg("num_tris"), nb::arg("is_deforming") = false, nb::arg("mdl_mat_slot") = -1, nb::arg("uv1") = nb::none());
        m_scene_mgr.def("update_prototype_materials", [pack_mats20](
            uc_optix::OptixSceneManager& self,
            uint64_t proto_id,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> mats20,
            uint32_t num_tris,
            int32_t mdl_mat_slot
        ) {
            if (num_tris == 0u) {
                throw nb::value_error("num_tris must be > 0 for update_prototype_materials");
            }
            float mats20_buf[80] = {};
            const float* m_ptr = pack_mats20(mats20, mats20_buf);
            std::string err;
            if (!self.update_prototype_materials(proto_id, m_ptr, num_tris, err, mdl_mat_slot)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("proto_id"), nb::arg("mats20"), nb::arg("num_tris"), nb::arg("mdl_mat_slot") = -1);
        m_scene_mgr
        .def("has_native_tile", &uc_optix::OptixSceneManager::has_native_tile, nb::arg("key"))
        .def("clear_native_textures", &uc_optix::OptixSceneManager::clear_native_textures)
        .def("clear_mdl_materials", &uc_optix::OptixSceneManager::clear_mdl_materials)
        .def("prepare_mdl_materials", [](
            uc_optix::OptixSceneManager& self,
            const std::vector<std::string>& compiled_handles,
            const std::string& mdl_tex_runtime_ptx_path
        ) -> nb::dict {
            uc_optix::OptixSceneManager::MdlCompileOutput info;
            std::string err;
            if (!self.prepare_mdl_materials(compiled_handles, mdl_tex_runtime_ptx_path, info, err)) {
                throw std::runtime_error(err);
            }
            nb::dict out;
            out["slot_per_handle"] = info.slot_per_handle;
            nb::list texs;
            for (size_t i = 0; i < info.tex_image_files.size(); ++i) {
                nb::dict td;
                td["index"] = static_cast<uint32_t>(i + 1u);
                td["image_file"] = info.tex_image_files[i];
                td["gamma"] = info.tex_gammas[i];
                td["shape"] = (i < info.tex_shapes.size()) ? info.tex_shapes[i] : 0u;
                td["is_uvtile"] = static_cast<bool>(info.tex_is_uvtile[i]);
                td["uvtile_files"] = info.tex_uvtile_files[i];
                td["uvtile_u"] = info.tex_uvtile_u[i];
                td["uvtile_v"] = info.tex_uvtile_v[i];
                texs.append(td);
            }
            out["textures"] = texs;
            out["light_profile_count"] = info.light_profile_count;
            out["bsdf_measurement_count"] = info.bsdf_measurement_count;
            out["ptx_cache_hit"] = info.ptx_cache_hit;
            return out;
        }, nb::arg("compiled_handles"), nb::arg("mdl_tex_runtime_ptx_path") = "")
        .def("set_mdl_texture_single", [](
            uc_optix::OptixSceneManager& self,
            uint32_t tex_index,
            nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> rgba8,
            bool is_srgb
        ) {
            if (rgba8.shape(2) != 4u) throw std::runtime_error("Expected (H, W, 4) uint8 RGBA8");
            std::string err;
            if (!self.set_mdl_texture_single(
                    tex_index, rgba8.data(),
                    static_cast<uint32_t>(rgba8.shape(1)),
                    static_cast<uint32_t>(rgba8.shape(0)),
                    is_srgb, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("tex_index"), nb::arg("rgba8"), nb::arg("is_srgb") = false)
        .def("set_mdl_texture_dds", [](
            uc_optix::OptixSceneManager& self,
            uint32_t tex_index,
            const std::string& dds_path,
            uint32_t max_dim,
            bool is_srgb_view
        ) {
            std::string err;
            if (!self.set_mdl_texture_dds(tex_index, dds_path, max_dim, is_srgb_view, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("tex_index"), nb::arg("dds_path"), nb::arg("max_dim") = 0u, nb::arg("is_srgb_view") = false)
        .def("set_mdl_texture_udim", [](
            uc_optix::OptixSceneManager& self,
            uint32_t tex_index,
            const std::vector<int32_t>& lut_100
        ) {
            std::string err;
            if (!self.set_mdl_texture_udim(tex_index, lut_100, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("tex_index"), nb::arg("lut_100"))
        .def("finalize_mdl_tex_handler", [](uc_optix::OptixSceneManager& self) {
            std::string err;
            if (!self.finalize_mdl_tex_handler(err)) {
                throw std::runtime_error(err);
            }
        })
        .def("update_mdl_arg_block", [](uc_optix::OptixSceneManager& self, uint32_t mat_slot, nb::bytes raw_bytes) {
            std::string err;
            if (!self.update_mdl_arg_block(
                    mat_slot,
                    reinterpret_cast<const uint8_t*>(raw_bytes.c_str()),
                    raw_bytes.size(),
                    err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("mat_slot"), nb::arg("raw_bytes"))
        .def_prop_ro("mdl_pipeline_build_count", &uc_optix::OptixSceneManager::mdl_pipeline_build_count)
        .def_prop_ro("mdl_module_gen", &uc_optix::OptixSceneManager::mdl_module_gen)
        .def("get_mdl_pipeline_build_count", &uc_optix::OptixSceneManager::mdl_pipeline_build_count)
        .def("upload_native_tile", [](
            uc_optix::OptixSceneManager& self,
            const std::string& key,
            nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> pixels,
            bool clamp_edge
        ) {
            if (pixels.ndim() == 2) {
                uint32_t h = static_cast<uint32_t>(pixels.shape(0));
                uint32_t w = static_cast<uint32_t>(pixels.shape(1));
                std::string err;
                if (!self.upload_native_tile(key, pixels.data(), w, h, 1u, clamp_edge, err)) {
                    throw std::runtime_error(err);
                }
            } else if (pixels.ndim() == 3 && pixels.shape(2) == 4u) {
                uint32_t h = static_cast<uint32_t>(pixels.shape(0));
                uint32_t w = static_cast<uint32_t>(pixels.shape(1));
                std::string err;
                if (!self.upload_native_tile(key, pixels.data(), w, h, 4u, clamp_edge, err)) {
                    throw std::runtime_error(err);
                }
            } else {
                throw std::runtime_error("Native tile expects (H, W) uint8 or (H, W, 4) uint8");
            }
        }, nb::arg("key"), nb::arg("pixels"), nb::arg("clamp_edge") = false)
        .def("upload_native_tile_dds", [](
            uc_optix::OptixSceneManager& self,
            const std::string& key,
            const std::string& dds_path,
            uint32_t max_dim,
            bool clamp_edge,
            bool is_srgb_view
        ) {
            std::string err;
            if (!self.upload_native_tile_dds(key, dds_path, max_dim, clamp_edge, is_srgb_view, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("key"), nb::arg("dds_path"), nb::arg("max_dim") = 0u, nb::arg("clamp_edge") = false, nb::arg("is_srgb_view") = false)
        .def("set_native_texture_table", [](
            uc_optix::OptixSceneManager& self,
            const std::vector<std::string>& tile_keys,
            nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> udim_lut
        ) {
            std::vector<int32_t> lut_vec(udim_lut.data(), udim_lut.data() + udim_lut.shape(0));
            std::string err;
            if (!self.set_native_texture_table(tile_keys, lut_vec, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("tile_keys"), nb::arg("udim_lut"))
        .def("update_deforming_prototype_from_vbos", [](uc_optix::OptixSceneManager& self, uint64_t proto_id, uint32_t vbo_pos, uint32_t vbo_norm) {
            std::string err;
            if (!self.update_deforming_prototype_from_vbos(proto_id, vbo_pos, vbo_norm, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("proto_id"), nb::arg("vbo_pos"), nb::arg("vbo_norm"))
        .def("update_instances", [](
            uc_optix::OptixSceneManager& self,
            nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> proto_ids,
            nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> matrices
        ) {
            if (matrices.shape(0) != proto_ids.shape(0) || matrices.shape(1) != 4 || matrices.shape(2) != 4) {
                throw std::runtime_error("update_instances requires (N,) proto_ids and (N, 4, 4) matrices");
            }
            std::string err;
            if (!self.update_instances(proto_ids.data(), matrices.data(), static_cast<uint32_t>(proto_ids.shape(0)), err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("proto_ids"), nb::arg("matrices"))
        .def("render_frame", [](
            uc_optix::OptixSceneManager& self,
            nb::dict state,
            nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> eye_pos,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> inv_view,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> inv_proj,
            nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> dome_rot,
            nb::list lights_list,
            uint32_t color_tex_id,
            uint32_t albedo_tex_id,
            uint32_t gbuf_tex_id,
            uint32_t diff_arr_tex,
            uint32_t norm_arr_tex,
            uint32_t rough_arr_tex,
            uint32_t opacity_arr_tex,
            uint32_t dome_map_tex,
            uint32_t dome_cdf_tex,
            uint32_t rect_arr_tex = 0,
            uint32_t ies_lut_tex = 0
        ) -> uint32_t {
            if (eye_pos.shape(0) < 3 || inv_view.size() < 16 || inv_proj.size() < 16 || dome_rot.size() < 9) {
                throw std::runtime_error("Invalid camera / dome matrix dimensions");
            }
            uc_optix::OptixLaunchParams lp = {};
            lp.width = nb::cast<uint32_t>(state["width"]);
            lp.height = nb::cast<uint32_t>(state["height"]);
            lp.sample_index = nb::cast<uint32_t>(state["sample_count"]);
            lp.spf = nb::cast<uint32_t>(state["spf"]);
            lp.max_bounces = nb::cast<uint32_t>(state["max_bounces"]);
            lp.adaptive_sampling = nb::cast<uint32_t>(state["adaptive_sampling"]);
            lp.adaptive_min_samples = nb::cast<uint32_t>(state["adaptive_min_samples"]);
            lp.adaptive_threshold = nb::cast<float>(state["adaptive_threshold"]);
            lp.firefly_clamp = nb::cast<float>(state["firefly_clamp"]);
            lp.frame_seed = nb::cast<float>(state["frame_seed"]);
            lp.interactive_mode = nb::cast<uint32_t>(state["interactive_mode"]);
            lp.lighting_mode = nb::cast<uint32_t>(state["lighting_mode"]);
            lp.has_dome_light = nb::cast<int32_t>(state["has_dome_light"]);
            lp.has_dome_map = nb::cast<int32_t>(state["has_dome_map"]);
            lp.has_dome_cdf = nb::cast<int32_t>(state["has_dome_cdf"]);
            lp.dome_colorspace = nb::cast<int32_t>(state["dome_colorspace"]);
            lp.dome_format = state.contains("dome_format") ? nb::cast<int32_t>(state["dome_format"]) : 0;
            lp.ies_count = state.contains("ies_count") ? nb::cast<uint32_t>(state["ies_count"]) : 0u;
            lp.show_dome_bg = nb::cast<int32_t>(state["show_dome_bg"]);
            lp.show_textures = state.contains("show_textures") ? nb::cast<uint32_t>(state["show_textures"]) : 1u;
            lp.show_meshes = state.contains("show_meshes") ? nb::cast<uint32_t>(state["show_meshes"]) : 1u;
            lp.enable_shadows = nb::cast<int32_t>(state["enable_shadows"]);
            lp.enable_diffuse = nb::cast<int32_t>(state["enable_diffuse"]);
            lp.enable_specular = nb::cast<int32_t>(state["enable_specular"]);
            lp.enable_restir = state.contains("enable_restir") ? nb::cast<uint32_t>(state["enable_restir"]) : 0u;
            lp.restir_frame_index = state.contains("restir_frame_index") ? nb::cast<uint32_t>(state["restir_frame_index"]) : 0u;
            lp.meters_per_unit = state.contains("meters_per_unit") ? nb::cast<float>(state["meters_per_unit"]) : 1.0f;
            lp.tile_norm_offset = state.contains("tile_norm_offset") ? nb::cast<uint32_t>(state["tile_norm_offset"]) : 0u;
            lp.tile_rough_offset = state.contains("tile_rough_offset") ? nb::cast<uint32_t>(state["tile_rough_offset"]) : 0u;
            lp.tile_opacity_offset = state.contains("tile_opacity_offset") ? nb::cast<uint32_t>(state["tile_opacity_offset"]) : 0u;
            lp.is_ortho = state.contains("is_ortho") ? nb::cast<int32_t>(state["is_ortho"]) : 0;

            auto dc = nb::cast<nb::tuple>(state["dome_color"]);
            auto bg = nb::cast<nb::tuple>(state["bg_color"]);
            if (dc.size() < 3 || bg.size() < 3) {
                throw std::runtime_error("dome_color and bg_color must have at least 3 elements");
            }
            lp.sky_color = make_float4(nb::cast<float>(dc[0]), nb::cast<float>(dc[1]), nb::cast<float>(dc[2]), nb::cast<float>(state["dome_intensity"]));
            lp.bg_color = make_float4(nb::cast<float>(bg[0]), nb::cast<float>(bg[1]), nb::cast<float>(bg[2]), 1.0f);

            const float* ep = eye_pos.data();
            lp.eye_pos = make_float4(ep[0], ep[1], ep[2], 0.0f);
            const float* iv = inv_view.data();
            const float* ip = inv_proj.data();
            for (int r = 0; r < 4; ++r) {
                lp.inv_view[r] = make_float4(iv[r * 4], iv[r * 4 + 1], iv[r * 4 + 2], iv[r * 4 + 3]);
                lp.inv_proj[r] = make_float4(ip[r * 4], ip[r * 4 + 1], ip[r * 4 + 2], ip[r * 4 + 3]);
            }
            if (state.contains("prev_view_proj")) {
                auto pvp = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(state["prev_view_proj"]);
                if (pvp.shape(0) < 4 || pvp.shape(1) < 4) {
                    throw std::runtime_error("prev_view_proj must be at least 4x4");
                }
                const float* pv = pvp.data();
                for (int r = 0; r < 4; ++r) {
                    lp.prev_view_proj[r] = make_float4(pv[r * 4], pv[r * 4 + 1], pv[r * 4 + 2], pv[r * 4 + 3]);
                }
            }
            for (int r = 0; r < 4; ++r) {
                lp.prev_inv_view[r] = lp.inv_view[r];
                lp.prev_inv_proj[r] = lp.inv_proj[r];
            }
            if (state.contains("prev_inv_view")) {
                auto piv = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(state["prev_inv_view"]);
                if (piv.shape(0) >= 4 && piv.shape(1) >= 4) {
                    const float* p = piv.data();
                    for (int r = 0; r < 4; ++r) {
                        lp.prev_inv_view[r] = make_float4(p[r * 4], p[r * 4 + 1], p[r * 4 + 2], p[r * 4 + 3]);
                    }
                }
            }
            if (state.contains("prev_inv_proj")) {
                auto pip = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(state["prev_inv_proj"]);
                if (pip.shape(0) >= 4 && pip.shape(1) >= 4) {
                    const float* p = pip.data();
                    for (int r = 0; r < 4; ++r) {
                        lp.prev_inv_proj[r] = make_float4(p[r * 4], p[r * 4 + 1], p[r * 4 + 2], p[r * 4 + 3]);
                    }
                }
            }
            if (state.contains("prev_eye_pos")) {
                auto pep = nb::cast<nb::tuple>(state["prev_eye_pos"]);
                if (pep.size() < 3) {
                    throw std::runtime_error("prev_eye_pos must have at least 3 elements");
                }
                float has_prev = nb::cast<int>(state["has_prev_frame"]) ? 1.0f : 0.0f;
                lp.prev_eye_pos = make_float4(nb::cast<float>(pep[0]), nb::cast<float>(pep[1]), nb::cast<float>(pep[2]), has_prev);
            } else {
                lp.prev_eye_pos = make_float4(ep[0], ep[1], ep[2], 0.0f);
            }
            const float* dr = dome_rot.data();
            for (int r = 0; r < 3; ++r) {
                lp.dome_rot_rows[r] = make_float4(dr[r * 3], dr[r * 3 + 1], dr[r * 3 + 2], 0.0f);
            }

            uint32_t nl = static_cast<uint32_t>(lights_list.size());
            std::vector<uc_optix::OptixLight> host_lights(nl);
            for (uint32_t li = 0; li < nl; ++li) {
                nb::dict ld = nb::cast<nb::dict>(lights_list[li]);
                uc_optix::OptixLight& ol = host_lights[li];
                ol.type = nb::cast<int32_t>(ld["type"]);
                ol.is_dome_virtual = nb::cast<int32_t>(ld["is_dome_virtual"]);
                ol.intensity = nb::cast<float>(ld["intensity"]);
                ol.radius = nb::cast<float>(ld["radius"]);
                auto p3 = nb::cast<nb::tuple>(ld["pos"]);
                auto d3 = nb::cast<nb::tuple>(ld["dir"]);
                auto r3 = nb::cast<nb::tuple>(ld["right"]);
                auto u3 = nb::cast<nb::tuple>(ld["up"]);
                auto c3 = nb::cast<nb::tuple>(ld["color"]);
                if (p3.size() < 3 || d3.size() < 3 || r3.size() < 3 || u3.size() < 3 || c3.size() < 3) {
                    throw std::runtime_error("Light vector tuples (pos, dir, right, up, color) must have at least 3 elements");
                }
                float cast_sh = ld.contains("cast_shadows") ? (nb::cast<int32_t>(ld["cast_shadows"]) != 0 ? 1.0f : 0.0f) : 1.0f;
                float d_mult = ld.contains("diffuse") ? nb::cast<float>(ld["diffuse"]) : 1.0f;
                float s_mult = ld.contains("specular") ? nb::cast<float>(ld["specular"]) : 1.0f;
                float foc = ld.contains("cone_focus") ? nb::cast<float>(ld["cone_focus"]) : 0.0f;
                float rt_slot = ld.contains("rect_tex_slot") ? nb::cast<float>(ld["rect_tex_slot"]) : -1.0f;
                float ies_slot = ld.contains("ies_slot") ? nb::cast<float>(ld["ies_slot"]) : -1.0f;
                ol.pos = make_float4(nb::cast<float>(p3[0]), nb::cast<float>(p3[1]), nb::cast<float>(p3[2]), cast_sh);
                ol.dir = make_float4(nb::cast<float>(d3[0]), nb::cast<float>(d3[1]), nb::cast<float>(d3[2]), d_mult);
                ol.right = make_float4(nb::cast<float>(r3[0]), nb::cast<float>(r3[1]), nb::cast<float>(r3[2]), s_mult);
                ol.up = make_float4(nb::cast<float>(u3[0]), nb::cast<float>(u3[1]), nb::cast<float>(u3[2]), foc);
                ol.color_size = make_float4(nb::cast<float>(c3[0]), nb::cast<float>(c3[1]), nb::cast<float>(c3[2]), nb::cast<float>(ld["size_x"]));
                ol.spot_size = make_float4(nb::cast<float>(ld["size_y"]), nb::cast<float>(ld["cone_angle"]), nb::cast<float>(ld["cone_softness"]), rt_slot);
                if (ld.contains("shadow_color")) {
                    auto sc3 = nb::cast<nb::tuple>(ld["shadow_color"]);
                    if (sc3.size() < 3) {
                        throw std::runtime_error("shadow_color must have at least 3 elements");
                    }
                    ol.shadow_focus = make_float4(nb::cast<float>(sc3[0]), nb::cast<float>(sc3[1]), nb::cast<float>(sc3[2]), ies_slot);
                } else {
                    ol.shadow_focus = make_float4(0.0f, 0.0f, 0.0f, ies_slot);
                }
                if (ld.contains("focus_tint")) {
                    auto ft3 = nb::cast<nb::tuple>(ld["focus_tint"]);
                    if (ft3.size() < 3) {
                        throw std::runtime_error("focus_tint must have at least 3 elements");
                    }
                    ol.focus_tint = make_float4(nb::cast<float>(ft3[0]), nb::cast<float>(ft3[1]), nb::cast<float>(ft3[2]), 0.0f);
                } else {
                    ol.focus_tint = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            uint32_t active_px = 0;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release gil_rel;
                ok = self.render_frame(
                    lp,
                    host_lights,
                    color_tex_id, albedo_tex_id, gbuf_tex_id,
                    diff_arr_tex, norm_arr_tex, rough_arr_tex, opacity_arr_tex,
                    dome_map_tex, dome_cdf_tex,
                    active_px, err,
                    rect_arr_tex, ies_lut_tex
                );
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
            return active_px;
        },
        nb::arg("state"), nb::arg("eye_pos"), nb::arg("inv_view"), nb::arg("inv_proj"),
        nb::arg("dome_rot"), nb::arg("lights_list"),
        nb::arg("color_tex_id"), nb::arg("albedo_tex_id"), nb::arg("gbuf_tex_id"),
        nb::arg("diff_arr_tex"), nb::arg("norm_arr_tex"), nb::arg("rough_arr_tex"), nb::arg("opacity_arr_tex"),
        nb::arg("dome_map_tex"), nb::arg("dome_cdf_tex"),
        nb::arg("rect_arr_tex") = 0, nb::arg("ies_lut_tex") = 0)
        .def("prepare_oidn_aovs", [](uc_optix::OptixSceneManager& self, uint32_t width, uint32_t height) {
            uint64_t p_col = 0, p_alb = 0, p_nrm = 0, p_out = 0;
            std::string err;
            if (!self.prepare_oidn_aovs(width, height, p_col, p_alb, p_nrm, p_out, err)) {
                throw std::runtime_error(err);
            }
            return std::make_tuple(p_col, p_alb, p_nrm, p_out);
        }, nb::arg("width"), nb::arg("height"))
        .def("finish_oidn_to_gl", [](uc_optix::OptixSceneManager& self, uint32_t oidn_gl_tex_id, uint32_t width, uint32_t height) {
            std::string err;
            if (!self.finish_oidn_to_gl(oidn_gl_tex_id, width, height, err)) {
                throw std::runtime_error(err);
            }
        }, nb::arg("oidn_gl_tex_id"), nb::arg("width"), nb::arg("height"))
        .def("read_motion_buffer", [](uc_optix::OptixSceneManager& self, uint32_t width, uint32_t height) {
            size_t n = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
            float* buf = new float[n];
            std::string err;
            if (!self.read_motion_buffer(width, height, buf, err)) {
                delete[] buf;
                throw std::runtime_error(err);
            }
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            return nb::ndarray<nb::numpy, float, nb::shape<-1, -1, 4>>(
                buf, {static_cast<size_t>(height), static_cast<size_t>(width), 4u}, owner
            );
        }, nb::arg("width"), nb::arg("height"))
        .def("read_restir_buffers", [](uc_optix::OptixSceneManager& self, uint32_t width, uint32_t height) {
            size_t n = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
            float* b_demod = new float[n];
            float* b_spec = new float[n];
            std::string err;
            if (!self.read_restir_buffers(width, height, b_demod, b_spec, err)) {
                delete[] b_demod;
                delete[] b_spec;
                throw std::runtime_error(err);
            }
            nb::capsule o1(b_demod, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            nb::capsule o2(b_spec, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            return nb::make_tuple(
                nb::ndarray<nb::numpy, float, nb::shape<-1, -1, 4>>(b_demod, {static_cast<size_t>(height), static_cast<size_t>(width), 4u}, o1),
                nb::ndarray<nb::numpy, float, nb::shape<-1, -1, 4>>(b_spec, {static_cast<size_t>(height), static_cast<size_t>(width), 4u}, o2)
            );
        }, nb::arg("width"), nb::arg("height"))
        .def("run_cuda_svgf", [](
            uc_optix::OptixSceneManager& self,
            uint32_t out_gl_tex_id,
            uint32_t width,
            uint32_t height,
            bool has_prev_frame,
            bool reset_history,
            bool use_restir_demod,
            uint32_t sample_count,
            bool interactive_mode
        ) {
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release gil_rel;
                ok = self.run_cuda_svgf(out_gl_tex_id, width, height, has_prev_frame, reset_history, use_restir_demod, err, sample_count, interactive_mode);
            }
            if (!ok) {
                throw std::runtime_error(err);
            }
        }, nb::arg("out_gl_tex_id"), nb::arg("width"), nb::arg("height"), nb::arg("has_prev_frame"), nb::arg("reset_history"), nb::arg("use_restir_demod"), nb::arg("sample_count") = 0, nb::arg("interactive_mode") = false)
        .def("read_svgf_buffer", [](uc_optix::OptixSceneManager& self, uint32_t width, uint32_t height) {
            size_t n = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
            float* buf = new float[n];
            std::string err;
            if (!self.read_svgf_buffer(width, height, buf, err)) {
                delete[] buf;
                throw std::runtime_error(err);
            }
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            return nb::ndarray<nb::numpy, float, nb::shape<-1, -1, 4>>(
                buf, {static_cast<size_t>(height), static_cast<size_t>(width), 4u}, owner
            );
        }, nb::arg("width"), nb::arg("height"))
        .def("free_restir_buffers", &uc_optix::OptixSceneManager::free_restir_buffers)
        .def("release_oidn_buffers", &uc_optix::OptixSceneManager::release_oidn_buffers);
#endif

#ifdef UC_HAS_MDL
    m.def("has_mdl_sdk", []() -> bool { return true; });
    m.def("has_usd_mdl_plugin", []() -> bool {
#ifdef UC_HAS_USD_MDL
        return true;
#else
        return false;
#endif
    });
    m.def("mdl_is_initialized", []() -> bool { return uc_mdl::MdlSdkContext::instance().is_initialized(); });
    m.def("mdl_owns_neuray", []() -> bool { return uc_mdl::MdlSdkContext::instance().owns_neuray(); });
    m.def("mdl_neuray_ptr", []() -> uint64_t {
        return reinterpret_cast<uint64_t>(uc_mdl::MdlSdkContext::instance().raw_neuray());
    });
    m.def("usd_mdl_neuray_ptr", []() -> uint64_t {
        return reinterpret_cast<uint64_t>(uc_mdl::MdlSdkContext::get_usd_mdl_neuray_raw());
    });
    m.def("usd_mdl_is_initialized", []() -> bool {
        return uc_mdl::MdlSdkContext::get_usd_mdl_neuray_raw() != nullptr;
    });
    m.def("usd_mdl_shutdown", []() { uc_mdl::MdlSdkContext::shutdown_usd_mdl(); });
    m.def("mdl_init", [](const std::string& sdk_bin_dir, const std::vector<std::string>& search_paths, bool include_os_env_paths) {
        std::string err;
        if (!uc_mdl::MdlSdkContext::instance().init(sdk_bin_dir, search_paths, err, include_os_env_paths)) {
            throw std::runtime_error(err);
        }
    }, nb::arg("sdk_bin_dir") = "", nb::arg("search_paths") = std::vector<std::string>{}, nb::arg("include_os_env_paths") = false);
    m.def("mdl_add_search_path", [](const std::string& path) -> bool {
        return uc_mdl::MdlSdkContext::instance().add_search_path(path);
    }, nb::arg("path"));
    m.def("mdl_shutdown", []() { uc_mdl::MdlSdkContext::instance().shutdown(); });

    auto py_dict_to_mdl_overrides = [](const nb::dict& overrides_py) {
        std::unordered_map<std::string, uc_mdl::MdlParamOverride> ovs;
        for (auto item : overrides_py) {
            std::string key = nb::cast<std::string>(item.first);
            nb::handle val = item.second;
            uc_mdl::MdlParamOverride ov;
            if (nb::isinstance<nb::bool_>(val)) {
                ov.kind = uc_mdl::MdlParamOverride::K_BOOL;
                ov.b = nb::cast<bool>(val);
            } else if (nb::isinstance<nb::int_>(val)) {
                ov.kind = uc_mdl::MdlParamOverride::K_INT;
                ov.i = nb::cast<int32_t>(val);
                ov.f[0] = static_cast<float>(ov.i);
            } else if (nb::isinstance<nb::float_>(val)) {
                ov.kind = uc_mdl::MdlParamOverride::K_FLOAT;
                ov.f[0] = nb::cast<float>(val);
            } else if (nb::isinstance<nb::str>(val)) {
                ov.kind = uc_mdl::MdlParamOverride::K_TEXTURE;
                ov.s = nb::cast<std::string>(val);
            } else if (nb::isinstance<nb::dict>(val)) {
                nb::dict d = nb::cast<nb::dict>(val);
                std::string ktype = d.contains("kind") ? nb::cast<std::string>(d["kind"]) : "texture";
                if (ktype == "string") {
                    ov.kind = uc_mdl::MdlParamOverride::K_STRING;
                } else {
                    ov.kind = uc_mdl::MdlParamOverride::K_TEXTURE;
                }
                ov.s = d.contains("path") ? nb::cast<std::string>(d["path"]) : (d.contains("value") ? nb::cast<std::string>(d["value"]) : "");
                ov.gamma = d.contains("gamma") ? nb::cast<float>(d["gamma"]) : 0.0f;
            } else if (nb::isinstance<nb::sequence>(val)) {
                nb::sequence seq = nb::cast<nb::sequence>(val);
                size_t sn = nb::len(seq);
                if (sn >= 4) {
                    ov.kind = uc_mdl::MdlParamOverride::K_FLOAT4;
                    for (size_t k = 0; k < 4u; ++k) ov.f[k] = nb::cast<float>(seq[k]);
                } else if (sn == 3) {
                    ov.kind = uc_mdl::MdlParamOverride::K_COLOR3;
                    for (size_t k = 0; k < 3u; ++k) ov.f[k] = nb::cast<float>(seq[k]);
                } else if (sn == 2) {
                    ov.kind = uc_mdl::MdlParamOverride::K_FLOAT2;
                    ov.f[0] = nb::cast<float>(seq[0]);
                    ov.f[1] = nb::cast<float>(seq[1]);
                } else if (sn == 1) {
                    ov.kind = uc_mdl::MdlParamOverride::K_FLOAT;
                    ov.f[0] = nb::cast<float>(seq[0]);
                }
            }
            ovs[key] = std::move(ov);
        }
        return ovs;
    };

    m.def("mdl_distill_material", [py_dict_to_mdl_overrides](
        const std::string& mdl_source_or_module,
        const std::string& sub_identifier,
        nb::dict overrides_py,
        float meters_per_unit,
        uint32_t bake_resolution,
        const std::string& target_model
    ) -> nb::dict {
        auto ovs = py_dict_to_mdl_overrides(overrides_py);

        uc_mdl::MdlDistillResult res;
        if (!uc_mdl::MdlSdkContext::instance().distill_material(
                mdl_source_or_module, sub_identifier, ovs, meters_per_unit, bake_resolution, target_model, res)) {
            throw std::runtime_error(res.error.empty() ? "mdl_distill_material failed" : res.error);
        }

        auto bake_to_py = [](const uc_mdl::BakedMap2D& bm) -> nb::object {
            if (!bm.valid()) return nb::none();
            size_t total = bm.pixels.size();
            uint8_t* copy = new uint8_t[total];
            std::memcpy(copy, bm.pixels.data(), total);
            nb::capsule cap(copy, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
            if (bm.channels == 1u) {
                size_t shape[2] = {static_cast<size_t>(bm.height), static_cast<size_t>(bm.width)};
                return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(copy, 2, shape, cap));
            }
            size_t shape[3] = {static_cast<size_t>(bm.height), static_cast<size_t>(bm.width), 4u};
            return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(copy, 3, shape, cap));
        };

        nb::dict out;
        out["ok"] = res.ok;
        out["module_db_name"] = res.module_db_name;
        out["material_def_name"] = res.material_def_name;
        out["compiled_handle"] = res.compiled_handle;
        out["compiled_hash"] = res.compiled_hash;
        out["distilled_target"] = res.distilled_target;
        out["base_color"] = nb::make_tuple(res.base_color[0], res.base_color[1], res.base_color[2]);
        out["roughness"] = res.roughness;
        out["metallic"] = res.metallic;
        out["ior"] = res.ior;
        out["specular_weight"] = res.specular_weight;
        out["opacity"] = res.opacity;
        out["transmission"] = res.transmission;
        out["transmission_color"] = nb::make_tuple(res.transmission_color[0], res.transmission_color[1], res.transmission_color[2]);
        out["coat_weight"] = res.coat_weight;
        out["coat_roughness"] = res.coat_roughness;
        out["coat_ior"] = res.coat_ior;
        out["emission_color"] = nb::make_tuple(res.emission_color[0], res.emission_color[1], res.emission_color[2]);
        out["emission_weight"] = res.emission_weight;
        out["thin_walled"] = res.thin_walled;
        out["resource_files"] = res.resource_files;
        out["base_color_tex"] = res.base_color_tex;
        out["roughness_tex"] = res.roughness_tex;
        out["metallic_tex"] = res.metallic_tex;
        out["normal_tex"] = res.normal_tex;
        out["opacity_tex"] = res.opacity_tex;
        out["emission_tex"] = res.emission_tex;
        out["base_color_bake"] = bake_to_py(res.base_color_bake);
        out["roughness_bake"] = bake_to_py(res.roughness_bake);
        out["metallic_bake"] = bake_to_py(res.metallic_bake);
        out["normal_bake"] = bake_to_py(res.normal_bake);
        out["opacity_bake"] = bake_to_py(res.opacity_bake);
        out["emission_bake"] = bake_to_py(res.emission_bake);
        return out;
    }, nb::arg("mdl_source_or_module"), nb::arg("sub_identifier") = "", nb::arg("overrides") = nb::dict(),
       nb::arg("meters_per_unit") = 1.0f, nb::arg("bake_resolution") = 256u, nb::arg("target_model") = "transmissive_pbr");

    m.def("mdl_generate_ptx", [](const std::vector<std::string>& compiled_handles) -> nb::dict {
        uc_mdl::MdlPtxCompileResult res;
        if (!uc_mdl::MdlSdkContext::instance().generate_ptx_for_materials(compiled_handles, res)) {
            throw std::runtime_error(res.error.empty() ? "mdl_generate_ptx failed" : res.error);
        }
        nb::dict out;
        out["ok"] = res.ok;
        out["loaded_from_cache"] = res.loaded_from_cache;
        out["ptx_cache_key"] = res.ptx_cache_key;
        out["ptx_code"] = res.ptx_code;
        out["ro_segment_name"] = res.ro_segment_name;
        out["ro_data_size"] = res.ro_data.size();
        out["callable_names"] = res.callable_names;
        nb::list tex_list;
        for (const auto& t : res.textures) {
            nb::dict td;
            td["index"] = t.index;
            td["db_name"] = t.db_name;
            td["image_file"] = t.image_file;
            td["shape"] = t.shape;
            td["gamma"] = t.gamma;
            td["is_uvtile"] = t.is_uvtile;
            td["uvtile_files"] = t.uvtile_files;
            td["uvtile_u"] = t.uvtile_u;
            td["uvtile_v"] = t.uvtile_v;
            td["df_rx"] = t.df_rx;
            td["df_ry"] = t.df_ry;
            td["df_rz"] = t.df_rz;
            td["df_channels"] = t.df_channels;
            td["df_pixel_type"] = t.df_pixel_type;
            tex_list.append(td);
        }
        out["textures"] = tex_list;
        nb::list lp_list;
        for (const auto& lp : res.light_profiles) {
            nb::dict d;
            d["index"] = lp.index;
            d["valid"] = lp.valid;
            d["db_name"] = lp.db_name;
            d["res_theta"] = lp.res_theta;
            d["res_phi"] = lp.res_phi;
            d["candela_multiplier"] = lp.candela_multiplier;
            d["total_power"] = lp.total_power;
            lp_list.append(d);
        }
        out["light_profiles"] = lp_list;
        nb::list bm_list;
        for (const auto& bm : res.bsdf_measurements) {
            nb::dict d;
            d["index"] = bm.index;
            d["db_name"] = bm.db_name;
            for (int p = 0; p < 2; ++p) {
                nb::dict pd;
                pd["has_data"] = bm.parts[p].has_data;
                pd["res_theta"] = bm.parts[p].res_theta;
                pd["res_phi"] = bm.parts[p].res_phi;
                pd["num_channels"] = bm.parts[p].num_channels;
                pd["max_albedo"] = bm.parts[p].max_albedo;
                d[p == 0 ? "reflection" : "transmission"] = pd;
            }
            bm_list.append(d);
        }
        out["bsdf_measurements"] = bm_list;
        nb::list slot_list;
        for (const auto& s : res.slots) {
            nb::dict sd;
            sd["compiled_handle"] = s.compiled_handle;
            sd["base_fname"] = s.base_fname;
            sd["has_bsdf"] = s.has_bsdf;
            sd["bsdf_func_index"] = s.bsdf_func_index;
            sd["has_bsdf_aux"] = s.has_bsdf_aux;
            sd["bsdf_aux_func_index"] = s.bsdf_aux_func_index;
            sd["has_emission_edf"] = s.has_emission_edf;
            sd["edf_func_index"] = s.edf_func_index;
            sd["has_emission_intensity_expr"] = s.has_emission_intensity_expr;
            sd["emission_intensity_func_index"] = s.emission_intensity_func_index;
            sd["has_cutout_expr"] = s.has_cutout_expr;
            sd["cutout_func_index"] = s.cutout_func_index;
            sd["thin_walled"] = s.thin_walled;
            sd["arg_block_size"] = s.initial_arg_block.size();
            slot_list.append(sd);
        }
        out["slots"] = slot_list;
        return out;
    }, nb::arg("compiled_handles"));
    m.def("mdl_supports_arg_block_params", [](const std::string& compiled_handle, const std::vector<std::string>& param_names) -> bool {
        return uc_mdl::MdlSdkContext::instance().supports_live_arg_block_params(compiled_handle, param_names);
    }, nb::arg("compiled_handle"), nb::arg("param_names"));
    m.def("mdl_get_arg_block_param_names", [](const std::string& compiled_handle) -> std::vector<std::string> {
        return uc_mdl::MdlSdkContext::instance().get_live_arg_block_param_names(compiled_handle);
    }, nb::arg("compiled_handle"));
    m.def("mdl_last_error", []() -> std::string {
        return uc_mdl::MdlSdkContext::instance().last_error();
    });
    m.def("mdl_update_material_arguments", [py_dict_to_mdl_overrides](
        const std::string& compiled_handle,
        nb::dict updates_py
    ) -> nb::object {
        auto ovs = py_dict_to_mdl_overrides(updates_py);
        std::vector<uint8_t> bytes;
        std::string err;
        if (!uc_mdl::MdlSdkContext::instance().update_material_arguments(compiled_handle, ovs, bytes, err)) {
            return nb::none();
        }
        return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }, nb::arg("compiled_handle"), nb::arg("updates"));
    m.def("mdl_compile_mdl_source", [py_dict_to_mdl_overrides](
        const std::string& module_name,
        const std::string& mdl_source,
        const std::string& material_name,
        float meters_per_unit,
        nb::dict overrides_py
    ) -> nb::dict {
        auto ovs = py_dict_to_mdl_overrides(overrides_py);
        uc_mdl::MdlSdkContext::MdlCompileSourceResult res;
        {
            nb::gil_scoped_release release;
            uc_mdl::MdlSdkContext::instance().compile_mdl_source(
                module_name, mdl_source, material_name, meters_per_unit, res, ovs
            );
        }
        nb::dict out;
        out["ok"] = res.ok;
        out["error"] = res.error;
        out["module_db_name"] = res.module_db_name;
        out["material_def_name"] = res.material_def_name;
        out["compiled_handle"] = res.compiled_handle;
        out["compiled_hash"] = res.compiled_hash;
        out["thin_walled"] = res.thin_walled;
        out["param_names"] = res.param_names;
        out["resource_files"] = res.resource_files;
        return out;
    }, nb::arg("module_name"), nb::arg("mdl_source"), nb::arg("material_name") = "",
       nb::arg("meters_per_unit") = 1.0f, nb::arg("overrides") = nb::dict());
    m.def("mdl_has_compiled_handle", [](const std::string& compiled_handle) -> bool {
        return uc_mdl::MdlSdkContext::instance().has_compiled_handle(compiled_handle);
    }, nb::arg("compiled_handle"));
    m.def("mdl_clone_compiled_handle", [py_dict_to_mdl_overrides](
        const std::string& base_handle,
        nb::dict overrides_py
    ) -> nb::object {
        auto ovs = py_dict_to_mdl_overrides(overrides_py);
        std::string new_handle;
        if (!uc_mdl::MdlSdkContext::instance().clone_compiled_handle(base_handle, ovs, new_handle)) {
            return nb::none();
        }
        return nb::cast(new_handle);
    }, nb::arg("base_handle"), nb::arg("overrides") = nb::dict());
    m.def("mdl_remove_compiled_handle", [](const std::string& compiled_handle) -> bool {
        return uc_mdl::MdlSdkContext::instance().remove_compiled_handle(compiled_handle);
    }, nb::arg("compiled_handle"));
    m.def("mdl_clear_compiled_materials", []() {
        uc_mdl::MdlSdkContext::instance().clear_compiled_materials();
    });
#else
    m.def("has_mdl_sdk", []() -> bool { return false; });
    m.def("has_usd_mdl_plugin", []() -> bool { return false; });
#endif

    m.def("has_openusd_support", []() -> bool {
#ifdef UC_HAS_OPENUSD
        return true;
#else
        return false;
#endif
    });

#ifdef UC_HAS_OPENUSD
    m.def(
        "usd_extract_stage_meshes",
        &uc_usd::extract_stage_meshes,
        nb::arg("stage_id"),
        nb::arg("time_code"),
        nb::arg("prim_paths") = std::vector<std::string>{},
        nb::arg("muted_anim_paths") = std::vector<std::string>{},
        nb::arg("build_triangulated") = true,
        nb::arg("subdiv_level") = -1,
        nb::arg("auto_subdiv_active") = false,
        nb::arg("include_prototypes") = true,
        nb::arg("auto_lod_enabled") = false,
        nb::arg("auto_lod_poly_budget") = static_cast<size_t>(8000000),
        nb::arg("auto_lod_min_mesh_tris") = static_cast<size_t>(25000),
        nb::arg("auto_lod_instanced_budget") = static_cast<size_t>(24000000)
    );

    m.def(
        "decimate_mesh_arrays",
        &uc_lod::decimate_mesh_arrays,
        nb::arg("verts"),
        nb::arg("smooth_norms"),
        nb::arg("uvs") = nb::none(),
        nb::arg("uvs1") = nb::none(),
        nb::arg("has_authored_uvs") = true,
        nb::arg("is_left_handed") = false,
        nb::arg("target_tris") = static_cast<size_t>(10000)
    );

    m.def(
        "usd_extract_point_instancer",
        &uc_usd::extract_point_instancer,
        nb::arg("stage_id"),
        nb::arg("instancer_path"),
        nb::arg("time_code")
    );

    m.def(
        "usd_extract_xforms",
        &uc_usd::extract_xforms,
        nb::arg("stage_id"),
        nb::arg("prim_paths"),
        nb::arg("time_code")
    );

    m.def(
        "usd_extract_skinned_points",
        &uc_usd::extract_skinned_points,
        nb::arg("stage_id"),
        nb::arg("prim_paths"),
        nb::arg("time_code"),
        nb::arg("muted_anim_paths") = std::vector<std::string>{}
    );
#endif

    m.def("dds_encode_to_file", [](
        const std::string& out_path,
        nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> pixels,
        const std::string& format_mode,
        bool is_srgb,
        bool mark_flip_y
    ) -> bool {
        uint32_t h = 0u, w = 0u, ch = 0u;
        if (pixels.ndim() == 2) {
            h = static_cast<uint32_t>(pixels.shape(0));
            w = static_cast<uint32_t>(pixels.shape(1));
            ch = 1u;
        } else if (pixels.ndim() == 3 && (pixels.shape(2) == 1u || pixels.shape(2) == 4u)) {
            h = static_cast<uint32_t>(pixels.shape(0));
            w = static_cast<uint32_t>(pixels.shape(1));
            ch = static_cast<uint32_t>(pixels.shape(2));
        } else {
            throw std::runtime_error("dds_encode_to_file expects (H, W) or (H, W, 1/4) uint8 array");
        }
        std::string err;
        bool ok = false;
        const uint8_t* px_ptr = pixels.data();
        {
            nb::gil_scoped_release gil_rel;
            ok = uc_dds::dds_encode_to_file(
                out_path, px_ptr, w, h, ch, format_mode, is_srgb, mark_flip_y, err);
        }
        if (!ok) {
            throw std::runtime_error(err);
        }
        return true;
    }, nb::arg("out_path"), nb::arg("pixels"), nb::arg("format_mode") = "auto", nb::arg("is_srgb") = false, nb::arg("mark_flip_y") = true);

    m.def("dds_encode_rgba_mips_to_bytes", [](
        nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu> pixels,
        const std::string& format_mode,
        bool is_srgb
    ) -> nb::list {
        uint32_t h = 0u, w = 0u, ch = 0u;
        if (pixels.ndim() == 2) {
            h = static_cast<uint32_t>(pixels.shape(0));
            w = static_cast<uint32_t>(pixels.shape(1));
            ch = 1u;
        } else if (pixels.ndim() == 3 && (pixels.shape(2) == 1u || pixels.shape(2) == 4u)) {
            h = static_cast<uint32_t>(pixels.shape(0));
            w = static_cast<uint32_t>(pixels.shape(1));
            ch = static_cast<uint32_t>(pixels.shape(2));
        } else {
            throw std::runtime_error("dds_encode_rgba_mips_to_bytes expects (H, W) or (H, W, 1/4) uint8 array");
        }
        const uint8_t* ptr = pixels.data();
        std::vector<uc_dds::DdsMipLevel> mips;
        std::string err;
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = uc_dds::dds_encode_rgba_mips_to_bytes(
                ptr, w, h, ch, format_mode, is_srgb, mips, err
            );
        }
        if (!ok) {
            throw std::runtime_error(err);
        }
        nb::list mips_list;
        for (const auto& m : mips) {
            nb::bytes b(reinterpret_cast<const char*>(m.data.data()), m.data.size());
            mips_list.append(nb::make_tuple(m.width, m.height, b));
        }
        return mips_list;
    }, nb::arg("pixels"), nb::arg("format_mode") = "auto", nb::arg("is_srgb") = false);

    m.def("dds_probe_header", [](const std::string& dds_path) -> nb::dict {
        uc_dds::DdsHeaderInfo info = uc_dds::dds_probe_header(dds_path);
        nb::dict d;
        d["valid"] = info.valid;
        d["width"] = info.width;
        d["height"] = info.height;
        d["mip_count"] = info.mip_count;
        d["dxgi_format"] = info.dxgi_format;
        d["is_srgb"] = info.is_srgb;
        d["has_ucdy_flip_y"] = info.has_ucdy_flip_y;
        d["expected_data_bytes"] = info.expected_data_bytes;
        return d;
    }, nb::arg("dds_path"));

    m.def("dds_read_mip_payloads", [](const std::string& dds_path, uint32_t max_dim) -> nb::dict {
        uc_dds::DdsReadResult res = uc_dds::dds_read_mip_payloads(dds_path, max_dim);
        nb::dict d;
        d["valid"] = res.valid;
        d["width"] = res.width;
        d["height"] = res.height;
        d["dxgi_format"] = res.dxgi_format;
        d["is_srgb"] = res.is_srgb;
        d["has_ucdy_flip_y"] = res.has_ucdy_flip_y;
        d["start_mip"] = res.start_mip;
        d["total_mips"] = res.total_mips;
        d["skipped_bytes"] = res.skipped_bytes;
        d["error"] = res.error;
        nb::list mips_list;
        for (const auto& m : res.mips) {
            nb::bytes b(reinterpret_cast<const char*>(m.data.data()), m.data.size());
            mips_list.append(nb::make_tuple(m.width, m.height, b));
        }
        d["mips"] = mips_list;
        return d;
    }, nb::arg("dds_path"), nb::arg("max_dim") = 0u);

    m.def("has_gl_batch_dispatch", &uc_gl::has_gl_batch_dispatch);
    m.def("clear_gl_batch_dispatch_cache", &uc_gl::clear_gl_batch_dispatch_cache);

    m.def("gl_batch_dispatch_cull", [](
        uint32_t prog,
        std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t> locs_tup,
        nb::ndarray<const float, nb::c_contig, nb::device::cpu> planes,
        nb::ndarray<const float, nb::c_contig, nb::device::cpu> view_mat,
        float proj_y,
        float vp_h,
        float default_min_px,
        int32_t is_ortho,
        nb::ndarray<const uint32_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> tasks
    ) -> bool {
        uc_gl::CullLocs locs{
            std::get<0>(locs_tup),
            std::get<1>(locs_tup),
            std::get<2>(locs_tup),
            std::get<3>(locs_tup),
            std::get<4>(locs_tup),
            std::get<5>(locs_tup),
            std::get<6>(locs_tup),
            std::get<7>(locs_tup),
            std::get<8>(locs_tup),
        };
        return uc_gl::gl_batch_dispatch_cull(
            prog,
            locs,
            planes.data(),
            static_cast<uint32_t>(planes.size()),
            view_mat.data(),
            static_cast<uint32_t>(view_mat.size()),
            proj_y,
            vp_h,
            default_min_px,
            is_ortho,
            tasks.data(),
            static_cast<uint32_t>(tasks.shape(0))
        );
    }, nb::arg("prog"), nb::arg("locs"), nb::arg("planes"), nb::arg("view_mat"),
       nb::arg("proj_y"), nb::arg("vp_h"), nb::arg("default_min_px"),
       nb::arg("is_ortho"), nb::arg("tasks"));

    m.def("gl_batch_draw_gbuf", [](
        std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t> locs_tup,
        nb::ndarray<const uint32_t, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu> buckets,
        nb::ndarray<const uint32_t, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu> ind_draws,
        nb::ndarray<const uint32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> dir_meta,
        nb::ndarray<const float, nb::shape<-1, 41>, nb::c_contig, nb::device::cpu> dir_mats
    ) -> std::tuple<bool, uint32_t, uint32_t> {
        uc_gl::GbufDrawLocs locs{
            std::get<0>(locs_tup),
            std::get<1>(locs_tup),
            std::get<2>(locs_tup),
            std::get<3>(locs_tup),
            std::get<4>(locs_tup),
            std::get<5>(locs_tup),
            std::get<6>(locs_tup),
            std::get<7>(locs_tup),
            std::get<8>(locs_tup),
            std::get<9>(locs_tup),
            std::get<10>(locs_tup),
            std::get<11>(locs_tup),
        };
        const uint32_t n_dir = static_cast<uint32_t>(
            std::min(dir_meta.shape(0), dir_mats.shape(0))
        );
        return uc_gl::gl_batch_draw_gbuf(
            locs,
            buckets.data(),
            static_cast<uint32_t>(buckets.shape(0)),
            ind_draws.data(),
            static_cast<uint32_t>(ind_draws.shape(0)),
            dir_meta.data(),
            dir_mats.data(),
            n_dir
        );
    }, nb::arg("locs"), nb::arg("buckets"), nb::arg("ind_draws"),
       nb::arg("dir_meta"), nb::arg("dir_mats"));

    m.def("gl_batch_draw_translucent", [](
        std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t> locs_tup,
        bool dual_pass,
        nb::ndarray<const uint32_t, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu> meta,
        nb::ndarray<const float, nb::shape<-1, 26>, nb::c_contig, nb::device::cpu> mats
    ) -> std::tuple<bool, uint32_t> {
        uc_gl::TranslucentDrawLocs locs{
            std::get<0>(locs_tup),
            std::get<1>(locs_tup),
            std::get<2>(locs_tup),
            std::get<3>(locs_tup),
            std::get<4>(locs_tup),
            std::get<5>(locs_tup),
            std::get<6>(locs_tup),
            std::get<7>(locs_tup),
            std::get<8>(locs_tup),
        };
        const uint32_t n_draws = static_cast<uint32_t>(
            std::min(meta.shape(0), mats.shape(0))
        );
        return uc_gl::gl_batch_draw_translucent(locs, dual_pass, meta.data(), mats.data(), n_draws);
    }, nb::arg("locs"), nb::arg("dual_pass"), nb::arg("meta"), nb::arg("mats"));

    m.def("gl_batch_draw_translucent_instanced", [](
        std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t> locs_tup,
        bool dual_pass,
        uint32_t stream_vbo,
        nb::ndarray<const uint32_t, nb::shape<-1, 10>, nb::c_contig, nb::device::cpu> meta,
        nb::ndarray<const float, nb::shape<-1>, nb::c_contig, nb::device::cpu> extents,
        nb::ndarray<const float, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> inst_mats
    ) -> std::tuple<bool, uint32_t> {
        uc_gl::TranslucentDrawLocs locs{
            std::get<0>(locs_tup),
            std::get<1>(locs_tup),
            std::get<2>(locs_tup),
            std::get<3>(locs_tup),
            std::get<4>(locs_tup),
            std::get<5>(locs_tup),
            std::get<6>(locs_tup),
            std::get<7>(locs_tup),
            std::get<8>(locs_tup),
        };
        const uint32_t n_draws = static_cast<uint32_t>(
            std::min(meta.shape(0), extents.shape(0))
        );
        return uc_gl::gl_batch_draw_translucent_instanced(
            locs,
            dual_pass,
            stream_vbo,
            meta.data(),
            extents.data(),
            n_draws,
            inst_mats.data(),
            static_cast<uint32_t>(inst_mats.shape(0))
        );
    }, nb::arg("locs"), nb::arg("dual_pass"), nb::arg("stream_vbo"), nb::arg("meta"), nb::arg("extents"), nb::arg("inst_mats"));

#ifdef UC_HAS_MATERIALX_SHADERGEN
    m.def("mtlx_shadergen_available", []() -> bool {
        return uc_mtlx::MtlxShaderGenContext::instance().is_available();
    });

    m.def("mtlx_shadergen_libraries_dir", []() -> std::string {
        auto& ctx = uc_mtlx::MtlxShaderGenContext::instance();
        ctx.is_available();
        return ctx.libraries_dir();
    });

    m.def("mtlx_validate", [](const std::string& mtlx_xml) -> std::tuple<bool, std::string> {
        uc_mtlx::MtlxValidateResult r;
        {
            nb::gil_scoped_release release;
            r = uc_mtlx::MtlxShaderGenContext::instance().validate(mtlx_xml);
        }
        return std::make_tuple(r.ok, r.message);
    }, nb::arg("mtlx_xml"));

    m.def("mtlx_generate_mdl", [](const std::string& mtlx_xml, const std::string& material_name) -> nb::dict {
        uc_mtlx::MtlxMdlGenResult r;
        {
            nb::gil_scoped_release release;
            r = uc_mtlx::MtlxShaderGenContext::instance().generate_mdl(mtlx_xml, material_name);
        }
        nb::dict d;
        d["ok"] = r.ok;
        d["error"] = r.error;
        d["mdl_code"] = r.mdl_code;
        d["module_name"] = r.module_name;
        d["material_name"] = r.material_name;
        nb::list plist;
        for (const auto& p : r.params) {
            nb::dict pd;
            pd["name"] = p.name;
            pd["path"] = p.path;
            pd["mx_type"] = p.mx_type;
            pd["glsl_type"] = p.glsl_type;
            pd["value"] = p.value;
            plist.append(pd);
        }
        d["params"] = plist;
        nb::list tlist;
        for (const auto& t : r.texture_paths) tlist.append(t);
        d["texture_paths"] = tlist;
        return d;
    }, nb::arg("mtlx_xml"), nb::arg("material_name") = "");

    m.def("mtlx_generate_gbuffer_glsl", [](const std::string& mtlx_xml, const std::string& material_name) -> nb::dict {
        uc_mtlx::MtlxGlslGenResult r;
        {
            nb::gil_scoped_release release;
            r = uc_mtlx::MtlxShaderGenContext::instance().generate_gbuffer_glsl(mtlx_xml, material_name);
        }
        nb::dict d;
        d["ok"] = r.ok;
        d["error"] = r.error;
        d["fragment_source"] = r.fragment_source;
        nb::list ulist;
        for (const auto& u : r.uniforms) {
            nb::dict ud;
            ud["name"] = u.name;
            ud["path"] = u.path;
            ud["mx_type"] = u.mx_type;
            ud["glsl_type"] = u.glsl_type;
            ud["value"] = u.value;
            ulist.append(ud);
        }
        d["uniforms"] = ulist;
        nb::list tlist;
        for (const auto& t : r.texture_paths) tlist.append(t);
        d["texture_paths"] = tlist;
        return d;
    }, nb::arg("mtlx_xml"), nb::arg("material_name") = "");
#else
    m.def("mtlx_shadergen_available", []() -> bool { return false; });
    m.def("mtlx_shadergen_libraries_dir", []() -> std::string { return ""; });
    m.def("mtlx_validate", [](const std::string&) { return std::make_tuple(false, std::string("Built without MaterialX ShaderGen")); });
    m.def("mtlx_generate_mdl", [](const std::string&, const std::string&) {
        nb::dict d; d["ok"] = false; d["error"] = "Built without MaterialX ShaderGen"; return d;
    }, nb::arg("mtlx_xml"), nb::arg("material_name") = "");
    m.def("mtlx_generate_gbuffer_glsl", [](const std::string&, const std::string&) {
        nb::dict d; d["ok"] = false; d["error"] = "Built without MaterialX ShaderGen"; return d;
    }, nb::arg("mtlx_xml"), nb::arg("material_name") = "");
#endif
}
