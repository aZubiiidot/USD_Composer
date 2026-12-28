#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <GL/gl.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <optix.h>
#include <optix_stubs.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "../kernels/pt_types.h"

namespace uc_optix {

struct GLTextureInteropSlot {
    GLuint tex_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    cudaGraphicsResource_t resource = nullptr;
};

struct GLBufferInteropSlot {
    GLuint buf_id = 0;
    cudaGraphicsResource_t resource = nullptr;
    uint64_t mapped_ptr = 0;
    size_t mapped_bytes = 0;
    bool is_mapped = false;
};

struct GLReadTexInteropSlot {
    GLuint tex_id = 0;
    GLenum target = GL_TEXTURE_2D;
    bool is_float_fmt = false;
    bool is_bc5_fmt = false;
    bool clamp_edge = false;
    bool point_filter = false;
    cudaGraphicsResource_t resource = nullptr;
    cudaTextureObject_t tex_obj = 0;
    bool is_mapped = false;
};

struct NativeCudaTileSlot {
    cudaArray_t cu_arr = nullptr;
    cudaMipmappedArray_t mip_arr = nullptr;
    cudaTextureObject_t tex_obj = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint32_t mip_levels = 0;
    uint32_t dxgi_fmt = 0;
    size_t vram_bytes = 0;
    bool clamp_edge = false;
    bool is_srgb = false;
};

struct ProtoGasSlot {
    uint64_t proto_id = 0;
    uint32_t num_tris = 0;
    int32_t mdl_mat_slot = -1;
    bool is_deforming = false;
    bool prev_v4_dirty = false;
    bool has_uv1 = false;
    CUdeviceptr d_v4 = 0;
    CUdeviceptr d_prev_v4 = 0;
    CUdeviceptr d_n4 = 0;
    CUdeviceptr d_t4 = 0;
    CUdeviceptr d_uv1 = 0;
    CUdeviceptr d_mats9 = 0;
    CUdeviceptr d_gas = 0;
    size_t gas_bytes = 0;
    CUdeviceptr d_update_tmp = 0;
    size_t update_tmp_bytes = 0;
    OptixTraversableHandle gas_handle = 0;
};

class OptixContextState {
public:
    OptixContextState() = default;
    ~OptixContextState();

    OptixContextState(const OptixContextState&) = delete;
    OptixContextState& operator=(const OptixContextState&) = delete;

    bool init_with_current_gl(bool debug_validation, std::string& out_error);
    void destroy();

    bool build_smoke_pipeline(const std::string& module_path, std::string& out_error);
    bool launch_smoke(
        const OptixLaunchParams& host_params,
        uint32_t width,
        uint32_t height,
        std::string& out_error
    );

    bool initialized() const { return optix_ctx_ != nullptr; }
    int cuda_device() const { return cuda_device_; }
    cudaStream_t stream() const { return stream_; }
    OptixDeviceContext optix_ctx() const { return optix_ctx_; }
    const std::string& device_name() const { return device_name_; }
    int cuda_driver_version() const { return cuda_driver_ver_; }
    int cuda_runtime_version() const { return cuda_runtime_ver_; }
    uint32_t ser_flags() const { return ser_flags_; }
    bool validation_enabled() const { return validation_enabled_; }
    const std::string& cache_location() const { return cache_location_; }

private:
    void destroy_smoke_pipeline();

    int cuda_device_ = -1;
    CUcontext cu_ctx_ = nullptr;
    cudaStream_t stream_ = nullptr;
    OptixDeviceContext optix_ctx_ = nullptr;

    std::string device_name_;
    std::string cache_location_;
    int cuda_driver_ver_ = 0;
    int cuda_runtime_ver_ = 0;
    uint32_t ser_flags_ = 0;
    bool validation_enabled_ = false;

    std::string loaded_module_path_;
    OptixModule smoke_module_ = nullptr;
    OptixProgramGroup pg_raygen_ = nullptr;
    OptixProgramGroup pg_miss_ = nullptr;
    OptixProgramGroup pg_hitgroup_ = nullptr;
    OptixPipeline smoke_pipeline_ = nullptr;
    OptixShaderBindingTable smoke_sbt_ = {};
    CUdeviceptr d_rg_record_ = 0;
    CUdeviceptr d_ms_record_ = 0;
    CUdeviceptr d_hg_record_ = 0;
    CUdeviceptr d_launch_params_ = 0;
};

class OptixInteropSession {
public:
    OptixInteropSession() = default;
    ~OptixInteropSession();

    OptixInteropSession(const OptixInteropSession&) = delete;
    OptixInteropSession& operator=(const OptixInteropSession&) = delete;

    bool init_with_current_gl(bool debug_validation, std::string& out_error);
    void cleanup();

    bool ensure_linear_aovs(uint32_t width, uint32_t height, std::string& out_error);
    uint64_t color_dev_ptr() const { return static_cast<uint64_t>(d_color_); }
    uint64_t albedo_dev_ptr() const { return static_cast<uint64_t>(d_albedo_); }
    uint64_t normal_depth_dev_ptr() const { return static_cast<uint64_t>(d_normal_depth_); }
    uint64_t motion_dev_ptr() const { return static_cast<uint64_t>(d_motion_); }
    uint64_t prev_normal_depth_dev_ptr() const { return static_cast<uint64_t>(d_prev_normal_depth_); }
    bool snapshot_prev_normal_depth(std::string& out_error);
    bool ensure_restir_buffers(uint32_t width, uint32_t height, std::string& out_error);
    void free_restir_buffers();
    uint64_t di_init_dev_ptr() const { return static_cast<uint64_t>(d_di_init_); }
    uint64_t di_res_dev_ptr(int idx) const { return static_cast<uint64_t>(d_di_res_[idx & 1]); }
    uint64_t gi_init_dev_ptr() const { return static_cast<uint64_t>(d_gi_init_); }
    uint64_t gi_res_dev_ptr(int idx) const { return static_cast<uint64_t>(d_gi_res_[idx & 1]); }
    uint64_t restir_surfaces_dev_ptr() const { return static_cast<uint64_t>(d_restir_surf_); }
    uint64_t demod_dev_ptr() const { return static_cast<uint64_t>(d_demod_out_); }
    uint64_t spec_albedo_dev_ptr() const { return static_cast<uint64_t>(d_spec_albedo_out_); }
    bool ensure_svgf_buffers(uint32_t width, uint32_t height, std::string& out_error);
    void free_svgf_buffers();
    uint64_t svgf_hist_illum_dev_ptr(int idx) const { return static_cast<uint64_t>(d_svgf_hist_illum_[idx & 1]); }
    uint64_t svgf_hist_mom_dev_ptr(int idx) const { return static_cast<uint64_t>(d_svgf_hist_mom_[idx & 1]); }
    uint64_t svgf_ping_dev_ptr(int idx) const { return static_cast<uint64_t>(d_svgf_ping_[idx & 1]); }
    uint64_t svgf_out_dev_ptr() const { return static_cast<uint64_t>(d_svgf_out_); }
    uint64_t svgf_prev_nd_dev_ptr() const { return static_cast<uint64_t>(d_svgf_prev_nd_); }
    uint32_t aov_width() const { return aov_w_; }
    uint32_t aov_height() const { return aov_h_; }

    bool register_gl_image(const std::string& slot_name, uint32_t gl_tex_id, uint32_t width, uint32_t height, std::string& out_error);
    void unregister_gl_image(const std::string& slot_name);
    bool copy_linear_to_gl_image(const std::string& slot_name, uint64_t src_dev_ptr, uint32_t width, uint32_t height, std::string& out_error);

    bool map_gl_buffer(uint32_t gl_buf_id, uint64_t& out_ptr, size_t& out_bytes, std::string& out_error);
    bool unmap_gl_buffer(uint32_t gl_buf_id, std::string& out_error);
    void unregister_gl_buffer(uint32_t gl_buf_id);

    bool launch_interop_smoke(
        const std::string& module_path,
        uint32_t color_tex_id,
        uint32_t albedo_tex_id,
        uint32_t gbuf_tex_id,
        uint32_t width,
        uint32_t height,
        const float* eye_pos3,
        const float* inv_view16,
        const float* inv_proj16,
        std::string& out_error
    );

    const OptixContextState& ctx_state() const { return ctx_; }
    void release_transient_buffers();
    size_t aov_vram_bytes() const;

private:
    void free_linear_aovs();

    OptixContextState ctx_;
    CUdeviceptr d_color_ = 0;
    CUdeviceptr d_albedo_ = 0;
    CUdeviceptr d_normal_depth_ = 0;
    CUdeviceptr d_motion_ = 0;
    CUdeviceptr d_prev_normal_depth_ = 0;
    uint32_t aov_w_ = 0;
    uint32_t aov_h_ = 0;

    // Minifazis 5.2 ReSTIR DI + GI buffers
    CUdeviceptr d_di_init_ = 0;
    CUdeviceptr d_di_res_[2] = {0, 0};
    CUdeviceptr d_gi_init_ = 0;
    CUdeviceptr d_gi_res_[2] = {0, 0};
    CUdeviceptr d_restir_surf_ = 0;
    CUdeviceptr d_demod_out_ = 0;
    CUdeviceptr d_spec_albedo_out_ = 0;
    uint32_t restir_w_ = 0;
    uint32_t restir_h_ = 0;

    // Minifazis 5.3 CUDA Temporal SVGF buffers
    CUdeviceptr d_svgf_hist_illum_[2] = {0, 0};
    CUdeviceptr d_svgf_hist_mom_[2] = {0, 0};
    CUdeviceptr d_svgf_ping_[2] = {0, 0};
    CUdeviceptr d_svgf_out_ = 0;
    CUdeviceptr d_svgf_prev_nd_ = 0;
    uint32_t svgf_w_ = 0;
    uint32_t svgf_h_ = 0;

    std::unordered_map<std::string, GLTextureInteropSlot> gl_images_;
    std::unordered_map<uint32_t, GLBufferInteropSlot> gl_buffers_;
};

class OptixSceneManager {
public:
    OptixSceneManager() = default;
    ~OptixSceneManager();

    OptixSceneManager(const OptixSceneManager&) = delete;
    OptixSceneManager& operator=(const OptixSceneManager&) = delete;

    bool init(OptixInteropSession* session, const std::string& pt_module_path, const std::string& vbo_sync_ptx_path, std::string& out_error);
    void cleanup();

    bool upload_prototype(
        uint64_t proto_id,
        const float* v4,
        const float* n4,
        const float* t4,
        const float* mats9,
        uint32_t num_tris,
        bool is_deforming,
        std::string& out_error,
        int32_t mdl_mat_slot = -1,
        const float* uv1 = nullptr
    );
    bool update_prototype_materials(
        uint64_t proto_id,
        const float* mats20,
        uint32_t num_tris,
        std::string& out_error,
        int32_t mdl_mat_slot = -1
    );
    void remove_prototype(uint64_t proto_id);
    void clear_prototypes();

    bool update_deforming_prototype_from_vbos(
        uint64_t proto_id,
        uint32_t vbo_pos,
        uint32_t vbo_norm,
        std::string& out_error
    );

    bool update_instances(
        const uint64_t* proto_ids,
        const float* matrices_4x4,
        uint32_t num_instances,
        std::string& out_error
    );

    bool has_native_tile(const std::string& key) const;
    bool upload_native_tile(
        const std::string& key,
        const uint8_t* pixels,
        uint32_t width,
        uint32_t height,
        uint32_t channels,
        bool clamp_edge,
        std::string& out_error
    );
    bool upload_native_tile_dds(
        const std::string& key,
        const std::string& dds_path,
        uint32_t max_dim,
        bool clamp_edge,
        bool is_srgb_view,
        std::string& out_error
    );
    bool set_native_texture_table(
        const std::vector<std::string>& tile_keys,
        const std::vector<int32_t>& udim_lut,
        std::string& out_error
    );
    void clear_native_textures();
    size_t prune_native_textures(const std::vector<std::string>& active_keys);

    struct VramUsageBreakdown {
        uint64_t protos_bytes = 0;
        uint64_t tiles_bytes = 0;
        uint64_t mdl_bytes = 0;
        uint64_t ias_bytes = 0;
        uint64_t lights_bytes = 0;
        uint64_t oidn_bytes = 0;
        uint64_t aov_bytes = 0;
        uint64_t total_bytes = 0;
    };
    VramUsageBreakdown get_vram_usage() const;
    void release_scene_vram();

    // MDL-4B: dynamic CUDA PTX compilation, callable groups, and MDL texture handler
    struct MdlCompileOutput {
        std::vector<int32_t> slot_per_handle;
        std::vector<std::string> tex_image_files;
        std::vector<float> tex_gammas;
        std::vector<uint32_t> tex_shapes;
        std::vector<bool> tex_is_uvtile;
        std::vector<std::vector<std::string>> tex_uvtile_files;
        std::vector<std::vector<int32_t>> tex_uvtile_u;
        std::vector<std::vector<int32_t>> tex_uvtile_v;
        uint32_t light_profile_count = 0;
        uint32_t bsdf_measurement_count = 0;
        bool ptx_cache_hit = false;
    };
    bool prepare_mdl_materials(
        const std::vector<std::string>& compiled_handles,
        const std::string& mdl_tex_runtime_ptx_path,
        MdlCompileOutput& out_info,
        std::string& out_error
    );
    bool set_mdl_texture_single(
        uint32_t tex_index,
        const uint8_t* rgba8,
        uint32_t width,
        uint32_t height,
        bool is_srgb,
        std::string& out_error
    );
    bool set_mdl_texture_dds(
        uint32_t tex_index,
        const std::string& dds_path,
        uint32_t max_dim,
        bool is_srgb_view,
        std::string& out_error
    );
    bool set_mdl_texture_udim(
        uint32_t tex_index,
        const std::vector<int32_t>& lut_100,
        std::string& out_error
    );
    bool finalize_mdl_tex_handler(std::string& out_error);
    bool update_mdl_arg_block(
        uint32_t mat_slot,
        const uint8_t* data,
        size_t size,
        std::string& out_error
    );
    void clear_mdl_materials();
    uint32_t mdl_pipeline_build_count() const { return mdl_pipeline_build_count_; }
    uint32_t mdl_module_gen() const { return mdl_pipeline_build_count_; }

    bool render_frame(
        const OptixLaunchParams& host_params_base,
        const std::vector<uc_optix::OptixLight>& host_lights,
        uint32_t color_tex_id,
        uint32_t albedo_tex_id,
        uint32_t gbuf_tex_id,
        uint32_t diff_arr_tex,
        uint32_t norm_arr_tex,
        uint32_t rough_arr_tex,
        uint32_t opacity_arr_tex,
        uint32_t dome_map_tex,
        uint32_t dome_cdf_tex,
        uint32_t& out_active_pixels,
        std::string& out_error,
        uint32_t rect_arr_tex = 0,
        uint32_t ies_lut_tex = 0
    );

    uint32_t proto_count() const { return static_cast<uint32_t>(protos_.size()); }
    uint32_t instance_count() const { return num_instances_; }
    uint64_t ias_handle() const { return static_cast<uint64_t>(ias_handle_); }
    uint32_t ser_flags() const { return session_ ? session_->ctx_state().ser_flags() : 0u; }
    void free_restir_buffers();
    void release_oidn_buffers();

    bool prepare_oidn_aovs(
        uint32_t width,
        uint32_t height,
        uint64_t& out_col_ptr,
        uint64_t& out_alb_ptr,
        uint64_t& out_nrm_ptr,
        uint64_t& out_out_ptr,
        std::string& out_error
    );
    bool finish_oidn_to_gl(
        uint32_t oidn_gl_tex_id,
        uint32_t width,
        uint32_t height,
        std::string& out_error
    );
    bool read_motion_buffer(uint32_t width, uint32_t height, float* out_rgba4, std::string& out_error);
    bool read_restir_buffers(uint32_t width, uint32_t height, float* out_demod4, float* out_spec4, std::string& out_error);
    bool run_cuda_svgf(
        uint32_t out_gl_tex_id,
        uint32_t width,
        uint32_t height,
        bool has_prev_frame,
        bool reset_history,
        bool use_restir_demod,
        std::string& out_error,
        uint32_t sample_count = 0,
        bool interactive_mode = false
    );
    bool read_svgf_buffer(uint32_t width, uint32_t height, float* out_rgba4, std::string& out_error);

private:
    bool build_pt_pipeline(const std::string& pt_module_path, const std::string& vbo_sync_ptx_path, std::string& out_error);
    void destroy_pt_pipeline();
    void free_proto_slot(ProtoGasSlot& slot);
    bool rebuild_sbt_and_proto_table(std::string& out_error);
    bool map_read_gl_tex(const std::string& key, uint32_t tex_id, uint32_t gl_target, bool clamp_edge, bool point_filter, cudaTextureObject_t& out_tex, std::string& out_error);
    void unmap_all_read_gl_texs();
    void release_all_read_gl_texs();
    void sync_mdl_tex_handler_tile_table();

    OptixInteropSession* session_ = nullptr;

    // OptiX PT Pipeline
    OptixModule pt_module_ = nullptr;
    OptixProgramGroup pg_rg_ = nullptr;
    OptixProgramGroup pg_rg_restir_init_ = nullptr;
    OptixProgramGroup pg_rg_restir_reuse_ = nullptr;
    OptixProgramGroup pg_ms_rad_ = nullptr;
    OptixProgramGroup pg_ms_sh_ = nullptr;
    OptixProgramGroup pg_hg_rad_ = nullptr;
    OptixProgramGroup pg_hg_sh_ = nullptr;
    OptixPipeline pt_pipeline_ = nullptr;
    OptixShaderBindingTable sbt_ = {};
    CUdeviceptr d_rg_sbt_ = 0;
    CUdeviceptr d_rg_restir_init_sbt_ = 0;
    CUdeviceptr d_rg_restir_reuse_sbt_ = 0;
    CUdeviceptr d_ms_sbt_ = 0;
    CUdeviceptr d_hg_sbt_ = 0;
    size_t hg_sbt_capacity_ = 0;
    CUdeviceptr d_launch_params_ = 0;
    CUdeviceptr d_active_pixels_ = 0;
    CUdeviceptr d_lights_ = 0;
    size_t lights_capacity_ = 0;
    CUdeviceptr d_light_cdf_ = 0;
    size_t light_cdf_capacity_ = 0;
    std::vector<uc_optix::OptixLight> cached_host_lights_;
    uint32_t cached_num_lights_ = 0;
    bool upload_lights_and_cdf(const std::vector<uc_optix::OptixLight>& lights, cudaStream_t st, std::string& out_error);
    void free_light_buffers();
    int restir_ping_ = 0;
    uint32_t restir_accum_count_ = 0;

    // MDL-4B callable pipeline & runtime resources
    std::string mdl_runtime_ptx_path_;
    OptixModuleCompileOptions pt_mod_opts_ = {};
    OptixPipelineCompileOptions pt_pipe_opts_ = {};
    OptixModule mdl_module_ = nullptr;
    std::vector<OptixProgramGroup> pg_mdl_callables_;
    CUdeviceptr d_callables_sbt_ = 0;
    uint32_t callables_sbt_count_ = 0;
    CUdeviceptr d_mdl_ro_data_ = 0;
    size_t mdl_ro_data_bytes_ = 0;
    CUdeviceptr d_mdl_materials_ = 0;
    uint32_t num_mdl_materials_ = 0;
    std::vector<CUdeviceptr> d_mdl_arg_blocks_;
    std::vector<size_t> mdl_arg_block_sizes_;
    uint32_t mdl_pipeline_build_count_ = 0;
    struct MdlLightProfileGpuSlot {
        cudaArray_t cu_arr = nullptr;
        cudaTextureObject_t tex_obj = 0;
        CUdeviceptr d_cdf = 0;
        size_t vram_bytes = 0;
    };
    struct MdlBsdfMeasurementGpuSlot {
        cudaArray_t eval_arr[2] = {nullptr, nullptr};
        cudaTextureObject_t eval_tex[2] = {0, 0};
        CUdeviceptr d_sample[2] = {0, 0};
        CUdeviceptr d_albedo[2] = {0, 0};
        size_t vram_bytes = 0;
    };
    std::vector<NativeCudaTileSlot> mdl_single_textures_;
    std::vector<uc_optix::UcMdlMaterialRecord> host_mdl_records_;
    std::vector<uc_optix::UcMdlTextureEntry> host_mdl_tex_entries_;
    std::vector<int32_t> host_mdl_udim_lut_;
    CUdeviceptr d_mdl_textures_ = 0;
    CUdeviceptr d_mdl_udim_lut_ = 0;
    CUdeviceptr d_mdl_tile_dims_ = 0;
    uint64_t mdl_tile_dims_bytes_ = 0;
    std::vector<MdlLightProfileGpuSlot> mdl_light_profile_slots_;
    std::vector<uc_optix::UcMdlLightProfileEntry> host_mdl_light_profiles_;
    CUdeviceptr d_mdl_light_profiles_ = 0;
    std::vector<MdlBsdfMeasurementGpuSlot> mdl_bsdf_measurement_slots_;
    std::vector<uc_optix::UcMdlBsdfMeasurementEntry> host_mdl_bsdf_measurements_;
    CUdeviceptr d_mdl_bsdf_measurements_ = 0;
    CUdeviceptr d_mdl_tex_handler_ = 0;
    uc_optix::UcMdlTexHandler host_mdl_tex_handler_ = {};
    bool has_mdl_tex_handler_ = false;
    bool relink_pt_pipeline_with_mdl(std::string& out_error);
    void destroy_mdl_pipeline_objects();

    // VBO copy & OIDN AOV CUDA kernels
    CUmodule vbo_mod_ = nullptr;
    CUfunction fn_copy_vbo_ = nullptr;
    CUfunction fn_oidn_prep_ = nullptr;
    CUfunction fn_oidn_unpack_ = nullptr;
    CUfunction fn_pack_prev_nd_ = nullptr;

    // Minifazis 5.3 CUDA SVGF kernels
    CUmodule svgf_mod_ = nullptr;
    CUfunction fn_svgf_temporal_ = nullptr;
    CUfunction fn_svgf_atrous_ = nullptr;
    CUfunction fn_svgf_remod_ = nullptr;
    int svgf_ping_ = 0;

    CUdeviceptr d_oidn_col_ = 0;
    CUdeviceptr d_oidn_alb_ = 0;
    CUdeviceptr d_oidn_nrm_ = 0;
    CUdeviceptr d_oidn_out_ = 0;
    CUdeviceptr d_oidn_rgba_ = 0;
    size_t oidn_pixels_cap_ = 0;

    // Prototypes & ordering for SBT
    std::unordered_map<uint64_t, ProtoGasSlot> protos_;
    std::vector<uint64_t> proto_order_;
    std::unordered_map<uint64_t, uint32_t> proto_id_to_slot_;
    CUdeviceptr d_proto_geoms_ = 0;
    size_t proto_geoms_capacity_ = 0;
    bool proto_table_dirty_ = true;

    // IAS & instance transforms
    CUdeviceptr d_instances_ = 0;
    size_t instances_capacity_ = 0;
    CUdeviceptr d_inst_xforms_ = 0;
    size_t inst_xforms_capacity_ = 0;
    CUdeviceptr d_ias_ = 0;
    size_t ias_bytes_ = 0;
    CUdeviceptr d_ias_tmp_ = 0;
    size_t ias_tmp_bytes_ = 0;
    OptixTraversableHandle ias_handle_ = 0;
    uint32_t num_instances_ = 0;
    std::vector<float> cur_inst_mats_;
    std::vector<float> prev_inst_mats_;
    uint32_t prev_num_instances_ = 0;
    bool inst_prev_dirty_ = false;

    // Read-only GL texture interop cache
    std::unordered_map<std::string, GLReadTexInteropSlot> read_texs_;

    // MDL-2B: Native per-tile CUDA texture objects & UDIM LUT
    std::unordered_map<std::string, NativeCudaTileSlot> native_tiles_;
    std::vector<cudaTextureObject_t> host_tile_texs_;
    std::vector<uint8_t> host_tile_is_bc5_;
    CUdeviceptr d_tile_texs_ = 0;
    size_t tile_texs_cap_ = 0;
    CUdeviceptr d_tile_is_bc5_ = 0;
    size_t tile_is_bc5_cap_ = 0;
    uint32_t num_tile_texs_ = 0;
    CUdeviceptr d_udim_lut_ = 0;
    size_t udim_lut_cap_ = 0;
    uint32_t udim_lut_size_ = 0;
};

}  // namespace uc_optix
