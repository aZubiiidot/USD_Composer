#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace uc_mdl {

struct BakedMap2D {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;  // 1 (uint8 R8) or 4 (uint8 RGBA8)
    std::vector<uint8_t> pixels;
    bool valid() const { return width > 0 && height > 0 && (channels == 1u || channels == 4u) && !pixels.empty(); }
};

struct MdlDistillResult {
    bool ok = false;
    std::string error;
    std::string module_db_name;
    std::string material_def_name;
    std::string compiled_handle;
    std::string compiled_hash;
    std::string distilled_target;

    float base_color[3] = {0.8f, 0.8f, 0.8f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float ior = 1.5f;
    float specular_weight = 1.0f;
    float opacity = 1.0f;
    float transmission = 0.0f;
    float transmission_color[3] = {1.0f, 1.0f, 1.0f};
    float coat_weight = 0.0f;
    float coat_roughness = 0.1f;
    float coat_ior = 1.5f;
    float emission_color[3] = {0.0f, 0.0f, 0.0f};
    float emission_weight = 0.0f;
    bool thin_walled = false;

    std::vector<std::string> resource_files;
    std::string base_color_tex;
    std::string roughness_tex;
    std::string metallic_tex;
    std::string normal_tex;
    std::string opacity_tex;
    std::string emission_tex;

    BakedMap2D base_color_bake;
    BakedMap2D roughness_bake;
    BakedMap2D metallic_bake;
    BakedMap2D normal_bake;
    BakedMap2D opacity_bake;
    BakedMap2D emission_bake;
};

struct MdlParamOverride {
    enum Kind { K_FLOAT, K_BOOL, K_INT, K_COLOR3, K_FLOAT2, K_FLOAT3, K_FLOAT4, K_STRING, K_TEXTURE };
    Kind kind = K_FLOAT;
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t i = 0;
    bool b = false;
    std::string s;
    float gamma = 0.0f;
};

struct MdlPtxTextureDesc {
    uint32_t index = 0;            // 1-based texture ID matching MDL ITarget_code (0 = invalid)
    std::string db_name;
    std::string image_file;
    uint32_t shape = 0;            // 0=2D, 1=3D, 2=Cube, 3=Ptex, 4=bsdf_data (3D LUT)
    float gamma = 0.0f;
    bool is_uvtile = false;
    std::vector<std::string> uvtile_files;
    std::vector<int32_t> uvtile_u;
    std::vector<int32_t> uvtile_v;
    uint32_t df_rx = 0;
    uint32_t df_ry = 0;
    uint32_t df_rz = 0;
    uint32_t df_channels = 0;      // 1 (Float32) or 4 (Float32<3> padded to float4)
    std::string df_pixel_type;
    std::vector<float> df_data;
};

struct MdlPtxLightProfileDesc {
    uint32_t index = 0;            // 1-based resource index matching MDL ITarget_code (0 = sentinel)
    bool valid = false;
    std::string db_name;
    uint32_t res_theta = 0;
    uint32_t res_phi = 0;
    float theta_start = 0.0f;
    float phi_start = 0.0f;
    float theta_delta = 0.0f;
    float phi_delta = 0.0f;
    float candela_multiplier = 0.0f;
    float total_power = 0.0f;
    std::vector<float> eval_data;  // [res_theta * res_phi] normalized grid intensities
    std::vector<float> cdf_data;   // [(res_theta - 1) + (res_theta - 1) * (res_phi - 1)]
};

struct MdlPtxBsdfPartDesc {
    bool has_data = false;
    uint32_t res_theta = 0;
    uint32_t res_phi = 0;
    uint32_t num_channels = 0;     // 1 (scalar) or 3 (RGB original; eval_data is padded to 4)
    float max_albedo = 0.0f;
    std::vector<float> eval_data;  // symmetrized: 1 ch or 4 ch (RGBA32F float4 padded)
    std::vector<float> sample_data;
    std::vector<float> albedo_data;
};

struct MdlPtxBsdfMeasurementDesc {
    uint32_t index = 0;            // 1-based resource index matching MDL ITarget_code (0 = sentinel)
    std::string db_name;
    MdlPtxBsdfPartDesc parts[2];   // 0 = reflection, 1 = transmission
};

struct MdlPtxMaterialSlot {
    std::string compiled_handle;
    std::string base_fname;
    bool has_bsdf = false;
    bool has_bsdf_aux = false;
    bool has_emission_edf = false;
    bool has_emission_intensity_expr = false;
    bool emission_intensity_is_const = false;
    float emission_intensity_const[3] = {0.0f, 0.0f, 0.0f};
    bool has_cutout_expr = false;
    bool cutout_is_const = false;
    float cutout_const = 1.0f;
    bool cutout_uv0_only = false;
    int32_t cutout_tex_idx = 0;
    int32_t cutout_tex_chan = 0;
    bool thin_walled = false;
    uint32_t bsdf_func_index = 0xFFFFFFFFu;
    uint32_t bsdf_aux_func_index = 0xFFFFFFFFu;
    uint32_t edf_func_index = 0xFFFFFFFFu;
    uint32_t emission_intensity_func_index = 0xFFFFFFFFu;
    uint32_t cutout_func_index = 0xFFFFFFFFu;
    uint32_t ro_segment_offset = 0;
    std::vector<uint8_t> initial_arg_block;
};

struct MdlPtxCompileResult {
    bool ok = false;
    bool loaded_from_cache = false;
    std::string ptx_cache_key;
    std::string error;
    std::string ptx_code;
    std::string ro_segment_name;
    std::vector<uint8_t> ro_data;
    std::vector<MdlPtxTextureDesc> textures;
    std::vector<MdlPtxLightProfileDesc> light_profiles;
    std::vector<MdlPtxBsdfMeasurementDesc> bsdf_measurements;
    std::vector<MdlPtxMaterialSlot> slots;
    std::vector<std::string> callable_names;
};

class MdlSdkContext {
public:
    static MdlSdkContext& instance();

    bool is_initialized() const { return initialized_; }
    const std::string& last_error() const { return last_error_; }

    bool init(
        const std::string& sdk_bin_dir,
        const std::vector<std::string>& search_paths,
        std::string& out_error,
        bool include_os_env_paths = false
    );
    void shutdown();

    bool owns_neuray() const { return owns_neuray_; }
    bool is_attached_to_usd_mdl() const { return attached_usd_mdl_; }
    static void shutdown_usd_mdl();
    static void* get_usd_mdl_neuray_raw();

    bool add_search_path(const std::string& path);

    bool distill_material(
        const std::string& mdl_source_or_module,
        const std::string& sub_identifier,
        const std::unordered_map<std::string, MdlParamOverride>& overrides,
        float meters_per_unit,
        uint32_t bake_resolution,
        const std::string& target_model,
        MdlDistillResult& out_result
    );

    // Generate batched CUDA PTX for a list of compiled_handle IDs (MDL-4B)
    bool generate_ptx_for_materials(
        const std::vector<std::string>& compiled_handles,
        MdlPtxCompileResult& out_result
    );

    // Class-compiled live argument block inspection & update (3B)
    struct MdlCompileSourceResult {
        bool ok = false;
        std::string error;
        std::string module_db_name;
        std::string material_def_name;
        std::string compiled_handle;
        std::string compiled_hash;
        bool thin_walled = false;
        std::vector<std::string> param_names;
        std::vector<std::string> resource_files;
    };

    bool compile_mdl_source(
        const std::string& module_name,
        const std::string& mdl_source,
        const std::string& material_name,
        float meters_per_unit,
        MdlCompileSourceResult& out_result,
        const std::unordered_map<std::string, MdlParamOverride>& overrides = {}
    );

    bool has_compiled_handle(const std::string& compiled_handle) const;
    bool clone_compiled_handle(
        const std::string& base_handle,
        const std::unordered_map<std::string, MdlParamOverride>& overrides,
        std::string& out_new_handle
    );
    bool remove_compiled_handle(const std::string& compiled_handle);
    void clear_compiled_materials();

    bool supports_live_arg_block_params(
        const std::string& compiled_handle,
        const std::vector<std::string>& param_names
    ) const;

    bool update_material_arguments(
        const std::string& compiled_handle,
        const std::unordered_map<std::string, MdlParamOverride>& updates,
        std::vector<uint8_t>& out_arg_block_bytes,
        std::string& out_error
    );

    std::vector<std::string> get_live_arg_block_param_names(
        const std::string& compiled_handle
    ) const;

    void clear_live_arg_blocks();

    // Opaque accessor used in MDL-4B (returns mi::neuraylib::INeuray* / compiled material)
    void* raw_neuray() const { return neuray_; }
    void* get_cached_compiled_material(const std::string& handle) const;
    void* raw_transaction() const { return transaction_; }

private:
    MdlSdkContext() = default;
    ~MdlSdkContext();

    MdlSdkContext(const MdlSdkContext&) = delete;
    MdlSdkContext& operator=(const MdlSdkContext&) = delete;

    struct LiveArgBlock;

    void* dll_handle_ = nullptr;
    void* neuray_ = nullptr;
    void* mdl_factory_ = nullptr;
    void* data_factory_ = nullptr;
    void* impexp_api_ = nullptr;
    void* distiller_api_ = nullptr;
    void* image_api_ = nullptr;
    void* database_ = nullptr;
    void* transaction_ = nullptr;
    bool initialized_ = false;
    bool owns_neuray_ = false;
    bool attached_usd_mdl_ = false;
    std::string last_error_;
    std::string sdk_bin_dir_;
    std::vector<std::string> registered_paths_;
    uint64_t next_id_ = 1;
    mutable std::recursive_mutex ctx_mutex_;
    std::unordered_map<std::string, std::string> compiled_db_names_;
    std::unordered_map<std::string, std::vector<std::string>> compiled_aux_db_names_;
    std::unordered_map<std::string, std::unordered_map<std::string, MdlParamOverride>> cloned_handle_overrides_;
    std::unordered_map<std::string, std::string> compiled_source_meta_;
    std::unordered_map<std::string, uint64_t> loaded_str_mod_hashes_;
    std::unordered_map<std::string, LiveArgBlock*> live_arg_blocks_;
};

}  // namespace uc_mdl
