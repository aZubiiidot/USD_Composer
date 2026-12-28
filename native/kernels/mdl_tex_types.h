#pragma once

#include <stdint.h>
#include <vector_types.h>

namespace uc_optix {

struct __align__(16) UcMdlTextureEntry {
    uint64_t cuda_tex_obj;    // Non-UDIM single-tile cudaTextureObject_t (0 if UDIM-backed)
    int32_t  width;
    int32_t  height;
    int32_t  depth;
    int32_t  udim_lut_offset; // -1 if single-tile; >=0 offset into udim_lut (10x10 = 100 entries: u 0..9, v 0..9)
    int32_t  udim_count;      // 100 when UDIM-backed
    int32_t  is_linear;       // 1 if linear, 0 if sRGB
    int32_t  is_bc5;          // 1 if BC5_UNORM (reconstruct Z in [0, 1]), 0 otherwise
    int32_t  pad1;
};

struct __align__(16) UcMdlLightProfileEntry {
    uint64_t eval_tex_obj;      // 2D cudaTextureObject_t (res_theta x res_phi, R32F normalized grid)
    uint64_t cdf_data;          // Device pointer (const float*) to 1D+2D CDF buffer
    uint32_t res_theta;
    uint32_t res_phi;
    float    inv_res_theta;
    float    inv_res_phi;
    float    theta_start;
    float    phi_start;
    float    theta_delta;
    float    phi_delta;
    float    theta_inv_delta;
    float    phi_inv_delta;
    float    candela_multiplier;
    float    total_power;
    uint32_t valid;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct __align__(16) UcMdlBsdfMeasurementEntry {
    uint64_t eval_tex_obj[2];   // 3D cudaTextureObject_t [0=reflection, 1=transmission]
    uint64_t sample_data[2];    // Device pointers (const float*) to 2-stage CDFs
    uint64_t albedo_data[2];    // Device pointers (const float*) to per-theta_in albedos
    uint32_t has_data[2];
    uint32_t num_channels[2];   // 1 (scalar) or 3 (RGB, uploaded as RGBA32F float4)
    uint32_t res_theta[2];
    uint32_t res_phi[2];
    float    inv_res_theta[2];
    float    inv_res_phi[2];
    float    max_albedo[2];
    uint32_t pad0;
    uint32_t pad1;
};

struct __align__(16) UcMdlTexHandler {
    void const*                       vtable;           // Matches mi::neuraylib::Texture_handler_base::vtable (offset 0)
    const UcMdlTextureEntry*          mdl_textures;     // Array indexed by 1-based MDL texture_idx
    uint32_t                          num_mdl_textures; // Count including sentinel slot 0
    uint32_t                          num_tile_texs;    // Length of shared per-tile UDIM array
    const uint64_t*                   tile_texs;        // Array of per-tile cudaTextureObject_t
    const int32_t*                    udim_lut;         // Flat UDIM LUT mapping (offset + iv*10 + iu) -> tile_texs index (-1 missing)
    const int32_t*                    tile_dims;        // [num_tile_texs * 2] = (w, h) per UDIM tile
    uint32_t                          udim_lut_size;
    uint32_t                          num_light_profiles;    // Count including sentinel slot 0
    const UcMdlLightProfileEntry*     light_profiles;        // Array indexed by 1-based MDL light_profile_idx
    const UcMdlBsdfMeasurementEntry*  bsdf_measurements;     // Array indexed by 1-based MDL bsdf_measurement_idx
    uint32_t                          num_bsdf_measurements; // Count including sentinel slot 0
    uint32_t                          disable_textures;      // 1 when Viewport Show -> Textures is off
};

struct __align__(16) UcMdlMaterialRecord {
    int32_t  bsdf_init_idx;     // Direct Callable SBT index (-1 if invalid)
    int32_t  bsdf_sample_idx;
    int32_t  bsdf_evaluate_idx;
    int32_t  bsdf_pdf_idx;
    int32_t  edf_init_idx;
    int32_t  edf_sample_idx;
    int32_t  edf_evaluate_idx;
    int32_t  edf_pdf_idx;
    int32_t  emit_int_idx;      // Direct Callable SBT index if varying emission, else -1
    int32_t  cutout_idx;        // Direct Callable SBT index if varying cutout, else -1
    int32_t  thin_walled;       // 1 if thin-walled, 0 otherwise
    float    cutout_const;      // Constant cutout opacity when cutout_idx < 0
    int32_t  bsdf_aux_idx;      // Direct Callable SBT index for _auxiliary (-1 if invalid)
    int32_t  cutout_uv0_only;   // 1 if geometry.cutout_opacity only needs UV0 (no N/T/B/P/inst_xforms)
    int32_t  cutout_tex_idx;    // >0 1-based mdl_textures index for direct 2D texture cutout fast path
    int32_t  cutout_tex_chan;   // 0..3 channel for cutout_tex_idx (0=float/r, 3=alpha)
    float4   emit_const_pad;    // xyz = constant surface.emission.intensity, w = 1 if const emission nonzero
    uint64_t ro_data_ptr;       // Device pointer to shared MDL ro_data_segment (or 0)
    uint64_t arg_block_ptr;     // Per-material device pointer to class-compiled ITarget_argument_block (or 0)
};

}  // namespace uc_optix
