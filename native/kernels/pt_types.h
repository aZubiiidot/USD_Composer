#pragma once

#include <stdint.h>
#include <vector_types.h>
#include "mdl_tex_types.h"

#ifndef __CUDACC__
#include <stddef.h>
#endif

namespace uc_optix {

static constexpr uint32_t OPTIX_SBT_ALIGN = 16u;

enum RayType : uint32_t {
    RAY_TYPE_RADIANCE = 0u,
    RAY_TYPE_SHADOW   = 1u,
    RAY_TYPE_COUNT    = 2u,
};

struct __align__(16) ProtoGeomData {
    float4* v4;         // [num_tris * 3] xyz = pos, w = u
    float4* prev_v4;    // [num_tris * 3] previous-frame pos (nullptr for static meshes)
    float4* n4;         // [num_tris * 3] xyz = smooth normal, w = v
    float4* t4;         // [num_tris * 3] xyz = tangent, w = tangent sign
    float4* mats9;      // [14] MaterialX/OpenPBR 14-vec4 IR block
    const float2* uv1;  // [num_tris * 3] optional secondary UV channel (st1), nullptr if absent
    uint32_t num_tris;
    int32_t  mdl_mat_slot;  // -1 if standard IR PBR/Glass; >=0 index into params.mdl_materials[]
    int32_t  has_uv1;       // 1 if uv1 buffer is bound, else 0
    int32_t  pg_pad0;
};

struct __align__(16) InstXformData {
    float4 world_m3_cols[3];     // columns of upper 3x3 world matrix (for tangent)
    float4 norm_m3_rows[3];      // rows of inv(world_m3) (for normal)
    float4 prev_world_rows[3];   // rows of previous-frame 3x4 world transform
    float4 world_to_obj_rows[4]; // 4x4 row-major world->object transform for MDL state
    float4 obj_to_world_rows[4]; // 4x4 row-major object->world transform for MDL state
};

struct __align__(16) OptixLight {
    int32_t type;             // 0=distant, 1=point/sphere, 2=rect, 3=disk, 4=cyl, 5=spot
    int32_t is_dome_virtual;
    float intensity;
    float radius;             // Sphere/Disk/Cyl radius or Distant angular diameter (deg)

    float4 pos;               // xyz, w = cast_shadows (1.0 or 0.0)
    float4 dir;               // xyz, w = diffuse_mult
    float4 right;             // xyz, w = specular_mult
    float4 up;                // xyz, w = shaping:focus
    float4 color_size;        // rgb = color, w = size.x
    float4 spot_size;         // x = size.y, y = cone_angle_deg, z = cone_softness, w = rect_tex_slot (-1 if none)
    float4 shadow_focus;      // rgb = shadow:color, w = ies_row_slot (-1 if none)
    float4 focus_tint;        // rgb = shaping:focusTint, w = unused
};

// Minifazis 5.2: ReSTIR DI & GI Reservoir Structures
struct __align__(16) ReSTIRDIReservoir {
    float4 pos_type;   // xyz = sample world pos (or dir if distant/dome), w = encoded emitter index (-2=empty, -1=dome, >=0=lights[idx])
    float4 rad_dist;   // rgb = incident L_e * atten * intensity, w = distance to sample (1e6 if distant/dome)
    float4 stats;      // x = W_sum, y = W, z = p_hat, w = M (clamped sample count)
};

struct __align__(16) ReSTIRGIReservoir {
    float4 x_s_valid;  // xyz = secondary hit pos, w = 1.0 if valid surface GI sample else 0.0
    float4 n_s_lum;    // xyz = secondary hit normal, w = target luminance
    float4 rad_wsum;   // rgb = outgoing radiance L_s at x_s, w = W_sum
    float4 state;      // x = W, y = p_hat, z = M, w = sample_pdf
};

struct __align__(16) ReSTIRSurface {
    float4 p_rough;    // xyz = world P, w = roughness
    float4 n_met;      // xyz = shading N, w = metallic
    float4 gn_spec;    // xyz = geometric face normal, w = spec_prob
    float4 alb_dw;     // rgb = base_col, w = diff_weight
    float4 f0_valid;   // rgb = F0, w = 1.0 if valid opaque ReSTIR surface else 0.0
    float4 em_pad;     // rgb = primary emission, w = coat_ior
    float4 coat_col_w; // rgb = coat_col, w = coat_weight
    float4 coat_r_pad; // x = coat_roughness, yzw = unused
};

struct __align__(16) OptixLaunchParams {
    float4* color_out;
    float4* albedo_out;
    float4* normal_depth_out;

    uint32_t width;
    uint32_t height;
    uint32_t sample_index;
    uint32_t max_bounces;

    float4 eye_pos;       // xyz = camera world origin, w = time_code
    float4 inv_view[4];   // 4x4 row-major inverse view matrix rows
    float4 inv_proj[4];   // 4x4 row-major inverse projection matrix rows

    uint64_t traversable; // OptixTraversableHandle for IAS/GAS
    float4 sky_color;     // rgb = dome_color, w = dome_intensity

    // Extended PBR / Path Tracer state (Minifazis 4.2)
    uint32_t spf;
    uint32_t adaptive_sampling;
    uint32_t adaptive_min_samples;
    float adaptive_threshold;

    float firefly_clamp;
    float frame_seed;
    uint32_t interactive_mode;
    uint32_t lighting_mode;   // 0=headlight, 1=scene lights, 2=unlit

    int32_t has_dome_light;
    int32_t has_dome_map;
    int32_t has_dome_cdf;
    int32_t dome_colorspace;  // 0=sRGB, 1=linear, 2=ACEScg, 3=ACES2065-1

    int32_t show_dome_bg;
    int32_t enable_shadows;
    int32_t enable_diffuse;
    int32_t enable_specular;

    float4 bg_color;          // rgb = fallback background
    float4 dome_rot_rows[3];  // rows of 3x3 dome rotation matrix

    cudaTextureObject_t diff_tex_array;
    cudaTextureObject_t norm_tex_array;
    cudaTextureObject_t rough_tex_array;
    cudaTextureObject_t opacity_tex_array;
    cudaTextureObject_t dome_map_tex;
    cudaTextureObject_t dome_cdf_tex;

    int32_t has_diff_array;
    int32_t has_norm_array;
    int32_t has_rough_array;
    int32_t has_opacity_array;

    const ProtoGeomData* proto_geoms;
    const InstXformData* inst_xforms;
    const OptixLight* d_lights;
    const float* d_light_cdf;
    uint32_t num_lights;
    uint32_t light_cdf_valid;
    uint32_t* active_pixels_out;

    // Minifazis 5.1: Motion Vectors & Temporal Disocclusion Buffers
    float4* motion_out;              // xy = prev_uv - cur_uv, z = cur_hit_t, w = reproj_valid (0/1)
    float4* prev_normal_depth_out;   // previous frame normal_depth_out for disocclusion
    float4 prev_view_proj[4];        // previous frame row-vector View * Proj matrix rows
    float4 prev_eye_pos;             // xyz = prev camera pos, w = has_prev_frame (0/1)

    // Minifazis 5.2: ReSTIR DI + ReSTIR GI Buffers & Controls
    uint32_t enable_restir;
    uint32_t restir_frame_index;
    int32_t dome_format;      // 0=latlong, 1=mirroredBall, 2=angular
    uint32_t ies_count;       // number of rows in ies_lut_tex
    const ReSTIRDIReservoir* di_res_in;
    ReSTIRDIReservoir* di_init;
    ReSTIRDIReservoir* di_res_out;
    const ReSTIRGIReservoir* gi_res_in;
    ReSTIRGIReservoir* gi_init;
    ReSTIRGIReservoir* gi_res_out;
    ReSTIRSurface* restir_surfaces;
    float4* demod_out;               // demodulated total irradiance (for 5.3 CUDA SVGF)
    float4* spec_albedo_out;         // rgb = specular F_V / albedo, w = roughness (for 5.3 SVGF / DLSS-RR)

    // Stage physical scale (meters per scene unit, e.g. 0.01 for cm)
    float meters_per_unit;
    uint32_t tile_norm_offset;
    uint32_t tile_rough_offset;
    uint32_t tile_opacity_offset;

    // MDL-2B: Per-tile native CUDA texture objects (mixed 1K/2K/4K, R8/RGBA8/BCn) & UDIM LUT
    const cudaTextureObject_t* tile_texs;
    const int32_t* udim_lut;
    uint32_t num_tile_texs;
    uint32_t udim_lut_size;
    const uint8_t* tile_is_bc5;
    uint32_t norm_array_is_bc5;
    uint32_t restir_accum_count;

    // MDL-4B: compiled MDL CUDA PTX materials & texture runtime handler
    const UcMdlMaterialRecord* mdl_materials;
    uint32_t num_mdl_materials;
    int32_t is_ortho;
    const UcMdlTexHandler* mdl_tex_handler;

    // UsdLux Minifazis 1: RectLight texture array + IES 1D profile LUT
    cudaTextureObject_t rect_tex_array;
    cudaTextureObject_t ies_lut_tex;
    int32_t has_rect_tex_array;
    int32_t has_ies_lut;
};

struct alignas(OPTIX_SBT_ALIGN) RayGenSbtData {
    uint32_t pad[4];
};

struct alignas(OPTIX_SBT_ALIGN) MissSbtData {
    float4 bg_color;
};

struct alignas(OPTIX_SBT_ALIGN) HitGroupSbtData {
    uint32_t material_id;  // prototype index in params.proto_geoms[]
    uint32_t pad[3];
};

struct alignas(OPTIX_SBT_ALIGN) MdlCallableSbtData {
    uint32_t pad[4];
};

}  // namespace uc_optix
