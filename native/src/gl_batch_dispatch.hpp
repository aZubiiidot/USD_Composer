#pragma once

#include <cstdint>
#include <tuple>

namespace uc_gl {

struct CullLocs {
    int32_t planes = -1;
    int32_t center = -1;
    int32_t ext = -1;
    int32_t count = -1;
    int32_t view = -1;
    int32_t proj_y = -1;
    int32_t vp_h = -1;
    int32_t min_px = -1;
    int32_t is_ortho = -1;
};

struct GbufDrawLocs {
    int32_t use_vertex_mat_id = -1;
    int32_t has_tex_array = -1;
    int32_t has_norm_array = -1;
    int32_t has_scalar_array = -1;
    int32_t material_id = -1;
    int32_t pick_id = -1;
    int32_t use_prev_pos = -1;
    int32_t use_instancing = -1;
    int32_t use_prev_instancing = -1;
    int32_t model = -1;
    int32_t prev_model = -1;
    int32_t norm_mat = -1;
};

/// Returns true if an active OpenGL 4.3+ context has all required dispatch procs resolved.
bool has_gl_batch_dispatch();

/// Clears cached per-context GL function pointer tables (useful for testing/context churn).
void clear_gl_batch_dispatch_cache();

/// Executes batched GL compute frustum/screen-size cull dispatches with one trailing memory barrier.
/// Each task in tasks_u32 is 16 uint32 slots (64 bytes):
///   [0]=src_ssbo, [1]=dst_vbo, [2]=cmd_buf, [3]=src_prev_ssbo, [4]=dst_prev_vbo,
///   [5]=vert_count, [6]=n_inst, [7]=min_px_radius(f32 bits),
///   [8..10]=cx,cy,cz(f32 bits), [11..13]=ex,ey,ez(f32 bits), [14..15]=pad
bool gl_batch_dispatch_cull(
    uint32_t prog,
    const CullLocs& locs,
    const float* planes_ptr,
    uint32_t num_planes_floats,
    const float* view_ptr,
    uint32_t num_view_floats,
    float proj_y,
    float vp_h,
    float default_min_px,
    int32_t is_ortho,
    const uint32_t* tasks_u32,
    uint32_t num_tasks
);

/// Executes bucketed Opaque/Cutout G-Buffer indirect + static direct draw calls.
/// Returns (executed, inst_calls, dir_calls).
std::tuple<bool, uint32_t, uint32_t> gl_batch_draw_gbuf(
    const GbufDrawLocs& locs,
    const uint32_t* buckets_u32,
    uint32_t num_buckets,
    const uint32_t* ind_draws_u32,
    uint32_t num_ind_draws,
    const uint32_t* dir_meta_u32,
    const float* dir_mats_f32,
    uint32_t num_dir_draws
);

struct TranslucentDrawLocs {
    int32_t has_tex_array = -1;
    int32_t has_norm_array = -1;
    int32_t has_scalar_array = -1;
    int32_t material_id = -1;
    int32_t use_instancing = -1;
    int32_t model = -1;
    int32_t norm_mat = -1;
    int32_t is_backface = -1;
    int32_t batch_extent = -1;
};

/// Executes sorted non-instanced translucent draws with redundant texture/frontface state elision.
/// Each row in meta_u32 is 8 uint32: [vao, mat_id, vert_count, is_cw, tex_arr, norm_arr, scalar_arr, flags(b0=dbl,b1=single_pass)].
/// Each row in mats_f32 is 26 float32: [model(16), norm_mat(9), batch_extent(1)].
std::tuple<bool, uint32_t> gl_batch_draw_translucent(
    const TranslucentDrawLocs& locs,
    bool dual_pass,
    const uint32_t* meta_u32,
    const float* mats_f32,
    uint32_t num_draws
);

/// Executes sorted instanced translucent draws using one streaming VBO upload + state elision.
/// Each row in meta_u32 is 10 uint32: [vao, mat_id, vert_count, is_cw, tex_arr, norm_arr, scalar_arr, flags, inst_offset, inst_count].
std::tuple<bool, uint32_t> gl_batch_draw_translucent_instanced(
    const TranslucentDrawLocs& locs,
    bool dual_pass,
    uint32_t stream_vbo,
    const uint32_t* meta_u32,
    const float* extent_f32,
    uint32_t num_draws,
    const float* all_inst_mats_f32,
    uint32_t total_inst_mats
);

}  // namespace uc_gl
