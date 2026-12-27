#include "gl_batch_dispatch.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <GL/gl.h>
#endif

namespace uc_gl {

#ifdef _WIN32

namespace {

using GLsizeiptr = ptrdiff_t;
using GLintptr = ptrdiff_t;

constexpr GLenum kGL_ARRAY_BUFFER = 0x8892;
constexpr GLenum kGL_DRAW_INDIRECT_BUFFER = 0x8F3F;
constexpr GLenum kGL_SHADER_STORAGE_BUFFER = 0x90D2;
constexpr GLenum kGL_TEXTURE0 = 0x84C0;
constexpr GLenum kGL_TEXTURE6 = 0x84C6;
constexpr GLenum kGL_TEXTURE7 = 0x84C7;
constexpr GLenum kGL_TEXTURE_2D_ARRAY = 0x8C1A;
constexpr GLenum kGL_STREAM_DRAW = 0x88E0;
constexpr GLbitfield kGL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT = 0x00000001;
constexpr GLbitfield kGL_COMMAND_BARRIER_BIT = 0x00000040;

typedef void(APIENTRY* PFN_glBindTexture)(GLenum target, GLuint texture);
typedef void(APIENTRY* PFN_glDrawArrays)(GLenum mode, GLint first, GLsizei count);
typedef void(APIENTRY* PFN_glDrawArraysInstanced)(GLenum mode, GLint first, GLsizei count, GLsizei instancecount);
typedef void(APIENTRY* PFN_glCullFace)(GLenum mode);
typedef void(APIENTRY* PFN_glFrontFace)(GLenum mode);
typedef void(APIENTRY* PFN_glActiveTexture)(GLenum texture);
typedef void(APIENTRY* PFN_glBindBuffer)(GLenum target, GLuint buffer);
typedef void(APIENTRY* PFN_glBufferData)(GLenum target, GLsizeiptr size, const void* data, GLenum usage);
typedef void(APIENTRY* PFN_glBufferSubData)(GLenum target, GLintptr offset, GLsizeiptr size, const void* data);
typedef void(APIENTRY* PFN_glUseProgram)(GLuint program);
typedef void(APIENTRY* PFN_glUniform1i)(GLint location, GLint v0);
typedef void(APIENTRY* PFN_glUniform1ui)(GLint location, GLuint v0);
typedef void(APIENTRY* PFN_glUniform1f)(GLint location, GLfloat v0);
typedef void(APIENTRY* PFN_glUniform3f)(GLint location, GLfloat v0, GLfloat v1, GLfloat v2);
typedef void(APIENTRY* PFN_glUniform4fv)(GLint location, GLsizei count, const GLfloat* value);
typedef void(APIENTRY* PFN_glUniformMatrix3fv)(GLint location, GLsizei count, GLboolean transpose, const GLfloat* value);
typedef void(APIENTRY* PFN_glUniformMatrix4fv)(GLint location, GLsizei count, GLboolean transpose, const GLfloat* value);
typedef void(APIENTRY* PFN_glBindVertexArray)(GLuint array);
typedef void(APIENTRY* PFN_glEnableVertexAttribArray)(GLuint index);
typedef void(APIENTRY* PFN_glDisableVertexAttribArray)(GLuint index);
typedef void(APIENTRY* PFN_glVertexAttribPointer)(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void* pointer);
typedef void(APIENTRY* PFN_glVertexAttribDivisor)(GLuint index, GLuint divisor);
typedef void(APIENTRY* PFN_glBindBufferBase)(GLenum target, GLuint index, GLuint buffer);
typedef void(APIENTRY* PFN_glDrawArraysIndirect)(GLenum mode, const void* indirect);
typedef void(APIENTRY* PFN_glDispatchCompute)(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z);
typedef void(APIENTRY* PFN_glMemoryBarrier)(GLbitfield barriers);

struct GLDispatchProcs {
    bool valid = false;
    PFN_glBindTexture BindTexture = nullptr;
    PFN_glDrawArrays DrawArrays = nullptr;
    PFN_glDrawArraysInstanced DrawArraysInstanced = nullptr;
    PFN_glCullFace CullFace = nullptr;
    PFN_glFrontFace FrontFace = nullptr;
    PFN_glActiveTexture ActiveTexture = nullptr;
    PFN_glBindBuffer BindBuffer = nullptr;
    PFN_glBufferData BufferData = nullptr;
    PFN_glBufferSubData BufferSubData = nullptr;
    PFN_glUseProgram UseProgram = nullptr;
    PFN_glUniform1i Uniform1i = nullptr;
    PFN_glUniform1ui Uniform1ui = nullptr;
    PFN_glUniform1f Uniform1f = nullptr;
    PFN_glUniform3f Uniform3f = nullptr;
    PFN_glUniform4fv Uniform4fv = nullptr;
    PFN_glUniformMatrix3fv UniformMatrix3fv = nullptr;
    PFN_glUniformMatrix4fv UniformMatrix4fv = nullptr;
    PFN_glBindVertexArray BindVertexArray = nullptr;
    PFN_glEnableVertexAttribArray EnableVertexAttribArray = nullptr;
    PFN_glDisableVertexAttribArray DisableVertexAttribArray = nullptr;
    PFN_glVertexAttribPointer VertexAttribPointer = nullptr;
    PFN_glVertexAttribDivisor VertexAttribDivisor = nullptr;
    PFN_glBindBufferBase BindBufferBase = nullptr;
    PFN_glDrawArraysIndirect DrawArraysIndirect = nullptr;
    PFN_glDispatchCompute DispatchCompute = nullptr;
    PFN_glMemoryBarrier MemoryBarrierFn = nullptr;
};

static void* resolve_gl_proc(const char* name, HMODULE opengl32_mod) {
    PROC p = wglGetProcAddress(name);
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    // WGL signals missing GL 1.2+ exports via 0, 1, 2, 3, or -1; GL 1.1 exports come from opengl32.dll.
    if (addr != 0 && addr != 1 && addr != 2 && addr != 3 && addr != static_cast<uintptr_t>(-1)) {
        return reinterpret_cast<void*>(p);
    }
    if (opengl32_mod != nullptr) {
        return reinterpret_cast<void*>(GetProcAddress(opengl32_mod, name));
    }
    return nullptr;
}

template <typename Fn>
static bool load_proc(Fn& out, const char* name, HMODULE opengl32_mod) {
    out = reinterpret_cast<Fn>(resolve_gl_proc(name, opengl32_mod));
    return out != nullptr;
}

static GLDispatchProcs load_procs_for_current_ctx() {
    GLDispatchProcs p;
    HMODULE gl_mod = GetModuleHandleA("opengl32.dll");
    bool ok = true;
    ok &= load_proc(p.BindTexture, "glBindTexture", gl_mod);
    ok &= load_proc(p.DrawArrays, "glDrawArrays", gl_mod);
    ok &= load_proc(p.DrawArraysInstanced, "glDrawArraysInstanced", gl_mod);
    ok &= load_proc(p.CullFace, "glCullFace", gl_mod);
    ok &= load_proc(p.FrontFace, "glFrontFace", gl_mod);
    ok &= load_proc(p.ActiveTexture, "glActiveTexture", gl_mod);
    ok &= load_proc(p.BindBuffer, "glBindBuffer", gl_mod);
    ok &= load_proc(p.BufferData, "glBufferData", gl_mod);
    ok &= load_proc(p.BufferSubData, "glBufferSubData", gl_mod);
    ok &= load_proc(p.UseProgram, "glUseProgram", gl_mod);
    ok &= load_proc(p.Uniform1i, "glUniform1i", gl_mod);
    ok &= load_proc(p.Uniform1ui, "glUniform1ui", gl_mod);
    ok &= load_proc(p.Uniform1f, "glUniform1f", gl_mod);
    ok &= load_proc(p.Uniform3f, "glUniform3f", gl_mod);
    ok &= load_proc(p.Uniform4fv, "glUniform4fv", gl_mod);
    ok &= load_proc(p.UniformMatrix3fv, "glUniformMatrix3fv", gl_mod);
    ok &= load_proc(p.UniformMatrix4fv, "glUniformMatrix4fv", gl_mod);
    ok &= load_proc(p.BindVertexArray, "glBindVertexArray", gl_mod);
    ok &= load_proc(p.EnableVertexAttribArray, "glEnableVertexAttribArray", gl_mod);
    ok &= load_proc(p.DisableVertexAttribArray, "glDisableVertexAttribArray", gl_mod);
    ok &= load_proc(p.VertexAttribPointer, "glVertexAttribPointer", gl_mod);
    ok &= load_proc(p.VertexAttribDivisor, "glVertexAttribDivisor", gl_mod);
    ok &= load_proc(p.BindBufferBase, "glBindBufferBase", gl_mod);
    ok &= load_proc(p.DrawArraysIndirect, "glDrawArraysIndirect", gl_mod);
    ok &= load_proc(p.DispatchCompute, "glDispatchCompute", gl_mod);
    ok &= load_proc(p.MemoryBarrierFn, "glMemoryBarrier", gl_mod);
    p.valid = ok;
    return p;
}

static std::mutex g_procs_mutex;
static std::unordered_map<uintptr_t, GLDispatchProcs> g_procs_by_ctx;

static bool get_current_procs(GLDispatchProcs& out) {
    HGLRC ctx = wglGetCurrentContext();
    if (ctx == nullptr) {
        return false;
    }
    const uintptr_t key = reinterpret_cast<uintptr_t>(ctx);
    std::lock_guard<std::mutex> lock(g_procs_mutex);
    auto it = g_procs_by_ctx.find(key);
    if (it != g_procs_by_ctx.end()) {
        out = it->second;
        return out.valid;
    }
    GLDispatchProcs loaded = load_procs_for_current_ctx();
    g_procs_by_ctx.emplace(key, loaded);
    out = loaded;
    return out.valid;
}

static inline float bits_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline void bind_mat4_attrib(const GLDispatchProcs& gl, GLuint vbo, GLuint base_loc) {
    gl.BindBuffer(kGL_ARRAY_BUFFER, vbo);
    for (GLuint col = 0; col < 4u; ++col) {
        GLuint loc = base_loc + col;
        gl.EnableVertexAttribArray(loc);
        gl.VertexAttribPointer(
            loc,
            4,
            GL_FLOAT,
            GL_FALSE,
            64,
            reinterpret_cast<const void*>(static_cast<uintptr_t>(col * 16u))
        );
        gl.VertexAttribDivisor(loc, 1u);
    }
    gl.BindBuffer(kGL_ARRAY_BUFFER, 0u);
}

static inline void unbind_mat4_attrib(const GLDispatchProcs& gl, GLuint base_loc) {
    for (GLuint col = 0; col < 4u; ++col) {
        GLuint loc = base_loc + col;
        gl.VertexAttribDivisor(loc, 0u);
        gl.DisableVertexAttribArray(loc);
    }
}

}  // namespace

bool has_gl_batch_dispatch() {
    GLDispatchProcs procs;
    return get_current_procs(procs);
}

void clear_gl_batch_dispatch_cache() {
    std::lock_guard<std::mutex> lock(g_procs_mutex);
    g_procs_by_ctx.clear();
}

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
) {
    if (prog == 0u || planes_ptr == nullptr || num_planes_floats < 24u || view_ptr == nullptr || num_view_floats < 16u) {
        return false;
    }
    GLDispatchProcs gl;
    if (!get_current_procs(gl)) {
        return false;
    }

    gl.UseProgram(prog);
    if (locs.planes != -1) {
        gl.Uniform4fv(locs.planes, 6, planes_ptr);
    }
    if (locs.view != -1) {
        gl.UniformMatrix4fv(locs.view, 1, GL_FALSE, view_ptr);
    }
    if (locs.proj_y != -1) {
        gl.Uniform1f(locs.proj_y, proj_y);
    }
    if (locs.vp_h != -1) {
        gl.Uniform1f(locs.vp_h, vp_h < 1.0f ? 1.0f : vp_h);
    }
    float last_min_px = default_min_px < 0.0f ? 0.0f : default_min_px;
    if (locs.min_px != -1) {
        gl.Uniform1f(locs.min_px, last_min_px);
    }
    if (locs.is_ortho != -1) {
        gl.Uniform1i(locs.is_ortho, is_ortho ? 1 : 0);
    }

    if (tasks_u32 != nullptr && num_tasks > 0u) {
        for (uint32_t i = 0u; i < num_tasks; ++i) {
            const uint32_t* t = tasks_u32 + static_cast<size_t>(i) * 16u;
            const uint32_t src_ssbo = t[0];
            const uint32_t dst_vbo = t[1];
            const uint32_t cmd_buf = t[2];
            const uint32_t src_prev_ssbo = t[3];
            const uint32_t dst_prev_vbo = t[4];
            const uint32_t vert_count = t[5];
            const uint32_t n_inst = t[6];
            if (n_inst == 0u || cmd_buf == 0u || src_ssbo == 0u || dst_vbo == 0u) {
                continue;
            }
            const float min_px = bits_to_float(t[7]);
            const float eff_min_px = min_px < 0.0f ? 0.0f : min_px;
            const float cx = bits_to_float(t[8]);
            const float cy = bits_to_float(t[9]);
            const float cz = bits_to_float(t[10]);
            const float ex = bits_to_float(t[11]);
            const float ey = bits_to_float(t[12]);
            const float ez = bits_to_float(t[13]);

            const uint32_t cmd_reset[4] = {vert_count, 0u, 0u, 0u};
            gl.BindBuffer(kGL_SHADER_STORAGE_BUFFER, cmd_buf);
            gl.BufferSubData(kGL_SHADER_STORAGE_BUFFER, 0, sizeof(cmd_reset), cmd_reset);

            gl.BindBufferBase(kGL_SHADER_STORAGE_BUFFER, 0u, src_ssbo);
            gl.BindBufferBase(kGL_SHADER_STORAGE_BUFFER, 1u, dst_vbo);
            gl.BindBufferBase(kGL_SHADER_STORAGE_BUFFER, 2u, cmd_buf);
            gl.BindBufferBase(kGL_SHADER_STORAGE_BUFFER, 3u, src_prev_ssbo);
            gl.BindBufferBase(kGL_SHADER_STORAGE_BUFFER, 4u, dst_prev_vbo);

            if (locs.center != -1) {
                gl.Uniform3f(locs.center, cx, cy, cz);
            }
            if (locs.ext != -1) {
                gl.Uniform3f(locs.ext, ex, ey, ez);
            }
            if (locs.count != -1) {
                gl.Uniform1ui(locs.count, n_inst);
            }
            if (locs.min_px != -1 && eff_min_px != last_min_px) {
                gl.Uniform1f(locs.min_px, eff_min_px);
                last_min_px = eff_min_px;
            }

            const uint32_t total_groups = (n_inst + 127u) >> 7;
            if (total_groups <= 65535u) {
                gl.DispatchCompute(total_groups, 1u, 1u);
            } else {
                const uint32_t gy = (total_groups + 65534u) / 65535u;
                const uint32_t gx = (total_groups + gy - 1u) / gy;
                gl.DispatchCompute(gx, gy, 1u);
            }
        }
    }

    gl.MemoryBarrierFn(kGL_COMMAND_BARRIER_BIT | kGL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
    gl.BindBuffer(kGL_SHADER_STORAGE_BUFFER, 0u);
    gl.UseProgram(0u);
    return true;
}

std::tuple<bool, uint32_t, uint32_t> gl_batch_draw_gbuf(
    const GbufDrawLocs& locs,
    const uint32_t* buckets_u32,
    uint32_t num_buckets,
    const uint32_t* ind_draws_u32,
    uint32_t num_ind_draws,
    const uint32_t* dir_meta_u32,
    const float* dir_mats_f32,
    uint32_t num_dir_draws
) {
    GLDispatchProcs gl;
    if (!get_current_procs(gl)) {
        return {false, 0u, 0u};
    }

    uint32_t inst_calls = 0u;
    uint32_t dir_calls = 0u;
    if (num_buckets == 0u || buckets_u32 == nullptr) {
        return {true, 0u, 0u};
    }

    GLboolean prev_cull_enabled = glIsEnabled(GL_CULL_FACE);
    GLint prev_front_face = GL_CCW;
    GLint prev_cull_mode = GL_BACK;
    glGetIntegerv(GL_FRONT_FACE, &prev_front_face);
    glGetIntegerv(GL_CULL_FACE_MODE, &prev_cull_mode);

    if (locs.use_vertex_mat_id != -1) {
        gl.Uniform1i(locs.use_vertex_mat_id, 0);
    }

    for (uint32_t bi = 0u; bi < num_buckets; ++bi) {
        const uint32_t* b = buckets_u32 + static_cast<size_t>(bi) * 8u;
        const uint32_t tex_arr_id = b[0];
        const uint32_t norm_arr_id = b[1];
        const uint32_t scalar_arr_id = b[2];
        const uint32_t ind_start = b[3];
        const uint32_t ind_count = b[4];
        const uint32_t dir_start = b[5];
        const uint32_t dir_count = b[6];

        if (tex_arr_id != 0u) {
            gl.ActiveTexture(kGL_TEXTURE0);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, tex_arr_id);
            if (locs.has_tex_array != -1) {
                gl.Uniform1i(locs.has_tex_array, 1);
            }
        } else if (locs.has_tex_array != -1) {
            gl.Uniform1i(locs.has_tex_array, 0);
        }

        if (locs.has_norm_array != -1) {
            if (norm_arr_id != 0u) {
                gl.ActiveTexture(kGL_TEXTURE6);
                gl.BindTexture(kGL_TEXTURE_2D_ARRAY, norm_arr_id);
                gl.Uniform1i(locs.has_norm_array, 1);
            } else {
                gl.Uniform1i(locs.has_norm_array, 0);
            }
        }

        if (locs.has_scalar_array != -1) {
            if (scalar_arr_id != 0u) {
                gl.ActiveTexture(kGL_TEXTURE7);
                gl.BindTexture(kGL_TEXTURE_2D_ARRAY, scalar_arr_id);
                gl.Uniform1i(locs.has_scalar_array, 1);
            } else {
                gl.Uniform1i(locs.has_scalar_array, 0);
            }
        }

        if (ind_draws_u32 != nullptr && ind_start < num_ind_draws) {
            const uint32_t ind_end = (ind_start + ind_count <= num_ind_draws) ? (ind_start + ind_count) : num_ind_draws;
            for (uint32_t ii = ind_start; ii < ind_end; ++ii) {
                const uint32_t* d = ind_draws_u32 + static_cast<size_t>(ii) * 8u;
                const uint32_t vao = d[0];
                if (vao == 0u) {
                    continue;
                }
                const uint32_t mat_id = d[1];
                const uint32_t pick_id = d[2];
                const uint32_t culled_vbo = d[3];
                const uint32_t cmd_buf = d[4];
                const uint32_t prev_vbo = d[5];

                gl.BindVertexArray(vao);
                if (locs.material_id != -1) {
                    gl.Uniform1ui(locs.material_id, mat_id);
                }
                if (locs.pick_id != -1) {
                    gl.Uniform1ui(locs.pick_id, pick_id);
                }
                if (locs.use_prev_pos != -1) {
                    gl.Uniform1i(locs.use_prev_pos, 0);
                }
                if (locs.use_instancing != -1) {
                    gl.Uniform1i(locs.use_instancing, 1);
                }
                bind_mat4_attrib(gl, culled_vbo, 5u);
                const bool use_prev_inst = (prev_vbo != 0u && locs.use_prev_instancing != -1);
                if (use_prev_inst) {
                    bind_mat4_attrib(gl, prev_vbo, 10u);
                    gl.Uniform1i(locs.use_prev_instancing, 1);
                } else if (locs.use_prev_instancing != -1) {
                    gl.Uniform1i(locs.use_prev_instancing, 0);
                }
                gl.BindBuffer(kGL_DRAW_INDIRECT_BUFFER, cmd_buf);
                gl.DrawArraysIndirect(GL_TRIANGLES, nullptr);
                gl.BindBuffer(kGL_DRAW_INDIRECT_BUFFER, 0u);
                unbind_mat4_attrib(gl, 5u);
                if (use_prev_inst) {
                    unbind_mat4_attrib(gl, 10u);
                }
                ++inst_calls;
            }
        }

        if (dir_meta_u32 != nullptr && dir_mats_f32 != nullptr && dir_start < num_dir_draws) {
            const uint32_t dir_end = (dir_start + dir_count <= num_dir_draws) ? (dir_start + dir_count) : num_dir_draws;
            for (uint32_t di = dir_start; di < dir_end; ++di) {
                const uint32_t* dm = dir_meta_u32 + static_cast<size_t>(di) * 4u;
                const uint32_t vao = dm[0];
                if (vao == 0u) {
                    continue;
                }
                const uint32_t mat_id = dm[1];
                const uint32_t pick_id = dm[2];
                const uint32_t vert_count = dm[3];
                const float* mats = dir_mats_f32 + static_cast<size_t>(di) * 41u;

                gl.BindVertexArray(vao);
                if (locs.material_id != -1) {
                    gl.Uniform1ui(locs.material_id, mat_id);
                }
                if (locs.pick_id != -1) {
                    gl.Uniform1ui(locs.pick_id, pick_id);
                }
                if (locs.use_prev_pos != -1) {
                    gl.Uniform1i(locs.use_prev_pos, 0);
                }
                if (locs.use_instancing != -1) {
                    gl.Uniform1i(locs.use_instancing, 0);
                }
                if (locs.use_prev_instancing != -1) {
                    gl.Uniform1i(locs.use_prev_instancing, 0);
                }
                if (locs.model != -1) {
                    gl.UniformMatrix4fv(locs.model, 1, GL_FALSE, mats);
                }
                if (locs.prev_model != -1) {
                    gl.UniformMatrix4fv(locs.prev_model, 1, GL_FALSE, mats + 16);
                }
                if (locs.norm_mat != -1) {
                    gl.UniformMatrix3fv(locs.norm_mat, 1, GL_FALSE, mats + 32);
                }
                gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count));
                ++dir_calls;
            }
        }
    }

    gl.BindVertexArray(0u);
    gl.ActiveTexture(kGL_TEXTURE7);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE6);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE0);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.FrontFace(static_cast<GLenum>(prev_front_face));
    gl.CullFace(static_cast<GLenum>(prev_cull_mode));
    if (prev_cull_enabled) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);

    return {true, inst_calls, dir_calls};
}

std::tuple<bool, uint32_t> gl_batch_draw_translucent(
    const TranslucentDrawLocs& locs,
    bool dual_pass,
    const uint32_t* meta_u32,
    const float* mats_f32,
    uint32_t num_draws
) {
    GLDispatchProcs gl;
    if (!get_current_procs(gl)) {
        return {false, 0u};
    }
    if (num_draws == 0u || meta_u32 == nullptr || mats_f32 == nullptr) {
        return {true, 0u};
    }

    GLboolean prev_cull_enabled = glIsEnabled(GL_CULL_FACE);
    GLint prev_front_face = GL_CCW;
    GLint prev_cull_mode = GL_BACK;
    glGetIntegerv(GL_FRONT_FACE, &prev_front_face);
    glGetIntegerv(GL_CULL_FACE_MODE, &prev_cull_mode);

    if (locs.use_instancing != -1) {
        gl.Uniform1i(locs.use_instancing, 0);
    }
    if (!dual_pass) {
        if (locs.is_backface != -1) {
            gl.Uniform1i(locs.is_backface, 0);
        }
        gl.CullFace(GL_BACK);
    }

    uint32_t last_tex = 0xFFFFFFFFu;
    uint32_t last_norm = 0xFFFFFFFFu;
    uint32_t last_scalar = 0xFFFFFFFFu;
    uint32_t last_cw = 0xFFFFFFFFu;
    uint32_t draws_done = 0u;

    for (uint32_t i = 0u; i < num_draws; ++i) {
        const uint32_t* m = meta_u32 + static_cast<size_t>(i) * 8u;
        const uint32_t vao = m[0];
        const uint32_t vert_count = m[2];
        if (vao == 0u || vert_count == 0u) {
            continue;
        }
        const uint32_t mat_id = m[1];
        const uint32_t is_cw = m[3];
        const uint32_t tex_arr = m[4];
        const uint32_t norm_arr = m[5];
        const uint32_t scalar_arr = m[6];
        const bool is_double_sided = ((m[7] & 1u) != 0u);
        const bool single_pass_only = ((m[7] & 2u) != 0u);

        if (tex_arr != last_tex) {
            gl.ActiveTexture(kGL_TEXTURE0);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, tex_arr);
            if (locs.has_tex_array != -1) {
                gl.Uniform1i(locs.has_tex_array, tex_arr != 0u ? 1 : 0);
            }
            last_tex = tex_arr;
        }
        if (locs.has_norm_array != -1 && norm_arr != last_norm) {
            gl.ActiveTexture(kGL_TEXTURE6);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, norm_arr);
            gl.Uniform1i(locs.has_norm_array, norm_arr != 0u ? 1 : 0);
            last_norm = norm_arr;
        }
        if (locs.has_scalar_array != -1 && scalar_arr != last_scalar) {
            gl.ActiveTexture(kGL_TEXTURE7);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, scalar_arr);
            gl.Uniform1i(locs.has_scalar_array, scalar_arr != 0u ? 1 : 0);
            last_scalar = scalar_arr;
        }
        if (is_cw != last_cw) {
            gl.FrontFace(is_cw != 0u ? GL_CW : GL_CCW);
            last_cw = is_cw;
        }

        const float* mats = mats_f32 + static_cast<size_t>(i) * 26u;
        gl.BindVertexArray(vao);
        if (locs.material_id != -1) {
            gl.Uniform1ui(locs.material_id, mat_id);
        }
        if (locs.model != -1) {
            gl.UniformMatrix4fv(locs.model, 1, GL_FALSE, mats);
        }
        if (locs.norm_mat != -1) {
            gl.UniformMatrix3fv(locs.norm_mat, 1, GL_FALSE, mats + 16);
        }
        if (locs.batch_extent != -1) {
            gl.Uniform1f(locs.batch_extent, mats[25]);
        }

        if (dual_pass && !single_pass_only) {
            glEnable(GL_CULL_FACE);
            if (locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 1);
            }
            gl.CullFace(GL_FRONT);
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count));
            if (locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 0);
            }
            gl.CullFace(GL_BACK);
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count));
            draws_done += 2u;
        } else {
            if (dual_pass && locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 0);
            }
            if (is_double_sided) {
                glDisable(GL_CULL_FACE);
            } else {
                glEnable(GL_CULL_FACE);
                gl.CullFace(GL_BACK);
            }
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count));
            ++draws_done;
        }
    }

    gl.BindVertexArray(0u);
    gl.ActiveTexture(kGL_TEXTURE7);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE6);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE0);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.FrontFace(static_cast<GLenum>(prev_front_face));
    gl.CullFace(static_cast<GLenum>(prev_cull_mode));
    if (prev_cull_enabled) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);

    return {true, draws_done};
}

std::tuple<bool, uint32_t> gl_batch_draw_translucent_instanced(
    const TranslucentDrawLocs& locs,
    bool dual_pass,
    uint32_t stream_vbo,
    const uint32_t* meta_u32,
    const float* extent_f32,
    uint32_t num_draws,
    const float* all_inst_mats_f32,
    uint32_t total_inst_mats
) {
    GLDispatchProcs gl;
    if (!get_current_procs(gl) || stream_vbo == 0u) {
        return {false, 0u};
    }
    if (num_draws == 0u || meta_u32 == nullptr || extent_f32 == nullptr || all_inst_mats_f32 == nullptr || total_inst_mats == 0u) {
        return {true, 0u};
    }

    GLboolean prev_cull_enabled = glIsEnabled(GL_CULL_FACE);
    GLint prev_front_face = GL_CCW;
    GLint prev_cull_mode = GL_BACK;
    glGetIntegerv(GL_FRONT_FACE, &prev_front_face);
    glGetIntegerv(GL_CULL_FACE_MODE, &prev_cull_mode);

    gl.BindBuffer(kGL_ARRAY_BUFFER, stream_vbo);
    gl.BufferData(
        kGL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(static_cast<size_t>(total_inst_mats) * 64u),
        all_inst_mats_f32,
        kGL_STREAM_DRAW
    );

    if (locs.use_instancing != -1) {
        gl.Uniform1i(locs.use_instancing, 1);
    }
    if (!dual_pass) {
        if (locs.is_backface != -1) {
            gl.Uniform1i(locs.is_backface, 0);
        }
        gl.CullFace(GL_BACK);
    }

    uint32_t last_tex = 0xFFFFFFFFu;
    uint32_t last_norm = 0xFFFFFFFFu;
    uint32_t last_scalar = 0xFFFFFFFFu;
    uint32_t last_cw = 0xFFFFFFFFu;
    uint32_t draws_done = 0u;

    for (uint32_t i = 0u; i < num_draws; ++i) {
        const uint32_t* m = meta_u32 + static_cast<size_t>(i) * 10u;
        const uint32_t vao = m[0];
        const uint32_t vert_count = m[2];
        const uint32_t inst_offset = m[8];
        const uint32_t inst_count = m[9];
        if (vao == 0u || vert_count == 0u || inst_count == 0u || inst_offset + inst_count > total_inst_mats) {
            continue;
        }
        const uint32_t mat_id = m[1];
        const uint32_t is_cw = m[3];
        const uint32_t tex_arr = m[4];
        const uint32_t norm_arr = m[5];
        const uint32_t scalar_arr = m[6];
        const bool is_double_sided = ((m[7] & 1u) != 0u);
        const bool single_pass_only = ((m[7] & 2u) != 0u);

        if (tex_arr != last_tex) {
            gl.ActiveTexture(kGL_TEXTURE0);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, tex_arr);
            if (locs.has_tex_array != -1) {
                gl.Uniform1i(locs.has_tex_array, tex_arr != 0u ? 1 : 0);
            }
            last_tex = tex_arr;
        }
        if (locs.has_norm_array != -1 && norm_arr != last_norm) {
            gl.ActiveTexture(kGL_TEXTURE6);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, norm_arr);
            gl.Uniform1i(locs.has_norm_array, norm_arr != 0u ? 1 : 0);
            last_norm = norm_arr;
        }
        if (locs.has_scalar_array != -1 && scalar_arr != last_scalar) {
            gl.ActiveTexture(kGL_TEXTURE7);
            gl.BindTexture(kGL_TEXTURE_2D_ARRAY, scalar_arr);
            gl.Uniform1i(locs.has_scalar_array, scalar_arr != 0u ? 1 : 0);
            last_scalar = scalar_arr;
        }
        if (is_cw != last_cw) {
            gl.FrontFace(is_cw != 0u ? GL_CW : GL_CCW);
            last_cw = is_cw;
        }

        gl.BindVertexArray(vao);
        gl.BindBuffer(kGL_ARRAY_BUFFER, stream_vbo);
        const size_t base_off = static_cast<size_t>(inst_offset) * 64u;
        for (GLuint col = 0u; col < 4u; ++col) {
            const GLuint loc = 5u + col;
            gl.EnableVertexAttribArray(loc);
            gl.VertexAttribPointer(
                loc,
                4,
                GL_FLOAT,
                GL_FALSE,
                64,
                reinterpret_cast<const void*>(base_off + static_cast<size_t>(col) * 16u)
            );
            gl.VertexAttribDivisor(loc, 1u);
        }
        if (locs.material_id != -1) {
            gl.Uniform1ui(locs.material_id, mat_id);
        }
        if (locs.batch_extent != -1) {
            gl.Uniform1f(locs.batch_extent, extent_f32[i]);
        }

        if (dual_pass && !single_pass_only) {
            glEnable(GL_CULL_FACE);
            if (locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 1);
            }
            gl.CullFace(GL_FRONT);
            gl.DrawArraysInstanced(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count), static_cast<GLsizei>(inst_count));
            if (locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 0);
            }
            gl.CullFace(GL_BACK);
            gl.DrawArraysInstanced(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count), static_cast<GLsizei>(inst_count));
            draws_done += 2u;
        } else {
            if (dual_pass && locs.is_backface != -1) {
                gl.Uniform1i(locs.is_backface, 0);
            }
            if (is_double_sided) {
                glDisable(GL_CULL_FACE);
            } else {
                glEnable(GL_CULL_FACE);
                gl.CullFace(GL_BACK);
            }
            gl.DrawArraysInstanced(GL_TRIANGLES, 0, static_cast<GLsizei>(vert_count), static_cast<GLsizei>(inst_count));
            ++draws_done;
        }
        unbind_mat4_attrib(gl, 5u);
    }

    gl.BindVertexArray(0u);
    gl.BindBuffer(kGL_ARRAY_BUFFER, 0u);
    gl.ActiveTexture(kGL_TEXTURE7);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE6);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.ActiveTexture(kGL_TEXTURE0);
    gl.BindTexture(kGL_TEXTURE_2D_ARRAY, 0u);
    gl.FrontFace(static_cast<GLenum>(prev_front_face));
    gl.CullFace(static_cast<GLenum>(prev_cull_mode));
    if (prev_cull_enabled) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
    if (locs.use_instancing != -1) {
        gl.Uniform1i(locs.use_instancing, 0);
    }

    return {true, draws_done};
}

#else

bool has_gl_batch_dispatch() { return false; }
void clear_gl_batch_dispatch_cache() {}

bool gl_batch_dispatch_cull(
    uint32_t, const CullLocs&, const float*, uint32_t, const float*, uint32_t,
    float, float, float, int32_t, const uint32_t*, uint32_t
) {
    return false;
}

std::tuple<bool, uint32_t, uint32_t> gl_batch_draw_gbuf(
    const GbufDrawLocs&, const uint32_t*, uint32_t, const uint32_t*, uint32_t,
    const uint32_t*, const float*, uint32_t
) {
    return {false, 0u, 0u};
}

std::tuple<bool, uint32_t> gl_batch_draw_translucent(
    const TranslucentDrawLocs&, bool, const uint32_t*, const float*, uint32_t
) {
    return {false, 0u};
}

std::tuple<bool, uint32_t> gl_batch_draw_translucent_instanced(
    const TranslucentDrawLocs&, bool, uint32_t, const uint32_t*, const float*, uint32_t, const float*, uint32_t
) {
    return {false, 0u};
}

#endif

}  // namespace uc_gl
