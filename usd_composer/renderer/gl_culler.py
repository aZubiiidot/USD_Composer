"""OpenGL 4.3 Compute Shader GPU Frustum Culler & Indirect Draw Command builder for InstanceGroups."""

from __future__ import annotations

import ctypes
import struct
from typing import Any, Dict, Optional, Tuple
import numpy as np
from OpenGL import GL

try:
    from usd_composer.renderer import usd_composer_native as _uc_native
except Exception:
    _uc_native = None


_INST_CULL_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer SrcMats { mat4 src_mats[]; };
layout(std430, binding = 1) writeonly buffer DstMats { mat4 dst_mats[]; };
layout(std430, binding = 2) buffer IndirectCmd {
    uint count;
    uint primCount;
    uint first;
    uint baseInstance;
};
layout(std430, binding = 3) readonly buffer SrcPrevMats { mat4 src_prev_mats[]; };
layout(std430, binding = 4) writeonly buffer DstPrevMats { mat4 dst_prev_mats[]; };

uniform vec4 u_planes[6];
uniform vec3 u_local_center;
uniform vec3 u_local_ext;
uniform uint u_count;
uniform mat4 u_view;
uniform float u_proj_y;
uniform float u_vp_h;
uniform float u_min_px_radius;
uniform int u_is_ortho;

void main() {
    uint gid = gl_GlobalInvocationID.y * (gl_NumWorkGroups.x * 128u) + gl_GlobalInvocationID.x;
    if (gid >= u_count) return;
    mat4 m = src_mats[gid];
    vec3 wc = (m * vec4(u_local_center, 1.0)).xyz;
    vec3 we = vec3(
        abs(m[0].x) * u_local_ext.x + abs(m[1].x) * u_local_ext.y + abs(m[2].x) * u_local_ext.z,
        abs(m[0].y) * u_local_ext.x + abs(m[1].y) * u_local_ext.y + abs(m[2].y) * u_local_ext.z,
        abs(m[0].z) * u_local_ext.x + abs(m[1].z) * u_local_ext.y + abs(m[2].z) * u_local_ext.z
    );
    for (int i = 0; i < 6; i++) {
        vec4 pl = u_planes[i];
        vec3 pv = vec3(
            (pl.x >= 0.0) ? (wc.x + we.x) : (wc.x - we.x),
            (pl.y >= 0.0) ? (wc.y + we.y) : (wc.y - we.y),
            (pl.z >= 0.0) ? (wc.z + we.z) : (wc.z - we.z)
        );
        if (dot(pl.xyz, pv) + pl.w < 0.0) {
            return;
        }
    }
    if (u_min_px_radius > 0.0) {
        float world_radius = length(we);
        float px_scale = abs(u_proj_y) * (u_vp_h * 0.5);
        if (u_is_ortho != 0) {
            if (world_radius * px_scale < u_min_px_radius) {
                return;
            }
        } else {
            vec3 vp = (u_view * vec4(wc, 1.0)).xyz;
            float view_depth = -vp.z;
            if (view_depth > world_radius) {
                float px_radius = (world_radius * px_scale) / max(view_depth, 1e-4);
                if (px_radius < u_min_px_radius) {
                    return;
                }
            }
        }
    }
    uint slot = atomicAdd(primCount, 1u);
    dst_mats[slot] = m;
    dst_prev_mats[slot] = src_prev_mats[gid];
}
"""


def _compile_cs(src: str) -> int:
    sh = int(GL.glCreateShader(GL.GL_COMPUTE_SHADER))
    GL.glShaderSource(sh, src)
    GL.glCompileShader(sh)
    if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(sh)
        GL.glDeleteShader(sh)
        raise RuntimeError(f"Culler compute compile error: {log}")
    prog = int(GL.glCreateProgram())
    GL.glAttachShader(prog, sh)
    GL.glLinkProgram(prog)
    GL.glDeleteShader(sh)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog)
        GL.glDeleteProgram(prog)
        raise RuntimeError(f"Culler compute link error: {log}")
    return prog


_IDENT_VIEW_F32 = np.eye(4, dtype=np.float32).ravel()
_CULL_TASK_PACKER = struct.Struct("<7If6f2I")
_PACKED_CULL_TASK_PACKER = struct.Struct("<8f4I")

_PACKED_CULL_CS = """
#version 430
layout(local_size_x = 128) in;

struct CullTask {
    vec4 center_minpx; // xyz = local center, w = min_px_radius
    vec4 ext_pad;      // xyz = local ext, w = unused
    uvec4 offsets;     // x = src_offset, y = dst_base, z = n_inst, w = cmd_idx
};

layout(std430, binding = 0) readonly buffer SrcMats { mat4 src_mats[]; };
layout(std430, binding = 1) writeonly buffer DstMats { mat4 dst_mats[]; };
layout(std430, binding = 2) buffer IndirectCmds { uint cmd_words[]; };
layout(std430, binding = 3) readonly buffer SrcPrevMats { mat4 src_prev_mats[]; };
layout(std430, binding = 4) writeonly buffer DstPrevMats { mat4 dst_prev_mats[]; };
layout(std430, binding = 5) readonly buffer TaskDescs { CullTask tasks[]; };
layout(std430, binding = 6) readonly buffer InstToTask { uint inst_task[]; };

uniform vec4 u_planes[6];
uniform uint u_total_inst;
uniform mat4 u_view;
uniform float u_proj_y;
uniform float u_vp_h;
uniform int u_is_ortho;

void main() {
    uint gid = gl_GlobalInvocationID.y * (gl_NumWorkGroups.x * 128u) + gl_GlobalInvocationID.x;
    if (gid >= u_total_inst) return;
    uint tidx = inst_task[gid];
    CullTask t = tasks[tidx];
    vec3 local_c = t.center_minpx.xyz;
    vec3 local_e = t.ext_pad.xyz;
    float min_px = t.center_minpx.w;
    mat4 m = src_mats[gid];
    vec3 wc = (m * vec4(local_c, 1.0)).xyz;
    vec3 we = vec3(
        abs(m[0].x) * local_e.x + abs(m[1].x) * local_e.y + abs(m[2].x) * local_e.z,
        abs(m[0].y) * local_e.x + abs(m[1].y) * local_e.y + abs(m[2].y) * local_e.z,
        abs(m[0].z) * local_e.x + abs(m[1].z) * local_e.y + abs(m[2].z) * local_e.z
    );
    for (int i = 0; i < 6; i++) {
        vec4 pl = u_planes[i];
        vec3 pv = vec3(
            (pl.x >= 0.0) ? (wc.x + we.x) : (wc.x - we.x),
            (pl.y >= 0.0) ? (wc.y + we.y) : (wc.y - we.y),
            (pl.z >= 0.0) ? (wc.z + we.z) : (wc.z - we.z)
        );
        if (dot(pl.xyz, pv) + pl.w < 0.0) {
            return;
        }
    }
    if (min_px > 0.0) {
        float world_radius = length(we);
        float px_scale = abs(u_proj_y) * (u_vp_h * 0.5);
        if (u_is_ortho != 0) {
            if (world_radius * px_scale < min_px) {
                return;
            }
        } else {
            vec3 vp = (u_view * vec4(wc, 1.0)).xyz;
            float view_depth = -vp.z;
            if (view_depth > world_radius) {
                float px_radius = (world_radius * px_scale) / max(view_depth, 1e-4);
                if (px_radius < min_px) {
                    return;
                }
            }
        }
    }
    uint slot = atomicAdd(cmd_words[t.offsets.w * 4u + 1u], 1u);
    uint out_idx = t.offsets.y + slot;
    dst_mats[out_idx] = m;
    dst_prev_mats[out_idx] = src_prev_mats[gid];
}
"""


class GLInstanceCuller:
    """Persistent GPU instance buffer + Compute Frustum & Screen-Size Culling + glDrawArraysIndirect manager."""

    def __init__(self):
        self._prog: int = 0
        self._compiled: Optional[bool] = None
        self._locs: Dict[str, int] = {}
        self._cache: Dict[Any, Dict[str, Any]] = {}
        self._packed_prog: int = 0
        self._packed_compiled: Optional[bool] = None
        self._packed_locs: Dict[str, int] = {}
        self._packed_cache: Dict[Any, Dict[str, Any]] = {}
        self.use_native_batch: bool = True
        self._native_task_buf: bytearray = bytearray()
        self.last_dispatch_used_native: bool = False

    @staticmethod
    def _has_gl_support() -> bool:
        try:
            ver = GL.glGetString(GL.GL_VERSION)
            return bool(ver) and hasattr(GL, "glDispatchCompute") and hasattr(GL, "glDrawArraysIndirect")
        except Exception:
            return False

    def ensure_compiled(self) -> bool:
        if self._compiled is not None:
            return self._compiled
        if not self._has_gl_support():
            return False
        try:
            self._prog = _compile_cs(_INST_CULL_CS)
            self._locs = {
                "planes": int(GL.glGetUniformLocation(self._prog, "u_planes")),
                "center": int(GL.glGetUniformLocation(self._prog, "u_local_center")),
                "ext": int(GL.glGetUniformLocation(self._prog, "u_local_ext")),
                "count": int(GL.glGetUniformLocation(self._prog, "u_count")),
                "view": int(GL.glGetUniformLocation(self._prog, "u_view")),
                "proj_y": int(GL.glGetUniformLocation(self._prog, "u_proj_y")),
                "vp_h": int(GL.glGetUniformLocation(self._prog, "u_vp_h")),
                "min_px": int(GL.glGetUniformLocation(self._prog, "u_min_px_radius")),
                "is_ortho": int(GL.glGetUniformLocation(self._prog, "u_is_ortho")),
            }
            self._compiled = True
        except Exception as e:
            print(f"[GLInstanceCuller Fallback]: {e}")
            self._compiled = False
        return bool(self._compiled)

    @staticmethod
    def _delete_entry_buffers(entry: Dict[str, Any]):
        old_bufs = [
            b for b in (
                entry.get("src_ssbo", 0),
                entry.get("dst_vbo", 0),
                entry.get("src_prev_ssbo", 0),
                entry.get("dst_prev_vbo", 0),
                entry.get("cmd_buf", 0),
                entry.get("task_ssbo", 0),
                entry.get("inst_task_ssbo", 0),
            ) if b
        ]
        if old_bufs:
            try:
                GL.glDeleteBuffers(len(old_bufs), old_bufs)
            except Exception:
                pass

    def ensure_packed_compiled(self) -> bool:
        if self._packed_compiled is not None:
            return bool(self._packed_compiled)
        if not self._has_gl_support() or not hasattr(GL, "glMultiDrawArraysIndirect"):
            self._packed_compiled = False
            return False
        try:
            self._packed_prog = _compile_cs(_PACKED_CULL_CS)
            self._packed_locs = {
                "planes": int(GL.glGetUniformLocation(self._packed_prog, "u_planes")),
                "total_inst": int(GL.glGetUniformLocation(self._packed_prog, "u_total_inst")),
                "view": int(GL.glGetUniformLocation(self._packed_prog, "u_view")),
                "proj_y": int(GL.glGetUniformLocation(self._packed_prog, "u_proj_y")),
                "vp_h": int(GL.glGetUniformLocation(self._packed_prog, "u_vp_h")),
                "is_ortho": int(GL.glGetUniformLocation(self._packed_prog, "u_is_ortho")),
            }
            self._packed_compiled = True
        except Exception as e:
            print(f"[GLInstanceCuller Packed Fallback]: {e}")
            self._packed_compiled = False
        return bool(self._packed_compiled)

    def create_packed_bucket(
        self,
        key: Any,
        src_mats: np.ndarray,
        src_prev_mats: np.ndarray,
        task_specs: list,
        inst_to_task: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Allocates packed GPU culling buffers + DrawArraysIndirectCommand[] buffer for a bucket."""
        self.delete_packed_bucket(key)
        src_arr = np.ascontiguousarray(src_mats, dtype=np.float32)
        prev_arr = np.ascontiguousarray(src_prev_mats, dtype=np.float32)
        it_arr = np.ascontiguousarray(inst_to_task, dtype=np.uint32)
        total_inst = int(src_arr.shape[0])
        n_cmds = int(len(task_specs))
        if total_inst <= 0 or n_cmds <= 0:
            return None

        src_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, src_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, src_arr.nbytes, src_arr, GL.GL_STATIC_DRAW)

        src_prev_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, src_prev_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, prev_arr.nbytes, prev_arr, GL.GL_STATIC_DRAW)

        dst_vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, dst_vbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, src_arr.nbytes, None, GL.GL_DYNAMIC_DRAW)

        dst_prev_vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, dst_prev_vbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, src_arr.nbytes, None, GL.GL_DYNAMIC_DRAW)

        cmd_init = np.zeros((n_cmds, 4), dtype=np.uint32)
        task_bytes = bytearray(n_cmds * 48)
        pack_task = _PACKED_CULL_TASK_PACKER.pack_into
        for cmd_i, sp in enumerate(task_specs):
            cmd_init[cmd_i, 0] = int(sp["vert_count"])
            cmd_init[cmd_i, 1] = 0
            cmd_init[cmd_i, 2] = int(sp["first"])
            cmd_init[cmd_i, 3] = int(sp["dst_base"])
            pack_task(
                task_bytes,
                cmd_i * 48,
                float(sp["cx"]),
                float(sp["cy"]),
                float(sp["cz"]),
                0.0,
                float(sp["ex"]),
                float(sp["ey"]),
                float(sp["ez"]),
                0.0,
                int(sp["src_off"]),
                int(sp["dst_base"]),
                int(sp["n_inst"]),
                cmd_i,
            )

        cmd_buf = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, cmd_buf)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, cmd_init.nbytes, cmd_init, GL.GL_DYNAMIC_DRAW)

        task_buf_np = np.frombuffer(task_bytes, dtype=np.uint8).copy()
        task_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, task_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, task_buf_np.nbytes, task_buf_np, GL.GL_DYNAMIC_DRAW)

        inst_task_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, inst_task_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, it_arr.nbytes, it_arr, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

        entry = {
            "n_inst": total_inst,
            "n_cmds": n_cmds,
            "src_ssbo": src_ssbo,
            "dst_vbo": dst_vbo,
            "src_prev_ssbo": src_prev_ssbo,
            "dst_prev_vbo": dst_prev_vbo,
            "cmd_buf": cmd_buf,
            "cmd_init": np.ascontiguousarray(cmd_init, dtype=np.uint32),
            "task_ssbo": task_ssbo,
            "task_bytes": task_bytes,
            "inst_task_ssbo": inst_task_ssbo,
            "min_px_sig": None,
        }
        self._packed_cache[key] = entry
        return entry

    def dispatch_packed_cull_buckets(
        self,
        bucket_min_px: Dict[Any, Tuple[float, ...]],
        frustum_planes: np.ndarray,
        view_arr: Optional[np.ndarray] = None,
        proj_y: float = 1.0,
        vp_h: float = 1080.0,
        is_ortho: bool = False,
    ) -> bool:
        """Dispatches 1 compute cull per packed instanced bucket across all prototypes."""
        if not bucket_min_px:
            return True
        if not self.ensure_packed_compiled() or frustum_planes is None:
            return False
        GL.glUseProgram(self._packed_prog)
        planes_f32 = np.ascontiguousarray(frustum_planes, dtype=np.float32)
        GL.glUniform4fv(self._packed_locs["planes"], 6, planes_f32)
        if self._packed_locs.get("view", -1) != -1:
            v_arr = np.ascontiguousarray(view_arr, dtype=np.float32) if view_arr is not None else _IDENT_VIEW_F32
            GL.glUniformMatrix4fv(self._packed_locs["view"], 1, GL.GL_FALSE, v_arr)
        if self._packed_locs.get("proj_y", -1) != -1:
            GL.glUniform1f(self._packed_locs["proj_y"], float(proj_y))
        if self._packed_locs.get("vp_h", -1) != -1:
            GL.glUniform1f(self._packed_locs["vp_h"], float(max(1.0, vp_h)))
        if self._packed_locs.get("is_ortho", -1) != -1:
            GL.glUniform1i(self._packed_locs["is_ortho"], 1 if is_ortho else 0)

        for key, min_px_tuple in bucket_min_px.items():
            entry = self._packed_cache.get(key)
            if entry is None or entry["n_inst"] <= 0:
                continue
            cmd_init = entry["cmd_init"]
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["cmd_buf"])
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, cmd_init.nbytes, cmd_init)

            if entry.get("min_px_sig") != min_px_tuple and len(min_px_tuple) == entry["n_cmds"]:
                tbuf = entry["task_bytes"]
                for ci, mpx in enumerate(min_px_tuple):
                    struct.pack_into("<f", tbuf, ci * 48 + 12, float(max(0.0, mpx)))
                t_arr = np.frombuffer(tbuf, dtype=np.uint8)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["task_ssbo"])
                GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, t_arr.nbytes, t_arr)
                entry["min_px_sig"] = min_px_tuple

            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, entry["src_ssbo"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["dst_vbo"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, entry["cmd_buf"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, entry["src_prev_ssbo"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, entry["dst_prev_vbo"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 5, entry["task_ssbo"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 6, entry["inst_task_ssbo"])
            GL.glUniform1ui(self._packed_locs["total_inst"], int(entry["n_inst"]))

            total_groups = (int(entry["n_inst"]) + 127) >> 7
            if total_groups <= 65535:
                GL.glDispatchCompute(total_groups, 1, 1)
            else:
                gy = (total_groups + 65534) // 65535
                gx = (total_groups + gy - 1) // gy
                GL.glDispatchCompute(gx, gy, 1)

        GL.glMemoryBarrier(GL.GL_COMMAND_BARRIER_BIT | GL.GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        GL.glUseProgram(0)
        return True

    def delete_packed_bucket(self, key: Any):
        entry = self._packed_cache.pop(key, None)
        if entry is not None:
            self._delete_entry_buffers(entry)

    def clear_packed(self):
        for entry in self._packed_cache.values():
            self._delete_entry_buffers(entry)
        self._packed_cache.clear()

    def _get_or_upload_entry(
        self,
        batch: Any,
        cache_key: Optional[Any] = None,
        revision: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        mats = getattr(batch, "instance_matrices", None)
        if mats is None or len(mats) == 0:
            return None
        key = cache_key if cache_key is not None else id(batch)
        mats_ptr = int(mats.ctypes.data)
        n_inst = int(len(mats))
        entry = self._cache.get(key)
        if (
            entry is not None
            and entry["n_inst"] == n_inst
            and entry["ptr"] == mats_ptr
            and (revision is None or entry.get("rev") == revision)
        ):
            return entry

        if entry is not None and entry["n_inst"] == n_inst:
            arr = np.ascontiguousarray(mats, dtype=np.float32)
            prev_mats = getattr(batch, "prev_instance_matrices", None)
            if prev_mats is not None and len(prev_mats) == n_inst:
                prev_arr = np.ascontiguousarray(prev_mats, dtype=np.float32)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["src_prev_ssbo"])
                GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, prev_arr.nbytes, prev_arr)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            else:
                # Copy previous frame's cur_model into src_prev_ssbo before updating src_ssbo
                GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, entry["src_ssbo"])
                GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, entry["src_prev_ssbo"])
                GL.glCopyBufferSubData(GL.GL_COPY_READ_BUFFER, GL.GL_COPY_WRITE_BUFFER, 0, 0, arr.nbytes)
                GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, 0)
                GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, 0)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["src_ssbo"])
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, arr)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            entry["ptr"] = mats_ptr
            entry["rev"] = revision
            return entry

        if entry is not None:
            self._delete_entry_buffers(entry)

        arr = np.ascontiguousarray(mats, dtype=np.float32)
        prev_mats = getattr(batch, "prev_instance_matrices", None)
        prev_arr = (
            np.ascontiguousarray(prev_mats, dtype=np.float32)
            if (prev_mats is not None and len(prev_mats) == n_inst)
            else arr
        )
        src_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, src_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)

        src_prev_ssbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, src_prev_ssbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, prev_arr.nbytes, prev_arr, GL.GL_STATIC_DRAW)

        dst_vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, dst_vbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, None, GL.GL_DYNAMIC_DRAW)

        dst_prev_vbo = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, dst_prev_vbo)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, None, GL.GL_DYNAMIC_DRAW)

        cmd_buf = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, cmd_buf)
        cmd_init = np.zeros(4, dtype=np.uint32)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, cmd_init.nbytes, cmd_init, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

        entry = {
            "n_inst": n_inst,
            "ptr": mats_ptr,
            "rev": revision,
            "src_ssbo": src_ssbo,
            "dst_vbo": dst_vbo,
            "src_prev_ssbo": src_prev_ssbo,
            "dst_prev_vbo": dst_prev_vbo,
            "cmd_buf": cmd_buf,
        }
        self._cache[key] = entry
        return entry

    def get_prev_matrices_vbo(self, batch: Any, cache_key: Optional[Any] = None) -> int:
        """Returns the culled previous-frame instance matrices VBO for the given batch."""
        key = cache_key if cache_key is not None else id(batch)
        entry = self._cache.get(key)
        return int(entry["dst_prev_vbo"]) if entry is not None else 0

    def begin_cull_batch(
        self,
        frustum_planes: np.ndarray,
        view_arr: Optional[np.ndarray] = None,
        proj_y: float = 1.0,
        vp_h: float = 1080.0,
        min_px_radius: float = 0.0,
        is_ortho: bool = False,
    ) -> bool:
        """Binds compute culler program and uploads frame-wide frustum/camera uniforms once."""
        if not self.ensure_compiled() or frustum_planes is None:
            return False
        GL.glUseProgram(self._prog)
        planes_f32 = np.ascontiguousarray(frustum_planes, dtype=np.float32)
        GL.glUniform4fv(self._locs["planes"], 6, planes_f32)
        if self._locs.get("view", -1) != -1:
            v_arr = np.ascontiguousarray(view_arr, dtype=np.float32) if view_arr is not None else _IDENT_VIEW_F32
            GL.glUniformMatrix4fv(self._locs["view"], 1, GL.GL_FALSE, v_arr)
        if self._locs.get("proj_y", -1) != -1:
            GL.glUniform1f(self._locs["proj_y"], float(proj_y))
        if self._locs.get("vp_h", -1) != -1:
            GL.glUniform1f(self._locs["vp_h"], float(max(1.0, vp_h)))
        if self._locs.get("min_px", -1) != -1:
            GL.glUniform1f(self._locs["min_px"], float(max(0.0, min_px_radius)))
        if self._locs.get("is_ortho", -1) != -1:
            GL.glUniform1i(self._locs["is_ortho"], 1 if is_ortho else 0)
        return True

    def dispatch_cull(
        self,
        batch: Any,
        vert_count: int,
        cache_key: Optional[Any] = None,
        revision: Optional[Any] = None,
        min_px_radius_override: Optional[float] = None,
    ) -> Optional[Tuple[int, int]]:
        """Dispatches GPU frustum + screen-size cull for one batch/group without issuing a barrier."""
        entry = self._get_or_upload_entry(batch, cache_key=cache_key, revision=revision)
        if entry is None:
            return None

        lmin = batch.local_bbox_min
        lmax = batch.local_bbox_max
        cx = 0.5 * (float(lmin[0]) + float(lmax[0]))
        cy = 0.5 * (float(lmin[1]) + float(lmax[1]))
        cz = 0.5 * (float(lmin[2]) + float(lmax[2]))
        ex = 0.5 * (float(lmax[0]) - float(lmin[0]))
        ey = 0.5 * (float(lmax[1]) - float(lmin[1]))
        ez = 0.5 * (float(lmax[2]) - float(lmin[2]))

        cmd_reset = np.array([int(vert_count), 0, 0, 0], dtype=np.uint32)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["cmd_buf"])
        GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, cmd_reset.nbytes, cmd_reset)

        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, entry["src_ssbo"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["dst_vbo"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, entry["cmd_buf"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, entry["src_prev_ssbo"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, entry["dst_prev_vbo"])

        GL.glUniform3f(self._locs["center"], cx, cy, cz)
        GL.glUniform3f(self._locs["ext"], ex, ey, ez)
        GL.glUniform1ui(self._locs["count"], entry["n_inst"])
        if min_px_radius_override is not None and self._locs.get("min_px", -1) != -1:
            GL.glUniform1f(self._locs["min_px"], float(max(0.0, min_px_radius_override)))

        GL.glDispatchCompute((entry["n_inst"] + 127) >> 7, 1, 1)
        return entry["dst_vbo"], entry["cmd_buf"]

    @staticmethod
    def finish_cull_batch():
        """Issues one shared memory barrier after all dispatch_cull calls and unbinds compute state."""
        GL.glMemoryBarrier(GL.GL_COMMAND_BARRIER_BIT | GL.GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        GL.glUseProgram(0)

    def dispatch_cull_batch(
        self,
        tasks: list,
        frustum_planes: np.ndarray,
        view_arr: Optional[np.ndarray] = None,
        proj_y: float = 1.0,
        vp_h: float = 1080.0,
        min_px_radius: float = 0.0,
        is_ortho: bool = False,
    ) -> Optional[Dict[Any, Tuple[int, int]]]:
        """Dispatches a list of (item, cache_key, vert_count, revision, min_px) via C++ GL or Python fallback."""
        self.last_dispatch_used_native = False
        if not self.ensure_compiled() or frustum_planes is None:
            return None
        if not tasks:
            return {}

        indirect_map: Dict[Any, Tuple[int, int]] = {}
        prepared = []
        get_entry = self._get_or_upload_entry
        for item, ckey, vcnt, rtok, min_px in tasks:
            entry = get_entry(item, cache_key=ckey, revision=rtok)
            if entry is None:
                continue
            indirect_map[ckey] = (entry["dst_vbo"], entry["cmd_buf"])
            ce = getattr(item, "local_center_ext", None)
            if ce is None and rtok is not None:
                ce = entry.get("bbox_ce")
            if ce is None:
                lmin = item.local_bbox_min
                lmax = item.local_bbox_max
                ce = (
                    0.5 * (float(lmin[0]) + float(lmax[0])),
                    0.5 * (float(lmin[1]) + float(lmax[1])),
                    0.5 * (float(lmin[2]) + float(lmax[2])),
                    0.5 * (float(lmax[0]) - float(lmin[0])),
                    0.5 * (float(lmax[1]) - float(lmin[1])),
                    0.5 * (float(lmax[2]) - float(lmin[2])),
                )
                if rtok is not None:
                    entry["bbox_ce"] = ce
            prepared.append((entry, int(vcnt), float(min_px if min_px is not None else min_px_radius), ce))

        if not prepared:
            return indirect_map

        if (
            self.use_native_batch
            and _uc_native is not None
            and hasattr(_uc_native, "gl_batch_dispatch_cull")
        ):
            n_tasks = len(prepared)
            req_bytes = n_tasks * 64
            if len(self._native_task_buf) < req_bytes:
                self._native_task_buf = bytearray(req_bytes)
            pack_into = _CULL_TASK_PACKER.pack_into
            buf = self._native_task_buf
            offset = 0
            for entry, vcnt, mpx, (cx, cy, cz, ex, ey, ez) in prepared:
                pack_into(
                    buf,
                    offset,
                    entry["src_ssbo"],
                    entry["dst_vbo"],
                    entry["cmd_buf"],
                    entry["src_prev_ssbo"],
                    entry["dst_prev_vbo"],
                    vcnt,
                    entry["n_inst"],
                    mpx,
                    cx,
                    cy,
                    cz,
                    ex,
                    ey,
                    ez,
                    0,
                    0,
                )
                offset += 64
            tasks_u32 = np.frombuffer(buf, dtype=np.uint32, count=n_tasks * 16).reshape(n_tasks, 16)
            planes_f32 = np.ascontiguousarray(frustum_planes, dtype=np.float32).ravel()
            v_arr = (
                np.ascontiguousarray(view_arr, dtype=np.float32).ravel()
                if view_arr is not None
                else _IDENT_VIEW_F32
            )
            locs = self._locs
            locs_tup = (
                locs.get("planes", -1),
                locs.get("center", -1),
                locs.get("ext", -1),
                locs.get("count", -1),
                locs.get("view", -1),
                locs.get("proj_y", -1),
                locs.get("vp_h", -1),
                locs.get("min_px", -1),
                locs.get("is_ortho", -1),
            )
            if _uc_native.gl_batch_dispatch_cull(
                int(self._prog),
                locs_tup,
                planes_f32,
                v_arr,
                float(proj_y),
                float(max(1.0, vp_h)),
                float(max(0.0, min_px_radius)),
                1 if is_ortho else 0,
                tasks_u32,
            ):
                self.last_dispatch_used_native = True
                return indirect_map

        # Safe Python fallback path
        if not self.begin_cull_batch(
            frustum_planes,
            view_arr=view_arr,
            proj_y=proj_y,
            vp_h=vp_h,
            min_px_radius=min_px_radius,
            is_ortho=is_ortho,
        ):
            return None
        for item, ckey, vcnt, rtok, min_px in tasks:
            res = self.dispatch_cull(
                item,
                vcnt,
                cache_key=ckey,
                revision=rtok,
                min_px_radius_override=min_px,
            )
            if res is not None:
                indirect_map[ckey] = res
        self.finish_cull_batch()
        return indirect_map

    def cull_and_prepare(
        self,
        batch: Any,
        vert_count: int,
        frustum_planes: np.ndarray,
        view_arr: Optional[np.ndarray] = None,
        proj_y: float = 1.0,
        vp_h: float = 1080.0,
        min_px_radius: float = 0.0,
        is_ortho: bool = False,
        cache_key: Optional[Any] = None,
        revision: Optional[Any] = None,
    ) -> Optional[Tuple[int, int]]:
        """Runs standalone single-batch GPU frustum (+ optional screen-size) culling."""
        if not self.begin_cull_batch(
            frustum_planes,
            view_arr=view_arr,
            proj_y=proj_y,
            vp_h=vp_h,
            min_px_radius=min_px_radius,
            is_ortho=is_ortho,
        ):
            return None
        res = self.dispatch_cull(batch, vert_count, cache_key=cache_key, revision=revision)
        self.finish_cull_batch()
        return res

    def prune_tuple_prefix(self, prefix: str, active_keys: set):
        """Deletes cached SSBO entries whose tuple key starts with prefix and is absent from active_keys."""
        stale = [
            k for k in self._cache
            if isinstance(k, tuple) and len(k) > 0 and k[0] == prefix and k not in active_keys
        ]
        for k in stale:
            self._delete_entry_buffers(self._cache.pop(k))

    def clear(self):
        for entry in self._cache.values():
            self._delete_entry_buffers(entry)
        self._cache.clear()
        self.clear_packed()

    def dispose_gl(self):
        """Idempotently releases all cached SSBOs, the compute program, and native dispatch state."""
        self.clear()
        if self._prog:
            try:
                GL.glDeleteProgram(int(self._prog))
            except Exception:
                pass
            self._prog = 0
        self._compiled = None
        self._locs.clear()
        if self._packed_prog:
            try:
                GL.glDeleteProgram(int(self._packed_prog))
            except Exception:
                pass
            self._packed_prog = 0
        self._packed_compiled = None
        self._packed_locs.clear()
        self._native_task_buf.clear()
        if _uc_native is not None and hasattr(_uc_native, "clear_gl_batch_dispatch_cache"):
            try:
                _uc_native.clear_gl_batch_dispatch_cache()
            except Exception:
                pass

    cleanup_gl = dispose_gl
