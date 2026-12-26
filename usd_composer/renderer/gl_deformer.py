"""OpenGL 4.3 Compute Shader accelerator for skeletal/deforming subdivision, vertex gathering, and smooth normals."""

from __future__ import annotations

import ctypes
import itertools
import weakref
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from OpenGL import GL

_DEFORM_UID_GEN = itertools.count(1)


_CSR_SUBDIV_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer PtsIn { float pts_in[]; };
layout(std430, binding = 1) buffer PtsOut { float pts_out[]; };
layout(std430, binding = 2) readonly buffer RowPtr { int row_ptr[]; };
layout(std430, binding = 3) readonly buffer ColIdx { int col_idx[]; };
layout(std430, binding = 4) readonly buffer Weights { float weights[]; };

uniform int u_row_start;
uniform int u_row_count;
uniform int u_n_in;

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= uint(u_row_count)) return;
    int r = u_row_start + int(gid);
    int k0 = row_ptr[r];
    int k1 = row_ptr[r + 1];
    if (k0 >= k1) return;
    vec3 acc = vec3(0.0);
    for (int k = k0; k < k1; k++) {
        int c = col_idx[k];
        float w = weights[k];
        int b = c * 3;
        vec3 p = (c < u_n_in)
            ? vec3(pts_in[b], pts_in[b + 1], pts_in[b + 2])
            : vec3(pts_out[b], pts_out[b + 1], pts_out[b + 2]);
        acc += w * p;
    }
    int ob = r * 3;
    pts_out[ob] = acc.x;
    pts_out[ob + 1] = acc.y;
    pts_out[ob + 2] = acc.z;
}
"""

_TRI_POS_NORM_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer PtsSub { float pts[]; };
layout(std430, binding = 1) readonly buffer TriIdx { int tri_idx[]; };
layout(std430, binding = 2) writeonly buffer VboPos { float vbo_pos[]; };
layout(std430, binding = 3) writeonly buffer VboFlat { float vbo_flat[]; };
layout(std430, binding = 4) writeonly buffer TriFn { float tri_fn[]; };

uniform int u_n_tris;
uniform float u_flip;

void main() {
    uint t = gl_GlobalInvocationID.x;
    if (t >= uint(u_n_tris)) return;
    int ti = int(t) * 3;
    int i0 = tri_idx[ti] * 3;
    int i1 = tri_idx[ti + 1] * 3;
    int i2 = tri_idx[ti + 2] * 3;
    vec3 p0 = vec3(pts[i0], pts[i0 + 1], pts[i0 + 2]);
    vec3 p1 = vec3(pts[i1], pts[i1 + 1], pts[i1 + 2]);
    vec3 p2 = vec3(pts[i2], pts[i2 + 1], pts[i2 + 2]);
    int ob = ti * 3;
    vbo_pos[ob]     = p0.x; vbo_pos[ob + 1] = p0.y; vbo_pos[ob + 2] = p0.z;
    vbo_pos[ob + 3] = p1.x; vbo_pos[ob + 4] = p1.y; vbo_pos[ob + 5] = p1.z;
    vbo_pos[ob + 6] = p2.x; vbo_pos[ob + 7] = p2.y; vbo_pos[ob + 8] = p2.z;

    vec3 fn = cross(p1 - p0, p2 - p0) * u_flip;
    float fl = length(fn);
    vec3 fn_u = (fl > 1e-8) ? (fn / fl) : vec3(0.0, 1.0, 0.0);
    tri_fn[ti] = fn_u.x; tri_fn[ti + 1] = fn_u.y; tri_fn[ti + 2] = fn_u.z;
    vbo_flat[ob]     = fn_u.x; vbo_flat[ob + 1] = fn_u.y; vbo_flat[ob + 2] = fn_u.z;
    vbo_flat[ob + 3] = fn_u.x; vbo_flat[ob + 4] = fn_u.y; vbo_flat[ob + 5] = fn_u.z;
    vbo_flat[ob + 6] = fn_u.x; vbo_flat[ob + 7] = fn_u.y; vbo_flat[ob + 8] = fn_u.z;
}
"""

_VERT_NORM_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer TriFn { float tri_fn[]; };
layout(std430, binding = 1) readonly buffer VTriPtr { int v_tri_ptr[]; };
layout(std430, binding = 2) readonly buffer VTriIdx { int v_tri_idx[]; };
layout(std430, binding = 3) writeonly buffer VNorms { float v_norms[]; };

uniform int u_n_pts;

void main() {
    uint v = gl_GlobalInvocationID.x;
    if (v >= uint(u_n_pts)) return;
    int k0 = v_tri_ptr[v];
    int k1 = v_tri_ptr[v + 1];
    vec3 acc = vec3(0.0);
    for (int k = k0; k < k1; k++) {
        int ti = v_tri_idx[k] * 3;
        acc += vec3(tri_fn[ti], tri_fn[ti + 1], tri_fn[ti + 2]);
    }
    float l = length(acc);
    vec3 n = (l > 1e-8) ? (acc / l) : vec3(0.0, 1.0, 0.0);
    int b = int(v) * 3;
    v_norms[b] = n.x;
    v_norms[b + 1] = n.y;
    v_norms[b + 2] = n.z;
}
"""

_GATHER_VEC3_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer Src { float src[]; };
layout(std430, binding = 1) readonly buffer Idx { int idx[]; };
layout(std430, binding = 2) writeonly buffer Dst { float dst[]; };

uniform int u_count;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(u_count)) return;
    int s = idx[i] * 3;
    int d = int(i) * 3;
    dst[d]     = src[s];
    dst[d + 1] = src[s + 1];
    dst[d + 2] = src[s + 2];
}
"""

_ORTHO_TAN_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer VboNorm { float vbo_norm[]; };
layout(std430, binding = 1) buffer VboTan { float vbo_tan[]; };

uniform int u_count;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(u_count)) return;
    int nb = int(i) * 3;
    int tb = int(i) * 4;
    vec3 n = vec3(vbo_norm[nb], vbo_norm[nb + 1], vbo_norm[nb + 2]);
    float nl = length(n);
    n = (nl > 1e-8) ? (n / nl) : vec3(0.0, 1.0, 0.0);
    vec3 t = vec3(vbo_tan[tb], vbo_tan[tb + 1], vbo_tan[tb + 2]);
    float hand = vbo_tan[tb + 3];
    vec3 t_ortho = t - n * dot(n, t);
    float tl = length(t_ortho);
    if (tl <= 1e-6) {
        vec3 up = (abs(n.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        t_ortho = normalize(cross(up, n));
    } else {
        t_ortho /= tl;
    }
    vbo_tan[tb]     = t_ortho.x;
    vbo_tan[tb + 1] = t_ortho.y;
    vbo_tan[tb + 2] = t_ortho.z;
    vbo_tan[tb + 3] = hand;
}
"""

_BVH_COPY_VERTS_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer VboPos { float vbo_pos[]; };
layout(std430, binding = 1) readonly buffer VboNorm { float vbo_norm[]; };
layout(std430, binding = 2) readonly buffer TriOrder { int tri_order[]; };
layout(std430, binding = 3) buffer BvhV4 { vec4 b_v4[]; };
layout(std430, binding = 4) buffer BvhN4 { vec4 b_n4[]; };

uniform int u_num_tris;
uniform int u_tri_off;

void main() {
    uint t = gl_GlobalInvocationID.x;
    if (t >= uint(u_num_tris)) return;
    int src_t = tri_order[t];
    int dst_v = (u_tri_off + int(t)) * 3;
    int src_f = src_t * 9;
    for (int k = 0; k < 3; k++) {
        int s = src_f + k * 3;
        b_v4[dst_v + k].xyz = vec3(vbo_pos[s], vbo_pos[s + 1], vbo_pos[s + 2]);
        b_n4[dst_v + k].xyz = vec3(vbo_norm[s], vbo_norm[s + 1], vbo_norm[s + 2]);
    }
}
"""

_BVH_REFIT_LEAVES_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer BvhV4 { vec4 b_v4[]; };
layout(std430, binding = 1) readonly buffer LeafNodes { int leaf_nodes[]; };
layout(std430, binding = 2) buffer BvhNodes { vec4 b_nodes[]; };

uniform int u_num_leaves;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(u_num_leaves)) return;
    int nid = leaf_nodes[i];
    vec4 d0 = b_nodes[nid * 2];
    vec4 d1 = b_nodes[nid * 2 + 1];
    int tri_start = int(d0.w + 0.5);
    int tri_count = int(d1.w + 0.5);
    vec3 bmin = vec3(1e30);
    vec3 bmax = vec3(-1e30);
    for (int t = 0; t < tri_count; t++) {
        int vb = (tri_start + t) * 3;
        vec3 p0 = b_v4[vb].xyz;
        vec3 p1 = b_v4[vb + 1].xyz;
        vec3 p2 = b_v4[vb + 2].xyz;
        bmin = min(bmin, min(p0, min(p1, p2)));
        bmax = max(bmax, max(p0, max(p1, p2)));
    }
    b_nodes[nid * 2].xyz = bmin - vec3(1e-4);
    b_nodes[nid * 2 + 1].xyz = bmax + vec3(1e-4);
}
"""

_BVH_REFIT_LEVEL_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer LevelNodes { int level_nodes[]; };
layout(std430, binding = 1) buffer BvhNodes { vec4 b_nodes[]; };

uniform int u_num_nodes;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(u_num_nodes)) return;
    int nid = level_nodes[i];
    int left = int(b_nodes[nid * 2].w + 0.5);
    int right = int(-b_nodes[nid * 2 + 1].w + 0.5);
    vec3 lmin = b_nodes[left * 2].xyz;
    vec3 lmax = b_nodes[left * 2 + 1].xyz;
    vec3 rmin = b_nodes[right * 2].xyz;
    vec3 rmax = b_nodes[right * 2 + 1].xyz;
    b_nodes[nid * 2].xyz = min(lmin, rmin);
    b_nodes[nid * 2 + 1].xyz = max(lmax, rmax);
}
"""

_TLAS_REFIT_LEAVES_CS = """
#version 430
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer InstBuf { vec4 b_insts[]; };
layout(std430, binding = 1) readonly buffer LeafNodes { int leaf_nodes[]; };
layout(std430, binding = 2) buffer BvhNodes { vec4 b_nodes[]; };

uniform int u_num_leaves;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(u_num_leaves)) return;
    int nid = leaf_nodes[i];
    vec4 d0 = b_nodes[nid * 2];
    vec4 d1 = b_nodes[nid * 2 + 1];
    int inst_start = int(d0.w + 0.5);
    int inst_count = int(d1.w + 0.5);
    vec3 bmin = vec3(1e30);
    vec3 bmax = vec3(-1e30);
    for (int k = 0; k < inst_count; k++) {
        int ib = (inst_start + k) * 10;
        int blas_root = int(b_insts[ib].x + 0.5);
        vec3 lmin = b_nodes[blas_root * 2].xyz;
        vec3 lmax = b_nodes[blas_root * 2 + 1].xyz;
        vec3 lc = 0.5 * (lmin + lmax);
        vec3 le = 0.5 * (lmax - lmin);
        vec4 w0 = b_insts[ib + 4];
        vec4 w1 = b_insts[ib + 5];
        vec4 w2 = b_insts[ib + 6];
        vec3 c0 = w0.xyz, c1 = w1.xyz, c2 = w2.xyz;
        vec3 tr = vec3(w0.w, w1.w, w2.w);
        vec3 wc = vec3(dot(lc, c0), dot(lc, c1), dot(lc, c2)) + tr;
        vec3 we = vec3(dot(le, abs(c0)), dot(le, abs(c1)), dot(le, abs(c2)));
        bmin = min(bmin, wc - we);
        bmax = max(bmax, wc + we);
    }
    b_nodes[nid * 2].xyz = bmin - vec3(1e-4);
    b_nodes[nid * 2 + 1].xyz = bmax + vec3(1e-4);
}
"""


def _compile_cs(src: str) -> int:
    sh = int(GL.glCreateShader(GL.GL_COMPUTE_SHADER))
    GL.glShaderSource(sh, src)
    GL.glCompileShader(sh)
    if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(sh)
        GL.glDeleteShader(sh)
        raise RuntimeError(f"Compute shader compile error: {log}")
    prog = int(GL.glCreateProgram())
    GL.glAttachShader(prog, sh)
    GL.glLinkProgram(prog)
    GL.glDeleteShader(sh)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog)
        GL.glDeleteProgram(prog)
        raise RuntimeError(f"Compute program link error: {log}")
    return prog


def _pack_csr(rows: np.ndarray, cols: np.ndarray, weights: np.ndarray, n_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(rows, kind="mergesort")
    r_s = rows[order]
    c_s = np.ascontiguousarray(cols[order], dtype=np.int32)
    w_s = np.ascontiguousarray(weights[order], dtype=np.float32)
    cnts = np.bincount(r_s, minlength=n_rows)
    row_ptr = np.empty(n_rows + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(cnts, out=row_ptr[1:])
    return row_ptr, c_s, w_s


def build_subdiv_step_csr(n_in: int, st: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a cached subdiv topology dict into 1 or 2 CSR passes for GPU evaluation."""
    kind = st["kind"]
    rows_a, cols_a, w_a = [], [], []
    rows_b, cols_b, w_b = [], [], []

    def _add(rl, cl, wl, r, c, w):
        if len(r) == 0:
            return
        rl.append(np.asarray(r, dtype=np.int32))
        cl.append(np.asarray(c, dtype=np.int32))
        wl.append(np.asarray(w, dtype=np.float32))

    if kind == "quad":
        q0, q1, q2, q3 = st["q0"], st["q1"], st["q2"], st["q3"]
        n_f = len(q0)
        f_rows = np.arange(n_in, n_in + n_f, dtype=np.int32)
        for qk in (q0, q1, q2, q3):
            _add(rows_a, cols_a, w_a, f_rows, qk, np.full(n_f, 0.25, dtype=np.float32))
        if st["cc"]:
            inv_e, n_e, e_cnt, bnd = st["inv_edge"], st["n_e"], st["e_cnt"][:, 0], st["bnd"]
            e_base = n_in + n_f
            eu, ev = st["eu"], st["ev"]
            bnd_e = e_base + np.flatnonzero(bnd).astype(np.int32)
            _add(rows_b, cols_b, w_b, bnd_e, eu[bnd], np.full(len(bnd_e), 0.5, dtype=np.float32))
            _add(rows_b, cols_b, w_b, bnd_e, ev[bnd], np.full(len(bnd_e), 0.5, dtype=np.float32))

            ua = np.concatenate([q0, q1, q2, q3])
            ub = np.concatenate([q1, q2, q3, q0])
            f_rep = np.tile(np.arange(n_f, dtype=np.int32), 4)
            man_he = ~bnd[inv_e]
            he_er = e_base + inv_e[man_he]
            ec_inv = 1.0 / np.maximum(e_cnt[inv_e[man_he]], 1.0)
            _add(rows_b, cols_b, w_b, he_er, ua[man_he], 0.25 * ec_inv)
            _add(rows_b, cols_b, w_b, he_er, ub[man_he], 0.25 * ec_inv)
            _add(rows_b, cols_b, w_b, he_er, n_in + f_rep[man_he], 0.5 * ec_inv)

            val, mask = st["val"], st["mask"]
            bnd_deg = np.bincount(eu[bnd], minlength=n_in) + np.bincount(ev[bnd], minlength=n_in)
            is_bnd_v = bnd_deg > 0
            mode = str(st["ib"] or "edgeAndCorner").lower()
            sm_bnd = np.zeros(n_in, dtype=bool) if mode == "none" else (
                (bnd_deg == 2) & ((st["edge_val"] >= 3) if mode == "edgeandcorner" else True)
            )
            pin_v = (is_bnd_v & (~sm_bnd)) | ((~mask) & (~is_bnd_v))
            vi_pin = np.flatnonzero(pin_v).astype(np.int32)
            _add(rows_b, cols_b, w_b, vi_pin, vi_pin, np.ones(len(vi_pin), dtype=np.float32))
            if np.any(sm_bnd):
                sv = np.flatnonzero(sm_bnd).astype(np.int32)
                _add(rows_b, cols_b, w_b, sv, sv, np.full(len(sv), 0.75, dtype=np.float32))
                bu, bv = eu[bnd], ev[bnd]
                mu = sm_bnd[bu]
                _add(rows_b, cols_b, w_b, bu[mu], bv[mu], np.full(int(mu.sum()), 0.125, dtype=np.float32))
                mv = sm_bnd[bv]
                _add(rows_b, cols_b, w_b, bv[mv], bu[mv], np.full(int(mv.sum()), 0.125, dtype=np.float32))
            sm_int = mask & (~is_bnd_v)
            if np.any(sm_int):
                vi = np.flatnonzero(sm_int).astype(np.int32)
                nv = val[vi]
                _add(rows_b, cols_b, w_b, vi, vi, (nv - 2.0) / nv)
                c_verts = st["flat_q"]
                f_flat_q = np.repeat(np.arange(n_f, dtype=np.int32), 4)
                cm = sm_int[c_verts]
                cv = c_verts[cm]
                cf = f_flat_q[cm]
                inv_n2 = 1.0 / (val[cv] ** 2)
                _add(rows_b, cols_b, w_b, cv, n_in + cf, inv_n2)
                # Edge neighbors from unique edges
                eu_m = sm_int[eu]
                _add(rows_b, cols_b, w_b, eu[eu_m], ev[eu_m], 1.0 / (val[eu[eu_m]] ** 2))
                ev_m = sm_int[ev]
                _add(rows_b, cols_b, w_b, ev[ev_m], eu[ev_m], 1.0 / (val[ev[ev_m]] ** 2))
            n_out = n_in + n_f + n_e
        else:
            vi = np.arange(n_in, dtype=np.int32)
            _add(rows_b, cols_b, w_b, vi, vi, np.ones(n_in, dtype=np.float32))
            fo = st["first_occ"]
            ua = np.concatenate([q0, q1, q2, q3])[fo]
            ub = np.concatenate([q1, q2, q3, q0])[fo]
            er = n_in + n_f + np.arange(len(fo), dtype=np.int32)
            _add(rows_b, cols_b, w_b, er, ua, np.full(len(er), 0.5, dtype=np.float32))
            _add(rows_b, cols_b, w_b, er, ub, np.full(len(er), 0.5, dtype=np.float32))
            n_out = n_in + n_f + len(fo)

    elif kind == "poly_cc":
        idx_np, f_ids, n_f, inv_cnt = st["indices_np"], st["face_ids"], st["n_f"], st["inv_cnt"][:, 0]
        inv_e, n_e, e_cnt = st["inv_edge"], st["n_e"], st["e_cnt"]
        eu, ev, int_mask, bnd = st["eu"], st["ev"], st["int_mask"], st["bnd"]
        e_base = n_in + n_f
        _add(rows_a, cols_a, w_a, n_in + f_ids, idx_np, inv_cnt[f_ids])

        nm_e = st["non_man_e"]
        if np.any(nm_e):
            fo = st["first_occ"][nm_e]
            er = e_base + np.flatnonzero(nm_e).astype(np.int32)
            _add(rows_b, cols_b, w_b, er, st["u_a"][fo], np.full(len(er), 0.5, dtype=np.float32))
            _add(rows_b, cols_b, w_b, er, st["u_b"][fo], np.full(len(er), 0.5, dtype=np.float32))
        man_he = ~nm_e[inv_e]
        he_er = e_base + inv_e[man_he]
        ec_inv = 1.0 / np.maximum(e_cnt[inv_e[man_he]], 1.0)
        _add(rows_b, cols_b, w_b, he_er, st["u_a"][man_he], 0.25 * ec_inv)
        _add(rows_b, cols_b, w_b, he_er, st["u_b"][man_he], 0.25 * ec_inv)
        _add(rows_b, cols_b, w_b, he_er, n_in + f_ids[man_he], 0.5 * ec_inv)

        bnd_deg = np.bincount(eu[bnd], minlength=n_in) + np.bincount(ev[bnd], minlength=n_in)
        is_bnd_v = bnd_deg > 0
        mode = str(st["ib"] or "edgeAndCorner").lower()
        sm_bnd = np.zeros(n_in, dtype=bool) if mode == "none" else (
            (bnd_deg == 2) & ((st["edge_val"] >= 3) if mode == "edgeandcorner" else True)
        )
        sm_int = int_mask & (~is_bnd_v)
        pin_v = ~(sm_bnd | sm_int)
        vi_pin = np.flatnonzero(pin_v).astype(np.int32)
        _add(rows_b, cols_b, w_b, vi_pin, vi_pin, np.ones(len(vi_pin), dtype=np.float32))
        if np.any(sm_bnd):
            sv = np.flatnonzero(sm_bnd).astype(np.int32)
            _add(rows_b, cols_b, w_b, sv, sv, np.full(len(sv), 0.75, dtype=np.float32))
            bu, bv = eu[bnd], ev[bnd]
            mu = sm_bnd[bu]
            _add(rows_b, cols_b, w_b, bu[mu], bv[mu], np.full(int(mu.sum()), 0.125, dtype=np.float32))
            mv = sm_bnd[bv]
            _add(rows_b, cols_b, w_b, bv[mv], bu[mv], np.full(int(mv.sum()), 0.125, dtype=np.float32))
        if np.any(sm_int):
            eval_f = st["edge_val"].astype(np.float32)
            vi = np.flatnonzero(sm_int).astype(np.int32)
            nv = eval_f[vi]
            _add(rows_b, cols_b, w_b, vi, vi, (nv - 2.0) / nv)
            cm = sm_int[idx_np]
            cv = idx_np[cm]
            cf = f_ids[cm]
            _add(rows_b, cols_b, w_b, cv, n_in + cf, 1.0 / (eval_f[cv] ** 2))
            eu_m = sm_int[eu]
            _add(rows_b, cols_b, w_b, eu[eu_m], ev[eu_m], 1.0 / (eval_f[eu[eu_m]] ** 2))
            ev_m = sm_int[ev]
            _add(rows_b, cols_b, w_b, ev[ev_m], eu[ev_m], 1.0 / (eval_f[ev[ev_m]] ** 2))
        n_out = n_in + n_f + n_e

    else:  # "tri"
        u_a, u_b = st["u_a"], st["u_b"]
        n_f = len(u_a) // 3
        if st["smooth"]:
            inv_e, n_e, e_cnt, eu, ev = st["inv_edge"], st["n_e"], st["e_cnt"], st["eu"], st["ev"]
            e_base = n_in
            is_int_e = (e_cnt > 1.5) & (e_cnt < 2.5)
            man_he = is_int_e[inv_e]
            he_er = e_base + inv_e[man_he]
            ec_inv = 0.375 / np.maximum(e_cnt[inv_e[man_he]], 1.0)
            _add(rows_b, cols_b, w_b, he_er, u_a[man_he], ec_inv)
            _add(rows_b, cols_b, w_b, he_er, u_b[man_he], ec_inv)
            _add(rows_b, cols_b, w_b, he_er, st["opp_c"][man_he], np.full(int(man_he.sum()), 0.125, dtype=np.float32))
            bnd_he = ~man_he
            if np.any(bnd_he):
                b_er = e_base + inv_e[bnd_he]
                b_w = 0.5 / np.maximum(e_cnt[inv_e[bnd_he]], 1.0)
                _add(rows_b, cols_b, w_b, b_er, u_a[bnd_he], b_w)
                _add(rows_b, cols_b, w_b, b_er, u_b[bnd_he], b_w)

            is_bnd = st["is_bnd"]
            bu, bv = eu[is_bnd], ev[is_bnd]
            bnd_deg = np.bincount(bu, minlength=n_in) + np.bincount(bv, minlength=n_in)
            is_bnd_v = bnd_deg > 0
            mode = str(st["ib"] or "edgeAndCorner").lower()
            sm_bnd = np.zeros(n_in, dtype=bool) if mode == "none" else (
                (bnd_deg == 2) & ((st["val"] >= 3) if mode == "edgeandcorner" else True)
            )
            sm_int = st["mask"] & (~is_bnd_v)
            pin_v = ~(sm_bnd | sm_int)
            vi_pin = np.flatnonzero(pin_v).astype(np.int32)
            _add(rows_b, cols_b, w_b, vi_pin, vi_pin, np.ones(len(vi_pin), dtype=np.float32))
            if np.any(sm_bnd):
                sv = np.flatnonzero(sm_bnd).astype(np.int32)
                _add(rows_b, cols_b, w_b, sv, sv, np.full(len(sv), 0.75, dtype=np.float32))
                mu = sm_bnd[bu]
                _add(rows_b, cols_b, w_b, bu[mu], bv[mu], np.full(int(mu.sum()), 0.125, dtype=np.float32))
                mv = sm_bnd[bv]
                _add(rows_b, cols_b, w_b, bv[mv], bu[mv], np.full(int(mv.sum()), 0.125, dtype=np.float32))
            if np.any(sm_int):
                val_f = st["val"].astype(np.float32)
                beta_v = np.where(val_f == 3.0, 3.0 / 16.0, 3.0 / np.maximum(8.0 * val_f, 1.0))
                vi = np.flatnonzero(sm_int).astype(np.int32)
                _add(rows_b, cols_b, w_b, vi, vi, 1.0 - val_f[vi] * beta_v[vi])
                eu_m = sm_int[eu]
                _add(rows_b, cols_b, w_b, eu[eu_m], ev[eu_m], beta_v[eu[eu_m]])
                ev_m = sm_int[ev]
                _add(rows_b, cols_b, w_b, ev[ev_m], eu[ev_m], beta_v[ev[ev_m]])
            n_out = n_in + n_e
        else:
            vi = np.arange(n_in, dtype=np.int32)
            _add(rows_b, cols_b, w_b, vi, vi, np.ones(n_in, dtype=np.float32))
            fo = st["first_occ"]
            er = n_in + np.arange(len(fo), dtype=np.int32)
            _add(rows_b, cols_b, w_b, er, u_a[fo], np.full(len(er), 0.5, dtype=np.float32))
            _add(rows_b, cols_b, w_b, er, u_b[fo], np.full(len(er), 0.5, dtype=np.float32))
            n_out = n_in + len(fo)
        n_f = 0

    pass_a = None
    if rows_a:
        ra = np.concatenate(rows_a); ca = np.concatenate(cols_a); wa = np.concatenate(w_a)
        pass_a = (n_in, n_f, *_pack_csr(ra, ca, wa, n_in + n_f))
    rb = np.concatenate(rows_b); cb = np.concatenate(cols_b); wb = np.concatenate(w_b)
    pass_b_csr = _pack_csr(rb, cb, wb, n_out)
    return {"n_in": n_in, "n_out": n_out, "n_f": n_f, "pass_a": pass_a, "pass_b": pass_b_csr}


class GLMeshDeformer:
    """Shared GL 4.3 Compute manager for fast GPU subdivision + normal/position buffer synthesis."""

    def __init__(self):
        self._prog_csr: int = 0
        self._prog_tri_fn: int = 0
        self._prog_vnorm: int = 0
        self._prog_gather: int = 0
        self._prog_ortho_tan: int = 0
        self._compiled: Optional[bool] = None
        self._locs: Dict[str, int] = {}
        self._mesh_gpu_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._prog_bvh_copy: int = 0
        self._prog_bvh_leaves: int = 0
        self._prog_bvh_level: int = 0
        self._prog_tlas_leaves: int = 0
        self._refit_compiled: Optional[bool] = None
        self._refit_locs: Dict[str, int] = {}

    @staticmethod
    def _has_gl_context() -> bool:
        try:
            ver = GL.glGetString(GL.GL_VERSION)
            return bool(ver) and hasattr(GL, "glDispatchCompute")
        except Exception:
            return False

    def ensure_compiled(self) -> bool:
        if self._compiled is not None:
            return self._compiled
        if not self._has_gl_context():
            return False
        try:
            self._prog_csr = _compile_cs(_CSR_SUBDIV_CS)
            self._prog_tri_fn = _compile_cs(_TRI_POS_NORM_CS)
            self._prog_vnorm = _compile_cs(_VERT_NORM_CS)
            self._prog_gather = _compile_cs(_GATHER_VEC3_CS)
            self._prog_ortho_tan = _compile_cs(_ORTHO_TAN_CS)
            self._locs = {
                "csr_rs": int(GL.glGetUniformLocation(self._prog_csr, "u_row_start")),
                "csr_rc": int(GL.glGetUniformLocation(self._prog_csr, "u_row_count")),
                "csr_ni": int(GL.glGetUniformLocation(self._prog_csr, "u_n_in")),
                "tri_n": int(GL.glGetUniformLocation(self._prog_tri_fn, "u_n_tris")),
                "tri_flip": int(GL.glGetUniformLocation(self._prog_tri_fn, "u_flip")),
                "vn_n": int(GL.glGetUniformLocation(self._prog_vnorm, "u_n_pts")),
                "g_cnt": int(GL.glGetUniformLocation(self._prog_gather, "u_count")),
                "tan_cnt": int(GL.glGetUniformLocation(self._prog_ortho_tan, "u_count")),
            }
            self._compiled = True
        except Exception as e:
            print(f"[GLMeshDeformer Fallback]: {e}")
            self._compiled = False
        return bool(self._compiled)

    def ensure_refit_compiled(self) -> bool:
        if self._refit_compiled is not None:
            return self._refit_compiled
        if not self._has_gl_context():
            return False
        try:
            self._prog_bvh_copy = _compile_cs(_BVH_COPY_VERTS_CS)
            self._prog_bvh_leaves = _compile_cs(_BVH_REFIT_LEAVES_CS)
            self._prog_bvh_level = _compile_cs(_BVH_REFIT_LEVEL_CS)
            self._prog_tlas_leaves = _compile_cs(_TLAS_REFIT_LEAVES_CS)
            self._refit_locs = {
                "cp_tris": int(GL.glGetUniformLocation(self._prog_bvh_copy, "u_num_tris")),
                "cp_off": int(GL.glGetUniformLocation(self._prog_bvh_copy, "u_tri_off")),
                "lf_cnt": int(GL.glGetUniformLocation(self._prog_bvh_leaves, "u_num_leaves")),
                "lv_cnt": int(GL.glGetUniformLocation(self._prog_bvh_level, "u_num_nodes")),
                "tl_cnt": int(GL.glGetUniformLocation(self._prog_tlas_leaves, "u_num_leaves")),
            }
            self._refit_compiled = True
        except Exception as e:
            print(f"[GLMeshDeformer Refit Fallback]: {e}")
            self._refit_compiled = False
        return bool(self._refit_compiled)

    def refit_blas_from_vbo(
        self,
        vbo_pos: int,
        vbo_norm: int,
        ssbo_tri_order: int,
        tri_off: int,
        num_tris: int,
        ssbo_leaf_nodes: int,
        num_leaves: int,
        rev_level_ssbos: List[Tuple[int, int]],
        bvh_buf: int,
        v4_buf: int,
        n4_buf: int,
    ) -> bool:
        """Copies deformed VBO positions/normals into BLAS buffers and refits BLAS bottom-up on GPU."""
        if not self.ensure_refit_compiled():
            return False
        if num_tris <= 0 or num_leaves <= 0 or not bvh_buf or not v4_buf or not n4_buf:
            return False
        locs = self._refit_locs

        # 1. Copy deformed positions & smooth normals into ordered BLAS triangles (preserving .w UVs)
        GL.glUseProgram(self._prog_bvh_copy)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(vbo_pos))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, int(vbo_norm))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, int(ssbo_tri_order))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, int(v4_buf))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, int(n4_buf))
        GL.glUniform1i(locs["cp_tris"], int(num_tris))
        GL.glUniform1i(locs["cp_off"], int(tri_off))
        GL.glDispatchCompute((int(num_tris) + 127) >> 7, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        # 2. Refit all BLAS leaf AABBs
        GL.glUseProgram(self._prog_bvh_leaves)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(v4_buf))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, int(ssbo_leaf_nodes))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, int(bvh_buf))
        GL.glUniform1i(locs["lf_cnt"], int(num_leaves))
        GL.glDispatchCompute((int(num_leaves) + 127) >> 7, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        # 3. Bottom-up internal node AABB refit level-by-level
        if rev_level_ssbos:
            GL.glUseProgram(self._prog_bvh_level)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, int(bvh_buf))
            loc_lv = locs["lv_cnt"]
            for lv_buf, lv_cnt in rev_level_ssbos:
                if lv_cnt <= 0:
                    continue
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(lv_buf))
                GL.glUniform1i(loc_lv, int(lv_cnt))
                GL.glDispatchCompute((int(lv_cnt) + 127) >> 7, 1, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        GL.glUseProgram(0)
        return True

    def refit_tlas(
        self,
        inst_buf: int,
        ssbo_tlas_leaves: int,
        num_tlas_leaves: int,
        tlas_rev_level_ssbos: List[Tuple[int, int]],
        bvh_buf: int,
    ) -> bool:
        """Refits TLAS leaf and internal nodes bottom-up from current BLAS root AABBs and TLASInstance transforms."""
        if not self.ensure_refit_compiled():
            return False
        if not inst_buf or not bvh_buf or num_tlas_leaves <= 0:
            return False
        locs = self._refit_locs

        GL.glUseProgram(self._prog_tlas_leaves)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(inst_buf))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, int(ssbo_tlas_leaves))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, int(bvh_buf))
        GL.glUniform1i(locs["tl_cnt"], int(num_tlas_leaves))
        GL.glDispatchCompute((int(num_tlas_leaves) + 127) >> 7, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        if tlas_rev_level_ssbos:
            GL.glUseProgram(self._prog_bvh_level)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, int(bvh_buf))
            loc_lv = locs["lv_cnt"]
            for lv_buf, lv_cnt in tlas_rev_level_ssbos:
                if lv_cnt <= 0:
                    continue
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(lv_buf))
                GL.glUniform1i(loc_lv, int(lv_cnt))
                GL.glDispatchCompute((int(lv_cnt) + 127) >> 7, 1, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        GL.glUseProgram(0)
        return True

    @staticmethod
    def _upload_ssbo(arr: np.ndarray, usage: int = GL.GL_STATIC_DRAW) -> int:
        buf = int(GL.glGenBuffers(1))
        arr_c = np.ascontiguousarray(arr)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buf)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr_c.nbytes, arr_c, usage)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        return buf

    @staticmethod
    def _free_entry_gl(entry: Dict[str, Any]) -> None:
        bufs = [
            entry.get("ssbo_pts_a", 0),
            entry.get("ssbo_pts_b", 0),
            entry.get("ssbo_tri_idx", 0),
            entry.get("ssbo_wire_idx", 0),
            entry.get("ssbo_vtri_ptr", 0),
            entry.get("ssbo_vtri_idx", 0),
            entry.get("ssbo_tri_fn", 0),
            entry.get("ssbo_vnorm", 0),
        ]
        for st in entry.get("csr_steps", ()):
            if st.get("a"):
                bufs.extend(st["a"])
            if st.get("b"):
                bufs.extend(st["b"])
        valid = [int(b) for b in bufs if b]
        if valid:
            try:
                GL.glDeleteBuffers(len(valid), valid)
            except Exception:
                pass

    def _prune_dead_entries(self, ctx_tok: int = 0) -> None:
        for k in list(self._mesh_gpu_cache.keys()):
            ent = self._mesh_gpu_cache[k]
            ref = ent.get("gpu_buf_ref")
            if ref is not None and ref() is None:
                if not ctx_tok or k[0] == ctx_tok:
                    self._free_entry_gl(self._mesh_gpu_cache.pop(k))

    def _get_or_build_entry(self, batch: Any, n_base: int) -> Optional[Dict[str, Any]]:
        gpu_buf = getattr(batch, "gpu_buffers", None)
        if gpu_buf is None or not gpu_buf.uploaded:
            return None
        from usd_composer.renderer.textures import _current_gl_ctx_id
        ctx_tok = _current_gl_ctx_id()
        self._prune_dead_entries(ctx_tok)
        uid = getattr(gpu_buf, "_gl_deform_uid", 0)
        if not uid:
            uid = next(_DEFORM_UID_GEN)
            gpu_buf._gl_deform_uid = uid
        key = (int(ctx_tok), int(uid))
        cached = self._mesh_gpu_cache.get(key)
        if cached is not None and cached["n_base"] == n_base:
            return cached
        if cached is not None:
            self._free_entry_gl(self._mesh_gpu_cache.pop(key))

        topo_steps = getattr(batch, "_deform_topo_steps", None) or ()
        csr_steps = []
        cur_n = n_base
        for st in topo_steps:
            c = build_subdiv_step_csr(cur_n, st)
            step_gl = {"n_in": c["n_in"], "n_out": c["n_out"], "n_f": c["n_f"], "a": None, "b": None}
            if c["pass_a"] is not None:
                _, _, rpa, cia, wa = c["pass_a"]
                step_gl["a"] = (self._upload_ssbo(rpa), self._upload_ssbo(cia), self._upload_ssbo(wa))
            rpb, cib, wb = c["pass_b"]
            step_gl["b"] = (self._upload_ssbo(rpb), self._upload_ssbo(cib), self._upload_ssbo(wb))
            csr_steps.append(step_gl)
            cur_n = c["n_out"]

        tri_idx = np.ascontiguousarray(batch._tri_idx, dtype=np.int32)
        wire_idx = np.ascontiguousarray(batch._wire_idx, dtype=np.int32) if batch._wire_idx is not None else None
        n_pts_sub = max(cur_n, int(tri_idx.max()) + 1 if len(tri_idx) > 0 else 1)
        n_tris = len(tri_idx) // 3

        # Build vertex -> triangle CSR adjacency for fast smooth normals
        t_ids = np.repeat(np.arange(n_tris, dtype=np.int32), 3)
        v_tri_ptr, v_tri_idx, _ = _pack_csr(tri_idx, t_ids, np.ones(len(tri_idx), dtype=np.float32), n_pts_sub)

        ssbo_pts_a = self._upload_ssbo(np.zeros((max(n_base, n_pts_sub), 3), dtype=np.float32), GL.GL_DYNAMIC_DRAW)
        ssbo_pts_b = self._upload_ssbo(np.zeros((n_pts_sub, 3), dtype=np.float32), GL.GL_DYNAMIC_DRAW) if csr_steps else 0
        ssbo_tri_fn = self._upload_ssbo(np.zeros((n_tris, 3), dtype=np.float32), GL.GL_DYNAMIC_DRAW)
        ssbo_vnorm = self._upload_ssbo(np.zeros((n_pts_sub, 3), dtype=np.float32), GL.GL_DYNAMIC_DRAW)

        entry = {
            "gpu_buf_ref": weakref.ref(gpu_buf),
            "n_base": n_base,
            "n_pts_sub": n_pts_sub,
            "n_tris": n_tris,
            "csr_steps": csr_steps,
            "ssbo_pts_a": ssbo_pts_a,
            "ssbo_pts_b": ssbo_pts_b,
            "ssbo_tri_idx": self._upload_ssbo(tri_idx),
            "ssbo_wire_idx": self._upload_ssbo(wire_idx) if wire_idx is not None else 0,
            "wire_count": len(wire_idx) if wire_idx is not None else 0,
            "ssbo_vtri_ptr": self._upload_ssbo(v_tri_ptr),
            "ssbo_vtri_idx": self._upload_ssbo(v_tri_idx),
            "ssbo_tri_fn": ssbo_tri_fn,
            "ssbo_vnorm": ssbo_vnorm,
        }
        self._mesh_gpu_cache[key] = entry
        return entry

    def deform_batch(self, batch: Any, base_pts_np: np.ndarray, need_wire: bool = False) -> bool:
        if not self.ensure_compiled():
            return False
        pts_c = np.ascontiguousarray(base_pts_np, dtype=np.float32)
        entry = self._get_or_build_entry(batch, len(pts_c))
        if entry is None:
            return False
        gpu_buf = batch.gpu_buffers
        if gpu_buf is None or not gpu_buf.vbo_pos or not gpu_buf.vbo_smooth_norm:
            return False

        # 1. Upload base points only (~few KB!)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, entry["ssbo_pts_a"])
        GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, pts_c.nbytes, pts_c)

        src_ssbo = entry["ssbo_pts_a"]
        dst_ssbo = entry["ssbo_pts_b"] or entry["ssbo_pts_a"]
        locs = self._locs

        # 2. Execute 0/1/2 GPU Catmull-Clark / Loop CSR steps
        if entry["csr_steps"]:
            GL.glUseProgram(self._prog_csr)
            loc_rs = locs["csr_rs"]
            loc_rc = locs["csr_rc"]
            loc_ni = locs["csr_ni"]
            for step in entry["csr_steps"]:
                n_in = step["n_in"]
                n_out = step["n_out"]
                n_f = step["n_f"]
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, src_ssbo)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, dst_ssbo)
                GL.glUniform1i(loc_ni, n_in)
                if step["a"] is not None and n_f > 0:
                    rp, ci, wt = step["a"]
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, rp)
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, ci)
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, wt)
                    GL.glUniform1i(loc_rs, n_in)
                    GL.glUniform1i(loc_rc, n_f)
                    GL.glDispatchCompute((n_f + 127) >> 7, 1, 1)
                    GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)
                rp, ci, wt = step["b"]
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, rp)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, ci)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, wt)
                GL.glUniform1i(loc_rs, 0)
                GL.glUniform1i(loc_rc, n_out)
                GL.glDispatchCompute((n_out + 127) >> 7, 1, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)
                src_ssbo, dst_ssbo = dst_ssbo, src_ssbo

        # 3. Snapshot previous frame positions, then gather triangles directly into VBO_POS + VBO_FLAT + TRI_FN
        gpu_buf.snapshot_prev_positions()
        n_tris = entry["n_tris"]
        GL.glUseProgram(self._prog_tri_fn)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, src_ssbo)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["ssbo_tri_idx"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, gpu_buf.vbo_pos)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, gpu_buf.vbo_flat_norm)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, entry["ssbo_tri_fn"])
        GL.glUniform1i(locs["tri_n"], n_tris)
        GL.glUniform1f(locs["tri_flip"], -1.0 if getattr(batch, "_deform_is_lh", False) else 1.0)
        GL.glDispatchCompute((n_tris + 127) >> 7, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        # 4. Accumulate smooth vertex normals -> gather into VBO_SMOOTH_NORM
        n_pts_sub = entry["n_pts_sub"]
        GL.glUseProgram(self._prog_vnorm)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, entry["ssbo_tri_fn"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["ssbo_vtri_ptr"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, entry["ssbo_vtri_idx"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, entry["ssbo_vnorm"])
        GL.glUniform1i(locs["vn_n"], n_pts_sub)
        GL.glDispatchCompute((n_pts_sub + 127) >> 7, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        n_verts = n_tris * 3
        GL.glUseProgram(self._prog_gather)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, entry["ssbo_vnorm"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["ssbo_tri_idx"])
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, gpu_buf.vbo_smooth_norm)
        GL.glUniform1i(locs["g_cnt"], n_verts)
        GL.glDispatchCompute((n_verts + 127) >> 7, 1, 1)

        if getattr(gpu_buf, "vbo_tangent", 0) and self._prog_ortho_tan:
            GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)
            GL.glUseProgram(self._prog_ortho_tan)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, gpu_buf.vbo_smooth_norm)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, gpu_buf.vbo_tangent)
            GL.glUniform1i(locs["tan_cnt"], n_verts)
            GL.glDispatchCompute((n_verts + 127) >> 7, 1, 1)

        if need_wire and entry["ssbo_wire_idx"] and gpu_buf.vbo_wire and entry["wire_count"] == gpu_buf.wire_vertex_count:
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, src_ssbo)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, entry["ssbo_wire_idx"])
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, gpu_buf.vbo_wire)
            GL.glUniform1i(locs["g_cnt"], entry["wire_count"])
            GL.glDispatchCompute((entry["wire_count"] + 127) >> 7, 1, 1)

        GL.glMemoryBarrier(GL.GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL.GL_SHADER_STORAGE_BARRIER_BIT)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        GL.glUseProgram(0)
        batch._gpu_deform_gen = int(getattr(batch, "_gpu_deform_gen", 0)) + 1
        return True

    def clear(self):
        for entry in self._mesh_gpu_cache.values():
            self._free_entry_gl(entry)
        self._mesh_gpu_cache.clear()

    def dispose_gl(self):
        """Idempotently releases all cached SSBOs and compute shader programs."""
        self.clear()
        for attr in (
            "_prog_csr",
            "_prog_tri_fn",
            "_prog_vnorm",
            "_prog_gather",
            "_prog_ortho_tan",
            "_prog_bvh_copy",
            "_prog_bvh_leaves",
            "_prog_bvh_level",
            "_prog_tlas_leaves",
        ):
            prog = int(getattr(self, attr, 0) or 0)
            if prog:
                try:
                    GL.glDeleteProgram(prog)
                except Exception:
                    pass
                setattr(self, attr, 0)
        self._compiled = None
        self._refit_compiled = None
        self._locs.clear()
        self._refit_locs.clear()

    cleanup_gl = dispose_gl
