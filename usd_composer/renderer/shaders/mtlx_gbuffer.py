"""OpenGL 4.5 Core MaterialX ShaderGen G-Buffer shader manager & per-topology cache."""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

from OpenGL import GL

from usd_composer.renderer.math_culling import GLShaderProgramMixin, _compile_shader_program
from usd_composer.renderer.shaders.deferred_gbuffer import DeferredGBufferShader
from usd_composer.renderer.textures import TextureManager, _current_gl_ctx_id

_LOGGER = logging.getLogger(__name__)

_GBUF_ATTRIB_BINDINGS: Dict[int, str] = {
    0: "in_position",
    1: "in_normal",
    2: "in_uv",
    3: "in_tangent",
    4: "in_color",
    5: "in_inst_col0",
    6: "in_inst_col1",
    7: "in_inst_col2",
    8: "in_inst_col3",
    9: "in_prev_pos",
    10: "in_prev_inst_col0",
    11: "in_prev_inst_col1",
    12: "in_prev_inst_col2",
    13: "in_prev_inst_col3",
    14: "in_material_id",
}

_MTLX_GLSL_SCALAR_VEC_TYPES = frozenset({
    "float", "integer", "int", "boolean", "bool",
    "color3", "color4", "vector2", "vector3", "vector4",
})


def _has_active_gl_context() -> bool:
    if os.name == "nt":
        try:
            return bool(int(ctypes.windll.opengl32.wglGetCurrentContext() or 0))
        except Exception:
            return False
    return True


def _parse_mtlx_glsl_value(raw: Any, mx_type: str) -> Any:
    if isinstance(raw, (int, float, bool)) and not isinstance(raw, bool):
        if mx_type in ("integer", "int"):
            return int(raw)
        if mx_type in ("boolean", "bool"):
            return 1 if raw else 0
        return float(raw)
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, (tuple, list)):
        return tuple(float(v) for v in raw)

    s = str(raw if raw is not None else "").strip()
    if mx_type in ("boolean", "bool"):
        return 1 if s.lower() in ("1", "true", "yes", "on") else 0
    if mx_type in ("integer", "int"):
        try:
            return int(float(s or "0"))
        except Exception:
            return 0
    if mx_type == "float":
        try:
            return float(s or "0.0")
        except Exception:
            return 0.0

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if mx_type in ("vector2",):
        vals = [float(p) for p in parts[:2]]
        while len(vals) < 2:
            vals.append(vals[0] if vals else 0.0)
        return (vals[0], vals[1])
    if mx_type in ("color3", "vector3"):
        vals = [float(p) for p in parts[:3]]
        while len(vals) < 3:
            vals.append(vals[0] if len(vals) == 1 else 0.0)
        return (vals[0], vals[1], vals[2])
    if mx_type in ("color4", "vector4"):
        vals = [float(p) for p in parts[:4]]
        while len(vals) < 4:
            vals.append(1.0 if (mx_type == "color4" and len(vals) == 3) else (vals[0] if len(vals) == 1 else 0.0))
        return (vals[0], vals[1], vals[2], vals[3])
    return s


def _upload_glsl_uniform(loc: int, glsl_type: str, val: Any) -> None:
    if loc == -1:
        return
    if glsl_type == "float":
        if isinstance(val, (tuple, list)):
            GL.glUniform1f(loc, float(val[0]))
        else:
            GL.glUniform1f(loc, float(val))
    elif glsl_type in ("int", "bool"):
        if isinstance(val, (tuple, list)):
            GL.glUniform1i(loc, int(val[0]))
        else:
            GL.glUniform1i(loc, int(val))
    elif glsl_type == "vec2":
        GL.glUniform2f(loc, float(val[0]), float(val[1]))
    elif glsl_type == "vec3":
        GL.glUniform3f(loc, float(val[0]), float(val[1]), float(val[2]))
    elif glsl_type == "vec4":
        GL.glUniform4f(loc, float(val[0]), float(val[1]), float(val[2]), float(val[3]))


class MtlxGBufferShader(GLShaderProgramMixin):
    """Compiled GLSL 450 Core MaterialX G-Buffer program keyed by (ctx_token, topology_hash, is_cutout)."""

    def __init__(self, ctx_token: int, topology_hash: str, is_cutout: bool):
        self.ctx_token: int = int(ctx_token)
        self.topology_hash: str = str(topology_hash)
        self.is_cutout: bool = bool(is_cutout)
        self.program: Optional[int] = None
        self.is_valid: bool = False

        # Standard DeferredGBufferShader-compatible uniform locations
        self.loc_model: int = -1
        self.loc_prev_model: int = -1
        self.loc_view: int = -1
        self.loc_prev_view: int = -1
        self.loc_proj: int = -1
        self.loc_proj_unjittered: int = -1
        self.loc_prev_proj_unjittered: int = -1
        self.loc_norm_mat: int = -1
        self.loc_inv_model: int = -1
        self.loc_use_instancing: int = -1
        self.loc_use_prev_instancing: int = -1
        self.loc_use_prev_pos: int = -1
        self.loc_use_vertex_mat_id: int = -1
        self.loc_material_id: int = -1
        self.loc_pick_id: int = -1
        self.loc_eye_pos: int = -1
        self.loc_lighting_mode: int = -1
        self.loc_double_sided: int = -1
        self.loc_alpha_cutoff: int = -1

        # Cached MaterialX uniforms & samplers
        self._mtlx_uniforms: List[Tuple[int, str, str, str, str, Any]] = []
        self._by_path: Dict[str, Tuple[int, str, str, Any]] = {}
        self._by_name: Dict[str, Tuple[int, str, str, Any]] = {}
        self._samplers: List[Tuple[int, int, str, str, str]] = []
        self._samplers_by_path: Dict[str, Tuple[int, int, str, str, str]] = {}
        self._samplers_by_name: Dict[str, Tuple[int, int, str, str, str]] = {}
        self._sampler_bc5_by_unit: Dict[int, int] = {}

    def init_from_codegen(self, codegen_res: Dict[str, Any]) -> bool:
        if self.program is not None:
            return self.is_valid
        frag_src = str(codegen_res.get("fragment_source") or "")
        if not frag_src:
            return False
        if "mx_environment_radiance(" in frag_src and "vec3 mx_environment_radiance(" not in frag_src:
            stub = (
                "vec3 mx_environment_radiance(vec3 N, vec3 V, vec3 X, vec2 alpha, int distribution, FresnelData fd) {\n"
                "    return vec3(0.0);\n"
                "}\n"
            )
            anchor = "void mx_chiang_hair_bsdf("
            if anchor in frag_src:
                frag_src = frag_src.replace(anchor, stub + anchor, 1)
        label = f"MtlxGBuffer[{self.topology_hash[:8]}{'_cut' if self.is_cutout else ''}]"
        prog = _compile_shader_program(
            DeferredGBufferShader.VS_CODE,
            frag_src,
            _GBUF_ATTRIB_BINDINGS,
            label,
        )
        if not prog:
            self.is_valid = False
            return False

        self.program = int(prog)
        self.is_valid = True

        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_prev_model = GL.glGetUniformLocation(prog, "u_prev_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_prev_view = GL.glGetUniformLocation(prog, "u_prev_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_proj_unjittered = GL.glGetUniformLocation(prog, "u_proj_unjittered")
        self.loc_prev_proj_unjittered = GL.glGetUniformLocation(prog, "u_prev_proj_unjittered")
        self.loc_norm_mat = GL.glGetUniformLocation(prog, "u_normal_mat")
        self.loc_inv_model = GL.glGetUniformLocation(prog, "u_inv_model")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_prev_instancing = GL.glGetUniformLocation(prog, "u_use_prev_instancing")
        self.loc_use_prev_pos = GL.glGetUniformLocation(prog, "u_use_prev_pos")
        self.loc_use_vertex_mat_id = GL.glGetUniformLocation(prog, "u_use_vertex_mat_id")
        self.loc_material_id = GL.glGetUniformLocation(prog, "u_material_id")
        self.loc_pick_id = GL.glGetUniformLocation(prog, "u_pick_id")
        self.loc_eye_pos = GL.glGetUniformLocation(prog, "u_eye_pos")
        self.loc_lighting_mode = GL.glGetUniformLocation(prog, "u_lighting_mode")
        self.loc_double_sided = GL.glGetUniformLocation(prog, "u_double_sided")
        self.loc_alpha_cutoff = GL.glGetUniformLocation(prog, "u_alpha_cutoff")

        self._mtlx_uniforms.clear()
        self._by_path.clear()
        self._by_name.clear()
        self._samplers.clear()
        self._samplers_by_path.clear()
        self._samplers_by_name.clear()
        self._sampler_bc5_by_unit.clear()

        GL.glUseProgram(prog)
        if self.loc_alpha_cutoff != -1:
            GL.glUniform1f(self.loc_alpha_cutoff, 0.55 if self.is_cutout else 0.01)

        tex_unit = 0
        for u in (codegen_res.get("uniforms") or ()):
            u_name = str(u.get("name") or "")
            u_path = str(u.get("path") or "")
            mx_type = str(u.get("mx_type") or "")
            glsl_type = str(u.get("glsl_type") or "")
            raw_val = u.get("value", "")
            if not u_name:
                continue
            loc = int(GL.glGetUniformLocation(prog, u_name))
            if loc == -1:
                continue
            if glsl_type == "sampler2D":
                unit = tex_unit
                tex_unit += 1
                GL.glUniform1i(loc, unit)
                bc5_loc = int(GL.glGetUniformLocation(prog, f"u_uc_bc5_{u_name}"))
                self._sampler_bc5_by_unit[unit] = bc5_loc
                if bc5_loc != -1:
                    GL.glUniform1i(bc5_loc, 0)
                sentry = (loc, unit, u_name, u_path, str(raw_val or ""))
                self._samplers.append(sentry)
                if u_path:
                    self._samplers_by_path[u_path] = sentry
                self._samplers_by_name[u_name] = sentry
            elif mx_type in _MTLX_GLSL_SCALAR_VEC_TYPES:
                parsed_def = _parse_mtlx_glsl_value(raw_val, mx_type)
                entry = (loc, u_name, u_path, mx_type, glsl_type, parsed_def)
                self._mtlx_uniforms.append(entry)
                lookup = (loc, mx_type, glsl_type, parsed_def)
                if u_path:
                    self._by_path[u_path] = lookup
                self._by_name[u_name] = lookup

        GL.glUseProgram(0)
        return True

    def build_uniform_ops(self, mat_ir: Any) -> Tuple[List[Tuple[int, str, Any]], List[Tuple[int, str]]]:
        """Resolves a material's live MaterialX parameter values into cached GL uniform & texture ops."""
        ng_name = str(getattr(mat_ir, "mtlx_nodegraph_name", "") or "")
        sh_name = str(getattr(mat_ir, "mtlx_shader_node_name", "") or "")
        param_map = getattr(mat_ir, "mtlx_param_map", None) or {}
        tex_paths = getattr(mat_ir, "mtlx_texture_paths", None) or {}

        # Cache per (id(param_map), shader_program_id) on mat_ir when unchanged; rebuild cheaply on edit
        uniform_ops: List[Tuple[int, str, Any]] = []
        matched_locs: Set[int] = set()
        for ser_key, pinfo in param_map.items():
            mx_type = str(pinfo.get("type") or "")
            if mx_type not in _MTLX_GLSL_SCALAR_VEC_TYPES:
                continue
            p_nm = str(pinfo.get("param") or "")
            n_nm = str(pinfo.get("node_name") or "")
            found = None
            if ng_name:
                found = self._by_path.get(f"{ng_name}/{ser_key}") or self._by_path.get(f"{ng_name}/{n_nm}__{p_nm}")
            if found is None:
                found = (
                    self._by_path.get(f"__uc_gbuf_eval/{n_nm}__{p_nm}")
                    or self._by_path.get(ser_key)
                    or (self._by_path.get(f"{sh_name}/{p_nm}") if sh_name else None)
                    or self._by_name.get(f"{n_nm}_{p_nm}")
                )
            if found is None:
                continue
            loc, _, glsl_type, _ = found
            val = _parse_mtlx_glsl_value(pinfo.get("value", ""), mx_type)
            uniform_ops.append((loc, glsl_type, val))
            matched_locs.add(loc)

        # Ensure any MaterialX-only uniforms not explicitly overridden keep their defaults cleanly
        for loc, _, _, _, glsl_type, def_val in self._mtlx_uniforms:
            if loc not in matched_locs:
                uniform_ops.append((loc, glsl_type, def_val))

        # Sampler bindings
        tex_override_by_node_param: Dict[str, str] = {}
        for tkey, tinfo in tex_paths.items():
            rp = str((tinfo or {}).get("path") or "")
            if rp:
                tex_override_by_node_param[tkey] = rp

        sampler_ops: List[Tuple[int, str]] = []
        for _, unit, u_name, u_path, def_file in self._samplers:
            resolved_path = def_file
            # Match `<ng>/<NodeName>/<param>` -> `<NodeName>.<param>`
            if u_path:
                parts = u_path.split("/")
                if len(parts) >= 2:
                    nk = f"{parts[-2]}.{parts[-1]}"
                    if nk in tex_override_by_node_param:
                        resolved_path = tex_override_by_node_param[nk]
            if not resolved_path and u_name.endswith("_file"):
                nk2 = f"{u_name[:-5]}.file"
                if nk2 in tex_override_by_node_param:
                    resolved_path = tex_override_by_node_param[nk2]
            sampler_ops.append((unit, resolved_path))

        return uniform_ops, sampler_ops

    def apply_uniform_ops(
        self,
        uniform_ops: List[Tuple[int, str, Any]],
        sampler_ops: List[Tuple[int, str]],
        default_white_tex: int = 0,
    ) -> None:
        for loc, glsl_type, val in uniform_ops:
            _upload_glsl_uniform(loc, glsl_type, val)

        if sampler_ops:
            # Resolve all GL texture handles BEFORE binding texture units, because
            # TextureManager.get_texture() resets GL_TEXTURE_2D to 0 on upload.
            resolved_ids = []
            for unit, tex_path in sampler_ops:
                tid = int(TextureManager.get_texture(tex_path) or 0) if tex_path else 0
                is_bc5 = 1 if (tex_path and tid and TextureManager.is_texture_bc5(tex_path)) else 0
                resolved_ids.append((int(unit), tid if tid else int(default_white_tex), is_bc5))
            for unit, bind_id, is_bc5 in resolved_ids:
                bc5_loc = self._sampler_bc5_by_unit.get(unit, -1)
                if bc5_loc != -1:
                    GL.glUniform1i(bc5_loc, is_bc5)
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, bind_id)
            GL.glActiveTexture(GL.GL_TEXTURE0)

    def dispose_gl(self) -> None:
        prog = self.program
        self.program = None
        self.is_valid = False
        if prog and _has_active_gl_context():
            try:
                GL.glDeleteProgram(int(prog))
            except Exception:
                pass


class MtlxGBufferShaderManager:
    """Manages per-(ctx_token, topology_hash, is_cutout) MaterialX GLSL G-Buffer shader programs."""

    def __init__(self):
        self._cache: Dict[Tuple[int, str, bool], MtlxGBufferShader] = {}
        self._failed: Set[Tuple[int, str, bool]] = set()
        self._errors: Dict[Tuple[int, str, bool], str] = {}
        self._codegen_errors: Dict[str, str] = {}
        self._glsl_codegen_cache: Dict[str, Dict[str, Any]] = {}
        self._default_white_tex_by_ctx: Dict[int, int] = {}
        self.compile_count: int = 0
        self.codegen_count: int = 0

    def get_default_white_tex(self, ctx_token: Optional[int] = None) -> int:
        tok = int(_current_gl_ctx_id() if ctx_token is None else ctx_token)
        if not tok:
            return 0
        tid = int(self._default_white_tex_by_ctx.get(tok, 0) or 0)
        if tid:
            try:
                if GL.glIsTexture(tid):
                    return tid
            except Exception:
                pass
        try:
            import numpy as np
            white = np.array([255, 255, 255, 255], dtype=np.uint8)
            tid = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, 1, 1, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, white)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            self._default_white_tex_by_ctx[tok] = tid
            return tid
        except Exception:
            return 0

    def is_failed(self, ctx_token: int, topology_hash: str, is_cutout: bool) -> bool:
        return (int(ctx_token), str(topology_hash), bool(is_cutout)) in self._failed

    def get_error(self, ctx_token: int, topology_hash: str, is_cutout: bool) -> Optional[str]:
        key = (int(ctx_token), str(topology_hash), bool(is_cutout))
        return self._errors.get(key) or self._codegen_errors.get(str(topology_hash))

    def _get_or_generate_glsl(self, topology_hash: str, mtlx_xml: str, material_name: str = "") -> Optional[Dict[str, Any]]:
        cached = self._glsl_codegen_cache.get(topology_hash)
        if cached is not None:
            return cached
        try:
            from usd_composer.renderer import usd_composer_native as _NATIVE
        except ImportError:
            return None
        if not hasattr(_NATIVE, "mtlx_generate_gbuffer_glsl"):
            self._codegen_errors[topology_hash] = "Native mtlx_generate_gbuffer_glsl unavailable"
            return None

        self.codegen_count += 1
        try:
            res = _NATIVE.mtlx_generate_gbuffer_glsl(mtlx_xml, material_name or "")
        except Exception as exc:
            err_s = str(exc)
            self._codegen_errors[topology_hash] = f"mtlx_generate_gbuffer_glsl raised: {err_s}"
            _LOGGER.warning("mtlx_generate_gbuffer_glsl raised for %s: %s", material_name or topology_hash[:8], exc)
            return None

        if not res or not res.get("ok"):
            err_s = str((res or {}).get("error", "unknown error"))
            self._codegen_errors[topology_hash] = f"mtlx_generate_gbuffer_glsl failed: {err_s}"
            _LOGGER.warning(
                "mtlx_generate_gbuffer_glsl failed for %s: %s",
                material_name or topology_hash[:8],
                err_s,
            )
            return None
        self._codegen_errors.pop(topology_hash, None)
        self._glsl_codegen_cache[topology_hash] = res
        return res

    def get_or_compile(
        self,
        ctx_token: int,
        topology_hash: str,
        is_cutout: bool,
        mtlx_xml: str,
        material_name: str = "",
    ) -> Optional[MtlxGBufferShader]:
        if not topology_hash or not mtlx_xml:
            return None
        tok = int(ctx_token)
        key = (tok, str(topology_hash), bool(is_cutout))
        if key in self._failed:
            return None

        existing = self._cache.get(key)
        if existing is not None and existing.is_valid and existing.program:
            try:
                if GL.glIsProgram(int(existing.program)):
                    return existing
            except Exception as exc:
                _LOGGER.debug("glIsProgram check failed for MtlxGBufferShader: %s", exc)
            existing.program = None
            existing.is_valid = False
            self._cache.pop(key, None)

        cg = self._get_or_generate_glsl(topology_hash, mtlx_xml, material_name)
        if cg is None:
            self._failed.add(key)
            self._errors[key] = self._codegen_errors.get(topology_hash, "GLSL codegen failed")
            return None

        sh = MtlxGBufferShader(tok, topology_hash, bool(is_cutout))
        if not sh.init_from_codegen(cg):
            sh.dispose_gl()
            self._failed.add(key)
            self._errors[key] = "GLSL 4.50 GBuffer program compile/link failed"
            return None

        self._errors.pop(key, None)
        self.compile_count += 1
        self._cache[key] = sh
        return sh

    def clear_context(self, ctx_token: Optional[int] = None) -> int:
        tok = int(_current_gl_ctx_id() if ctx_token is None else ctx_token)
        if not tok:
            return 0
        removed = 0
        for k in [k for k in self._cache.keys() if k[0] == tok]:
            sh = self._cache.pop(k, None)
            if sh is not None:
                sh.dispose_gl()
                removed += 1
        for k in [k for k in self._failed if k[0] == tok]:
            self._failed.discard(k)
        wt = int(self._default_white_tex_by_ctx.pop(tok, 0) or 0)
        if wt and _has_active_gl_context():
            try:
                GL.glDeleteTextures([wt])
            except Exception:
                pass
        return removed

    def clear(self) -> None:
        can_del = _has_active_gl_context()
        for sh in self._cache.values():
            if can_del:
                sh.dispose_gl()
            else:
                sh.program = None
                sh.is_valid = False
        self._cache.clear()
        self._failed.clear()
        self._glsl_codegen_cache.clear()
        for wt in self._default_white_tex_by_ctx.values():
            if wt and can_del:
                try:
                    GL.glDeleteTextures([int(wt)])
                except Exception:
                    pass
        self._default_white_tex_by_ctx.clear()
