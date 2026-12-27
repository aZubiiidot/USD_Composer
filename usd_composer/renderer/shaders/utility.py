"""Utility GLSL shaders: Wireframe, ThickLine, Grid, Gizmo, Shadow depth, Selection Outline, and GPU Picking."""

from __future__ import annotations
from typing import Optional
from OpenGL import GL
from usd_composer.renderer.math_culling import GLShaderProgramMixin, _compile_shader_program
from usd_composer.renderer.shaders.common_glsl import (
    GLSL_COLOR_MATRICES,
    GLSL_MATERIAL_LIGHT_STRUCTS,
    GLSL_SAFE_MATH,
    build_udim_glsl_helpers,
)


class WireShader(GLShaderProgramMixin):
    """Lightweight Core 330+ GLSL shader for VAO-based wireframe and bounding-box rendering."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_color;
    in vec4 in_inst_col0;
    in vec4 in_inst_col1;
    in vec4 in_inst_col2;
    in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform int u_use_instancing;
    uniform int u_use_vertex_color;
    out vec3 v_color;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        v_color = (u_use_vertex_color == 1) ? in_color : vec3(1.0);
        vec4 clip_pos = u_proj * u_view * model_mat * vec4(in_position, 1.0);
        clip_pos.z -= 0.00012 * clip_pos.w;
        gl_Position = clip_pos;
    }
    """

    FS_CODE = """
    #version 330 core
    in vec3 v_color;
    uniform vec3 u_color;
    uniform int u_use_vertex_color;
    out vec4 frag_color;
    void main() {
        vec3 col = (u_use_vertex_color == 1) ? v_color : u_color;
        frag_color = vec4(col, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_color = -1
        self.loc_use_instancing = -1
        self.loc_use_vertex_color = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                1: "in_color",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "WireShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_color = GL.glGetUniformLocation(prog, "u_color")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_vertex_color = GL.glGetUniformLocation(prog, "u_use_vertex_color")
        if self.loc_use_vertex_color != -1:
            GL.glUseProgram(prog)
            GL.glUniform1i(self.loc_use_vertex_color, 0)
            GL.glUseProgram(0)


class ThickLineShader(GLShaderProgramMixin):
    """Core-profile screen-space quad-expanded line shader (replaces glLineWidth > 1.0)."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_color;
    in vec4 in_inst_col0;
    in vec4 in_inst_col1;
    in vec4 in_inst_col2;
    in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform int u_use_instancing;
    uniform int u_use_vertex_color;
    uniform float u_depth_bias;
    out vec3 v_color;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        v_color = (u_use_vertex_color == 1) ? in_color : vec3(1.0);
        vec4 clip_pos = u_proj * u_view * model_mat * vec4(in_position, 1.0);
        clip_pos.z -= u_depth_bias * clip_pos.w;
        gl_Position = clip_pos;
    }
    """

    GS_CODE = """
    #version 330 core
    layout(lines) in;
    layout(triangle_strip, max_vertices = 4) out;

    in vec3 v_color[];
    out vec3 g_color;

    uniform vec2 u_viewport_size;
    uniform float u_line_width;

    void main() {
        vec4 p0 = gl_in[0].gl_Position;
        vec4 p1 = gl_in[1].gl_Position;
        if (p0.w <= 0.0 && p1.w <= 0.0) return;

        vec2 vp = max(u_viewport_size, vec2(1.0));
        vec2 s0 = (p0.xy / max(abs(p0.w), 1e-5)) * 0.5 * vp;
        vec2 s1 = (p1.xy / max(abs(p1.w), 1e-5)) * 0.5 * vp;
        vec2 dir = s1 - s0;
        float len = length(dir);
        vec2 nrm = (len > 1e-4) ? vec2(-dir.y, dir.x) / len : vec2(0.0, 1.0);
        vec2 off_ndc = (nrm * max(u_line_width, 1.0)) / vp;

        g_color = v_color[0];
        gl_Position = vec4(p0.xy + off_ndc * p0.w, p0.z, p0.w);
        EmitVertex();
        gl_Position = vec4(p0.xy - off_ndc * p0.w, p0.z, p0.w);
        EmitVertex();
        g_color = v_color[1];
        gl_Position = vec4(p1.xy + off_ndc * p1.w, p1.z, p1.w);
        EmitVertex();
        gl_Position = vec4(p1.xy - off_ndc * p1.w, p1.z, p1.w);
        EmitVertex();
        EndPrimitive();
    }
    """

    FS_CODE = """
    #version 330 core
    in vec3 g_color;
    uniform vec4 u_color;
    uniform int u_use_vertex_color;
    out vec4 frag_color;
    void main() {
        frag_color = (u_use_vertex_color == 1) ? vec4(g_color, u_color.a) : u_color;
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_use_instancing = -1
        self.loc_use_vertex_color = -1
        self.loc_depth_bias = -1
        self.loc_viewport_size = -1
        self.loc_line_width = -1
        self.loc_color = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                1: "in_color",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "ThickLineShader",
            gs_src=self.GS_CODE,
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_vertex_color = GL.glGetUniformLocation(prog, "u_use_vertex_color")
        self.loc_depth_bias = GL.glGetUniformLocation(prog, "u_depth_bias")
        self.loc_viewport_size = GL.glGetUniformLocation(prog, "u_viewport_size")
        self.loc_line_width = GL.glGetUniformLocation(prog, "u_line_width")
        self.loc_color = GL.glGetUniformLocation(prog, "u_color")
        if self.loc_use_vertex_color != -1:
            GL.glUseProgram(prog)
            GL.glUniform1i(self.loc_use_vertex_color, 0)
            GL.glUseProgram(0)


class GridLineShader(GLShaderProgramMixin):
    """Core 330 shader for 3D grid lines with per-vertex color and analytical horizon fog."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_color;

    uniform mat4 u_view;
    uniform mat4 u_proj;

    out vec3 v_color;
    out float v_view_dist;

    void main() {
        vec4 vp = u_view * vec4(in_position, 1.0);
        v_view_dist = length(vp.xyz);
        v_color = in_color;
        gl_Position = u_proj * vp;
    }
    """

    FS_CODE = """
    #version 330 core
    in vec3 v_color;
    in float v_view_dist;

    uniform int u_use_fog;
    uniform float u_fog_start;
    uniform float u_fog_end;
    uniform vec3 u_fog_color;

    out vec4 frag_color;

    void main() {
        vec3 col = v_color;
        if (u_use_fog == 1) {
            float f = clamp((v_view_dist - u_fog_start) / max(u_fog_end - u_fog_start, 0.001), 0.0, 1.0);
            col = mix(col, u_fog_color, f);
        }
        frag_color = vec4(col, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_use_fog = -1
        self.loc_fog_start = -1
        self.loc_fog_end = -1
        self.loc_fog_color = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_position", 1: "in_color"},
            "GridLineShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_use_fog = GL.glGetUniformLocation(prog, "u_use_fog")
        self.loc_fog_start = GL.glGetUniformLocation(prog, "u_fog_start")
        self.loc_fog_end = GL.glGetUniformLocation(prog, "u_fog_end")
        self.loc_fog_color = GL.glGetUniformLocation(prog, "u_fog_color")


class GridTextShader(GLShaderProgramMixin):
    """Core 330 shader for flat 3D grid labels with alpha and analytical horizon fog."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec2 in_uv;

    uniform mat4 u_view;
    uniform mat4 u_proj;

    out vec2 v_uv;
    out float v_view_dist;

    void main() {
        vec4 vp = u_view * vec4(in_position, 1.0);
        v_view_dist = length(vp.xyz);
        v_uv = in_uv;
        gl_Position = u_proj * vp;
    }
    """

    FS_CODE = """
    #version 330 core
    in vec2 v_uv;
    in float v_view_dist;

    uniform sampler2D u_tex;
    uniform float u_alpha;
    uniform int u_use_fog;
    uniform float u_fog_start;
    uniform float u_fog_end;
    uniform vec3 u_fog_color;

    out vec4 frag_color;

    void main() {
        vec4 texel = texture(u_tex, v_uv);
        float a = texel.a * u_alpha;
        if (a <= 0.005) discard;
        vec3 col = texel.rgb;
        if (u_use_fog == 1) {
            float f = clamp((v_view_dist - u_fog_start) / max(u_fog_end - u_fog_start, 0.001), 0.0, 1.0);
            col = mix(col, u_fog_color, f);
        }
        frag_color = vec4(col, a);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_tex = -1
        self.loc_alpha = -1
        self.loc_use_fog = -1
        self.loc_fog_start = -1
        self.loc_fog_end = -1
        self.loc_fog_color = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_position", 1: "in_uv"},
            "GridTextShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_tex = GL.glGetUniformLocation(prog, "u_tex")
        self.loc_alpha = GL.glGetUniformLocation(prog, "u_alpha")
        self.loc_use_fog = GL.glGetUniformLocation(prog, "u_use_fog")
        self.loc_fog_start = GL.glGetUniformLocation(prog, "u_fog_start")
        self.loc_fog_end = GL.glGetUniformLocation(prog, "u_fog_end")
        self.loc_fog_color = GL.glGetUniformLocation(prog, "u_fog_color")


class GizmoFlatShader(GLShaderProgramMixin):
    """Core 330 shader for flat-colored gizmo handles (triangles/quads)."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    uniform mat4 u_mvp;
    void main() {
        gl_Position = u_mvp * vec4(in_position, 1.0);
    }
    """

    FS_CODE = """
    #version 330 core
    uniform vec4 u_color;
    out vec4 frag_color;
    void main() {
        frag_color = u_color;
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_mvp = -1
        self.loc_color = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(self.VS_CODE, self.FS_CODE, {0: "in_position"}, "GizmoFlatShader")
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_mvp = GL.glGetUniformLocation(prog, "u_mvp")
        self.loc_color = GL.glGetUniformLocation(prog, "u_color")


class ShadowShader(GLShaderProgramMixin):
    """Core 4.5 depth-only shader for 2x2 Shadow Atlas generation (MDI + MaterialSSBO alpha-cutout support)."""

    VS_CODE = """
    #version 450 core
    layout(location = 0) in vec3 in_position;
    layout(location = 2) in vec2 in_uv;
    layout(location = 5) in vec4 in_inst_col0;
    layout(location = 6) in vec4 in_inst_col1;
    layout(location = 7) in vec4 in_inst_col2;
    layout(location = 8) in vec4 in_inst_col3;
    layout(location = 14) in uint in_mat_id;

    uniform mat4 u_model;
    uniform mat4 u_light_vp;
    uniform int u_use_instancing;
    uniform int u_use_vertex_mat_id;

    out vec2 v_uv;
    flat out uint v_mat_id;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        v_uv = in_uv;
        v_mat_id = (u_use_vertex_mat_id == 1) ? in_mat_id : 0u;
        gl_Position = u_light_vp * model_mat * vec4(in_position, 1.0);
    }
    """

    FS_CODE = (
        """
    #version 450 core
    in vec2 v_uv;
    flat in uint v_mat_id;
"""
        + GLSL_COLOR_MATRICES
        + GLSL_SAFE_MATH
        + GLSL_MATERIAL_LIGHT_STRUCTS
        + build_udim_glsl_helpers(2)
        + """
    layout(std430, binding = 0) readonly buffer MaterialSSBO {
        GPUMaterial u_materials[];
    };

    uniform int u_alpha_cutout;
    uniform int u_show_textures;
    uniform int u_use_vertex_mat_id;
    uniform int u_has_opacity_map;
    uniform sampler2D u_opacity_map;
    uniform int u_has_diffuse_map;
    uniform sampler2D u_diffuse_map;
    uniform float u_opacity;
    uniform int u_has_tex_array;
    uniform sampler2DArray u_tex_array;
    uniform int u_has_scalar_array;
    uniform sampler2DArray u_scalar_array;

    float shadow_swizzle_chan(vec4 s, int sw) {
        if (sw == 1) return s.r;
        if (sw == 2) return s.g;
        if (sw == 3) return s.b;
        if (sw == 4) return s.a;
        return s.r;
    }

    void main() {
        if (u_alpha_cutout == 1) {
            if (u_use_vertex_mat_id == 1) {
                GPUMaterial mat = u_materials[v_mat_id];
                int flags = mat.tex1.z;
                bool op_is_scalar = ((flags & 2048) != 0);
                int orm_mask = mat.udim1.z;
                int op_swiz = (orm_mask >> 8) & 7;
                vec2 mat_uv = apply_mdl_uv_xform(v_uv, mat.uv_xform0, mat.uv_xform1);
                vec2 uv_ddx = dFdx(mat_uv);
                vec2 uv_ddy = dFdy(mat_uv);
                float op = clamp(mat.metal_ior_spec_op.w, 0.0, 1.0);
                if (u_show_textures == 1 && (mat.tex1.x >= 0 || mat.udim1.x >= 0)) {
                    if (op_is_scalar && u_has_scalar_array == 1) {
                        op *= shadow_swizzle_chan(sample_udim_tex(u_scalar_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.5), op_swiz);
                    } else if (u_has_tex_array == 1) {
                        op *= shadow_swizzle_chan(sample_udim_tex(u_tex_array, mat.tex1.x, mat.udim1.x, mat_uv, uv_ddx, uv_ddy, -0.5), op_swiz);
                    }
                } else if (u_show_textures == 1 && u_has_tex_array == 1 && (mat.tex0.x >= 0 || mat.udim0.x >= 0)) {
                    op *= sample_udim_tex(u_tex_array, mat.tex0.x, mat.udim0.x, mat_uv, uv_ddx, uv_ddy, -0.5).a;
                }
                if (op < 0.55) {
                    discard;
                }
            } else {
                float op = clamp(u_opacity, 0.0, 1.0);
                if (u_show_textures == 1 && u_has_opacity_map == 1) {
                    op *= texture(u_opacity_map, v_uv).r;
                } else if (u_show_textures == 1 && u_has_diffuse_map == 1) {
                    op *= texture(u_diffuse_map, v_uv).a;
                }
                if (op < 0.55) {
                    discard;
                }
            }
        }
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_light_vp = -1
        self.loc_use_instancing = -1
        self.loc_use_vertex_mat_id = -1
        self.loc_alpha_cutout = -1
        self.loc_show_textures = -1
        self.loc_has_opacity_map = -1
        self.loc_opacity_map = -1
        self.loc_has_diffuse_map = -1
        self.loc_diffuse_map = -1
        self.loc_opacity = -1
        self.loc_has_tex_array = -1
        self.loc_tex_array = -1
        self.loc_has_scalar_array = -1
        self.loc_scalar_array = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                2: "in_uv",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
                14: "in_mat_id",
            },
            "ShadowShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_light_vp = GL.glGetUniformLocation(prog, "u_light_vp")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_vertex_mat_id = GL.glGetUniformLocation(prog, "u_use_vertex_mat_id")
        self.loc_alpha_cutout = GL.glGetUniformLocation(prog, "u_alpha_cutout")
        self.loc_show_textures = GL.glGetUniformLocation(prog, "u_show_textures")
        self.loc_has_opacity_map = GL.glGetUniformLocation(prog, "u_has_opacity_map")
        self.loc_opacity_map = GL.glGetUniformLocation(prog, "u_opacity_map")
        self.loc_has_diffuse_map = GL.glGetUniformLocation(prog, "u_has_diffuse_map")
        self.loc_diffuse_map = GL.glGetUniformLocation(prog, "u_diffuse_map")
        self.loc_opacity = GL.glGetUniformLocation(prog, "u_opacity")
        self.loc_has_tex_array = GL.glGetUniformLocation(prog, "u_has_tex_array")
        self.loc_tex_array = GL.glGetUniformLocation(prog, "u_tex_array")
        self.loc_has_scalar_array = GL.glGetUniformLocation(prog, "u_has_scalar_array")
        self.loc_scalar_array = GL.glGetUniformLocation(prog, "u_scalar_array")
        GL.glUseProgram(prog)
        if self.loc_opacity_map != -1:
            GL.glUniform1i(self.loc_opacity_map, 0)
        if self.loc_diffuse_map != -1:
            GL.glUniform1i(self.loc_diffuse_map, 1)
        if self.loc_tex_array != -1:
            GL.glUniform1i(self.loc_tex_array, 2)
        if self.loc_scalar_array != -1:
            GL.glUniform1i(self.loc_scalar_array, 3)
        if self.loc_use_vertex_mat_id != -1:
            GL.glUniform1i(self.loc_use_vertex_mat_id, 0)
        GL.glUseProgram(0)


class PickingShader(GLShaderProgramMixin):
    """Core 330 GLSL shader for O(1) GPU color-ID picking into an offscreen FBO (with alpha-cutout support)."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_pick_rgb;
    in vec2 in_uv;
    in vec4 in_inst_col0;
    in vec4 in_inst_col1;
    in vec4 in_inst_col2;
    in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform int u_use_instancing;
    uniform int u_use_vertex_id;
    uniform int u_base_id;
    out vec3 v_id_color;
    out vec2 v_uv;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        if (u_use_vertex_id == 1) {
            v_id_color = in_pick_rgb;
        } else {
            int pid = u_base_id + ((u_use_instancing == 1) ? gl_InstanceID : 0);
            float r = mod(float(pid), 256.0) / 255.0;
            float g = mod(floor(float(pid) / 256.0), 256.0) / 255.0;
            float b = mod(floor(float(pid) / 65536.0), 256.0) / 255.0;
            v_id_color = vec3(r, g, b);
        }
        v_uv = in_uv;
        gl_Position = u_proj * u_view * model_mat * vec4(in_position, 1.0);
    }
    """

    FS_CODE = """
    #version 330 core
    in vec3 v_id_color;
    in vec2 v_uv;
    uniform int u_alpha_cutout;
    uniform float u_opacity;
    uniform int u_has_opacity_map;
    uniform sampler2D u_opacity_map;
    uniform int u_has_diffuse_map;
    uniform sampler2D u_diffuse_map;
    out vec4 frag_color;
    void main() {
        if (u_alpha_cutout == 1) {
            float op_mask = clamp(u_opacity, 0.0, 1.0);
            if (u_has_opacity_map == 1) {
                op_mask *= texture(u_opacity_map, v_uv, -0.75).r;
                if (op_mask < 0.55) discard;
            } else if (u_has_diffuse_map == 1) {
                float a = texture(u_diffuse_map, v_uv).a * op_mask;
                if (a < 0.50) discard;
            } else if (op_mask < 0.55) {
                discard;
            }
        }
        frag_color = vec4(v_id_color, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_use_instancing = -1
        self.loc_use_vertex_id = -1
        self.loc_base_id = -1
        self.loc_alpha_cutout = -1
        self.loc_opacity = -1
        self.loc_has_opacity_map = -1
        self.loc_opacity_map = -1
        self.loc_has_diffuse_map = -1
        self.loc_diffuse_map = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                1: "in_pick_rgb",
                2: "in_uv",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "PickingShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_vertex_id = GL.glGetUniformLocation(prog, "u_use_vertex_id")
        self.loc_base_id = GL.glGetUniformLocation(prog, "u_base_id")
        self.loc_alpha_cutout = GL.glGetUniformLocation(prog, "u_alpha_cutout")
        self.loc_opacity = GL.glGetUniformLocation(prog, "u_opacity")
        self.loc_has_opacity_map = GL.glGetUniformLocation(prog, "u_has_opacity_map")
        self.loc_opacity_map = GL.glGetUniformLocation(prog, "u_opacity_map")
        self.loc_has_diffuse_map = GL.glGetUniformLocation(prog, "u_has_diffuse_map")
        self.loc_diffuse_map = GL.glGetUniformLocation(prog, "u_diffuse_map")
        if self.loc_use_vertex_id != -1:
            GL.glUseProgram(prog)
            GL.glUniform1i(self.loc_use_vertex_id, 0)
            GL.glUseProgram(0)


class PickingThickLineShader(GLShaderProgramMixin):
    """Core-profile screen-space quad-expanded line shader for +-3px wire/bbox/light GPU picking."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    in vec3 in_pick_rgb;
    in vec4 in_inst_col0;
    in vec4 in_inst_col1;
    in vec4 in_inst_col2;
    in vec4 in_inst_col3;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_proj;
    uniform int u_use_instancing;
    uniform int u_use_vertex_id;
    uniform int u_base_id;
    out vec3 v_id_color;

    void main() {
        mat4 model_mat = (u_use_instancing == 1)
            ? mat4(in_inst_col0, in_inst_col1, in_inst_col2, in_inst_col3)
            : u_model;
        if (u_use_vertex_id == 1) {
            v_id_color = in_pick_rgb;
        } else {
            int pid = u_base_id + ((u_use_instancing == 1) ? gl_InstanceID : 0);
            float r = mod(float(pid), 256.0) / 255.0;
            float g = mod(floor(float(pid) / 256.0), 256.0) / 255.0;
            float b = mod(floor(float(pid) / 65536.0), 256.0) / 255.0;
            v_id_color = vec3(r, g, b);
        }
        gl_Position = u_proj * u_view * model_mat * vec4(in_position, 1.0);
    }
    """

    GS_CODE = """
    #version 330 core
    layout(lines) in;
    layout(triangle_strip, max_vertices = 4) out;

    in vec3 v_id_color[];
    out vec3 g_id_color;

    uniform vec2 u_viewport_size;
    uniform float u_line_width;

    void main() {
        vec4 p0 = gl_in[0].gl_Position;
        vec4 p1 = gl_in[1].gl_Position;
        if (p0.w <= 0.0 && p1.w <= 0.0) return;

        vec2 vp = max(u_viewport_size, vec2(1.0));
        vec2 s0 = (p0.xy / max(abs(p0.w), 1e-5)) * 0.5 * vp;
        vec2 s1 = (p1.xy / max(abs(p1.w), 1e-5)) * 0.5 * vp;
        vec2 dir = s1 - s0;
        float len = length(dir);
        vec2 nrm = (len > 1e-4) ? vec2(-dir.y, dir.x) / len : vec2(0.0, 1.0);
        vec2 off_ndc = (nrm * max(u_line_width, 1.0)) / vp;

        g_id_color = v_id_color[0];
        gl_Position = vec4(p0.xy + off_ndc * p0.w, p0.z, p0.w);
        EmitVertex();
        gl_Position = vec4(p0.xy - off_ndc * p0.w, p0.z, p0.w);
        EmitVertex();
        g_id_color = v_id_color[1];
        gl_Position = vec4(p1.xy + off_ndc * p1.w, p1.z, p1.w);
        EmitVertex();
        gl_Position = vec4(p1.xy - off_ndc * p1.w, p1.z, p1.w);
        EmitVertex();
        EndPrimitive();
    }
    """

    FS_CODE = """
    #version 330 core
    in vec3 g_id_color;
    out vec4 frag_color;
    void main() {
        frag_color = vec4(g_id_color, 1.0);
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_model = -1
        self.loc_view = -1
        self.loc_proj = -1
        self.loc_use_instancing = -1
        self.loc_use_vertex_id = -1
        self.loc_base_id = -1
        self.loc_viewport_size = -1
        self.loc_line_width = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {
                0: "in_position",
                1: "in_pick_rgb",
                5: "in_inst_col0",
                6: "in_inst_col1",
                7: "in_inst_col2",
                8: "in_inst_col3",
            },
            "PickingThickLineShader",
            gs_src=self.GS_CODE,
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_model = GL.glGetUniformLocation(prog, "u_model")
        self.loc_view = GL.glGetUniformLocation(prog, "u_view")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_use_instancing = GL.glGetUniformLocation(prog, "u_use_instancing")
        self.loc_use_vertex_id = GL.glGetUniformLocation(prog, "u_use_vertex_id")
        self.loc_base_id = GL.glGetUniformLocation(prog, "u_base_id")
        self.loc_viewport_size = GL.glGetUniformLocation(prog, "u_viewport_size")
        self.loc_line_width = GL.glGetUniformLocation(prog, "u_line_width")
        if self.loc_use_vertex_id != -1:
            GL.glUseProgram(prog)
            GL.glUniform1i(self.loc_use_vertex_id, 0)
            GL.glUseProgram(0)


class SelectionOutlineCompositeShader(GLShaderProgramMixin):
    """8-neighborhood + diagonal screen-space silhouette outline composite shader."""

    VS_CODE = """
    #version 330 core
    in vec2 in_pos;
    out vec2 v_uv;
    void main() {
        v_uv = in_pos * 0.5 + 0.5;
        gl_Position = vec4(in_pos, 0.0, 1.0);
    }
    """

    FS_CODE = """
    #version 330 core
    in vec2 v_uv;
    uniform sampler2D u_mask_tex;
    uniform vec2 u_texel_size;
    uniform vec3 u_outline_color;
    uniform float u_outline_width;
    out vec4 frag_color;

    void main() {
        float c = texture(u_mask_tex, v_uv).r;
        if (c > 0.5) {
            discard;
        }
        float w = max(u_outline_width, 1.0);
        float max_n = 0.0;
        // 8-tap outer ring + 8-tap inner ring for smooth antialiased 2px silhouette outline
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                if (dx == 0 && dy == 0) continue;
                float d2 = float(dx * dx + dy * dy);
                if (d2 > 5.0) continue;
                vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * u_texel_size * (w * 0.65), 0.0005, 0.9995);
                float m = texture(u_mask_tex, suv).r;
                if (m > 0.5) {
                    float fall = (d2 <= 2.1) ? 1.0 : 0.65;
                    max_n = max(max_n, fall);
                }
            }
        }
        if (max_n <= 0.01) {
            discard;
        }
        frag_color = vec4(u_outline_color, clamp(max_n * 0.95, 0.0, 1.0));
    }
    """

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.loc_mask_tex = -1
        self.loc_texel_size = -1
        self.loc_outline_color = -1
        self.loc_outline_width = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_pos"},
            "SelectionOutlineCompositeShader",
        )
        if prog is None:
            return
        self.program = prog
        self.is_valid = True
        self.loc_mask_tex = GL.glGetUniformLocation(prog, "u_mask_tex")
        self.loc_texel_size = GL.glGetUniformLocation(prog, "u_texel_size")
        self.loc_outline_color = GL.glGetUniformLocation(prog, "u_outline_color")
        self.loc_outline_width = GL.glGetUniformLocation(prog, "u_outline_width")
