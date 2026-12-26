"""Dome/environment sky background shader."""

from __future__ import annotations
from typing import Optional
from OpenGL import GL
from usd_composer.renderer.math_culling import GLShaderProgramMixin, _compile_shader_program
from usd_composer.renderer.shaders.common_glsl import (
    GLSL_COLOR_MATRICES,
    GLSL_SAFE_MATH,
    GLSL_DISPLAY_TRANSFORMS,
)


class SkyShader(GLShaderProgramMixin):
    """Renders the LatLong equirectangular environment dome sky with ACES/sRGB display transform."""

    VS_CODE = """
    #version 330 core
    in vec3 in_position;
    uniform mat4 u_view_no_trans;
    uniform mat4 u_proj;
    out vec3 v_ray_dir;

    void main() {
        v_ray_dir = in_position;
        vec4 pos = u_proj * u_view_no_trans * vec4(in_position, 1.0);
        gl_Position = pos.xyww;
    }
    """

    FS_CODE = (
        """
    #version 330 core
    in vec3 v_ray_dir;
    out vec4 frag_color;
    uniform sampler2D u_sky_map;
    uniform vec3 u_sky_color;
    uniform float u_sky_intensity;
    uniform mat3 u_sky_rot_mat;
    uniform int u_has_sky_map;
    uniform int u_dome_format;     // 0 = latlong, 1 = mirroredBall, 2 = angular
    uniform int u_dome_colorspace; // 0 = sRGB Encoded, 1 = Linear Rec.709, 2 = ACEScg, 3 = ACES2065-1
    uniform int u_color_mode; // 0 = ACES, 1 = sRGB, 2 = Raw
    uniform int u_display_mode; // 0 = sRGB, 1 = Display P3, 2 = Rec.1886 Rec.709, 3 = Raw
    uniform int u_view_mode;    // 0 = ACES 2.0 SDR, 1 = Un-tone-mapped, 2 = Raw
    uniform int u_ocio_enabled; // 1 = enabled, 0 = disabled
    uniform sampler3D u_ocio_lut3d;
    uniform int u_has_ocio_lut;
    uniform float u_exposure;
"""
        + GLSL_COLOR_MATRICES
        + GLSL_SAFE_MATH
        + GLSL_DISPLAY_TRANSFORMS
        + """
    void main() {
        vec3 dir = safe_normalize(v_ray_dir, vec3(0.0, 0.0, 1.0));
        vec3 r_dir = safe_normalize(u_sky_rot_mat * dir, dir);

        vec3 col = u_sky_color * u_sky_intensity;
        if (u_has_sky_map == 1) {
            vec2 uv = dome_dir_to_uv(r_dir, u_dome_format);
            vec4 tex = texture(u_sky_map, uv);
            col *= convert_dome_color(tex.rgb);
        }

        col *= exp2(u_exposure);
        col = apply_viewport_display_transform(col);
        frag_color = vec4(col, 1.0);
    }
    """
    )

    def __init__(self):
        self.program: Optional[int] = None
        self.is_valid: bool = False
        self.attrib_pos = -1
        self.loc_view_no_trans = -1
        self.loc_proj = -1
        self.loc_sky_map = -1
        self.loc_sky_color = -1
        self.loc_sky_intensity = -1
        self.loc_sky_rot_mat = -1
        self.loc_has_sky_map = -1
        self.loc_dome_format = -1
        self.loc_dome_colorspace = -1
        self.loc_color_mode = -1
        self.loc_display_mode = -1
        self.loc_view_mode = -1
        self.loc_ocio_enabled = -1
        self.loc_ocio_lut3d = -1
        self.loc_has_ocio_lut = -1
        self.loc_exposure = -1

    def init_gl(self):
        if self.program is not None:
            return
        prog = _compile_shader_program(
            self.VS_CODE,
            self.FS_CODE,
            {0: "in_position"},
            "SkyShader",
        )
        if prog is None:
            self.is_valid = False
            return
        self.program = prog
        self.is_valid = True
        self.attrib_pos = GL.glGetAttribLocation(prog, "in_position")
        self.loc_view_no_trans = GL.glGetUniformLocation(prog, "u_view_no_trans")
        self.loc_proj = GL.glGetUniformLocation(prog, "u_proj")
        self.loc_sky_map = GL.glGetUniformLocation(prog, "u_sky_map")
        self.loc_sky_color = GL.glGetUniformLocation(prog, "u_sky_color")
        self.loc_sky_intensity = GL.glGetUniformLocation(prog, "u_sky_intensity")
        self.loc_sky_rot_mat = GL.glGetUniformLocation(prog, "u_sky_rot_mat")
        self.loc_has_sky_map = GL.glGetUniformLocation(prog, "u_has_sky_map")
        self.loc_dome_format = GL.glGetUniformLocation(prog, "u_dome_format")
        self.loc_dome_colorspace = GL.glGetUniformLocation(prog, "u_dome_colorspace")
        self.loc_color_mode = GL.glGetUniformLocation(prog, "u_color_mode")
        self.loc_display_mode = GL.glGetUniformLocation(prog, "u_display_mode")
        self.loc_view_mode = GL.glGetUniformLocation(prog, "u_view_mode")
        self.loc_ocio_enabled = GL.glGetUniformLocation(prog, "u_ocio_enabled")
        self.loc_ocio_lut3d = GL.glGetUniformLocation(prog, "u_ocio_lut3d")
        self.loc_has_ocio_lut = GL.glGetUniformLocation(prog, "u_has_ocio_lut")
        self.loc_exposure = GL.glGetUniformLocation(prog, "u_exposure")
        GL.glUseProgram(prog)
        GL.glUniform1i(self.loc_sky_map, 0)
        GL.glUseProgram(0)
