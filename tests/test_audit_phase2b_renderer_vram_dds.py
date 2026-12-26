"""Phase 2B regression & verification tests: DDS race/role isolation, RTX set_stage VRAM/GAS cache, GL dispose_gl lifecycle, BVH worker finally, postfx NaN guards, and prim_extractors dedup."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.pathtracer import GPUPathTracer
from usd_composer.renderer.textures import TextureManager


def _clean_env() -> dict:
    env = os.environ.copy()
    parts = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if "houdini" not in p.lower() and "side effects" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join(parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    return env


def _run_gl_child(code: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-s", "-B", "-c", code],
        cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


_RTX_SET_STAGE_CHILD = r"""
import numpy as np
from OpenGL import GL
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

def _build_stage(rot_y: float):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    cube = UsdGeom.Cube.Define(stage, "/World/Box")
    cube.CreateSizeAttr(3.0)
    mat = UsdShade.Material.Define(stage, "/World/Mat")
    sh = UsdShade.Shader.Define(stage, "/World/Mat/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.55, 0.35))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    light.CreateIntensityAttr(6.0)
    UsdGeom.XformCommonAPI(light).SetRotate(Gf.Vec3f(-35.0, float(rot_y), 0.0))
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(0.7)
    return stage

vp = GLViewportWidget()
vp.resize(320, 240)
vp.show()
app.processEvents()

try:
    s1 = _build_stage(15.0)
    vp.set_stage(s1)
    vp.set_render_engine("RTX")
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 8.0
    vp.camera.yaw = 35.0
    vp.camera.pitch = 25.0

    for _ in range(3):
        vp.repaint()
        app.processEvents()

    pt = vp.pathtracer
    optix = pt._optix_engine
    assert optix is not None and optix._initialized, "OptiX engine must be active for RTX test"
    assert pt._uploaded_geom_sig is not None, "Initial _uploaded_geom_sig must be set"

    release_calls = []
    sync_calls = []
    rebuild_calls = []

    orig_release = pt.release_rtx_vram
    def _spy_release(*a, **kw):
        release_calls.append((a, kw))
        return orig_release(*a, **kw)
    pt.release_rtx_vram = _spy_release

    orig_sync = optix.sync_scene
    def _spy_sync(*a, **kw):
        sync_calls.append(1)
        return orig_sync(*a, **kw)
    optix.sync_scene = _spy_sync

    orig_rebuild = pt._rebuild_gpu_scene
    def _spy_rebuild(*a, **kw):
        rebuild_calls.append(1)
        return orig_rebuild(*a, **kw)
    pt._rebuild_gpu_scene = _spy_rebuild

    # Deliver a brand-new cooked stage with identical geometry and different light rotation
    s2 = _build_stage(75.0)
    vp.set_stage(s2)

    assert len(release_calls) == 0, f"set_stage must not call release_rtx_vram on light-only cook: {release_calls}"
    assert pt._scene_dirty is False, "Light-only stage cook must keep _scene_dirty == False"

    for _ in range(3):
        vp.repaint()
        app.processEvents()

    assert len(rebuild_calls) == 0, f"Expected 0 _rebuild_gpu_scene calls on identical-geometry cook, got {len(rebuild_calls)}"
    assert len(sync_calls) == 0, f"Expected 0 OptiX sync_scene calls on identical-geometry cook, got {len(sync_calls)}"
    assert int(GL.glGetError()) == 0, "Unexpected GL error after RTX light commit"

    img = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3]
    assert float(arr.mean()) > 10.0, f"RTX viewport image unexpectedly dark after light commit: {arr.mean():.2f}"

    # Verify set_stage(None) DOES cleanly release RTX VRAM
    vp.set_stage(None)
    assert len(release_calls) == 1, f"Expected release_rtx_vram on set_stage(None), got {len(release_calls)}"
    print("RTX_SET_STAGE_OK")
finally:
    vp.cleanup_gl()
    vp.close()
    app.processEvents()
"""


_FULL_GL_LIFECYCLE_CHILD = r"""
import gc
import tempfile
import os
import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom

from usd_composer.renderer.gl_culler import GLInstanceCuller
from usd_composer.renderer.gl_deformer import GLMeshDeformer
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

with tempfile.TemporaryDirectory() as tmpdir:
    ies_path = os.path.join(tmpdir, "test.ies")
    with open(ies_path, "w", encoding="utf-8") as f:
        f.write(
            "IESNA:LM-63-2002\nTILT=NONE\n"
            "1 1000 1.0 5 1 1 2 0.1 0.1 0.1\n"
            "1.0 1.0 60.0\n"
            "0 30 60 90 180\n"
            "0\n"
            "100 80 60 20 5\n"
        )
    tex_path = os.path.join(tmpdir, "albedo.png")
    Image.fromarray(np.full((64, 64, 3), 160, dtype=np.uint8), mode="RGB").save(tex_path)

    vp = GLViewportWidget()
    vp.resize(240, 180)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/World/Cube")
    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.makeCurrent()
    vp.paintGL()

    # Exercise additional GL objects: picking FBO, gizmo, sky/bbox/ssao quad, IES LUT, culler, deformer, TextureArray sRGB split
    vp.renderer._ensure_picking_fbo(64, 64)
    vp.renderer._ensure_sky_vao()
    vp.renderer._ensure_fullscreen_quad_vao()
    vp.gizmo._ensure_gl_resources()
    vp._ensure_grid_shaders()
    vp.renderer.pbr_shader.init_gl()
    vp.renderer.hdr_composite_shader.init_gl()
    vp.renderer.taa_shader.init_gl()

    ies_tid, _ = TextureManager.get_ies_lut_texture([ies_path])
    assert ies_tid > 0
    assert len(TextureManager._ies_lut_gl_cache) >= 1

    arr_lin = TextureManager.get_texture_array([tex_path], is_srgb=False)
    arr_srgb = TextureManager.get_texture_array([tex_path], is_srgb=True)
    assert arr_lin and arr_srgb and arr_lin != arr_srgb, "is_srgb must distinguish texture array cache keys"

    culler = GLInstanceCuller()
    culler.ensure_compiled()
    deformer = GLMeshDeformer()
    deformer.ensure_compiled()
    deformer.ensure_refit_compiled()

    # Drain any benign init probe error then verify zero errors during teardown
    while int(GL.glGetError()) != 0:
        pass

    culler.dispose_gl()
    culler.dispose_gl()  # idempotent
    deformer.dispose_gl()
    deformer.dispose_gl()  # idempotent

    vp.doneCurrent()
    vp.cleanup_gl()
    vp.cleanup_gl()  # idempotent

    vp.makeCurrent()
    assert vp.renderer._picking_fbo == 0
    assert vp.renderer._picking_color_tex == 0
    assert vp.renderer._picking_depth_rb == 0
    assert vp.renderer._sky_vao == 0
    assert vp.renderer._sky_vbo == 0
    assert vp.renderer._bbox_vao == 0
    assert vp.renderer._bbox_vbo == 0
    assert vp.renderer._ssao_quad_vao == 0
    assert vp.renderer._ssao_quad_vbo == 0
    assert vp.renderer._instance_vbo == 0
    assert vp.renderer.pbr_shader.program is None
    assert vp.renderer.hdr_composite_shader.program is None
    assert vp.renderer.taa_shader.program is None
    assert vp.renderer.sky_shader.program is None
    assert vp.pathtracer.pt_shader.program is None
    assert vp.pathtracer.display_shader.program is None
    assert vp.gizmo._vao == 0 and vp.gizmo._vbo == 0
    assert vp._grid_vao == 0 and vp._grid_text_vao == 0
    assert len(TextureManager._ies_lut_gl_cache) == 0, "TextureManager._ies_lut_gl_cache not cleared!"
    assert int(GL.glGetError()) == 0, "GL error recorded during cleanup_gl()"
    vp.doneCurrent()

    vp.close()
    app.processEvents()
    del vp, culler, deformer
    gc.collect()
    TextureManager.clear()
    assert len(TextureManager._ies_lut_gl_cache) == 0
    print("FULL_GL_LIFECYCLE_OK")
"""


_POSTFX_NAN_CHILD = r"""
import ctypes
import numpy as np
from OpenGL import GL
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from usd_composer.renderer.shaders.postfx import HDRCompositeShader, TAAResolveShader

app = QApplication.instance() or QApplication([])
fmt = QSurfaceFormat()
fmt.setVersion(4, 5)
fmt.setProfile(QSurfaceFormat.CoreProfile)

ctx = QOpenGLContext()
ctx.setFormat(fmt)
assert ctx.create(), "Failed to create GL 4.5 context"
surf = QOffscreenSurface()
surf.setFormat(fmt)
surf.create()
assert ctx.makeCurrent(surf)

w, h = 8, 8

def _make_tex(data_rgba32f: np.ndarray) -> int:
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, data_rgba32f)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return tid

def _make_depth_tex(val: float) -> int:
    arr = np.full((h, w), val, dtype=np.float32)
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R32F, w, h, 0, GL.GL_RED, GL.GL_FLOAT, arr)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return tid

# Fullscreen quad
quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
vao = int(GL.glGenVertexArrays(1))
vbo = int(GL.glGenBuffers(1))
GL.glBindVertexArray(vao)
GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
GL.glEnableVertexAttribArray(0)
GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
GL.glBindVertexArray(0)
GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

out_tex = _make_tex(np.zeros((h, w, 4), dtype=np.float32))
fbo = int(GL.glGenFramebuffers(1))
GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, out_tex, 0)
assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

bad = np.full((h, w, 4), np.nan, dtype=np.float32)
bad[0::2, :, 0] = np.inf
bad[1::2, :, 1] = -np.inf
bad[:, 0::2, 2] = 0.25
bad[:, :, 3] = np.nan

tex_diff = _make_tex(bad)
tex_spec = _make_tex(bad)
tex_alb = _make_tex(bad)
tex_vel = _make_tex(bad)
tex_hist = _make_tex(bad)
tex_depth_geo = _make_depth_tex(0.5)
tex_depth_sky = _make_depth_tex(1.0)

hdr_sh = HDRCompositeShader()
hdr_sh.init_gl()
assert hdr_sh.is_valid
taa_sh = TAAResolveShader()
taa_sh.init_gl()
assert taa_sh.is_valid

GL.glViewport(0, 0, w, h)
GL.glDisable(GL.GL_DEPTH_TEST)

def _read_fbo() -> np.ndarray:
    buf = GL.glReadPixels(0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT)
    return np.frombuffer(buf, dtype=np.float32).reshape(h, w, 4)

# 1. HDRCompositeShader geometry & sky with NaN/Inf inputs
GL.glUseProgram(hdr_sh.program)
for unit, tid, loc in (
    (0, tex_diff, hdr_sh.loc_diff_irrad_tex),
    (1, tex_spec, hdr_sh.loc_spec_em_tex),
    (2, tex_alb, hdr_sh.loc_gbuf_rt0),
):
    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glUniform1i(loc, unit)

for d_tid, label in ((tex_depth_geo, "geom"), (tex_depth_sky, "sky")):
    GL.glActiveTexture(GL.GL_TEXTURE3)
    GL.glBindTexture(GL.GL_TEXTURE_2D, d_tid)
    GL.glUniform1i(hdr_sh.loc_gbuf_depth, 3)
    GL.glBindVertexArray(vao)
    GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
    out = _read_fbo()
    assert np.all(np.isfinite(out)), f"HDRCompositeShader ({label}) leaked NaN/Inf!"
    assert np.all(out >= 0.0), f"HDRCompositeShader ({label}) output negative!"

# 2. TAAResolveShader with u_history_valid=0 and u_history_valid=1 + NaN/Inf everywhere
GL.glUseProgram(taa_sh.program)
for unit, tid, name in (
    (0, tex_diff, "u_curr_tex"),
    (1, tex_hist, "u_hist_tex"),
    (2, tex_vel, "u_vel_tex"),
    (3, tex_depth_geo, "u_depth_tex"),
):
    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glUniform1i(taa_sh.locs[name], unit)
GL.glUniform2f(taa_sh.locs["u_texel_size"], 1.0 / w, 1.0 / h)
GL.glUniform1f(taa_sh.locs["u_sharpness"], 0.5)
GL.glUniform1i(taa_sh.locs["u_frame_idx"], 3)

for hvalid in (0, 1):
    GL.glUniform1i(taa_sh.locs["u_history_valid"], hvalid)
    GL.glBindVertexArray(vao)
    GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
    out = _read_fbo()
    assert np.all(np.isfinite(out)), f"TAAResolveShader (hist={hvalid}) leaked NaN/Inf!"
    assert np.all(out >= 0.0), f"TAAResolveShader (hist={hvalid}) output negative!"

GL.glUseProgram(0)
GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
GL.glBindVertexArray(0)
hdr_sh.dispose_gl()
taa_sh.dispose_gl()
GL.glDeleteFramebuffers(1, [fbo])
GL.glDeleteVertexArrays(1, [vao])
GL.glDeleteBuffers(1, [vbo])
GL.glDeleteTextures([out_tex, tex_diff, tex_spec, tex_alb, tex_vel, tex_hist, tex_depth_geo, tex_depth_sky])
assert int(GL.glGetError()) == 0
ctx.doneCurrent()
print("POSTFX_NAN_GUARD_OK")
"""


class TestPhase2BRendererVramDds(unittest.TestCase):
    def test_1_multithread_dds_race_and_role_collision_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_png = os.path.join(tmpdir, "shared_map.png")
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = 180
            arr[:, :, 1] = 120
            arr[:, :, 2] = 75
            Image.fromarray(arr, mode="RGB").save(src_png)

            def _bake_color(_idx: int):
                return TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_bake_color, range(8)))

            expected_primary = os.path.normpath(os.path.join(tmpdir, "shared_map.dds"))
            for res in results:
                self.assertIsNotNone(res)
                self.assertEqual(os.path.normpath(res), expected_primary)
                self.assertTrue(os.path.isfile(res))
                hdr = _NATIVE.dds_probe_header(res)
                self.assertTrue(hdr.get("valid"))
                self.assertEqual(int(hdr.get("dxgi_format", 0)), 98)  # BC7_UNORM

            # No leftover .tmp files
            leftover_tmp = [f for f in os.listdir(tmpdir) if f.endswith(".tmp")]
            self.assertEqual(leftover_tmp, [], f"Leftover temp files found: {leftover_tmp}")

            # Same source PNG requested with conflicting scalar role (BC4) -> uses .bc4.dds instead of overwriting BC7 foo.dds
            scalar_dds = TextureManager.resolve_or_bake_sidecar_dds(src_png, role="scalar", is_srgb=False)
            self.assertIsNotNone(scalar_dds)
            self.assertEqual(
                os.path.normpath(scalar_dds),
                os.path.normpath(os.path.join(tmpdir, "shared_map.bc4.dds")),
            )
            self.assertEqual(int(_NATIVE.dds_probe_header(scalar_dds).get("dxgi_format", 0)), 80)  # BC4_UNORM
            # Original foo.dds MUST remain untouched BC7 (no overwrite churn!)
            self.assertEqual(int(_NATIVE.dds_probe_header(expected_primary).get("dxgi_format", 0)), 98)
            self.assertEqual(
                os.path.normpath(TextureManager.resolve_or_bake_sidecar_dds(src_png, role="color", is_srgb=False)),
                expected_primary,
            )

    def test_2_rtx_set_stage_identical_geometry_preserves_gas_and_vram(self):
        proc = _run_gl_child(_RTX_SET_STAGE_CHILD)
        self.assertEqual(
            proc.returncode,
            0,
            f"RTX set_stage child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("RTX_SET_STAGE_OK", proc.stdout)

    def test_3_full_gl_cleanup_and_dispose_lifecycle_no_leaks(self):
        proc = _run_gl_child(_FULL_GL_LIFECYCLE_CHILD)
        self.assertEqual(
            proc.returncode,
            0,
            f"Full GL cleanup child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("FULL_GL_LIFECYCLE_OK", proc.stdout)
        stderr = proc.stderr or ""
        self.assertNotIn("OptixInteropSession", stderr, f"OptixInteropSession leaked:\n{stderr}")
        self.assertNotIn("OptixSceneManager", stderr, f"OptixSceneManager leaked:\n{stderr}")

    def test_4_bvh_background_workers_clear_flag_on_exception(self):
        pt = GPUPathTracer()
        try:
            # Dummy batch > 750,000 tris to enter async _worker branch
            dummy_verts = np.empty((2_400_000, 3), dtype=np.float32)
            dummy_batch = SimpleNamespace(
                prim_path="/World/Huge",
                purpose="default",
                vertices=dummy_verts,
                smooth_normals=None,
                normals=None,
                transform_matrix=np.eye(4, dtype=np.float32),
                instance_matrices=None,
                diffuse_color=(0.8, 0.8, 0.8),
                roughness=0.5,
                metallic=0.0,
                opacity=1.0,
                ior=1.5,
                transmission=0.0,
                subsurface=0.0,
                diffuse_tex_path=None,
                normal_tex_path=None,
                roughness_tex_path=None,
                opacity_tex_path=None,
                double_sided=False,
            )
            fake_renderer = SimpleNamespace(
                batches=[dummy_batch],
                active_purposes={"default", "render"},
                _is_batch_locally_muted=lambda _b: False,
                rtx_force_vram_guard=False,
            )
            with mock.patch.object(pt, "_use_optix_active", return_value=False), \
                 mock.patch("usd_composer.renderer.pathtracer.TwoLevelBVHBuilder.build", side_effect=RuntimeError("boom")):
                ready = pt._rebuild_gpu_scene(fake_renderer, allow_async=True)
                self.assertFalse(ready)
                self.assertIsNotNone(pt._bvh_thread)
                pt._bvh_thread.join(timeout=5.0)
                self.assertFalse(pt.is_bvh_building(), "_bvh_building stuck True after full worker exception!")

            # Also verify _split_worker finally guard
            with mock.patch("usd_composer.renderer.pathtracer.FlatBVHBuilder.build_split", side_effect=RuntimeError("split_boom")):
                pt.notify_interactive_transform(
                    fake_renderer,
                    target_path="/World/Huge",
                    world_mat=np.eye(4, dtype=np.float32),
                    prepare_only=False,
                )
                self.assertIsNotNone(pt._bvh_thread)
                pt._bvh_thread.join(timeout=5.0)
                self.assertFalse(pt.is_bvh_building(), "_bvh_building stuck True after split worker exception!")
        finally:
            pt._optix_engine = None

    def test_5_postfx_hdr_composite_and_taa_resolve_nan_inf_sanitization(self):
        proc = _run_gl_child(_POSTFX_NAN_CHILD)
        self.assertEqual(
            proc.returncode,
            0,
            f"PostFX NaN guard child failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("POSTFX_NAN_GUARD_OK", proc.stdout)

    def test_6_prim_extractors_single_apply_subdiv_topo_positions(self):
        pe_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "usd_composer", "renderer", "prim_extractors.py")
        )
        with open(pe_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(
            src.count("def apply_subdiv_topo_positions("),
            1,
            "Duplicate apply_subdiv_topo_positions definition still present in prim_extractors.py",
        )


if __name__ == "__main__":
    unittest.main()
