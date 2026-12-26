"""Minifazis 4: Exclusive VRAM Residency, Sticky Buffer Release, Pruning & force_guard Fix Tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest


_CHILD_REPRO_SCRIPT = r"""
import gc
import os
import tempfile
import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.preferences import PreferencesManager
from usd_composer.renderer.rtx_optix_engine import get_cuda_mem_info, estimate_rtx_vram_requirement
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

def _assert_gl_ok(tag: str):
    err = int(GL.glGetError())
    assert err == 0, f"{tag}: GL error {err}"

def _build_synthetic_textured_stage(tex_dir: str, count: int, dim: int, prefix: str = "tex") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/World")
    UsdLux.DomeLight.Define(stage, "/World/Dome").GetIntensityAttr().Set(1.2)

    cols = max(1, int(np.ceil(np.sqrt(count))))
    for i in range(count):
        r = (i * 53) % 255
        g = (i * 97) % 255
        b = (i * 151) % 255
        arr = np.empty((dim, dim, 3), dtype=np.uint8)
        arr[:, :, 0] = r
        arr[:, :, 1] = g
        arr[:, :, 2] = b
        arr[0::8, :, 0] = 255 - r
        tex_path = os.path.join(tex_dir, f"{prefix}_{i:04d}.png")
        Image.fromarray(arr, mode="RGB").save(tex_path)

        x = float(i % cols) * 2.5
        z = float(i // cols) * 2.5
        m_path = f"/World/Mesh_{i:04d}"
        mesh = UsdGeom.Mesh.Define(stage, m_path)
        mesh.GetPointsAttr().Set([
            Gf.Vec3f(x, 0.0, z),
            Gf.Vec3f(x + 1.0, 0.0, z),
            Gf.Vec3f(x + 1.0, 1.0, z),
            Gf.Vec3f(x, 1.0, z),
        ])
        mesh.GetFaceVertexCountsAttr().Set([4])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        uvs = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        uvs.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)])

        mat_path = f"/World/Mat_{i:04d}"
        mat = UsdShade.Material.Define(stage, mat_path)
        pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
        pbr.CreateIdAttr("UsdPreviewSurface")
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        st_rdr = UsdShade.Shader.Define(stage, f"{mat_path}/ST")
        st_rdr.CreateIdAttr("UsdPrimvarReader_float2")
        st_rdr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_rdr.ConnectableAPI(), "result")
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return stage

with tempfile.TemporaryDirectory() as tmpdir:
    prefs = PreferencesManager.get_instance()
    prev_residency = prefs.get("viewport.vram_residency_mode", "exclusive")
    prefs.set("viewport.vram_residency_mode", "exclusive", save_now=False)
    TextureManager.VRAM_RESIDENCY_MODE = "exclusive"

    vp = GLViewportWidget()
    vp.vram_residency_mode = "exclusive"
    vp.resize(320, 240)
    vp.show()
    app.processEvents()

    # Step 1: 300+ unique textures in OpenGL
    stage_300 = _build_synthetic_textured_stage(tmpdir, count=305, dim=64, prefix="s300")
    vp.set_stage(stage_300)
    vp.set_render_engine("OpenGL")
    vp.makeCurrent()
    for _ in range(2):
        vp.paintGL()
    _assert_gl_ok("Step1 OpenGL")
    img_step1 = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    arr_step1 = np.frombuffer(img_step1.constBits(), dtype=np.uint8).reshape(img_step1.height(), img_step1.bytesPerLine())[:, :img_step1.width() * 3].reshape(img_step1.height(), img_step1.width(), 3).astype(np.float32)
    step1_mean = float(arr_step1.mean())
    assert step1_mean > 20.0, f"Step1 OpenGL image unexpectedly dark: {step1_mean:.2f}"
    gl_arr_bytes_1 = TextureManager.get_array_cache_vram_bytes(getattr(vp, "_gl_ctx_token", None))
    assert gl_arr_bytes_1 > 0, f"Expected GL array cache > 0, got {gl_arr_bytes_1}"
    free_gl, total_vram = get_cuda_mem_info()
    vp.doneCurrent()

    # Step 2: Switch OpenGL -> RTX + >=2 frames (OIDN + ReSTIR + BCn)
    vp.set_render_engine("RTX")
    vp.makeCurrent()
    # Assert GL LookDev buffers and texture array cache were released on switch!
    assert getattr(vp.renderer, "_gbuf_fbo", 0) == 0, "Expected _gbuf_fbo == 0 after Exclusive switch to RTX"
    assert getattr(vp.renderer, "_hdr_scene_fbo", 0) == 0, "Expected _hdr_scene_fbo == 0 after Exclusive switch to RTX"
    assert getattr(vp.renderer, "_shadow_fbo", 0) == 0, "Expected _shadow_fbo == 0 after Exclusive switch to RTX"
    gl_arr_after_rtx_switch = TextureManager.get_array_cache_vram_bytes(getattr(vp, "_gl_ctx_token", None))
    assert gl_arr_after_rtx_switch == 0, f"Expected GL array cache == 0 after RTX switch, got {gl_arr_after_rtx_switch}"

    pt = vp.pathtracer
    pt.rtx_enable_restir = True
    pt.rtx_enable_denoiser = True
    pt.rtx_denoiser_mode = "auto"
    pt.rtx_samples_per_frame = 1
    for _ in range(3):
        vp.paintGL()
        app.processEvents()
    _assert_gl_ok("Step2 RTX")
    assert pt._optix_active is True, "Expected OptiX active in RTX mode"
    rtx_usage_2 = pt._optix_engine.get_vram_usage()
    assert rtx_usage_2["total_bytes"] > 0, f"Expected OptiX VRAM > 0, got {rtx_usage_2}"
    assert rtx_usage_2["tiles_bytes"] > 0, f"Expected OptiX tiles_bytes > 0, got {rtx_usage_2}"
    assert rtx_usage_2["protos_bytes"] > 0, f"Expected OptiX protos_bytes > 0, got {rtx_usage_2}"
    assert rtx_usage_2["aov_bytes"] > 0, f"Expected OptiX aov_bytes > 0, got {rtx_usage_2}"
    free_rtx, _ = get_cuda_mem_info()
    vp.doneCurrent()

    # Step 3: Switch back RTX -> OpenGL -> Assert OptiX VRAM == 0 and CUDA VRAM returned + OpenGL renders cleanly
    vp.set_render_engine("OpenGL")
    vp.makeCurrent()
    rtx_usage_3 = pt._optix_engine.get_vram_usage()
    assert rtx_usage_3["total_bytes"] == 0, f"Expected OptiX total_bytes == 0 after switch to OpenGL, got {rtx_usage_3}"
    assert rtx_usage_3["tiles_bytes"] == 0 and rtx_usage_3["protos_bytes"] == 0 and rtx_usage_3["aov_bytes"] == 0 and rtx_usage_3["oidn_bytes"] == 0, f"Expected all OptiX categories == 0, got {rtx_usage_3}"
    free_back_gl, _ = get_cuda_mem_info()
    assert free_back_gl >= free_rtx, f"Expected CUDA free VRAM to recover after RTX release ({free_back_gl} vs {free_rtx})"
    for _ in range(2):
        vp.paintGL()
    _assert_gl_ok("Step3 OpenGL Resume")
    img_step3 = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    arr_step3 = np.frombuffer(img_step3.constBits(), dtype=np.uint8).reshape(img_step3.height(), img_step3.bytesPerLine())[:, :img_step3.width() * 3].reshape(img_step3.height(), img_step3.width(), 3).astype(np.float32)
    step3_mean = float(arr_step3.mean())
    step3_diff = float(np.mean(np.abs(arr_step3 - arr_step1)))
    assert step3_mean > 20.0, f"Step3 RTX->OpenGL resumed image is BLACK/dark (mean={step3_mean:.2f})!"
    assert step3_diff < 5.0, f"Step3 RTX->OpenGL parity drift vs Step1: mean_abs_diff={step3_diff:.2f}"
    vp.doneCurrent()

    # Step 4: Simulate prior guard activation (sticky trap check!) -> Load new 2K asset stage -> RTX
    vp.renderer.rtx_vram_guard_active = True
    vp.renderer.rtx_vram_guard_reason = "stale previous guard"
    stage_2k = _build_synthetic_textured_stage(tmpdir, count=2, dim=2048, prefix="asset2k")
    vp.set_stage(stage_2k)
    vp.set_render_engine("RTX")
    vp.makeCurrent()
    for _ in range(2):
        vp.paintGL()
    _assert_gl_ok("Step4 New 2K Asset RTX")
    assert pt._optix_engine.tex_res_cap > 256, f"Sticky VRAM guard! tex_res_cap={pt._optix_engine.tex_res_cap}"
    assert pt._optix_engine.vram_guard_active is False, f"Expected vram_guard_active == False, got reason={pt._optix_engine.vram_guard_reason}"
    assert vp.renderer.rtx_vram_guard_active is False, "Expected renderer.rtx_vram_guard_active cleared"
    rtx_usage_4 = pt._optix_engine.get_vram_usage()
    # Verify old 305 tiles were pruned and only the 2 new 2K tiles remain
    assert len(pt._optix_engine._native_tile_keys) <= 4, f"Expected <= 4 active keys, got {len(pt._optix_engine._native_tile_keys)}"
    free_2k_rtx, _ = get_cuda_mem_info()
    vp.doneCurrent()

    print(
        f"VRAM_SUMMARY total_gb={total_vram/(1024**3):.2f} "
        f"gl_arr_mb={gl_arr_bytes_1/(1024**2):.1f} "
        f"free_gl_mb={free_gl/(1024**2):.1f} "
        f"free_rtx_mb={free_rtx/(1024**2):.1f} "
        f"rtx_used_mb={rtx_usage_2['total_bytes']/(1024**2):.1f} "
        f"free_back_gl_mb={free_back_gl/(1024**2):.1f} "
        f"rtx_after_release_mb={rtx_usage_3['total_bytes']/(1024**2):.1f} "
        f"free_2k_rtx_mb={free_2k_rtx/(1024**2):.1f} "
        f"tex_res_cap_2k={pt._optix_engine.tex_res_cap}"
    )

    vp.close()
    app.processEvents()
    del vp
    gc.collect()
    prefs.set("viewport.vram_residency_mode", prev_residency, save_now=False)
"""


_CHILD_PRUNE_AND_KEEPBOTH_SCRIPT = r"""
import gc
import os
import tempfile
import numpy as np
from PIL import Image
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom

from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance() or QApplication([])

# 1. Test OptixSceneManager.prune_native_textures + get_vram_usage + release_scene_vram directly
vp = GLViewportWidget()
vp.vram_residency_mode = "keep_both"
vp.resize(160, 120)
vp.show()
app.processEvents()

stage = Usd.Stage.CreateInMemory()
UsdGeom.Cube.Define(stage, "/World/Cube")
vp.set_stage(stage)
vp.set_render_engine("OpenGL")
vp.makeCurrent()
vp.paintGL()
vp.doneCurrent()

# Switch to RTX in keep_both mode -> LookDev FBOs remain allocated
vp.set_render_engine("RTX")
vp.makeCurrent()
assert getattr(vp.renderer, "_gbuf_fbo", 0) != 0, "Expected _gbuf_fbo kept in keep_both mode"
vp.paintGL()

mgr = vp.pathtracer._optix_engine._scene_mgr
arr = np.full((64, 64, 4), 180, dtype=np.uint8)
mgr.upload_native_tile("stale_key_d256", arr, False)
mgr.upload_native_tile("active_key_d1024", arr, False)
u_before = mgr.get_vram_usage()
pruned = mgr.prune_native_textures(["active_key_d1024"])
assert pruned >= 1, f"Expected >= 1 pruned tile, got {pruned}"
assert not mgr.has_native_tile("stale_key_d256"), "Expected stale_key_d256 pruned"
assert mgr.has_native_tile("active_key_d1024"), "Expected active_key_d1024 retained"
u_after = mgr.get_vram_usage()
assert u_after["tiles_bytes"] < u_before["tiles_bytes"], "Expected tiles_bytes to decrease after pruning"

mgr.release_scene_vram()
u_zero = mgr.get_vram_usage()
assert u_zero["total_bytes"] == 0, f"Expected total_bytes == 0 after release_scene_vram, got {u_zero}"
vp.doneCurrent()

# 2. Verify estimate_rtx_vram_requirement does NOT have sticky guard when gl_renderer.rtx_vram_guard_active is True
class _DummyBatch:
    purpose = "render"
    vertices = np.zeros((3, 3), dtype=np.float32)
    diffuse_tex_path = None
    normal_tex_path = None
    roughness_tex_path = None
    metallic_tex_path = None
    opacity_tex_path = None
    emission_tex_path = None
    orm_tex_path = None
    enable_orm_texture = False

class _DummyRenderer:
    batches = [_DummyBatch()]
    active_purposes = {"default", "render"}
    last_dedup_stats = {"unique_orig_tris": 1}
    rtx_vram_guard_active = True
    rtx_force_vram_guard = False
    vram_residency_mode = "exclusive"

est = estimate_rtx_vram_requirement(_DummyRenderer(), force_guard=False)
assert est["guard"] is False, f"Expected guard=False even when renderer.rtx_vram_guard_active=True, got {est}"
assert est["tex_res_cap"] > 256, f"Expected tex_res_cap > 256, got {est}"

vp.close()
app.processEvents()
del vp
gc.collect()
print("PRUNE_AND_KEEPBOTH_OK")
"""


def _clean_env():
    env = os.environ.copy()
    path_parts = [
        p for p in env.get("PATH", "").split(os.pathsep)
        if "houdini" not in p.lower() and "side effects" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join(path_parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    return env


class TestVramResidencyLifecycle(unittest.TestCase):
    def _run_child(self, script: str, timeout: int = 180) -> subprocess.CompletedProcess:
        env = _clean_env()
        with tempfile.TemporaryDirectory() as pdir:
            tmp_prefs = os.path.join(pdir, "preferences.json")
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            live_prefs = os.path.join(repo_root, "preferences", "preferences.json")
            if os.path.isfile(live_prefs):
                shutil.copy2(live_prefs, tmp_prefs)
            env["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self.assertEqual(proc.returncode, 0, f"Child failed (rc={proc.returncode}):\n{combined}")
        self.assertNotIn("nanobind: leaked", combined, f"Nanobind leak detected:\n{combined}")
        return proc

    def test_01_exclusive_residency_sticky_vram_repro_and_no_leaks(self):
        proc = self._run_child(_CHILD_REPRO_SCRIPT, timeout=240)
        self.assertIn("VRAM_SUMMARY", proc.stdout)
        print("\n" + [ln for ln in proc.stdout.splitlines() if "VRAM_SUMMARY" in ln][0])

    def test_02_keep_both_mode_and_prune_native_textures_and_no_sticky_guard(self):
        proc = self._run_child(_CHILD_PRUNE_AND_KEEPBOTH_SCRIPT, timeout=120)
        self.assertIn("PRUNE_AND_KEEPBOTH_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
