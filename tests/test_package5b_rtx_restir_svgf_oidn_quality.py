"""Package 5B quantitative verification: ReSTIR DI/GI, CUDA SVGF, OIDN cleanAux/thresholds, and VRAM scale cap."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from usd_composer.renderer.oidn_denoiser import OIDNDenoiser
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement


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
    env["USD_COMPOSER_SUPPRESS_SAVE_PROMPT"] = "1"
    return env


_QUANT_QUALITY_CHILD = r"""
import gc
import os
import tempfile
import time
import numpy as np
from PIL import Image
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

app = QApplication.instance()
if app is None:
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 5)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSamples(0)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication([])


def _read_gl_rgba32f(tex_id: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    w = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_WIDTH))
    h = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_HEIGHT))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _local_spike_metrics(lum: np.ndarray):
    # Compare each interior pixel against 3x3 neighbor max (excluding center)
    h, w = lum.shape
    padded = np.pad(lum, 1, mode="edge")
    nb_vals = []
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            nb_vals.append(padded[dy : dy + h, dx : dx + w])
    nb_stack = np.stack(nb_vals, axis=0)
    nb_max = np.max(nb_stack, axis=0)
    nb_med = np.median(nb_stack, axis=0)
    spike_mask = (lum > np.maximum(nb_max * 4.0, nb_med * 8.0 + 2.0)) & (lum > 10.0)
    spike_ratio = float(np.mean(spike_mask))
    p999 = float(np.percentile(lum, 99.9))
    max_val = float(np.max(lum))
    return spike_ratio, p999, max_val


def _make_uv_quad(stage, path, p0, p1, p2, p3, normal):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([p0, p1, p2, p3])
    m.CreateNormalsAttr([normal] * 4)
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    return m


with tempfile.TemporaryDirectory() as tmpdir:
    # Dark textured checker in [0.04..0.22] range (~sRGB 56..130) to stress 0.03f demod & edge preservation
    dark_tex_path = os.path.join(tmpdir, "dark_stripes.png")
    yy, xx = np.mgrid[0:256, 0:256]
    stripes = ((xx // 16) % 2 == 0)
    tex_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    tex_rgb[stripes] = [56, 62, 72]      # linear ~0.04-0.06
    tex_rgb[~stripes] = [148, 128, 112]  # linear ~0.22-0.30
    Image.fromarray(tex_rgb, mode="RGB").save(dark_tex_path)

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # 1) Uniform matte diffuse ground/wall plane at z = 0 (left side) for monotonic noise reduction measurement
    diff_mesh = _make_uv_quad(
        stage, "/World/DiffuseWall",
        (-2.2, -1.2, 0.0), (-0.05, -1.2, 0.0), (-0.05, 1.2, 0.0), (-2.2, 1.2, 0.0),
        (0.0, 0.0, 1.0),
    )
    m_diff = UsdShade.Material.Define(stage, "/World/MatDiff")
    sh_diff = UsdShade.Shader.Define(stage, "/World/MatDiff/PBR")
    sh_diff.CreateIdAttr("UsdPreviewSurface")
    sh_diff.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.45, 0.48))
    sh_diff.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    sh_diff.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    m_diff.CreateSurfaceOutput().ConnectToSource(sh_diff.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(diff_mesh.GetPrim()).Bind(m_diff)

    # 2) Dark textured metallic wall at z = 0 (right side) for micro-detail + dark-albedo firefly stress
    tex_mesh = _make_uv_quad(
        stage, "/World/DarkMetalTexWall",
        (0.05, -1.2, 0.0), (2.2, -1.2, 0.0), (2.2, 1.2, 0.0), (0.05, 1.2, 0.0),
        (0.0, 0.0, 1.0),
    )
    m_tex = UsdShade.Material.Define(stage, "/World/MatDarkTex")
    sh_tex = UsdShade.Shader.Define(stage, "/World/MatDarkTex/PBR")
    sh_tex.CreateIdAttr("UsdPreviewSurface")
    u_tex = UsdShade.Shader.Define(stage, "/World/MatDarkTex/Tex")
    u_tex.CreateIdAttr("UsdUVTexture")
    u_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(dark_tex_path))
    u_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    st_r = UsdShade.Shader.Define(stage, "/World/MatDarkTex/ST")
    st_r.CreateIdAttr("UsdPrimvarReader_float2")
    st_r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    u_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), "result")
    sh_tex.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(u_tex.ConnectableAPI(), "rgb")
    sh_tex.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    sh_tex.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.65)
    m_tex.CreateSurfaceOutput().ConnectToSource(sh_tex.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(tex_mesh.GetPrim()).Bind(m_tex)

    # 3) Close small high-intensity SphereLight (stress-tests ReSTIR / bounce-0 firefly spikes!) + DomeLight
    pt_lt = UsdLux.SphereLight.Define(stage, "/World/CloseSpot")
    pt_lt.CreateIntensityAttr(35.0)
    pt_lt.CreateRadiusAttr(0.12)
    pt_lt.AddTranslateOp().Set(Gf.Vec3d(0.75, 0.35, 0.65))
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateColorAttr(Gf.Vec3f(0.35, 0.42, 0.55))
    dome.CreateIntensityAttr(0.65)

    vp = GLViewportWidget()
    vp.resize(256, 192)
    vp.show()
    app.processEvents()

    def _stop_pt_timer():
        t = getattr(vp, "_pt_progressive_timer", None)
        if t is not None:
            t.stop()

    try:
        vp.makeCurrent()
        vp.set_stage(stage)
        vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
        vp.camera.distance = 3.2
        vp.camera.yaw = 0.0
        vp.camera.pitch = 0.0
        vp.set_render_engine("RTX")

        pt = vp.pathtracer
        pt.rtx_enable_restir = True
        pt.rtx_enable_denoiser = True
        pt.rtx_denoiser_mode = "svgf"
        pt.rtx_samples_per_frame = 1
        pt.max_samples = 64
        pt.adaptive_sampling = False

        # Warm up first frame
        for _ in range(2):
            vp.makeCurrent()
            vp.paintGL()
            _stop_pt_timer()
            app.processEvents()
        eng = pt._optix_engine
        assert eng is not None and eng._initialized

        # --- A. Interactive Camera Motion Firefly Stress Test (5 camera steps) ---
        pt.set_interactive_hold(True)
        inter_p999_max = 0.0
        inter_spike_max = 0.0
        for step_i in range(5):
            vp.camera.yaw = -6.0 + float(step_i) * 3.0
            vp.camera.pitch = -3.0 + float(step_i) * 1.5
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            _stop_pt_timer()
            svgf_rgba = eng.read_svgf_buffer(int(pt.last_rt_width), int(pt.last_rt_height))
            assert svgf_rgba is not None
            assert np.isfinite(svgf_rgba).all(), f"Non-finite SVGF output during interactive step {step_i}"
            lum = _luma(svgf_rgba[..., :3])
            sp_ratio, p999, mx = _local_spike_metrics(lum)
            inter_p999_max = max(inter_p999_max, p999)
            inter_spike_max = max(inter_spike_max, sp_ratio)
            assert sp_ratio <= 0.005, f"Interactive step {step_i} spike_ratio={sp_ratio:.5f} too high (max={mx:.2f}, p99.9={p999:.2f})"
            assert p999 < 40.0 and mx < 120.0, f"Interactive firefly explosion at step {step_i}: p99.9={p999:.2f}, max={mx:.2f}"
        pt.set_interactive_hold(False)

        # --- B. ReSTIR + SVGF Stationary Convergence (sc = 1 -> 8 -> 32) ---
        vp.camera.yaw = 0.0
        vp.camera.pitch = 0.0
        pt.reset_accumulation()
        stats_by_sc = {}
        for target_sc in (1, 8, 32):
            while pt.sample_count < target_sc:
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                _stop_pt_timer()
            svgf_rgba = eng.read_svgf_buffer(int(pt.last_rt_width), int(pt.last_rt_height))
            assert svgf_rgba is not None and np.isfinite(svgf_rgba).all()
            h_s, w_s, _ = svgf_rgba.shape
            lum_s = _luma(svgf_rgba[..., :3])
            # Left diffuse patch noise std (inside DiffuseWall projection)
            diff_patch = lum_s[int(h_s * 0.35) : int(h_s * 0.65), int(w_s * 0.16) : int(w_s * 0.38)]
            # Right dark textured metallic wall horizontal stripe contrast
            tex_patch = lum_s[int(h_s * 0.35) : int(h_s * 0.65), int(w_s * 0.60) : int(w_s * 0.86)]
            grad_x = float(np.mean(np.abs(np.diff(tex_patch, axis=1))))
            tex_std = float(np.std(tex_patch))
            stats_by_sc[target_sc] = (float(np.std(diff_patch)), grad_x, tex_std)

        std1, grad1, _ = stats_by_sc[1]
        std8, grad8, _ = stats_by_sc[8]
        std32, grad32, tstd32 = stats_by_sc[32]
        assert std32 <= std8 * 1.05 and std32 < std1, f"Diffuse variance failed to improve: sc1={std1:.4f}, sc8={std8:.4f}, sc32={std32:.4f}"
        assert grad32 > 0.015 and tstd32 > 0.02, f"Texture detail over-smoothed at sc=32: grad_x={grad32:.4f}, tex_std={tstd32:.4f}"

        # --- C. OIDN Trigger Rules & Final Detail-Preserving Output ---
        # C1) "oidn" mode must NOT run OIDN on interactive 1-SPP or stationary sample < 4
        pt.rtx_denoiser_mode = "oidn"
        pt.max_samples = 16
        pt.adaptive_sampling = False
        pt.reset_accumulation()
        pt.set_interactive_hold(True)
        vp.makeCurrent()
        vp.paintGL()
        GL.glFinish()
        _stop_pt_timer()
        assert pt._oidn_last_submitted_sample == -1, f"OIDN must not run on interactive frame, got {pt._oidn_last_submitted_sample}"

        pt.set_interactive_hold(False)
        pt.reset_accumulation()
        for expected_sc in (1, 2, 3):
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            _stop_pt_timer()
            assert pt.sample_count == expected_sc
            assert pt._oidn_last_submitted_sample == -1, f"OIDN ran prematurely at sc={expected_sc}: {pt._oidn_last_submitted_sample}"

        vp.makeCurrent()
        vp.paintGL()  # sc == 4 milestone!
        GL.glFinish()
        _stop_pt_timer()
        assert pt.sample_count == 4
        # Wait if async CPU fallback kicked in
        t_wait = time.perf_counter() + 4.0
        while pt.oidn_denoiser.is_busy() and time.perf_counter() < t_wait:
            time.sleep(0.01)
        vp.makeCurrent()
        vp.paintGL()
        GL.glFinish()
        _stop_pt_timer()
        assert pt._oidn_last_submitted_sample >= 4, f"Expected OIDN to run at sc=4 milestone, got {pt._oidn_last_submitted_sample}"

        # C2) "auto" mode with ReSTIR active must NOT converge at 24 SPP (enforces >= 48 min samples)
        pt.rtx_denoiser_mode = "auto"
        pt.adaptive_sampling = True
        pt.adaptive_min_samples = 16
        pt.adaptive_threshold = 0.25  # aggressive threshold to catch early convergence floor
        pt.max_samples = 64
        pt.rtx_samples_per_frame = 4
        pt.reset_accumulation()
        while pt.sample_count < 24:
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            _stop_pt_timer()
        assert pt.sample_count >= 24 and not pt.is_converged, (
            f"Auto ReSTIR must not converge at sc={pt.sample_count} (<48 floor)"
        )

        # Finish stationary convergence up to max_samples=64 (or convergence >=48) and verify final OIDN output
        while not pt.is_converged and pt.sample_count < 64:
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            _stop_pt_timer()
        t_wait = time.perf_counter() + 5.0
        while pt.oidn_denoiser.is_busy() and time.perf_counter() < t_wait:
            time.sleep(0.01)
        vp.makeCurrent()
        vp.paintGL()
        GL.glFinish()
        _stop_pt_timer()
        assert pt.sample_count >= 48, f"Expected final auto ReSTIR convergence >= 48, got {pt.sample_count}"
        assert pt._oidn_tex_valid and pt._oidn_tex, "Expected valid final OIDN output texture"
        oidn_out = _read_gl_rgba32f(int(pt._oidn_tex))
        assert np.isfinite(oidn_out).all(), "Final OIDN output contains non-finite values"
        oh, ow, _ = oidn_out.shape
        oidn_tex_patch = _luma(oidn_out[..., :3])[int(oh * 0.35) : int(oh * 0.65), int(ow * 0.60) : int(ow * 0.86)]
        oidn_grad_x = float(np.mean(np.abs(np.diff(oidn_tex_patch, axis=1))))
        assert oidn_grad_x > 0.015, f"Final OIDN over-smoothed dark metal texture: grad_x={oidn_grad_x:.4f}"

        print(
            f"QUANT_5B_OK inter_p999_max={inter_p999_max:.3f} inter_spike_max={inter_spike_max:.6f} "
            f"std1={std1:.4f} std8={std8:.4f} std32={std32:.4f} grad32={grad32:.4f} "
            f"oidn_grad={oidn_grad_x:.4f} auto_conv_sc={pt.sample_count}"
        )
    finally:
        _stop_pt_timer()
        vp.cleanup_gl()
        vp.close()
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del vp
        gc.collect()
"""


class TestPackage5BRtxReStirSvgfOidnQuality(unittest.TestCase):
    def test_01_oidn_clean_aux_false_both_paths(self) -> None:
        oidn = OIDNDenoiser()
        if not oidn._ensure_device():
            self.skipTest("pyoidn unavailable")
        try:
            import pyoidn

            recorded_clean_aux = []
            orig_set_bool = pyoidn.Filter.set_bool

            def _spy_set_bool(self_flt, name, val):
                if name == "cleanAux":
                    recorded_clean_aux.append(bool(val))
                return orig_set_bool(self_flt, name, val)

            with mock.patch.object(pyoidn.Filter, "set_bool", _spy_set_bool):
                # 1) Buffer/CPU or Device path
                self.assertTrue(oidn._ensure_buffers(32, 32))
                self.assertGreaterEqual(len(recorded_clean_aux), 1)
                self.assertFalse(recorded_clean_aux[-1], "Buffer OIDN path must use cleanAux=False")

                # 2) CUDA zero-copy shared path (when supported) via isolated GLViewportWidget + OptixSceneManager
                if oidn.is_cuda_shared_supported():
                    from usd_composer.renderer import usd_composer_native as _NATIVE

                    if _NATIVE is not None and hasattr(_NATIVE, "OptixSceneManager"):
                        child_code = r"""
import gc
import pyoidn
from OpenGL import GL
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Usd, UsdGeom
from usd_composer.renderer.oidn_denoiser import OIDNDenoiser
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

calls = []
orig = pyoidn.Filter.set_bool
def spy(self, name, val):
    if name == "cleanAux":
        calls.append(bool(val))
    return orig(self, name, val)
pyoidn.Filter.set_bool = spy

fmt = QSurfaceFormat()
fmt.setVersion(4, 5)
fmt.setProfile(QSurfaceFormat.CoreProfile)
fmt.setSamples(0)
fmt.setDepthBufferSize(24)
QSurfaceFormat.setDefaultFormat(fmt)
app = QApplication.instance() or QApplication([])
stage = Usd.Stage.CreateInMemory()
UsdGeom.Cube.Define(stage, "/World/Cube")
vp = GLViewportWidget()
vp.resize(128, 128)
vp.show()
app.processEvents()
try:
    vp.set_stage(stage)
    vp.set_render_engine("RTX")
    vp.makeCurrent()
    vp.paintGL()
    GL.glFinish()
    pt = vp.pathtracer
    t = getattr(vp, "_pt_progressive_timer", None)
    if t is not None:
        t.stop()
    eng = getattr(pt, "_optix_engine", None)
    assert eng is not None and eng._scene_mgr is not None, "OptixSceneManager not initialized"
    w, h = int(pt._fbo_w), int(pt._fbo_h)
    p_col, p_alb, p_nrm, p_out = eng._scene_mgr.prepare_oidn_aovs(w, h)
    test_oidn = OIDNDenoiser()
    try:
        assert test_oidn.denoise_cuda_shared_sync(p_col, p_alb, p_nrm, p_out, w, h)
    finally:
        test_oidn.destroy()
    assert calls and all(v is False for v in calls), f"Expected cleanAux=False, got {calls}"
    print(f"CUDA_SHARED_CLEAN_AUX_OK calls={calls}")
finally:
    vp.cleanup_gl()
    vp.close()
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    del vp
    gc.collect()
"""
                        proc = subprocess.run(
                            [sys.executable, "-s", "-B", "-X", "faulthandler", "-c", child_code],
                            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
                            env=_clean_env(),
                            capture_output=True,
                            text=True,
                            timeout=120,
                        )
                        self.assertEqual(
                            proc.returncode,
                            0,
                            f"CUDA shared OIDN cleanAux check failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                        )
                        self.assertIn("CUDA_SHARED_CLEAN_AUX_OK", proc.stdout)
        finally:
            oidn.destroy()

    def test_02_stationary_1440p_vram_scale_not_blurred(self) -> None:
        class _DummyRend:
            batches = []
            active_purposes = {"default", "render"}
            last_dedup_stats = {"unique_orig_tris": 150_000}
            _last_vp_size = (2560, 1440)

        with mock.patch("usd_composer.renderer.rtx_optix_engine.get_cuda_mem_info", return_value=(7_200 * 1024**2, 8_192 * 1024**2)):
            est = estimate_rtx_vram_requirement(
                _DummyRend(),
                viewport_size=(2560, 1440),
                enable_restir=True,
                denoiser_mode="auto",
            )
            self.assertEqual(est["recommended_rtx_scale_cap"], 1.0, f"1440p with 7.2GB free must stay 1.0x: {est}")

    def test_03_live_rtx_interactive_firefly_svgf_convergence_and_oidn(self) -> None:
        if not is_optix_interop_available():
            self.skipTest("OptiX interop unavailable")

        proc = subprocess.run(
            [sys.executable, "-s", "-B", "-X", "faulthandler", "-c", _QUANT_QUALITY_CHILD],
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Package 5B live quality test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("QUANT_5B_OK", proc.stdout)
        print(proc.stdout.strip())


if __name__ == "__main__":
    unittest.main()
