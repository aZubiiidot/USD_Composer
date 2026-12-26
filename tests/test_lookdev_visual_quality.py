"""Automated GPU verification for OpenGL LookDev visual quality & HDR Bloom default:
1. Flat floor shadow + XeGTAO + SSGI + 6-frame convergence burst: low IGN variance & 0% idle after burst.
2. XeGTAO floating mesh in front of floor: no dark haloing around silhouette.
3. Curved semi-gloss (roughness=0.35) Hi-Z SSR: no checkerboard grain or black-dot self-intersection.
4. HDR Bloom default OFF across PreferencesManager, GLViewportWidget, and all presets + manual toggle.
5. Real asset A/B check: Historic_Mansion_Furniture_Chair_Mixed_Old_10 + Gdansk_shipyard_buildings.exr (SSR ON vs OFF, glGetError == 0).
"""

import atexit
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_PREFS_TMPDIR = tempfile.TemporaryDirectory()
atexit.register(_PREFS_TMPDIR.cleanup)
_LIVE_PREFS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preferences", "preferences.json")
_TMP_PREFS = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
if os.path.isfile(_LIVE_PREFS):
    shutil.copy2(_LIVE_PREFS, _TMP_PREFS)
os.environ["USD_COMPOSER_PREFS_PATH"] = _TMP_PREFS

import numpy as np
from OpenGL import GL
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from usd_composer.core.preferences import PreferencesManager
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.preferences_dialog import PreferencesDialog
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _grab_rgb(vp: GLViewportWidget) -> np.ndarray:
    img = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, bpl)
    return raw[:, : w * 3].reshape(h, w, 3).astype(np.float32)


def _run_burst(vp: GLViewportWidget, app: QApplication, max_wait_s: float = 0.8):
    vp.repaint()
    app.processEvents()
    vp._start_gl_convergence_burst()
    deadline = time.perf_counter() + max_wait_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if getattr(vp, "_gl_convergence_remaining", 0) <= 0 and not vp._gl_convergence_timer.isActive():
            break
        time.sleep(0.01)
    app.processEvents()


def _bind_pbr_mat(
    stage: Usd.Stage,
    prim,
    mat_path: str,
    color: tuple[float, float, float],
    roughness: float = 0.5,
    metallic: float = 0.0,
):
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)


def _laplacian_hf_energy(luma: np.ndarray) -> float:
    """High-frequency Laplacian / checkerboard energy on a 2D luminance patch."""
    if luma.shape[0] < 4 or luma.shape[1] < 4:
        return 0.0
    lap = (
        luma[1:-1, 1:-1] * 4.0
        - luma[:-2, 1:-1]
        - luma[2:, 1:-1]
        - luma[1:-1, :-2]
        - luma[1:-1, 2:]
    )
    return float(np.sqrt(np.mean(lap * lap)))


def _block_mid_freq_std(luma: np.ndarray, block: int) -> float:
    """Standard deviation of non-overlapping blockxblock means (detects 8-16px blotchiness)."""
    bh = luma.shape[0] // block
    bw = luma.shape[1] // block
    if bh < 2 or bw < 2:
        return 0.0
    cropped = luma[: bh * block, : bw * block]
    means = cropped.reshape(bh, block, bw, block).mean(axis=(1, 3))
    return float(np.std(means))


def _drain_gl_errors() -> list[int]:
    errs = []
    for _ in range(16):
        e = int(GL.glGetError())
        if e == int(GL.GL_NO_ERROR):
            break
        errs.append(e)
    return errs


def test_01_flat_floor_shadow_ign_variance_low():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-8, 0, -8), Gf.Vec3f(8, 0, -8), Gf.Vec3f(8, 0, 8), Gf.Vec3f(-8, 0, 8)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind_pbr_mat(stage, floor, "/World/FloorMat", (0.55, 0.55, 0.55), roughness=0.75)

    blocker = UsdGeom.Cube.Define(stage, "/World/Blocker")
    blocker.CreateSizeAttr(1.0)
    xf_b = UsdGeom.XformCommonAPI(blocker)
    xf_b.SetTranslate(Gf.Vec3d(0.0, 2.5, 0.0))
    xf_b.SetScale(Gf.Vec3f(4.0, 0.2, 4.0))
    _bind_pbr_mat(stage, blocker, "/World/BlockerMat", (0.3, 0.3, 0.3), roughness=0.6)

    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(4.5)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-85.0, 0.0, 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(0.7)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.show_grid = False
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 4.0
    vp.camera.yaw = 0.0
    vp.camera.pitch = 35.0

    _run_burst(vp, app)
    rgb = _grab_rgb(vp)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Sample shadow interior on the floor (off-center to avoid origin axis/pivot overlay)
    h, w = luma.shape
    patch = luma[int(h * 0.62):int(h * 0.78), int(w * 0.25):int(w * 0.40)]
    hf_energy = _laplacian_hf_energy(patch)
    mid8 = _block_mid_freq_std(patch, 8)
    mid16 = _block_mid_freq_std(patch, 16)
    print(
        f"[test_01] shadow interior hf_energy={hf_energy:.2f}, "
        f"mid8={mid8:.2f}, mid16={mid16:.2f}, mean={patch.mean():.2f}, min={patch.min():.1f}, max={patch.max():.1f}"
    )
    assert hf_energy < 6.0, f"Expected smooth shadow interior without IGN grid, got hf={hf_energy:.2f}"
    assert mid8 < 2.0 and mid16 < 2.0, f"Expected no 8-16px blotchiness, got mid8={mid8:.2f}, mid16={mid16:.2f}"

    # Verify 0% GPU idle: no more paintGL calls after burst settles
    paint_count = 0
    orig_paint = vp.paintGL

    def _spy_paint():
        nonlocal paint_count
        paint_count += 1
        return orig_paint()

    vp.paintGL = _spy_paint
    t_end = time.perf_counter() + 0.25
    while time.perf_counter() < t_end:
        app.processEvents()
        time.sleep(0.01)
    assert paint_count == 0, f"Expected 0 idle paintGL calls after burst, got {paint_count}"

    vp.cleanup_gl()
    vp.close()


def test_02_xegtao_floating_mesh_no_dark_halo():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    # Vertical back wall at z = -0.35m, floating sphere at z = 0.0m (0.35m in front of wall)
    wall = UsdGeom.Mesh.Define(stage, "/World/Wall")
    wall.CreatePointsAttr([Gf.Vec3f(-6, -6, -0.35), Gf.Vec3f(6, -6, -0.35), Gf.Vec3f(6, 6, -0.35), Gf.Vec3f(-6, 6, -0.35)])
    wall.CreateFaceVertexCountsAttr([4])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    wall.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    _bind_pbr_mat(stage, wall, "/World/WallMat", (0.75, 0.75, 0.75), roughness=0.8)

    sphere = UsdGeom.Sphere.Define(stage, "/World/FloatingSphere")
    sphere.CreateRadiusAttr(0.45)
    UsdGeom.XformCommonAPI(sphere).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.35))
    _bind_pbr_mat(stage, sphere, "/World/SphereMat", (0.2, 0.2, 0.2), roughness=0.6)

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(1.2)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.show_grid = False
    if hasattr(vp.renderer, "show_grid"):
        vp.renderer.show_grid = False
    vp.renderer.enable_ssgi = False  # Isolate XeGTAO anti-halo
    vp.renderer.enable_shadows = False
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 4.5
    vp.camera.yaw = 0.0
    vp.camera.pitch = 0.0

    vp.renderer.enable_ao = False
    _run_burst(vp, app)
    rgb_no_ao = _grab_rgb(vp)
    luma_no_ao = 0.2126 * rgb_no_ao[:, :, 0] + 0.7152 * rgb_no_ao[:, :, 1] + 0.0722 * rgb_no_ao[:, :, 2]

    vp.renderer.enable_ao = True
    _run_burst(vp, app)
    rgb_ao = _grab_rgb(vp)
    luma_ao = 0.2126 * rgb_ao[:, :, 0] + 0.7152 * rgb_ao[:, :, 1] + 0.0722 * rgb_ao[:, :, 2]

    # Identify sphere silhouette from AO=False image, then check 15px outer ring on the wall
    h, w = luma_no_ao.shape
    sphere_ys, sphere_xs = np.where(luma_no_ao < 160.0)
    assert len(sphere_ys) > 100, "Floating sphere not visible"
    cy, cx = float(np.mean(sphere_ys)), float(np.mean(sphere_xs))
    r_px = float(np.sqrt(len(sphere_ys) / np.pi))
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    halo_mask = (dist >= r_px + 3.0) & (dist <= r_px + 22.0) & (luma_no_ao > 170.0)
    far_wall = float(np.mean(luma_ao[int(h * 0.10):int(h * 0.25), int(w * 0.10):int(w * 0.25)]))
    halo_band = float(np.mean(luma_ao[halo_mask]))
    ratio = halo_band / max(far_wall, 1e-4)
    print(f"[test_02] XeGTAO halo_band={halo_band:.2f}, far_wall={far_wall:.2f}, ratio={ratio:.3f}")
    assert ratio > 0.85, f"XeGTAO dark haloing detected: halo_band={halo_band:.2f}, far_wall={far_wall:.2f}, ratio={ratio:.3f}"

    vp.cleanup_gl()
    vp.close()


def test_03_curved_semigloss_ssr_no_checkerboard_or_black_dots():
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

    # Curved semi-gloss sphere (roughness = 0.35, leather-like)
    sphere = UsdGeom.Sphere.Define(stage, "/World/SemiGlossSphere")
    sphere.CreateRadiusAttr(1.4)
    _bind_pbr_mat(stage, sphere, "/World/LeatherMat", (0.28, 0.16, 0.10), roughness=0.35, metallic=0.05)

    # Bright floor to reflect in SSR
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-6, -1.4, -6), Gf.Vec3f(6, -1.4, -6), Gf.Vec3f(6, -1.4, 6), Gf.Vec3f(-6, -1.4, 6)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind_pbr_mat(stage, floor, "/World/FloorMat", (0.85, 0.82, 0.78), roughness=0.4)

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(1.4)
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(3.0)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.show_grid = False
    if hasattr(vp.renderer, "show_grid"):
        vp.renderer.show_grid = False
    vp.renderer.enable_ssr = True
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 3.8
    vp.camera.yaw = 20.0
    vp.camera.pitch = 15.0

    _run_burst(vp, app)
    rgb = _grab_rgb(vp)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    h, w = luma.shape
    center_patch = luma[int(h * 0.35):int(h * 0.65), int(w * 0.38):int(w * 0.62)]
    p1 = float(np.percentile(center_patch, 1.0))
    hf = _laplacian_hf_energy(center_patch)
    assert p1 > 5.0, f"Black dot self-intersection detected on curved semi-gloss surface: p1={p1:.2f}"
    assert hf < 8.0, f"High-frequency SSR checkerboard noise too high: hf={hf:.2f}"

    vp.cleanup_gl()
    vp.close()


def test_04_hdr_bloom_default_off_and_manual_toggle():
    app = _ensure_app()
    prefs = PreferencesManager()
    prefs.reset_to_defaults(save_now=False)
    assert prefs.get("viewport.enable_bloom") is False

    vp = GLViewportWidget()
    vp.resize(320, 240)
    vp.show()
    app.processEvents()

    assert vp.renderer.enable_bloom is False, "Renderer default enable_bloom must be False"
    for preset in ("Draft", "Standard", "High", "Ultra"):
        vp.renderer.apply_quality_preset(preset)
        assert vp.renderer.enable_bloom is False, f"Preset {preset} must have enable_bloom=False by default"

    dlg = PreferencesDialog(parent=None, prefs=prefs)
    assert dlg.chk_bloom.isChecked() is False
    dlg.chk_bloom.setChecked(True)
    dlg._save_to_prefs()
    assert prefs.get("viewport.enable_bloom") is True
    dlg.close()

    vp.cleanup_gl()
    vp.close()


def test_05_chair_gdansk_ssr_ab_and_gl_errors():
    chair_usd = os.path.join(
        _REPO_ROOT,
        "assets",
        "Historic_Mansion_Furniture_Chair_Mixed_Old_10",
        "Historic_Mansion_Furniture_Chair_Mixed_Old_10.usda",
    )
    gdansk_exr = os.path.join(_REPO_ROOT, "assets", "Gdansk_shipyard_buildings.exr")
    assert os.path.isfile(chair_usd), f"Missing chair asset: {chair_usd}"
    assert os.path.isfile(gdansk_exr), f"Missing EXR: {gdansk_exr}"

    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(640, 480)
    vp.show()
    app.processEvents()

    TextureManager.auto_generate_dds_sidecars = False
    stage = Usd.Stage.Open(chair_usd)
    dome = UsdLux.DomeLight.Define(stage, "/World/GdanskDome")
    dome.CreateTextureFileAttr(gdansk_exr)
    dome.CreateIntensityAttr(2.0)
    dome.CreateExposureAttr(1.0)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.show_grid = False

    # SSR ON
    vp.renderer.enable_ssr = True
    _run_burst(vp, app, max_wait_s=0.8)
    errs_on = _drain_gl_errors()
    assert not errs_on, f"GL errors during chair SSR ON: {errs_on}"
    rgb_on = _grab_rgb(vp)
    luma_on = 0.2126 * rgb_on[:, :, 0] + 0.7152 * rgb_on[:, :, 1] + 0.0722 * rgb_on[:, :, 2]

    # SSR OFF
    vp.renderer.enable_ssr = False
    _run_burst(vp, app, max_wait_s=0.8)
    errs_off = _drain_gl_errors()
    assert not errs_off, f"GL errors during chair SSR OFF: {errs_off}"
    rgb_off = _grab_rgb(vp)
    luma_off = 0.2126 * rgb_off[:, :, 0] + 0.7152 * rgb_off[:, :, 1] + 0.0722 * rgb_off[:, :, 2]

    # Measure chair center region (avoid background)
    h, w = luma_on.shape
    roi_on = luma_on[int(h * 0.25):int(h * 0.75), int(w * 0.30):int(w * 0.70)]
    roi_off = luma_off[int(h * 0.25):int(h * 0.75), int(w * 0.30):int(w * 0.70)]

    hf_on = _laplacian_hf_energy(roi_on)
    hf_off = _laplacian_hf_energy(roi_off)
    dark_pct_on = float(np.mean(roi_on < 5.0) * 100.0)
    dark_pct_off = float(np.mean(roi_off < 5.0) * 100.0)

    print(
        f"[Chair+Gdansk A/B] SSR_ON: hf={hf_on:.2f}, dark_pct={dark_pct_on:.2f}%, mean={roi_on.mean():.2f} | "
        f"SSR_OFF: hf={hf_off:.2f}, dark_pct={dark_pct_off:.2f}%, mean={roi_off.mean():.2f}"
    )
    assert roi_on.mean() > 15.0
    # SSR ON must not introduce excessive checkerboard noise or black dots over SSR OFF
    assert hf_on <= hf_off * 1.35 + 2.0, f"SSR ON checkerboard energy too high: on={hf_on:.2f} vs off={hf_off:.2f}"
    assert dark_pct_on <= dark_pct_off + 2.0, f"SSR ON black dots increased: on={dark_pct_on:.2f}% vs off={dark_pct_off:.2f}%"

    vp.cleanup_gl()
    vp.close()


def test_06_ssgi_flat_floor_no_blotches_and_color_bleeding():
    """Verify SSGI eliminates 8-16px mid-freq blotches on flat floor while preserving real color bleeding."""
    app = _ensure_app()
    vp = GLViewportWidget()
    vp.resize(480, 360)
    vp.show()
    app.processEvents()

    # Scene A: large shadowed flat floor with SSGI ON
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([Gf.Vec3f(-12, 0, -12), Gf.Vec3f(12, 0, -12), Gf.Vec3f(12, 0, 12), Gf.Vec3f(-12, 0, 12)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind_pbr_mat(stage, floor, "/World/FloorMat", (0.6, 0.6, 0.6), roughness=0.8)

    blocker = UsdGeom.Cube.Define(stage, "/World/Blocker")
    blocker.CreateSizeAttr(1.0)
    xf_b = UsdGeom.XformCommonAPI(blocker)
    xf_b.SetTranslate(Gf.Vec3d(0.0, 2.8, 0.0))
    xf_b.SetScale(Gf.Vec3f(6.0, 0.2, 6.0))
    _bind_pbr_mat(stage, blocker, "/World/BlockerMat", (0.25, 0.25, 0.25), roughness=0.7)

    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(4.5)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-85.0, 0.0, 0.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(0.8)

    vp.set_stage(stage)
    vp.set_render_engine("OpenGL")
    vp.renderer.apply_quality_preset("High")
    vp.renderer.enable_ssgi = True
    vp.show_grid = False
    vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
    vp.camera.distance = 4.2
    vp.camera.yaw = 0.0
    vp.camera.pitch = 35.0

    _run_burst(vp, app, max_wait_s=0.9)
    errs = _drain_gl_errors()
    assert not errs, f"GL errors during SSGI flat floor: {errs}"
    rgb = _grab_rgb(vp)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    h, w = luma.shape
    patch = luma[int(h * 0.56):int(h * 0.80), int(w * 0.18):int(w * 0.48)]
    mid8 = _block_mid_freq_std(patch, 8)
    mid16 = _block_mid_freq_std(patch, 16)
    print(f"[test_06a] SSGI flat floor shadow mid8={mid8:.3f}, mid16={mid16:.3f}, mean={patch.mean():.2f}")
    assert mid8 < 1.8 and mid16 < 1.8, f"Mid-frequency blotchiness too high: mid8={mid8:.3f}, mid16={mid16:.3f}"

    # Scene B: fresh stage with bright red lit wall next to grey floor -> verify real indirect color bleeding (SSGI ON vs OFF)
    stage_b = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage_b, UsdGeom.Tokens.y)
    floor_b = UsdGeom.Mesh.Define(stage_b, "/World/Floor")
    floor_b.CreatePointsAttr([Gf.Vec3f(-6, 0, -6), Gf.Vec3f(6, 0, -6), Gf.Vec3f(6, 0, 6), Gf.Vec3f(-6, 0, 6)])
    floor_b.CreateFaceVertexCountsAttr([4])
    floor_b.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor_b.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    _bind_pbr_mat(stage_b, floor_b, "/World/FloorMat", (0.55, 0.55, 0.55), roughness=0.85)

    wall = UsdGeom.Mesh.Define(stage_b, "/World/RedWall")
    wall.CreatePointsAttr([Gf.Vec3f(-3.0, 0.0, -0.5), Gf.Vec3f(3.0, 0.0, -0.5), Gf.Vec3f(3.0, 2.5, -0.5), Gf.Vec3f(-3.0, 2.5, -0.5)])
    wall.CreateFaceVertexCountsAttr([4])
    wall.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    wall.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    _bind_pbr_mat(stage_b, wall, "/World/RedWallMat", (0.95, 0.05, 0.02), roughness=0.85)

    key_b = UsdLux.DistantLight.Define(stage_b, "/World/Key")
    key_b.CreateIntensityAttr(8.0)
    UsdGeom.XformCommonAPI(key_b).SetRotate(Gf.Vec3f(-10.0, 0.0, 0.0))

    dome_b = UsdLux.DomeLight.Define(stage_b, "/World/Dome")
    dome_b.CreateIntensityAttr(0.15)

    vp.set_stage(stage_b)
    vp.renderer.apply_quality_preset("High")
    vp.camera.target = Gf.Vec3d(0.0, 0.15, -0.1)
    vp.camera.distance = 2.0
    vp.camera.yaw = 0.0
    vp.camera.pitch = 38.0

    vp.renderer.enable_ssgi = True
    _run_burst(vp, app, max_wait_s=0.9)
    rgb_bleed_on = _grab_rgb(vp)

    vp.renderer.enable_ssgi = False
    _run_burst(vp, app, max_wait_s=0.9)
    rgb_bleed_off = _grab_rgb(vp)

    # Grey floor region just in front of the red wall base
    f_on = rgb_bleed_on[int(h * 0.56):int(h * 0.72), int(w * 0.30):int(w * 0.70)]
    f_off = rgb_bleed_off[int(h * 0.56):int(h * 0.72), int(w * 0.30):int(w * 0.70)]
    redness_on = float(np.mean(f_on[:, :, 0] - f_on[:, :, 2]))
    redness_off = float(np.mean(f_off[:, :, 0] - f_off[:, :, 2]))
    bleed_delta = redness_on - redness_off
    print(
        f"[test_06b] Red wall floor color bleed: R-B on={redness_on:.2f}, off={redness_off:.2f}, "
        f"delta={bleed_delta:.2f}, floor_mean={f_off.mean():.1f}"
    )
    assert abs(redness_off) < 5.0, f"Expected neutral grey floor with SSGI OFF, got R-B={redness_off:.2f}"
    assert bleed_delta > 1.5, f"Expected real red color bleeding from wall with SSGI ON, got delta={bleed_delta:.2f}"

    vp.cleanup_gl()
    vp.close()


if __name__ == "__main__":
    test_01_flat_floor_shadow_ign_variance_low()
    print("test_01 PASS")
    test_02_xegtao_floating_mesh_no_dark_halo()
    print("test_02 PASS")
    test_03_curved_semigloss_ssr_no_checkerboard_or_black_dots()
    print("test_03 PASS")
    test_04_hdr_bloom_default_off_and_manual_toggle()
    print("test_04 PASS")
    test_05_chair_gdansk_ssr_ab_and_gl_errors()
    print("test_05 PASS")
    test_06_ssgi_flat_floor_no_blotches_and_color_bleeding()
    print("test_06 PASS")
    print("ALL 6 LOOKDEV VISUAL QUALITY TESTS PASSED!")
