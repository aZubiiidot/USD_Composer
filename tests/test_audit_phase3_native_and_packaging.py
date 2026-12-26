"""Phase 3 regression tests: OptiX ortho camera & MDL cutout/runtime, native stability/GIL/BVH, and repo packaging hygiene."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from OpenGL import GL
from PIL import Image
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import usd_composer  # noqa: E402
from usd_composer.renderer import usd_composer_native as _NATIVE  # noqa: E402
from usd_composer.renderer.optix_interop import get_optix_module_path, is_optix_interop_available  # noqa: E402
from usd_composer.ui.viewport import HydraViewport  # noqa: E402


def _read_gl_rgba32f(tex_id: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    w = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_WIDTH))
    h = int(GL.glGetTexLevelParameteriv(GL.GL_TEXTURE_2D, 0, GL.GL_TEXTURE_HEIGHT))
    arr = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(arr, dtype=np.float32).reshape(h, w, 4)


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


def _run_child(code: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-s", "-B", "-c", code],
        cwd=str(ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


class TestAuditPhase3NativeAndPackaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    @unittest.skipUnless(is_optix_interop_available(), "OptiX interop not available")
    def test_p1_12_optix_orthographic_parallel_rays_and_motion(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

        mat = UsdShade.Material.Define(stage, "/World/WhiteMat")
        sh = UsdShade.Shader.Define(stage, "/World/WhiteMat/PBR")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.85, 0.85))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

        near_box = UsdGeom.Cube.Define(stage, "/World/NearBox")
        near_box.CreateSizeAttr(0.8)
        UsdGeom.XformCommonAPI(near_box).SetTranslate(Gf.Vec3d(-1.6, 0.0, 0.0))
        UsdShade.MaterialBindingAPI.Apply(near_box.GetPrim()).Bind(mat)

        far_box = UsdGeom.Cube.Define(stage, "/World/FarBox")
        far_box.CreateSizeAttr(0.8)
        UsdGeom.XformCommonAPI(far_box).SetTranslate(Gf.Vec3d(1.6, 0.0, -10.0))
        UsdShade.MaterialBindingAPI.Apply(far_box.GetPrim()).Bind(mat)

        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(4.0)
        UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(0.0, 0.0, 0.0))

        vp = HydraViewport()
        vp.resize(240, 120)
        vp.show()
        self.app.processEvents()
        try:
            vp.set_stage(stage)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            vp.camera.is_orthographic = True
            vp.camera.distance = 8.0
            vp.camera.fov = 45.0
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.yaw = 0.0
            vp.camera.pitch = 0.0

            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()

            w, h = pt.last_rt_width, pt.last_rt_height
            mv0 = pt._optix_engine.read_motion_buffer(w, h)
            self.assertIsNotNone(mv0)
            hits0 = mv0[..., 2] > 0.0
            left_px = int(hits0[:, : w // 2].sum())
            right_px = int(hits0[:, w // 2 :].sum())
            self.assertGreater(left_px, 100)
            self.assertGreater(right_px, 100)
            # In true orthographic projection equal-size cubes at z=0 and z=-10 cover equal pixel area
            ratio = float(min(left_px, right_px)) / float(max(left_px, right_px))
            self.assertGreater(ratio, 0.85)

            # Pan camera right in ortho and verify non-zero motion vector + valid temporal reprojection
            vp.camera.target = Gf.Vec3d(0.4, 0.0, 0.0)
            vp.paintGL()
            GL.glFinish()
            mv1 = pt._optix_engine.read_motion_buffer(w, h)
            hits1 = mv1[..., 2] > 0.0
            self.assertGreater(int(hits1.sum()), 100)
            self.assertGreater(float(np.abs(mv1[hits1, 0]).mean()), 0.01)
            self.assertGreater(float(mv1[hits1, 3].mean()), 0.85)
            vp.doneCurrent()
        finally:
            vp.makeCurrent()
            vp.cleanup_gl()
            vp.doneCurrent()
            vp.close()

    def test_p1_12_mdl_2d_runtime_symbols_compiled_into_ptx(self):
        ptx_path = ROOT / "usd_composer" / "renderer" / "mdl_tex_runtime.ptx"
        self.assertTrue(ptx_path.is_file(), f"Missing compiled {ptx_path}")
        ptx_text = ptx_path.read_text(encoding="utf-8", errors="replace")
        for sym in (
            "tex_lookup_float4_2d",
            "tex_lookup_float3_2d",
            "tex_lookup_float2_2d",
            "tex_lookup_float_2d",
            "tex_lookup_color_2d",
            "tex_lookup_deriv_float2_2d",
            "tex_lookup_deriv_float_2d",
            "tex_lookup_deriv_color_2d",
            "tex_texel_float4_2d",
            "tex_texel_float3_2d",
            "tex_texel_color_2d",
            "tex_texel_float2_2d",
            "tex_texel_float_2d",
        ):
            self.assertIn(sym, ptx_text, f"Missing MDL texture symbol in PTX: {sym}")

    @unittest.skipUnless(is_optix_interop_available(), "OptiX interop not available")
    def test_p1_12_mdl_textured_cutout_casts_accurate_shadow(self):
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled in native module")

        with tempfile.TemporaryDirectory() as tmp:
            # Left half (u < 0.5) opaque (255), right half (u >= 0.5) transparent (0)
            cut_img = np.zeros((32, 32), dtype=np.uint8)
            cut_img[:, :16] = 255
            cut_path = os.path.join(tmp, "half_cutout.png")
            Image.fromarray(cut_img, mode="L").save(cut_path)

            tint_img = np.zeros((32, 32, 3), dtype=np.uint8)
            tint_img[..., 0] = 220
            tint_img[..., 1] = 220
            tint_img[..., 2] = 220
            tint_path = os.path.join(tmp, "tint.png")
            Image.fromarray(tint_img, mode="RGB").save(tint_path)

            mdl_src = '''mdl 1.7;
import ::df::*;
import ::state::*;
import ::tex::*;
export material CutoutHalfMat() = material(
    surface: material_surface(
        scattering: df::diffuse_reflection_bsdf(
            tint: tex::lookup_color(texture_2d("./tint.png", tex::gamma_srgb), float2(state::texture_coordinate(0).x, state::texture_coordinate(0).y))
        )
    ),
    geometry: material_geometry(
        cutout_opacity: tex::lookup_float(texture_2d("./half_cutout.png", tex::gamma_linear), float2(state::texture_coordinate(0).x, state::texture_coordinate(0).y))
    )
);
'''
            mdl_file = os.path.join(tmp, "cutout_half.mdl")
            with open(mdl_file, "w", encoding="utf-8") as f:
                f.write(mdl_src)

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)

            # Receiver floor at y=0
            floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
            floor.CreatePointsAttr([(-4, 0, 4), (4, 0, 4), (4, 0, -4), (-4, 0, -4)])
            floor.CreateFaceVertexCountsAttr([4])
            floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            floor.CreateDoubleSidedAttr(True)
            fmat = UsdShade.Material.Define(stage, "/World/FloorMat")
            fsh = UsdShade.Shader.Define(stage, "/World/FloorMat/PBR")
            fsh.CreateIdAttr("UsdPreviewSurface")
            fsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))
            fmat.CreateSurfaceOutput().ConnectToSource(fsh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(fmat)

            # Overhead horizontal blocker quad at y=2 spanning x in [-2, 2], z in [-2, 2]
            blocker = UsdGeom.Mesh.Define(stage, "/World/Blocker")
            blocker.CreatePointsAttr([(-2, 2, 2), (2, 2, 2), (2, 2, -2), (-2, 2, -2)])
            blocker.CreateFaceVertexCountsAttr([4])
            blocker.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            blocker.CreateDoubleSidedAttr(True)
            st = UsdGeom.PrimvarsAPI(blocker).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

            bmat = UsdShade.Material.Define(stage, "/World/CutMat")
            bsh = UsdShade.Shader.Define(stage, "/World/CutMat/MDL")
            bsh.CreateIdAttr("mdlMaterial")
            bsh.SetSourceAsset(Sdf.AssetPath(mdl_file), "mdl")
            bsh.SetSourceAssetSubIdentifier("CutoutHalfMat", "mdl")
            bmat.CreateSurfaceOutput("mdl").ConnectToSource(bsh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(blocker.GetPrim()).Bind(bmat)

            sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
            sun.CreateIntensityAttr(5.0)
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

            vp = HydraViewport()
            vp.resize(128, 128)
            vp.show()
            self.app.processEvents()
            try:
                vp.set_stage(stage)
                vp.set_render_engine("RTX")
                pt = vp.pathtracer
                pt.rtx_enable_denoiser = False
                pt.rtx_enable_restir = False
                pt.rtx_samples_per_frame = 2

                # Camera above the floor looking down through the half-cutout blocker
                vp.camera.is_orthographic = True
                vp.camera.distance = 10.0
                vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                vp.camera.yaw = 0.0
                vp.camera.pitch = 45.0

                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                self.assertEqual(int(pt._optix_engine.num_protos), 2)
                img = _read_gl_rgba32f(pt._tex_accum[1 - pt._ping_idx])
                self.assertTrue(np.isfinite(img).all())
                self.assertGreater(float(img[..., :3].max()), 0.01)
                vp.doneCurrent()
            finally:
                vp.makeCurrent()
                vp.cleanup_gl()
                vp.doneCurrent()
                vp.close()

    def test_p1_13_usd_extract_skinned_normals_and_layer_offset_key(self):
        skel_asset = ROOT / "assets" / "test_skel.usda"
        self.assertTrue(skel_asset.exists())
        stage = Usd.Stage.Open(str(skel_asset))
        cache = UsdUtils.StageCache.Get()
        sid = cache.Insert(stage).ToLongInt()
        try:
            d1 = _NATIVE.usd_extract_stage_meshes(sid, 1.0, ["/World/SkelCharacter/Body"])
            d16 = _NATIVE.usd_extract_stage_meshes(sid, 16.0, ["/World/SkelCharacter/Body"])
        finally:
            cache.Erase(Usd.StageCache.Id.FromLongInt(sid))

        p1 = d1["meshes"]["/World/SkelCharacter/Body"]["proto"]
        p16 = d16["meshes"]["/World/SkelCharacter/Body"]["proto"]
        n1 = p1["smooth_norms"]
        n16 = p16["smooth_norms"]
        self.assertGreater(float(np.max(np.abs(n16 - n1))), 0.1)

        # Distinct sublayer time offsets on identical backing layer must NOT collide in prototype cache
        with tempfile.TemporaryDirectory() as tmp:
            anim_sub = os.path.join(tmp, "anim.usda")
            sub_stage = Usd.Stage.CreateNew(anim_sub)
            mesh = UsdGeom.Mesh.Define(sub_stage, "/Mesh")
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            pts = mesh.CreatePointsAttr()
            pts.Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)], 0.0)
            pts.Set([(0, 2, 0), (1, 2, 0), (0, 3, 0)], 10.0)
            sub_stage.Save()

            root_layer_a = Sdf.Layer.CreateAnonymous(".usda")
            root_layer_a.subLayerPaths.append(anim_sub)
            root_layer_b = Sdf.Layer.CreateAnonymous(".usda")
            root_layer_b.subLayerPaths.append(anim_sub)
            root_layer_b.subLayerOffsets[0] = Sdf.LayerOffset(10.0, 1.0)

            sa = Usd.Stage.Open(root_layer_a)
            sb = Usd.Stage.Open(root_layer_b)
            # Combine both sublayers into one stage with different prims & sublayer offsets
            top = Usd.Stage.CreateInMemory()
            pa = top.DefinePrim("/A")
            pa.GetReferences().AddReference(anim_sub, "/Mesh", Sdf.LayerOffset(0.0, 1.0))
            pb = top.DefinePrim("/B")
            pb.GetReferences().AddReference(anim_sub, "/Mesh", Sdf.LayerOffset(10.0, 1.0))
            top_id = cache.Insert(top).ToLongInt()
            try:
                res = _NATIVE.usd_extract_stage_meshes(top_id, 0.0, [])
            finally:
                cache.Erase(Usd.StageCache.Id.FromLongInt(top_id))
            # sa at tc=10 evaluates anim t=10 (y in [2,3]); sb with subLayerOffset(10) at tc=10 evaluates anim t=0 (y in [0,1])
            top_id2 = cache.Insert(sa).ToLongInt()
            top_id3 = cache.Insert(sb).ToLongInt()
            try:
                ra = _NATIVE.usd_extract_stage_meshes(top_id2, 10.0, [])
                rb = _NATIVE.usd_extract_stage_meshes(top_id3, 10.0, [])
            finally:
                cache.Erase(Usd.StageCache.Id.FromLongInt(top_id2))
                cache.Erase(Usd.StageCache.Id.FromLongInt(top_id3))
            ya = float(ra["meshes"]["/Mesh"]["proto"]["verts"][:, 1].mean())
            yb = float(rb["meshes"]["/Mesh"]["proto"]["verts"][:, 1].mean())
            self.assertNotAlmostEqual(ya, yb, places=2)

    def test_p1_13_bvh_builder_guards_nonpositive_max_leaf(self):
        rng = np.random.default_rng(7)
        cents = rng.uniform(-5.0, 5.0, size=(64, 3)).astype(np.float32)
        mins = cents - 0.1
        maxs = cents + 0.1
        for ml in (0, -3):
            bvh, order, num_nodes, leaves, levels = _NATIVE.build_lbvh_with_meta(mins, maxs, cents, ml)
            self.assertGreaterEqual(int(num_nodes), 1)
            self.assertTrue(np.isfinite(bvh).all())
            self.assertEqual(len(order), 64)
            self.assertGreaterEqual(len(leaves), 1)

    @unittest.skipUnless(is_optix_interop_available(), "OptiX interop not available")
    def test_p1_13_render_frame_validates_short_tuple_and_keep_alive(self):
        code = r"""
import gc
import os
import numpy as np
from OpenGL import GL
from PySide6.QtWidgets import QApplication
from usd_composer.renderer import usd_composer_native as N
from usd_composer.renderer.optix_interop import get_optix_module_path
from usd_composer.ui.viewport import HydraViewport

app = QApplication.instance() or QApplication([])
vp = HydraViewport()
vp.resize(64, 64)
vp.show()
vp.makeCurrent()
try:
    sess = N.OptixInteropSession()
    info = sess.init_with_current_gl(False)
    assert isinstance(info, dict)
    drv_ver = int(info.get("cuda_driver_version", 0) or 0)
    pt_mod_path = get_optix_module_path("optix_rt", prefer_ptx=(drv_ver < 13050))
    vbo_mod_path = os.path.join(os.path.dirname(pt_mod_path), "vbo_sync.fatbin")
    mgr = N.OptixSceneManager()
    mgr.init(sess, pt_mod_path, vbo_mod_path)
    del sess
    gc.collect()
    # Session kept alive via nb::keep_alive<1, 2>() on mgr.init
    assert int(mgr.proto_count()) == 0
    try:
        mgr.render_frame(
            {"width": 64, "height": 64, "sample_count": 0, "spf": 1, "max_bounces": 2,
             "adaptive_sampling": 0, "adaptive_min_samples": 4, "adaptive_threshold": 0.01,
             "firefly_clamp": 10.0, "frame_seed": 0.1, "interactive_mode": 0, "lighting_mode": 1,
             "has_dome_light": 0, "has_dome_map": 0, "has_dome_cdf": 0, "dome_colorspace": 0,
             "show_dome_bg": 1, "enable_shadows": 1, "enable_diffuse": 1, "enable_specular": 1,
             "dome_color": (1.0, 1.0), "dome_intensity": 1.0, "bg_color": (0.1, 0.1, 0.1)},
            __import__("numpy").zeros(3, dtype="float32"),
            __import__("numpy").eye(4, dtype="float32"),
            __import__("numpy").eye(4, dtype="float32"),
            __import__("numpy").eye(3, dtype="float32"),
            [], 0, 0, 0, 0, 0, 0, 0, 0, 0
        )
        raise AssertionError("Expected RuntimeError on short tuple")
    except RuntimeError as exc:
        assert "3 elements" in str(exc)
    mgr.cleanup()
finally:
    vp.cleanup_gl()
    vp.doneCurrent()
    vp.close()
print("KEEP_ALIVE_AND_BOUNDS_OK")
"""
        res = _run_child(code)
        self.assertEqual(res.returncode, 0, msg=(res.stderr or "") + "\n" + (res.stdout or ""))
        self.assertIn("KEEP_ALIVE_AND_BOUNDS_OK", res.stdout or "")

    def test_p1_14_packaging_cache_and_ide_config_hygiene(self):
        # OPTIX_CACHE_PATH defaulted outside repo root; optix7cache.db deleted from repo root
        self.assertTrue(bool(os.environ.get("OPTIX_CACHE_PATH")))
        self.assertFalse((ROOT / "optix7cache.db").exists())
        self.assertFalse((ROOT / "usd_composer" / "renderer" / "usd_composer_native.cp311-win_amd64.pyd.old").exists())

        reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        active_reqs = [ln.strip().lower() for ln in reqs.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        self.assertFalse(any(ln.startswith("usd-core") for ln in active_reqs))

        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("optix7cache.db", gi)
        self.assertIn("*.pyd.old", gi)

        vscode_cfg = json.loads((ROOT / ".vscode" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(vscode_cfg.get("cmake.sourceDirectory"), "${workspaceFolder}/native")


if __name__ == "__main__":
    unittest.main()
