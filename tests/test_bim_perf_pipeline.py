"""Automated BIM / Revit pipeline performance & cache tests (100% synthetic scenes).

Covers Phases A-D:
- Phase A: 64 MDL templates x 2,500 materials (parse cache, secondary content key,
  shared compiled handle overrides), ..::Templates relative import, C292 negative cache,
  and persistent distill_*.json disk cache hit & invalidation.
- Phase B: Packed Shadow & Translucent C++ MDI/instanced batching (< 30 draws across
  500 PointInstancers + 197 translucent sheets), headlight shadow cache stability,
  and fast Draft mode (< High GPU/CPU time).
- Phase C: Persistent shader_cache/mdl_ptx/*.bin hit, corruption recovery, mtime/src
  invalidation, live arg_block updates after cache hit, and 8 GB ReSTIR scale cap guard.
- Phase D: SceneGraphTree chunked paging (> 1,000 children -> 500 + Show more),
  on-demand select_prims(), search filter over paged siblings, and Load More pagination.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from OpenGL import GL
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication

from usd_composer.core.preferences import PreferencesManager, apply_runtime_preferences
from usd_composer.renderer import usd_composer_native as _NATIVE
from usd_composer.renderer.material_compiler import CompiledMaterialIR, MaterialCompiler
from usd_composer.renderer.mdl_parser import (
    MdlMaterialParser,
    MdlSdkDistiller,
    _infer_mdl_package_roots,
)
from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine, estimate_rtx_vram_requirement
from usd_composer.renderer.textures import TextureManager
from usd_composer.ui.scene_graph.outliner_tree import SceneGraphTree
from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None
_ORIG_PTX_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV, _ORIG_PTX_ENV
    from usd_composer.core.preferences import _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _ORIG_PTX_ENV = os.environ.get("USD_COMPOSER_MDL_PTX_CACHE_DIR")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    os.environ["USD_COMPOSER_MDL_PTX_CACHE_DIR"] = os.path.join(_PREFS_TMPDIR.name, "mdl_ptx_cache")
    os.makedirs(os.environ["USD_COMPOSER_MDL_PTX_CACHE_DIR"], exist_ok=True)
    PreferencesManager._instance = None
    prefs = PreferencesManager.get_instance()
    prefs.set("viewport.auto_generate_dds_sidecars", False, save_now=False)
    apply_runtime_preferences(prefs)
    TextureManager.AUTO_GENERATE_DDS_SIDECARS = False


def tearDownModule():
    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    if _ORIG_PTX_ENV is None:
        os.environ.pop("USD_COMPOSER_MDL_PTX_CACHE_DIR", None)
    else:
        os.environ["USD_COMPOSER_MDL_PTX_CACHE_DIR"] = _ORIG_PTX_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


def _camera_mats(w: int, h: int, eye_z: float = 2.0, fov_deg: float = 55.0):
    view = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, -eye_z, 1],
        ],
        dtype=np.float32,
    )
    f = 1.0 / np.tan(np.radians(fov_deg) * 0.5)
    asp = float(w) / float(h)
    n, far = 0.05, 50.0
    proj = np.array(
        [
            [f / asp, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + n) / (n - far), -1],
            [0, 0, (2 * far * n) / (n - far), 0],
        ],
        dtype=np.float32,
    )
    return np.linalg.inv(view).astype(np.float32), np.linalg.inv(proj).astype(np.float32)


def _read_rgba_tex(tex_id: int, w: int, h: int) -> np.ndarray:
    GL.glBindTexture(GL.GL_TEXTURE_2D, int(tex_id))
    raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4).copy()


def _bind_mdl_mat(stage: Usd.Stage, mat_path: str, mdl_path: str, sub_id: str, tint: tuple[float, float, float]):
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/MDL")
    sh.SetSourceAsset(Sdf.AssetPath(mdl_path), "mdl")
    if sub_id:
        sh.SetSourceAssetSubIdentifier(sub_id, "mdl")
    sh.CreateInput("diffuse_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


class TestBimPerfPipeline(unittest.TestCase):
    _app = None
    _vp = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])
        cls._vp = GLViewportWidget()
        cls._vp.resize(640, 480)
        cls._vp.show()
        cls._app.processEvents()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._vp is not None:
            cls._vp.close()
            cls._app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            cls._app.processEvents()
            cls._vp = None

    # ------------------------------------------------------------------
    # Phase A: Parse cache, content dedup, relative imports, disk distill cache
    # ------------------------------------------------------------------
    def test_01_mdl_parse_cache_and_2500_materials_dedup(self):
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")

        with tempfile.TemporaryDirectory() as tmpdir:
            bake_dir = os.path.join(tmpdir, "bake_cache")
            os.makedirs(bake_dir, exist_ok=True)

            mdl_paths = []
            for ti in range(64):
                mp = os.path.join(tmpdir, f"bim_tpl_{ti:02d}.mdl")
                with open(mp, "w", encoding="utf-8") as f:
                    f.write(
                        f"mdl 1.6;\n"
                        f"import ::df::*;\n"
                        f"export material tpl_{ti:02d}(\n"
                        f"    color diffuse_color = color(0.{(ti % 9) + 1}f, 0.5f, 0.6f),\n"
                        f"    float roughness = 0.45f\n"
                        f") = material(\n"
                        f"    surface: material_surface(\n"
                        f"        scattering: df::microfacet_ggx_smith_bsdf(\n"
                        f"            roughness_u: roughness,\n"
                        f"            roughness_v: roughness,\n"
                        f"            tint: diffuse_color,\n"
                        f"            mode: df::scatter_reflect\n"
                        f"        )\n"
                        f"    )\n"
                        f");\n"
                    )
                mdl_paths.append(mp)

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/Looks")
            UsdGeom.Xform.Define(stage, "/Geom")
            mesh_prims = []
            # 2,500 material prims across 64 MDL templates (including many duplicate color variants + distinct colors)
            for mi in range(2500):
                t_idx = mi % 64
                variant_idx = (mi // 64) % 3
                tint = (0.2 + 0.25 * variant_idx, 0.4, 0.8 - 0.2 * variant_idx)
                mp = mdl_paths[t_idx]
                mat = _bind_mdl_mat(stage, f"/Looks/Mat_{mi:04d}", mp, f"tpl_{t_idx:02d}", tint)
                mesh = UsdGeom.Mesh.Define(stage, f"/Geom/M_{mi:04d}")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                mesh_prims.append(mesh.GetPrim())

            MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
            MdlSdkDistiller._session_distill_cache.clear()
            MdlSdkDistiller._live_class_entries.clear()

            resolver = MaterialResolver()
            tc = Usd.TimeCode.Default()
            with patch.object(MdlSdkDistiller, "_get_bake_dir", return_value=bake_dir):
                t0 = time.perf_counter()
                compiled = [MaterialCompiler.compile_prim(resolver, p, tc, stage) for p in mesh_prims]
                elapsed_s = time.perf_counter() - t0

            self.assertEqual(len(compiled), 2500)
            self.assertLessEqual(
                len(MdlMaterialParser._PARSE_MDL_FILE_CACHE),
                64,
                f"Expected <= 64 cached MDL parses, got {len(MdlMaterialParser._PARSE_MDL_FILE_CACHE)}",
            )
            unique_handles = {getattr(ir, "mdl_compiled_handle", None) for ir in compiled if getattr(ir, "mdl_compiled_handle", None)}
            self.assertGreater(len(unique_handles), 0)
            self.assertLessEqual(
                len(unique_handles),
                192,
                f"Expected class/content dedup across 2,500 materials, got {len(unique_handles)} handles",
            )
            # Check secondary content key did not mutate distinct usd_material_path metadata
            self.assertEqual(compiled[0].usd_material_path, "/Looks/Mat_0000")
            self.assertEqual(compiled[2499].usd_material_path, "/Looks/Mat_2499")
            # Live class handles should be shared per template across /Looks variants
            self.assertLessEqual(len(MdlSdkDistiller._live_class_entries), 64)
            self.assertLess(elapsed_s, 30.0, f"2,500 BIM materials compile took too long: {elapsed_s:.2f}s")
            print(
                f"[BIM Perf A1] 2,500 materials x 64 MDL compiled in {elapsed_s * 1000.0:.1f} ms | "
                f"parse_cache={len(MdlMaterialParser._PARSE_MDL_FILE_CACHE)} | "
                f"handles={len(unique_handles)} | class_entries={len(MdlSdkDistiller._live_class_entries)}"
            )

    def test_02_mdl_relative_import_and_negative_cache(self):
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")

        with tempfile.TemporaryDirectory() as tmpdir:
            mdl_root = os.path.join(tmpdir, "AssetPkg", "mdl")
            tpl_dir = os.path.join(mdl_root, "Templates")
            mat_dir = os.path.join(mdl_root, "Materials")
            os.makedirs(tpl_dir, exist_ok=True)
            os.makedirs(mat_dir, exist_ok=True)

            base_mdl = os.path.join(tpl_dir, "BaseBrick.mdl")
            with open(base_mdl, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::df::*;\n"
                    "export material base_brick(color c = color(0.75f, 0.22f, 0.12f)) = material(\n"
                    "    surface: material_surface(\n"
                    "        scattering: df::diffuse_reflection_bsdf(tint: c)\n"
                    "    )\n"
                    ");\n"
                )
            leaf_mdl = os.path.join(mat_dir, "Floor_Brick.mdl")
            with open(leaf_mdl, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "using ..::Templates::BaseBrick import base_brick;\n"
                    "export material Floor_Brick(color diffuse_color = color(0.82f, 0.25f, 0.15f)) = \n"
                    "    base_brick(c: diffuse_color);\n"
                )

            inferred = _infer_mdl_package_roots(leaf_mdl)
            self.assertIn(os.path.normpath(mdl_root).lower(), [os.path.normpath(p).lower() for p in inferred])

            MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
            MdlSdkDistiller._session_distill_cache.clear()
            MdlSdkDistiller._live_class_entries.clear()
            MdlSdkDistiller._failed_distill_cache.clear()

            stage = Usd.Stage.CreateInMemory()
            mat = UsdShade.Material.Define(stage, "/Looks/LeafBrickMat")
            sh = UsdShade.Shader.Define(stage, "/Looks/LeafBrickMat/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(leaf_mdl), "mdl")
            sh.SetSourceAssetSubIdentifier("Floor_Brick", "mdl")
            resolver = MaterialResolver()
            tc = Usd.TimeCode.Default()
            parsed_leaf = MdlMaterialParser.resolve_and_parse_shader(resolver, sh, tc, stage)

            bake_dir = os.path.join(tmpdir, "bake_rel")
            os.makedirs(bake_dir, exist_ok=True)
            with patch.object(MdlSdkDistiller, "_get_bake_dir", return_value=bake_dir):
                ir_leaf = CompiledMaterialIR()
                res_ir = MdlSdkDistiller.distill_to_ir(resolver, parsed_leaf, tc, stage, ir_leaf, bake_resolution=32)
            self.assertIsNotNone(res_ir, f"Relative ..::Templates import failed: {MdlSdkDistiller._last_error}")
            self.assertGreater(float(res_ir.base_color[0]), 0.5)

            # Broken module negative cache test (C292 / unresolved import)
            broken_mdl = os.path.join(mat_dir, "BrokenMat.mdl")
            with open(broken_mdl, "w", encoding="utf-8") as f:
                f.write(
                    "mdl 1.6;\n"
                    "import ::NonExistentPackageXYZ123::*;\n"
                    "export material BrokenMat() = ::NonExistentPackageXYZ123::nope();\n"
                )
            b_mat = UsdShade.Material.Define(stage, "/Looks/BrokenMat")
            b_sh = UsdShade.Shader.Define(stage, "/Looks/BrokenMat/MDL")
            b_sh.SetSourceAsset(Sdf.AssetPath(broken_mdl), "mdl")
            b_sh.SetSourceAssetSubIdentifier("BrokenMat", "mdl")
            parsed_broken = MdlMaterialParser.resolve_and_parse_shader(resolver, b_sh, tc, stage)

            call_counter = {"n": 0}
            orig_distill = _NATIVE.mdl_distill_material

            def _counting_distill(*args, **kwargs):
                call_counter["n"] += 1
                return orig_distill(*args, **kwargs)

            with patch.object(MdlSdkDistiller, "_get_bake_dir", return_value=bake_dir), patch.object(
                _NATIVE, "mdl_distill_material", side_effect=_counting_distill
            ):
                r1 = MdlSdkDistiller.distill_to_ir(resolver, parsed_broken, tc, stage, CompiledMaterialIR(), bake_resolution=32)
                r2 = MdlSdkDistiller.distill_to_ir(resolver, parsed_broken, tc, stage, CompiledMaterialIR(), bake_resolution=32)
            self.assertIsNone(r1)
            self.assertIsNone(r2)
            self.assertEqual(call_counter["n"], 1, "Broken MDL module should hit negative cache on 2nd call")
            self.assertGreaterEqual(len(MdlSdkDistiller._failed_distill_cache), 1)

    def test_03_mdl_distill_disk_cache_hit_and_invalidation(self):
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")

        with tempfile.TemporaryDirectory() as tmpdir:
            bake_dir = os.path.join(tmpdir, "mdl_disk_cache")
            os.makedirs(bake_dir, exist_ok=True)
            mdl_p = os.path.join(tmpdir, "disk_cached_mat.mdl")

            def _write_mdl(comment_tag: str = "v1"):
                with open(mdl_p, "w", encoding="utf-8") as f:
                    f.write(
                        f"mdl 1.6; // {comment_tag}\n"
                        "import ::df::*;\n"
                        "export material cached_surf(\n"
                        "    color diffuse_color = color(0.90f, 0.10f, 0.10f),\n"
                        "    float r = 0.25f\n"
                        ") = material(\n"
                        "    surface: material_surface(\n"
                        "        scattering: df::microfacet_ggx_smith_bsdf(roughness_u: r, roughness_v: r, tint: diffuse_color)\n"
                        "    )\n"
                        ");\n"
                    )

            _write_mdl("v1")
            st = Usd.Stage.CreateInMemory()
            mat = UsdShade.Material.Define(st, "/Looks/DiskMat")
            sh = UsdShade.Shader.Define(st, "/Looks/DiskMat/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("cached_surf", "mdl")
            c_in = sh.CreateInput("diffuse_color", Sdf.ValueTypeNames.Color3f)
            c_in.Set(Gf.Vec3f(0.90, 0.10, 0.10))
            tc = Usd.TimeCode.Default()
            resolver = MaterialResolver()

            MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
            MdlSdkDistiller._session_distill_cache.clear()
            MdlSdkDistiller._live_class_entries.clear()

            with patch.object(MdlSdkDistiller, "_get_bake_dir", return_value=bake_dir):
                parsed1 = MdlMaterialParser.resolve_and_parse_shader(resolver, sh, tc, st)
                res1 = MdlSdkDistiller.distill_to_ir(resolver, parsed1, tc, st, CompiledMaterialIR(), bake_resolution=32)
                self.assertIsNotNone(res1)
                manifests = glob.glob(os.path.join(bake_dir, "distill_*.json"))
                self.assertEqual(len(manifests), 1, f"Expected distill manifest JSON, found {manifests}")

                # Clear in-memory caches; warm run should use bake_resolution=0 compile-only via manifest!
                MdlSdkDistiller._session_distill_cache.clear()
                MdlSdkDistiller._live_class_entries.clear()
                MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()

                seen_resolutions = []
                orig_distill = _NATIVE.mdl_distill_material

                def _spy_distill(ref, sub, ov, mpu, res_px, tm):
                    seen_resolutions.append(int(res_px))
                    return orig_distill(ref, sub, ov, mpu, res_px, tm)

                with patch.object(_NATIVE, "mdl_distill_material", side_effect=_spy_distill):
                    parsed2 = MdlMaterialParser.resolve_and_parse_shader(resolver, sh, tc, st)
                    res2 = MdlSdkDistiller.distill_to_ir(resolver, parsed2, tc, st, CompiledMaterialIR(), bake_resolution=32)
                self.assertIsNotNone(res2)
                self.assertEqual(seen_resolutions, [0], f"Expected compile-only bake_resolution=0 on disk hit, got {seen_resolutions}")
                self.assertGreater(float(res2.base_color[0]), 0.75)

                # Modify .mdl mtime/size -> must invalidate distill_*.json disk cache (seen_resolutions == [32])!
                time.sleep(0.02)
                _write_mdl("v2_modified_file")
                MdlSdkDistiller._session_distill_cache.clear()
                MdlSdkDistiller._live_class_entries.clear()
                MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()

                seen_resolutions.clear()
                with patch.object(_NATIVE, "mdl_distill_material", side_effect=_spy_distill):
                    parsed3 = MdlMaterialParser.resolve_and_parse_shader(resolver, sh, tc, st)
                    res3 = MdlSdkDistiller.distill_to_ir(resolver, parsed3, tc, st, CompiledMaterialIR(), bake_resolution=32)
                self.assertIsNotNone(res3)
                self.assertEqual(seen_resolutions, [32], "Modified MDL source must miss disk cache and re-distill")

                # Changing USD input override also misses distill_*.json and picks up GREEN color
                c_in.Set(Gf.Vec3f(0.05, 0.92, 0.12))
                MdlSdkDistiller._session_distill_cache.clear()
                MdlSdkDistiller._live_class_entries.clear()
                MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
                seen_resolutions.clear()
                with patch.object(_NATIVE, "mdl_distill_material", side_effect=_spy_distill):
                    parsed4 = MdlMaterialParser.resolve_and_parse_shader(resolver, sh, tc, st)
                    res4 = MdlSdkDistiller.distill_to_ir(resolver, parsed4, tc, st, CompiledMaterialIR(), bake_resolution=32)
                self.assertIsNotNone(res4)
                self.assertEqual(seen_resolutions, [32])
                self.assertGreater(float(res4.base_color[1]), 0.75)

    # ------------------------------------------------------------------
    # Phase C: Persistent MDL->PTX cache hit, corruption, invalidation, live arg_block, 8 GB guard
    # ------------------------------------------------------------------
    def test_04_mdl_ptx_disk_cache_hit_corrupt_invalidate_and_live_arg_block(self):
        if not getattr(_NATIVE, "has_mdl_sdk", lambda: False)():
            self.skipTest("MDL SDK disabled")
        if not is_optix_interop_available():
            self.skipTest("OptiX interop not available")

        from usd_composer.renderer.pathtracer import FlatBVHBuilder

        self._vp.makeCurrent()
        self._vp.paintGL()
        r = self._vp.renderer
        pt = self._vp.pathtracer

        with tempfile.TemporaryDirectory() as tmpdir:
            ptx_cache_dir = os.path.join(tmpdir, "ptx_cache")
            bake_dir = os.path.join(tmpdir, "mdl_bakes")
            os.makedirs(ptx_cache_dir, exist_ok=True)
            os.makedirs(bake_dir, exist_ok=True)

            mdl_p = os.path.join(tmpdir, "ptx_live_cache.mdl")

            def _write_mdl(default_green: bool = False):
                with open(mdl_p, "w", encoding="utf-8") as f:
                    extra = " // green_v2" if default_green else ""
                    f.write(
                        f"mdl 1.6;{extra}\n"
                        "import ::df::*;\n"
                        "export material ptx_cached_pbr(\n"
                        "    color diffuse_color = color(0.88f, 0.06f, 0.06f),\n"
                        "    float roughness = 0.45f\n"
                        ") = material(\n"
                        "    surface: material_surface(\n"
                        "        scattering: df::microfacet_ggx_smith_bsdf(\n"
                        "            roughness_u: roughness,\n"
                        "            roughness_v: roughness,\n"
                        "            tint: diffuse_color,\n"
                        "            mode: df::scatter_reflect\n"
                        "        )\n"
                        "    )\n"
                        ");\n"
                    )

            _write_mdl(False)
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            mesh = UsdGeom.Mesh.Define(st, "/World/Quad")
            mesh.CreatePointsAttr([(-1.2, -1.2, 0), (1.2, -1.2, 0), (1.2, 1.2, 0), (-1.2, 1.2, 0)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            )
            mat = UsdShade.Material.Define(st, "/World/MatPtx")
            sh = UsdShade.Shader.Define(st, "/World/MatPtx/MDL")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("ptx_cached_pbr", "mdl")
            in_col = sh.CreateInput("diffuse_color", Sdf.ValueTypeNames.Color3f)
            in_col.Set(Gf.Vec3f(0.92, 0.05, 0.05))
            in_rgh = sh.CreateInput("roughness", Sdf.ValueTypeNames.Float)
            in_rgh.Set(0.45)
            sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            w, h = 128, 128
            pt._ensure_fbos(w, h)
            inv_v, inv_p = _camera_mats(w, h, eye_z=2.0)

            old_ptx_env = os.environ.get("USD_COMPOSER_MDL_PTX_CACHE_DIR")
            os.environ["USD_COMPOSER_MDL_PTX_CACHE_DIR"] = ptx_cache_dir
            try:
                with patch.object(MdlSdkDistiller, "_get_bake_dir", return_value=bake_dir):
                    # Run 1: Cold compile -> cache miss, writes .bin
                    MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
                    MdlSdkDistiller._session_distill_cache.clear()
                    MdlSdkDistiller._live_class_entries.clear()
                    r.rebuild_from_stage(st)
                    r.lighting_mode = "Default Lights"

                    eng1 = OptixPathTracerEngine()
                    try:
                        self.assertTrue(eng1.ensure_initialized())
                        ok1, _ = eng1.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                        self.assertTrue(ok1)
                        self.assertFalse(eng1.last_mdl_ptx_cache_hit, "Cold build must miss PTX cache")
                    finally:
                        eng1.cleanup()

                    bin_files = glob.glob(os.path.join(ptx_cache_dir, "*.bin"))
                    self.assertGreaterEqual(len(bin_files), 1, "Expected persistent MDL PTX .bin cache file")

                    # Run 2: Fresh engine & fresh compile -> MUST hit .bin cache AND support live arg_block update!
                    MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
                    MdlSdkDistiller._session_distill_cache.clear()
                    MdlSdkDistiller._live_class_entries.clear()
                    r.rebuild_from_stage(st)
                    r.lighting_mode = "Default Lights"

                    eng2 = OptixPathTracerEngine()
                    try:
                        self.assertTrue(eng2.ensure_initialized())
                        ok2, _ = eng2.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                        self.assertTrue(ok2)
                        self.assertTrue(eng2.last_mdl_ptx_cache_hit, "Warm run on fresh engine must hit persistent PTX cache")
                        builds_after_warm = eng2.mdl_pipeline_build_count

                        # Update diffuse_color from RED to BLUE -> arg_block must work on cache hit with ZERO rebuilds!
                        in_col.Set(Gf.Vec3f(0.06, 0.14, 0.94))
                        r.rebuild_from_stage(st)
                        ok2b, _ = eng2.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                        self.assertTrue(ok2b)
                        self.assertEqual(eng2.mdl_pipeline_build_count, builds_after_warm)

                        pt.sample_count = 0
                        for _ in range(3):
                            eng2.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.0), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                            pt.sample_count += 2
                        alb = _read_rgba_tex(pt._tex_albedo[0], w, h)
                        mean_alb = alb[44:84, 44:84, :3].mean(axis=(0, 1))
                        self.assertGreater(
                            mean_alb[2],
                            mean_alb[0] * 2.5,
                            f"Live arg_block update failed on warm PTX cache hit: albedo={mean_alb}",
                        )
                    finally:
                        eng2.cleanup()

                    # Run 3: Corrupt .bin cache file -> must safely miss and regenerate without crashing
                    for bf in glob.glob(os.path.join(ptx_cache_dir, "*.bin")):
                        with open(bf, "wb") as f:
                            f.write(b"CORRUPT_HEADER_DATA")
                    eng3 = OptixPathTracerEngine()
                    try:
                        self.assertTrue(eng3.ensure_initialized())
                        ok3, _ = eng3.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                        self.assertTrue(ok3)
                        self.assertFalse(eng3.last_mdl_ptx_cache_hit, "Corrupt .bin must fall back to compile")
                    finally:
                        eng3.cleanup()

                    # Run 4: Modify MDL source -> must invalidate stale .bin cache
                    time.sleep(0.02)
                    _write_mdl(True)
                    MdlMaterialParser._PARSE_MDL_FILE_CACHE.clear()
                    MdlSdkDistiller._session_distill_cache.clear()
                    MdlSdkDistiller._live_class_entries.clear()
                    r.rebuild_from_stage(st)
                    r.lighting_mode = "Default Lights"
                    eng4 = OptixPathTracerEngine()
                    try:
                        self.assertTrue(eng4.ensure_initialized())
                        ok4, _ = eng4.sync_scene(r, r.batches, {"default", "render"}, FlatBVHBuilder)
                        self.assertTrue(ok4)
                        self.assertFalse(eng4.last_mdl_ptx_cache_hit, "Modified .mdl source must invalidate PTX cache")
                    finally:
                        eng4.cleanup()
            finally:
                if old_ptx_env is None:
                    os.environ.pop("USD_COMPOSER_MDL_PTX_CACHE_DIR", None)
                else:
                    os.environ["USD_COMPOSER_MDL_PTX_CACHE_DIR"] = old_ptx_env

        # Also verify 8 GB ReSTIR VRAM guard caps scale below 1.0 when free VRAM is tight at 2591x1192
        with patch(
            "usd_composer.renderer.rtx_optix_engine.get_cuda_mem_info",
            return_value=(2_100 * 1024 * 1024, 8_192 * 1024 * 1024),
        ):
            guard = estimate_rtx_vram_requirement(
                r,
                viewport_size=(2591, 1192),
                enable_restir=True,
                denoiser_mode="auto",
            )
        self.assertLess(guard["recommended_rtx_scale_cap"], 0.85, f"Expected ReSTIR 8GB cap < 0.85, got {guard}")

    # ------------------------------------------------------------------
    # Phase B: Packed Shadow & Translucent C++ Batching + Fast Draft
    # ------------------------------------------------------------------
    def test_05_shadow_and_translucent_batching_and_draft_perf(self):
        self._vp.makeCurrent()
        ren = self._vp.renderer
        self._vp.resize(640, 480)
        self._app.processEvents()
        self._vp.makeCurrent()

        with tempfile.TemporaryDirectory() as tmpdir:
            st = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            UsdGeom.Xform.Define(st, "/World")
            UsdGeom.Xform.Define(st, "/World/Protos")
            UsdGeom.Xform.Define(st, "/World/Instancers")
            UsdGeom.Xform.Define(st, "/World/Windows")

            # Directional light with shadow casting enabled
            sun = UsdLux.DistantLight.Define(st, "/World/Sun")
            sun.CreateIntensityAttr(3.0)
            UsdLux.ShadowAPI.Apply(sun.GetPrim()).CreateShadowEnableAttr(True)
            UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-45.0, 30.0, 0.0))

            # Opaque ground plane
            gnd = UsdGeom.Mesh.Define(st, "/World/Ground")
            gnd.CreatePointsAttr([(-20, 0, -20), (20, 0, -20), (20, 0, 20), (-20, 0, 20)])
            gnd.CreateFaceVertexCountsAttr([4])
            gnd.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            gnd.CreateNormalsAttr([(0, 1, 0)] * 4)

            # 8 shared prototypes rendered via 500 PointInstancers (500 instancers x 2 instances = 1000)
            proto_paths = []
            for pi in range(8):
                pm = UsdGeom.Mesh.Define(st, f"/World/Protos/P_{pi}")
                pm.CreatePointsAttr([(-0.2, 0, -0.2), (0.2, 0, -0.2), (0.2, 1.0, 0.2), (-0.2, 1.0, 0.2)])
                pm.CreateFaceVertexCountsAttr([4])
                pm.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                pm.CreateNormalsAttr([(0, 0, 1)] * 4)
                proto_paths.append(pm.GetPath())

            for ii in range(500):
                inst = UsdGeom.PointInstancer.Define(st, f"/World/Instancers/PI_{ii:03d}")
                inst.CreatePrototypesRel().SetTargets([proto_paths[ii % len(proto_paths)]])
                inst.CreateProtoIndicesAttr([0, 0])
                gx = float((ii % 25) - 12) * 0.9
                gz = float((ii // 25) - 10) * 0.9
                inst.CreatePositionsAttr([Gf.Vec3f(gx, 0.0, gz), Gf.Vec3f(gx + 0.3, 0.0, gz + 0.3)])

            # 197 translucent glass windows (UsdPreviewSurface opacity=0.35 thin_walled)
            glass_mat = UsdShade.Material.Define(st, "/World/GlassMat")
            gsh = UsdShade.Shader.Define(st, "/World/GlassMat/S")
            gsh.CreateIdAttr("UsdPreviewSurface")
            gsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.6, 0.85, 0.95))
            gsh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.35)
            gsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
            glass_mat.CreateSurfaceOutput().ConnectToSource(gsh.ConnectableAPI(), "surface")

            for wi in range(197):
                wm = UsdGeom.Mesh.Define(st, f"/World/Windows/Win_{wi:03d}")
                wx = float((wi % 20) - 10) * 0.8
                wz = float((wi // 20) - 5) * 1.2
                wm.CreatePointsAttr([(wx - 0.3, 0.1, wz), (wx + 0.3, 0.1, wz), (wx + 0.3, 1.5, wz), (wx - 0.3, 1.5, wz)])
                wm.CreateFaceVertexCountsAttr([4])
                wm.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                wm.CreateNormalsAttr([(0, 0, 1)] * 4)
                UsdShade.MaterialBindingAPI.Apply(wm.GetPrim()).Bind(glass_mat)

            self._vp.set_stage(st)
            ren.apply_quality_preset("High")
            ren.lighting_mode = "Scene Lights"
            ren.enable_shadows = True
            self._vp.paintGL()
            GL.glFinish()

            # Force shadow atlas rebuild on a clean frame and count shadow + translucent GL draw calls
            shadow_prog = int(getattr(ren.shadow_shader, "program", 0) or getattr(ren.shadow_shader, "_prog", 0))
            translucent_prog = int(getattr(ren.hdr_translucent_shader, "program", 0) or getattr(ren.hdr_translucent_shader, "_prog", 0))
            backdepth_prog = int(getattr(ren.refract_backdepth_shader, "program", 0) or getattr(ren.refract_backdepth_shader, "_prog", 0))

            counts = {"shadow_draws": 0, "translucent_gl_calls": 0, "backdepth_gl_calls": 0}
            active_prog = {"p": 0}

            orig_use = GL.glUseProgram
            orig_da = GL.glDrawArrays
            orig_mda = GL.glMultiDrawArrays
            orig_mdai = GL.glMultiDrawArraysIndirect
            orig_bt = _NATIVE.gl_batch_draw_translucent
            orig_bti = _NATIVE.gl_batch_draw_translucent_instanced

            def _rec_draw():
                p = active_prog["p"]
                if p and p == shadow_prog:
                    counts["shadow_draws"] += 1
                elif p and p == translucent_prog:
                    counts["translucent_gl_calls"] += 1
                elif p and p == backdepth_prog:
                    counts["backdepth_gl_calls"] += 1

            def _wrap_use(p):
                active_prog["p"] = int(p or 0)
                return orig_use(p)

            def _wrap_da(*a, **kw):
                _rec_draw()
                return orig_da(*a, **kw)

            def _wrap_mda(*a, **kw):
                _rec_draw()
                return orig_mda(*a, **kw)

            def _wrap_mdai(*a, **kw):
                _rec_draw()
                return orig_mdai(*a, **kw)

            def _wrap_bt(*a, **kw):
                counts["translucent_gl_calls"] += 1
                return orig_bt(*a, **kw)

            def _wrap_bti(*a, **kw):
                counts["translucent_gl_calls"] += 1
                return orig_bti(*a, **kw)

            try:
                GL.glUseProgram = _wrap_use
                GL.glDrawArrays = _wrap_da
                GL.glMultiDrawArrays = _wrap_mda
                GL.glMultiDrawArraysIndirect = _wrap_mdai
                _NATIVE.gl_batch_draw_translucent = _wrap_bt
                _NATIVE.gl_batch_draw_translucent_instanced = _wrap_bti

                ren._shadow_cache_sig = None
                ren._shadow_cache_result = None
                ren._shadow_last_sig = None
                ren._shadow_last_result = None
                self._vp.paintGL()
                GL.glFinish()
            finally:
                GL.glUseProgram = orig_use
                GL.glDrawArrays = orig_da
                GL.glMultiDrawArrays = orig_mda
                GL.glMultiDrawArraysIndirect = orig_mdai
                _NATIVE.gl_batch_draw_translucent = orig_bt
                _NATIVE.gl_batch_draw_translucent_instanced = orig_bti

            total_st_draws = counts["shadow_draws"] + counts["translucent_gl_calls"] + counts["backdepth_gl_calls"]
            self.assertGreater(counts["shadow_draws"], 0, f"Shadow pass should have executed: {counts}")
            self.assertLess(
                total_st_draws,
                30,
                f"Expected packed Shadow+Translucent draw calls < 30, got {counts}",
            )

            # Verify Headlight shadow cache hits on stationary frame (Phase B.2)
            ren.lighting_mode = "Headlight"
            ren._shadow_cache_sig = None
            ren._shadow_cache_result = None
            hits_before = getattr(ren, "_shadow_cache_hits", 0)
            self._vp.paintGL()
            GL.glFinish()
            self._vp.paintGL()
            GL.glFinish()
            self.assertGreater(
                getattr(ren, "_shadow_cache_hits", 0),
                hits_before,
                "Headlight stationary frame 2 must hit shadow cache",
            )
            ren.lighting_mode = "Scene Lights"

            # Time High vs Draft GPU+CPU frame times
            def _measure_preset(preset: str) -> float:
                ren.apply_quality_preset(preset)
                self._vp.paintGL()
                GL.glFinish()
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    self._vp.paintGL()
                    GL.glFinish()
                    times.append((time.perf_counter() - t0) * 1000.0)
                return float(np.median(times))

            high_ms = _measure_preset("High")
            draft_ms = _measure_preset("Draft")
            self.assertLess(
                draft_ms,
                high_ms,
                f"Draft preset ({draft_ms:.2f} ms) should be faster than High ({high_ms:.2f} ms)",
            )
            print(
                f"[BIM Perf B] draws={counts} (total={total_st_draws} < 30) | "
                f"High={high_ms:.2f} ms | Draft={draft_ms:.2f} ms"
            )

    # ------------------------------------------------------------------
    # Phase D: SceneGraphTree chunked paging (> 1,000 children -> 500 + Show more)
    # ------------------------------------------------------------------
    def test_06_outliner_chunked_paging_select_and_filter(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Looks")
        for i in range(1500):
            UsdShade.Material.Define(stage, f"/Looks/Mat_{i:04d}")

        tree = SceneGraphTree()
        try:
            t0 = time.perf_counter()
            tree.set_stage(stage)
            set_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(set_ms, 500.0)

            root_it = tree.tree.topLevelItem(0)
            root_it.setExpanded(True)
            looks_it = tree._prim_items_map["/Looks"]
            t1 = time.perf_counter()
            looks_it.setExpanded(True)
            expand_ms = (time.perf_counter() - t1) * 1000.0

            # Initially 500 materialized children + 1 Show more sentinel = 501
            self.assertEqual(looks_it.childCount(), 501)
            sm_item = tree._find_show_more_item(looks_it)
            self.assertIsNotNone(sm_item)
            self.assertIn("501-1000 of 1500", sm_item.text(0))
            self.assertLess(expand_ms, 1000.0)

            # Selecting an unmaterialized child at offset > 1400 works on demand without loading all 1500
            tree.select_prims(["/Looks/Mat_1450"])
            self.assertEqual(tree.get_selected_prims(), ["/Looks/Mat_1450"])
            self.assertIn("/Looks/Mat_1450", tree._prim_items_map)

            # Search filter finds unmaterialized prims across paged siblings, then clearing restores Show more
            tree.search_edit.setText("Mat_1495")
            tree._apply_filter()
            self.assertIn("/Looks/Mat_1495", tree._prim_items_map)
            m1495_it = tree._prim_items_map["/Looks/Mat_1495"]
            self.assertFalse(m1495_it.isHidden())

            tree.search_edit.setText("")
            tree._apply_filter()
            self.assertFalse(sm_item.isHidden())

            # Click Show more -> page 2 (1000+), click again -> remaining up to 1500, removing Show more
            tree._on_item_clicked(sm_item, 0)
            self.assertIsNotNone(tree._find_show_more_item(looks_it))
            self.assertIn("1001-1500 of 1500", sm_item.text(0))

            tree._on_item_clicked(sm_item, 0)
            self.assertIsNone(tree._find_show_more_item(looks_it))
            self.assertEqual(looks_it.childCount(), 1500)
            print(f"[BIM Perf D] collapsed={set_ms:.1f}ms | expand_1500_chunked={expand_ms:.1f}ms")
        finally:
            tree.close()
            tree.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


if __name__ == "__main__":
    unittest.main()
