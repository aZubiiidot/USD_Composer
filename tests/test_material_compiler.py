"""Tests for Minifázis 3.2: Unified MaterialX / OpenPBR Shader IR Compiler."""

import unittest
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf

from usd_composer.renderer.material_compiler import CompiledMaterialIR, MaterialCompiler
from usd_composer.renderer.pathtracer import FlatBVHBuilder
from usd_composer.renderer.tlas_builder import TwoLevelBVHBuilder
from usd_composer.renderer.pipeline import UsdStageGLRenderer


class TestMaterialCompiler(unittest.TestCase):
    def test_openpbr_nodegraph_coat_emission_sss_and_unified_mat9(self):
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/ShaderCube")

        mat = UsdShade.Material.Define(stage, "/World/Materials/OpenPBRMat")
        surf = UsdShade.Shader.Define(stage, "/World/Materials/OpenPBRMat/OpenPBRSurface")
        surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
        surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.4, 0.2, 0.1))
        surf.CreateInput("base_weight", Sdf.ValueTypeNames.Float).Set(0.5)
        surf.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        surf.CreateInput("base_metalness", Sdf.ValueTypeNames.Float).Set(0.25)
        surf.CreateInput("specular_ior", Sdf.ValueTypeNames.Float).Set(1.6)
        surf.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(0.8)
        surf.CreateInput("coat_roughness", Sdf.ValueTypeNames.Float).Set(0.05)
        surf.CreateInput("coat_ior", Sdf.ValueTypeNames.Float).Set(1.7)
        surf.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.6, 0.9))
        surf.CreateInput("emission_luminance", Sdf.ValueTypeNames.Float).Set(3.5)
        surf.CreateInput("subsurface_weight", Sdf.ValueTypeNames.Float).Set(0.6)
        surf.CreateInput("subsurface_radius", Sdf.ValueTypeNames.Float).Set(0.5)
        surf.CreateInput("subsurface_radius_scale", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.4, 0.2))

        nmap = UsdShade.Shader.Define(stage, "/World/Materials/OpenPBRMat/NormalMap")
        nmap.CreateIdAttr("ND_normalmap_vector3")
        nmap.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.65)
        nmap_out = nmap.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)
        surf.CreateInput("geometry_normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(nmap_out)

        mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI(cube).Apply(cube.GetPrim()).Bind(mat)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 0.0)
        self.assertEqual(len(renderer.batches), 1)
        b = renderer.batches[0]

        ir = b.material_ir
        self.assertIsInstance(ir, CompiledMaterialIR)
        self.assertEqual(ir.shader_model, "openpbr")
        self.assertAlmostEqual(ir.base_weight, 0.5, places=4)
        self.assertAlmostEqual(b.base_color[0], 0.2, places=4)
        self.assertAlmostEqual(b.metallic, 0.25, places=4)
        self.assertAlmostEqual(b.ior, 1.6, places=4)
        self.assertAlmostEqual(b.normal_scale, 0.65, places=4)
        self.assertAlmostEqual(b.coat_weight, 0.8, places=4)
        self.assertAlmostEqual(b.coat_roughness, 0.05, places=4)
        self.assertAlmostEqual(b.coat_ior, 1.7, places=4)
        self.assertAlmostEqual(b.emission_weight, 3.5, places=4)
        self.assertAlmostEqual(b.emission_color[1], 0.6, places=4)
        self.assertAlmostEqual(b.subsurface, 0.6, places=4)
        self.assertAlmostEqual(b.subsurface_radius[1], 0.2, places=4)

        # FlatBVHBuilder and TwoLevelBVHBuilder must pack identical mats9 via CompiledMaterialIR
        res_flat = FlatBVHBuilder.build(renderer.batches, renderer.active_purposes, include_uvs=True, exclude_proxy=True)
        res_tlas = TwoLevelBVHBuilder.build(FlatBVHBuilder, renderer.batches, renderer.active_purposes, exclude_proxy=True)
        self.assertEqual(res_flat[4].shape, res_tlas[4].shape)
        # Reordered triangles share identical material rows per triangle
        np.testing.assert_allclose(res_flat[4][:9], ir.to_mat9(), atol=1e-5)
        np.testing.assert_allclose(res_tlas[4][:9], ir.to_mat9(), atol=1e-5)

    def test_usdpreviewsurface_dielectric_glass_and_clearcoat(self):
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/World/GlassCube")
        mat = UsdShade.Material.Define(stage, "/World/Materials/GlassMat")
        sh = UsdShade.Shader.Define(stage, "/World/Materials/GlassMat/Preview")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.95, 1.0))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.2)
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.52)
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.9)
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.08)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(cube).Apply(cube.GetPrim()).Bind(mat)

        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, 0.0)
        b = renderer.batches[0]
        self.assertEqual(b.material_ir.shader_model, "usd_preview_surface")
        self.assertAlmostEqual(b.transmission, 0.8, places=4)
        self.assertAlmostEqual(b.opacity, 1.0, places=4)
        self.assertAlmostEqual(b.ior, 1.52, places=4)
        self.assertAlmostEqual(b.coat_weight, 0.9, places=4)
        self.assertAlmostEqual(b.coat_roughness, 0.08, places=4)


if __name__ == "__main__":
    unittest.main()
