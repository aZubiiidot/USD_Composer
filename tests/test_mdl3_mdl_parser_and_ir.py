"""MDL-3 verification tests: Layer-1 MDL parser, OmniPBR/OmniGlass IR, boolean gates, and Davinci stage compilation."""

from __future__ import annotations

import os
import tempfile
import unittest

os.environ.setdefault("PXR_USDC_EMIT_DEPRECATION_WARNINGS", "0")

from pxr import Usd, UsdShade, Sdf, Gf

from usd_composer.renderer.mdl_parser import MdlMaterialParser
from usd_composer.renderer.prim_extractors import MaterialResolver
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.renderer.pipeline import UsdStageGLRenderer


class TestMDL3ParserAndIR(unittest.TestCase):
    def test_01_davinci_bookopen_omnipbr_mdl(self):
        st = Usd.Stage.Open("assets/Davinci/BookOpen/BookOpen.usd")
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(st, 0.0)
        batches = [b for b in renderer.batches if b.purpose != "proxy"]
        self.assertGreaterEqual(len(batches), 4)
        for b in batches:
            self.assertIsNotNone(b.diffuse_tex_path, f"{b.prim_path} missing diffuse_tex_path")
            self.assertIn("render", b.diffuse_tex_path.lower().replace("\\", "/"))
            self.assertIsNotNone(b.normal_tex_path)
            self.assertTrue(b.flip_tangent_v, f"{b.prim_path} should preserve flip_tangent_v=True")
            # metallic_texture_influence == 0.0 in BookOpen -> must NOT bind metallic texture
            self.assertIsNone(b.metallic_tex_path)
            self.assertAlmostEqual(b.metallic, 0.0, places=4)
            # BookOpen_MDL has const=0.5, inf=0.9 -> (0.05, 0.95); BookOpenB_MDL has const=1.0, inf=0.5 -> (0.5, 1.0)
            self.assertIn(round(b.rough_remap[2], 2), (0.05, 0.5))
            self.assertAlmostEqual(b.rough_remap[3] - b.rough_remap[2], 0.9 if b.rough_remap[2] < 0.2 else 0.5, places=4)
            # enable_emission=False despite emissive_intensity=40.0
            self.assertAlmostEqual(b.emission_weight, 0.0, places=5)
            self.assertIsNone(b.emission_tex_path)

    def test_02_davinci_candled_mdl_wrapper_and_emission_gate(self):
        st = Usd.Stage.Open("assets/Davinci/CandleD/CandleD.usd")
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(st, 0.0)
        batches = [b for b in renderer.batches if b.purpose != "proxy"]
        self.assertEqual(len(batches), 1)
        b = batches[0]
        self.assertIsNotNone(b.diffuse_tex_path)
        self.assertTrue(os.path.exists(b.diffuse_tex_path))
        self.assertIsNotNone(b.roughness_tex_path)
        self.assertIsNotNone(b.metallic_tex_path)
        self.assertIsNotNone(b.normal_tex_path)
        self.assertTrue(b.flip_tangent_v)
        # Critical boolean gate: enable_emission=false even though Candles_MDL.mdl has 250.f + Candles_emissive
        self.assertAlmostEqual(b.emission_weight, 0.0, places=5)
        self.assertIsNone(b.emission_tex_path)

    def test_03_davinci_globe_mdl_bump_override(self):
        st = Usd.Stage.Open("assets/Davinci/Globe/Globe.usd")
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(st, 0.0)
        batches = [b for b in renderer.batches if b.purpose != "proxy"]
        self.assertEqual(len(batches), 13)
        for b in batches:
            self.assertIsNotNone(b.diffuse_tex_path)
            self.assertIsNotNone(b.roughness_tex_path)
            self.assertIsNotNone(b.metallic_tex_path)
            self.assertIsNotNone(b.normal_tex_path)
            # USD authored bump_factor = 0.5 override over Globe_MDL.mdl (1.f)
            self.assertAlmostEqual(b.normal_scale, 0.5, places=4)
            self.assertAlmostEqual(b.emission_weight, 0.0, places=5)

    def test_04_davinci_hourglass_omniglass_metal_sand(self):
        st = Usd.Stage.Open("assets/Davinci/Hourglass/Hourglass.usd")
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(st, 0.0)
        batches = [b for b in renderer.batches if b.purpose != "proxy"]
        self.assertEqual(len(batches), 17)
        glass_batches = [b for b in batches if b.transmission > 0.5]
        self.assertGreaterEqual(len(glass_batches), 1, "Hourglass glass prims should resolve OmniGlass transmission=1")
        for gb in glass_batches:
            self.assertAlmostEqual(gb.transmission, 1.0, places=4)
            self.assertAlmostEqual(gb.ior, 1.491, places=3)
            self.assertAlmostEqual(gb.transmission_depth, 0.001, places=5)
            self.assertFalse(gb.thin_walled)
            self.assertIsNotNone(gb.roughness_tex_path)
            self.assertIsNotNone(gb.normal_tex_path)

        opaque_batches = [b for b in batches if b.transmission <= 0.1]
        self.assertGreater(len(opaque_batches), 0)
        for ob in opaque_batches:
            self.assertIsNotNone(ob.diffuse_tex_path)
            self.assertIsNotNone(ob.metallic_tex_path)

    def test_05_mdl_orm_emission_opacity_and_uv_transform(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tex_p = os.path.join(tmpdir, "orm.png")
            em_p = os.path.join(tmpdir, "em.png")
            op_p = os.path.join(tmpdir, "op.png")
            for p in (tex_p, em_p, op_p):
                with open(p, "wb") as f:
                    f.write(b"stub")

            mdl_p = os.path.join(tmpdir, "CustomORM.mdl")
            with open(mdl_p, "w", encoding="utf-8") as f:
                f.write(
                    '''mdl 1.7;
import ::OmniPBR::OmniPBR;
import ::tex::gamma_mode;
export material CustomORM(*) = OmniPBR::OmniPBR(
    diffuse_color_constant: color(0.4f, 0.5f, 0.6f),
    diffuse_tint: color(0.5f, 1.0f, 1.0f),
    enable_ORM_texture: true,
    ORM_texture: texture_2d("./orm.png", ::tex::gamma_linear),
    reflection_roughness_constant: 0.2f,
    reflection_roughness_texture_influence: 1.0f,
    metallic_texture_influence: 1.0f,
    enable_emission: true,
    emissive_color_texture: texture_2d("./em.png", ::tex::gamma_srgb),
    emissive_intensity: 12.5f,
    enable_opacity: true,
    enable_opacity_texture: true,
    opacity_texture: texture_2d("./op.png", ::tex::gamma_linear),
    opacity_threshold: 0.5f,
    flip_tangent_v: false,
    texture_translate: float2(0.25f, -0.5f),
    texture_rotate: 45.0f,
    texture_scale: float2(2.0f, 3.0f)
);
'''
                )

            st = Usd.Stage.CreateInMemory()
            mesh = st.DefinePrim("/World/Card", "Mesh")
            mat = UsdShade.Material.Define(st, "/World/M")
            sh = UsdShade.Shader.Define(st, "/World/M/S")
            sh.SetSourceAsset(Sdf.AssetPath(mdl_p), "mdl")
            sh.SetSourceAssetSubIdentifier("CustomORM", "mdl")
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)

            ir = MaterialCompiler.compile_prim(MaterialResolver(), mesh, Usd.TimeCode.Default(), st)
            self.assertTrue(ir.enable_orm_texture)
            self.assertEqual(os.path.normpath(ir.orm_tex_path), os.path.normpath(tex_p))
            self.assertEqual(os.path.normpath(ir.roughness_tex_path), os.path.normpath(tex_p))
            self.assertEqual(os.path.normpath(ir.metallic_tex_path), os.path.normpath(tex_p))
            self.assertAlmostEqual(ir.base_color[0], 0.2, places=4)
            self.assertAlmostEqual(ir.emission_weight, 12.5, places=4)
            self.assertEqual(os.path.normpath(ir.emission_tex_path), os.path.normpath(em_p))
            self.assertTrue(ir.alpha_cutout)
            self.assertEqual(os.path.normpath(ir.opacity_tex_path), os.path.normpath(op_p))
            self.assertFalse(ir.flip_tangent_v)
            self.assertEqual(ir.uv_translate, (0.25, -0.5))
            self.assertAlmostEqual(ir.uv_rotate, 45.0, places=4)
            self.assertEqual(ir.uv_scale, (2.0, 3.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
