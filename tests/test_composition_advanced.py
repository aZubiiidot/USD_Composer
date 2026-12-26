"""Tests for Phase 2.5: Indexed UVs, <UDIM>, wildcard prim patterns, and Solaris LOP composition nodes."""

import tempfile
import unittest
from pathlib import Path
from pxr import Usd, UsdGeom

from usd_composer.core.evaluator import Evaluator
from usd_composer.core.graph import NodeGraph
from usd_composer.core.prim_pattern import resolve_prim_patterns
from usd_composer.nodes import NodeRegistry, discover_nodes
from usd_composer.renderer import UsdStageGLRenderer
from usd_composer.renderer.prim_extractors import MaterialResolver


class TestCompositionAdvanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover_nodes()

    def test_indexed_uvs_on_human_female(self):
        hf_path = Path(__file__).resolve().parent.parent / "assets" / "HumanFemale" / "HumanFemale.walk.usd"
        if not hf_path.exists():
            self.skipTest("HumanFemale/HumanFemale.walk.usd not present")

        stage = Usd.Stage.Open(str(hf_path))
        renderer = UsdStageGLRenderer()
        renderer.rebuild_from_stage(stage, time_code=101.0)
        skirt = next(
            b for b in renderer.batches
            if b.prim_path == "/HumanFemale_Group/KidThinSkirt/Geom/Render/SkirtRenderMesh_sbdv"
        )
        # Indexed primvars:st (3146 unique -> 17400 faceVarying) must NOT fall back to planar UVs
        self.assertEqual(len(skirt.uvs), len(skirt.vertices))
        self.assertGreater(float(skirt.uvs[:, 0].max()), 0.0)
        self.assertLessEqual(float(skirt.uvs[:, 0].max()), 1.5)

    def test_udim_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            tile = Path(tmp) / "tex.1001.png"
            tile.write_bytes(b"png")
            mr = MaterialResolver()
            resolved = mr._resolve_asset_path(None, str(Path(tmp) / "tex.<UDIM>.png"))
            self.assertEqual(Path(resolved), tile)

    def test_wildcard_patterns_and_new_nodes(self):
        asset_path = Path(__file__).resolve().parent.parent / "assets" / "test_composition_advanced.usda"
        if not asset_path.exists():
            self.skipTest("assets/test_composition_advanced.usda not present")
        stage_in = Usd.Stage.Open(str(asset_path))

        # Pattern resolution
        boxes = resolve_prim_patterns(stage_in, "/World/Props/Box_*")
        self.assertEqual(len(boxes), 4)
        cubes = resolve_prim_patterns(stage_in, "/World/**/%type:Cube")
        self.assertEqual(len(cubes), 4)
        gprims = resolve_prim_patterns(stage_in, "/World/**/%type:Gprim")
        self.assertEqual(len(gprims), 4)

        # Node graph pipeline: Sublayer -> Transform(wildcard) -> VariantBlock -> Prune -> Collection -> Inherits -> Specializes
        graph = NodeGraph()
        sub = NodeRegistry.create("sublayer")
        sub.set_param_value("file_path", str(asset_path))
        sub.set_param_value("position", "Bottom (Weakest)")
        xf = NodeRegistry.create("transform")
        xf.set_param_value("prim_path", "/World/Props/Box_*")
        xf.set_param_value("translate", [0.0, 2.0, 0.0])

        vb = NodeRegistry.create("set_variant")
        vb.set_param_value(
            "variants",
            [
                {"prim_path": "/World/Props/Box_01", "variant_set": "look", "variant_name": "gold"},
                {"prim_path": "/World/Props/Box_02", "variant_set": "look", "variant_name": "gold"},
                # Invalid variant_name should gracefully fall back to default ('blue')
                {"prim_path": "/World/Props/Box_03", "variant_set": "look", "variant_name": "nonexistent_var"},
            ],
        )

        prune = NodeRegistry.create("prune")
        prune.set_param_value("prim_pattern", "/World/Props/Box_04")
        prune.set_param_value("method", "Deactivate")

        col = NodeRegistry.create("collection")
        col.set_param_value("prim_path", "/collections")
        col.set_param_value(
            "collections",
            [
                {
                    "enabled": True,
                    "collection_name": "active_boxes",
                    "primitives": "/World/Props/Box_*",
                    "expansion_rule": "explicitOnly",
                    "use_path_expression": False,
                    "add_exclusions": True,
                    "exclude_primitives": "/World/GoodbyWorld",
                }
            ],
        )

        inh = NodeRegistry.create("inherits")
        inh.set_param_value("prim_path", "/World/Props/Box_01")
        inh.set_param_value("inherit_path", "/_class_prop")

        spec = NodeRegistry.create("specializes")
        spec.set_param_value("prim_path", "/World/Props/Box_02")
        spec.set_param_value("specialize_path", "/_base_prop")

        pm = NodeRegistry.create("payload_manager")
        pm.set_param_value("action", "Load All")

        nodes = [sub, xf, vb, prune, col, inh, spec, pm]
        for n in nodes:
            self.assertIsNotNone(n)
            graph.add_node(n)
        for a, b in zip(nodes, nodes[1:]):
            graph.connect(a.id, "output", b.id, "input")

        stage_out = Evaluator(graph).evaluate_to_node(pm.id, time_code=1.0)
        self.assertIsNotNone(stage_out)

        # Box_04 pruned (inactive)
        self.assertFalse(stage_out.GetPrimAtPath("/World/Props/Box_04").IsActive())
        # Box_01 and Box_02 switched to gold; Box_03 fell back to default ('blue')
        self.assertEqual(
            stage_out.GetPrimAtPath("/World/Props/Box_01").GetVariantSets().GetVariantSelection("look"),
            "gold",
        )
        self.assertEqual(
            stage_out.GetPrimAtPath("/World/Props/Box_02").GetVariantSets().GetVariantSelection("look"),
            "gold",
        )
        self.assertEqual(
            stage_out.GetPrimAtPath("/World/Props/Box_03").GetVariantSets().GetVariantSelection("look"),
            "blue",
        )

        # Verify Multiparm UI dropdown auto-population
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.parameters.multiparm_widget import SetVariantMultiparmWidget

        _app = QApplication.instance() or QApplication([])
        widget = SetVariantMultiparmWidget(
            entries=[{"prim_path": "/World/Props/Box_01", "variant_set": "look", "variant_name": "gold"}],
            node=vb,
            param=vb.parameters["variants"],
        )
        self.assertEqual(len(widget._rows), 1)
        row0 = widget._rows[0]
        self.assertEqual([row0.vset_combo.itemText(i) for i in range(row0.vset_combo.count())], ["look"])
        self.assertEqual([row0.vname_combo.itemText(i) for i in range(row0.vname_combo.count())], ["blue", "gold"])

        # Empty/invalid prim path yields empty dropdowns
        widget.add_entry()
        self.assertEqual(len(widget._rows), 2)
        self.assertEqual(widget._rows[1].vset_combo.count(), 0)
        self.assertEqual(widget._rows[1].vname_combo.count(), 0)
        # Collection authored as 'def' (not 'over'), explicitOnly, includes expanded, excludes explicit path
        from pxr import Sdf
        col_prim = stage_out.GetPrimAtPath("/collections")
        self.assertEqual(col_prim.GetSpecifier(), Sdf.SpecifierDef)
        col_api = Usd.CollectionAPI.Get(col_prim, "active_boxes")
        self.assertTrue(bool(col_api))
        self.assertEqual(col_api.GetExpansionRuleAttr().Get(), "explicitOnly")
        self.assertGreaterEqual(len(col_api.GetIncludesRel().GetTargets()), 3)
        self.assertEqual(
            [str(p) for p in col_api.GetExcludesRel().GetTargets()],
            ["/World/GoodbyWorld"],
        )

        # Downstream TransformNode targeting the collection via /collections.collection:active_boxes and %collection:active_boxes
        self.assertGreaterEqual(len(resolve_prim_patterns(stage_out, "/collections.collection:active_boxes")), 3)
        self.assertGreaterEqual(len(resolve_prim_patterns(stage_out, "%collection:active_boxes")), 3)

        # %kind: resolution (component & model hierarchy)
        Usd.ModelAPI(stage_out.GetPrimAtPath("/World/Props/Box_01")).SetKind("component")
        Usd.ModelAPI(stage_out.GetPrimAtPath("/World/Props")).SetKind("assembly")
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage_out, "%kind:component")],
            ["/World/Props/Box_01"],
        )
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage_out, "%kind:assembly")],
            ["/World/Props"],
        )
        model_prims = {p.GetPath().pathString for p in resolve_prim_patterns(stage_out, "/World/**/%kind:model")}
        self.assertIn("/World/Props/Box_01", model_prims)
        self.assertIn("/World/Props", model_prims)
        # Inherits & Specializes authored
        self.assertTrue(stage_out.GetPrimAtPath("/World/Props/Box_01").HasAuthoredInherits())
        self.assertTrue(stage_out.GetPrimAtPath("/World/Props/Box_02").HasAuthoredSpecializes())

    def test_upstream_bypass_propagation_and_root_bypass(self):
        graph = NodeGraph()
        cube = NodeRegistry.create("cube")
        xf = NodeRegistry.create("transform")
        cfg = NodeRegistry.create("configure_primitive")
        xf.set_param_value("prim_path", "/cube")
        xf.set_param_value("translate", [5.0, 0.0, 0.0])
        cfg.set_param_value("prim_path", "/cube")
        cfg.set_param_value("set_kind", False)
        cfg.set_param_value("set_transform", False)

        graph.add_node(cube)
        graph.add_node(xf)
        graph.add_node(cfg)
        graph.connect(cube.id, "output", xf.id, "input")
        graph.connect(xf.id, "output", cfg.id, "input")

        ev = Evaluator(graph)
        st1 = ev.evaluate_to_node(cfg.id, time_code=1.0)
        t1 = UsdGeom.Xformable(st1.GetPrimAtPath("/cube")).ComputeLocalToWorldTransform(1.0).ExtractTranslation()
        self.assertAlmostEqual(float(t1[0]), 5.0, places=3)

        # Bypass upstream TransformNode and propagate dirty downstream (as NodeItem does)
        xf.bypass_flag = True
        graph._mark_node_and_downstream_dirty(xf.id)
        st2 = ev.evaluate_to_node(cfg.id, time_code=1.0)
        t2 = UsdGeom.Xformable(st2.GetPrimAtPath("/cube")).ComputeLocalToWorldTransform(1.0).ExtractTranslation()
        self.assertAlmostEqual(float(t2[0]), 0.0, places=3)

        # Bypass root CubeNode -> stage_cache invalidated, evaluates to None
        cube.bypass_flag = True
        graph._mark_node_and_downstream_dirty(cube.id)
        st3 = ev.evaluate_to_node(cfg.id, time_code=1.0)
        self.assertIsNone(st3)

    def test_solaris_patterns_and_typehelper(self):
        import shutil
        from usd_composer.ui.parameters.expression_completer import compute_pattern_completions

        asset_path = Path(__file__).resolve().parent.parent / "assets" / "test_composition_advanced.usda"
        if not asset_path.exists():
            self.skipTest("assets/test_composition_advanced.usda not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_usd = Path(tmp) / "test_copy.usda"
            shutil.copy2(asset_path, tmp_usd)
            stage = Usd.Stage.Open(str(tmp_usd))
            self._run_solaris_patterns_and_typehelper_checks(stage, compute_pattern_completions)

    def _run_solaris_patterns_and_typehelper_checks(self, stage, compute_pattern_completions):
        Usd.ModelAPI(stage.GetPrimAtPath("/World/Props/Box_01")).SetKind("component")
        Usd.ModelAPI(stage.GetPrimAtPath("/World/Props/Box_02")).SetKind("component")
        col = Usd.CollectionAPI.Apply(stage.DefinePrim("/collections"), "Hello")
        col.GetIncludesRel().SetTargets([stage.GetPrimAtPath("/World/Props/Box_01").GetPath()])

        # Set operators: &, -, (), braces, brackets
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "/World/Props/Box_* & %kind:component")],
            ["/World/Props/Box_01", "/World/Props/Box_02"],
        )
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "/World/Props/Box_0[1-3] - /World/Props/Box_02")],
            ["/World/Props/Box_01", "/World/Props/Box_03"],
        )
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "/World/Props/{Box_01,Box_04}")],
            ["/World/Props/Box_01", "/World/Props/Box_04"],
        )
        # Hierarchy & schema selectors
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "%children(/World/Props) & %variant(look=blue)")],
            ["/World/Props/Box_01", "/World/Props/Box_02", "/World/Props/Box_03", "/World/Props/Box_04"],
        )
        self.assertEqual(
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "%descendants(/World/Props) & %type:Cube")],
            [f"/World/Props/Box_{i:02d}/Mesh" for i in range(1, 5)],
        )
        self.assertIn(
            "/collections",
            [p.GetPath().pathString for p in resolve_prim_patterns(stage, "%applies(CollectionAPI)")],
        )

        # TypeHelper context-aware completions
        res_pct = compute_pattern_completions("%", stage)
        self.assertIsNotNone(res_pct)
        self.assertTrue(any(ins == "%kind:" for ins, _ in res_pct[1]))

        res_kind = compute_pattern_completions("%kind:", stage)
        self.assertIsNotNone(res_kind)
        self.assertIn(("component", "component"), res_kind[1])

        res_dot = compute_pattern_completions("/collections.", stage)
        self.assertIsNotNone(res_dot)
        self.assertTrue(any(ins == ".collection:Hello" for ins, _ in res_dot[1]))

        res_col = compute_pattern_completions("/collections.collection:", stage)
        self.assertIsNotNone(res_col)
        self.assertEqual(res_col[1], [("Hello", "Hello")])


if __name__ == "__main__":
    unittest.main()
