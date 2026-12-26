"""Phase 4C tests: LOP Node & Schema P2 fixes."""
from __future__ import annotations

import os
import shutil
import stat
import tempfile
import unittest

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from usd_composer.core.preferences import PreferencesManager
from usd_composer.nodes.primitive.camera import CameraNode
from usd_composer.nodes.shading.material import AssignMaterialNode
from usd_composer.nodes.utility.time_shift import TimeShiftNode
from usd_composer.schemas.schema_registry import _bootstrap_bare_usda_folder


class TestPhase4CNodesSchemasP2(unittest.TestCase):
    def test_base_node_respects_prefs_on_root_and_preserves_downstream_metadata(self):
        prefs = PreferencesManager.get_instance()
        old_axis = prefs.get("usd.default_up_axis", "Y")
        old_mpu = prefs.get("usd.default_meters_per_unit", 1.0)
        try:
            prefs.set("usd.default_up_axis", "Z", save_now=False)
            prefs.set("usd.default_meters_per_unit", 0.01, save_now=False)

            c = CameraNode(name="c1")
            st, _ = c.cook(None, None)
            self.assertEqual(UsdGeom.GetStageUpAxis(st), UsdGeom.Tokens.z)
            self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(st), 0.01, places=5)

            # Downstream node with incoming stage (e.g., Y-up, 0.01 cm) must preserve incoming
            in_stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(in_stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(in_stage, 0.01)
            prefs.set("usd.default_up_axis", "Z", save_now=False)
            prefs.set("usd.default_meters_per_unit", 1.0, save_now=False)

            st2, _ = c.cook(in_stage, in_stage.GetRootLayer())
            self.assertEqual(UsdGeom.GetStageUpAxis(st2), UsdGeom.Tokens.y)
            self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(st2), 0.01, places=5)
        finally:
            prefs.set("usd.default_up_axis", old_axis, save_now=False)
            prefs.set("usd.default_meters_per_unit", old_mpu, save_now=False)

    def test_camera_custom_aspect_does_not_overwrite_vertical_aperture(self):
        cam = CameraNode(name="cam1")
        cam.set_param_value("aspect_preset", "Custom")
        cam.set_param_value("resolution_w", 1920)
        cam.set_param_value("resolution_h", 800)
        cam.set_param_value("horizontal_aperture", 36.0)
        cam.set_param_value("vertical_aperture", 12.345)
        st, _ = cam.cook(None, None)
        self.assertAlmostEqual(float(cam.get_param_value("vertical_aperture")), 12.345, places=3)
        prim = st.GetPrimAtPath("/World/camera1")
        if prim.IsValid():
            vap = UsdGeom.Camera(prim).GetVerticalApertureAttr().Get()
            self.assertAlmostEqual(float(vap), 12.345, places=3)

    def test_timeshift_scale_zero_offset_and_freeze_skips_instance_proxy(self):
        # 1. Scale mode ignores offset param and uses 0.0 offset
        in_stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(in_stage, "/World/Box")
        ts = TimeShiftNode(name="ts1")
        ts.set_param_value("mode", "Scale")
        ts.set_param_value("offset", 42.0)
        ts.set_param_value("scale", 2.0)
        out_stage, _ = ts.cook(in_stage, in_stage.GetRootLayer())
        off = out_stage.GetRootLayer().subLayerOffsets[0]
        self.assertEqual(off.offset, 0.0)
        self.assertEqual(off.scale, 2.0)

        # 2. Freeze mode with an instanceable prim must not raise on instance proxy attributes
        inst_stage = Usd.Stage.CreateInMemory()
        proto = inst_stage.DefinePrim("/Proto", "Xform")
        mesh = UsdGeom.Mesh.Define(inst_stage, "/Proto/M")
        mesh.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3), Usd.TimeCode(1.0))
        mesh.AddTranslateOp() if False else None
        inst_prim = inst_stage.DefinePrim("/World/Inst", "Xform")
        inst_prim.GetReferences().AddInternalReference("/Proto")
        inst_prim.SetInstanceable(True)

        ts.set_param_value("mode", "Freeze")
        ts.set_param_value("frame", 1.0)
        frozen_stage, _ = ts.cook(inst_stage, inst_stage.GetRootLayer())
        self.assertIsNotNone(frozen_stage)

    def test_assign_material_supports_prim_patterns(self):
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Mesh.Define(st, "/World/geo/a")
        UsdGeom.Mesh.Define(st, "/World/geo/b")
        UsdShade.Material.Define(st, "/World/mat/M")

        assign = AssignMaterialNode(name="assign1")
        assign.set_param_value("prim_path", "/World/geo/*")
        assign.set_param_value("material_path", "/World/mat/M")
        out_stage, _ = assign.cook(st, st.GetRootLayer())

        for p_path in ("/World/geo/a", "/World/geo/b"):
            prim = out_stage.GetPrimAtPath(p_path)
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            self.assertEqual(bound.GetPath().pathString, "/World/mat/M")

    def test_schema_bootstrap_readonly_folder_shadow_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            usda = os.path.join(td, "custom.usda")
            with open(usda, "w", encoding="utf-8") as f:
                f.write('#usda 1.0\nclass "MyReadOnlyTestAPI" (inherits = </APISchemaBase>) {}\n')
            # Make directory & file read-only on Windows (best effort) + patch open to raise PermissionError
            os.chmod(usda, stat.S_IREAD)
            try:
                from unittest.mock import patch
                orig_open = open

                def _ro_open(path, mode="r", *args, **kwargs):
                    if "w" in mode and os.path.abspath(path).startswith(os.path.abspath(td)):
                        raise PermissionError("read-only folder")
                    return orig_open(path, mode, *args, **kwargs)

                with patch("builtins.open", side_effect=_ro_open):
                    out_dir = _bootstrap_bare_usda_folder(td)
                self.assertIsNotNone(out_dir)
                self.assertTrue(os.path.isfile(os.path.join(out_dir, "plugInfo.json")))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, "generatedSchema.usda")))
            finally:
                os.chmod(usda, stat.S_IWRITE | stat.S_IREAD)


if __name__ == "__main__":
    unittest.main()
