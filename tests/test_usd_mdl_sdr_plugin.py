"""Minifazis 2C (SDK-2) Tests: NVIDIA-Omniverse/usd-mdl C++ Sdr Plugin & Shared INeuray Ownership."""

import os
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SDK_EXAMPLES = os.path.join(
    ROOT,
    "third_party",
    "MDL-SDK-2026.0.2-391700.2276-nt-x86-64",
    "examples",
    "mdl",
)


def _clean_env() -> dict:
    env = os.environ.copy()
    path_parts = [
        p for p in env.get("PATH", "").split(os.pathsep)
        if p and ("houdini" not in p.lower()) and ("side effects" not in p.lower()) and ("hfs" not in p.lower())
    ]
    env["PATH"] = os.pathsep.join(path_parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    return env


def _run_subproc(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestUsdMdlSdrPlugin(unittest.TestCase):
    def _assert_clean_subproc(self, proc: subprocess.CompletedProcess, label: str) -> None:
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self.assertEqual(
            proc.returncode,
            0,
            f"{label} exited with {proc.returncode} (0x{proc.returncode & 0xFFFFFFFF:08X})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertNotIn("nanobind: leaked", combined, f"{label} leaked nanobind objects:\n{combined}")
        self.assertNotIn("could not find module", combined, f"{label} module resolution error:\n{combined}")
        self.assertNotIn("Failed to load MDL SDK", combined, f"{label} SDK load error:\n{combined}")

    def test_01_order_a_host_mdl_init_first_sdr_and_pipeline_and_inspector(self):
        """Order A: MdlSdkContext creates host INeuray -> usdMdl attaches -> Sdr + 4A + 4B run -> clean exit 0."""
        code = f'''
import os, sys
sys.path.insert(0, {ROOT!r})
import usd_composer.schemas
from pxr import Plug, Sdf, Sdr, Usd, UsdShade
from usd_composer.renderer import usd_composer_native as N
from usd_composer.renderer.mdl_parser import MdlSdkDistiller, inspect_mdl_shader_metadata

assert N.has_mdl_sdk(), "MDL SDK disabled"
assert N.has_usd_mdl_plugin(), "usdMdl plugin disabled in native build"
plug = Plug.Registry().GetPluginWithName("usdMdl")
assert plug is not None, "usdMdl not registered in Plug.Registry"

assert MdlSdkDistiller.ensure_initialized([{SDK_EXAMPLES!r}])
assert N.mdl_is_initialized()
assert N.mdl_owns_neuray(), "Expected MdlSdkContext to own INeuray in Order A"
p_host = N.mdl_neuray_ptr()
p_usd = N.usd_mdl_neuray_ptr()
assert p_host != 0 and p_host == p_usd, f"Pointer mismatch: host={{hex(p_host)}} usdMdl={{hex(p_usd)}}"

tut_mdl = os.path.join({SDK_EXAMPLES!r}, "nvidia", "sdk_examples", "tutorials_distilling.mdl").replace("\\\\", "/")
reg = Sdr.Registry()
node = reg.GetShaderNodeFromAsset(Sdf.AssetPath(tut_mdl), {{}}, "example_distilling1", "mdl")
assert node is not None and node.IsValid(), "Sdr.Registry failed to parse tutorials_distilling.mdl"
assert node.GetSourceType() == "mdl"

ports = {{name: node.GetShaderInput(name) for name in node.GetShaderInputNames()}}
assert "tint" in ports and "base_roughtness" in ports, f"Missing expected inputs: {{list(ports)}}"
assert str(ports["tint"].GetType()) == "color3f"
assert str(ports["base_roughtness"].GetType()) == "float"
assert abs(float(ports["base_roughtness"].GetDefaultValue()) - 0.1) < 1e-5
node_by_id = reg.GetShaderNodeByIdentifierAndType(node.GetIdentifier(), "mdl")
assert node_by_id is not None and node_by_id.IsValid()

# Davinci MDL shader discovery & typed port test (if OmniPBR root exists)
candles_mdl = os.path.join({ROOT!r}, "assets", "Davinci", "CandleD", "pub", "material", "render", "material", "Candles_MDL.mdl")
if os.path.isfile(candles_mdl):
    c_node = reg.GetShaderNodeFromAsset(Sdf.AssetPath(candles_mdl), {{}}, "Candles_MDL", "mdl")
    if c_node and c_node.IsValid():
        c_ports = list(c_node.GetShaderInputNames())
        assert "diffuse_color_constant" in c_ports
        assert "reflection_roughness_constant" in c_ports

# Inspector metadata integration via Sdr
st = Usd.Stage.CreateInMemory()
sh = UsdShade.Shader.Define(st, "/World/Shader")
sh.SetSourceAsset(Sdf.AssetPath(tut_mdl), "mdl")
sh.SetSourceAssetSubIdentifier("example_distilling1", "mdl")
meta = inspect_mdl_shader_metadata(sh.GetPrim(), st)
assert meta is not None and meta["sdr_native"] is True
assert meta["sdr_identifier"].endswith("<example_distilling1><mdl>")
assert any(p["name"] == "tint" and p["type"] == "color3f" for p in meta["sdr_inputs"])
assert "CUDA PTX" in meta["gpu_mode"]

# Parallel MDL-4A Distiller + MDL-4B OptiX PTX Callable in the same process
d_res = N.mdl_distill_material(tut_mdl, "example_distilling1", {{}}, 1.0, 64, "transmissive_pbr")
assert d_res["ok"], d_res.get("error")
ptx_res = N.mdl_generate_ptx([d_res["compiled_handle"]])
assert ptx_res["ok"], ptx_res.get("error")
assert len(ptx_res["ptx_code"]) > 5000
print("ORDER_A_OK")
'''
        proc = _run_subproc(code)
        self._assert_clean_subproc(proc, "OrderA")
        self.assertIn("ORDER_A_OK", proc.stdout)

    def test_02_order_b_sdr_first_then_native_mdl_init_and_custom_mdl(self):
        """Order B: Sdr.Registry() creates INeuray -> MdlSdkContext attaches (no duplicate!) -> 4A+4B + temp MDL -> exit 0."""
        code = f'''
import os, sys, tempfile
sys.path.insert(0, {ROOT!r})
import usd_composer.schemas
from pxr import Plug, Sdf, Sdr

plug = Plug.Registry().GetPluginWithName("usdMdl")
assert plug is not None

tut_mdl = os.path.join({SDK_EXAMPLES!r}, "nvidia", "sdk_examples", "tutorials_distilling.mdl").replace("\\\\", "/")
reg = Sdr.Registry()
node = reg.GetShaderNodeFromAsset(Sdf.AssetPath(tut_mdl), {{}}, "example_distilling1", "mdl")
assert node is not None and node.IsValid(), "Sdr.Registry failed in Order B"

from usd_composer.renderer import usd_composer_native as N
from usd_composer.renderer.mdl_parser import MdlSdkDistiller

assert N.usd_mdl_is_initialized(), "usdMdl should own INeuray before mdl_init"
assert not N.mdl_is_initialized(), "MdlSdkContext must not be initialized yet"
assert MdlSdkDistiller.ensure_initialized([{SDK_EXAMPLES!r}])
assert N.mdl_is_initialized()
assert not N.mdl_owns_neuray(), "Expected MdlSdkContext to attach (owns=False) when usdMdl started INeuray first"

p_host = N.mdl_neuray_ptr()
p_usd = N.usd_mdl_neuray_ptr()
assert p_host != 0 and p_host == p_usd, f"Two INeuray instances detected! host={{hex(p_host)}} usd={{hex(p_usd)}}"

# Test MDL-4A + MDL-4B on BOTH search-path SDK module AND dynamic temp off-snapshot .mdl file
d_sdk = N.mdl_distill_material("::nvidia::sdk_examples::tutorials_distilling", "example_distilling1", {{}}, 1.0, 64, "transmissive_pbr")
assert d_sdk["ok"], d_sdk.get("error")

with tempfile.TemporaryDirectory() as tmpdir:
    mdl_p = os.path.join(tmpdir, "dynamic_order_b.mdl")
    with open(mdl_p, "w", encoding="utf-8") as f:
        f.write(
            "mdl 1.6;\\n"
            "import ::df::*;\\n"
            "export material order_b_mat(color base_col = color(0.2, 0.7, 0.3)) = material(\\n"
            "    surface: material_surface(scattering: df::diffuse_reflection_bsdf(tint: base_col, roughness: 0.25))\\n"
            ");\\n"
        )
    d_dyn = N.mdl_distill_material(mdl_p, "order_b_mat", {{}}, 1.0, 64, "transmissive_pbr")
    assert d_dyn["ok"], f"Off-snapshot temp MDL failed under ArEntityResolver: {{d_dyn.get('error')}}"
    dyn_node = reg.GetShaderNodeFromAsset(Sdf.AssetPath(mdl_p), {{}}, "order_b_mat", "mdl")
    assert dyn_node is not None and dyn_node.IsValid()
    ptx_res = N.mdl_generate_ptx([d_sdk["compiled_handle"], d_dyn["compiled_handle"]])
    assert ptx_res["ok"], ptx_res.get("error")
    assert len(ptx_res["slots"]) == 2
print("ORDER_B_OK")
'''
        proc = _run_subproc(code)
        self._assert_clean_subproc(proc, "OrderB")
        self.assertIn("ORDER_B_OK", proc.stdout)

    def test_03_sdr_only_clean_exit(self):
        """Pure Sdr.Registry() usage (never importing usd_composer_native explicitly) shuts down with exit code 0."""
        code = f'''
import os, sys
sys.path.insert(0, {ROOT!r})
import usd_composer.schemas
from pxr import Sdf, Sdr

tut_mdl = os.path.join({SDK_EXAMPLES!r}, "nvidia", "sdk_examples", "tutorials_distilling.mdl").replace("\\\\", "/")
reg = Sdr.Registry()
node = reg.GetShaderNodeFromAsset(Sdf.AssetPath(tut_mdl), {{}}, "example_distilling1", "mdl")
assert node is not None and node.IsValid()
assert "tint" in node.GetShaderInputNames()
print("SDR_ONLY_OK")
'''
        proc = _run_subproc(code)
        self._assert_clean_subproc(proc, "SdrOnly")
        self.assertIn("SDR_ONLY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
