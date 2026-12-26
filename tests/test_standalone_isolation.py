import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))


class TestStandaloneIsolation(unittest.TestCase):
    def test_polluted_env_uses_only_bundled_core_mdl_and_no_external_dlls(self):
        py_exe = os.path.join(REPO_ROOT, "runtime", "python", "python.exe")
        if not os.path.isfile(py_exe):
            py_exe = sys.executable

        script = r"""
import ctypes
from ctypes import wintypes
import json
import os
import sys

# Ensure Preferences default (use_system_mdl_paths=False)
from usd_composer.core.preferences import PreferencesManager
prefs = PreferencesManager.get_instance()
assert prefs.get("usd.use_system_mdl_paths", None) is False, f"Expected False, got {prefs.get('usd.use_system_mdl_paths')}"

from usd_composer.schemas import ensure_plugins_registered
ensure_plugins_registered()

from usd_composer.renderer.mdl_parser import get_default_mdl_search_paths, MdlSdkDistiller
from usd_composer.renderer import usd_composer_native as ox

paths = get_default_mdl_search_paths()
for p in paths:
    assert "FAKE_EXT_MDL" not in p, f"Leaked polluted path: {p}"
    assert "Omniverse" not in p, f"Leaked Omniverse path: {p}"

usd_mdl_env = os.environ.get("USD_MDL_SEARCH_PATHS", "")
assert "FAKE_EXT_MDL" not in usd_mdl_env, f"USD_MDL_SEARCH_PATHS leaked polluted path: {usd_mdl_env}"

ok = MdlSdkDistiller.ensure_initialized()
assert ok and ox.mdl_is_initialized(), "MDL SDK failed to initialize in isolated mode"

# Distill/compile OmniPBR, OmniGlass, OmniSurface strictly from bundled third_party/mdl/core/
results = {}
for name in ("OmniPBR", "OmniGlass", "OmniSurface"):
    r = ox.mdl_distill_material(f"::{name}", name, {}, 1.0, 64, "transmissive_pbr")
    assert r.get("ok"), f"Failed to distill {name}"
    results[name] = r.get("compiled_handle", "")

# Enumerate loaded DLLs in current process via Toolhelp32Snapshot
TH32CS_SNAPMODULE = 0x00000008
TH32CS_SNAPMODULE32 = 0x00000010

class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("th32ModuleID", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("GlblcntUsage", wintypes.DWORD),
        ("ProccntUsage", wintypes.DWORD),
        ("modBaseAddr", ctypes.POINTER(wintypes.BYTE)),
        ("modBaseSize", wintypes.DWORD),
        ("hModule", wintypes.HMODULE),
        ("szModule", wintypes.WCHAR * 256),
        ("szExePath", wintypes.WCHAR * 260),
    ]

k32 = ctypes.windll.kernel32
snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, os.getpid())
me = MODULEENTRY32W()
me.dwSize = ctypes.sizeof(MODULEENTRY32W)
ext_dlls = []
repo_lower = os.path.normpath(os.getcwd()).lower()
if k32.Module32FirstW(snap, ctypes.byref(me)):
    while True:
        ep = os.path.normpath(me.szExePath)
        el = ep.lower()
        if not (
            el.startswith(repo_lower)
            or el.startswith(r"c:\windows")
            or "nvidia" in el
            or "driverstore" in el
            or "program files\\nvidia" in el
            or "cuda" in el
        ):
            ext_dlls.append(ep)
        if not k32.Module32NextW(snap, ctypes.byref(me)):
            break
k32.CloseHandle(snap)

print(json.dumps({"paths": paths, "distilled": list(results.keys()), "ext_dlls": ext_dlls}))
"""
        env = os.environ.copy()
        path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and "houdini" not in p.lower() and "side effects" not in p.lower() and "hfs" not in p.lower()]
        env["PATH"] = os.pathsep.join(path_parts)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = REPO_ROOT
        env["OCIO"] = ""
        env["MDL_SYSTEM_PATH"] = r"C:\FAKE_EXT_MDL_SYS;S:\WORK\Omniverse\fake_sys"
        env["MDL_USER_PATH"] = r"C:\FAKE_EXT_MDL_USER"
        env["USD_MDL_SEARCH_PATHS"] = r"C:\FAKE_EXT_USD_MDL"

        proc = subprocess.run([py_exe, "-c", script], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        import json
        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
        data = json.loads(last_line)
        self.assertEqual(data["ext_dlls"], [], f"External DLLs loaded: {data['ext_dlls']}")
        self.assertEqual(sorted(data["distilled"]), ["OmniGlass", "OmniPBR", "OmniSurface"])
        self.assertTrue(any("third_party" in p and "core" in p for p in data["paths"]))


if __name__ == "__main__":
    unittest.main()
