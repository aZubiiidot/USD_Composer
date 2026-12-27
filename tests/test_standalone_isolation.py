import os
import re
import subprocess
import sys
import unittest
from typing import Iterable, List, Optional, Tuple

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

_CRITICAL_REPO_BASENAME_RE = re.compile(
    r"^(?:"
    r"(?:lib)?usd_|pxr|usd_?mdl|mdl_|libmdl_|libmdl_sdk|libmdl_core|mdl_distiller|nv_openimageio|"
    r"_(?:tf|gf|vt|ar|plug|kind|pcp|work|trace|sdr|ndr|hd|hdx|hf|garch|glf|hgi|hio|pxosd|camerautil|usd[a-z0-9_]*)(?:\.|$)|"
    r"(?:lib)?materialx|"
    r"(?:lib)?tbb|qt6|pyside6|shiboken6|python3|"
    r"(?:lib)?openimageio|(?:lib)?opencolorio|openimagedenoise|oidn|_pyoidn|"
    r"usd_composer_native|bc7enc|nanobind|"
    r"imath|openexr|openvdb|opensubdiv|osdcpu|osdgpu|alembic|ptex"
    r")",
    re.IGNORECASE,
)

_POLLUTED_PATH_RE = re.compile(
    r"(?:"
    r"fake_ext_|houdini|side\s*effects|sidefx|\\hfs\d|"
    r"omniverse|\\ov\\pkg\\|\\isaac(?:[-_\\]|$)|isaac[-_]?sim|"
    r"\\autodesk\\|\\maya\d*(?:\\|$)|blender\s*foundation|\\blender\d*(?:\\|$)|"
    r"unreal\s*engine|\\ue_\d|\\katana\\|\\nuke\d*(?:\\|$)|"
    r"site-packages|dist-packages|\\openusd[^\\]*(?:\\|$)|"
    r"\\usd[-_]mdl[^\\]*(?:\\|$)|\\mdl[-_]sdk[^\\]*(?:\\|$)|"
    r"\\pxr\\|\\appdata\\roaming\\python\\|"
    r"\\python\d*(?:\\|$)|\\anaconda\d*(?:\\|$)|\\miniconda\d*(?:\\|$)|\\(?:mini)?conda\\|\\\.?venv\\"
    r")",
    re.IGNORECASE,
)


def _norm_win_path(path: str) -> str:
    norm = os.path.normpath(path)
    if norm.startswith("\\\\?\\"):
        norm = norm[4:]
    return norm.lower().rstrip("\\/")


def classify_external_dll(
    dll_path: str,
    repo_root: str,
    polluted_roots: Iterable[str] = (),
) -> Optional[str]:
    """Return a leak reason if *dll_path* breaches runtime isolation, else None.

    Allows benign Windows OS, GPU driver, and third-party AV/overlay hooks
    (Bitdefender, ESET, Kaspersky, RivaTuner, OBS, etc.) while strictly
    forbidding any critical repo component loaded outside *repo_root* and any
    module loaded from DCC, external USD/Python, or polluted paths.
    """
    if not dll_path:
        return None
    norm = os.path.normpath(dll_path)
    if norm.startswith("\\\\?\\"):
        norm = norm[4:]
    lower = norm.lower()

    repo_prefixes = {
        _norm_win_path(repo_root),
        _norm_win_path(os.path.realpath(repo_root)),
    }
    for prefix in repo_prefixes:
        if prefix and (lower == prefix or lower.startswith(prefix + os.sep)):
            return None

    base = os.path.basename(lower)

    if base.endswith(".pyd"):
        return f"external Python extension (.pyd) loaded outside repo: {norm}"

    if _CRITICAL_REPO_BASENAME_RE.match(base):
        return f"critical repo DLL/extension loaded outside repo: {norm}"

    for root in polluted_roots:
        rp = _norm_win_path(root)
        if rp and (lower == rp or lower.startswith(rp + os.sep)):
            return f"DLL loaded from polluted path ({root}): {norm}"

    if _POLLUTED_PATH_RE.search(lower):
        return f"DLL loaded from external DCC/USD/Python/polluted path: {norm}"

    return None


def find_leaked_external_dlls(
    module_paths: Iterable[str],
    repo_root: str,
    polluted_roots: Iterable[str] = (),
) -> List[Tuple[str, str]]:
    """Filter *module_paths* to [(path, reason), ...] for real isolation breaches."""
    leaks: List[Tuple[str, str]] = []
    seen = set()
    for p in module_paths:
        if not p:
            continue
        norm = os.path.normpath(p)
        key = norm.lower()
        if key in seen:
            continue
        seen.add(key)
        reason = classify_external_dll(norm, repo_root, polluted_roots)
        if reason is not None:
            leaks.append((norm, reason))
    return leaks


class TestStandaloneIsolation(unittest.TestCase):
    def test_external_dll_classifier_allows_av_hooks_and_blocks_real_leaks(self):
        benign_paths = [
            r"C:\Program Files\Bitdefender\Bitdefender Security\bdhkm\bdhkm64.dll",
            r"C:\Program Files\Bitdefender\Bitdefender Security\atcuf\atcuf64.dll",
            r"C:\Program Files\ESET\ESET Security\ehk64.dll",
            r"C:\Program Files (x86)\Kaspersky Lab\Kaspersky\kltdi.dll",
            r"C:\Program Files (x86)\RivaTuner Statistics Server\RTSSHooks64.dll",
            r"C:\ProgramData\obs-studio-hook\graphics-hook64.dll",
            r"C:\Windows\System32\nvcuda.dll",
            r"C:\Windows\System32\DriverStore\FileRepository\nv_dispi.inf_amd64_1234\nvoptix.dll",
            os.path.join(REPO_ROOT, "third_party", "OpenUSD-SDK", "lib", "usd_usd.dll"),
            os.path.join(REPO_ROOT, "runtime", "python", "python311.dll"),
            os.path.join(REPO_ROOT, "usd_composer", "renderer", "usd_composer_native.cp311-win_amd64.pyd"),
        ]
        for path in benign_paths:
            self.assertIsNone(
                classify_external_dll(path, REPO_ROOT, polluted_roots=(r"C:\FAKE_EXT_USD_MDL",)),
                f"Expected benign path to be allowed: {path}",
            )

        polluted_roots = (r"C:\FAKE_EXT_MDL_SYS", r"C:\Omniverse\fake_sys", r"C:\FAKE_EXT_USD_MDL")
        forbidden_paths = [
            r"C:\External\usd_usd.dll",
            r"C:\External\pxr_usd.dll",
            r"C:\External\_tf.cp311-win_amd64.pyd",
            r"C:\External\_usd.cp311-win_amd64.pyd",
            r"C:\External\_sdf.cp311-win_amd64.pyd",
            r"C:\External\MaterialXCore.dll",
            r"C:\External\libmdl_sdk.dll",
            r"C:\External\mdl_distiller.dll",
            r"C:\External\usdMdl.dll",
            r"C:\Windows\System32\tbb12.dll",
            r"C:\External\Qt6Core.dll",
            r"C:\External\PySide6\QtCore.pyd",
            r"C:\External\shiboken6.abi3.dll",
            r"C:\Windows\System32\python311.dll",
            r"C:\External\OpenImageIO.dll",
            r"C:\External\OpenColorIO_2_3.dll",
            r"C:\External\OpenImageDenoise.dll",
            r"C:\External\oidn_cuda.dll",
            r"C:\External\usd_composer_native.cp311-win_amd64.pyd",
            r"C:\External\foreign_extension.pyd",
            r"C:\Program Files\Side Effects Software\Houdini 20.5.332\bin\custom_hook.dll",
            r"C:\Users\dev\AppData\Local\ov\pkg\create-2024.1\kit\helper.dll",
            r"C:\Omniverse\isaac_sim\helper.dll",
            r"C:\Program Files\Autodesk\Maya2025\bin\helper.dll",
            r"C:\Program Files\Blender Foundation\Blender 4.2\helper.dll",
            r"C:\Program Files\Epic Games\UE_5.4\Engine\Binaries\Win64\helper.dll",
            r"C:\Python311\DLLs\sqlite3.dll",
            r"C:\Users\dev\AppData\Roaming\Python\Python311\site-packages\pkg\helper.dll",
            r"C:\OpenUSD\bin\helper.dll",
            r"C:\FAKE_EXT_USD_MDL\helper.dll",
            REPO_ROOT + "_SiblingClone\\third_party\\OpenUSD-SDK\\lib\\usd_usd.dll",
        ]
        for path in forbidden_paths:
            self.assertIsNotNone(
                classify_external_dll(path, REPO_ROOT, polluted_roots=polluted_roots),
                f"Expected leaked path to be blocked: {path}",
            )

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
from tests.test_standalone_isolation import find_leaked_external_dlls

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
loaded_modules = []
if k32.Module32FirstW(snap, ctypes.byref(me)):
    while True:
        loaded_modules.append(me.szExePath)
        if not k32.Module32NextW(snap, ctypes.byref(me)):
            break
k32.CloseHandle(snap)

polluted_roots = []
for env_name in ("MDL_SYSTEM_PATH", "MDL_USER_PATH"):
    for item in os.environ.get(env_name, "").split(os.pathsep):
        if item.strip():
            polluted_roots.append(item.strip())
polluted_roots.append(r"C:\FAKE_EXT_USD_MDL")

leaks = find_leaked_external_dlls(loaded_modules, os.getcwd(), polluted_roots)

print(json.dumps({"paths": paths, "distilled": list(results.keys()), "ext_dlls": leaks}))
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
        self.assertEqual(data["ext_dlls"], [], f"External DLLs leaked: {data['ext_dlls']}")
        self.assertEqual(sorted(data["distilled"]), ["OmniGlass", "OmniPBR", "OmniSurface"])
        self.assertTrue(any("third_party" in p and "core" in p for p in data["paths"]))


if __name__ == "__main__":
    unittest.main()
