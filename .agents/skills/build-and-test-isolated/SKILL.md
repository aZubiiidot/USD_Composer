---
name: build-and-test-isolated
description: Build the native C++20/CUDA/OptiX/OpenUSD/MaterialX extension and run Python scripts, unit tests, or benchmarks in the mandatory Houdini-free, isolated embedded Python 3.11 environment on Windows PowerShell 5.1.
---

# Build & Test Isolated (`USDComposer`)

Use this skill whenever running **any** Python command, `unittest` suite, benchmark, or CMake build in `s:\WORK\USDComposer`.

## Mandatory Environment Isolation Rules

1. **Strip Houdini / Side Effects from `PATH`:** System Houdini DLLs (`libpxr*`, `tbb*`, `OpenImageIO`, `OCIO`) crash or silently hijack custom `third_party/OpenUSD-SDK` (`0.26.11`).
2. **Isolate Python & OCIO:** Always set `PYTHONNOUSERSITE="1"`, `PYTHONPATH=""`, `OCIO=""`, and invoke `.\runtime\python\python.exe -s -B -X faulthandler`.
3. **NEVER append `2>&1` to OpenUSD commands in Windows PowerShell 5.1:** PowerShell treats native stderr output as terminating `ErrorRecord` objects under `2>&1`. In Python subprocess runners, capture `stdout=subprocess.PIPE, stderr=subprocess.PIPE` separately.
4. **NEVER `pip install usd-core`:** PyPI `usd-core` overwrites `third_party/OpenUSD-SDK` ABI and breaks `usd_composer_native` + `usdMdl`.
5. **NEVER touch external folders:** Do not access `S:\WORK\DavinciWorkshop_USD\`, do not run `rt_010_base.usda`, and do not write `.dds` files outside `tempfile` or repo test fixtures.

## Exact Isolated Commands (Windows PowerShell 5.1)

### 1. Run the Application
```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'Houdini|Side Effects' }) -join ';'
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler -m usd_composer.main
```

### 2. Run One or More `unittest` Modules
```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'Houdini|Side Effects' }) -join ';'
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_standalone_isolation tests.test_usdlux_parity -v
```

### 3. Build Native C++20 / CUDA / OptiX / MDL / MaterialX Extension (Release)
```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'Houdini|Side Effects' }) -join ';'
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:OCIO = ""
cmake --build native/build --config Release
```
If reconfiguring CMake from scratch:
```powershell
cmake -S native -B native/build -G "Visual Studio 17 2022" -A x64 -DPython_EXECUTABLE="$PWD\runtime\python\python.exe"
cmake --build native/build --config Release
```
- Built artifacts (`.pyd`, `.optixir`, `.ptx`, `.fatbin`, MDL DLLs) deploy automatically to `usd_composer/renderer/`.
- Close any running Python/USDComposer process first so Windows doesn't lock `usd_composer_native.cp311-win_amd64.pyd`.

### 4. Verify Native Capabilities & Isolation (Quick Smoke)
```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'Houdini|Side Effects' }) -join ';'
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONPATH = ""; $env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler -c "from pxr import Usd; import usd_composer.renderer.usd_composer_native as n; print('USD:', Usd.GetVersion(), Usd.__file__, 'OptiX:', n.has_optix_support(), 'MDL:', n.has_mdl_sdk(), 'MtlX:', n.mtlx_shadergen_available())"
```

### 5. Run the Reproducible Benchmark Suite
```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'Houdini|Side Effects' }) -join ';'
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONPATH = ""; $env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler tests/benchmark_suite.py
```

## Verification Checklist
- [ ] `Usd.__file__` resolves inside `third_party\OpenUSD-SDK\Lib\site-packages\pxr`.
- [ ] No Houdini/SideFX paths remain in `$env:PATH`.
- [ ] GPU/OptiX tests run sequentially (never concurrently in parallel subprocesses on an 8 GB RTX GPU).
- [ ] No stray `.dds`, `.tmp`, or hardcoded `S:\WORK\` paths left behind after testing.
