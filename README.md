# USD Composer

[![CI Quality & Tests](https://github.com/aZubiiidot/USD_Composer/actions/workflows/ci-quality-and-tests.yml/badge.svg)](https://github.com/aZubiiidot/USD_Composer/actions/workflows/ci-quality-and-tests.yml)
[![SDK Release](https://img.shields.io/badge/SDK-sdk--openusd--26.11--win64-blue)](https://github.com/aZubiiidot/USD_Composer/releases/tag/sdk-openusd-26.11-win64)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-0078D6)

**USD Composer** is a standalone, Houdini Solaris–inspired **OpenUSD (`0.26.11`)** procedural LOP node-graph editor, **3-kit Material Network** (`MaterialX` / `UsdPreviewSurface` / `NVIDIA MDL`), and dual-engine (**OpenGL 4.5 Core Deferred Lookdev** + **NVIDIA OptiX 9.1 RTX Path Tracer**) workstation for Windows.

It runs as an isolated native desktop application built on **Python 3.11 / PySide6**, **C++20 / OpenMP / AVX2**, native **MaterialX `1.39.5` ShaderGen**, **NVIDIA `usd-mdl`**, and **NVIDIA MDL SDK `2026.0.2`** — with no external DCC or Houdini installation required.

---

## Key Capabilities

- **OpenUSD `0.26.11` & 33 Registered Solaris LOP Nodes (`usd_composer/core/`, `usd_composer/nodes/`):**
  - Non-destructive in-memory `Sdf.Layer` DAG evaluation (`Evaluator`), `StageCache`, Solaris `PrimPattern` selection (`resolve_prim_patterns`), Display/Bypass flags, full `QUndoStack` history, and `.aZusd` project save/load.
  - **Primitives (9):** `cube`, `sphere`, `cylinder`, `cone`, `capsule`, `plane`, `primitive`, `configure_primitive`, `instancer`
  - **Composition (5):** `reference`, `payload_manager`, `set_variant`, `inherits`, `specializes`
  - **Layer & Export (4):** `merge`, `sublayer`, `configure_layer`, `rop_usd`
  - **Lighting & Camera (8):** `domelight`, `distantlight`, `spherelight`, `rectlight`, `disklight`, `cylinderlight`, `portallight`, `camera`
  - **Shading (2):** `material_library` (3-level diveable Material Network), `assign_material`
  - **Modify & Utility (5):** `transform`, `prune`, `collection`, `time_shift`, `python_script` (with SHA-256 session trust verification)
- **3-Kit Material Network & Native C++ ShaderGen (`usd_composer/core/material_network.py`, `native/src/mtlx_shadergen.cpp`, `mdl_compiler.cpp`):**
  - Built-in **MaterialX (`mtlx:`)**, **UsdPreviewSurface (`preview:`)**, and **NVIDIA MDL (`mdl:`)** shader graphs (`OmniPBR`, `OmniGlass`, `OmniSurface`, `CustomMDL`).
  - Native C++ `MaterialXGenGlsl` (OpenGL 4.5 Deferred MRT G-Buffer) and `MaterialXGenMdl` compiled through **NVIDIA MDL SDK `2026.0.2`** (`CLASS_COMPILATION` PTX Direct Callables) with sub-millisecond live `arg_block` / uniform parameter scrubbing.
  - Unified MaterialX scalar/vector3 **Displacement** (`ND_displacement_float` / `ND_displacement_vector3`), adaptive triangle refinement, Catmull-Clark subdivision (`subdiv_topo.cpp`), and 60 Hz OpenGL ↔ OptiX geometry synchronization.
- **Dual-Engine 3D Viewport (`usd_composer/renderer/`, `native/kernels/`):**
  - **OpenGL 4.5 Core Deferred Lookdev:** Clustered Lighting (up to 512 `UsdLux` lights), LTC area lights, `PCSS`/`PCF` shadow atlas, `XeGTAO`, Hi-Z `SSR`, 3-pass À-Trous `SSGI`, `SSSS`, 2-pass Beer-Lambert refraction, `TAA`/`FXAA`, Dual-Kawase Bloom, `OCIO` 3D LUT (ACES 1.3), Mega-VBO MDI, finite 7-frame burst with `0%` GPU idle.
  - **NVIDIA OptiX 9.1 RTX Path Tracer (Optional):** Compacted/refitted GAS + IAS, SER, native CUDA BC4/BC5/BC7 `<UDIM>` texture tiling, dynamic light CDF, `ReSTIR DI`/`GI`, 3-pass `CUDA SVGF`, and `Intel OIDN 2.5` CUDA shared zero-copy / CPU fallback.
  - **8 GB GPU Efficiency:** Sidecar `BC4`/`BC5`/`BC7` `.dds` texture caching (`bc7enc_rdo`), `Exclusive` VRAM residency switching (`OpenGL ↔ RTX`), C++ `usd_fast_extract`, and C++ WGL batch dispatch.
- **Multi-Pane Solaris UI, Timeline & Observability (`usd_composer/ui/`):**
  - Dockable/splittable 7-panel `WorkspaceManager` (`viewport`, `node_editor`, `parameters`, `scene_tree`, `scene_details`, `scene_layers`, `ascii_inspector`), declarative Parameter Panel, `TimelineRulerWidget` with sub-frame scrubbing, rotating crash/app logging (`logging_setup.py`), `GL_KHR_debug` opt-in, node error badges, status-bar `QProgressBar`, and a custom **192-icon + `.ico` Qt-clean SVG icon system** (zero Houdini/SideFX assets).

---

## Installation & Build Guide

### GPU Support & Backend Selection

| Hardware | Build & Rendering Support |
| :--- | :--- |
| **NVIDIA RTX** (`RTX 20/30/40/50` or Ada/Blackwell workstation, Driver `>= R590`) | **Full build:** OpenGL 4.5 Deferred Lookdev + OptiX 9.1 RTX Path Tracer (requires CUDA Toolkit + OptiX SDK 9.1; can also be built OpenGL-only). |
| **AMD Radeon / Intel Arc / Older Non-RTX NVIDIA GTX** (`OpenGL 4.5+`) | **OpenGL 4.5 Core Deferred Lookdev:** all LOP nodes, MaterialX GLSL ShaderGen, DDS cache, and USD export work without CUDA or OptiX (RTX backend automatically disabled). |

> **Note:** Verified on Windows 10/11 x64 with NVIDIA RTX hardware; non-NVIDIA OpenGL 4.5 GPUs run via standard OpenGL 4.5 Core (community feedback welcome).

---

### Prerequisites

Target OS: **Windows 10 / 11 (64-bit)** with **`~4 GB` free disk space**.

**Required (all builds):**

| Tool | Requirement & Setup Notes |
| :--- | :--- |
| **[Git for Windows](https://git-scm.com/download/win)** | Required on `PATH`. |
| **[CMake >= 3.24](https://cmake.org/download/)** | During installation, select **"Add CMake to the system PATH"**. |
| **[Visual Studio 2022 or 2026](https://visualstudio.microsoft.com/downloads/)** (Community or higher) | Install the **Desktop development with C++** workload (includes Windows 10/11 SDK). |

**Optional (NVIDIA OptiX 9.1 RTX Path Tracer only — skip for OpenGL-only / AMD / Intel / GTX):**

| Component | Requirement & Setup Notes |
| :--- | :--- |
| **[NVIDIA Driver >= R590](https://www.nvidia.com/drivers)** | Required for the OptiX 9.1 runtime ABI. |
| **[NVIDIA CUDA Toolkit 12.6+](https://developer.nvidia.com/cuda-downloads)** | Provides `nvcc` and CUDA libraries for OptiX/CUDA kernels. |
| **[NVIDIA OptiX SDK 9.1.0](https://developer.nvidia.com/designworks/optix/download)** | Requires a free NVIDIA Developer account; install to `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0` (or set `OPTIX_SDK_DIR`). |

**Handled Automatically by `bootstrap_deps.ps1`:**

Portable Python `3.11`, Python dependencies (`PySide6`, `PyOpenGL`, `OpenImageIO`, `OCIO`, `OIDN`, `nanobind`), prebuilt OpenUSD `26.11` + MaterialX + `usd-mdl`, NVIDIA MDL SDK `2026.0.2`, Omni Core Materials `2.1.0`, and `bc7enc_rdo` are fetched and verified automatically (SHA-256, no GitHub login required). **Do not install PyPI `usd-core`.**

---

### Step-by-Step Setup

**Step 1 — Clone**

```powershell
git clone https://github.com/aZubiiidot/USD_Composer.git
cd USD_Composer
```

**Step 2 — Bootstrap & Build**

- **Auto-detect backend** (enables RTX when an NVIDIA GPU + CUDA + OptiX 9.1 are present, otherwise builds OpenGL-only):

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap_deps.ps1
```

- **Explicit OpenGL-only build:**

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap_deps.ps1 -SkipOptiX
```

Optional flags: `-NoCoreMdl`, `-SkipTests`. *(First run takes ~3–10 min and finishes with an isolated smoke test.)*

**Step 3 — Launch**

Double-click [`run_composer.bat`](run_composer.bat) (isolates the runtime from system Houdini/SideFX/Python/OCIO installations), or launch from an isolated PowerShell session:

```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'Houdini|Side Effects') }) -join ';'
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler -m usd_composer.main
```

Optional diagnostics: `USD_COMPOSER_GL_DEBUG=1` (OpenGL `GL_KHR_debug` logs), `USD_COMPOSER_LOG_DIR=<dir>`, `USD_COMPOSER_LOG_LEVEL=DEBUG`.

**Step 4 — Updating an Existing Clone**

```powershell
git pull
powershell -ExecutionPolicy Bypass -File .\bootstrap_deps.ps1
```

*(Incremental native rebuilds take ~30–50s when C++/CUDA sources change; local `preferences/` are untouched.)*

---

### Troubleshooting

- **PowerShell `ExecutionPolicy` blocks scripts:** Always invoke with `powershell -ExecutionPolicy Bypass -File .\bootstrap_deps.ps1`.
- **OptiX or CUDA not detected:** `bootstrap_deps.ps1` automatically falls back to OpenGL 4.5 Lookdev (`-DUC_ENABLE_OPTIX=OFF`) instead of failing CMake; install CUDA Toolkit `12.6+` and OptiX SDK `9.1.0` later and re-run `bootstrap_deps.ps1` to enable RTX.
- **Houdini installed alongside USD Composer:** Use [`run_composer.bat`](run_composer.bat) or strip `Houdini|Side Effects` from `PATH` and clear `OCIO` before invoking Python so SideFX DLLs never conflict with `third_party\OpenUSD-SDK`.
- **Visual Studio or CMake not found after installation:** Open a **fresh** PowerShell window so updated `PATH` and VS installer environment variables are loaded.

<details>
<summary>Advanced: Build OpenUSD from Source or Manual CMake Rebuild</summary>

Build **OpenUSD `v26.11`** (with MaterialX), **`NVIDIA-Omniverse/usd-mdl`** (applying [`patches/plugin_loader_distiller.patch`](patches/plugin_loader_distiller.patch)), and `usd_composer_native` from upstream sources:

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap_deps.ps1 -FromSource
```

Manual CMake rebuild (**OpenGL-only**, `-DUC_ENABLE_OPTIX=OFF`):

```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'Houdini|Side Effects') }) -join ';'
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONPATH = ""; $env:OCIO = ""
cmake -S native -B native/build -A x64 -DPython_EXECUTABLE="$PWD\runtime\python\python.exe" -DUC_ENABLE_OPTIX=OFF
cmake --build native/build --config Release -- /m:4 /nr:false /v:minimal
```

Manual CMake rebuild (**RTX enabled**, `-DUC_ENABLE_OPTIX=ON`):

```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'Houdini|Side Effects') }) -join ';'
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONPATH = ""; $env:OCIO = ""
cmake -S native -B native/build -A x64 -DPython_EXECUTABLE="$PWD\runtime\python\python.exe" -DUC_ENABLE_OPTIX=ON
cmake --build native/build --config Release -- /m:4 /nr:false /v:minimal
```

</details>

---

## Running Tests

Always run tests inside an isolated environment without `2>&1` on OpenUSD commands in Windows PowerShell 5.1:

```powershell
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -and ($_ -notmatch 'Houdini|Side Effects') }) -join ';'
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:OCIO = ""
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_icons_clean tests.test_audit_q1_2_p1_fixes tests.test_audit_q1_3_observability -v
```

Repo hygiene & static compliance gate:

```powershell
.\runtime\python\python.exe -s -B scripts/ci_guard.py
```

---

## Keyboard Shortcuts

| Shortcut | Context & Action |
| :--- | :--- |
| **Ctrl + N / O / S / Shift+S** | File: New, Open, Save, Save Project As (`.aZusd`) |
| **Ctrl + Z / Ctrl + Y / Ctrl + Shift+Z** | Undo / Redo |
| **Ctrl + ,** / **Esc** | Preferences dialog / Cancel active cook or inline rename |
| **Ctrl + Tab / Alt + 1..9** | Cycle / select active workspace pane tab |
| **Tab** | Node Editor & Material Network: node search & creation menu |
| **Y + LMB Drag** | Node Editor & Material Network: cut wires |
| **Ctrl + A / C / V / Alt + Drag** | Select all / Copy / Paste / Alt-drag clone |
| **Enter / Double-click → U** | Dive into `MaterialLibrary` / Builder → Jump up |
| **L / F2 / Ctrl + D** | Material Network: Auto-layout (`L`), Rename (`F2`), Duplicate (`Ctrl+D`) |
| **Delete / Backspace** | Delete selected nodes or wires |
| **Alt + LMB / MMB / RMB / Alt + Wheel** | 3D Viewport: Orbit / Pan / Zoom |
| **Q / T / E / R** | 3D Viewport Gizmo: Select (`Q`), Translate (`T`), Scale (`E`), Rotate (`R`) |
| **S / W / D / F** | 3D Viewport: Snapping (`S`), Wireframe (`W`), Display Settings (`D`), Frame (`F`) |
| **Shift + Drag / Shift + Wheel** | Timeline: `0.1`-frame sub-frame scrub |
| **F5** | ASCII USD Inspector: refresh |

---

## Project Structure

```text
USD_Composer/
├── usd_composer/
│   ├── core/            # DAG evaluator, NodeGraph, StageCache, Project, MaterialNetwork, Undo, Logging
│   ├── nodes/           # 33 @register_node Solaris LOP nodes
│   ├── schemas/         # OpenUSD codeless schemas + usd-mdl integration
│   ├── renderer/        # OpenGL 4.5 Deferred pipeline, shaders, OptiX 9.1 driver, DDS cache
│   ├── ui/              # PySide6 WorkspaceManager, Editors, Viewport, Timeline & ui/resources/icons/ (192 SVGs + ICO)
│   ├── resources/       # DM Sans font (+ OFL.txt)
│   └── main.py          # Application entry point (isolated runtime + CoreProfile 4.5 launch)
├── native/              # C++20/AVX2/OpenMP, CUDA & OptiX kernels, MaterialX ShaderGen, MDL SDK host
├── patches/             # Upstream SDK patches (plugin_loader_distiller.patch)
├── assets/              # Lightweight test_*.usda + cornell_box.usd fixtures (demo assets gitignored)
├── docs/                # Feature & workflow guides
├── scripts/             # Icon generator (generate_icons.py) and CI guard (ci_guard.py)
├── tests/               # Automated unit, MaterialX, USD, UI, and benchmark suites
├── .github/workflows/   # CI static/build checks and prebuilt SDK release automation
├── bootstrap_deps.ps1   # One-command dependency & native build script
├── requirements.txt     # Isolated Python dependencies (usd-core intentionally excluded)
├── setup_env.bat        # Relocatable openusd_sdk.pth + pip dependency setup
├── run_composer.bat     # Isolated application launcher
├── AGENTS.md            # AI coding agent engineering guide & invariants
├── GUIDE.md             # Detailed technical architecture handbook
├── LICENSE              # Apache License 2.0
└── THIRD_PARTY_NOTICES.md
```

---

## Current Limitations & Status

- **Windows Only:** Viewport GPU acceleration currently uses WGL (`wglGetCurrentContext`) and Windows CUDA/OptiX interop (`HWND`/WGL). Linux EGL/GLX portability is planned for a future milestone.
- **Prebuilt SDK Archive:** Option A in [`bootstrap_deps.ps1`](bootstrap_deps.ps1) downloads the published [`sdk-openusd-26.11-win64`](https://github.com/aZubiiidot/USD_Composer/releases/tag/sdk-openusd-26.11-win64) release archive (produced by [`.github/workflows/build-sdk-release.yml`](.github/workflows/build-sdk-release.yml)) with SHA-256 verification. Building locally from upstream sources remains available as an optional alternative via `-FromSource`.
- **Optional RTX Path Tracer:** NVIDIA CUDA Toolkit `12.6+`, OptiX SDK `9.1.0`, and an RTX-capable driver (`>= R590`) must be installed locally by the user. Without them, USD Composer builds cleanly (`-DUC_ENABLE_OPTIX=OFF`) with the full OpenGL 4.5 Deferred lookdev engine.
- **Intel `tbb12.dll` Alignment:** OpenUSD ships `tbb12.dll` (`2021.12.0`) while `pyoidn` ships `2023.1.0`. [`usd_composer/renderer/__init__.py`](usd_composer/renderer/__init__.py) registers OpenUSD DLL directories explicitly to prevent loader conflicts; avoid placing `pyoidn\oidn\bin` ahead of `OpenUSD-SDK\bin` on `PATH`.
- **MaterialX Upstream Limitation:** `ND_geompropvalueuniform_filename` fails MDL SDK compilation (`cannot convert 'texture_2d' to 'string'`) due to an upstream MaterialX `1.39.5` `MaterialXGenMdl` codegen issue.

---

## License & Third-Party Notices

USD Composer is licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 István Jákli-Pallai - aZubiii`).

| Component | License | Details |
| :--- | :--- | :--- |
| **USD Composer Source & Icons** | **Apache-2.0** | [`LICENSE`](LICENSE) |
| **OpenUSD (`0.26.11`)** | **TOST-1.0** | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |
| **MaterialX (`1.39.5`), `usd-mdl`, OIIO, Intel OIDN** | **Apache-2.0** | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |
| **NVIDIA MDL SDK (`2026.0.2`), Omni Core Materials (`2.1.0`), OCIO, nanobind, PyOpenGL, NumPy** | **BSD-3-Clause** | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |
| **`bc7enc_rdo`**, **`pyoidn`**, **Pillow** | **MIT / Unlicense / MIT-CMU** | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |
| **`PySide6` / `shiboken6` (`>=6.6 / 6.12.x`)** | **LGPL-3.0** | Dynamically installed via `pip` |
| **DM Sans Fonts** | **SIL OFL-1.1** | [`OFL.txt`](usd_composer/resources/fonts/OFL.txt) |
| **NVIDIA OptiX SDK (`9.1.0`)** | **Proprietary NVIDIA EULA** | **Not redistributed** — user-installed prerequisite |
