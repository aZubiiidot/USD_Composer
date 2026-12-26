# AGENTS.md — USD Composer AI Engineering Guide

Welcome to **USD Composer** — a standalone, Houdini Solaris–inspired **OpenUSD v26.11** procedural LOP node-graph editor, 3-kit Material Network (MaterialX / PreviewSurface / NVIDIA MDL), and dual-engine (**OpenGL 4.5 Core Deferred Lookdev** + **NVIDIA OptiX 9.1 RTX Path Tracer**) workstation.

This file is the canonical entry point for any AI coding agent or developer opening this repository in 2027+.

---

## 1. Tech Stack & Codebase Scale (Verified 2026-12-23)

- **Codebase:** `176` production source files, **`100,246` LOC** (`usd_composer/` + `native/src/` + `native/kernels/` + `native/CMakeLists.txt`), plus `106+` test files (`557+` `def test_*`).
- **Python Runtime:** Embedded `runtime/python/python.exe` (**Python 3.11.18**), **PySide6 6.12.0**, PyOpenGL 3.1.10, NumPy 2.2.6, Pillow 13.0, OpenImageIO 3.2.2, PyOpenColorIO 2.6.0, `pyoidn` 2.5.1 (Intel OIDN CUDA zero-copy + CPU fallback), `nanobind` 3.1.0.
- **Native SDKs (`third_party/` — NOT PyPI `usd-core`!):**
  - **OpenUSD `0.26.11`** (`third_party/OpenUSD-SDK/`, TOST-1.0) with bundled C++ **MaterialX 1.39.5** (`MaterialXGenGlsl` + `MaterialXGenMdl` linked natively into `usd_composer_native` — there is NO Python `MaterialX` wheel!).
  - **NVIDIA `usd-mdl`** (`third_party/usd-mdl/`, Apache-2.0) + **NVIDIA MDL SDK `2026.0.2`** (`BSD-3-Clause`) + **Omni Core Materials `2.1.0`** (`third_party/mdl/core/`).
  - **NVIDIA OptiX SDK `9.1.0`** (external user install at `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0`, proprietary EULA — never commit!).
  - **`bc7enc_rdo`** (MIT/Unlicense — only `bc7enc.cpp` + `rgbcx.cpp` compiled).
- **Native Module (`native/` → `usd_composer/renderer/usd_composer_native.cp311-win_amd64.pyd`):** C++20 (`/O2 /arch:AVX2 /fp:precise /openmp`) + CUDA/NVCC (`.optixir`, `.ptx`, `.fatbin`).

---

## 2. 2027 Master Documentation Map (`docs/2027_audit/`)

Before planning major changes, consult the source-verified 2027 audit suite:

1. **[`docs/2027_audit/01_MASTER_AUDIT_AND_INVENTORY.md`](docs/2027_audit/01_MASTER_AUDIT_AND_INVENTORY.md)** — Complete 33-LOP-node + Material Network + OpenGL/OptiX/Native inventory, all 12 active P0 / 26+ P1 bugs with `file:line`, Top-20 refactor map, 80/80 Houdini SVG icon audit, and GitHub IP/license compliance matrix.
2. **[`docs/2027_audit/02_TEST_AND_BENCHMARK_REPORT.md`](docs/2027_audit/02_TEST_AND_BENCHMARK_REPORT.md)** — Exhaustive execution results of all 106+ tests, live subsystem benchmarks (init, C++ vs Python extraction, 1080p OpenGL GPU/CPU passes, 1080p OptiX ReSTIR/SVGF/OIDN, MaterialX ShaderGen, DDS BCn, RAM/VRAM Exclusive residency), performance bug ranking, and new test coverage.
3. **[`docs/2027_audit/03_ARCHITECTURE_COUNCIL_DEBATES.md`](docs/2027_audit/03_ARCHITECTURE_COUNCIL_DEBATES.md)** — 11 architectural decisions by the 6-specialist council (Strangler-Fig refactor, Legacy GLSL PT deprecation, GitHub hybrid bootstrap, GL MaterialX `<UDIM>` parity, Omniverse Asset Validator, OpenGL+OptiX+CUDA `DLSS-RR` vs Vulkan, `.aZusd` v2, OpenSubdiv + GPU displacement, Fail-Loud security).
4. **[`docs/2027_audit/04_GITHUB_BUILD_AND_ICON_PLAN.md`](docs/2027_audit/04_GITHUB_BUILD_AND_ICON_PLAN.md)** — Clean `<10 MB` GitHub repo layout, `.gitignore`, `bootstrap_deps.ps1` + CMake `FetchContent`, GitHub Actions CI, `Apache-2.0` + `THIRD_PARTY_NOTICES.md`, and 1:1 replacement spec for all 80 Houdini SVGs + ~110 new original SVGs.
5. **[`docs/2027_audit/05_ROADMAP_2027.md`](docs/2027_audit/05_ROADMAP_2027.md)** — Full Q1–Q4 2027 execution roadmap, new LOP nodes, Omniverse Validator, Offline Multi-AOV EXR `RopRender`, CUDA `DLSS-RR`, and KPI targets.
6. **[`docs/2027_audit/06_DEEP_DIAGNOSTICS_AND_COMPAT_AUDIT.md`](docs/2027_audit/06_DEEP_DIAGNOSTICS_AND_COMPAT_AUDIT.md)** — Root causes of `0xC0000409` (`CoreProfile QOpenGLWidget::paintEvent` `QPainter(self)` + un-flushed `DeferredDelete`), `rc=3` (`test_ui_viewport_reference.py:292`), and `30.26s` OptiX init (`OPTIX_CACHE_PATH` miss + NVCC 13.5 PTX + `pathtracer.py:2038`), `usdchecker.exe` strict authoring audit, 222-node MaterialX GL45+MDL sweep (`170/221`), PE binary DLL/VC++/`tbb12` audit, unified Keymap/DragDrop/HiDPI audit, and cyclic soak leak telemetry.
7. **[`README.md`](README.md)** & **[`GUIDE.md`](GUIDE.md)** — Synchronized end-of-2026 project overview & technical handbook.

---

## 3. Non-Negotiable Engineering Invariants ("DO NOT BREAK")

1. **Isolated PowerShell Execution (MANDATORY on EVERY Python/CMake/Test Command):**
   - Always strip `Houdini|Side Effects` from `PATH`, set `PYTHONNOUSERSITE=1`, `PYTHONPATH=""`, `OCIO=""`, and invoke `.\runtime\python\python.exe -s -B -X faulthandler`.
   - **NEVER** append `2>&1` to OpenUSD commands in Windows PowerShell 5.1.
   - **NEVER** `pip install usd-core` into `runtime/python/` — it destroys custom `OpenUSD-SDK` C++ ABI and `usdMdl`.
2. **External Folder & IP Prohibitions:**
   - **NEVER** touch `S:\WORK\DavinciWorkshop_USD\`, run `rt_010_base.usda`, or write `.dds` files outside the workspace / `tempfile`!
   - **NEVER** hardcode machine-local paths (`S:\WORK\...`, `C:\Users\...`) in code, tests, or docs. All new tests must run on synthetic `tempfile` scenes or small `assets/test_*.usda` fixtures.
   - **NEVER** commit compiled binaries (`*.dll`, `*.pyd`, `*.ptx`, `*.optixir`, `*.fatbin`), `native/build/`, `third_party/`, `runtime/`, Pixar/Quixel/DaVinci assets, OptiX SDK headers, or Houdini-derived SVGs.
3. **Single `INeuray` Ownership (`native/src/mdl_compiler.cpp`):**
   - `libmdl_sdk.dll` permits only one `INeuray` per process. Always arbitrate with `pxr::UsdMdlGetNeuray()` / `pxr::UsdMdlInitialize()` and shut down `UsdMdlShutdown()` *before* `INeuray::shutdown()` to prevent `0xC0000409` exit crashes.
4. **OpenGL 4.5 Core, WGL & `Exclusive` VRAM Discipline:**
   - `glTexStorage3D` `BCn` `GL_TEXTURE_2D_ARRAY` uploads ONLY via `glCompressedTexSubImage3D`.
   - `gl_DrawID` is FORBIDDEN in GLSL 4.50. Use `textureGrad` in fragment shaders and `textureLod` in `#ifdef COMPUTE_SHADER`.
   - Every GL cache must key by monotonic `ctx_token` (never raw WGL `HGLRC` alone) and implement `dispose_gl()` under an active `makeCurrent()` context.
- NEVER construct `QPainter(self)` inside `GLViewportWidget.paintEvent()` or `paintGL()` on an OpenGL 4.5 `CoreProfile` `QOpenGLWidget` (corrupts Qt6 `QOpenGL2PaintEngineEx` teardown → `0xC0000409` when `DeferredDelete` is un-flushed; use a transparent child overlay widget + flush `QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)` in UI test teardown).
- Ensure `OPTIX_CACHE_PATH` points to a writable directory (`optixDeviceContextSetCacheEnabled`), keep `optix_cache` errors visible in logs, and keep legacy `pt_shader.ensure_compiled()` gated behind `if not self._use_optix_active():` (`pathtracer.py:2038`).
   - Preserve 0% GPU idle (finite 7-frame burst, no permanent idle `QTimer`) and `Exclusive` VRAM switching (`release_lookdev_vram` ↔ `release_rtx_vram`).
   - Always use tuple indexing `Gf.Matrix4d[r, c]` in Pixar Python code.
5. **CUDA / OptiX & MaterialX / MDL Rules:**
   - `BCn` CUDA textures align to `4×4`; MDL runtime texture indices are **1-based** (`0` = invalid); all 9 `optixDirectCall` call sites in `optix_rt.cu` must pass `arg_block_ptr`; never double-decode sRGB on BC7 tiles.
   - Never mutate shared cached `CompiledMaterialIR` instances in place.
6. **File Size & Code Quality Discipline (2027 Rule):**
   - Do NOT add new features to files >1,500 LOC (`pipeline.py`, `prim_extractors.py`, `optix_scene.cpp`, `widget_factory.py`) — extract a dedicated submodule first.
   - Never add silent `except Exception: pass`; use `logging.getLogger(__name__)`.
   - Every user-facing graph/node/parameter edit must push a `QUndoCommand`.

---

## 4. Modular AI Skills Index (`.agents/skills/`)

Load the relevant skill **before** touching that subsystem:

| Skill | Path | When to Use |
| :--- | :--- | :--- |
| **`build-and-test-isolated`** | [`.agents/skills/build-and-test-isolated/SKILL.md`](.agents/skills/build-and-test-isolated/SKILL.md) | Building `native/` CMake Release, running isolated Python/unittest/benchmarks, avoiding Houdini/OCIO/PowerShell `2>&1` pitfalls. |
| **`add-lop-node`** | [`.agents/skills/add-lop-node/SKILL.md`](.agents/skills/add-lop-node/SKILL.md) | Creating or modifying any `@register_node` LOP node, USD authoring, `validate_prim_path`, `IsInstanceProxy`, metadata/session preservation, Undo, icon & tests. |
| **`materialx-mdl-shadergen`** | [`.agents/skills/materialx-mdl-shadergen/SKILL.md`](.agents/skills/materialx-mdl-shadergen/SKILL.md) | Editing Material Network, `material_usd_author.py`, `mtlx_serializer.py`, C++ `mtlx_shadergen.cpp`, `MtlxGBufferShader`, `MdlSdkContext`, `arg_block`, `<UDIM>`, or `BC5`. |
| **`displacement-and-subdiv`** | [`.agents/skills/displacement-and-subdiv/SKILL.md`](.agents/skills/displacement-and-subdiv/SKILL.md) | Working on MaterialX displacement (`D-1..D-3`), adaptive tessellation, `subdiv_topo.cpp`, `metersPerUnit`, or 60 Hz live displacement scrubbing. |
| **`gl-optix-vram-invariants`** | [`.agents/skills/gl-optix-vram-invariants/SKILL.md`](.agents/skills/gl-optix-vram-invariants/SKILL.md) | Editing OpenGL 4.5 Deferred/Draft passes, shaders, `.dds` BCn sidecars, OptiX 9.1 GAS/IAS/ReSTIR/SVGF/OIDN, GL↔CUDA interop, or `Exclusive` VRAM residency. |
| **`ui-pyside6-and-undo`** | [`.agents/skills/ui-pyside6-and-undo/SKILL.md`](.agents/skills/ui-pyside6-and-undo/SKILL.md) | Editing `usd_composer/ui/` panels, `WorkspaceManager`, `QUndoStack`, `ParameterPanel`, `Timeline`, `GLViewportWidget`, `shiboken6.isValid()`, or SVG icons. |
| **`omniverse-audit-and-github-prep`** | [`.agents/skills/omniverse-audit-and-github-prep/SKILL.md`](.agents/skills/omniverse-audit-and-github-prep/SKILL.md) | Preparing GitHub releases, `.gitignore`/`LICENSE`/`THIRD_PARTY_NOTICES`, `bootstrap_deps.ps1`, Houdini SVG replacement, or `NVIDIA-Omniverse/asset-validator` integration. |

---

## 5. Immediate January 2027 Starting Priorities

1. **Close all 12 P0 bugs + `0xC0000409` / `30.26s` runtime blockers** (start with `shaders/pbr.py:1195` Draft regression, `ui/viewport/viewport_widget.py:678` CoreProfile `paintEvent` overlay → child widget + `DeferredDelete` flush, `usd_composer/__init__.py` writable `OPTIX_CACHE_PATH` + `pathtracer.py:2038` guard (`30.26s → 76ms` warm), `ui/viewport/toolbar_menus.py:577` missing `pxr` imports, `nodes/utility/python_script.py:69` RCE `_trusted` bypass, and `native/src/optix_scene.cpp:1247` `GL_R32F` IES crash).
2. **Fix authoring, ShaderGen & UI test compatibility** (`test_ui_viewport_reference.py:292` `_draw_grid_labels` `rc=3`; `usdchecker` `defaultPrim` / `RopUsd` `Root Layer Only` `@anon:` / `PreviewSurface` `normal3f` + `raw` + scale/bias; `mtlx_serializer` `BSDF`/`EDF` `token→string` + matrix CSV + `int/bool` conversions; `MainWindow.eventFilter` `SceneGraphDetails` shadowing & `Details/Layers` `Ctrl+C` `TypeError`; replace 80 Houdini SVGs + `test_icons_clean.py` + `ruff F821` CI gates).
3. **Finalize clean `<10 MB` GitHub launch & portable VC++ (`MSVCP140`/`VCOMP140`) / `tbb12` alignment** (`LICENSE`, `THIRD_PARTY_NOTICES.md`, hardened `.gitignore`, `bootstrap_deps.ps1`, `setup_env.bat`/`run_composer.bat` fixes).
