---
name: omniverse-audit-and-github-prep
description: Enforce IP/license compliance, clean <10 MB GitHub packaging, reproducible Windows bootstrap/FetchContent builds, 100% original SVG icon hygiene, and isolated NVIDIA-Omniverse/asset-validator integration.
---

# Omniverse Audit & GitHub Preparation

Use this skill when preparing public GitHub commits/releases, auditing licenses/assets/icons, maintaining `bootstrap_deps.ps1` / `.gitignore` / CI workflows, or integrating `NVIDIA-Omniverse/asset-validator` & `UsdPhysics`.

## 1. Strict GitHub IP & Binary Compliance Rules

### NEVER Commit to GitHub (Hard Legal / Size Blockers)
1. **Compiled / Copied Binaries in Source Tree:** `usd_composer/renderer/*.{dll,pyd,ptx,optixir,fatbin}`, `native/build/`, `*.pdb`, `*.lib`, `*.exp` (`libmdl_sdk.dll` = 113.9 MB and `libmdl_core.dll` = 110.0 MB exceed GitHub's hard 100 MB limit!).
2. **Prohibited Third-Party Assets (`assets/`):**
   - `assets/Kitchen_set/` & `assets/HumanFemale/` — **Pixar USD Asset EULA §3(e)** explicitly bans distribution without Pixar's written authorization.
   - `assets/{Animal_Skull,Axe,Bigleaf_Hydrangea,Historic_Mansion_Furniture_Chair_Mixed_Old_10,Mine_Cart,Trash_Bag}/` — **Quixel Megascans / FAB EULA** prohibits raw asset redistribution.
   - `assets/Davinci/` (2.07 GB) — NVIDIA Omniverse showcase assets, no redistribution license.
   - `assets/Gdansk_shipyard_buildings.exr` & `assets/AnimalSkull_Testscene.aZusd` (local `S:/` paths + prohibited assets).
   - **Allowlist ONLY** small project-authored synthetic fixtures (`!assets/test_*.usda`).
3. **NVIDIA OptiX SDK Headers / Installers:** Proprietary EULA — must remain a user-installed prerequisite (`OPTIX_SDK_DIR`). Zero `optix*.h` files may enter the repo.
4. **SideFX Houdini / Solaris SVGs:** All 80 legacy `.svg` files (`usd_composer/resources/icons/primitive.svg` and the 79 legacy SVGs under `usd_composer/ui/resources/icons/`) are SideFX-derived and MUST be replaced with original `24×24` SVGs before pushing publicly.
5. **Local / Private Files:** `runtime/`, `third_party/`, `shader_cache/`, `preferences/`, `scratch/`, `temp.md`, `optix7cache.db`, `*.dds`.

### License Attribution Requirements (`LICENSE` + `THIRD_PARTY_NOTICES.md`)
- Project license: **`Apache-2.0`** (root `LICENSE`).
- Mandatory notices in `THIRD_PARTY_NOTICES.md`:
  - **OpenUSD `0.26.11`:** **TOST-1.0** (Modified Apache-2.0 — note that local SDK install overwrote `LICENSE` with MaterialX's Apache-2.0!).
  - **MaterialX `1.39.5`, `usd-mdl`, Intel OIDN, OpenImageIO:** Apache-2.0.
  - **NVIDIA MDL SDK `2026.0.2` & Omni Core Materials `2.1.0`:** BSD-3-Clause (exclude 3 `CC-BY-ND 4.0` doc images from MDL SDK).
  - **`bc7enc_rdo`:** Dual MIT / Unlicense (fetch via CMake `FetchContent`; compile only `bc7enc.cpp` + `rgbcx.cpp`, never commit 39 MB `ispc.exe`).
  - **`PySide6` 6.12:** **LGPL-3.0** — safe as dynamically installed `pip` dependency; for portable binary distributions, preserve replaceable `PySide6` directory and bundle LGPLv3 text.
  - **`DM Sans` (`usd_composer/resources/fonts/`):** **SIL OFL-1.1** — include `OFL.txt`.

## 2. Reproducible Build & Path Hygiene Checklist
- [ ] `requirements.txt` contains `nanobind>=2.4` and **NEVER** `usd-core`.
- [ ] `setup_env.bat` checks `third_party\OpenUSD-SDK\Lib\site-packages\pxr` (NOT `lib\python\pxr`) and generates relative `openusd_sdk.pth`.
- [ ] `run_composer.bat` strips `Houdini|Side Effects` from `PATH` and sets `OCIO=`.
- [ ] Zero hardcoded machine paths (`S:\WORK\`, `C:\Users\`, `file:///s:/`) in `usd_composer/`, `native/`, `tests/`, `docs/`, `README.md`, `GUIDE.md`.
- [ ] CMake builds cleanly both WITH OptiX (`-DUC_ENABLE_OPTIX=ON`) and WITHOUT OptiX (`-DUC_ENABLE_OPTIX=OFF`, for GitHub Actions `windows-latest` CI).
- [ ] Static gate passes: `ruff check` (`F821` undefined-name = 0), SVG clean check (`0` `sodipodi`/`inkscape`/`xmlns:serif`/`Sketch`/`Adobe`/`houdini`/`karma`/`<filter>`), size check (repo `< 20 MB`, 0 files `> 5 MB`).

## 3. Isolated Omniverse Asset Validator Integration Rules
When integrating **`NVIDIA-Omniverse/asset-validator`** (`omni.asset_validator.core`):
1. **NEVER let `pip` pull PyPI `usd-core`:** Install with `--no-deps` (or pinned wheel) and assert in `tests/test_standalone_isolation.py` that `pxr.__file__` remains inside `third_party/OpenUSD-SDK/`.
2. **Non-Destructive Auto-Fix:** Route every validator `Suggestion` fix onto an explicit LOP override layer or `QUndoCommand` so artists can preview and `Ctrl+Z` fixes without corrupting source USD files.
3. **Companion LOPs:** Pair validator rules with `MetricsAssembler` (`Match Stage Units` for `upAxis`/`metersPerUnit`), `ConfigurePhysics` (`UsdPhysics` + collider wireframe), and `RopUsd` `openusd-exchange` export presets.
