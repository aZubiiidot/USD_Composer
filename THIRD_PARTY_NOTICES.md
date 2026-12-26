# Third-Party Notices and Attribution

**USD Composer** (`Apache-2.0`) links against, builds from source, or orchestrates several open-source libraries, fonts, assets, and optional proprietary SDKs during local development and runtime execution. None of the third-party binary SDKs or proprietary installers are committed to this Git repository; they are fetched or installed locally via [`bootstrap_deps.ps1`](bootstrap_deps.ps1) and user prerequisites.

---

## Component & License Matrix

| Component | Version | License | Inclusion Mode | Source / Upstream | Notes & Compliance Conditions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenUSD** | `0.26.11` (`26.11`) | **TOST-1.0** (Tomorrow Open Source Technology License, Modified Apache-2.0) | Prebuilt SDK ZIP or source build (`third_party/OpenUSD-SDK`) | <https://github.com/PixarAnimationStudios/OpenUSD> | **Important:** OpenUSD uses TOST-1.0, not plain Apache-2.0. Note that OpenUSD's `build_usd.py --materialx` overwrote the top-level `third_party/OpenUSD-SDK/LICENSE` file with MaterialX's `Apache-2.0` text; Pixar's TOST-1.0 license governs OpenUSD itself. Do not install PyPI `usd-core` on top of this SDK. |
| **MaterialX** | `1.39.5` | **Apache-2.0** | Bundled inside OpenUSD SDK (`MaterialXCore`, `MaterialXGenGlsl`, `MaterialXGenMdl`) | <https://github.com/AcademySoftwareFoundation/MaterialX> | Linked natively in `usd_composer_native`. |
| **NVIDIA `usd-mdl`** | Head / `0.x` | **Apache-2.0** (`UsdPreviewSurface.usda` TOST-1.0) | Prebuilt SDK ZIP or source build (`third_party/usd-mdl`) | <https://github.com/NVIDIA-Omniverse/usd-mdl> | Built with local patch [`patches/plugin_loader_distiller.patch`](patches/plugin_loader_distiller.patch) to preload `mdl_distiller`. |
| **NVIDIA MDL SDK** | `2026.0.2` (`391700.2276`) | **BSD-3-Clause** *(source & runtime DLLs)* | External ZIP fetched by `bootstrap_deps.ps1` (`third_party/MDL-SDK-*`) | <https://github.com/NVIDIA/MDL-SDK> | **Exclusions per `LICENSE_IMAGES.md`:** Documentation images `doc/images/mdl_material_examples.jpg`, `doc/images/mdl_local_coordinates.jpg`, and `doc/images/mdl_icon.png` are **CC-BY-ND 4.0** and must remain excluded from any derivative bundles. Example resources under `examples/mdl/nvidia/sdk_examples/` are **CC0 1.0**. |
| **NVIDIA Omni Core Materials** | `2.1.0` | **BSD-3-Clause** & **Apache-2.0** (`source/mdl/materialx`) | Optional external package fetched by `bootstrap_deps.ps1` (`third_party/mdl/core`, opt-out `-NoCoreMdl`) | <https://github.com/NVIDIA-Omniverse/omni-core-materials> | Preserve `PACKAGE-LICENSES/omni-core-materials-LICENSE.md` when staging locally. |
| **`bc7enc_rdo`** | Pinned commit | **Dual MIT / Unlicense** *(chosen: MIT)* | CMake `FetchContent` / `third_party/bc7enc_rdo` | <https://github.com/richgel999/bc7enc_rdo> | Only `bc7enc.cpp` and `rgbcx.cpp` are compiled into `usd_composer_native`. `ispc.exe` (Apache-2.0 `bc7e.ispc` compiler binary) is **excluded** and unused. |
| **`PySide6` & `shiboken6`** | `6.12.0` | **LGPL-3.0** | Dynamically installed via `pip` (`requirements.txt`) | <https://wiki.qt.io/Qt_for_Python> | Dynamically imported Python packages. For any future portable binary release, keep `PySide6`/`shiboken6` replaceable on disk and bundle the LGPL-3.0 license text. |
| **`pyoidn`** & **Intel OIDN** | `2.5.1.0` | `pyoidn`: **MIT** / Intel OIDN: **Apache-2.0** | Dynamically installed via `pip` (`requirements.txt`) | <https://github.com/OpenImageDenoise/oidn> | CUDA shared zero-copy and CPU fallback denoiser. |
| **OpenImageIO (`OIIO`)** | `3.2.2.0` | **Apache-2.0** | Dynamically installed via `pip` (`requirements.txt`) | <https://github.com/AcademySoftwareFoundation/OpenImageIO> | Image I/O (`EXR`, `HDR`, `PNG`, `JPG`, `TIFF`). |
| **PyOpenColorIO (`OCIO`)** | `2.6.0` | **BSD-3-Clause** | Dynamically installed via `pip` (`requirements.txt`) | <https://github.com/AcademySoftwareFoundation/OpenColorIO> | Built-in ACES 1.3 display/view LUT generation. |
| **`nanobind`** | `3.1.0` | **BSD-3-Clause** | Installed via `pip` (`requirements.txt`) + statically compiled glue | <https://github.com/wjakob/nanobind> | C++20/Python 3.11 extension bindings (`usd_composer_native`). |
| **`PyOpenGL`** | `3.1.10` | **BSD-3-Clause** | Installed via `pip` (`requirements.txt`) | <https://github.com/mcfletch/pyopengl> | OpenGL 4.5 Core viewport bindings. |
| **`NumPy`** | `2.2.6` | **BSD-3-Clause** | Installed via `pip` (`requirements.txt`) | <https://github.com/numpy/numpy> | CPU array math and native zero-copy buffer interop. |
| **`Pillow`** | `13.0.0` | **MIT-CMU** *(Historical Permission Notice and Disclaimer)* | Installed via `pip` (`requirements.txt`) | <https://github.com/python-pillow/Pillow> | Texture utilities and ICO generation (`generate_icons.py`). |
| **DM Sans Font** | — | **SIL OFL-1.1** | Repository font assets (`usd_composer/resources/fonts/DMSans-*.ttf`) | <https://github.com/googlefonts/dm-sans> | Full license text included at [`usd_composer/resources/fonts/OFL.txt`](usd_composer/resources/fonts/OFL.txt). |
| **`assets/cornell_box.usd`** | — | **Public Domain data acknowledgment** | Tracked minimal test fixture (`10.7 KB`) | Pablo Delgado public domain Cornell Box dataset (`assetInfo.Acknowledgment`) | Self-contained USD fixture with no external textures or sublayers. |
| **NVIDIA OptiX SDK** | `9.1.0` | **Proprietary NVIDIA OptiX EULA** | **NOT REDISTRIBUTED** (User-installed prerequisite) | <https://developer.nvidia.com/rtx/ray-tracing/optix> | Required **only** for compiling RTX Path Tracer support (`UC_ENABLE_OPTIX=ON`). No OptiX SDK headers, libraries, or installers are shipped in this repository. Build succeeds without OptiX using `-DUC_ENABLE_OPTIX=OFF`. |
| **USD Composer Icon System** | `1.0` (`192` SVGs + `1` ICO) | **Apache-2.0** | Tracked vector assets (`usd_composer/ui/resources/icons/`) | Generated by [`scripts/generate_icons.py`](scripts/generate_icons.py) | 100% original Qt SVG Tiny 1.2 artwork; zero SideFX/Houdini/Karma or proprietary icons. |

---

## Key Redistribution & Usage Rules

1. **No SideFX / Houdini / External Commercial Assets:**
   All third-party demo scenes (Pixar `Kitchen_set` / `HumanFemale` governed by the Pixar USD Asset EULA §3(e), Quixel Megascans / FAB assets, NVIDIA Omniverse showcase assets, and external HDRIs) are excluded via `.gitignore` and must never be committed or redistributed.
2. **No Precompiled Binaries in Git:**
   All compiled extensions, `.dll`, `.pyd`, `.ptx`, `.optixir`, and `.fatbin` artifacts are generated locally at build/bootstrap time and excluded from version control.
3. **MSVC & Intel TBB Redistributable Notice on Clean Windows Systems:**
   - The native module uses MSVC C++20 STL (`MSVCP140*.dll`) and OpenMP (`VCOMP140.DLL`), requiring the Microsoft Visual C++ 2015–2022 Redistributable (`vc_redist.x64.exe`).
   - OpenUSD bundles `tbb12.dll` (`2021.12.0`) while `pyoidn` ships `tbb12.dll` (`2023.1.0`). Do not mix their directories on `PATH`; `usd_composer/renderer/__init__.py` explicitly registers OpenUSD's `bin/` directory before loading native modules.
