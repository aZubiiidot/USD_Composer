# USD Composer — Műszaki Kézikönyv (2026 Évvégére Szinkronizált AI & Fejlesztői Útmutató)

Ez a dokumentum az `USDComposer` kódbázis **2026. december 23-án közvetlenül forráskódból ellenőrzött** (**176 forrásfájl, 100 246 LOC**) műszaki kézikönyve mind a 7 architekturális rétegre. A részletes évzáró audit, élő teszt/benchmark adatok, mérnöki viták és 2027-es tervek a [`docs/2027_audit/`](docs/2027_audit/01_MASTER_AUDIT_AND_INVENTORY.md) mappában, az AI-ügynököknek szánt gyorsbelépő és moduláris skillek pedig az [`AGENTS.md`](AGENTS.md) és `.agents/skills/*/SKILL.md` fájlokban találhatók.

---

## 1. Valós Tech Stack & Függőségi Mátrix

| Komponens | Ellenőrzött verzió / specifikáció | Helye / Licenc |
| :--- | :--- | :--- |
| **Python Runtime** | `3.11.18` (beágyazott, hordozható) | `runtime/python/python.exe` (PSF-2.0) |
| **GUI Framework** | `PySide6 6.12.0` (`shiboken6`, Qt6 + OpenGL 4.5 Core) | `usd_composer/ui/` (LGPL-3.0) |
| **OpenUSD SDK** | `0.26.11` (`(0, 26, 11)`, shared C++ SDK, `Lib/site-packages/pxr`) | `third_party/OpenUSD-SDK/` (**TOST-1.0**) |
| **MaterialX (C++ Natív)** | `1.39.5` (`MaterialXCore/Format/GenShader/GenGlsl/GenMdl` — **nincs Python `MaterialX` wheel!**) | `third_party/OpenUSD-SDK/` → `native/src/mtlx_shadergen.cpp` (Apache-2.0) |
| **usd-mdl Plugin** | NVIDIA Omniverse `usdMdl` Sdr plugin (+ `plugin_loader_distiller.patch`) | `third_party/usd-mdl/` (Apache-2.0) |
| **NVIDIA MDL SDK** | `2026.0.2` (`391700.2276`, `win-x86-64`) + `Omni Core Materials 2.1.0` | `third_party/MDL-SDK-2026.0.2-.../` & `third_party/mdl/core/` (BSD-3-Clause) |
| **NVIDIA OptiX SDK** | `9.1.0` (`OPTIX_VERSION`, OptiX-IR + PTX pipeline) | Külső telepítés `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0` (NVIDIA EULA — **nem terjeszthető!**) |
| **CUDA Toolkit** | `FindCUDAToolkit` (`optix_rt`: `sm_75`; fatbinek: `sm_75/80/86/89/100/120`, `sm_90`/PTX még hiányzik) | `native/CMakeLists.txt` |
| **Intel OIDN** | `pyoidn 2.5.1.0` (MIT wrapper + Intel OIDN 2.5.1 Apache-2.0 CUDA zero-copy + CPU fallback) | `usd_composer/renderer/oidn_denoiser.py` |
| **OIIO / OCIO / NumPy / Pillow** | `OpenImageIO 3.2.2.0`, `PyOpenColorIO 2.6.0`, `NumPy 2.2.6`, `Pillow 13.0.0`, `PyOpenGL 3.1.10` | `runtime/python/` |
| **C++ Binding** | `nanobind 3.1.0` (`STABLE_ABI`, `NB_STATIC`, C++20, `/O2 /arch:AVX2 /fp:precise /openmp`) | `native/CMakeLists.txt` (BSD-3-Clause) |
| **BCn Tömörítő** | `bc7enc_rdo` (csak `bc7enc.cpp` + `rgbcx.cpp` fordul) | `third_party/bc7enc_rdo/` (Dual MIT/Unlicense) |
| **OpenGL Profil** | `4.5 Core Profile` (GLSL 450, Compute + MDI + SSBO) | `usd_composer/main.py` |

> [!CAUTION]
> **OpenUSD ABI Védelem (`requirements.txt` & `setup_env.bat`):**  
> A [`requirements.txt`](requirements.txt) már **nem** tartalmaz `usd-core`-t, viszont hiányzik belőle a `nanobind` (CMake buildhez), a [`setup_env.bat`](setup_env.bat) 14. sora pedig a nem létező `third_party\OpenUSD-SDK\lib\python\pxr` mappát ellenőrzi a tényleges `Lib\site-packages\pxr` helyett. Soha ne telepíts PyPI `usd-core`-t a custom `OpenUSD-SDK` fölé!

---

## 2. Teljes Modul-Térkép (Mind a 7 Réteg — Valós 2026.12 Fájlszámokkal)

### 2.1 `usd_composer/core/` (16 `.py` fájl, 3 962 LOC) — Gráf, Material Network, Projekt, Színkezelés
- `graph.py` (341): `NodeGraph`, `NodeConnection` (ciklus-ellenőrzés bontás előtt, atomi `remove_nodes`, display fallback).
- `evaluator.py` (165): **`Evaluator`** (nem `GraphEvaluator`!) — Kahn topologikus rendezés, `evaluate_to_node(node_id, time_code) -> Optional[Usd.Stage]`, `StageCache` invalidálás node-törléskor, `request_cancel()`.
- `stage_cache.py` (34): `StageCache` (`get_layer`, `set_layer`, `get_stage`, `set_stage`, `invalidate`, `clear`).
- `parameters.py` (167): `Parameter`, `ParamType` (20 típus: `FLOAT`, `INT`, `STRING`, `BOOL`, `VEC2/3/4`, `INT2/3/4`, `COLOR3/4`, `CHOICE`, `FILE_LOAD`, `FILE_SAVE`, `PRIM_PATH`, `TEXT`, `BUTTON`, `LABEL`, `MULTIPARM`).
- `expressions.py` (198): `ExpressionEngine.resolve(text, node=...)` — tiszta regex csere (0 `eval`/`exec`); jelenleg **csak `$OS`, `$LASTPRIM`, `$DEFAULTPRIMITIVE`** implementált (`$F`/`$FF`/`$T`/`$HIP` még hiányzik).
- `undo.py` (572): **13 `QUndoCommand` alosztály** (`AddNodeCommand`, `RemoveNodeCommand`, `DeleteNodesCommand`, `SetNodesBypassCommand`, `ConnectCommand`, `DisconnectCommand`, `SetParameterCommand`, `TransformNodeCommand`, `MoveNodesCommand`, `RenameNodeCommand`, `TransformCameraNodeCommand`, `SetDisplayFlagCommand`, `SelectNodesCommand`).
- `material_network.py` (1 461): 3-kites Material Network modell (`MaterialNetworkGraph`, `MaterialBuilder`, `ShaderNodeInstance`, `ShaderConnection`, `MaterialKitRegistry`, Sdr + ASWF `.mtlx` metaadatok, `builder_is_displacement_driven`, `sanitize_usd_identifier`).
- `material_usd_author.py` (370): `author_material_network()` / `author_builder()` — `UsdShade.Material` + `UsdShade.Shader` + automatikus MaterialX típuskonverziók írása.
- `project.py` (98): `Project` — atomi `.tmp` + `fsync` + `os.replace` **`.aZusd`** (JSON) mentés/betöltés (`version: "1.0.0"` — migráció még nincs).
- `preferences.py` (284): `PreferencesManager`, `DEFAULT_PREFERENCES` (48 kulcs), `apply_runtime_preferences()`.
- `color_manager.py` (430): `ColorManager` singleton — OCIO 2.4 builtin **ACES 1.3** (`cg-config-v2.2.0_aces-v1.3_ocio-v2.4`), `get_views()` (valós config lekérdezés), `get_display_lut_3d()`, fájlszabályok.
- `prim_pattern.py` (431): `is_prim_pattern()`, **`resolve_prim_patterns()`** (rekurzív halmazkifejezés-értelmező: `*`, `**`, `{a,b}`, `%type:`, `%kind:`, `%purpose:`, `%collection:`, `%variant()`, `&`/`-`/`^`/`!`).
- `schema_catalog.py` (9): vékony re-export `get_available_primitive_types`-hoz.
- `xform_utils.py` (92): tiszta `Gf.Matrix4d` Houdini Solaris transzformációs mátrixmatek (`build_houdini_transform_matrix`, 0 `UsdGeom` hívás).

### 2.2 `usd_composer/schemas/` (2 `.py` + 3 plugin fájl, 577 LOC) — Custom USD Sémák & Plugin Izoláció
- `schema_registry.py` (555): `ensure_plugins_registered()` — regisztrálja `usdComposerSchemas` (`USDComposerAssetAPI`), `third_party/OpenUSD-SDK` és `third_party/usd-mdl` pluginokat, kiszűrve a Houdini/Karma/Pxr pluginokat; atexit `usdMdl` leállítás.

### 2.3 `usd_composer/nodes/` (31 `.py` fájl, 4 489 LOC) — 33 LOP Node
Automatikus felfedezés (`nodes/__init__.py`, `pkgutil.walk_packages`), akció-szerződés: `BaseNode.execute_action(self, action_name, context) -> Tuple[bool, str]`.

| Kategória | `node_type` értékek (**33 db**) | Portok (`in` → `out`) | USD Authoring szerep |
| :--- | :--- | :--- | :--- |
| **`Primitives` / `Primitive`** | `cube`, `sphere`, `cylinder`, `cone`, `capsule`, `plane`, `primitive`, `configure_primitive`, `instancer` | `input` → `output` | `UsdGeom` primitívek, `Kind`/visibility/purpose/`ModelAPI` DrawMode, `UsdGeom.PointInstancer` |
| **`Composition`** | `reference`, `payload_manager`, `set_variant`, `inherits`, `specializes` | `input` (`reference`: + `multi_inputs`) → `output` | `References`, `Payloads`, `VariantSets`, `Inherits`, `Specializes` |
| **`Workflow` / `Layer` / `Export`** | `merge`, `sublayer`, `configure_layer`, `rop_usd` | `merge`: `inputs` (`multi_input=True`); többi: `input` → `output` | `Sdf.Layer` sublayerezés, layer/stage metaadatok, `.usd`/`.usda`/`.usdc` export |
| **`Lighting` / `Lights & Cameras`** | `domelight`, `distantlight`, `spherelight`, `rectlight`, `disklight`, `cylinderlight`, `portallight`, `camera` | `input` → `output` | Mind a 7 `UsdLux` típus (`ShapingAPI`/`ShadowAPI`) és `UsdGeom.Camera` |
| **`Shading`** | `material_library`, `assign_material` | `input` → `output` | `MaterialNetworkGraph` (MaterialX/OpenPBR, PreviewSurface, NVIDIA MDL) + `MaterialBindingAPI` |
| **`Modify` / `Utility` / `Scripting`** | `transform`, `prune`, `collection`, `time_shift`, `python_script` | `input` → `output` | Solaris Xform, Deactivate/Invisible, `Usd.CollectionAPI`, `SdfLayerOffset`/Freeze, Python script |

### 2.4 `usd_composer/ui/` & `resources/` (54 `.py` fájl, 26 602 LOC + 80 SVG + 3 TTF)
- `main_window.py` (992), `workspace.py` (626), `graph_viewport_bridge.py` (691, **`GraphViewportBridgeMixin`**), `menu_builder.py` (321, `MenuBuilderMixin`), `preferences_dialog.py` (494), `theme.py` (336), `icon_manager.py` (117), `color_management/ocio_editor.py` (416).
  - Pontos `PANEL_TYPES` (`workspace.py:33-41`): `viewport`, `node_editor`, `parameters`, `scene_tree`, `scene_details`, `scene_layers`, `ascii_inspector` *(Timeline a főablak aljára rögzített sáv, nem dokkolható fül)*.
- `node_editor/` (8 fájl, 3 342 LOC): `panel.py` (3-szintű breadcrumb), `node_item.py`, `socket_item.py`, `connection_item.py`, `scene.py`, `view.py`, `tab_menu.py`.
- `material_network/` (8 fájl, 2 681 LOC): `panel.py`, `scene.py` (`MaterialNetworkSnapshotCommand`), `node_item.py`, `port_item.py` (18 adattípus), `wire_item.py`, `tab_menu.py` (**237 shader node**), `view.py`.
- `parameters/` (6 fájl, 5 968 LOC): `parameter_panel.py`, **`widget_factory.py` (2 842 LOC)**, `solaris_ui.py` (1 052), `multiparm_widget.py` (457), `expression_completer.py` (791). *(A régi `reference_widget.py` és `widgets.py` már megszűnt!)*
- `scene_graph/` (5 fájl, 2 770 LOC): `outliner_tree.py`, `details_panel.py`, `details_tabs.py`, `layers_panel.py`.
- `inspector/ascii_inspector.py` (262) & `timeline/` (3 fájl, 522 LOC: `ruler.py`, `transport_bar.py`).
- `viewport/` (12 fájl, 7 096 LOC): `viewport_widget.py` (`GLViewportWidget`), `display_panel.py`, `toolbar_menus.py`, `gizmo_interaction.py`, `hud_overlays.py`, `gizmo.py`, `camera_controller.py`, `hud_theme.py`, `selection.py`, `gl_renderer.py` (shim), `hydra_viewport.py` (deprecated alias shim, NEM Hydra/Storm!).

### 2.5 `usd_composer/renderer/` & `shaders/` (27 + 13 = 40 `.py` fájl, 41 968 LOC)
- **Pipeline & OpenGL Lookdev:** `pipeline.py` (**6 252 LOC**), `gl_postfx.py` (1 542), `gl_deformer.py` (885), `ltc_lut.py` (679), `material_ssbo.py` (675), `gl_picking.py` (667), `gl_shadows.py` (540), `gl_culler.py` (537), `math_culling.py` (244).
- **Geometria & Extraction:** `prim_extractors.py` (**3 862 LOC** — benne CPU Displacement `D-1..D-3` & adaptív tesszelláció), `geometry.py` (753), `curves_points.py` (548), `draw_mode.py` (353), `skel.py` (266), `scene_index.py` (210), `dirty_tracker.py` (205).
- **Shading, MaterialX, MDL & Textúrák:** `textures.py` (2 261), `procedural_mtlx.py` (1 549), `mdl_parser.py` (1 404), `material_compiler.py` (1 238), `mtlx_serializer.py` (627).
- **RTX / OptiX & Legacy GLSL PT:** `pathtracer.py` (2 813), `rtx_optix_engine.py` (1 280), `oidn_denoiser.py` (404), `tlas_builder.py` (345, legacy), `optix_interop.py` (119).
- **Shaderek (`shaders/`, 13 fájl, 11 620 LOC):** `pathtracer_shader.py` (1 965 — ebből 190 aktív `PathTracerDisplayShader`), `pathtracer_compute.py` (1 555, legacy), `deferred_gbuffer.py` (1 322), `clustered_lighting.py` (1 231), `pbr.py` (1 195 — Draft mód), `postfx.py` (1 041), `ssgi_ssr.py` (861 — benne `SSRDenoiseComputeShader`), `utility.py` (854), `common_glsl.py` (611), **`mtlx_gbuffer.py` (490)**, `gtao_compute.py` (276), `sky.py` (127).

### 2.6 `native/` (32 forrásfájl, 19 258 LOC) — C++20 / CUDA / OptiX / MDL / MaterialX DLL
- `CMakeLists.txt` (383) → `usd_composer_native.cp311-win_amd64.pyd` + `.optixir`/`.ptx`/`.fatbin` + 5 MDL DLL a `usd_composer/renderer/` alá másolva.
- `src/` (22 fájl): `optix_scene.cpp` (3 138), `mdl_compiler.cpp` (2 412), `usd_fast_extract.cpp` (1 591), `bindings.cpp` (1 398), **`mtlx_shadergen.cpp/hpp` (842/67)**, `dds_cache.cpp/hpp` (823/93), `gl_batch_dispatch.cpp/hpp` (646/97), `subdiv_topo.cpp` (620 — csak quad Catmull-Clark/bilinear, **NEM OpenSubdiv**), `optix_internal.hpp` (574), `mesh_decimator.cpp/hpp` (555/55 — **rács-clustering, NEM QEM**), `optix_interop.cpp` (540), `mesh_accel.cpp` (463), `optix_context.cpp` (396), `bvh_builder.cpp` (380), `native_ops.hpp` (139), `utf8_path.hpp` (67).
- `kernels/` (9 fájl): `optix_rt.cu` (3 207), `mdl_tex_runtime.cu` (1 119), `cuda_svgf.cu` (353), `restir_di.cuh` (244), `pt_types.h` (210), `restir_gi.cuh` (115), `vbo_sync.cu` (96), `mdl_tex_types.h` (92), `optix_interop_smoke.cu` (70).

### 2.7 `tests/` (106 `.py` fájl, 557 `def test_*` + új audit tesztek & benchmark suite)
Teljes futási eredmények és alrendszer-benchmarkok: [`docs/2027_audit/02_TEST_AND_BENCHMARK_REPORT.md`](docs/2027_audit/02_TEST_AND_BENCHMARK_REPORT.md).

---

## 3. Valós Adatfolyam & Pass-Sorrend

```text
[1] LOP Gráf & Material Network (core/ & nodes/)
    NodeGraph (DAG) ─▶ Evaluator.evaluate_to_node(display_id, tc) ─▶ StageCache ─▶ Usd.Stage
      └─ MaterialLibraryNode.material_network ─▶ author_material_network() ─▶ UsdShade

[2] UI Híd (ui/)
    ComposerMainWindow + GraphViewportBridgeMixin
      ├─ ParameterPanel (widget_factory / solaris_ui) ─▶ SetParameterCommand / 60 Hz disp scrub
      ├─ SceneGraphTree / Details / Layers / AsciiInspector / Timeline
      └─ GLViewportWidget.set_stage(stage)

[3] Kinyerés, Displacement & Anyagfordítás (renderer/ & native/)
    RenderPipeline.rebuild_from_stage(stage, tc)
      ├─ [C++ út] _NATIVE.usd_extract_stage_meshes() (GetPropertyStackWithLayerOffsets dedup + Auto-LOD)
      ├─ [Python út] GprimBatchExtractor + CPU Displacement (D-1..D-3) + subdiv_topo + SkelEvaluator
      ├─ MaterialCompiler ─▶ mtlx_serializer ─▶ C++ mtlx_generate_{gbuffer_glsl,mdl} / MdlSdkDistiller
      └─ TextureManager (OIIO/PIL + dds_cache.cpp sidecar .dds / .bc5.dds / .bc4.dds)

[4] Megjelenítés (OpenGL 4.5 Deferred vs. OptiX 9.1 RTX)
    ├─ [OpenGL Lookdev] Frustum/ScreenCull ─▶ Shadow Atlas (4 slot PCSS/PCF) ─▶ Compute Instance Cull ─▶
    │     G-Buffer MRT (Opaque + Cutout + MtlxGBuffer + Sky) ─▶ ClusterBuildCS (16×16×24, 512 fény) ─▶
    │     XeGTAO ─▶ Hi-Z ─▶ SSR (+Denoise) & SSGI (3-pass À-Trous) ─▶ ClusteredLightingCS (LTC+IBL) ─▶
    │     Jimenez SSSS ─▶ HDRComposite ─▶ 2-pass HDRTranslucent ─▶ TAA ─▶ Bloom + OCIO 33³ LUT ─▶ Overlays
    └─ [OptiX 9.1 RTX] OptixPathTracerEngine.sync_scene() (GAS/IAS + 20-vec4 IR + MDL/MtlX PTX + arg_block)
          └─ optix_rt.optixir (SER + ReSTIR DI/GI) ─▶ CUDA SVGF / Intel OIDN 2.5 zero-copy ─▶ PathTracerDisplayShader
```

---

## 4. Kritikus Architektúrális Invariánsok („NE TÖRD EL!”)

1. **Izolált PowerShell & 100% Standalone:** Houdini-mentes `PATH`, `PYTHONNOUSERSITE=1`, `PYTHONPATH=""`, `OCIO=""`, `.\runtime\python\python.exe -s -B -X faulthandler`. **SOHA** ne fűzz `2>&1`-et OpenUSD parancsokhoz PowerShell 5.1-ben! Soha ne hivatkozz `S:\WORK\DavinciWorkshop_USD\` vagy `rt_010_base.usda`-ra!
2. **Egyetlen `INeuray` Tulajdonjog (`native/src/mdl_compiler.cpp`):** `MdlSdkContext::init()` előbb `pxr::UsdMdlGetNeuray()`-t nézi; `mdl_shutdown()` belül meghívja `pxr::UsdMdlShutdown()`-t *mielőtt* `INeuray::shutdown(true)` futna (`0xC0000409` védelem).
3. **0% GPU Idle & `Exclusive` VRAM (`vram_residency_mode = "exclusive"`):** Nincs örökös idle `QTimer` (véges 7-frame burst); OpenGL ↔ RTX váltáskor kötelező `release_lookdev_vram(release_arrays=True)` ↔ `release_rtx_vram(release_optix=True, release_oidn=True)`.
4. **OpenGL 4.5 Core & WGL:** `BCn` `GL_TEXTURE_2D_ARRAY` csak `glCompressedTexSubImage3D`-vel; `gl_DrawID` TILOS; Fragmentben `textureGrad`, Compute-ban `textureLod`; minden GL cache monoton `ctx_token`-nel kulcsolva és `dispose_gl()`-lel takarítva; `Gf.Matrix4d[r, c]` tuple-indexelés.
5. **CUDA / OptiX & MDL / MaterialX:** `BCn` 4×4 alignment; MDL textúraindexek 1-alapúak; mind a 9 `optixDirectCall` átadja `arg_block_ptr`-t; tilos a dupla sRGB dekódolás; `cudaDeviceSynchronize()` + tábla-nullázás minden CUDA textúra-törlés előtt; ne mutálj megosztott `CompiledMaterialIR`-t in-place.
6. **AI-Native & GitHub Fegyelem (2027):** Ne bővíts `>1 500` soros fájlt új felelősséggel; tilos új csendes `except: pass`; minden UI/node módosításnál kötelező `QUndoCommand`, saját `24×24` SVG ikon és szintetikus teszt; lásd [`AGENTS.md`](AGENTS.md) és `.agents/skills/`.
