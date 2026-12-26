---
name: materialx-mdl-shadergen
description: Work safely on the 3-kit Material Network, UsdShade MaterialX authoring, C++ MaterialX 1.39.5 ShaderGen (MaterialXGenGlsl & MaterialXGenMdl), NVIDIA MDL SDK 2026.0.2 PTX Direct Callables, live arg_block updates, UDIMs, and BC5 normal parity.
---

# MaterialX & NVIDIA MDL ShaderGen (`P-1..P-4`)

Use this skill when modifying `core/material_network.py`, `core/material_usd_author.py`, `renderer/mtlx_serializer.py`, `renderer/material_compiler.py`, `renderer/mdl_parser.py`, `renderer/procedural_mtlx.py`, `renderer/shaders/mtlx_gbuffer.py`, `native/src/mtlx_shadergen.cpp`, `native/src/mdl_compiler.cpp`, or `native/kernels/mdl_tex_runtime.cu`.

## Real Architecture Facts (Do NOT Assume Python `MaterialX`!)

1. **No Python `MaterialX` Package:** All MaterialX 1.39.5 validation and codegen runs in **native C++** (`native/src/mtlx_shadergen.cpp`) linked against `third_party/OpenUSD-SDK/lib/MaterialX*` and exposed on `usd_composer_native`:
   - `mtlx_shadergen_available()`, `mtlx_shadergen_libraries_dir()`
   - `mtlx_validate(xml)`
   - `mtlx_generate_gbuffer_glsl(xml, material_name)` → `#version 450 core` MRT RT0–RT5 fragment shader + live uniform metadata
   - `mtlx_generate_mdl(xml, material_name)` → `MDL_1_10` source + `SHADER_INTERFACE_COMPLETE` params
2. **End-to-End MaterialX Flow:**
   - `MaterialNetworkGraph` (`core/material_network.py`) → `author_material_network()` (`core/material_usd_author.py`) writes `UsdShade.Material` + `UsdShade.Shader` prims.
   - `usdshade_to_mtlx_xml()` (`renderer/mtlx_serializer.py`) emits MaterialX 1.39 XML with `<nodegraph name="NG_<mat>">` and `<input name="<Node>__<param>">` interface bindings so slider drags update uniforms / MDL `arg_block`s in `< 0.1 ms` with zero recompile.
   - **OpenGL:** `MtlxGBufferShaderManager` (`shaders/mtlx_gbuffer.py`) compiles per `(ctx_token, topology_hash, is_cutout)`. Currently bypassed for `<UDIM>`, Translucent, and `show_textures=False` (`pipeline.py:2061-2095`).
   - **OptiX RTX:** `MaterialCompiler._try_compile_mtlx_mdl()` → `mtlx_generate_mdl()` → `MdlSdkContext::compile_mdl_source()` (`CLASS_COMPILATION`) → PTX Direct Callables + live `mdl_update_material_arguments()`.

## Critical Invariants & Known Pitfalls

1. **Single `INeuray` Ownership (`native/src/mdl_compiler.cpp`):**
   - `libmdl_sdk.dll` allows ONE `INeuray` per process. Always check `pxr::UsdMdlGetNeuray()` first; register via `pxr::UsdMdlInitialize(nr)`; call `pxr::UsdMdlShutdown()` *before* `INeuray::shutdown()` at exit (prevents `0xC0000409`).
   - Always wrap `IExpression` / Neuray COM pointers in `mi::base::Handle<T>` (never raw pointers).
2. **All 9 `optixDirectCall` Sites Must Pass `arg_block_ptr` (`native/kernels/optix_rt.cu`):**
   - Including cutout anyhit (`__anyhit__cutout`, `__anyhit__shadow_cutout`) and `_auxiliary` calls.
   - MDL runtime texture indices are **1-based** (`0` = invalid).
3. **Never Mutate Shared `CompiledMaterialIR` In Place:**
   - `MaterialCompiler.compile_prim()` caches `CompiledMaterialIR` by material/prim signature. Copy (`dataclasses.replace`) before applying per-prim `doubleSided` or `displayOpacity`.
4. **MaterialX Auto-Conversion Type Strictness (`core/material_usd_author.py`):**
   - Every emitted `ND_*` shader output type must match official MaterialX 1.39 stdlib (`third_party/OpenUSD-SDK/libraries/stdlib/stdlib_defs.mtlx`). *Known bug to fix:* `ND_luminance_color3/4` outputs `color3/4`, NOT `float` — chain with `ND_extract_color3/4` (`index=0`)!
5. **BC5 Normal Map & sRGB Consistency:**
   - BC5 stores only `(R, G)`; shaders MUST reconstruct `Z = sqrt(max(1e-6, 1.0 - dot(xy, xy)))` when `is_bc5` is set (in `deferred_gbuffer.py`, `mtlx_shadergen.cpp`, `optix_rt.cu`, and `mdl_tex_runtime.cu`).
   - Never enable BOTH hardware CUDA `tex_desc.sRGB = 1` AND software `srgb_to_lin_vec3()` on the same tile (causes $\gamma \approx 4.84$ double-gamma corruption).
6. **Thread Safety & Unicode Paths:**
   - `MdlSdkContext` and `MtlxShaderGenContext` must protect mutable Neuray DB / `Impl` initialization with a mutex before releasing Python GIL (`nb::gil_scoped_release`).
   - Use `uc_path::utf8_to_fs_path` and `LoadLibraryExW` on Windows (never narrow `CP_ACP` `fs::path(std::string)` / `LoadLibraryExA`).
7. **GL State Hygiene in `_draw_mtlx_gbuffer_pass` (`pipeline.py:3455-3508`):**
   - Always disable `GL_VERTEX_ATTRIB_ARRAY(9)` (`vbo_prev_pos`) after drawing MtlX batches, and avoid hashing texture file paths into `topology_hash` when only binding samplers.

## Verification Commands (Isolated)
Run relevant suites via `build-and-test-isolated`:
```powershell
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_mtlx_p1_foundation tests.test_mtlx_p2_shadergen tests.test_mtlx_p3_optix_mdl tests.test_gl_rtx_mtlx_parity tests.test_material_network_validation tests.test_mdl_live_arg_block -v
```
