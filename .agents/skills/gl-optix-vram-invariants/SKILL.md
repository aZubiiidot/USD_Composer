---
name: gl-optix-vram-invariants
description: Preserve strict OpenGL 4.5 Core, WGL context token, OptiX 9.1 CUDA/GL interop, BC4/BC5/BC7 DDS sidecar, 0% GPU idle, and Exclusive 8 GB VRAM residency invariants across renderer/ and native/.
---

# OpenGL 4.5, OptiX 9.1 & 8 GB VRAM Invariants

Use this skill whenever modifying `usd_composer/renderer/`, `usd_composer/renderer/shaders/`, `native/src/optix_*.cpp`, `native/src/dds_cache.cpp`, `native/src/gl_batch_dispatch.cpp`, or `native/kernels/*.cu`.

## 1. OpenGL 4.5 Core & WGL Invariants
1. **Compressed 2D Texture Arrays:** `glTexStorage3D` `BCn` (`BC4`/`BC5`/`BC7`) `GL_TEXTURE_2D_ARRAY` layers MUST be uploaded strictly via `glCompressedTexSubImage3D` (never `glTexSubImage3D`).
2. **GLSL 4.50 Restrictions:**
   - `gl_DrawID` is **FORBIDDEN** in GLSL 4.50 Core.
   - Use `textureGrad` in Fragment shaders and `textureLod` inside `#ifdef COMPUTE_SHADER`.
   - Always sanitize `NaN`/`Inf` before HDR composite/TAA/OIDN.
3. **Shader Lifecycle (`GLShaderProgramMixin`):**
   - Every shader wrapper must inherit `GLShaderProgramMixin` (`renderer/math_culling.py`), implement `dispose_gl()` (and reset flags like `_tried = False`), and ONLY clear `self.is_valid = False` on failure (`if not linked:`), **NEVER unconditionally in `finally:`** (see P0-01 regression in `shaders/pbr.py:1195`!).
4. **Monotonic WGL Context Tokens:**
   - Windows WGL reuses `HGLRC` handle values across destroyed/recreated contexts. Every GL cache (`TextureManager`, `MtlxGBufferShaderManager`, `ltc_lut`, `_GridTextTextureCache`) MUST key by monotonic `ctx_token` (`TextureManager.register_current_context()`) and ONLY delete handles belonging to the *current* context under `makeCurrent()`.
5. **GL State Hygiene:**
   - Restore `GL_VERTEX_ATTRIB_ARRAY(9)` (`vbo_prev_pos`), `GL_TEXTURE13`/`GL_TEXTURE14`, SSBO slot `4`, `GL_PACK_ALIGNMENT`, `GL_CULL_FACE`, and `GL_ACTIVE_TEXTURE` after custom passes or C++ WGL dispatches.
   - `pipeline.py:12` sets `OpenGL.ERROR_CHECKING = False` globally for performance; explicitly assert `GL.glGetError() == 0` in tests and after pass changes.
6. **0% GPU Idle:**
   - Never leave a permanent running `QTimer` repaint loop in `GLViewportWidget`. Use finite `_start_gl_convergence_burst(7)` after interaction.

## 2. Exclusive 8 GB VRAM Residency Invariants (`vram_residency_mode = "exclusive"`)
Target GPU baseline is **8 GB VRAM** (e.g. RTX 3070 Ti):
- **OpenGL → RTX switch:** MUST call `renderer.release_lookdev_vram(release_arrays=True, ctx_token=...)` (releases G-Buffer, HDR, shadow atlas, Mega-VBO, GPU mesh cache, culler, SSBOs, MtlX shaders, and context texture arrays).
- **RTX → OpenGL switch:** MUST call `pathtracer.release_rtx_vram(release_optix=True, release_oidn=True)` (releases OptiX GAS/IAS/AOVs/tiles/lights, OIDN CUDA buffers, PT FBOs) and verify `get_vram_usage()["total_bytes"] == 0`.
- **Stage reload:** Never trigger `release_rtx_vram` on every cook when only a parameter/transform changed; only invalidate stale textures via `prune_native_textures(active_keys)` and keep `vram_guard_active` reset per new stage (no sticky trap!).
- **No Legacy GLSL PT Overhead Under OptiX:** Always guard legacy GLSL PT shader compilation (`pathtracer.py:2038`) and CPU split-BVH rebuild (`notify_interactive_transform:1141`) behind `if not self._optix_active:`.

## 3. OptiX 9.1 / CUDA / DDS Sidecar Invariants
1. **CUDA Synchronization Before Destroying Handles:**
   - ALWAYS call `cudaDeviceSynchronize()`, null out `d_tile_texs_`, and call `sync_mdl_tex_handler_tile_table()` BEFORE destroying `cudaTextureObject_t` — including on **key overwrite** in `upload_native_tile*` and before freeing GAS in `remove_prototype`!
2. **GL↔CUDA Float Format Mapping (`optix_scene.cpp:1247`):**
   - `map_read_gl_tex` MUST treat **all** GL float formats (`GL_R16F`, `GL_R32F`, `GL_RG16F/32F`, `GL_RGB16F/32F`, `GL_RGBA16F/32F`) as `is_float = true` (`cudaReadModeElementType`), or `GL_R32F` IES LUTs fail with `cudaErrorInvalidValue`.
3. **4×4 BCn Alignment & Single sRGB Decode:**
   - CUDA BC4/BC5/BC7 mip levels align to `4×4`; never combine `tex_desc.sRGB = 1` with software `srgb_to_lin_vec3()`.
   - Sidecar `.dds` uses role suffixes (`.dds` BC7, `.bc5.dds` BC5, `.bc4.dds` BC4), per-path Python lock, and unique PID/TID `.tmp` + atomic `MoveFileExW`.
   - Always validate `dwWidth`/`dwHeight <= 32768`, overflow-free mip size, and `offset + sz <= file_size` in `dds_cache.cpp`.
4. **Fatbin Forward Compatibility (`native/CMakeLists.txt`):**
   - Include `sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` AND a `compute_XX` PTX fallback for `vbo_sync.fatbin` and `cuda_svgf.fatbin`.
5. **ReSTIR & CUDA SVGF:**
   - Only pass `spec_albedo_dev_ptr()` to `cuda_svgf` when ReSTIR populated it for the current frame; never read stale roughness from an older ReSTIR-on frame.
   - Check `isfinite()` BEFORE blending into progressive accumulation so a single `+Inf` sample never wipes pixel history.

## Verification Commands (Isolated)
```powershell
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_vram_residency_lifecycle tests.test_dds_bc_cache tests.test_optix_bc_mip_textures tests.test_many_lights_perf tests.test_denoiser_quality_and_state -v
```
