---
name: displacement-and-subdiv
description: Work safely on MaterialX scalar/vector3 displacement (D-1..D-3), adaptive triangle refinement, Catmull-Clark subdivision (subdiv_topo.cpp), metersPerUnit scaling, and 60 Hz live displacement scrubbing with GL/OptiX parity.
---

# Displacement & Subdivision (`D-1..D-3`)

Use this skill when modifying displacement graph evaluation, adaptive tessellation, subdivision topology, or live displacement scrubbing in `renderer/prim_extractors.py`, `renderer/pipeline.py`, `native/src/subdiv_topo.cpp`, `renderer/gl_deformer.py`, or `ui/graph_viewport_bridge.py`.

## Current Architecture & Key Contracts

1. **Unified CPU Geometry Path (OpenGL ↔ OptiX Parity):**
   - Both OpenGL 4.5 and OptiX 9.1 render the **same displaced triangles** built in `GprimBatchExtractor` (`renderer/prim_extractors.py:1145-1388, 2310-2850, 3009-3505`).
   - Supports `ND_displacement_float` (along vertex normal) and `ND_displacement_vector3` (tangent/object-space vector), plus upstream `ND_image` / `ND_tiledimage` / `<UDIM>` / 16-bit `I;16` PNG / `ND_range` / `ND_remap` / math / procedural noise DAGs.
   - Default UI `mtlx:displacement` `scale = 0.05` (soft slider `0.0..0.5`, unclamped manual typing up to `10.0+`). **Never author non-standard inputs** (like `midlevel`) onto `ND_displacement_float` — every authored `inputs:*` must pass strict `mtlx_validate()`.
2. **Physical Units & Scale Invariants:**
   - `scale == 0.0` MUST produce exact `0.00000` vertex offset and `has_displacement == False`.
   - Linear ratio: `scale = 0.20` must produce exact `4×` displacement of `scale = 0.05`.
   - Stage units (`metersPerUnit`, e.g., `0.01` cm vs `1.0` m) and Xform `world_scale` MUST scale both displacement offset AND adaptive refinement `height_thresh_local` consistently!
3. **Post-Displacement Normals, Tangents & Dedup Key:**
   - Always recompute smooth normals, flat normals, and UV tangents (`recompute_smooth_normals_and_tangents`) after displacement so lighting & normal maps stay accurate.
   - Include upstream displacement DAG hash + `mtime` + `scale` in geometry dedup keys (`:disp=<sig>:<scale>`).
4. **Live Displacement Scrubbing (`ui/graph_viewport_bridge.py:582-629`):**
   - `builder_is_displacement_driven(builder, node)` (`core/material_network.py`) routes rapid slider drags into `_schedule_displacement_interactive_cook()` (16 ms / 60 Hz `QTimer` coalescing → `_cook_viewport_fast(gid, material_only=False)`).
   - Non-displacement surface shader params (e.g. `OpenPBR.specular_roughness`) MUST stay on `material_only=True` (**0 BVH / 0 GAS rebuild!**).
5. **Subdivision (`native/src/subdiv_topo.cpp`):**
   - Current `subdiv_topo.cpp` is a custom quad Catmull-Clark/bilinear refiner (**NOT OpenSubdiv** and no Loop support).
   - **Security/Bounds Invariant:** Validate `pts.shape(1) == 3`, `quads.shape(1) == 4`, `fv_uvs.shape(1) == 2`, and `0 <= idx < n_v` on ALL inputs before building `U64HashTable` (negative `-1,-1` edge keys collide with `UINT64_MAX` empty sentinel and hang!).
   - Beware Auto-Subdiv divergence: RTX currently sets `req_lvl = 2` while OpenGL defaults to `0` unless overridden.

## Known Bugs to Keep in Mind / Fix
- `prim_extractors.py:2736`: `height_thresh_local` omits `stage_meters_per_unit` (100× off on cm scenes).
- `prim_extractors.py:1303`: `ND_range` gamma computes `pow(t, gamma)` instead of MaterialX spec `pow(t, 1.0 / gamma)`.
- `prim_extractors.py:140`: `MaterialResolver._disp_image_cache` has no LRU eviction limit or thread lock.

## Verification Commands (Isolated)
```powershell
.\runtime\python\python.exe -s -B -X faulthandler -m unittest tests.test_displacement_parity tests.test_displacement_live_scale_and_parity -v
```
