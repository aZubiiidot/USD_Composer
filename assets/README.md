# Sample & Test Assets (`assets/`)

To keep this repository compact and strictly compliant with third-party asset licenses, **only lightweight, self-contained synthetic test fixtures** are tracked in Git:

- `test_animation.usda` — Keyframed `TimeSamples`, deforming mesh, camera, and light fixture.
- `test_composition_advanced.usda` — Wildcards, `Sublayer`, `VariantSet`, `Inherits`, `Specializes`, and `Collection` fixture.
- `test_curves_points.usda` — `UsdGeom.BasisCurves`, `NurbsCurves`, and `Points` fixture.
- `test_instancing.usda` — Native USD `instanceable` and `UsdGeom.PointInstancer` fixture.
- `test_refraction_transmission_sss.usda` — OpenPBR/MaterialX transmission, Beer-Lambert absorption, and SSS fixture.
- `test_skel.usda` — `UsdSkel` skinning and joint animation fixture.
- `cornell_box.usd` — Minimal standalone Cornell Box scene (acknowledging Pablo Delgado's public domain dataset).

All external showcase scenes, textures, HDRIs, and `.dds` caches placed inside `assets/` are automatically ignored via `.gitignore`.

## Optional Local Demo Assets (Download Manually from Official Sources)

If you want to evaluate heavier production-style USD scenes or HDRIs locally, download them directly from their upstream providers under their respective licenses and place them in `assets/`:

- **Pixar OpenUSD Sample Assets (`Kitchen_set`, `HumanFemale`):**
  - <https://openusd.org/release/dl_downloads.html>
  - Governed by the Pixar USD Asset EULA (`LICENSE.txt` inside the archive).
- **CC0 HDRI Environments:**
  - Poly Haven — <https://polyhaven.com/hdris> (CC0 1.0 Public Domain `.exr` / `.hdr` environment maps for `DomeLight`).
- **NVIDIA MDL Core Materials (`OmniPBR`, `OmniGlass`, `OmniSurface`):**
  - Automatically downloaded into `third_party/mdl/core/` by `bootstrap_deps.ps1` unless `-NoCoreMdl` is passed.
