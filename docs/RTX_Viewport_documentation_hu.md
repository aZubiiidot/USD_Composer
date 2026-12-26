# USD Composer — RTX Viewport Dokumentáció

Ez a dokumentáció bemutatja az **USD Composer** valós idejű **RTX Viewportjának** architektúráját, a mögötte dolgozó technológiákat, a gyakorlatban elérhető funkciókat és vezérlőket, valamint a futtatási és fordítási követelményeket.

---

## 1. Áttekintés — Mit alkottunk?

Az USD Composer egy könnyű (`usd-core` + `PySide6` alapú), Solaris LOP-szemléletű USD szerkesztő és look-dev alkalmazás, amelyben két tiszta, elkülönített viewport backend működik:

- **`OpenGL`**: Gyors layout-, drótváz- és árnyékolt valós idejű nézet (SSAO, shadow map, MSAA/FXAA, indirect instancing).
- **`RTX`**: Natív **NVIDIA OptiX 9.1** hardveres RT Core sugárkövető motor, valós idejű **ReSTIR DI + GI** globális megvilágítással, **Motion Vector** alapú temporális **CUDA SVGF** zajszűréssel és Zero-Copy **Intel OIDN 2.5 CUDA** AI képtisztítással. *(A korábbi külön `"Path Tracer"` mód és fragment shader alapú sugárkövető már kivezetésre került; régebbi mentett konfigurációból az `"RTX"` módra migrálódik.)*

A cél egy olyan pillekönnyű, **CPU-visszaolvasás nélküli (Zero-Copy)** GPU csővezeték volt, ahol kameraforgatás, fénymozgatás és karakteranimáció közben is azonnal tiszta, fizikailag pontos kép jelenik meg a viewportban, miközben a megállítás után automatikusan zajmentes referencia-minőségig konvergál.

---

## 2. Architektúra — Milyen alapokon nyugszik?

Az RTX Viewport négy, szigorúan szétválasztott és egymásra épülő rétegen működik:

```mermaid
flowchart TB
    subgraph L1["1. USD Stage & Inkrementális Dirty Tracking"]
        Stage["usd-core Stage (0.26.11)"] --> Tracker["dirty_tracker.py (Usd.Notice.ObjectsChanged + DirtyBits)"]
    end

    subgraph L2["2. SceneIndex & Natív C++20 Mag"]
        Tracker --> Index["scene_index.py (PrototypePool + InstanceGroup)"]
        Index --> NativeCPU["usd_composer_native (.pyd): C++20 / OpenMP / AVX2 / Morton LBVH / Subdiv Topo"]
    end

    subgraph L3["3. Hardware OptiX 9.1 + CUDA-GL Zero-Copy Interop"]
        NativeCPU --> MatIR["CompiledMaterialIR (mats9 + TextureSlotTable)"]
        Index --> OptiX["OptixSceneManager: GAS (Compacted / Update Refit) + IAS (TLAS)"]
        GLDef["GLMeshDeformer VBO"] -- "Zero-Copy CUDA VBO Refit" --> OptiX
        MatIR --> RT["optix_rt.optixir / .ptx (SER optixReorder + ReSTIR DI/GI + Motion Vectors)"]
        OptiX --> RT
    end

    subgraph L4["4. Zajszűrés & Viewport Megjelenítés"]
        RT -- "Demodulált irradiance + G-Buffer + Motion" --> SVGF["cuda_svgf.fatbin (Temporal + 5-pass À-Trous + Remodulálás)"]
        RT -- "Konvergált / Mérföldkő VRAM AOV (Zero-Copy)" --> OIDN["Intel OIDN 2.5.1 CUDA (pyoidn.Buffer.shared)"]
        SVGF -- "cudaGraphicsGLRegisterImage" --> Display["PathTracerDisplayShader (OCIO ACES 3D LUT + Mélység-kompozitálás)"]
        OIDN -- "cudaGraphicsGLRegisterImage" --> Display
        Display --> Viewport["HydraViewport + Gizmo / Kijelölés / Rács / Kamera Gate"]
    end
```

### 2.1. Inkrementális `Dirty Tracking` (`dirty_tracker.py`)
- A `Usd.Notice.ObjectsChanged` figyelésével a motor bitmaszkos (`DirtyBits`) kategóriákra bontja a változásokat: `XFORM`, `POINTS`, `TOPOLOGY`, `LIGHT`, `MATERIAL`, `VISIBILITY`, `CAMERA`, `RESYNC`.
- Ha például csak egy fényforrást forgatsz vagy egy objektum transzformációját állítod át, a rendszer **nem** építi újra a teljes USD stage-et és nem dobja el a geometria BVH/GAS gyorsítószerkezetét — csak az érintett adatok frissülnek.

### 2.2. Hydra-elvű `SceneIndex` és Valódi Instancing (`scene_index.py`, `prim_extractors.py`)
- A **`UsdGeom.PointInstancer`** és a **natív USD instancing (`instanceable = true`)** nulla memória-duplikációval működik: minden egyedi prototípus csak **1×** kerül feldolgozásra és feltöltésre, a példányok pedig tömörített `4×4`-es `float32` transzformációs mátrixtömbként szerepelnek.
- RTX módba váltáskor a viewport automatikusan átvált **`proxy` → `render` / `default`** USD Purpose megjelenítésre, OpenGL-re visszalépve pedig visszaállítja az eredeti purpose beállítást (`HydraViewport.set_render_engine`).

### 2.3. Natív C++20 + `nanobind` Geometria- és LBVH-mag (`native/src/`)
A Python/NumPy CPU szűk keresztmetszetek kiváltására saját C++20 bővítmény (`usd_composer_native.cp311-win_amd64.pyd`, `MSVC /O2 /arch:AVX2 /openmp`) készült:
- **`mesh_accel.cpp`**: többszálas trianguláció és háromszög-tangens számítás.
- **`bvh_builder.cpp`**: 51 bites Morton-kód alapú gyors LBVH építő (a GLSL fallback útvonalhoz).
- **`subdiv_topo.cpp`**: OpenSubdiv-szabályok szerinti Catmull-Clark topológia és UV-varrás előállítása.

### 2.4. Zero-Copy `CUDA + OptiX 9.1 + OpenGL` Interop (`optix_context.cpp`, `optix_interop.cpp`, `optix_scene.cpp`)
- **Kontextus-párosítás**: Az `OptixContextState::init_with_current_gl` a `cudaGLGetDevices` API-val automatikusan az aktív OpenGL ablakot hajtó NVIDIA GPU-ra köti a CUDA/OptiX kontextust.
- **Statikus CUDA Runtime linkelés**: A modul `CUDA::cudart_static`-kal fordul, így a `runtime\` mappába nem szükséges külső `cudart64_*.dll` fájlokat csomagolni; elég a telepített NVIDIA driver (`nvoptix.dll`, `nvcuda.dll`).
- **Kétszintű hardveres BVH (`GAS` + `IAS`)**:
  - Statikus geometriákból tömörített (`COMPACTION`) **OptiX GAS** épül.
  - Deformáló mesh-ekhez (pl. csontváz-animált `UsdSkel` és GPU-subdiv karakterek) `ALLOW_UPDATE` zászlóval készül a GAS, és minden animációs lépésben a `GLMeshDeformer` OpenGL VBO-iból (`cudaGraphicsGLRegisterBuffer`) **közvetlenül CUDA memóriában**, CPU-visszaolvasás nélkül történik az **`OPTIX_BUILD_OPERATION_UPDATE` (AS Refit)** (`update_deforming_prototype_from_vbos` + `vbo_sync.fatbin`).
  - A példányokat a hardveres **OptiX IAS** fogja össze egyetlen TLAS hierarchiába.
- **Shader Execution Reordering (SER)**: RTX 40xx vagy újabb SER-képes GPU-kon automatikusan aktív az `optixReorder()` az inkoherens másodlagos sugarak rendezéséhez (`OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING`).
- **Zero-Copy textúra-kimenet**: A `cudaGraphicsGLRegisterImage` és `cudaMemcpy2DToArrayAsync` segítségével a CUDA/OptiX/SVGF/OIDN eredmények közvetlenül a VRAM-on belül kerülnek az OpenGL megjelenítő textúrákba.

---

## 3. Felhasznált technológiák és renderelési csővezeték

### 3.1. Egységes `MaterialX` / `OpenPBR` / `UsdPreviewSurface` BSDF (`material_compiler.py`, `optix_rt.cu`)
Az OpenGL előnézet és az OptiX/CUDA path tracer ugyanabból a `CompiledMaterialIR` köztes leírásból táplálkozik (`9 × vec4` tömbönként csomagolva + `TextureSlotTable`, akár **64** diffuse, **32** normal, **32** roughness és **32** opacity 2D textúratömb-slottal):
- **Támogatott shader modellek**: `openpbr`, `standard_surface`, `usd_preview_surface`, `display_color`.
- **Alap és specular réteg**: `base_color`, `base_weight`, `base_gamma`, `base_remap`, `roughness` (gamma/sRGB kódolási flag-ekkel és remappel), `metallic`, `ior`, `specular_weight`, `specular_color`.
- **Coat (lakk) és Emisszió**: `coat_weight`, `coat_roughness`, `coat_ior`, `coat_color`, valamint `emission_color`, `emission_weight`.
- **Áttetszőség és üveg (`Transmission`)**: `transmission`, `transmission_color`, `transmission_depth` (sör-Lambert abszorpció) és `thin_walled` mód.
- **Random-Walk Subsurface Scattering (SSS)**: `subsurface`, `subsurface_color`, `subsurface_radius`, `subsurface_anisotropy`.
- **Geometria és Cutout**: `normal_scale` + tangens-tér normáltérkép, `double_sided`, valamint hardveres alpha cutout (`opacity` / `opacity_tex_path`) az `__anyhit__cutout` és `__anyhit__shadow_cutout` OptiX kernelekben.

### 3.2. Fények és DomeLight Importance Sampling
- **Analitikus lámpák** (egyszerre max. `16` aktív fényforrás a jelenetből): `distant`, `point` / `sphere`, `rect` (területi lámpa), `disk`, `cylinder`, `spot` (`cone_angle`, `cone_softness`).
- **HDR DomeLight (IBL)**: Environment map forgatással (`dome_rot_rows`), színtér-konverzióval (`sRGB`, `linear`, `ACEScg`, `ACES2065-1`), előre számított **CDF importance sampling** térképpel és szimmetrikus **MIS (Multiple Importance Sampling)** súlyozással (`w_nee`, `w_mis`).
- Ha nincs fényforrás a jelenetben, automatikusan kamera-követő **headlight** világítás lép életbe.

### 3.3. Motion Vectors & Disocclusion Reprojection (`pt_types.h`, `optix_rt.cu`)
- A motor megőrzi az előző képkocka kamera mátrixát (`prev_view_proj`), példánymátrixait (`prev_world_rows`) és deformált csúcspont-pozícióit (`prev_v4`).
- Minden pixelre előáll egy pontos 2D sebességvektor (`motion_out`: `prev_uv - cur_uv`, unjitterelt pixel-középpontra vetítve) és az előző normál/mélység puffer (`prev_normal_depth_out`), amely kiszűri az újonnan láthatóvá váló (disoccluded) területeket — így mozgó karakternél vagy kamerapásztázásnál sem marad szellemkép.

### 3.4. Valós idejű `ReSTIR DI + ReSTIR GI` (`restir_di.cuh`, `restir_gi.cuh`)
A kamera- vagy fénymozgás közbeni 1–2 spp-s zaj drasztikus csökkentéséért kétlépcsős, race-free ReSTIR csővezeték fut (`__raygen__restir_init` → `__raygen__restir_reuse`):
- **ReSTIR DI**: Sok fényforrásból pixelenként mindössze 1–2 sugárral választja ki és osztja meg temporálisan/térbelileg a domináns direkt fényforrásokat láthatósági teszttel.
- **ReSTIR GI**: Egyetlen indirekt pattanás (1-bounce GI) mintáit hasznosítja újra a szomszédos és korábbi pixelekből — így a színes fényvisszaverődés (color bleeding) és a lágy indirekt bevilágítás azonnal megjelenik.
- **Numerikus védelem és demoduláció**: Szigorú `M`-sapka (`M`-clamp), boiling-filter a korrelált foltok ellen, `isfinite()` / nevezővédelem a Jacobian és MIS súlyoknál, valamint **demodulált** besugárzási kimenet (`demod_out` és `spec_albedo_out`) a tiszta zajszűréshez.

### 3.5. Hibrid Zero-Copy Zajszűrés („A” Útvonal — Alapértelmezett)
Aktív denoiser mellett a rendszer két GPU zajszűrőt kombinál intelligensen (`pathtracer.py`, `rtx_optix_engine.py`):
1. **Valós idejű `CUDA SVGF` (`cuda_svgf.cu`)**:
   - **Temporális akkumuláció (`svgf_temporal_accumulate_kernel`)**: Motion vector alapú visszavetítés $3\times 3$-as környezeti szórás-clampinggel (`box_mean ± 2.5 * box_std`) és variancia-momentum követéssel.
   - **5-menetes À-Trous szűrő (`svgf_atrous_step_kernel`)**: `step_size = 1, 2, 4, 8, 16` lépésekkel normál-, mélység- és variancia-vezérelt élőrző elsimítás.
   - **Visszamodulálás (`svgf_remodulate_kernel`)**: A szűrt demodulált megvilágítás és az effektív albedo összeszorzása (a nyers háttér érintetlenül hagyásával), majd azonnali VRAM-on belüli másolás az OpenGL kijelző textúrába (`run_cuda_svgf`).
2. **Zero-Copy `Intel OIDN 2.5.1.0 CUDA` (`oidn_denoiser.py`)**:
   - Álló képkockákon (mérföldköveknél, illetve konvergenciakor — vagy `oidn` módban folyamatosan) a `prepare_oidn_aovs` + `pyoidn.Buffer.shared` (`oidnNewSharedBuffer`) + `finish_oidn_to_gl` segítségével közvetlenül a VRAM-ban lévő `color`, `albedo`, `normal` AOV-okat tisztítja meg az Intel AI hálója CPU-másolás nélkül.

### 3.6. OCIO ACES Color Management és 3D Overlay Kompozitálás
- A végső megjelenítést a `PathTracerDisplayShader` végzi, támogatva az **OCIO 3D LUT**-ot, valamint az **`ACES` / `sRGB` / `Raw`** nézetmódokat (`ColorManager`).
- A shader a G-buffer mélységi adataiból az OpenGL depth bufferbe is visszaír (`gl_FragDepth`), ezért a 3D rács (grid), a kijelölt objektumok körvonala, a fény-/kamera ikonok, a Film/Resolution Gate keret és a **3D Transform Gizmo** pontos mélységtakarással jelenik meg az RTX képben is.

### 3.7. Többszintű automatikus Fallback rendszer
Ha bármely hardver- vagy szoftveres előfeltétel hiányzik, a viewport nem omlik össze, hanem fokozatosan visszalép:
1. Ha nincs elérhető NVIDIA OptiX/CUDA eszköz → **GLSL 4.3 Compute `TwoLevelBVH` (`TLAS + BLAS` + GPU Compute `BLAS Refit`)** veszi át a sugárkövetést.
2. Ha a Zero-Copy `CUDA SVGF` nem elérhető → **GLSL 5-menetes `AtrousDenoiseShader`**.
3. Ha a Zero-Copy `CUDA OIDN` nem elérhető → aszinkron háttérszálon futó **OIDN CUDA** vagy **OIDN CPU (AVX2)** OpenGL textúra-feltöltéssel.
4. Nagyméretű jeleneteknél (`> 100,000` háromszög) aktív Timeline **lejátszás (Playback)** közben a viewport átmenetileg responsive `OpenGL` módba kapcsol a folyamatos FPS érdekében, majd a lejátszás megállításakor automatikusan visszavált és újraindítja az RTX konvergenciát (`viewport_widget.py`).

---

## 4. Mit lehet csinálni az RTX Viewporttal? (Funkciók és Kezelés)

### 4.1. Motorváltás és Státusz (HUD)
- A Viewport jobb felső sávjában található **`OpenGL` / `RTX`** legördülő menüvel bármikor azonnal átkapcsolhatsz a sugárkövetett nézetre.
- RTX módban a HUD alsó sorában valós időben látható a státusz:
  - `Samples: <jelenlegi>/<max> (Converged)`
  - `Time: <eltelt másodperc>s`
  - `Res: <szélesség>x<magasság> (<skála>)`
  - `Denoise: <aktív backend, pl. Auto (OIDN CUDA) / GPU SVGF / Off>`

### 4.2. Display Panel vezérlők (`display_panel.py`)
Az RTX módban elérhető finomhangolási lehetőségek a Viewport Display Settings panelén:

| Szekció | Beállítás | Értéktartomány / Opciók | Szerepe |
| :--- | :--- | :--- | :--- |
| **Render Resolution** | `Target Mode` | `Viewport` / `Fix Resolution` | Ablakméret követése vagy fix renderelési felbontás (pl. `1920 × 1080`, `16–16384`) Film/Resolution Gate kerettel; aktív USD Camera felbontása automatikusan elsőbbséget élvez |
| | `Resolution Scale` | `Full (1/1)`, `1/2`, `1/4`, `1/8`, `1/16`, `1/32` | Gyors előnézeti skálázás nagy felbontású kameráknál is |
| **Path Tracer Sampling** | `Max Samples` | `16` – `1024` *(alap: `128`)* | Cél mintaszám konvergenciáig |
| | `Max Bounces` | `1` – `8` *(alap: `3`)* | Maximális fénypattanások száma (GI, tükröződés, üveg) |
| | `Orbit Res Scale` | `0.25` – `1.0` *(alap: `0.5`)* | Belső felbontás-csökkentés interaktív kamera/gizmo mozgatás közben |
| | `Firefly Clamp` | `5.0` – `100.0` *(alap: `10.0`)* | Kiugróan fényes minták (firefly zaj) vágási küszöbe |
| | `Adaptive Sampling` | Be / Ki + `Noise Threshold` (`0.002–0.060`, *alap: `0.015`*) | Automatikusan leállítja az akkumulációt azokon a pixeleken, amelyek már elérték a zajküszöböt |
| **RTX Acceleration & Denoiser** | `Enable Hybrid Denoiser` | Be / Ki *(alap: Be)* | Teljes zajszűrési csővezeték ki-/bekapcsolása (kikapcsolva nyers Monte Carlo referencia látható) |
| | `Denoiser Mode` | `Auto (SVGF + OIDN AI)` / `GPU SVGF (Realtime)` / `Intel OIDN AI` | Mozgáskor gyors SVGF és megálláskor AI OIDN, vagy tisztán egyik/másik választása |
| | `Active Backend` | Csak olvasható állapotcímke | Megmutatja az aktuálisan használt motort (`Auto (OIDN CUDA)`, `GPU SVGF` stb.) |
| | `Samples / Frame` | `1` – `4` *(alap: `2`)* | Képkockánként lőtt sugarak száma pixelenként |
| **Geometry** | `Subdivision` | `Auto (1 if subD)`, `0`, `1`, `2` | RTX módban `Auto` állásnál automatikusan kisimítja a SubD mesh-eket |
| | `Enable Material Displacement` | Be / Ki + `Displace Scale` (`0.0–5.0`) | MaterialX displacement alkalmazása |
| | `Camera Gate Fit` | `Best Fit`, `Horizontal Fit`, `Vertical Fit` | Kamera film gate illesztési szabálya fix vagy kamera felbontásnál |

### 4.3. Interaktív Look-Dev és Szerkesztési munkafolyamatok
- **Kamera navigáció és fókusz**: Orbit (`Alt+LMB`), Pan (`Alt+MMB`), Zoom (`Alt+RMB` / görgő), `F` fókusz, valamint nézet USD `UsdGeom.Camera`-n keresztül (`Lock Camera to View`).
- **Node Gráf és Prim szerkesztés élő RTX alatt**: Lámpák mozgatása/forgatása gizmoval, fények színhőmérsékletének/intenzitásának állítása, HDRI DomeLight cseréje, `MaterialLibrary` / OpenPBR csúszkák húzása és `VariantSwitch` váltás — mindez inkrementális frissítéssel működik.
- **Animáció & Karakter-deformáció**: A Timeline scrubber húzásakor (`UsdSkel` vagy deformáló vertexek) az OptiX AS refit (`OPTIX_BUILD_OPERATION_UPDATE`) azonnal követi az új pózt anélkül, hogy az OpenGL nézetbe villanna vissza.
- **Diagnosztikai hibakereső mód**: Ha fejlesztés vagy hibakeresés közben az `USD_COMPOSER_OPTIX_DEBUG=1` környezeti változót beállítod indítás előtt, az OptiX aktiválja a teljes `OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL` validációt és a részletes konzol-logolást (`optix_context.cpp`).

---

## 5. Követelmények

### 5.1. Futtatási követelmények (Felhasználói környezet)

| Komponens | Minimum / Elvárt követelmény | Megjegyzés |
| :--- | :--- | :--- |
| **Operációs rendszer** | **Windows x64** | Az interop `opengl32` / WGL + CUDA-GL API-ra épül |
| **GPU (RTX hardveres módhoz)** | **NVIDIA RTX GPU** (`Turing / sm_75` vagy újabb: RTX 20xx, 30xx, 40xx, 50xx) | A natív fatbin modulok `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_100` és `sm_120` architektúrákra vannak lefordítva; `SER` RTX 40xx+ GPU-kon érhető el. *(Nem-NVIDIA vagy régebbi GPU-n az OpenGL/GLSL Compute fallback fut.)* |
| **NVIDIA Driver** | **R590+** ajánlott/elvárt az **OptiX 9.1 ABI**-hoz | Tartalmazza a rendszer szintű `nvoptix.dll` és `nvcuda.dll` komponenseket *(ellenőrzött referencia: RTX 3070 Ti + `610.88` driver)*. `< 13050` CUDA driververzió alatt automatikusan `.ptx` modul töltődik be az `.optixir` helyett. |
| **Python és Függőségek** | Beágyazott **`runtime\python\` (`Python 3.11.18`)** | Az indításhoz a `run_composer.bat` használandó (`usd_composer.main`) |
| **Fő Python könyvtárak** | `usd-core` (`0.26.11`, `>=24.11`), `PySide6` (`6.10.1`), `PyOpenGL` (`3.1.10`), `NumPy` (`2.2.6`), `Pillow`, `OpenImageIO`, `opencolorio`, `pyoidn` (`2.5.1.0`) | A `pyoidn 2.5.1.0` csomag a `runtime\python` alatt már tartalmazza az `OpenImageDenoise.dll` és `OpenImageDenoise_device_cuda.dll` fájlokat; külső `cudart64_*.dll` nem szükséges |

### 5.2. Fejlesztői / Újrafordítási követelmények (csak ha a `./native/` C++/CUDA kódot módosítod)
Ha a [./native/CMakeLists.txt](../native/CMakeLists.txt) projektet és a CUDA/OptiX kerneleket újra szeretnéd fordítani:
- **CMake**: `>= 3.20`
- **C++20 fordító**: MSVC (Visual Studio) AVX2 (`/arch:AVX2`) és OpenMP (`/openmp`) támogatással
- **Python 3.11** fejlesztői fejlécek + **`nanobind`**
- **NVIDIA CUDA Toolkit**: ellenőrzött verzió **`13.5.0`** (`nvcc` szükséges az `optix_rt.optixir`, `optix_rt.ptx`, `vbo_sync.fatbin` és `cuda_svgf.fatbin` generálásához, `--allow-unsupported-compiler` opcióval)
- **NVIDIA OptiX SDK**: **`9.1.0`** (`OPTIX_VERSION 90100`, alapértelmezett útvonal: `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0`, vagy `-DOptiX_INSTALL_DIR=...` CMake paraméterrel)

---

## 6. Kapcsolódó fájlok térképe

| Fájl | Szerep |
| :--- | :--- |
| [./usd_composer/renderer/pathtracer.py](../usd_composer/renderer/pathtracer.py) | Fő `GPUPathTracer` vezérlő: akkumuláció, hibrid denoiser ütemezés (SVGF + OIDN), GLSL fallback, OCIO display pass |
| [./usd_composer/renderer/rtx_optix_engine.py](../usd_composer/renderer/rtx_optix_engine.py) | `OptixPathTracerEngine`: GAS/IAS szinkron, fények, Motion Vectors, ReSTIR, SVGF és Zero-Copy OIDN hívások |
| [./usd_composer/renderer/optix_interop.py](../usd_composer/renderer/optix_interop.py) | `OptixGLBridge`: OpenGL–CUDA/OptiX kontextus híd és `.optixir`/`.ptx` modulválasztás |
| [./usd_composer/renderer/oidn_denoiser.py](../usd_composer/renderer/oidn_denoiser.py) | `OIDNDenoiser`: Zero-Copy CUDA (`pyoidn.Buffer.shared`) és aszinkron CUDA/CPU fallback denoiser |
| [./usd_composer/renderer/material_compiler.py](../usd_composer/renderer/material_compiler.py) | `CompiledMaterialIR` (`mats9`) és `TextureSlotTable` az OpenGL és OptiX közös anyagkezeléséhez |
| [./usd_composer/renderer/scene_index.py](../usd_composer/renderer/scene_index.py) | Hydra-elvű `PrototypePool` és `InstanceGroup` adatszerkezetek |
| [./usd_composer/renderer/dirty_tracker.py](../usd_composer/renderer/dirty_tracker.py) | `Usd.Notice.ObjectsChanged` alapú inkrementális `DirtyBits` figyelő |
| [./native/kernels/optix_rt.cu](../native/kernels/optix_rt.cu) | OptiX raygen, closesthit, anyhit cutout, miss, SER, PBR/SSS/üveg BSDF és Motion Vector kernelek |
| [./native/kernels/restir_di.cuh](../native/kernels/restir_di.cuh) | ReSTIR Direct Illumination reservoir resampling |
| [./native/kernels/restir_gi.cuh](../native/kernels/restir_gi.cuh) | ReSTIR Global Illumination 1-bounce reservoir resampling |
| [./native/kernels/cuda_svgf.cu](../native/kernels/cuda_svgf.cu) | Temporális akkumuláció, 5-passos À-Trous szűrő és albedo visszamodulálás |
| [./native/kernels/vbo_sync.cu](../native/kernels/vbo_sync.cu) | OpenGL VBO → CUDA GAS szinkron és OIDN AOV/RGBA csomagoló CUDA kernelek |
| [./native/kernels/pt_types.h](../native/kernels/pt_types.h) | C++ és CUDA között megosztott GPU struktúrák (`OptixLaunchParams`, reservoir és geometria rekordok) |
| [./native/src/optix_context.cpp](../native/src/optix_context.cpp) | CUDA–GL eszközpárosítás, OptiX kontextus inicializálás, SER és debug validáció |
| [./native/src/optix_interop.cpp](../native/src/optix_interop.cpp) | CUDA–OpenGL textúra/VBO regisztráció, AOV és SVGF VRAM bufferek kezelése |
| [./native/src/optix_scene.cpp](../native/src/optix_scene.cpp) | OptiX GAS/IAS építés, `OPTIX_BUILD_OPERATION_UPDATE` refit, SBT és pipeline futtatás |
| [./native/src/bindings.cpp](../native/src/bindings.cpp) | `nanobind` C++ → Python (`usd_composer_native`) API kötés |
| [./usd_composer/ui/viewport/display_panel.py](../usd_composer/ui/viewport/display_panel.py) | Viewport Display Settings panel (`Render Resolution`, `Path Tracer Sampling`, `RTX Acceleration & Denoiser`) |
| [./usd_composer/ui/viewport/viewport_widget.py](../usd_composer/ui/viewport/viewport_widget.py) | `HydraViewport`: motorváltás, kamera gate számítás, overlay és Gizmo kompozitálás |

---

## 7. Jövőbeli bővítési lehetőség (opcionális „B” Útvonal)

A jelenlegi alapértelmezett, nyílt natív lánc (**„A” Útvonal**: `ReSTIR` → `CUDA SVGF` → Zero-Copy `CUDA OIDN 2.5`) mellett az architektúra úgy lett előkészítve (`demod_out`, `spec_albedo_out`, `motion_out` unjitterelt pixelközéppontokkal), hogy egy jövőbeli fázisban opcionálisan közvetlen **`NVSDK_NGX_CUDA`** integrációval **DLSS 4.5 Ray Reconstruction** is beköthető legyen *(mivel a viewport OpenGL-alapú, a közvetlen CUDA NGX API használható a DX12/Vulkan-kötött Streamline helyett)*.
