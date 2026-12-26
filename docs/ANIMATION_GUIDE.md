# USDComposer — Animáció és TimeSamples Tesztelési Útmutató (Fázis 2.1)

Ez az útmutató bemutatja a Fázis 2.1-ben elkészült **animáció, deformáló mesh, `TimeShift` LOP és kulcskocka-támogatás** kipróbálását a projektben található [assets/test_animation.usda](../assets/test_animation.usda) tesztfájlon keresztül.

---

## 1. Mit tartalmaz a `assets/test_animation.usda` tesztfájl?

A fájl az **1–100. frame** tartományra (24 FPS, Y-up) tartalmaz kulcskockázott USD `TimeSamples` adatokat:

| Prim útvonal | Típus | Animáció típusa | Mit tesztel? |
| :--- | :--- | :--- | :--- |
| `/AnimTest/OrbitCube` | `UsdGeom.Cube` | Keringő `translate` + forgó `rotateXYZ` | Transzformációs `TimeSamples` gyors frissítése |
| `/AnimTest/BounceSphere` | `UsdGeom.Sphere` | Pattogó `translate` + squash & stretch `scale` | Nem-egységes skála és hierarchikus AABB frissítés |
| `/AnimTest/WaveMesh` | `UsdGeom.Mesh` (16×16) | Időben deformálódó hullámzó `points` attribútum | In-place VBO csúcspont/normál frissítés (`update_deforming_mesh`) |
| `/AnimTest/AnimCam` | `UsdGeom.Camera` | Pásztázó kamera `translate` + `rotateXYZ` | Kamera `TimeSamples` követése lejátszás közben |
| `/AnimTest/AnimLight` | `UsdLux.SphereLight` | Keringő fényforrás + pulzáló intenzitás | Fényforrás-pozíció frissítése |
| `/AnimTest/Ground` | `UsdGeom.Mesh` | Statikus talaj | Árnyék és referencia-felület |

---

## 2. Alap teszt: Animáció lejátszása és scrubbing

1. Indítsd el a USDComposert (`run_composer.bat` vagy `.\.venv\Scripts\python.exe -m usd_composer.main`).
2. A Node Editorban nyomj **TAB**-ot, és hozz létre egy **`Sublayer`** (vagy **`Reference`**) node-ot.
3. A Parameter Panelen tallózd be a **`assets/test_animation.usda`** fájlt, majd kapcsold be a node-on a **Display flaget (kék zászló)**, hogy látszódjon a Viewportban.
4. Állítsd a **Timeline / TransportBar** tartományát `1` – `100`-ra (vagy egyszerűen húzd a csúszkát `1` és `100` között), majd nyomd meg a **Play** gombot:
   - A narancssárga kocka körben kering és forog.
   - A cián gömb pattog és összenyomódik a talajnál.
   - A zöld 16×16-os rács (`WaveMesh`) valós időben hullámzik (újraépítés nélkül, in-place VBO frissítéssel).
5. **Animált kamera kipróbálása:** a Viewport bal felső kamera menüjében válaszd ki az **`/AnimTest/AnimCam`** kamerát, és indítsd el a lejátszást — a nézőpont együtt mozog a kamerával.

---

## 3. A `TimeShift` LOP node tesztelése

A `TimeShift` node segítségével időben eltolhatod, gyorsíthatod/lassíthatod, vagy egy adott frame-re befagyaszthatod a bejövő USD stage animációját:

1. Készíts egy **`TimeShift`** node-ot (**TAB → Utility → Time Shift**), és kösd a `Sublayer`/`Reference` node kimenetére.
2. Tedd rá a **Display flaget** a `TimeShift` node-ra, és próbáld ki a három módot:
   - **`Offset`**: állítsd a `Frame Offset` értéket például `25`-re vagy `-25`-re — az animáció ennyi frame-mel eltolódva játszódik le (`Sdf.LayerOffset`).
   - **`Scale`**: állítsd a `Time Scale` értéket `2.0`-ra (kétszeres sebesség) vagy `0.5`-re (félsebesség).
   - **`Freeze`**: állítsd a `Freeze Frame` értéket például `45`-re — az egész jelenet (beleértve a hullámzó `WaveMesh`-t is) megáll a 45. frame pillanatállapotában, miközben a timeline tovább fut.

### Haladó próba: Két példány fáziseltolással (`Reference` + `TimeShift` + `Merge`)
1. Hozz létre két `Reference` node-ot `assets/test_animation.usda`-ra mutatva, eltérő `Prim Path`-tal: `/SetA` és `/SetB`.
2. A második ágba tegyél egy `Transform` node-ot (pl. `translate.x = 8.0`) és egy `TimeShift` node-ot (`Mode = Offset`, `Frame Offset = 30`).
3. Kösd össze a két ágat egy **`Merge`** node-ba — a két animált jelenet egyszerre, 30 frame fáziskülönbséggel fog futni.
