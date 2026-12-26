# USD Composer — Curves & Points Teszt Útmutató (Fázis 2.3)

Ez az útmutató bemutatja, hogyan ellenőrizheted a **`UsdGeom.BasisCurves`**, **`UsdGeom.NurbsCurves`** és **`UsdGeom.Points`** primitívek megjelenítését a mellékelt tesztfájllal (`assets/test_curves_points.usda`).

---

## 1. A tesztjelenet betöltése (`assets/test_curves_points.usda`)

1. Indítsd el a USD Composert.
2. Hozz létre egy **Sublayer** (vagy **Reference**) node-ot a Node Graphban.
3. Add meg a fájl útvonalát: `assets/test_curves_points.usda`.
4. Kapcsold be rajta a **Display Flag**-et.

---

## 2. Mit kell látnod a Viewportban?

### Görbék (`/World/Curves/...`)
* **`LinearZigZag` (`BasisCurves`, `type = linear`):** Két különálló cikk-cakk görbe (piros vékonyabb, kék vastagabb `uniform` `widths` és `displayColor` attribútumokkal).
* **`CubicCatmullRomSpiral` (`BasisCurves`, `type = cubic`, `basis = catmullRom`):** Simított spirális görbe, amelynek a vastagsága alulról felfelé elvékonyodik (`vertex` `widths`), a színe pedig melegből hidegbe megy át (`vertex` `displayColor`).
* **`CubicBezierLoop` (`BasisCurves`, `type = cubic`, `basis = bezier`, `wrap = periodic`):** Zárt, zöld színű hullámzó Bézier-hurok.
* **`NurbsCurveRibbon` (`NurbsCurves`):** Aranysárga NURBS görbe.

### Pontfelhő (`/World/Points/ParticleCloud`)
* **`ParticleCloud` (`UsdGeom.Points`):** 120 darab 3D-s pont egy spirális szökőkút formában, pontonként eltérő mérettel (`widths`) és színátmenettel (`displayColor`).

---

## 3. Ellenőrzési tippek
* **Wireframe mód (Viewport D menü / Shading):** Wireframe módban a görbék tiszta középvonala (gerince), a pontok pedig drótvázas oktaéderként jelennek meg.
* **Scene Graph (`V` - ON/OFF):** Bármelyik görbét vagy a `ParticleCloud` primet kikapcsolhatod `OFF`-ra, és vissza `ON`-ra.
* **Kijelölés (Picking):** A viewportban rákattinthatsz bármelyik görbére vagy a pontfelhőre, és a **Prim Inspector** megmutatja a `widths`, `displayColor`, `basis`, `type`, `wrap` attribútumokat.
