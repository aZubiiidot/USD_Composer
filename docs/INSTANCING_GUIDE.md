# USD Composer — Instancing Teszt Útmutató (Fázis 2.2)

Ez az útmutató bemutatja, hogyan ellenőrizheted a **Natív USD Instancing** (`instanceable = true`), a **`UsdGeom.PointInstancer`**, a **`Configure Primitive`** (`Set Instanceable`), valamint az új **`Instancer`** node működését a mellékelt tesztfájllal (`assets/test_instancing.usda`).

---

## 1. A tesztjelenet betöltése (`assets/test_instancing.usda`)

1. Indítsd el a USD Composert (`python main.py` vagy a `.venv` Pythonjával).
2. Hozz létre egy **Sublayer** (vagy **Reference**) node-ot a Node Graphban.
3. Add meg a fájl útvonalát: `assets/test_instancing.usda`.
4. Kapcsold be rajta a **Display Flag**-et (kék/narancs zászló).

### Mit kell látnod a Viewportban?
* **Hátsó sor (`Z = -7`):** **6 darab oszlop** (`Pillar_01` – `Pillar_06`). Ezek **Natív USD Instance-ek**: mindegyik az `/_Prototypes/PillarAsset` class definícióra hivatkozik `instanceable = true` módban. A renderer egyetlen megosztott GPU mesh bufferből rajzolja ki őket hardveres instancinggal.
* **Előtér (`Z = 0..7.5`):** **4 × 5-ös rács**, amelyben **18 darab** színes alakzat látható (kék kockák, narancs gömbök, zöld kúpok) elforgatva és skálázva. Ez a `/World/PointInstancer`.
  * Eredetileg 20 példány van a rácsban, de **2 példány (`6` és `13`) el van rejtve** az `invisibleIds` attribútummal — így a rácsban 2 üres helyet kell látnod!
  * Fontos: a prototípusok (`/World/PointInstancer/Prototypes/...`) **nem** jelennek meg duplán az origóban (`0, 0, 0`), mert a renderer megfelelően leszűri a `PointInstancer` belső prototípus-hierarchiáját.

---

## 2. Scene Graph és Inspector ellenőrzés

1. Nyisd meg a **Scene Graph** panelt:
   * A `/World/NativeInstances/Pillar_01` .. `Pillar_06` primjeinél látható, hogy mindegyik `instanceable = true` és belső gyermekeik (Base, Shaft, Cap) instance proxy-ként jelennek meg.
   * A `/World/PointInstancer` prim típusa `PointInstancer`.
2. Kattints egy oszlopra vagy a PointInstancerre a Viewportban / Scene Graphban, és nézd meg a **Prim Inspector** panelben a tulajdonságait (`positions`, `protoIndices`, `orientations`, `scales`, `invisibleIds`).

---

## 3. Saját `PointInstancer` készítése az `Instancer` node-dal

1. Hozz létre egy **Cube** (vagy **Sphere**) node-ot (alapértelmezett útvonal: `/cube`).
2. Kösd be egy új **`Instancer`** node-ba (`Primitive -> Instancer`).
3. Állítsd be az `Instancer` paramétereit:
   * **Instancer Path:** `/World/instancer1`
   * **Prototype Paths:** `/cube` (több prototípus esetén vesszővel vagy szóközzel elválasztva, pl. `/cube, /sphere`)
   * **Pattern:** válts **`Grid`**, **`Circle`** és **`Random`** között.
   * **Count / X** és **Count Z (Grid):** növeld meg a példányszámot (pl. `10 × 10` = 100 példány).
   * **Random Yaw / Min Scale / Max Scale:** kapcsold be a véletlenszerű elforgatást és skálázást.
4. Kapcsold át a Display Flag-et az `Instancer` node-ra — azonnal meg kell jelennie a szórt példányoknak a Viewportban.

---

## 4. Natív Instancing beállítása a `Configure Primitive` node-dal

1. Ha van egy **Reference** node-od, amely egy külső modellt tölt be több helyre (pl. `/World/Props/Chair_01`, `/World/Props/Chair_02`), kösd utána egy **`Configure Primitive`** node-ot.
2. Állítsd be a **Primitive Path** mezőt a célprimre.
3. Pipáld be a **Set Instanceable** opciót, és hagyd bekapcsolva az **Instanceable** jelölőnégyzetet.
4. A USD Stage-en a prim `instanceable = true` metaadatot kap, így a USD composition és a renderer megosztott prototípusként kezeli.
