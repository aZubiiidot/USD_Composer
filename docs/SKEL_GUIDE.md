# USD Composer — `UsdSkel` (Skeleton & Skinning) Teszt Útmutató (Fázis 2.4)

Ez az útmutató bemutatja, hogyan ellenőrizheted a **`UsdSkel.Root`**, **`UsdSkel.Skeleton`**, **`UsdSkel.Animation`** és a **skinning** működését a mellékelt tesztfájllal (`assets/test_skel.usda`).

---

## 1. A tesztjelenet betöltése (`assets/test_skel.usda`)

1. Indítsd el a USD Composert.
2. Hozz létre egy **Sublayer** (vagy **Reference**) node-ot a Node Graphban.
3. Add meg a fájl útvonalát: `assets/test_skel.usda`.
4. Kapcsold be rajta a **Display Flag**-et.

---

## 2. Mit kell látnod a Viewportban?

* **Skinningolt test (`/World/SkelCharacter/Body`):** Egy kék, szegmentált oszlop, amely a csontváz jointjainak súlyozása (`jointIndices`, `jointWeights`) alapján deformálódik.
* **Csontváz drótváz (`/World/SkelCharacter/Rig`):** Aranysárga csontváz-vonalak és ízület-jelölők, amelyek valós időben mutatják a 4 hierarchikus joint (`Root -> Lower -> Upper -> Tip`) helyzetét.
* **Lejátszás / Időcsúszka (`1 – 60` frame):**
  * Indítsd el a lejátszást vagy húzd az időcsúszkát `1` és `60` között!
  * A test és a csontváz együtt hajlik és csavarodik folyamatosan, teljes stage-újraépítés nélkül (`refresh_from_stage_at_time` fast-path).

---

## 3. További ellenőrzések
* **Scene Graph (`V` - ON/OFF):** A `/World/SkelCharacter/Body` és `/World/SkelCharacter/Rig` külön-külön is ki-/bekapcsolható.
* **Time Shift node:** Köss utána egy **Time Shift** node-ot, és fagyaszd ki vagy told el a skinning animáció fázisát (`Offset`, `Scale`, `Clamp`).
