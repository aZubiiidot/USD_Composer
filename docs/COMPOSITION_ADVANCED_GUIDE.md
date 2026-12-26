# USD Composer — Haladó USD Composition & Textúrázás Útmutató (Fázis 2.5)

Ez az útmutató bemutatja a **Fázis 2.5** új eszközeit a mellékelt tesztfájllal (`assets/test_composition_advanced.usda`) és a `HumanFemale/HumanFemale.walk.usd` karakterrel.

---

## 1. Indexelt UV-k (`HumanFemale` textúrák)
1. Töltsd be a `HumanFemale/HumanFemale.walk.usd` fájlt egy **Reference** node-dal.
2. Az indexelt `primvars:st` UV-k most már automatikusan kibontásra kerülnek (`ComputeFlattened`), így a ruha és a test textúrái pontosan illeszkednek és ismétlődnek.

---

## 2. Wildcard (mintaalapú) Prim-célzás és új node-ok

Töltsd be az `assets/test_composition_advanced.usda` fájlt egy **Sublayer** node-dal (`/World/Props/Box_01..04`).

### A. Wildcard Transform (`Transform` node)
* Állítsd a **Primitive Path** mezőt erre: `/World/Props/Box_*`
* Emeld meg az `Y` eltolást (`Translate Y = 1.5`) — mind a 4 doboz egyszerre emelkedik!
* Kipróbálhatod típus szerint is: `/World/**/%type:Mesh`

### B. `Set Variant` (`Composition -> Set Variant`)
* Köss be egy **Set Variant** node-ot (ez a node egy **multiparm listát** használ, így egyetlen node-on belül több különböző primhez is beállíthatsz variánst):
  * **`+ Add`** gombbal adj hozzá tetszőleges számú sort (`×` gombbal törölhető).
  * **Prim:** írd be vagy a **`▼`** gombbal válaszd ki a bejövő stage-ből a célprimet (pl. `/World/Props/Box_01`).
  * **Set:** a legördülő menü automatikusan felsorolja a kiválasztott prim elérhető `VariantSet`-jeit (ha nincs neki, üres marad).
  * **Variant:** automatikusan felsorolja a kiválasztott `VariantSet`-hez tartozó variánsokat (pl. `blue`, `gold`). Érvénytelen érték esetén az alapértelmezettre áll vissza.

### C. `Prune` (`Modify -> Prune`)
* Köss be egy **Prune** node-ot:
  * **Primitive Pattern:** `/World/Props/Box_02, /World/Props/Box_04`
  * **Method:** `Deactivate` (eltávolítja a stage-ről) vagy `Make Invisible` (elrejti).

### D. `Collection`, `Inherits`, `Specializes`, `Payload Manager`
* **`Collection` (`Utility -> Collection`):** Hozz létre egy `render_geo` kollekciót `Include Pattern = /World/%type:Mesh` és `Exclude Pattern = /World/Props/Box_01/**` beállítással.
* **`Inherits` / `Specializes` (`Composition`):** Örököltess tulajdonságokat a `/_class_prop` vagy `/_base_prop` primekről tetszőleges célprimre (pl. `/World/Props/Box_01`).
* **`Payload Manager` (`Composition -> Payload Manager`):** Nagyobb külső payload-os jeleneteknél `Load All`, `Unload All`, vagy mintaalapú `Load Matching` / `Unload Matching` vezérlés.
