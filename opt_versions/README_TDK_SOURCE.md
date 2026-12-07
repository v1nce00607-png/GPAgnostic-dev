# Grasp Planner – forráskód a TDK dolgozathoz (Q2 változat)

Ez a mappa a TDK-ban bemutatott eredményeket előállító kód. Az eredmények a `../Q2_combined/` és társ-mappákban vannak, a módszer leírása a `../MODSZERTAN.md`-ben.

## Tartalom
| hely | tartalom |
|---|---|
| `grasp_planner/` | a tervező: rekonstrukció (`reconstruction.py`, `cleaning.py`), megfogó-modell (`ur_hardware.py`), jelöltgenerálás és kapuk (`geometry_planner.py`, `geometry_collision.py`), kontaktus-keresés (`contact_goal_opt.py`), CAD-javítás (`cad_repair.py`), tartós FCL-objektumok (`fcl_persistent.py`), RRT-Connect (`approach_rrt.py`), konfiguráció (`geometry_config.py`) |
| `configs/planner_Q2_final.yaml` | a végső (Q2) konfiguráció |
| `configs/grippers/` | RG2, RG6, 2FG7 megfogó-leírók (a gyártói URDF/mesh a `grasp_planner/assets/`-ben) |
| `scripts/` | futtatók és jelentéskészítők (`opt5_run_cached.py`, `opt7_combined_report.py`, `opt7_tdk_report.py`, `opt7_audit.py`, …) |
| `tests/` | egység- és integrációs tesztek (`test_opt7_patch.py`: pad-lap szabály) |
| `README_OPT7.md` | a változtatások naplója (a „Update 4" a végső konfiguráció) |
| `requirements-tested-OPT7.txt` | a használt csomagverziók (Python 3.13.9) |

## Futtatás, tesztelés
Lásd a rövid útmutatót: **`README_FUTTATAS.md`** (telepítés, próbafutás, tesztek, teljes futás; minden útvonal relatív).

## Megjegyzések
- A kapuk, a tűrés és a pad-lap szabály a konfigurációban állítható (`target_contact_patch_mode`, `target_penetration_tolerance_m`, `environment_min_occupied_voxels`); az alapértelmezés (`fixed`, 0,5 mm) a régi viselkedés.
- A régi `artifact_manifest*.json` fájlokat nem csatoltam, mert a korábbi forrásverziók hash-eit tartalmazták.
- A kódbázis az OPT6 forrás módosított másolata; az eredeti OPT6 forrás érintetlen.
