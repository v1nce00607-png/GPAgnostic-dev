# Futtatási útmutató (rövid)

Mappaszerkezet (minden útvonal ehhez képest relatív; a scripteket a `source_code/` mappából kell indítani):
```
REPORT_Q2_TDK/
├── source_code/            ← ez a mappa (kód, konfiguráció, tesztek, run_*.sh)
└── data/
    ├── 0000/               ← bemeneti felvétel (RGB-D, kameraállások, maszkok, tárgy-CAD)
    ├── reconstruction_cache/   ← a rekonstrukció gyorsítótára (ugyanezen felvételhez)
    └── cad_cache/          ← a CAD-javítás gyorsítótára (törölhető, újraszámolódik)
```

## 1. Telepítés (egyszer)
```bash
cd source_code
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-tested-OPT7.txt
pip install -e . --no-deps
```
Az `rtree` csomaghoz a rendszer `libspatialindex` könyvtára kell (pl. `sudo apt install libspatialindex-dev`).

## 2. Tesztek (kb. 40 mp)
```bash
./run_tests.sh
```
Elvárt: `146 passed`. (A `tests/test_results.py` nincs benne, mert régi eredménymappát igényel.)

## 3. Gyors próbafutás (kb. 3 perc)
```bash
./run_smoke.sh            # 1 tárgy (Rachet_001), 60 jelölt, RG2 → out_smoke_rg2/
```
A végén kiírja a jelöltek számát és az állapotuk megoszlását (a mi futásunkon: 60 jelölt, 17 PASS). Az eredmény az `out_smoke_rg2/all_candidates.json`-ban van.

## 4. Teljes Q2 futás (kb. 25 perc, ~10 GB memória)
```bash
./run_all.sh              # 3 megfogó párhuzamosan → out_Q2_combined/report.html
```
Eredmény: 935 teljes PASS, 176 különböző póz, 145 ellenőrzött póz (7200 jelölt). Kisebb eltérés lehetséges, ha más a könyvtárverzió.

## Megjegyzések
- A konfiguráció: `configs/planner_Q2_final.yaml` (próbafutáshoz `planner_Q2_smoke.yaml`).
- Ha a `data/reconstruction_cache` nem áll rendelkezésre, a `python -m grasp_planner.cli run …` a rekonstrukciót a nulláról számolja (lassabb); lásd `README_TDK_SOURCE.md`.
