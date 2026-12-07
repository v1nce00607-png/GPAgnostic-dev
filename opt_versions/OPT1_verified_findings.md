# Grasp Planner – OPT1 ellenőrzött eredmények

Forrás: feltöltött `all_candidates.json` (baseline), `all_candidates(1).json` (OPT1), `OPT1_comparison.md`.

| Mutató | Baseline | OPT1 |
|---|---:|---:|
| target_body PASS | 113 | 229 |
| environment PASS | 4 | 16 |
| approach PASS | 0 | 0 |
| closure PASS | 0 | 0 |
| Full PASS | 0 | 0 |

- Environment PASS jelöltek: **16**
- Egyedi CAD kontaktuspárok (megfogótól függetlenül): **2**
- Egyedi megfogó–kontaktuspár kombinációk: **4**
- Mind a 16 jelölt `Pliers_001` + RG2/RG6; mindegyik target-body FAIL, `right_finger_tip_link` és `conservative_target_volume_intersection` okkal.
- A célobjektum-modellek valamennyi 2400 jelöltnél `conservative_convex_envelope` értékűek.

A Full PASS nulla, ezért a javulás egyelőre a részvalidációkra korlátozódik.
Az OPT2 diagnosztikai pózfinomítás és a nyitott CAD-felületellenőrzés eredménye még nincs meg, amíg a gépeden le nem fut.
A nyitott CAD ütközésmentes háromszögfelület-vizsgálata nem bizonyítja, hogy a test belseje szabad.
