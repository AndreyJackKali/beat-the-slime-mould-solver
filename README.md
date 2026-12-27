# Beat the Slime Mould — Deterministic City-Agnostic Railway Solver (V15)

## Submission Summary (4 lines)
53.0 (Berlin 35.3, Seoul 45.7, Madrid 50.8, Vienna 54.2, Warsaw 78.8; 5/5 practice cities beaten, bit-for-bit deterministic; 3/3 unseen WorldPop+OSM holdouts beaten: mean 76.0)
Competes bounded-node HiGHS MILP 2-ECSS and 2-opt/Or-opt TSP backbones under scale-invariant physical (mst_km, top4, pop/mst_km) topology laws, covers residual population via 20/24-heading lattice corridors and spurs, and polishes with multi-trajectory fixed-seed off-grid simulated annealing, parallel 2-node corridor translation, interior crossing planarization, cold fine-annealing, and exact binary-search leaf retraction.
Combining parallel 2-node corridor slides, exact crossing planarization into shared Steiner junctions, cold fine-polish, and zero-temperature binary-search leaf/centroid tightening saved an additional 16.0 km on practice (-0.46 points vs V14's 53.4) and 14.0 km on unseen holdouts (-1.00 full point vs V14's 77.0), sitting ~76.5 points below blob.py's 129.5.
Most likely failure mode is an extreme outlier unseen city whose real rail network exceeds ~76% people_near across fragmented island geography, achieves mean_detour < 1.36, or has cut_off_share near 0.000.

## Usage
`python entry.py city.json network.json` — strictly stdlib + official kit `requirements.txt` (`numpy`, `scipy`, `networkx`, `pillow`), bit-for-bit deterministic (`node_limit`, zero wall-clock branching), city-agnostic, zero stored maps, zero internet.
