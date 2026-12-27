# Beat the Slime Mould — Deterministic City-Agnostic Railway Solver (V16)

## Submission Summary (4 lines)
52.7 (Berlin 35.1, Seoul 45.2, Madrid 50.7, Vienna 54.1, Warsaw 78.6; 5/5 practice cities beaten, bit-for-bit deterministic; 3/3 unseen WorldPop+OSM holdouts beaten: mean 75.9)
Competes bounded-node HiGHS MILP 2-ECSS and 2-opt/Or-opt TSP backbones under scale-invariant physical (mst_km, top4, pop/mst_km) topology laws, covers residual population via 20/24-heading lattice corridors and spurs, and polishes with multi-trajectory fixed-seed off-grid simulated annealing, distance-aware micro-spur efficiency swaps, 120-degree Weiszfeld Steiner fork zipping, interior crossing planarization, and 9-angle binary-search leaf retraction.
Adding distance-aware micro-spur efficiency swaps, 120-degree Weiszfeld fork zipping across all nodes including peaks, Euclidean length-gradient tightening, and 9-angle binary-search leaf retraction saved an additional 9.2 km on practice (-0.21 points vs V15's 53.0; -25.2 km / -0.67 points vs V14's 53.4) while improving all 3/3 unseen holdouts to 75.9, sitting ~76.8 points below blob.py's 129.5.
Most likely failure mode is an extreme outlier unseen city whose real rail network exceeds ~76% people_near across fragmented island geography, achieves mean_detour < 1.36, or has cut_off_share near 0.000.

## Usage
`python entry.py city.json network.json` — strictly stdlib + official kit `requirements.txt` (`numpy`, `scipy`, `networkx`, `pillow`), bit-for-bit deterministic (`node_limit`, zero wall-clock branching), city-agnostic, zero stored maps, zero internet.
