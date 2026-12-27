# Beat the Slime Mould — Deterministic City-Agnostic Railway Solver (V14)

## Submission Summary (4 lines)
53.4 (Berlin 35.4, Seoul 46.2, Madrid 51.2, Vienna 54.9, Warsaw 79.4; 5/5 practice cities beaten, bit-for-bit deterministic; 3/3 unseen WorldPop+OSM holdouts beaten: mean 77.0)
Competes bounded-node HiGHS MILP 2-ECSS and 2-opt/Or-opt TSP backbones under scale-invariant physical (mst_km, top4, pop/mst_km) topology laws, covers residual population via 20/24-heading lattice corridors and spurs, and applies 110,000-step fixed-seed off-grid simulated annealing over the joint network. Every move (Steiner fork split, node shift, spur re-hang, loop re-route, and leaf prune) strictly enforces hard limits on people_near, mean_detour, and peak-stranding cut_off_share.
Co-optimizing scale-invariant MILP/TSP backbones with joint off-grid simulated annealing over backbone, corridor, and spur nodes saved the most track (~76.1 points below blob.py's 129.5 and -0.51 points below V13's 53.93).
Most likely failure mode is an extreme outlier unseen city whose real rail network exceeds ~76% people_near across fragmented island geography, achieves mean_detour < 1.36, or has cut_off_share near 0.000.

## Usage
`python entry.py city.json network.json` — strictly stdlib + official kit `requirements.txt` (`numpy`, `scipy`, `networkx`, `pillow`), bit-for-bit deterministic (`node_limit`, zero wall-clock branching), city-agnostic, zero stored maps, zero internet.
