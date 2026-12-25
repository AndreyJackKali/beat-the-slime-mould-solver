# Beat the Slime Mould — Deterministic City-Agnostic Railway Solver (V13)

## Submission Summary (4 lines)
53.9 (Berlin 35.9, Seoul 46.2, Madrid 52.1, Vienna 54.9, Warsaw 80.6; 5/5 practice cities beaten, deterministic; 3/3 unseen WorldPop+OSM holdouts beaten: mean 77.5)
Competes bounded-time HiGHS MILP 2-ECSS and 2-opt/Or-opt TSP backbones (with planar crossing hubs, overshoot-capped detour chords, peripheral ear collapse, and Weiszfeld Steiner smoothing) under a scale-invariant physical (mst_km, top4, pop/mst_km) topology law. Covers remaining population to a km^2 density target via multi-orientation 24-lattice corridors and 2D-polished spurs, followed by O(1) leaf pruning and cutoff-ball loop stitching.
Co-optimizing backbone bridge/detour margins via scale-invariant physical urban density and MST-spread laws with bounded-time HiGHS MILP cover/2-ECSS and unified stitch-and-prune saved the most track (~75.6 points below blob.py's 129.5).
Most likely failure mode is an extreme outlier unseen city whose real rail network exceeds ~76% people_near across discontinuous island geography, achieves mean_detour < 1.37, or has cut_off_share near 0.000.

## Usage
`python entry.py city.json network.json` — deterministic, city-agnostic, zero stored maps, zero internet.
