# Beat the Slime Mould — Deterministic Railway Solver (V9)

## Submission Summary (4 lines)
59.4 (Berlin 38.8, Seoul 49.4, Madrid 55.3, Vienna 61.6, Warsaw 92.0; 5/5 practice cities beaten; also 3/3 unseen cities beaten via city.py: Prague 48.6, Amsterdam 87.9, Taipei 114.9)
Competes a 2-opt/Or-opt TSP backbone (planar crossing hubs, overshoot-capped population-aware detour chords, peripheral ear collapse within a conservative bridge budget, and Fermat-Torricelli/Weiszfeld Steiner smoothing) against an ESMT-first backbone, then bends long edges into dense pockets. Covers remaining population to a scale-invariant density target with stride-3 horizontal 3-row corridors (~2.78 km swath per 1 km) plus 2D-polished short-stop spurs, followed by tip retraction and unified stitch-and-prune.
Dual-backbone competition with planar crossing hubs + overshoot-capped chords and stride-3 horizontal 3-row corridors saved the most track (~70 points below blob.py's 129.5).
Most likely failure mode is an ultra-dense unseen mega-metro whose real rail network exceeds ~75.5% people_near or achieves mean_detour < 1.385, or a compact city whose real cut_off_share is below 0.024.

## Usage
`python entry.py city.json network.json` — deterministic, city-agnostic, zero stored maps, zero internet.
