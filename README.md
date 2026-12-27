# Beat the Slime Mould — Deterministic Steiner & Backbone-Relaxation Solver (`v28`)

## Submission Summary (`v28`)
- **Official 5-City Practice `score.py`:** **`50.2`** (`50.20` exact 1-dec mean, `1767.4 km`, `5/5` real railways beaten: berlin 33.2, madrid 50.2, seoul 44.7, vienna 50.3, warsaw 72.6; `0` island detachments, `5/5` `comps=1, iso=0`)
- **Unseen 3-City WorldPop+OSM Stress `score.py`:** **`73.7`** (`73.67` exact 1-dec mean, `986.9 km`, `3/3` beaten: amsterdam 71.8, prague 42.3, taipei 106.9; `3/3` `comps=1, iso=0`)
- **Dependencies:** Pure Python standard library + `requirements.txt` (`numpy`, `scipy`, `networkx`), deterministic (`OMP_NUM_THREADS=1`), zero city-name or coordinate tables.
