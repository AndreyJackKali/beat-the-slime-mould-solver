# Beat the Slime Mould — Deterministic Steiner & Backbone-Relaxation Solver (`v27b`)

## Submission Summary (`v27b`)
- **Official 5-City Practice `score.py`:** **`50.3`** (`50.34` exact 1-dec mean, `1773.8 km`, `5/5` real railways beaten: berlin 33.2, madrid 50.4, seoul 45.1, vienna 50.3, warsaw 72.7; `0` island detachments, `5/5` `comps=1, iso=0`)
- **Unseen 3-City WorldPop+OSM Stress `score.py`:** **`73.8`** (`73.80` exact mean, `988.6 km`, `3/3` beaten: amsterdam 71.8, prague 42.5, taipei 107.1; `3/3` `comps=1, iso=0`)
- **Dependencies:** Pure Python standard library + `requirements.txt` (`numpy`, `scipy`, `networkx`), deterministic (`OMP_NUM_THREADS=1`), zero city-name or coordinate tables.
