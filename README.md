# Beat the Slime Mould — Deterministic Steiner & Backbone-Relaxation Solver (`v29`)

## Submission Summary (`v29`)
- **Official 5-City Practice `score.py`:** **`50.1`** (`50.14` exact 1-dec mean, `1765.6 km`, `5/5` real railways beaten: berlin 33.1, madrid 50.1, seoul 44.7, vienna 50.2, warsaw 72.6; `0` island detachments, `5/5` `comps=1, iso=0`)
- **Unseen 3-City WorldPop+OSM Stress `score.py`:** **`73.6`** (`73.63` exact 1-dec mean, `986.7 km`, `3/3` beaten: amsterdam 71.8, prague 42.3, taipei 106.8; `3/3` `comps=1, iso=0`)
- **Dependencies:** Pure Python standard library + `requirements.txt` (`numpy`, `scipy`, `networkx`), deterministic (`OMP_NUM_THREADS=1`), zero city-name or coordinate tables.
