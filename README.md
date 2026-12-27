# Beat the Slime Mould — Deterministic Steiner & Backbone-Relaxation Solver (`v25`)

## Submission Summary (`v25`)
- **Official 5-City Practice `score.py`:** **`50.7`** (`50.66` exact 1-dec mean, `1,787.0 km`, `5/5` real railways beaten: berlin 33.8, madrid 50.9, seoul 45.4, vienna 50.5, warsaw 72.7; `0` island detachments, `5/5` `comps=1, iso=0`)
- **Unseen 3-City WorldPop+OSM Stress `score.py`:** **`74.2`** (`74.17` exact mean, `993.4 km`, `3/3` beaten: amsterdam 72.5, prague 42.5, taipei 107.5; `3/3` `comps=1, iso=0`)
- **Dependencies:** Pure Python standard library + `requirements.txt` (`numpy`, `scipy`, `networkx`), deterministic (`OMP_NUM_THREADS=1`), zero city-name or coordinate tables.
