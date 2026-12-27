# Beat the Slime Mould — Deterministic Steiner & Backbone-Relaxation Solver (`v24`)

## Submission Summary (`v24`)
- **Official 5-City Practice `score.py`:** **`50.8`** (`5/5` real railways beaten: berlin 34.1, madrid 50.9, seoul 45.4, vienna 50.4, warsaw 73.0; `0` island detachments, `5/5` `comps=1, iso=0`)
- **Unseen 3-City WorldPop+OSM Stress `score.py`:** **`74.4`** (`3/3` beaten, `3/3` `comps=1, iso=0`)
- **Dependencies:** Pure Python standard library + `requirements.txt` (`numpy`, `scipy`, `networkx`), deterministic (`OMP_NUM_THREADS=1`), zero city-name or coordinate tables.
