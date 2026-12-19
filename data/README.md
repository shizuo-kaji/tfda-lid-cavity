# Curated Public Simulation Dataset (`data/`)

This directory contains compressed numerical simulation benchmarks (`*.tsv.gz`, 5.99 MB total) from Direct Numerical Simulation (DNS) and Topological Flow Data Analysis (TFDA) of the 2D lid-driven cavity flow across six representative Reynolds numbers:

$$Re \in \{14000,\; 15000,\; 15300,\; 15400,\; 15500,\; 16000\}$$

over the dimensionless observation window $t \in [5000.01, 5200.00]$ sampled at $\Delta t = 0.01$ ($20{,}000$ frames per Reynolds number, TFDA extraction threshold $5 \times 10^{-4}$). All files are 100% numerical fluid simulation data accompanying [arXiv:2502.00664](https://arxiv.org/abs/2502.00664).

## File Layout

- `Re_<Re>_20k_snapshot_{1,2}_0.0005.tsv.gz` (12 files, 0.65 MB total):
  Tab-separated COT records with columns `time`, `cot` (planar tree string representation or `error` when the topological extractor encounters an unresolved frame), and `info` (list of `(x, y)` corner-vortex center coordinates in exporter coordinates).
- `energy/energy_js_Re<Re>_t5000_5200.dat.tsv.gz` (6 files, 5.34 MB total):
  Seven-column global DNS integral observables; columns 3–7 correspond to `energy`, `enstrophy`, `angular_momentum`, `parinstrophy`, and `time`.

## Usage

`lid-cavity graph` transparently decompresses `.tsv.gz` and `.dat.tsv.gz` inputs:

```sh
PYTHONPATH=src python -B -X utf8 -m lid_cavity graph data --sample-step 0.01 --out runs/core-graphs
```

For fast synthetic testing without reading full 20,000-frame trajectories, generate deterministic synthetic regimes via:

```sh
PYTHONPATH=src python -B -X utf8 -m lid_cavity synthetic --re 14000 15000 16000 --samples 2000 --out runs/synthetic-data
```
