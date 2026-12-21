# Topological Flow Data Analysis for Lid-Driven Cavity Transient Flows

[![arXiv](https://img.shields.io/badge/arXiv-2502.00664-b31b1b.svg)](https://arxiv.org/abs/2502.00664)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Companion Python package (`lid-cavity`), reproducible simulation benchmarks, and interactive web visualization for:

> Takashi Sakajo, Takeshi Matsumoto, Shizuo Kaji, Tomoo Yokoyama, and Tomoki Uda,  
> **“Topological flow data analysis for transient flow patterns: a graph-based approach,”**  
> arXiv preprint [arXiv:2502.00664](https://arxiv.org/abs/2502.00664) (2025), DOI: [10.48550/arXiv.2502.00664](https://doi.org/10.48550/arXiv.2502.00664).

**Interactive Web Demo (GitHub Pages):** **[https://shizuo-kaji.github.io/tfda-lid-cavity/](https://shizuo-kaji.github.io/tfda-lid-cavity/)**  
Run a real-time 2D incompressible Navier–Stokes ($\psi$–$\omega$) lid-driven cavity fluid simulation in a background Web Worker with live iso-$\psi$ streamlines, vorticity/speed fields, Lagrangian tracer particles, mouse vortex perturbations, instantaneous persistence-simplified Merge-Tree Compressed Orbit Tree (COT) extraction, and live Streamfunction Persistence Diagrams; inspect transition edge occurrences and before/after flow fields; or explore all 25 Reynolds numbers ($Re = 14000\text{--}16000$) from the paper with canonical union diff graphs, $25\times 25$ Jensen–Shannon divergence matrices, order-2 non-Markov memory $\Delta H_{\mathrm{mem}}$, symbolic recurrence $R_\ell$, held-out harmonic $S_H$, Transfer Entropy, and client-side `.tsv` / `.csv` / `.gz` parsing (`EN / 日本語` UI).

![TFDA Computational Scheme](docs/assets/scheme.svg)

## Overview

Topological Flow Data Analysis (TFDA) extracts local streamline structures from two-dimensional instantaneous velocity/streamfunction fields and represents their global planar connectivity as a Compressed Orbit Tree (COT) string. Applied to transient 2D lid-driven cavity flow ($Re \in [14000, 16000]$, $t \in [5000.01, 5200.00]$, $\Delta t = 0.01$), TFDA reduces infinite-dimensional streamline evolution to a discrete symbolic trajectory and directed transition graph while preserving exact physical timestamps alongside global kinetic energy $E(t)$ and enstrophy $Z(t)$.

Key methodological components in `lid-cavity`:

- **Self-Contained 2D Cavity Flow Simulation & Merge-Tree Persistence Topology** (`simulation.py`, `topology.py`, `plotting.py`): Streamfunction–vorticity ($\psi$–$\omega$) incompressible Navier–Stokes solver on $[0, 1]^2$ with exact DST-I spectral Poisson projection, 3-stage SSP-RK3 and spectral IMEX Crank–Nicolson integration, energy/enstrophy-conserving Arakawa advection, 2nd-order Woods/Jensen wall vorticity, 2D trapezoidal integral observables, stellar-bilinear level-set Merge-Tree COT and Streamfunction Persistence Diagram extraction (tunable persistence threshold $\tau$), and multi-panel streamline + vorticity rendering (`lid-cavity simulate --plot`). *(Uses a regularized lid velocity profile by default for smooth transient exploration; `lid_exponent=0` reproduces the classical Ghia–Ghia–Shin $Re=1000$ benchmark.)*
- **Location-Annotated COT Encoding, Transition Graphs & Non-Markov Memory** (`cot.py`, `graph.py`, `markov.py`): Fixed nearest-center assignment of corner vortices $(c_0, c_1, c_2) \in \{0, 1, 2, 3\}^3$ ($c_0 = \mathrm{TL}$, $c_1 = \mathrm{BL}$, $c_2 = \mathrm{BR}$ per Eq. 7 of [arXiv:2502.00664](https://arxiv.org/abs/2502.00664)), explicit retention of unresolved frames (`status != "ok"`), default `skip`-bridged transition counting, departure-weighted conditional transition entropy $H_1$, order-2 non-Markovian topological phase memory gain $\Delta H_{\mathrm{mem}} = H_1 - H_2$, per-state dwell-time regularity, and pairwise Jensen–Shannon edge-flux divergence.
- **Relabel-Invariant Symbolic Recurrence & Harmonic Phase Diagnostics** (`period.py`, `harmonic_period.py`): Chance-corrected symbolic equality recurrence $R_\ell$ on the uncompressed time grid, standardized window ACF and Hann PSD comparisons, COT one-hot indicator power sums, and strictly held-out Fourier harmonic phase-template Brier skill $S_H$.
- **Observational Predictive Information & Strict-Exclusion CCM** (`categorical.py`, `information.py`, `continuous_information.py`, `ccm.py`, `ccm_neighbors.py`, `resampling.py`): Train / validation / held-out test splits separated by embedding-span gaps, multi-category Brier prediction gain, discrete and Frenzel–Pompe/KSG-1 nearest-neighbor Transfer Entropy, retained-observation block-permutation nulls (including exact $4! = 24$ enumeration and family-wide Holm correction), and exact original-clock neighbor exclusion for `pyEDM` 2.3.1.
- **Write-Once Provenance** (`provenance.py`, `study.py`): Every CLI or JSON study run writes a fresh directory with `manifest.json` recording SHA-256 digests of all inputs and package modules.

Methodological specifications and validation records are documented in [docs/protocol/accepted-protocol.md](docs/protocol/accepted-protocol.md) and [docs/protocol/protocol-validation.md](docs/protocol/protocol-validation.md).

## Installation

Requires Python 3.11 or newer. Core dependencies are minimal (`numpy`, `pandas`, `scipy`, `networkx`).

```sh
pip install -e .

# Optional extras: diagnostic figure rendering ([plot]), numeric CCM ([ccm]), or development tools ([dev])
pip install -e ".[plot,dev]"
pip install -e ".[ccm]"
```

You can also run directly from a source checkout without installing into the active environment via `PYTHONPATH=src python -B -X utf8 -m lid_cavity ...`.

## CLI & Python API Quickstart

Every analysis command writes to a **new** `--out` directory (existing directories are refused to protect provenance).

```sh
# 0. Run a self-contained 2D lid-driven cavity fluid simulation, extract COTs & plot streamlines/vorticity
lid-cavity simulate --re 8000 --grid 65 --duration 20 --sample-step 0.02 --plot --out runs/sim-re8000
lid-cavity graph runs/sim-re8000 --sample-step 0.02 --out runs/sim-re8000-graph

# 1. One-command end-to-end reproduction of bundled 6-Re DNS transition graphs and core studies
lid-cavity reproduce --data data --out runs/reference

# 2. Or build *_frames.csv tables and run declarative JSON experiment specifications step-by-step
lid-cavity graph data --sample-step 0.01 --out runs/core-graphs
lid-cavity study configs/period.json --out runs/period
lid-cavity study configs/harmonic-period.json --out runs/harmonic
lid-cavity study configs/categorical-validation.json --out runs/categorical-check
lid-cavity study configs/te.json --out runs/te
lid-cavity study configs/sensitivity.json --out runs/sensitivity
lid-cavity study configs/benchmark-validation.json --out runs/discrete-benchmarks
lid-cavity study configs/continuous-benchmark-validation.json --out runs/continuous-benchmarks

# 3. Single-series diagnostics, synthetic benchmark generation, figure rendering, and local Web Demo server
lid-cavity period runs/core-graphs/14000_frames.csv --columns state --method recurrence --min-period 2 --max-period 10 --out runs/re14000-period
lid-cavity harmonic runs/core-graphs/15300_frames.csv --train-samples 10000 --harmonics 6 --out runs/re15300-harmonic
lid-cavity synthetic --re 14000 15300 16000 --samples 2000 --out runs/synthetic-tsv
lid-cavity plot harmonic runs/harmonic --out runs/harmonic-figures
lid-cavity serve --port 8765 --open
```

Python library usage:

```python
from lid_cavity.embedding import delay_embed
from lid_cavity.harmonic_period import harmonic_diagnostic_case
from lid_cavity.information import transfer_entropy
from lid_cavity.markov import empirical_transition, small_step_generator

vectors, anchors = delay_embed(signal, dimension=30, delay=30)
te_bits = transfer_entropy(source_labels, target_labels, history=1, horizon=1)
```

## Open Simulation Data Guarantee

All datasets bundled in this repository (`data/*.tsv.gz`, `data/energy/*.dat.tsv.gz`, and quantized web presets in `docs/data/*.json`) consist exclusively of public numerical simulation outputs of the 2D lid-driven cavity benchmark ($Re \in \{14000, 15000, 15300, 15400, 15500, 16000\}$ in `data/`, and all 25 conditions $Re \in [14000, 16000]$ in `docs/data/`) and deterministic synthetic dynamical benchmarks (`lid_cavity.benchmarks`). No unpublished field measurements, proprietary records, or personal data are included. See [data/README.md](data/README.md) for column schemas.

## Repository Structure

```text
tfda-lid-cavity/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── .github/workflows/      # Automated CI (pytest + ruff) and zero-build GitHub Pages deployment
├── docs/                   # Zero-build ES2022 interactive Web Demo + vector scheme + protocol docs
├── src/lid_cavity/         # Core analysis modules, synthetic/control benchmarks, plotting, and CLI
├── configs/                # Reproducible JSON study specifications
├── data/                   # Compressed 6-Reynolds public DNS/TFDA benchmark (.tsv.gz, 5.99 MB)
└── tests/                  # Mathematical invariant, protocol, CLI, and repository hygiene tests
```

Run tests and static checks:

```sh
PYTHONPATH=src python -B -X utf8 -m unittest discover -s tests -v
node --test tests/js/parity.test.mjs
ruff check --no-cache src tests
ruff format --no-cache --check src tests
```

## Citation

If you use this codebase, interactive visualization, or dataset in your research, please cite:

```bibtex
@misc{sakajo2025topological,
  title         = {Topological flow data analysis for transient flow patterns: a graph-based approach},
  author        = {Sakajo, Takashi and Matsumoto, Takeshi and Kaji, Shizuo and Yokoyama, Tomoo and Uda, Tomoki},
  year          = {2025},
  eprint        = {2502.00664},
  archivePrefix = {arXiv},
  primaryClass  = {physics.flu-dyn},
  doi           = {10.48550/arXiv.2502.00664},
  url           = {https://arxiv.org/abs/2502.00664}
}
```

## Acknowledgments

Consolidation and modernization of the research codebase, documentation, and interactive GitHub Pages visualization were carried out with the assistance of Google Gemini / Claude / Codex.
