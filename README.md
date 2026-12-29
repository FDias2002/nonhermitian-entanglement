# Entanglement crossover at the merging of imaginary Dirac points

Companion code for the Letter and Supplemental Material:

> F. Salvado-Dias and F. Roccati, *Entanglement crossover at the merging of imaginary Dirac points* (2026).

The numerical dataset and a frozen snapshot of this code are archived on Zenodo:
[https://doi.org/10.5281/zenodo.25764427](https://doi.org/10.5281/zenodo.25764427).

## Installation

Python 3.10+ is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start: reproduce all figures

Download the numerical dataset from Zenodo (or pass `--archive <path>` if you already downloaded `nonhermitian-entanglement-data-v1.0.0.zip`) and run the plotting scripts:

```sh
python download_data.py
python plot/fig3.py      # single figure
python plot_all.py       # all ten figures
```

PDF and PNG outputs are written to `figures/` (ignored by Git). Scripts use Matplotlib's bundled `DejaVu Sans` rather than the manuscript's commercial typeface, so minor label spacing and line widths may differ slightly from the published PDFs.

## Figures and tables

| Paper item | Plot script | Generator script | Input scope and approximate cost |
|---|---|---|---|
| **Fig. 1** Crossover map | [`plot/fig1.py`](plot/fig1.py) | [`generate/fig1.py`](generate/fig1.py) | Continuum sine-kernel map $G_r(x)$ and 1% lines (~2 s) |
| **Fig. 2** Model and annihilation | [`plot/fig2.py`](plot/fig2.py) | [`generate/fig2.py`](generate/fig2.py) | Closed-form Bloch spectrum and decay rates (~2 s) |
| **Fig. 3** Data collapse and drop | [`plot/fig3.py`](plot/fig3.py) | [`generate/fig3.py`](generate/fig3.py) | Derived from archived two-band scans in `data/inputs/` (~3 s) |
| **Fig. 4** Physical picture | [`plot/fig4.py`](plot/fig4.py) | [`generate/fig4.py`](generate/fig4.py) | Infidelity, prolate sine-kernel spectrum, mode entropy (~1 s) |
| **Fig. S1** IDP phase diagrams | [`plot/figS1.py`](plot/figS1.py) | [`generate/figS1.py`](generate/figS1.py) | Closed-form EP boundaries and merging paths (~1 s) |
| **Fig. S2** Three merging paths | [`plot/figS2.py`](plot/figS2.py) | [`generate/figS2.py`](generate/figS2.py) | Bloch spectra and jump sizes along the three paths (~2 s) |
| **Fig. S3** Three-band collapse | [`plot/figS3.py`](plot/figS3.py) | [`generate/figS3.py`](generate/figS3.py) | Full 42-point three-band lattice calculation (~1.5 min, 1 thread) |
| **Fig. S4** Near-EP infidelity | [`plot/figS4.py`](plot/figS4.py) | *(none)* | Evaluated directly from closed-form Bloch eigenvectors (~1 s) |
| **Fig. S5** Logarithmic coefficient | [`plot/figS5.py`](plot/figS5.py) | [`generate/figS5.py`](generate/figS5.py) | Derived from archived `S_table_*.json` tables in `data/inputs/` (~1 s) |
| **Fig. S6** Correlations and relaxation | [`plot/figS6.py`](plot/figS6.py) | [`generate/figS6.py`](generate/figS6.py) | Full exact no-click correlation and dynamics sweep (~6 min, 1 thread) |
| **Table S1** Merging paths | — | — | Analytic expressions (`data/tables/S1.csv`) |
| **Table S2** $2\zeta(r)$ and $\Upsilon(r)$ | — | [`generate/tableS2.py`](generate/tableS2.py) | Adaptive quadrature and digamma integral (~1 s) |
| **Table S3** 13-model universality | — | [`generate/tableS3.py`](generate/tableS3.py) | Reconstructed from 936-point `data/inputs/scanM.json` (~1 s) |

## Regenerating data and running checks

Pin BLAS/OpenMP to a single thread for deterministic, low-memory runs:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python generate/fig4.py
```

The large-block two-band entropy scans (`ell` up to 4096 in `data/inputs/scanA.json`, `scanM.json`, and `S_table_*.json`) are archived precomputed inputs. Independent verification scripts in `checks/` test both those archived inputs and the additional numerical claims in the text:

- [`checks/entropy_samples.py`](checks/entropy_samples.py): recomputes a sample of block entropies across `scanA.json`, `scanM.json`, and `S_table_*.json` directly from the Bloch matrices (~5 s).
- [`checks/number_variance.py`](checks/number_variance.py): checks the particle-number variance scaling law of Eq. (13) and Sec. S6B at $\ell = 1024$ (~1.5 min).
- [`checks/open_boundaries.py`](checks/open_boundaries.py) (with helper [`checks/common.py`](checks/common.py)): checks the open-chain statements in Sec. S6C (infinite-chain vs. ring vs. open chain at $L=64$, skin effect, $10^{-12}J$ perturbation sensitivity at $L=64, 128, 256$, gapped-side agreement, and zero-flux $O(1/L)$ convergence; ~50 s).
- [`checks/open_precision.py`](checks/open_precision.py): 60-digit arbitrary-precision (`mpmath`) open-chain verification at $L = 64, 72, 88$ (~20 s).
- [`checks/compare_data.py`](checks/compare_data.py): compares a regenerated `data/` tree against the archived reference dataset.

## Repository layout

- `src/`: shared Bloch, correlation-matrix, sine-kernel, no-click dynamics, and plotting style modules.
- `generate/`: scripts to regenerate figure and table datasets into `data/`.
- `plot/`: one plotting script per figure (writing PDF and PNG into `figures/`).
- `checks/`: independent numerical verification scripts.
- `download_data.py`, `plot_all.py`: top-level helpers to fetch `data/` and render all figures.

## Licenses

- **Code** (`src/`, `generate/`, `plot/`, `checks/`, top-level scripts): [MIT License](LICENSE).
- **Numerical datasets** (`data/` on Zenodo): [Creative Commons Attribution 4.0 International (CC BY 4.0)](DATA_LICENSE).

## Citation

If you use this code or dataset, please cite our paper:

```bibtex
@misc{salvado-diasEntanglementCrossoverMerging2026,
  author = {Salvado-Dias, Francisco and Roccati, Federico},
  title = {Entanglement crossover at the merging of imaginary Dirac points},
  year = {2026},
  note = {Preprint; companion data and code at https://doi.org/10.5281/zenodo.25764427}
}
```
