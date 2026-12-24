# Influenza A(H3N2) in Spain and Korea, 2016–2017: code and data

Code, data and intermediate results behind the article

> J. C. Cortés, A. Sánchez, R. J. Villanueva, J. Lee, K. Nah.
> *A comparison of the 2016–2017 influenza A(H3N2) seasons of Spain and the Republic of Korea
> with a four-compartment transmission model: what two surveillance systems let one say, and
> with what confidence.* Manuscript, December 2026 (draft v6; journal to be decided).

Everything that appears as a number, table or figure in the article and its supplement can be
regenerated from this repository, in the order given below. The repository is the working
directory of the project frozen on 24 December 2026, with the file paths adapted and nothing else
changed in the scripts; the log of every run that the article quotes is kept next to the script
that produced it.

## Layout

```
data/              surveillance series (prepared) and the verbatim downloads they come from;
                   data/README.md records the source, units and preparation of each file
code/calibration/  the model, the calibration and every analysis script, with its .log
                   (what was printed when the results of the article were produced) and the
                   .npz/.npy files that later scripts read; code/calibration/README.md
                   describes every script
figures/           the six figures of the article (pdf + png) and the two fitted optima they use
requirements.txt   Python packages and the versions the results were produced with
CITATION.cff       how to cite
LICENSE            MIT (code); see data/README.md for the terms of each data source
```

## Requirements

Python 3.13 with numpy, scipy, matplotlib, pandas and openpyxl (versions in
`requirements.txt`; no other package is used, the Markov-chain sampler is written in the
scripts). The identifiability certificate of supplement S3 needs Julia 1.13 with
`StructuralIdentifiability.jl`, which the script installs on first run.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code/calibration && python3 test_model.py        # correctness tests of the model (seconds)
```

The scripts use `multiprocessing.Pool` with worker counts fixed in the source (up to 64): they
were run on a server with four Intel Xeon E5-4620 v2 processors (32 physical cores, 64 threads) and 512 GB of RAM. On a smaller machine they still run, more slowly; set
`OMP_NUM_THREADS=1` so that numpy does not oversubscribe the cores. All scripts are run from
`code/calibration/`; they read and write their `.npz` files in that directory and the figures in
`../../figures/`.

## What produces what

| Article | Script | Output read |
|---|---|---|
| Table 1 (peaks, widths, positivity error) | `table1_level0.py` | `table1_level0.log` |
| Figure 1 (data) | `figures.py` | `fig1_datos.pdf` |
| Table 3 (reference fit, T_g = 4 d) | `regen_artifacts.py` | `regen_artifacts.log`, `figures/variant_B_thetas.npz` |
| Section 5.2 (initial infected, eight starts) | `seed_profile.py`, `eight_runs.py`, `seed8_check.py` | their `.log` |
| Figure 2 (profiles over T_g) | `tg_profile.py` (Spain), `redo_korea.py` (Korea), drawn by `figures.py` | `tg_profile.log`, `redo_korea.log` |
| Table 4 (likelihood-ratio test) | `redo_lr.py` | `redo_lr.log` |
| Table 5, row at T_g = 4 d | `mcmc.py` (variant A) | `mcmc.log`, `mcmc_samples.npz` |
| Table 5, band row; Table S9 | `mcmc_cut_tg2.py` | `mcmc_cut_tg2.log`, `mcmc_cut_tg2_samples.npz` (see below) |
| Figure 3 (insurance series) | `claims_korea.py`, `claims_theta.py`, drawn by `figures.py` | `claims_korea.log`, `figures/claims_theta.npz` |
| Table 6, growth rate without the model | `rise_loglinear.py`, `rise_loglinear2.py`, `rise_ratio_ci.py` | their `.log` |
| Figure 4 (fit and residuals, bands) | `uq_bands_cut.py`, drawn by `figures.py` | `posterior_bands.npz` |
| Figure 5 (R_eff against T_g; attack rate) | `figures.py` from the profiles | |
| Table 7, consultation denominator, instant observation, raw Korean ILI | `redo_CDF_wide.py` | `redo_CDF_wide.log` |
| Table 7, Korean ILI error 1–5 % | `redo_sensitivities_wide.py`, `redo_B5.py` | their `.log` |
| Table 7, error floor | `floor_check.py` | `floor_check.log` |
| Table 7, births and deaths; Table S4 bootstrap | `s4_robustness.py` | `s4_robustness.log` |
| Table 7, Spanish window for Korea | `window_check.py` | `window_check.log` |
| Table 7, block bootstrap; Table S8 | `block_bootstrap.py`, `block_bootstrap_ratio.py` | `block_bootstrap.log` |
| Table 7, physical seed bound | `inoc_physical.py` | `inoc_physical.log` |
| Table 7, split of T_g; Table S7 | `s4_split.py` | `s4_split.log` |
| Supplement S1 (numerics) | `s1_numerics.py`, `s1_refcheck.py` | their `.log` |
| Supplement S2 (sensitivity directions) | `s2_directions.py` | `s2_directions.log` |
| Supplement S3 (identifiability certificate) | `structural_id.jl` | `structural_id.log` |
| Supplement S7 (ratio as a function of its inputs) | `mcmc_cut_ends.py`, `s7_ratio_inputs.py` | their `.log`, `mcmc_cut_ends_samples.npz` |

Table 2 (search ranges) is set in the text and in `spain_korea.py` / `redo_korea.py`.

## Order of execution and cost

The intermediate files are included, so any script can be run on its own; the order matters
only if one wants to regenerate everything from the data. Wall times are those recorded in the
logs, on that server.

1. `test_model.py` (seconds).
2. `regen_artifacts.py`: reference fits, writes `figures/variant_B_thetas.npz` (minutes).
3. `tg_profile.py`, `redo_korea.py`, `redo_lr.py`: profiles and likelihood-ratio test (minutes each).
4. `seed_profile.py`, `eight_runs.py`, `seed8_check.py` (minutes).
5. `mcmc.py` (785 s), `mcmc_cut_tg2.py` (3,390 s), `uq_bands_cut.py` (minutes), `mcmc_cut_ends.py` (2,179 s).
6. `claims_korea.py`, `claims_theta.py` (minutes).
7. Robustness: `redo_sensitivities_wide.py`, `redo_B5.py`, `redo_CDF_wide.py`, `inoc_physical.py`,
   `floor_check.py` (785 s), `window_check.py`, `s4_split.py`, `s4_robustness.py` (bootstrap 931 s),
   `block_bootstrap.py` (about 3.5 h in total, Korea dominates), then `block_bootstrap_ratio.py`.
8. `rise_loglinear.py`, `rise_loglinear2.py`, `rise_ratio_ci.py` (seconds).
9. `s7_ratio_inputs.py` (seconds, needs the samples of step 5).
10. `s1_numerics.py`, `s1_refcheck.py`, `s2_directions.py`, `julia structural_id.jl`.
11. `figures.py`, `table1_level0.py`.

Random seeds are fixed in every script, so a rerun reproduces the logs up to floating-point
differences between machines; the multi-start calibrations are deterministic given the seed.

## The one file not in the repository

`code/calibration/mcmc_cut_tg2_samples.npz` (78 MB: the 20 × 51,200 posterior samples of the
ten fixed-T_g calibrations per country) exceeds the size GitHub recommends for a tracked file.
It is distributed as an asset of the release of this repository (and will be deposited with the
article's supplementary data). Place it in `code/calibration/` before running
`uq_bands_cut.py` or `s7_ratio_inputs.py`; or regenerate it with `mcmc_cut_tg2.py`.

## What is deliberately not included

- The two source PDFs of the Valencian report IS-150 and of the KDCA 2017 sentinel guideline
  (4.6 and 4.8 MB, third-party documents): links in `data/README.md`.
- Earlier versions of the intermediate files and of the figure scripts (superseded during the
  work); the scripts of the superseded analyses are kept, and `code/calibration/README.md`
  says which ones they are and what replaced them.
- The LaTeX sources of the article and the supplement, until the article is published.

## Licence and terms

The code is released under the MIT licence (`LICENSE`). The data files keep the terms of their
sources, stated file by file in `data/README.md`: WHO FluNet and FluID (attribution to WHO and
to the national institutions that report to them), the Korea Disease Control and Prevention
Agency, the Korean open-data portal (NHIS dataset, free to use) and the Generalitat Valenciana.
