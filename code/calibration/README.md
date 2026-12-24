# Scripts

All scripts are run from this directory (`python3 name.py`); they import one another by file
name, read the data in `../../data/` and write figures and the two fitted optima in
`../../figures/`. Each analysis script has a `.log` next to it with what it printed when the
results quoted in the article were produced (some older logs are in Spanish). Random seeds are
fixed in the source.

## Modules (imported, not run on their own)

- `model.py` — the SLIR model, its reduced parametrisation, the data loaders, the observation map
  (weekly integral), the batched fixed-step RK4 integrator and the derived quantities
  (growth rate, final size). Single source of truth for model and constants.
- `spain_korea.py` — configuration of the two national series (ILI × influenza-A positivity),
  the search ranges (Table 2) and the staged fit of 28 August 2026 (its stage-1 result,
  `spain_korea_stage1.npy`, is kept).
- `joint_feasibility.py` — the calibration problem class (multi-start sweep + trust-region
  refinement), profiles over a fixed parameter, joint fits with shared values.
- `noise.py` — the declared error model (equation 1 of the article), sigma per week, and the
  variant-B problem (T_g fixed at 4 days, split one half).
- `redo_korea.py` — the definitive seed ranges (lower limit 1e-12) and the `problem()` builder
  used by every later script; also runs the Korean profile over T_g of Figure 2 (`redo_korea.log`).
- `mcmc.py` — affine-invariant ensemble sampler (stretch move), likelihood with sigma·sqrt(phi);
  run on its own it produces the Table 5 row at T_g = 4 d (variant A) and `mcmc_samples.npz`.
- `final_sensitivities.py` — helper functions of the robustness checks, imported by the `redo_*`
  scripts (its own run used the earlier seed range and is superseded).
- `calibrate.py` — the first calibration code (RMSE, Halton multi-start); used by the early
  exploration scripts only.

## Reference calibration and its checks (Sections 5.1–5.3)

- `test_model.py` — six correctness tests of `model.py` against a published fit.
- `regen_artifacts.py` — the reference fits of both countries (Table 3) → `figures/variant_B_thetas.npz`.
- `eight_runs.py`, `seed8_check.py` — dispersion of the eight independent starts; whether the
  Korean end point of one start is a genuine local minimum.
- `seed_profile.py` — chi-square profile over the initial seed, two windows (Section 5.2, Table S5).
- `inoc_physical.py` — the physical seed bound (at least one infected person) as alternative (Table 7).
- `tg_profile.py` — profile over T_g for Spain (Figure 2) and the first likelihood-ratio test.
- `redo_lr.py` — the likelihood-ratio test of common latency and contagious period with the
  definitive ranges (Table 4).
- `window_check.py` — Korea fitted over the Spanish window (Table 7).
- `floor_check.py` — sensitivity to the error floor (Table 7).
- `national_check.py` — growth rates of the national Spanish, regional and Korean series behind the
  decision to compare at national level.

## Bayesian calibration (Section 5.4, S4, S7)

- `mcmc_cut_tg2.py` — the reference Bayesian result: T_g fixed at ten values across the household
  band, chains started at the optimum of each value, samples pooled (Table 5 band row, Table S9,
  Figure 4 bands via `uq_bands_cut.py`). Writes `mcmc_cut_tg2_samples.npz` (78 MB, release asset).
- `uq_bands_cut.py` — posterior and predictive bands and in-sample coverage from the pooled
  samples → `posterior_bands.npz` (read by `figures.py`).
- `mcmc_cut_ends.py` — the same at the two ends of the band, 2.0 and 4.5 days (Table S11).
- `s7_ratio_inputs.py` — the ratio between countries as a function of its random inputs:
  direction, bound, density, several distributions of T_g (supplement S7, Table S11).
- `mcmc_cut_tg.py`, `mcmc_cut_diag.py` — the first run of the cut calibration, with chains started
  at the 4-day optimum, and the diagnosis of its trapped walkers at short T_g; superseded by
  `mcmc_cut_tg2.py`, kept as the record of why the design changed.
- `mcmc_joint_tg.py` — joint posterior with one shared T_g drawn from the band (30 November 2026);
  superseded by the cut calibration.
- `uq_bands.py` — bands from the variant-B posterior (T_g reweighted by the data); superseded by
  `uq_bands_cut.py`; its leave-out check is still the one quoted.

## The insurance series (Section 5.5)

- `claims_korea.py` — calibration of the Korean NHIS series under the pre-declared decision R5;
  `claims_theta.py` stores the optimum for Figure 3 (`figures/claims_theta.npz`).

## Growth rate without the model (Section 5.6, Table 6, Table S10)

- `rise_loglinear.py`, `rise_loglinear2.py` — log-linear fits on the rise, several protocols, on
  data and on the fitted model curves.
- `rise_ratio_ci.py` — interval of the Korea/Spain ratio of the model-free rates by three methods;
  the Monte Carlo one is the one quoted.

## Robustness (Section 5.9, Table 7, supplement S4)

- `redo_sensitivities_wide.py`, `redo_B5.py` — assumed error of the Korean ILI 1, 3, 5 %.
- `redo_CDF_wide.py` — consultation denominator, instantaneous observation, raw Korean ILI cut.
- `s4_robustness.py` — parametric bootstrap of Spain; births and deaths on (Table S4).
- `s4_split.py` — profile of the split of T_g between latency and contagious period (Table S7).
- `block_bootstrap.py`, `block_bootstrap_ratio.py` — block bootstrap of the residuals and the ratio
  of R_eff from paired replicates (Table S8).
- `redo_DF.py` — earlier version of two of the rows (superseded by `redo_CDF_wide.py`).

## Supplement S1–S3

- `s1_numerics.py`, `s1_refcheck.py` — integrator against reference solvers, stability margin,
  final-size relation.
- `s2_directions.py` — singular directions of the weighted sensitivity matrix at the two optima.
- `sensitivity_directions.py` — the same analysis before any calibration (pre-flight check).
- `structural_id.jl` — global identifiability certificate with StructuralIdentifiability.jl
  (`julia structural_id.jl`; the first run installs the package).

## Table 1

- `table1_level0.py` — peaks, width at half height and relative error of the positivity, from the
  data alone. Added when the repository was assembled (24 December 2026); the earlier figures had
  been computed by hand and are reproduced exactly.

## Exploration of the first weeks (kept for the record, not quoted in the article)

`baseline_study.py`, `diag_gamma.py`, `window_study.py`, `window_bounds_check.py`,
`joint_shared.py`, `split_test.py`, `noise_profile_fine.py`, `final_sensitivities_CF.py`: the
exploration of August 2026 on the shape of the baseline, the Carrat bounds, the fitting window,
the shared generation interval and the first uncertainty quantification. Their logs are kept; the
decisions they led to are stated in the article (decisions R1–R5).

## Intermediate files

`figures/variant_B_thetas.npz` (reference optima), `figures/claims_theta.npz`,
`posterior_bands.npz` and `posterior_bands_cut.npz` (identical content: the cut bands),
`mcmc_samples.npz` (variant A and B at/around 4 d), `mcmc_cut_ends_samples.npz`,
`mcmc_cut_tg_samples.npz` and `mcmc_cut_diag.npz` (first run and diagnosis),
`mcmc_joint_tg_samples.npz`, `block_bootstrap_*.npz`, `s4_bootstrap_ESP.npz`,
`spain_korea_stage1.npy`, `optimum_cva*.npy` (first calibration of the regional series).
