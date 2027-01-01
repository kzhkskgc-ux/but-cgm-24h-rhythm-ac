# Data S1 — but-cgm-24h-rhythm-ac

Code and example data for: *Short-Lag Autocorrelation Metrics of Continuous Glucose Monitoring in Relation to the 24-Hour Baseline Glucose Rhythm and Meal-Response Kinetics*. J Diabetes Sci Technol (submitted).

Repository: https://github.com/kzhkskgc-ux/but-cgm-24h-rhythm-ac · Archive: Zenodo doi:10.5281/zenodo.25828251 (all versions)

## What it does

`Data_S1_but_cgm_24h_rhythm_ac.ipynb` estimates the 24-hour (diurnal) baseline glucose rhythm from continuous glucose monitoring (CGM) data and logged meals, and computes the CGM autocorrelation metrics AC_Mean and AC_Var, for one record or for all records of the BUT CGM dataset:

1. Preprocessing: 5-min CGM to a 15-min clock-aligned grid; gaps of 60 min or less linearly interpolated (longer gaps are not filled and split the record); longest continuous segment; long-term trend removed by Gaussian-process regression (squared-exponential kernel, lengthscale 2 days).
2. Model 1 of Phillips, Collet & Naef (2023): stochastic meal-response model plus a 24-h cosine baseline, B(t) = A0 + A1 (1 + cos(2πt/24 − φ))/2, with an exact Kalman likelihood. Re-implemented in JAX (float64).
3. MAP estimation (multi-start BFGS, 200 starts from the prior) with and without the 24-h term, and BIC comparison (threshold 2 ln 10).
4. Posterior sampling with NumPyro NUTS (Cartesian form of the 24-h term when ΔBIC < 10).
5. AC_Mean and AC_Var as in github.com/HikaruSugimoto/CGM_AC (statsmodels acf, nlags = 30, fft = False), on the 5-min series with the same gap rule.
6. AC_Mean and AC_Var recalculated after subtracting the fitted 24-h term, A1 (1 + cos(2πt/24 − φ))/2 (MAP estimates).
7. Three-day windows: non-overlapping 72-h windows fitted with the same model (MAP and MCMC).
8. Cohort-level analyses (after all records): Spearman correlations with 95% CIs (Fisher z) and Benjamini–Hochberg adjustment, before–after comparison of AC metrics (Wilcoxon), window ICC with bootstrap CI and circular SDs of peak time.

## How to run

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab Data_S1_but_cgm_24h_rhythm_ac.ipynb
```

Run all cells. With the settings as provided, the notebook analyses the example record and writes to `example_output/`; this took about 7.5 min on 4 CPU cores, including the three-day windows. To analyse all records, download BUT CGM from PhysioNet, set `DATA_DIR` to its folder and run section 9; section 10 then gives the cohort-level analyses.

## Input

One folder per record, as in BUT CGM:

- `<id>/<id>_CGM.csv` (semicolon-separated): `Timestamp`, `Glycemia` (mmol/L)
- `<id>/<id>_meals.csv` (semicolon-separated): `Time`, `Meal` (free text; identical labels share one response height)

## Output (`example_output/`)

| File | Content |
|---|---|
| `glucose_BUT<id>.csv` | Model input: time (h), glucose (mmol/L), GP trend and detrended glucose |
| `food_BUT<id>.csv` | Model input: meal times (h) and meal-label index |
| `map_params_circ_<id>.npy` | MAP parameter vector (log scale; order: A0, A1, φ, A11, A12, A21, A22, τ, B22, σ, meal heights) |
| `result_<id>.json` | MAP A1 and peak time, ΔBIC and BIC category, meal-response half-time, MCMC summaries (posterior median and 95% credible interval of A1, circular mean and interval of peak time, R-hat, ESS, divergences), AC_Mean, AC_Var, mean and SD of glucose, and AC_Mean and AC_Var after removal of the 24-h term (`AC_Mean_removed`, `AC_Var_removed`) |
| `fit_<id>.png` | Detrended CGM with the fitted model mean and the 24-h baseline |
| `windows_<id>.csv` | Three-day windows: MAP A1, peak time and ΔBIC, and MCMC summaries for each window |

For the example record (102001): A1 1.12 mmol/L (20.2 mg/dL), peak 17.1 h, ΔBIC 52.9 (24-h term favoured); posterior median A1 1.15 mmol/L (95% CrI 0.89–1.38); AC_Mean 0.448, AC_Var 0.0156; after removal of the 24-h term, AC_Mean 0.314, AC_Var 0.0216. Three-day windows: MAP A1 1.65, 1.27 and 0.87 mmol/L (ΔBIC 31.6, 20.1 and 2.1).

## Validation

- At identical parameters, log posterior and log likelihood equal those of the original TensorFlow code within 0.001.
- In the 24 publicly available participants of the original study, the 6 participants in whom the model without the 24-h term was favoured were the same as in the original publication.
- In 58 BUT CGM records, MAP optima equalled those of the original code in 57 (A1 Spearman ρ 0.9999).
- Results were identical in Python 3.10 and 3.13.
- The Gaussian-process detrending (here with SciPy; GPflow in the original) reproduced the original within 10⁻⁶ mmol/L in 57 of 58 records and within 0.12 mmol/L in one, in which the marginal likelihood is nearly flat in the kernel variance.

## Sources and licences

- **Model and original code:** Phillips NE, Collet T-H, Naef F. Uncovering personalized glucose responses and circadian rhythms from multiple wearable biosensors with Bayesian dynamical modeling. *Cell Rep Methods* 2023;3:100545. doi:10.1016/j.crmeth.2023.100545. Code: github.com/naef-lab/MultiSensor (commit 1fe9f17), Apache License 2.0. This notebook is a derivative work: the model code was translated from TensorFlow/GPflow to JAX/NumPyro/SciPy, with the MAP search, posterior sampling (NUTS, Cartesian parameterisation) and preprocessing of BUT CGM files added. Distributed under the Apache License 2.0 (`LICENSE`).
- **Example data:** record 102001 of the Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database (BUT CGM), version 1.0.0. Šaclová L, Nemcova A, Goldschmidt T, et al. PhysioNet 2026. doi:10.13026/hv8f-3w60. Licence: Creative Commons Attribution 4.0 International. The files are unchanged.
- **Autocorrelation metrics:** Sugimoto H, et al. *Commun Med* 2025;5:103. doi:10.1038/s43856-025-00819-5; github.com/HikaruSugimoto/CGM_AC.


## Changes in version 1.1.0

- 5-min series for the autocorrelation metrics: gaps longer than 60 min are no longer partly filled (version 1.0.0 filled the first 60 min of a longer gap). This changed the longest segment in 7 of the 58 BUT CGM records.
- New sections: AC metrics after removal of the fitted 24-h term, three-day windows, and cohort-level analyses.
- Convergence is described as split R-hat (NumPyro `split_gelman_rubin`), as used in the code.
