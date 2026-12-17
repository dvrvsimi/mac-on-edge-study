# Raspberry Pi formal-result artifacts

This directory contains derived, paper-facing artifacts generated from the 258 formal Raspberry Pi trials in the [complete evidence archive](../../reproducibility/evidence-archive.md). No raw trial, frozen model, input bank, measurement control, logger or runner was changed.

The condition-level unit is one model–precision condition summarized across three technical repetitions. The analysis uses 10,000 model-family cluster-bootstrap replicates with recorded seed `20260827`. The bootstrap samples families with replacement and carries all widths from every selected family into the replicate. It does not treat the three technical repetitions as independent architectures.

## Tables

- `tables/rpi4_condition_summary.csv`: all 86 model–precision condition summaries and derived predictors.
- `tables/rpi4_correlations.csv`: raw- and log-scale Pearson/Spearman associations, with family-cluster intervals for Pearson coefficients.
- `tables/rpi4_regression_fp32.csv` and `tables/rpi4_regression_int8.csv`: the frozen Raspberry Pi MAC-plus-parameter regression and a separate MAC-plus-static-byte sensitivity model.
- `tables/rpi4_family_sensitivity.csv` and `tables/rpi4_log_residual_sensitivity.csv`: family-balanced, leave-one-family-out and MAC-residual checks.
- `tables/rpi4_primary_near_mac_pairs.csv`: the four primary Raspberry Pi task-by-precision contrasts, technical-repeat bootstrap intervals, exact sign-flip p-values and the Pi-local Holm calculation.
- `tables/rpi4_sensitivity_near_mac_pairs.csv`: the sixteen prespecified exploratory width-series contrasts and Benjamini–Hochberg adjustment.
- `tables/rpi4_precision_comparison_by_model.csv` and `tables/rpi4_precision_summary.csv`: paired FP32/INT8 outcomes.
- `tables/rpi4_measurement_quality_summary.csv`: trial completion, validity, voltage, temperature, sampling, drift and repeatability checks.
- `tables/rpi4_family_bootstrap_draws.npz`: compact numerical bootstrap audit output.

## Figures

- `figures/rpi4_energy_vs_macs.png`
- `figures/rpi4_energy_vs_static_bytes.png`
- `figures/rpi4_energy_vs_latency.png`
- `figures/rpi4_primary_near_mac_pairs.png`
- `figures/rpi4_fp32_vs_int8_energy.png`
- `figures/rpi4_repeatability.png`

`analysis_manifest.json` records source and output SHA-256 hashes, the analysis seed and software versions. The manuscript uses these generated artifacts as the source for its Raspberry Pi numerical claims and figures.
