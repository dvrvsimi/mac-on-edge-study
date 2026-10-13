# Frozen Raspberry Pi Energy Analysis Plan

Status: frozen before restarting formal measurement on 26 August 2026.

This document fixes the analysis choices that must not be selected after seeing
the complete formal outcome data. Operational values are mirrored in
`measurement_controls.toml`, whose hash is stored with every session and trial.

## 1. Analysis units and outcome

The trial-level outcome is net board-level energy per successful inference in
microjoules. It is the integrated active-window energy minus the energy expected
from the arithmetic mean of the immediately adjacent, equal-duration pre-idle
and post-idle windows, divided by the number of successful invocations.

Each model/precision condition has three scheduled attempts. Its condition
estimate is the arithmetic mean across technically valid attempts. A condition
requires at least two valid attempts for model-level summaries; otherwise it is
reported as incomplete and omitted from model-level regression. No missing
trial is imputed.

Finite negative net-energy estimates are retained without clipping and do not
make a technically sound trial invalid. They indicate that the active-minus-
idle signal was not resolved above the matched baseline in that attempt.

## 2. Primary predictors and scale

The primary static predictor is the model MAC count from
`tables/complexity_table.csv`. The competing static predictor is estimated
parameter storage: parameter count multiplied by four bytes for FP32 or one
byte for INT8. This definition is fixed and does not use measured energy.

The primary outcome remains on its linear microjoule scale so zero and negative
estimates remain representable. MACs and estimated parameter bytes are
standardized to zero mean and unit standard deviation separately within FP32
and INT8. Separate regressions are fitted for each precision:

`net energy per inference = standardized MACs + standardized parameter bytes + task indicators`

Task is included as a categorical adjustment because the corpus is not a
balanced experiment over datasets. Family is not treated as an ordinary fixed
effect; dependence among widths from the same construction family is handled
by family-clustered resampling. Coefficients, partial fit contributions and
prediction errors are reported. They are associations within this corpus, not
causal effects of dataset type.

Log-log regressions are secondary sensitivity analyses and include only
conditions with positive mean net energy. Their restricted sample is stated
explicitly; they cannot replace the linear primary result.

## 3. Confidence intervals

Primary regression uncertainty uses 10,000 family-cluster bootstrap replicates.
Each replicate samples model families with replacement and retains every width,
task and precision belonging to each sampled family. Percentile 95% intervals
are reported. The random seed and software versions used by the final analysis
will be stored with its output.

The three attempts are summarized within condition before the family bootstrap;
they are repeated measurements, not three independent models.

## 4. Controlled architecture comparisons

The two confirmatory near-MAC pairs are:

1. CIFAR-10 probe: `std_conv_32` versus `dw_conv_64`.
2. Keyword spotting: `kws_std_conv_32` versus `kws_dw_conv_64`.

Each is evaluated separately for FP32 and INT8, producing four confirmatory
contrasts. Holm correction controls family-wise error across those four tests.
Effect sizes and confidence intervals are reported even when corrected tests
are not significant.

The eight exploratory sensitivity pairs are:

- CIFAR-10: `std_conv_36`/`dw_conv_72`, `std_conv_40`/`dw_conv_80`,
  `std_conv_28`/`dw_conv_56`, `std_conv_24`/`dw_conv_48`, and
  `std_conv_20`/`dw_conv_40`.
- Keyword spotting: `kws_std_conv_28`/`kws_dw_conv_56`,
  `kws_std_conv_24`/`kws_dw_conv_48`, and
  `kws_std_conv_20`/`kws_dw_conv_40`.

Across two precisions these produce sixteen exploratory contrasts.
Benjamini-Hochberg correction at 5% false-discovery rate is applied across all
sixteen. They are not described as confirmatory results.

## 5. Technical validity and exclusions

Only the frozen technical rules in `measurement_controls.toml` and the runner
may invalidate a trial. These include invocation failure, identity mismatch,
incorrect host controls, throttling, temperature or voltage limits, excessive
idle drift, missing phase coverage, excessive measured-window sampling gaps,
and any measured-window power, auxiliary or platform read error.

Logger lead/trail diagnostics remain in the evidence but cannot invalidate a
trial unless the problem also affects a measured window or its interpolation
brackets. An unusual latency or energy value is never an exclusion reason.

Every failed or invalid attempt remains in the evidence and register with its
reason. There is no outcome-based replacement and no outlier deletion. A failed
deployment is reported in deployment totals and family/precision tables but is
absent from energy regression because no energy outcome exists; another model
is never substituted.

## 6. Secondary analyses

Secondary results may examine activation-output bytes, estimated activation
read/write bytes, BOPs, artifact size, latency, family, task and precision
interactions. They must be labelled exploratory. Results are accompanied by
the primary analyses above, not used to redefine them.

The single VWW and ToyADMOS families demonstrate application breadth. They do
not estimate a dataset effect because neither task has within-task family
replication comparable to CIFAR-10 or keyword spotting.
