# LWDP integrity review and the one-hour target

15 December 2026 · Git revision `1818b08` plus the two existing working-tree edits · MAE in hours per station-day

**I found no direct evidence of intentional sabotage.** There is a major missing-data bug, the pretraining validation has a station leak, and the published v3 score cannot be attributed to the current default pipeline. None establishes intent. The reported public best of 2.51597 would have to improve by 60.3% to reach 1.00. I found no demonstrated route to that result under this competition's constraints.

## What the evidence supports

* Git object verification passed. The history available here starts with the assembled solution and has just two commits. All 213 extracted files matched the local ZIP byte for byte, excluding a generated Python cache. The ZIP SHA-256 is `571a7df8b29a0a264ba8d32cb55e6c1c9347d368fe550badbedc4c64770f0ef0`. There is no independent organizer checksum in the workspace.
* The pending changes in [nn_models.py](team_model/nn_models.py) and [physics_ode.py](team_model/physics_ode.py) add optional architectures, heads and trajectories. On identical seeded CPU inputs, all three original network defaults gave exactly the same outputs as HEAD. The ODE target-day output matched the old 48-hour calculation. The shipping model does not enable the new attention head or use the new i5 ODE. These checks cover representative forward passes.
* I matched every label, key, year, fold and climate in all six out-of-fold (OOF) tables to the training data and project maps. All 33 rows of the two historical benchmark CSVs were reproducible to rounding. Each saved 53-station file passed the official check for 37,468 rows. Each 9,898-row submission matched the corresponding predictions by ID after rounding. **The root [submission.csv](submission.csv) is byte-identical to v3.** The reported best is [the archived v1 file](artifacts/submission_v1_2.51597.csv). I have no independent leaderboard record or private labels. No upload was made.
* The [brief, pp. 2–3](Hackathon_sujet.pdf) and [official scorer](data/code_kit/run.py) use pooled MAE over labeled station-days, on seven different stations per leaderboard. Each group has one station per climate. The report's 1/3 mountain/semi-continental split conflicts with the brief's 2/2. Equal-climate MAE is useful for model selection. It differs from the scorer on the imbalanced 35-station development set.

## Recomputed results

All comparisons use 12,648 labeled days in 2023 and 12,684 in 2025. Balanced MAE averages the 14 year-by-climate means. Pooled MAE gives each labeled day equal weight. The older report's average of two yearly pooled scores can differ slightly.

| Prediction | 2023 pooled | 2025 pooled | Both pooled | Balanced |
|---|---:|---:|---:|---:|
| v1 reconstructed | 2.3294 | 2.7152 | 2.5226 | 2.6116 |
| v2 reconstructed | 2.3204 | 2.6939 | 2.5074 | 2.5888 |
| v3 weights on default cached components | 2.3198 | 2.6919 | 2.5061 | 2.5864 |
| v3 mixed cache, provisional | 2.3006 | 2.6887 | 2.4949 | 2.5703 |
| New compact temporal CNN, hourly sum | 2.6928 | 2.9684 | 2.8308 | 2.9275 |
| Same CNN, daily L1 output | 2.4637 | 2.8035 | 2.6338 | 2.7185 |
| New recurrent wetness model, daily L1 output | 2.4956 | 2.8622 | 2.6792 | 2.7703 |
| 50% CNN daily + 50% v2 | 2.3472 | 2.7062 | 2.5269 | 2.6050 |
| 50% recurrent daily + 50% v2 | 2.3611 | 2.7342 | 2.5479 | 2.6299 |

Historical rows are reconstructions from base predictions, not full retrains. The published v1/v3 yearly values use a weighted median that accepts exactly half the mass. Normalizing with the production epsilon changes some ties, shifting balanced MAE by under 0.0001. The original runs used different seed counts and potentially different features. A v1 reproduction cannot be certified from these files. In particular [benchmark_models.py](benchmark_models.py#L181) describes 48 hours but now inherits a 72-hour default from [features.py](team_model/features.py#L1005). [reproduce_v1.py](reproduce_v1.py#L109) explicitly requests 48 hours.

The two new CPU runs used 2019 onward, one seed per fold, fixed transforms, complete year boundaries, and all labeled validation rows. Each training split excludes the entire validation station fold and the entire validation year. Both models learn from hourly wet fractions and daily absolute error separately. The CNN sees 12 previous and four subsequent weather hours. The recurrent model sees current and previous weather and carries eight learned wetness states, with 12 hours of warm-up. No external data or test weather entered training or tuning. Their daily outputs beat their hourly sums, but neither improves v2 in the 50/50 comparison. Only 13 of 35 stations improved in the CNN/v2 blend. These are small controlled experiments, not tests of every possible architecture.

## Findings in priority order

1. **A single missing flux disables the water-film feature.** In [features.py](team_model/features.py#L442), a missing `le_pm` makes the state NaN. Both clamp comparisons then fail until a time gap resets it. Of 3,005,256 mainland training hours, **1,393,112** hours on 28 stations had valid flux but missing film. In 2023 alone that was 239,017 of 306,600 hours, versus 11,265 in 2025. A temporary copy with [the proposed patch](pm_film_recovery.patch) recovered all these hours and retained missing values for genuinely unknown flux. It restarts from zero after the interruption. The model also has other water-balance features, and the v1 reproduction excludes this channel. **No MAE gain has been measured from this repair.** The patch is unapplied so it cannot change the run being audited.
2. **The v3 spatial split is incomplete.** [benchmark_pretrain.py](benchmark_pretrain.py#L161) calibrates its ODE using hourly labels from all mainland stations outside the validation year. Those labels influence simulated targets and the backbone shared across folds. The fold exclusion starts at fine-tuning. Move ODE fitting, simulation and backbone fitting inside each outer split. Cache by fold, year, configuration and source hashes. This finding concerns local validation. I found no evidence that competition test labels were used.
3. **Climate weighting and provenance differ.** [model.py](team_model/model.py#L179) omits `clim_power`, so [features.py](team_model/features.py#L1158) supplies 1.0, despite the 0.25 banner. I obtained 2.5703 by substituting the six positional arrays per year in `c025_cache` into the v2/v3 predictions and retaining the other four components. Those arrays lack row keys, so alignment and training settings remain unverified. Neither v3 row is an exact evaluation of today's model. The observed leaderboard changes do not isolate climate weighting, SIM2 or pretraining.
4. **Holdout boundaries need to precede preprocessing.** [The humidity adjustment](team_model/features.py#L353) estimates a station's 99th percentile from the whole input folder, including during prediction. The [kit](data/code_kit/README.md) requires learned normalization in fit. Use a fixed physical scale or fit the correction on training data only. Benchmark features are also built before year masking, allowing next-day weather from 2023 into late 2022 and prior-year context into validation. Create separate station/year slices first. The historical blend optimizers also use other stations' labels from the same validation year. For a strict new-year estimate, choose weights only within inner training years. [Roberts et al.](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file) explain why blocking should match the prediction setting.
5. **External-source eligibility is unresolved.** All 188 BASE/HOR files have a `DHUMEC` header. The [loader](team_model/meteofrance_pretrain.py#L443) uses a weather-only whitelist. I examined headers only, so I cannot establish whether the field is populated. The rules exclude sources containing wetness measurements. Omit BASE/HOR pending organizer clarification or use a weather-only source. Passing no external folder still invokes internal pretraining by default. To disable it explicitly use `use_meteofrance_pretrain=False`. The current kit with both external flags off still differs from historical v1.

## What blocks one hour

Using v2, errors above six hours occur on **12.2% of days and account for 47.4% of total absolute error**. About 82% of total error comes from labels strictly between 0 and 24. Perfect correction of both endpoint classes alone would still leave about 2.06 hours pooled. In 2025, the MAEs for Cestas, Creysse and Orléans were 5.81, 5.72 and 4.93 hours. Across both years 115 labeled days have over 5 mm of rain and zero wetness. They deserve review but contribute just 2.1% of v2 absolute error. Such patterns can reflect measurement conditions or sensor faults. They do not prove malicious edits. Keep every labeled validation row.

Two deliberately impossible diagnostics use the validation labels only for analysis.

* A perfect daily selector of any point between the minimum and maximum of the 33 archived base predictions still incurs **1.0374 pooled MAE**. This is the distance from each label to that interval. Restricting to the 23 columns used across the three reconstructed blends gives 1.2493. This bound applies only to convex mixtures of those columns, before snapping or other corrections. It is not a physical limit on new models or a bound on Kaggle.
* Subtracting the actual median signed error separately for every v2 station-year and clipping gives 2.3938 pooled MAE. Even foreknowledge of these station offsets leaves substantial day-to-day uncertainty.

In 20,000 illustrative draws of one development station per climate, keeping each station's years together, the central 95% of v2 minus v1 MAE differences ranged from −0.058 to +0.010 hours. These are simulated panels, not confidence limits for Kaggle. A change of a few thousandths on seven public stations cannot establish a causal ranking.

## What the literature suggests

| Evidence | Implication for this project |
|---|---|
| [INRAE network](https://agroclim.inrae.fr/services-et-outils/reseau-agroclimatique) places wetness measurement at 50 cm. [INRA MEDHI](https://studio.m-anage.com/agu/fm14/webprogram/Paper7832.html) used humidity, rain and prior simulated wetness for a vertical 50 cm installation. | Model the sensor response and carryover. The older Toulouse comparison spans five months. I could not confirm a network-wide hardware replacement in 2018. Treat the observed era change as empirical. |
| [Washington SMLW-DPD study, 2025](https://www.sciencedirect.com/science/article/pii/S016819232500019X) reports 0.34 h daily MAE with an energy and water balance plus a dew-point constraint at ten stations. | The strongest sub-hour lead. The accessible abstract does not establish simultaneous transfer to unseen French sites and years. Test dew onset, intercepted rain and drying separately with all parameters learned inside folds. |
| [European study, 2026](https://www.sciencedirect.com/science/article/pii/S2772375525009542) trained at five Norwegian sites and evaluated at 17 European locations. LSTM and decision trees performed well on wet/dry classification. | Useful evidence for transfer. Hourly classification accuracy alone cannot establish daily MAE. Compare with the existing BiGRU under a common daily loss. |
| [Costa Rican coffee study](https://www.mdpi.com/2313-7673/6/2/29) reports roughly 60 minutes with random splits, rising past 120 minutes for withheld 15-minute regions. [Brazilian preprint, methods p. 3](https://assets-eu.researchsquare.com/files/rs-4485959/v1/e93380a6-e4d0-4ffe-bbfc-8f426498cd7b.pdf?c=1744164112#page=3) reports 19.8 minutes against an RH-derived proxy. | Neither demonstrates sub-hour prediction of unseen INRAE sensors. On the local labeled rows with `u9` available, that humidity proxy itself has 3.6052 h MAE. |
| [Multi-step random forest study](https://www.sciencedirect.com/science/article/pii/S0168169924005222) saw 0.7 h training and 1.8 h validation MAE, rising to 2.0 h with ERA5. [Kim et al.](https://www.esalq.usp.br/departamentos/leb/agmfacil/artigos/artigos_sentelhas_2010/2010-A%26FMeteor_140%287-8%29_871-880_LWD-Portability.pdf) report 2.5 h for a calibrated fuzzy model in a portability study. | Training scores and extra reanalysis data are weak evidence of cross-site gains. Prioritize direct local observations and transfer checks. |
| [Sentelhas et al.](https://www.esalq.usp.br/departamentos/leb/agmfacil/artigos/artigos_sentelhas_2008/2008-A%26FMeteor_148%282-4%29_392-400_LWD-RH.pdf) found 1.23–1.89 h with site-specific humidity thresholds. | Site-specific calibration is a powerful advantage that the competition withholds. Estimate transferable thresholds from training weather regimes only. |

## Recommended experiment order

1. Freeze a pure-INRAE baseline with explicit 48-hour windows and a fixed climate exponent. Partition before feature construction, remove prediction-time humidity calibration, and retain every scored day. Keep the archived v1 file as a reference. Do not select by public-score feedback.
2. Compare the film recovery patch on and off under identical folds, seeds and features in a model that actually consumes `pm_film`. Log pooled, balanced, each year, each station, and errors above six hours. Evaluate climate exponents 1 and 0.25 separately with everything else fixed.
3. Test an SMLW-inspired hybrid. Fit the existing i5 ODE inside each fold, distinguish dew-only, rain and frost conditions, and predict a daily median residual from the hourly water trajectory, onset and drying times. Compare against identical networks with and without the residual. Keep the hourly wet fraction as auxiliary supervision. Audit extreme residuals and missing sensor runs using only training folds. An improvement needs to survive both validation years and multiple stations before adoption.

## Reproduce locally

Run from the repository root with the archived artifacts present. The audit reads the local data, the optional benchmark writes only its own OOF files, and the film check patches a temporary copy.

```bash
.venv/bin/python benchmark_hourly_audit.py
.venv/bin/python benchmark_hourly_audit.py --memory
.venv/bin/python audit_results.py
.venv/bin/python check_film.py
```

The current kit also passed the organizer's sample run without external files, producing all 2,190 predictions in about 40 seconds. This review used CPU because CUDA was unavailable. The historical full GPU pipelines were not retrained. No production model, existing experiment, or submission file was edited.
