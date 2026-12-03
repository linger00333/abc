# Self-collected three-seed test results

Completed on **2026-12-03**, Asia/Shanghai. These records extend the original seed307 comparison with seeds 1101 and 2202 for both methods. All runs use the same `data1_half_bump_v1_20261023` split: **2,552 training, 1,205 validation and 988 test frames** from `my_data` (mydata1). They are separate from RSRD and from the older 3,506 / 923 / 1,139 self-collected version.

## Test results

Every score below is computed on the complete, identical **988-frame test set**. Each frame has equal weight. MAE and per-frame RMSE are in cm. GT0.5 is the percentage of valid cells with absolute error strictly greater than 0.5 cm. Lower is better for all three metrics.

| Method | Seed | Test MAE | Mean per-frame RMSE | GT0.5 (%) |
|---|---:|---:|---:|---:|
| RoadBEV + Aug | 307 | 2.249839 | 2.850938 | 69.986209 |
| RoadBEV + Aug | 1101 | 2.193364 | 2.799481 | 66.059765 |
| RoadBEV + Aug | 2202 | 2.289805 | 2.912544 | 68.476971 |
| EF-Elev, with AFS | 307 | 1.984278 | 2.572905 | 63.880044 |
| EF-Elev, with AFS | 1101 | 2.101838 | 2.728297 | 66.847239 |
| EF-Elev, with AFS | 2202 | 1.983639 | 2.599682 | 63.284168 |

| Method | Test MAE, mean +/- SD | Mean per-frame RMSE, mean +/- SD | GT0.5 (%), mean +/- SD |
|---|---:|---:|---:|
| RoadBEV + Aug | 2.244336 +/- 0.048455 | 2.854321 +/- 0.056607 | 68.174315 +/- 1.980642 |
| EF-Elev, with AFS | 2.023251 +/- 0.068058 | 2.633628 +/- 0.083072 | 64.670483 +/- 1.908524 |

SD is the sample standard deviation across the three training seeds (`ddof=1`), after averaging frames within each seed. EF-Elev's mean test MAE is **9.85% lower**, computed as `100 * (1 - 2.0232513656233917 / 2.2443361880556854)`. This is a descriptive method comparison, not a significance claim or an independent-route confidence interval.

## Validation selection and test evaluation

Each run completed all 30 epochs. The checkpoint with the lowest full-validation frame-mean MAE was selected, using the earliest epoch on a tie. Checkpoints were frozen before test evaluation. Test performance was not used to choose an epoch or remove a seed.

| Method | Seed | Selected epoch | Validation MAE (cm) | Test MAE (cm) |
|---|---:|---:|---:|---:|
| RoadBEV + Aug | 307 | 20 | 1.455690 | 2.249839 |
| RoadBEV + Aug | 1101 | 25 | 1.430268 | 2.193364 |
| RoadBEV + Aug | 2202 | 27 | 1.449400 | 2.289805 |
| EF-Elev, with AFS | 307 | 11 | 1.415745 | 1.984278 |
| EF-Elev, with AFS | 1101 | 6 | 1.443767 | 2.101838 |
| EF-Elev, with AFS | 2202 | 12 | 1.414788 | 1.983639 |

The validation errors near 1.4 cm must not be compared with another method's test errors near 2 cm. Likewise, RSRD clean test scores of 0.962 cm for RoadBEV + Aug and 1.184 cm for EF-Elev refer to a different dataset and target convention; those results remain unchanged.

## Published aggregate records

- [Machine-readable results](../evidence/references/selfcollected_v2_multiseed.json): full-precision aggregate test metrics and validation-selected epochs for all six runs. `S_free` is EF-Elev with AFS; `baseline_aug` is RoadBEV + Aug.
- [Per-seed CSV](../results/selfcollected_v2_multiseed.csv): test metrics, selected epochs and validation MAE in separate columns.
- [Three-seed CSV](../results/selfcollected_v2_multiseed_summary.csv): means and sample standard deviations across the three runs per method.

These aggregate records were checked against the completed A100 source reports. Local and server-side audits checked the same frozen 988 test IDs for all six runs, disjoint split IDs, unchanged 4,745 GT files, original seed307 weights and training source files. The new runs have distinct task initializations without loading trained task checkpoints.

This public update includes aggregate results only. Additional per-frame records, sample IDs, source hashes, images, GT pickles, model weights and prediction arrays remain local. Consequently, the added aggregate tables cannot be reconstructed from newly published per-frame evidence; the existing offline commands retain their original RSRD and seed307 scope. The original seed307 subset figure and 42/120/139 motion-group table remain seed307-only.

## Comparison scope

This is a method-level comparison. RoadBEV + Aug uses stereo RGB and explicit projection, batch 4, its native augmentation and AMP with adaptive FP32 recovery. EF-Elev uses monocular RGB with AFS, batch 3 and FP32. Both retain their original augmentation, optimizer and loss recipes. The result does not isolate the causal contribution of AFS.

The targets are plane-relative residual elevations, not gravity-referenced RSRD elevations. One test acquisition session and unconfirmed route independence still limit generalization claims. Three training seeds measure training variability; they do not establish independent acquisitions or remove prior test feedback during method development.
