# exonet: `real_validation` against `baseline`

Every difference is **candidate − reference**, taken split by split. Wins, ties and losses are from the candidate's side, in the direction noted for each metric. Generated from saved results; nothing was retrained.

## Verification

- Dataset fingerprint (sha256 of the dataset file), identical for both variants: `d6c03ab7e6ae8760c7ad2547042b3a2d9a705ac2d4b3704a8eff9c19c75a62c2`
- Splits paired: 50 (seeds 0-49)
- Splits excluded: none
- Checked on every paired split: split seeds unique in each sweep; planet identifiers (source-row index and name) present and unique; identical held-out planet sets; identical true labels for each planet; rows, labels, identifiers and confusion matrices consistent. Rows were aligned by source-row index, never by position.
- Held-out populations: see `pairing.csv` (per split: number of planets and a hash of the held-out identities).

Classes: 0 = Non-habitable (metric suffix `nonhab`); 1 = Conservative candidate (metric suffix `meso`); 2 = Optimistic candidate (metric suffix `psychro`). The suffixes `meso` and `psychro` are legacy column names for the conservative and optimistic candidates.

## Test metrics

| metric | n_paired | reference_mean | reference_std | candidate_mean | candidate_std | mean_difference | std_difference | candidate_wins | ties | candidate_losses |
|---|---|---|---|---|---|---|---|---|---|---|
| MCC | 50 | 0.5550 | 0.0545 | 0.5563 | 0.0696 | 0.0014 | 0.0723 | 22 | 0 | 28 |
| Macro F1 | 50 | 0.6696 | 0.0476 | 0.6784 | 0.0548 | 0.0088 | 0.0557 | 29 | 0 | 21 |
| Minority macro F1 | 50 | 0.5098 | 0.0705 | 0.5224 | 0.0813 | 0.0127 | 0.0823 | 29 | 0 | 21 |
| Balanced accuracy | 50 | 0.8840 | 0.0560 | 0.8649 | 0.0687 | -0.0191 | 0.0641 | 20 | 0 | 30 |
| Precision - Non-Habitable | 50 | 0.9993 | 0.0008 | 0.9986 | 0.0013 | -0.0007 | 0.0009 | 9 | 11 | 30 |
| Precision - Conservative | 50 | 0.4940 | 0.1225 | 0.5214 | 0.1208 | 0.0273 | 0.1353 | 31 | 2 | 17 |
| Precision - Optimistic | 50 | 0.2675 | 0.0750 | 0.2792 | 0.0790 | 0.0118 | 0.0829 | 25 | 1 | 24 |
| Recall - Non-Habitable | 50 | 0.9795 | 0.0066 | 0.9823 | 0.0054 | 0.0027 | 0.0074 | 30 | 2 | 18 |
| Recall - Conservative | 50 | 0.9200 | 0.1129 | 0.9100 | 0.1177 | -0.0100 | 0.1033 | 6 | 34 | 10 |
| Recall - Optimistic | 50 | 0.7525 | 0.1439 | 0.7025 | 0.1888 | -0.0500 | 0.1637 | 12 | 16 | 22 |
| F1 - Non-Habitable | 50 | 0.9893 | 0.0032 | 0.9904 | 0.0027 | 0.0011 | 0.0038 | 30 | 1 | 19 |
| F1 - Conservative | 50 | 0.6295 | 0.0946 | 0.6507 | 0.0992 | 0.0212 | 0.1037 | 28 | 1 | 21 |
| F1 - Optimistic | 50 | 0.3900 | 0.0928 | 0.3942 | 0.1029 | 0.0042 | 0.1038 | 22 | 1 | 27 |

## Habitable-candidate errors

| metric | higher_is_better | n_paired | reference_mean | reference_std | candidate_mean | candidate_std | mean_difference | std_difference | candidate_wins | ties | candidate_losses | reference_total | candidate_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False habitable predictions (non-habitable called conservative or optimistic), count per split | False | 50 | 22.5400 | 7.2709 | 19.5200 | 5.9633 | -3.0200 | 8.1778 | 30 | 2 | 18 | 1127.0000 | 976.0000 |
| False habitable rate (share of non-habitable planets) | False | 50 | 0.0205 | 0.0066 | 0.0177 | 0.0054 | -0.0027 | 0.0074 | 30 | 2 | 18 |  |  |
| Habitable-candidate recall (conservative + optimistic called habitable) | True | 50 | 0.9457 | 0.0605 | 0.8914 | 0.0981 | -0.0543 | 0.0730 | 3 | 21 | 26 |  |  |
| Habitable-candidate precision (habitable predictions that are conservative or optimistic) | True | 50 | 0.3831 | 0.0677 | 0.4004 | 0.0661 | 0.0173 | 0.0829 | 26 | 1 | 23 |  |  |

For the first two rows lower is better, so a candidate 'win' is a smaller value.

## Checkpoint selection and validation behaviour

Each variant is summarised on its own validation population. Compare the selected epochs; do not compare validation MCC between variants.

| variant | quantity | mean | std | min | median | max |
|---|---|---|---|---|---|---|
| baseline | Best validation MCC | 0.9449 | 0.0306 | 0.8589 | 0.9471 | 0.9892 |
| baseline | Test MCC | 0.5550 | 0.0545 | 0.4401 | 0.5602 | 0.6670 |
| baseline | Validation - test MCC | 0.3899 | 0.0607 | 0.2307 | 0.3865 | 0.5163 |
| baseline | Selected (checkpoint) epoch | 60.9600 | 12.0322 | 36.0000 | 62.0000 | 88.0000 |
| baseline | Last epoch trained | 85.9600 | 12.0322 | 61.0000 | 87.0000 | 113.0000 |
| real_validation | Best validation MCC | 0.5750 | 0.0700 | 0.4403 | 0.5701 | 0.7388 |
| real_validation | Test MCC | 0.5563 | 0.0696 | 0.3982 | 0.5656 | 0.7184 |
| real_validation | Validation - test MCC | 0.0187 | 0.0819 | -0.1292 | 0.0091 | 0.2150 |
| real_validation | Selected (checkpoint) epoch | 44.3400 | 13.7241 | 21.0000 | 42.5000 | 92.0000 |
| real_validation | Last epoch trained | 69.3400 | 13.7241 | 46.0000 | 67.5000 | 117.0000 |

| variant | n | early_stopped | hit_max_epochs | val_mcc_eq_1 | nonfinite_history | spearman_val_test | mean_validation_n_class0 | mean_validation_n_class1 | mean_validation_n_class2 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 50 | 50 | 0 | 0 | 0 | -0.0025 | 60.0000 | 40.0000 | 39.9400 |
| real_validation | 50 | 50 | 0 | 0 | 0 | 0.2493 | 880.0000 | 5.0000 | 6.0000 |

Selected and final epoch, candidate − reference:

| quantity | n_paired | reference_mean | candidate_mean | mean_difference | std_difference |
|---|---|---|---|---|---|
| best_epoch | 50 | 60.9600 | 44.3400 | -16.6200 | 18.9875 |
| final_epoch | 50 | 85.9600 | 69.3400 | -16.6200 | 18.9875 |

## Caveats

- The splits are repeated holdouts of one dataset and are not independent. Means, standard deviations and win/tie/loss counts describe the 50 splits; no significance test is reported and none should be inferred.
- `real_validation` withholds 20% of the outer-training rows as real validation data, so it trains on fewer real planets (64% of the labeled data instead of 80%). It corrects the checkpoint-selection protocol; it is not an experiment that holds every training observation constant while changing one source of leakage.
- Validation MCC is not comparable between the variants. The baseline validates on a slice of resampled, partly synthetic, class-balanced data; `real_validation` validates on real, unresampled planets with the natural class mix. Do not rank the variants by validation MCC.
- A near-zero correlation between best validation MCC and test MCC across splits shows that differences in the selected validation score do not predict differences in test performance across those splits. It does not establish whether early stopping helps or hurts checkpoint selection within an individual training run.
