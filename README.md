# Exoplanet Habitability Classification Using Machine Learning

Classifies confirmed exoplanets as **non-habitable**, **conservative** or **optimistic** habitable candidates, using data merged from four astronomical catalogs. Twelve classical models and one custom neural network are each evaluated on the same 50 train/test splits.

**Main findings**

- **XGBoost and Random Forest are joint best** (MCC 0.654 ± 0.060 and 0.647 ± 0.054).
- Every model finds most habitable planets (83–97%). They differ in **false alarms**: even the best are right only about 47% of the time when they say "habitable".
- The custom network, **ExoNet**, reaches MCC 0.555 ± 0.055 untuned. That would place it 4th of 13. Choosing its checkpoint on real held-out planets instead (`real_validation`) leaves test MCC unchanged (0.556 ± 0.070).
- The habitability label is itself defined from planet size and habitable-zone position, so the models are largely **recovering the catalog's rule**, not finding independent evidence of habitability.

---

## Contents

- [Quick start](#quick-start)
- [The task](#the-task)
- [Data](#data)
- [Preprocessing](#preprocessing)
- [Models and evaluation](#models-and-evaluation)
- [Results](#results)
- [ExoNet](#exonet)
- [Limitations](#limitations)
- [Project structure and commands](#project-structure-and-commands)
- [References](#references)

---

## Quick start

Python 3.13. Versions are pinned in `requirements.txt`. On macOS, XGBoost also needs `brew install libomp`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

```bash
python main.py data all                       # build the dataset and its summaries
python main.py run all --sweep 50 --resume    # tune and evaluate every model (slow)
python main.py compare --sweep 50             # cross-model tables
```

Then open the notebooks in `notebooks/`. They only read `results/`; none of them trains anything. Each ends with an interpretation of its results.

| Notebook | Contents |
|---|---|
| [00_data_pipeline](notebooks/00_data_pipeline.ipynb) | Catalog merging, missing data, imputation, balancing |
| [models/01–13](notebooks/models) | One per model: configuration, tuning, diagnostics, sweep results |
| [20_model_comparison](notebooks/20_model_comparison.ipynb) | Leaderboard, per-class scores, significance, shared errors |

---

## The task

The target is `P_HABITABLE` from the [PHL Habitable Worlds Catalog](https://phl.upr.edu/hwc/data).

| Class | Planets | Radius (Earth radii, HWC) | Meaning |
|---|---|---|---|
| 0 Non-habitable | 5,499 | | In neither potentially habitable sample |
| 1 Conservative | 29 | 0.79–1.60 | Potentially habitable, more likely rocky |
| 2 Optimistic | 41 | 1.61–3.03 | Potentially habitable, larger |
| Unlabeled | 584 | | Confirmed by NASA, no label |

- Classes 1 and 2 differ by **size, not temperature**: their surface temperatures cover almost the same range (about 204–317 K and 199–325 K).
- Earlier versions of this project called them mesoplanet and psychroplanet. Saved metric columns still use those suffixes (`f1_meso` is class 1, `f1_psychro` is class 2).
- Basak et al. (2021) used a 2018 download of PHL's catalog with temperature-based classes of those names, so their results are not directly comparable with these.
- The models train and are scored on the 5,569 labeled planets. Predicting the 584 unlabeled ones is **not implemented yet**.

---

## Data

### Sources

| Source | Role | Records | Matched on |
|---|---|---|---|
| [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), `ps` table with `default_flag = 1` | Base table of confirmed planets | 6,153 × 355 columns | |
| [PHL Habitable Worlds Catalog](https://phl.upr.edu/hwc/data), `data/raw/hwc.csv` | Label and derived physics columns | 5,599 × 118 | Normalized planet name |
| [Gaia DR3](https://gea.esac.esa.int/archive/), `gaia_source` and `astrophysical_parameters` | Fills missing stellar parameters | 4,239 | Gaia DR3 source ID |
| [SIMBAD](https://simbad.cds.unistra.fr/simbad/) | Fills missing spectral types | 4,226 | Host star name |

NASA, Gaia and SIMBAD are queried over TAP and cached under `data/raw/`. The HWC file is downloaded by hand. The cached files behind the current results are dated 27 March 2026.

### Consolidation

`python main.py data consolidate` (`utils/data/consolidation.py`):

1. Load the NASA table.
2. Left-join the HWC label and derived properties.
3. Fill `st_teff`, `st_lum`, `st_mass`, `st_rad`, `st_logg`, `st_met` and `st_age` from Gaia where NASA has none.
4. Fill spectral types from SIMBAD.
5. Compute derived features where they are missing: surface gravity, density, escape velocity, equilibrium temperature, habitable-zone edges (Kopparapu et al. 2013), Earth Similarity Index and planet type.
6. Save `data/processed/consolidated_exoplanets.csv` (6,153 planets × 408 columns).

| Merge | Result |
|---|---|
| Labels from HWC | 5,569 planets (90.5%) |
| Gaia match | 5,074 planets (82.5%), 8,886 stellar values filled |
| SIMBAD match | 2,881 planets (46.8%), 2,168 spectral types filled |

The pipeline notebook's match-rate chart shows 94.8% for HWC. That figure also counts 261 unlabeled planets whose Earth Similarity Index was computed in step 5.

| Feature coverage (all 6,153 planets) | NASA only | After all steps |
|---|---|---|
| `st_teff` | 88.0% | 94.0% |
| `st_lum` | 23.9% | 87.0% |
| `st_mass` | 87.6% | 96.5% |
| `st_rad` | 86.9% | 93.4% |
| `st_logg` | 82.3% | 92.8% |
| `st_met` | 70.6% | 91.6% |
| `st_age` | 48.7% | 77.2% |
| `st_spectype` | 22.0% | 57.2% |
| `pl_eqt` | 27.7% | 59.3% |

Spectral type is not a model input, so SIMBAD does not affect any model result.

---

## Preprocessing

All of it is in `utils/data/preprocessing.py`.

### Features

| Domain | Features |
|---|---|
| Planetary | `pl_orbper`, `pl_orbsmax`, `pl_orbeccen`, `pl_bmasse`, `pl_rade`, `pl_eqt` |
| Stellar | `st_teff`, `st_rad`, `st_mass`, `st_lum`, `st_met`, `st_logg`, `st_age` |
| Derived | `P_GRAVITY`, `P_DENSITY`, `P_ESCAPE` |
| System | `sy_dist` |

- Direct habitability proxies (`P_ESI`, the habitable-zone flag) are excluded to avoid giving away the label.
- `pl_dens` (82.8% missing) and `pl_insol` (87.7% missing) are dropped, leaving these 17 features.

### Imputation

Across the 17 features only 12.7% of labeled rows are complete, and requiring complete rows would leave 3 habitable planets. Values are filled in tiers.

**Physics formulas** are applied to the whole frame. Each uses only values from the same row, so nothing leaks between rows.

| Feature (missing) | Filled by |
|---|---|
| `pl_orbeccen` (59.5%) | 0, a circular orbit |
| `pl_orbsmax` (40.2%) | Kepler's third law, $a = (P^2 M_\star)^{1/3}$ |
| `pl_orbper` (4.7%) | Kepler's third law, $P = \sqrt{a^3 / M_\star}$ |
| `st_lum` (12.1%) | Stefan–Boltzmann, $\log_{10}(R_\star^2 (T_\star / 5778)^4)$ |
| `pl_bmasse` (53.6%) | Mass–radius relation: $M = R^{2.06}$ if $R \leq 1.5$, else $2.7 R^{1.7}$ |
| `pl_rade` (24.7%) | Inverse relation: $R = M^{0.485}$ if $M \leq 2$, else $(M/2.7)^{0.588}$ |
| `pl_eqt` (43.1%) | $T_{eq} = T_\star \sqrt{R_\star / 2a}$, with $R_\star$ in AU |
| `P_GRAVITY`, `P_DENSITY`, `P_ESCAPE` (0.1%) | $M/R^2$, $M/R^3$, $\sqrt{M/R}$ |

Missing percentages are among the labeled planets. A formula fills a row only when its inputs exist.

**Statistical imputers** handle what remains. They are fitted on the training split only and then applied to the test split.

| Tier | Features | Method |
|---|---|---|
| 3 | Stellar temperature, radius, mass, gravity, luminosity | Iterative imputation with Bayesian ridge |
| 4 | Planetary and derived | Iterative imputation with random forest |
| 5a | `st_met` | Median by stellar temperature bin (M, K, G, F, A+) |
| 5b | `st_age` | Random forest regression |
| 6 | Anything left | 5-nearest-neighbour imputation |
| 7 | Anything left | Training median |

Much of what the models see is therefore estimated. For example, 29 of the 70 habitable planets have no NASA radius.

### Splitting and balancing

An 80/20 stratified split comes first. The training split is then rebalanced with random undersampling, SMOTE and Tomek-link removal.

| Seed 42 | Non-habitable | Conservative | Optimistic |
|---|---|---|---|
| Training, before | 4,399 | 23 | 33 |
| Training, after | 299 | 200 | 199 |
| Test (not resampled) | 1,100 | 6 | 8 |

Classifiers that accept class weights also receive balanced weights.

### Model-specific transforms

Each model declares its transforms in its file under `models/`. "Default" means standard scaling and standard SMOTE with no transforms.

---

## Models and evaluation

1. **Tune** on the seed-42 training split: grid search with 5-fold stratified cross-validation, scored on macro F1. Random Forest and Extra Trees first choose the number of trees from out-of-bag error, and XGBoost by early stopping.
2. **Sweep:** refit the tuned model on 50 train/test splits (seeds 0–49). Imputers, scaler and resampler are refitted inside every split.

| Model | Notebook | Tuned values | Preprocessing |
|---|---|---|---|
| Decision Tree | [01](notebooks/models/01_dtree.ipynb) | `criterion=entropy`, `max_depth=5`, `min_samples_leaf=1` | Default |
| Gaussian Naive Bayes | [02](notebooks/models/02_gnb.ipynb) | `var_smoothing=1e-12` | `log1p`, 14 features (derived ones dropped) |
| K-Nearest Neighbours | [03](notebooks/models/03_knn.ipynb) | `n_neighbors=3`, `weights=distance` | `log1p`, clip, robust scaling, Borderline-SMOTE, PCA |
| Linear Discriminant Analysis | [04](notebooks/models/04_lda.ipynb) | `solver=svd` | `log1p` (incl. `pl_eqt`), clip |
| Logistic Regression | [05](notebooks/models/05_logreg.ipynb) | `C=100`, `penalty=l2` | `log1p`, clip |
| Quadratic Discriminant Analysis | [06](notebooks/models/06_qda.ipynb) | `reg_param=0.001` | `log1p` (incl. `pl_eqt`), clip |
| Linear SVM | [07](notebooks/models/07_svm.ipynb) | `C=100` † | `log1p`, clip, robust scaling, Borderline-SMOTE |
| Extra Trees | [08](notebooks/models/08_extrees.ipynb) | `n_estimators=60`, `max_features=sqrt`, `min_samples_leaf=1` | `log1p` |
| Random Forest | [09](notebooks/models/09_rforest.ipynb) | `n_estimators=610`, `max_features=sqrt`, `min_samples_leaf=1` | `log1p` |
| XGBoost | [10](notebooks/models/10_xgb.ipynb) | `n_estimators=44`, `learning_rate=0.3`, `max_depth=5`, `min_child_weight=3` | `log1p` |
| Multi-layer Perceptron | [11](notebooks/models/11_mlp.ipynb) | `(100, 50, 25)`, `relu`, `alpha=1e-4` | `log1p`, clip |
| RBF SVM | [12](notebooks/models/12_rbfsvm.ipynb) | `C=10`, `gamma=0.1` | `log1p`, clip, robust scaling, Borderline-SMOTE |
| ExoNet | [13](notebooks/models/13_exonet.ipynb) | Fixed, not searched | Default |

† Taken from the original notebooks rather than searched again.

### Metrics

- **MCC** (Matthews correlation coefficient) is the primary metric. It lies in [−1, 1] and stays informative when 98.7% of a test set is one class.
- Also recorded for every seed: macro F1, minority F1 (the two habitable classes only), balanced accuracy, accuracy, per-class precision, recall and F1, and the confusion matrix.

### Why 50 splits

Each test set has only 6 conservative and 8 optimistic planets, so one planet can move a score a long way. The Decision Tree scores macro F1 0.878 on seed 42, which is the best of its 50 splits; its mean is 0.723 ± 0.065. A single split would have ranked it above every ensemble.

---

## Results

Mean ± standard deviation over 50 splits, sorted by MCC.

| Rank | Model | MCC | F1 macro | Minority F1 | Balanced acc. | Accuracy |
|---|---|---|---|---|---|---|
| 1 | XGBoost | **0.654 ± 0.060** | **0.751 ± 0.051** | **0.630 ± 0.076** | **0.928 ± 0.055** | **0.985 ± 0.004** |
| 2 | Random Forest | 0.647 ± 0.054 | 0.740 ± 0.047 | 0.613 ± 0.070 | 0.925 ± 0.053 | 0.985 ± 0.003 |
| 3 | Decision Tree | 0.614 ± 0.081 | 0.723 ± 0.065 | 0.589 ± 0.096 | 0.917 ± 0.070 | 0.982 ± 0.007 |
| (4) | *ExoNet* ‡ | *0.555 ± 0.055* | *0.670 ± 0.048* | *0.510 ± 0.071* | *0.884 ± 0.056* | *0.978 ± 0.006* |
| 4 | Extra Trees | 0.543 ± 0.055 | 0.650 ± 0.054 | 0.480 ± 0.081 | 0.875 ± 0.063 | 0.977 ± 0.005 |
| 5 | Linear SVM | 0.475 ± 0.063 | 0.601 ± 0.052 | 0.410 ± 0.076 | 0.872 ± 0.074 | 0.967 ± 0.008 |
| 6 | Gaussian NB | 0.445 ± 0.040 | 0.569 ± 0.040 | 0.363 ± 0.059 | 0.858 ± 0.066 | 0.962 ± 0.006 |
| 7 | RBF SVM | 0.415 ± 0.053 | 0.582 ± 0.050 | 0.382 ± 0.073 | 0.815 ± 0.074 | 0.964 ± 0.006 |
| 8 | QDA | 0.406 ± 0.055 | 0.583 ± 0.047 | 0.386 ± 0.069 | 0.830 ± 0.073 | 0.957 ± 0.007 |
| 9 | Logistic Regression | 0.391 ± 0.039 | 0.518 ± 0.036 | 0.290 ± 0.053 | 0.874 ± 0.067 | 0.946 ± 0.008 |
| 10 | MLP | 0.371 ± 0.055 | 0.531 ± 0.051 | 0.311 ± 0.074 | 0.849 ± 0.071 | 0.943 ± 0.014 |
| 11 | KNN | 0.286 ± 0.028 | 0.454 ± 0.025 | 0.204 ± 0.036 | 0.799 ± 0.067 | 0.913 ± 0.014 |
| 12 | LDA | 0.252 ± 0.029 | 0.419 ± 0.023 | 0.161 ± 0.033 | 0.798 ± 0.082 | 0.879 ± 0.015 |

‡ ExoNet was run on the same splits but is not part of the saved cross-model tables, ranks or tests. The ranks above are for the 12 classical models.

Predicting "non-habitable" for every planet would score an accuracy of 0.987, higher than any model here, so accuracy should be ignored.

<img src="results/figures/comparison/crossmodel_mcc_box.png" alt="Box plot of MCC over 50 splits for the 12 classical models, with XGBoost and Random Forest highest and KNN and LDA lowest" width="700">

### Per class

| Model | Non-habitable F1 | Conservative F1 | Optimistic F1 | Habitable cases caught | Habitable predictions that are right | Flagged per split |
|---|---|---|---|---|---|---|
| XGBoost | 0.993 | 0.730 | 0.531 | 96% | 47% | 28 |
| Random Forest | 0.993 | 0.691 | 0.536 | 96% | 47% | 29 |
| Decision Tree | 0.991 | 0.684 | 0.494 | 95% | 42% | 32 |
| *ExoNet* | *0.989* | *0.630* | *0.390* | *95%* | *37%* | *36* |
| Extra Trees | 0.989 | 0.541 | 0.419 | 94% | 36% | 37 |
| Linear SVM | 0.984 | 0.478 | 0.341 | 93% | 27% | 47 |
| Gaussian NB | 0.981 | 0.446 | 0.281 | 96% | 25% | 53 |
| RBF SVM | 0.982 | 0.512 | 0.252 | 83% | 24% | 48 |
| QDA | 0.979 | 0.533 | 0.239 | 90% | 22% | 57 |
| Logistic Regression | 0.973 | 0.326 | 0.254 | 97% | 19% | 72 |
| MLP | 0.971 | 0.416 | 0.205 | 92% | 18% | 73 |
| KNN | 0.955 | 0.268 | 0.140 | 90% | 12% | 106 |
| LDA | 0.936 | 0.217 | 0.105 | 96% | 9% | 145 |

"Caught" means a habitable planet predicted as either habitable class. Each test set has 14 habitable planets among 1,114.

### What the results show

- **XGBoost and Random Forest cannot be separated.** The mean MCC gap is 0.007, and Random Forest scores higher on 26 splits, lower on 21 and equal on 3.
- **False alarms decide the ranking.** Logistic Regression catches the most habitable planets but is right only 19% of the time it says "habitable".
- **Optimistic is the harder habitable class** for every model.
- **Trees do best.** The label is defined by limits on size and habitable-zone position, and trees can place thresholds directly on those features. This is the likely reason, not a tested one.
- **Equilibrium temperature and size carry the signal** in the Decision Tree, Random Forest and XGBoost. Stellar age, metallicity and eccentricity add little.
- **False alarms tend to be outside the habitable zone.** All 70 labeled habitable planets lie in PHL's optimistic zone, but only about 8% of the false alarms of XGBoost and Random Forest do. The zone edges are not model inputs.

### Shared errors

Each model's row-normalized confusion matrix, averaged over splits and then over the 12 classical models:

| True → predicted | Mean rate | Std across models |
|---|---|---|
| Conservative → optimistic | 14.3% | 5.1% |
| Optimistic → conservative | 9.9% | 4.4% |
| Optimistic → non-habitable | 9.8% | 4.9% |
| Non-habitable → optimistic | 3.3% | 2.3% |
| Conservative → non-habitable | 3.2% | 3.1% |
| Non-habitable → conservative | 1.1% | 0.8% |

The highest rate is between the habitable classes. The largest number of errors is non-habitable planets called optimistic, about 36 per split, because that class is so large.

### Significance

Wilcoxon signed-rank tests on per-split MCC with Holm correction: 62 of 66 pairs differ at adjusted p < 0.05, and 59 at p < 0.01. The four that do not are XGBoost vs Random Forest, RBF SVM vs QDA, QDA vs Logistic Regression, and Logistic Regression vs MLP. The splits reuse the same planets and are not independent, so treat these p-values as descriptive.

### Cross-validation against test scores

Cross-validation runs on the balanced training set, while the test set keeps the real class mix. Every classical model scores far higher in cross-validation (macro F1 0.82–0.99) than on test (0.42–0.75). Cross-validation here is only useful for choosing settings, not for estimating performance.

---

## ExoNet

A small PyTorch network built for this three-class problem (`models/exonet.py`).

- **Per-feature embedding:** each of the 17 features gets its own learned 1 → 8 projection, as in FT-Transformer.
- **Cross-feature attention:** one pre-norm transformer block over the 17 feature tokens.
- **Hierarchical head:** one output for "habitable or not" and one for "conservative or optimistic".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/figures/nn_pipeline_dark.svg">
  <img alt="ExoNet pipeline: data split, per-feature embedding, cross-feature attention, mean-pool plus raw-feature skip, habitability and subtype heads combined into three class probabilities, and the training loop with hierarchical loss, AdamW, validation MCC and early stopping" src="report/figures/nn_pipeline_light.svg">
</picture>

*The diagram is generated by `python report/make_nn_pipeline.py`. Edit the layout there rather than the SVGs.*

The three probabilities are

$$P(\text{non-hab}) = 1 - \sigma(z_{\text{hab}}), \quad P(\text{cons}) = \sigma(z_{\text{hab}}) \cdot \text{softmax}(z_{\text{sub}})_0, \quad P(\text{opt}) = \sigma(z_{\text{hab}}) \cdot \text{softmax}(z_{\text{sub}})_1$$

and the loss is a class-weighted negative log-likelihood plus a term for the habitable output:

$$\mathcal{L} = \text{NLL}(\log P, y, w) + \alpha \cdot \text{BCE}(z_{\text{hab}}, \mathbb{1}[y > 0])$$

| Setting | Value |
|---|---|
| Size | 1,348 parameters; embedding 8, 2 attention heads, feed-forward 16, head 16, dropout 0.3 |
| Training | AdamW (lr 3e-4, weight decay 1e-4), batch 32, α = 0.5 |
| Stopping | Up to 300 epochs, patience 25 on validation MCC, learning rate halved on plateaus |
| Validation (baseline) | Stratified 20% of the **balanced** (post-SMOTE) training set |

### Baseline results

These are for the original configuration, with no tuning.

- Test MCC **0.555 ± 0.055**: behind XGBoost (wins 6 of 50 splits), Random Forest (6) and the Decision Tree (11), level with Extra Trees (27), and ahead of the Linear SVM (41) and the MLP (50).
- **Highest conservative recall** of all 13 models (0.92), with no conservative planet ever called non-habitable.
- The two habitable classes are confused in 12% of habitable cases, about twice XGBoost's rate. The hierarchical head has not been shown to help.
- **Validation MCC averages 0.945, and across the 50 splits it has approximately zero correlation with test MCC** (Spearman about 0.00). This shows that differences in the selected validation score do not predict differences in test performance across those splits. It does not establish whether early stopping helps or hurts checkpoint selection within an individual training run, and it is not evidence of memorisation.
- Separately, the baseline's validation set is compromised by construction: the imputers and scaler were fitted on every outer-training row, the rows were then resampled, and the validation slice was carved from the resampled data. It contains synthetic rows, a class mix unlike the test set, and rows that influenced the preprocessing. The absolute validation MCC is therefore not a usable estimate of test performance.

### Variant: `real_validation`

Class 0 is non-habitable, class 1 the conservative candidate and class 2 the optimistic candidate. (The legacy metric suffixes `meso` and `psychro` in saved columns, such as `f1_meso`, mean classes 1 and 2.)

The question: does choosing the checkpoint on real held-out validation planets improve ExoNet relative to the preserved baseline? The variant (`models/exonet_realval.py`, `utils/data/nested_split.py`) changes the selection protocol and nothing else. For each outer split seed:

1. Row-wise physics fills are applied, as in the baseline.
2. The outer stratified 80/20 train/test split is reproduced exactly (`random_state` = seed).
3. The real outer-training rows are split 80/20, stratified, with the same seed, into inner training and **validation**.
4. The statistical imputers and the scaler are fitted on **inner training only** and applied to validation and test.
5. Undersampling, SMOTE and Tomek links, with the baseline's targets, are applied to inner training only. Validation and test are never resampled.
6. Class weights come from the resampled inner-training labels, by the baseline's rule.
7. The scheduler, early stopping and checkpoint choice (first epoch with strictly greater validation MCC) use the real validation set. The selected checkpoint is scored on the unchanged outer test set. There is no refit on training plus validation.

Initialization and DataLoader seeds stay 42 with an explicit generator, as in `baseline`; the notebook's random stream is a different variant and cannot be combined with this one.

Because validation rows are now genuinely withheld, the network trains on fewer real planets (64% of the labeled data, not 80%). This is a correction to the selection protocol, not an experiment that isolates one source of leakage while holding every training observation constant. The real validation set is also tiny for the minority classes (about 5 conservative and 7 optimistic planets), so validation MCC is noisy. Validation MCC is not comparable between the two variants and must not be used to rank them.

Results are in `results/models/exonet/real_validation/`; the baseline is untouched. Per seed it writes the usual `metrics.json`, `predictions.csv.gz`, `history.csv`, plus `split_identities.csv.gz` (every planet's role: inner training, validation or outer test) and `split_audit.json` (fit scope, class counts at each stage, identity hashes, checks passed). In `metrics.json`, `train_before_balancing` and `train_after_balancing` describe the inner-training population that was fitted on; `outer_train` holds the counts before the validation split.

```bash
python main.py run exonet --variant real_validation --seed 42            # one split
python main.py run exonet --variant real_validation --sweep 50           # 50 splits
python main.py run exonet --variant real_validation --sweep 50 --resume  # continue or re-aggregate
python main.py status exonet                                             # progress of every variant
```

Compare it with the baseline from the saved results (nothing is retrained):

```bash
python main.py compare-variants exonet --sweep 50
```

This writes `results/comparison/variants/exonet/real_validation_vs_baseline/n50/` (`report.md` first). It refuses to compare unless both sweeps carry the same dataset fingerprint and every paired split holds out the same planets with the same labels; add `--allow-partial` to compare only the seeds both have finished, with the excluded seeds listed.

### `real_validation` results

All 50 splits (seeds 0–49) were run and paired with the baseline. Differences are `real_validation` minus `baseline`, split by split. The splits are not independent, so these are descriptive.

| Metric | Baseline | `real_validation` | Mean difference | Wins / losses |
|---|---|---|---|---|
| MCC | 0.555 ± 0.055 | 0.556 ± 0.070 | +0.001 | 22 / 28 |
| Macro F1 | 0.670 ± 0.048 | 0.678 ± 0.055 | +0.009 | 29 / 21 |
| Balanced accuracy | 0.884 ± 0.056 | 0.865 ± 0.069 | −0.019 | 20 / 30 |
| False habitable predictions per split | 22.5 ± 7.3 | 19.5 ± 6.0 | −3.0 | 30 / 18 |
| Habitable-candidate recall | 0.946 ± 0.061 | 0.891 ± 0.098 | −0.054 | 3 / 26 |
| Habitable-candidate precision | 0.383 ± 0.068 | 0.400 ± 0.066 | +0.017 | 26 / 23 |

- **No overall change in test performance.** Mean MCC differs by 0.001, and `real_validation` wins fewer splits than it loses.
- **It trades recall for fewer false alarms.** It makes about 3 fewer false habitable predictions per split but catches fewer habitable planets. Optimistic recall falls most, from 0.753 to 0.703.
- **Checkpoint selection behaves differently.** The checkpoint is chosen about 17 epochs earlier (epoch 44 against 61). Best validation MCC is 0.575 against 0.945 and lies close to test MCC (gap 0.019 against 0.390). Across splits, its Spearman correlation with test MCC is 0.25, against about 0.00 for the baseline.
- **Read the validation scores with care.** They are not comparable between variants. The real validation set holds only about 5 conservative and 6 optimistic planets per split, so a correlation of 0.25 over 50 non-independent splits is weak evidence.
- **The comparison does not isolate the protocol.** The variant also trains on fewer real planets (64% of the labeled data, not 80%).

### Baseline run options

The baseline is run with:

```bash
python main.py run exonet --sweep 50
```

The split seed drives the data split and the validation carve. Initialization and batch order use a fixed seed (42). To follow the original notebook's random stream instead:

```bash
python main.py run exonet --seed 42 --rng-mode notebook
```

### Verified paired comparisons

`utils/analysis/paired.py` no longer trusts matching seeds and label arrays: two different test populations can have the same label sequence. Before reporting paired differences it checks the dataset fingerprint, unique seeds, unique planet identifiers (source-row index and name), equal held-out planet sets, equal labels per planet, and aligned rows (re-ordered by identity if stored in a different order). Missing or inconsistent metadata raises `PairingError`; nothing falls back to seed-and-label matching. Results saved before identifiers existed are refused rather than guessed. The statistics stay descriptive (mean and SD of differences, wins/ties/losses); no significance test is made, because repeated holdouts of one dataset are not independent.

### Next steps

Not yet tried: less aggressive undersampling, probability or threshold correction for the real class mix, log-scaling skewed features, and an ablation of the attention block and hierarchical head. Each needs its own variant.

---

## Limitations

- **The label is a rule.** `P_HABITABLE` is assigned from size and habitable-zone position. Neither these results nor a "habitable" prediction is evidence that a planet could support life.
- **Very few positives.** 70 habitable planets in all, 14 in each test set.
- **Splits are not independent.** All 50 reuse the same planets, so the ± values describe spread and are not confidence intervals.
- **Heavy imputation**, and much synthetic training data (over 80% of habitable training points).
- **Probabilities are not calibrated.** The models are trained on balanced classes.
- **Known leaks, kept for comparability with the original experiments:**
  - KNN, LDA, Logistic Regression, QDA, both SVMs and the MLP clip features at quantiles of the whole dataset, test rows included.
  - XGBoost and the ExoNet baseline take their early-stopping validation set from the post-SMOTE training data. The ExoNet `real_validation` variant corrects this for ExoNet only, and it did not change test performance on average.
- **Tuning used seed 42 only.** Hyperparameters were not re-tuned for each split.

---

## Project structure and commands

```
exoplanet_ML_classification/
├── main.py                  # command line
├── models/                  # one file per model, plus registry.py
├── utils/
│   ├── data/                # consolidation, preprocessing, transforms, planet identity checks
│   ├── engine/              # tuning, per-seed runner, sweeps, resume, comparison
│   ├── analysis/            # load saved results and build tables
│   ├── plots/               # figures drawn from saved results
│   ├── constants.py         # features and class constants
│   └── labels.py            # class names shown in figures and tables
├── notebooks/               # presentation only
├── data/
│   ├── raw/                 # catalog downloads
│   └── processed/           # consolidated_exoplanets.csv
├── results/                 # everything main.py and the notebooks write
├── tests/
└── report/                  # ExoNet diagram
```

| Command | Does |
|---|---|
| `python main.py data consolidate [--refresh]` | Merge the catalogs (`--refresh` downloads NASA, Gaia and SIMBAD again) |
| `python main.py data summarize [--seed S]` | Record imputation and balancing counts |
| `python main.py data all` | Both of the above |
| `python main.py list` / `status [model]` | Show what has been run |
| `python main.py tune <model\|all>` | Hyperparameter search on seed 42 |
| `python main.py run <model\|all>` | Tune if needed, write diagnostics, run seed 42 |
| `python main.py run <model\|all> --sweep {5,25,50}` | The same over seeds 0..N−1 |
| `python main.py diagnostics <model\|all>` | Rewrite model diagnostics |
| `python main.py compare --sweep N [--include-exonet]` | Cross-model tables; adding ExoNet rewrites the same files |
| `python main.py run exonet --variant real_validation [--seed S \| --sweep N]` | ExoNet with a real validation split taken before preprocessing and resampling |
| `python main.py compare-variants exonet --sweep N [--allow-partial]` | `real_validation` against `baseline`, from saved sweeps, with verified pairing |
| `python main.py parity <model\|all\|comparison>` | Check against the results from before the restructure (needs the local-only `results/legacy/`) |

Model keys: `dtree`, `gnb`, `knn`, `lda`, `logreg`, `qda`, `svm`, `extrees`, `rforest`, `xgb`, `mlp`, `rbfsvm`, `exonet`.

- `--resume` continues an interrupted sweep and never reruns a finished seed.
- `--retune` archives the old results and starts again.
- Random Forest, RBF SVM and ExoNet are the slow ones.
- If `run all` stalls when it reaches ExoNet on macOS, stop it and run `python main.py run exonet --sweep 50 --resume` on its own.

Outputs go under `results/`. Fitted models, checkpoints, logs and `results/legacy/` are not in the repository.

### Reproducibility

- Each result records its settings, dataset checksum, source-file hashes and package versions. Results are combined only when these match.
- All 12 classical models, re-run after the project was restructured, reproduced the earlier metrics on all 50 seeds (`results/models/<model>/baseline/parity.json`). The Linear SVM's probabilities are not bit-for-bit repeatable, so its probability tolerance was loosened to 0.001; its predictions and metrics match exactly.
- ExoNet's 50-split run is new and has no earlier result to compare with.

### Development

```bash
pip install -r requirements-dev.txt
pytest -q
```

To add a model, subclass `ModelSpec` in a new file under `models/`, register it in `models/registry.py` and copy one of the model notebooks.

---

## References

Alam, S., Ayub, M. S., Arora, S., & Khan, M. A. (2023). An investigation of the imputation techniques for missing values in ordinal data enhancing clustering and classification analysis validity. *Decision Analytics Journal*, 9, 100341. DOI: [10.1016/j.dajour.2023.100341](https://doi.org/10.1016/j.dajour.2023.100341)

Basak, S., Mathur, A., Theophilus, A. J., Deshpande, G., & Murthy, J. (2021). Habitability classification of exoplanets: a machine learning insight. *The European Physical Journal Special Topics*, 230, 2221–2251. DOI: [10.1140/epjs/s11734-021-00203-z](https://doi.org/10.1140/epjs/s11734-021-00203-z)

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357. DOI: [10.1613/jair.953](https://doi.org/10.1613/jair.953)

Chen, J., & Kipping, D. (2017). Probabilistic forecasting of the masses and radii of other worlds. *The Astrophysical Journal*, 834(1), 17. DOI: [10.3847/1538-4357/834/1/17](https://doi.org/10.3847/1538-4357/834/1/17)

Cockell, C. S., Bush, T., Bryce, C., Direito, S., Fox-Powell, M., Harrison, J. P., ... & Zorzano, M. P. (2016). Habitability: A Review. *Astrobiology*, 16(1), 89–117. DOI: [10.1089/ast.2015.1295](https://doi.org/10.1089/ast.2015.1295)

Gaia Collaboration, Vallenari, A., Brown, A. G. A., Prusti, T., et al. (2023). Gaia Data Release 3: Summary of the content and survey properties. *Astronomy & Astrophysics*, 674, A1. DOI: [10.1051/0004-6361/202243940](https://doi.org/10.1051/0004-6361/202243940)

Gaidos, E., Deschenes, B., Dundon, L., Fagan, K., McNaughton, C., Menviel-Hessler, L., Moskovitz, N., & Workman, M. (2005). Beyond the Principle of Plentitude: A Review of Terrestrial Planet Habitability. *Astrobiology*, 5(2), 100–126. DOI: [10.1089/ast.2005.5.100](https://doi.org/10.1089/ast.2005.5.100)

Kopparapu, R. K., Ramirez, R., Kasting, J. F., Eymet, V., Robinson, T. D., Mahadevan, S., ... & Deshpande, R. (2013). Habitable zones around main-sequence stars: new estimates. *The Astrophysical Journal*, 765(2), 131. DOI: [10.1088/0004-637X/765/2/131](https://doi.org/10.1088/0004-637X/765/2/131)

Lammer, H., Bredehoft, J. H., Coustenis, A., Khodachenko, M. L., Kaltenegger, L., Grasset, O., ... & Rauer, H. (2009). What makes a planet habitable? *Astronomy and Astrophysics Review*, 17, 181–249. DOI: [10.1007/s00159-009-0019-z](https://doi.org/10.1007/s00159-009-0019-z)

Mendez, A. (2018). PHL's Exoplanet Catalog. Planetary Habitability Laboratory, University of Puerto Rico at Arecibo. http://phl.upr.edu/projects/habitable-exoplanets-catalog

NASA Exoplanet Archive. Planetary Systems Table. NASA Exoplanet Science Institute, California Institute of Technology. https://exoplanetarchive.ipac.caltech.edu/

Wenger, M., Ochsenbein, F., Egret, D., Dubois, P., Bonnarel, F., Borde, S., ... & Monier, R. (2000). The SIMBAD astronomical database. *Astronomy & Astrophysics Supplement Series*, 143(1), 9–22. DOI: [10.1051/aas:2000332](https://doi.org/10.1051/aas:2000332)
