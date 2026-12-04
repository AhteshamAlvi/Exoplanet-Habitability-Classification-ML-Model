# Exoplanet Habitability Classification Using Machine Learning

A machine learning project for classifying exoplanet habitability by consolidating data from four major astronomical catalogs into a single, feature-rich dataset. The pipeline merges the NASA Exoplanet Archive, the Habitable Exoplanets Catalog (HEC), ESA's Gaia DR3, and SIMBAD to maximize both the number of features and datapoints available for model training.

The classification task follows a semi-supervised approach: the model trains on the ~5,600 planets with known habitability labels from HEC, then predicts habitability for the ~600 unlabeled confirmed exoplanets from NASA. Planets are classified into three habitability classes: **non-habitable**, **mesoplanet** (Earth-like surface temperatures of 0--50 C), and **psychroplanet** (surface temperatures of -50--0 C).

---

### Requirements

```
pandas
numpy
requests
astroquery
scikit-learn
xgboost
imbalanced-learn
matplotlib
scipy
torch          # NN.ipynb only
```

---

## Project Structure

```
exoplanet_ML_classification/
├── NN.ipynb                              # Custom PyTorch network (ExoNet) — work in progress
├── cross_model_analysis.ipynb            # Leaderboard + significance tests across all 12 sweeps
├── README.md
├── basic_models/
│   ├── DTree.ipynb                       # Decision Tree
│   ├── GNB.ipynb                         # Gaussian Naïve Bayes
│   ├── KNN.ipynb                         # K-Nearest Neighbors
│   ├── LDA.ipynb                         # Linear Discriminant Analysis
│   ├── LogReg.ipynb                      # Logistic Regression
│   ├── QDA.ipynb                         # Quadratic Discriminant Analysis
│   └── SVM.ipynb                         # Support Vector Machine (linear kernel)
├── advanced_models/
│   ├── ExTrees.ipynb                     # Extra Trees
│   ├── MLP.ipynb                         # Multi-Layer Perceptron
│   ├── RBFSVM.ipynb                      # Support Vector Machine (RBF kernel)
│   ├── RForest.ipynb                     # Random Forest
│   └── XGB.ipynb                         # XGBoost
├── data/
│   ├── input/
│   │   ├── consolidated_exoplanets.csv   # Final dataset (generated)
│   │   └── raw/
│   │       ├── hwc.csv                   # HEC source data (pre-downloaded)
│   │       ├── nasa_ps.csv               # NASA PS cache (generated)
│   │       ├── gaia_stellar.csv          # Gaia DR3 cache (generated)
│   │       └── simbad_stellar.csv        # SIMBAD cache (generated)
│   └── output/
│       ├── cross_model_leaderboard.csv   # Final leaderboard (from cross_model_analysis.ipynb)
│       └── seed_sweep_results/           # sweep_<model>.csv / .pkl — 50-seed results per model
├── utils/
│   ├── __init__.py                       # Re-exports for notebook imports
│   ├── data_consolidation.py             # Multi-source data pipeline (4 catalogs → 1 CSV)
│   ├── dependencies.py                   # Centralized imports + project paths (FIG_DIR, SWEEP_DIR)
│   ├── constants.py                      # Class labels, colors, label metadata
│   ├── data_manipulation.py              # Loading, imputation, splitting, balancing
│   ├── training.py                       # GridSearchCV helper
│   ├── evaluation.py                     # Stratified CV, seed sweep (SweepResult), sweep reports
│   └── plots.py                          # Reusable diagnostic + sweep plots
└── report/
    ├── paper.tex                         # LaTeX manuscript
    ├── figures/                          # Generated model visualizations
    └── Literature/                       # Reference papers
```

---

## Data Sources

### 1. NASA Exoplanet Archive -- Planetary Systems (PS) Table

The primary base dataset. Contains all confirmed exoplanets with comprehensive physical, orbital, and stellar parameters. The archive is maintained by the NASA Exoplanet Science Institute (NExScI) at Caltech under contract with NASA.

- **URL**: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PS
- **Access method**: TAP (Table Access Protocol) synchronous query
- **Query**: `SELECT * FROM ps WHERE default_flag = 1` -- selects one canonical (best-vetted) row per planet
- **Yield**: ~6,153 confirmed planets x 355 columns
- **Key columns**: planet mass, radius, orbital period, semi-major axis, eccentricity, equilibrium temperature, insolation flux, stellar effective temperature, luminosity, mass, radius, metallicity, surface gravity, spectral type, age, RA/DEC, Gaia DR3 source ID, discovery method/year/facility

### 2. Habitable Exoplanets Catalog (HEC)

Provides habitability labels, derived physical properties, and habitable zone classifications. Maintained by the Planetary Habitability Laboratory (PHL) at the University of Puerto Rico at Arecibo. This is the same PHL-EC dataset used by Basak et al. (2021) for their ML classification experiments.

- **File**: `data/input/raw/hwc.csv` (pre-downloaded)
- **Source**: PHL Exoplanets Catalog, http://phl.upr.edu/projects/habitable-exoplanets-catalog
- **Yield**: 5,599 planets x 118 columns
- **Key columns**: `P_HABITABLE` (habitability class), `P_ESI` (Earth Similarity Index), `P_TYPE` (planet type classification), habitable zone flags (optimistic/conservative), derived properties (gravity, density, escape velocity, Hill sphere, stellar flux, equilibrium/surface temperature estimates), habitable zone boundaries, snow line, tidal lock indicators

### 3. ESA Gaia DR3

Fills missing stellar parameters using precision astrometry and astrophysical characterization from the Gaia space mission. Queried via two tables: `gaiadr3.gaia_source` for core stellar parameters and `gaiadr3.astrophysical_parameters` for FLAME pipeline outputs (luminosity, mass, radius, age).

- **URL**: https://gea.esac.esa.int/archive/
- **Access method**: TAP synchronous query, batched in groups of 500 source IDs
- **Cross-match**: Linked via `gaia_dr3_id` column in NASA PS data (exact match by Gaia DR3 source ID)
- **Yield**: 4,239 stellar records
- **Key columns**: `teff_gspphot` (effective temperature), `logg_gspphot` (surface gravity), `mh_gspphot` (metallicity), `lum_flame` (luminosity), `mass_flame`, `radius_flame`, `age_flame`, `radial_velocity`, `parallax`
- **Reference**: Gaia Collaboration et al. (2023). "Gaia Data Release 3: Summary of the content and survey properties." *Astronomy & Astrophysics*, 674, A1. DOI: [10.1051/0004-6361/202243940](https://doi.org/10.1051/0004-6361/202243940)

### 4. SIMBAD Astronomical Database

Fills remaining gaps, primarily spectral type classifications. SIMBAD is the reference database for astronomical object identification, maintained by the Centre de Donnees astronomiques de Strasbourg (CDS).

- **URL**: https://simbad.u-strasbg.fr/simbad/
- **Access method**: TAP synchronous query via the `ident` and `basic` tables, batched in groups of 200 host star names
- **Cross-match**: Linked via host star name (`hostname` in NASA PS) with SIMBAD alias resolution
- **Yield**: 4,226 stellar records
- **Key columns**: `sp_type` (spectral type), `rvz_radvel` (radial velocity)
- **Reference**: Wenger et al. (2000). "The SIMBAD astronomical database." *Astronomy & Astrophysics Supplement Series*, 143(1), 9-22. DOI: [10.1051/aas:2000332](https://doi.org/10.1051/aas:2000332)

---

## Pipeline Overview

`utils/data_consolidation.py` executes a six-step pipeline:

1. **Download NASA PS Table** -- TAP query for all confirmed planets with `default_flag=1`, cached to `data/input/raw/nasa_ps.csv`
2. **Load & Merge HEC** -- Left-join habitability labels and derived properties onto NASA base using normalized planet names (90.5% match rate)
3. **Query Gaia DR3** -- Batch TAP queries for stellar parameters using Gaia source IDs from NASA data, with gap-filling for `st_teff`, `st_lum`, `st_mass`, `st_rad`, `st_logg`, `st_met`, `st_age`
4. **Query SIMBAD** -- Batch TAP queries for spectral types using host star names with alias resolution
5. **Compute Derived Features** -- For planets not in HEC: surface gravity, density, escape velocity, equilibrium temperature, habitable zone boundaries (Kopparapu et al. 2013), Earth Similarity Index (ESI), and planet type classification
6. **Final Assembly** -- Merge all sources, add provenance flags, save to `data/input/consolidated_exoplanets.csv`

---

## Data Consolidation Results

`utils/data_consolidation.py` produces `data/input/consolidated_exoplanets.csv` with:

- **6,153 planets** (all confirmed from NASA) x **408 columns**
- **90.5% HEC match rate** -- 5,569 planets have habitability labels
- **82.5% Gaia match rate** -- 8,886 missing stellar values filled
- **46.8% SIMBAD match rate** -- 2,168 spectral types filled

### Key improvements from multi-source fusion

| Feature | NASA + HEC | + Gaia | + SIMBAD |
|---|---|---|---|
| `st_teff` (effective temperature) | 88.0% | **94.0%** | 94.0% |
| `st_lum` (stellar luminosity) | 23.9% | **87.0%** | 87.0% |
| `st_mass` (stellar mass) | 87.6% | **96.5%** | 96.5% |
| `st_rad` (stellar radius) | 86.9% | **93.4%** | 93.4% |
| `st_logg` (surface gravity) | 82.3% | **92.8%** | 92.8% |
| `st_met` (metallicity) | 70.6% | **91.6%** | 91.6% |
| `st_age` (stellar age) | 48.7% | **77.2%** | 77.2% |
| `st_spectype` (spectral type) | 22.0% | 22.0% | **57.2%** |
| `pl_eqt` (equilibrium temperature) | 27.6% | 27.6% | **59.3%** |

Note: `pl_eqt` improves in the final column because additional `st_lum` values from Gaia enable the derived equilibrium temperature computation in Step 5, which runs after all merges.

### Habitability label distribution

| Class | Count | Description |
|---|---|---|
| Non-habitable (0) | 5,499 | Planets without thermal properties to sustain life |
| Psychroplanet (2) | 41 | Mean surface temperature between -50 C and 0 C |
| Mesoplanet (1) | 29 | Mean surface temperature between 0 C and 50 C (Earth-like) |
| Unlabeled (NaN) | 584 | To be predicted by the trained ML model |

---

## Usage

```bash
# Data consolidation (4 catalogs → 1 CSV)
python utils/data_consolidation.py                  # uses caches
python utils/data_consolidation.py --force-refresh  # re-downloads everything
```

On first run, the consolidation script downloads from all remote sources (~2 minutes). Subsequent runs use cached intermediate files in `data/input/raw/` (`nasa_ps.csv`, `gaia_stellar.csv`, `simbad_stellar.csv`) and complete in seconds.

The ML pipeline (cleaning, imputation, splitting, balancing) is exposed through `utils/data_manipulation.py`. Each model notebook calls `load_and_filter()` → `impute()` → `split_and_balance()` from that module to produce balanced training data and a held-out test set ready for modeling.

Suggested run order:

1. `python utils/data_consolidation.py` -- build the dataset (only needed once).
2. Each notebook in `basic_models/` and `advanced_models/` -- tunes the model, runs its 50-seed sweep, and writes `data/output/seed_sweep_results/sweep_<model>.{csv,pkl}` plus figures to `report/figures/`.
3. `cross_model_analysis.ipynb` -- requires all 12 sweep pickles; writes `data/output/cross_model_leaderboard.csv` and the `crossmodel_*` figures.
4. `NN.ipynb` -- independent of the cross-model analysis (see [Neural Network](#neural-network-nnipynb)).

---

## Data Cleaning & Imputation

After consolidation, the dataset contains 408 columns across 6,153 planets. Before model training, `utils/data_manipulation.py` performs a multi-stage cleaning and imputation pipeline. The choice of imputation method matters significantly: as Alam et al. (2023) demonstrate, the technique used to handle missing values directly impacts both clustering quality and downstream classification accuracy, with decision tree-based and *k*-NN methods consistently outperforming naive statistical fills across multiple benchmark datasets.

The pipeline is split into two stages so that any imputer with **fitted parameters** sees only training data:

- **`impute(df)`** runs Tiers 1--2. These are column drops and **per-row physics formulas** with no fitted parameters, so they cannot leak test information and are safely applied to the full dataframe.
- **`split_and_balance(df)`** does the train/test split first, then internally calls `_fit_statistical_imputers(X_train)` (Tiers 3--7) on the training split only. The fitted imputers are then applied to the held-out test split via `_apply_statistical_imputers(X_test, imputers)`. This eliminates the test-set leakage that arises when `IterativeImputer`, `KNNImputer`, or group medians are fit on the full frame.

### Step 1 -- Feature Selection

The 408 raw columns are reduced to 17 ML-relevant features. Columns are dropped for three reasons:

- **Identifiers and metadata**: planet/star names, reference strings, discovery provenance, coordinate strings, flag columns -- these carry no predictive signal for habitability.
- **Error and string columns**: measurement uncertainties (`*err1`, `*err2`), limit flags (`*lim`), and string representations (`*str`) are auxiliary to the measurements themselves.

The initial 19 features span three domains:

| Domain | Features |
|--------|----------|
| Planetary | `pl_orbper`, `pl_orbsmax`, `pl_orbeccen`, `pl_bmasse`, `pl_rade`, `pl_eqt`, `pl_dens`, `pl_insol`|
| Stellar | `st_teff`, `st_rad`, `st_mass`, `st_lum`, `st_met`, `st_logg`, `st_age` |
| Derived | `P_GRAVITY`, `P_DENSITY`, `P_ESCAPE` |
| System | `sy_dist` |

Features that are direct habitability proxies (`P_ESI`, `in_habitable_zone`) are explicitly excluded to prevent data leakage. After Tier 1 drops (see below), 17 features remain for modeling.

### Step 2 -- Target Filtering

Only planets with a known habitability label (`P_HABITABLE` not null) are retained, reducing the dataset from 6,153 to 5,569 rows. The 584 unlabeled planets are set aside for prediction after model training.

### Step 3 -- Tiered Imputation

Missingness across the 17 features ranges from 0.1% to 59.5%. Only 4.9% of rows are fully complete; strict case deletion would leave just 2 habitable planets. A tiered imputation strategy applies the most appropriate method per feature based on its missingness rate, physical meaning, and distributional properties. As Alam et al. (2023) note, "the chosen imputation technique should aim to improve data analysis and deliver unbiased results," and different datasets benefit from different methods -- no single approach is universally optimal.

#### Tier 1 -- Redundant or Excessively Sparse Features *(applied on full dataframe)*

Data which is excessively sparse is dropped. `pl_dens` (82.8% missing) is dropped because the HEC-derived `P_DENSITY` covers the same quantity at 0.1% missingness. `pl_insol` (87.7% missing) is dropped because insolation flux is already captured by the combination of `pl_eqt`, `st_lum`, and `pl_orbsmax`.

#### Tier 2 -- Physics-Based Imputation *(applied on full dataframe -- per-row, no leakage)*

Where astrophysical relationships between features are well-established, missing values are computed from other available columns rather than statistically estimated. Each formula is a row-wise transformation with no fitted parameters, so it cannot leak. The order of operations matters because each step unlocks fills for subsequent steps.

| Feature | Formula | Basis |
|---------|---------|-------|
| `pl_orbeccen` (59.5%) | Fill with 0.0 | Unmeasured eccentricities default to circular; most transiting planets have near-zero eccentricity |
| `pl_orbsmax` (40.2%) | $a = (P^2 \times M_\star)^{1/3}$ | Kepler's third law, with period $P$ in years and stellar mass $M_\star$ in solar masses |
| `pl_orbper` (4.7%) | $P = \sqrt{a^3 / M_\star}$ | Kepler's third law (inverse), applied to planets with known semi-major axis but missing period |
| `st_lum` (12.1%) | $\log_{10}(R_\star^2 \times (T_\star / 5778)^4)$ | Stefan-Boltzmann law relating luminosity to stellar radius and effective temperature |
| `pl_bmasse` (53.6%) | $R \leq 1.5 R_\oplus: M = R^{2.06}$; $R > 1.5 R_\oplus: M = 2.7 R^{1.7}$ | Chen & Kipping (2017) empirical mass-radius relation, piecewise by planet type |
| `pl_rade` (24.7%) | $M \leq 2 M_\oplus: R = M^{0.485}$; $M > 2 M_\oplus: R = (M/2.7)^{0.588}$ | Inverse mass-radius relation, applied only to original (non-imputed) masses |
| `pl_eqt` (43.1%) | $T_{eq} = T_\star \sqrt{R_{\star,AU} / 2a}$ | Equilibrium temperature from stellar temperature, radius (in AU), and semi-major axis (now filled from above) |
| `P_GRAVITY` (0.1%) | $M / R^2$ | Surface gravity in Earth units |
| `P_DENSITY` (0.1%) | $M / R^3$ | Density in Earth units |
| `P_ESCAPE` (0.1%) | $\sqrt{M / R}$ | Escape velocity in Earth units |

#### Tier 3 -- Iterative Imputation with Bayesian Ridge (Stellar Features) *(fit on train only)*

The stellar features `st_teff`, `st_rad`, `st_mass`, `st_logg`, and `st_lum` are strongly correlated via HR-diagram physics (e.g., $r = -0.74$ between `st_rad` and `st_logg`). These are imputed using MICE (Multiple Imputation by Chained Equations) with a `BayesianRidge` estimator. MICE models each feature as a regression on the others, iterating until convergence. Bayesian Ridge provides built-in regularization and handles the multicollinearity inherent in stellar parameters. This approach is analogous to the classifier-based imputation methods that Alam et al. (2023) found to produce the highest accuracy and lowest variance compared to simple statistical methods. The `IterativeImputer` is fit on the training split only and then `transform`-ed onto the test split.

#### Tier 4 -- Random Forest Iterative Imputation (Planetary Features) *(fit on train only)*

Remaining gaps in planetary features (`pl_orbper`, `pl_orbsmax`, `pl_bmasse`, `pl_rade`, `pl_eqt`, `P_GRAVITY`, `P_DENSITY`, `P_ESCAPE`) are filled using `IterativeImputer` with a `RandomForestRegressor` estimator. Planetary features exhibit highly nonlinear relationships (e.g., the mass-radius relation is a piecewise power law) and heavy right skew (skewness 2--42). Random Forest captures these nonlinear interactions without assuming normality. Alam et al. (2023) found that decision tree-based imputation consistently achieved the highest accuracy across benchmark datasets, with the lowest average variance from original data -- confirming its suitability for features with complex interdependencies. The imputer is fit on the training split only.

#### Tier 5 -- Feature-Specific Methods *(fit on train only)*

Two stellar features require specialized treatment due to their weak correlations with all other features:

- **`st_met` (metallicity, 7.6% missing)** -- Imputed via **grouped median** by spectral type bin (M/K/G/F/A+, binned from `st_teff`). Group medians are computed on the training split; test rows are mapped by their `st_teff` bin to the train-derived median, with a train-derived global median fallback.
- **`st_age` (stellar age, 22.4% missing)** -- Imputed via **Random Forest regression** using all other stellar features plus `sy_dist` as predictors. Age has the weakest correlations of any stellar feature (maximum $|r| = 0.24$ with `st_mass`), making linear methods unreliable. However, the relationship between age and other stellar parameters is nonlinear (e.g., post-main-sequence evolution), which Random Forest captures. The regressor is trained on rows in the training split with known ages; residual nulls fall back to the train-derived median.

#### Tier 6 -- *k*-NN Distance-Based Imputation *(fit on train only)*

Any remaining nulls (primarily `sy_dist` at 2.1%) are filled using `KNNImputer` with $k = 5$ neighbors, weighted by inverse distance. Features are standardized before neighbor computation and inverse-transformed after. Both the `StandardScaler` and `KNNImputer` are fit on the training split only. As Alam et al. (2023) describe, "*k*-NN imputation leverages the proximity of instances to ensure that imputed values reflect the local data structure accurately."

#### Tier 7 -- Global Median Fallback *(fit on train only)*

A final fill catches any edge-case nulls remaining after all prior tiers using per-feature medians computed on the training split. In practice, this tier fills zero or near-zero values.

---

## Derived Features

For planets not covered by HEC, the consolidation pipeline computes the following derived features:

- **Surface gravity** (Earth units): $g = M / R^2$ where $M$ and $R$ are in Earth masses and radii
- **Density** (Earth units): $\rho = M / R^3$
- **Escape velocity** (Earth units): $v_{esc} = \sqrt{M / R}$
- **Equilibrium temperature** (K): $T_{eq} = T_\star \sqrt{R_\star / 2a}$ where $a$ is the semi-major axis
- **Habitable zone boundaries** (AU): Optimistic and conservative inner/outer edges using the Kopparapu et al. (2013) parameterization based on stellar effective temperature and luminosity
- **Habitable zone flag**: Whether the planet's semi-major axis falls within the optimistic HZ
- **Earth Similarity Index (ESI)**: Geometric mean of similarity in radius, density, escape velocity, and equilibrium temperature relative to Earth
- **Planet type classification**: Miniterran, Terran, Superterran, Neptunian, or Jovian based on radius thresholds

---

Thus the final 17 features going into modeling are:

| Domain | Features |
|--------|----------|
| Planetary | `pl_orbper`, `pl_orbsmax`, `pl_orbeccen`, `pl_bmasse`, `pl_rade`, `pl_eqt` |
| Stellar | `st_teff`, `st_rad`, `st_mass`, `st_lum`, `st_met`, `st_logg`, `st_age` |
| Derived | `P_GRAVITY`, `P_DENSITY`, `P_ESCAPE` |
| System | `sy_dist` |

The Gaussian Naïve Bayes notebook applies `log1p` transforms to right-skewed features and drops the three derived features (`P_GRAVITY`, `P_DENSITY`, `P_ESCAPE`) since they are deterministic functions of mass and radius, violating GNB's feature-independence assumption. It therefore trains on 14 features (`GNB_FEATURES`).

The margin- and distance-based models (Linear SVM, RBF SVM, KNN) pass `scaler=RobustScaler()` and `smote_variant="borderline"` to `split_and_balance()`; every other model uses the defaults (`StandardScaler`, standard SMOTE).

## Data Balancing

The habitability label distribution is severely imbalanced (5,499 non-habitable vs. 29 mesoplanets vs. 41 psychroplanets). After an 80/20 stratified train/test split, the training set is balanced using a three-stage pipeline from `imbalanced-learn`:

1. **Random undersampling** -- reduce the non-habitable class from ~4,400 to 300 samples
2. **SMOTE** -- oversample mesoplanet and psychroplanet classes to 200 samples each via synthetic minority oversampling (Chawla et al., 2002)
3. **Tomek link removal** -- clean noisy decision boundaries by removing ambiguous sample pairs

This hybrid approach follows the strategy used by Basak et al. (2021), who applied KDE-based oversampling combined with artificial undersampling on the same PHL-EC dataset. Additionally, `class_weight='balanced'` is passed to classifiers that support it, further penalizing minority-class misclassification.

The test set is **not** resampled and retains the original class distribution, ensuring evaluation reflects real-world performance.

---

## Models

All models are trained on the balanced training set (~698 samples after undersampling + SMOTE + Tomek) and evaluated on the original-distribution test set (1,114 samples: 1,100 non-habitable, 6 mesoplanet, 8 psychroplanet). Each notebook follows the same two-phase workflow:

1. **Tune** -- `GridSearchCV` with 5-fold stratified CV scored on F1 macro, run on the `random_state=42` split. The tree ensembles additionally size the ensemble with an OOB-error probe (Random Forest, Extra Trees) or early stopping (XGBoost).
2. **Seed sweep** -- `run_seed_sweep()` re-fits the tuned model on **50 independent train/test splits** (`random_state = 0..49`). Tier 3--7 imputers, the scaler and the resampler are re-fit inside every seed, so each split is fully leak-free. Per-seed metrics, confusion matrices, predictions and (where available) probabilities, feature importances, coefficients and loss curves are stored as a `SweepResult` in `data/output/seed_sweep_results/sweep_<model>.{csv,pkl}`.

### Basic Models (`basic_models/`)

| Model | Notebook | Best Hyperparameters | Preprocessing |
|-------|----------|----------------------|---------------|
| **Decision Tree** | `DTree.ipynb` | `max_depth=5`, `min_samples_leaf=1`, `criterion=entropy` | default |
| **Gaussian Naïve Bayes** | `GNB.ipynb` | `var_smoothing=1e-12` | `log1p` + 14 features |
| **K-Nearest Neighbors** | `KNN.ipynb` | `n_neighbors=3`, `weights=distance` | RobustScaler, Borderline-SMOTE |
| **Linear Discriminant Analysis** | `LDA.ipynb` | `solver=svd` | default |
| **Logistic Regression** | `LogReg.ipynb` | `C=100`, `penalty=l2` | default |
| **Quadratic Discriminant Analysis** | `QDA.ipynb` | `reg_param=0.001` | default |
| **Linear SVM** | `SVM.ipynb` | `C=100` | RobustScaler, Borderline-SMOTE |

### Advanced Models (`advanced_models/`)

| Model | Notebook | Best Hyperparameters | Preprocessing |
|-------|----------|----------------------|---------------|
| **Extra Trees** | `ExTrees.ipynb` | `n_estimators=60` (OOB-optimal), `max_features=sqrt`, `min_samples_leaf=1` | default |
| **Random Forest** | `RForest.ipynb` | `n_estimators=610` (OOB-optimal), `max_features=sqrt`, `min_samples_leaf=1` | default |
| **XGBoost** | `XGB.ipynb` | `n_estimators=44` (early-stopping-optimal), `learning_rate=0.3`, `max_depth=5`, `min_child_weight=3` | default |
| **RBF Kernel SVM** | `RBFSVM.ipynb` | `C=10`, `gamma=0.1` | RobustScaler, Borderline-SMOTE |
| **Multi-Layer Perceptron** | `MLP.ipynb` | `hidden_layer_sizes=(100, 50, 25)`, `activation=relu`, `alpha=1e-4` | default |

The custom PyTorch network in `NN.ipynb` is documented separately in [Neural Network](#neural-network-nnipynb) and is not yet part of the leaderboard.

### Evaluation Metrics

Every seed of every sweep records:

- **MCC** (Matthews correlation coefficient) -- **primary metric**. A single number in [-1, 1] that stays informative under the 98.7% / 0.5% / 0.7% test-set imbalance, where accuracy and weighted F1 are saturated near 1.
- **F1 macro** -- treats all 3 classes equally regardless of size
- **Minority F1 macro** -- mean of mesoplanet and psychroplanet F1 only
- **Balanced accuracy** (= macro recall) and plain **accuracy**
- **Per-class precision, recall, and F1**, plus **confusion matrices** (raw counts and row-normalized), aggregated as mean ± std across seeds
- **5-fold cross-validation** on the balanced training set (seed 42) for stability assessment

### Why a seed sweep?

Because the minority test classes are tiny (6 mesoplanet, 8 psychroplanet samples), a single misclassification moves macro-F1 by ~0.05. Early single-split results were dominated by that noise: the Decision Tree at `random_state=42` scored a test F1 macro of **0.8776**, apparently beating every ensemble by 10+ points. A 5-seed check of that tree ranged from 0.61 to 0.88 with `seed=42` the clear maximum -- a lucky split, not a better model. Every model is therefore now reported as the mean ± std over 50 splits; the `crossmodel_seed42_vs_mean.png` figure shows how far each model's seed-42 score sits from its sweep mean.

---

## Results

`cross_model_analysis.ipynb` loads all 12 sweep pickles (12 models × 50 seeds = 600 runs) and produces the leaderboard below, saved to `data/output/cross_model_leaderboard.csv`. Rows are sorted by mean MCC; all values are mean ± std across the 50 test splits.

| Rank | Model | MCC | F1 Macro | Minority F1 Macro | Balanced Acc | Accuracy |
|------|-------|-----|----------|-------------------|--------------|----------|
| 1 | XGBoost | **0.654 ± 0.060** | **0.751 ± 0.051** | **0.630 ± 0.076** | **0.928 ± 0.055** | **0.985 ± 0.004** |
| 2 | Random Forest | 0.647 ± 0.054 | 0.740 ± 0.047 | 0.613 ± 0.070 | 0.925 ± 0.053 | 0.985 ± 0.003 |
| 3 | Decision Tree | 0.614 ± 0.081 | 0.723 ± 0.065 | 0.589 ± 0.096 | 0.917 ± 0.070 | 0.982 ± 0.007 |
| 4 | Extra Trees | 0.543 ± 0.055 | 0.650 ± 0.054 | 0.480 ± 0.081 | 0.875 ± 0.063 | 0.977 ± 0.005 |
| 5 | Linear SVM | 0.475 ± 0.063 | 0.601 ± 0.052 | 0.410 ± 0.076 | 0.872 ± 0.074 | 0.967 ± 0.008 |
| 6 | Gaussian NB | 0.445 ± 0.040 | 0.569 ± 0.040 | 0.363 ± 0.059 | 0.858 ± 0.066 | 0.962 ± 0.006 |
| 7 | RBF SVM | 0.415 ± 0.053 | 0.582 ± 0.050 | 0.382 ± 0.073 | 0.815 ± 0.074 | 0.964 ± 0.006 |
| 8 | QDA | 0.406 ± 0.055 | 0.583 ± 0.047 | 0.386 ± 0.069 | 0.830 ± 0.073 | 0.957 ± 0.007 |
| 9 | Logistic Regression | 0.391 ± 0.039 | 0.518 ± 0.036 | 0.290 ± 0.053 | 0.874 ± 0.067 | 0.946 ± 0.008 |
| 10 | MLP | 0.371 ± 0.055 | 0.531 ± 0.051 | 0.311 ± 0.074 | 0.849 ± 0.071 | 0.943 ± 0.014 |
| 11 | KNN | 0.286 ± 0.028 | 0.454 ± 0.025 | 0.204 ± 0.036 | 0.799 ± 0.067 | 0.913 ± 0.014 |
| 12 | LDA | 0.252 ± 0.029 | 0.419 ± 0.023 | 0.161 ± 0.033 | 0.798 ± 0.082 | 0.879 ± 0.015 |

XGBoost wins every column. The three tree-based learners with axis-aligned splits (XGBoost, Random Forest, Decision Tree) form a clear top tier, well ahead of the linear, kernel, distance-based and generative models.

### Per-class F1

The macro view hides which models handle which class. Non-habitable F1 is ≥ 0.93 for every model, so the ranking is decided entirely by the two minority classes:

| Class | Best | Runner-up | Worst |
|-------|------|-----------|-------|
| Non-habitable | XGBoost 0.993 ± 0.002 | Random Forest 0.993 ± 0.002 | LDA 0.936 ± 0.008 |
| Mesoplanet | XGBoost 0.730 ± 0.111 | Random Forest 0.691 ± 0.109 | LDA 0.217 ± 0.059 |
| Psychroplanet | Random Forest 0.536 ± 0.091 | XGBoost 0.531 ± 0.097 | LDA 0.105 ± 0.025 |

Psychroplanets are the hardest class for every model; it is the only class where XGBoost does not finish first.

### Pairwise significance

Wilcoxon signed-rank tests on the per-seed MCC vectors (paired by `random_state`) with Holm step-down correction across all 66 model pairs: **62 / 66** pairs differ significantly at adjusted p < 0.05 and **59 / 66** at p < 0.01. The full matrix is in `report/figures/crossmodel_wilcoxon_pvals.png`.

### Consensus errors

Averaging each model's row-normalized confusion matrix (across seeds, then across models) shows which mistakes are universal:

| True → Predicted | Mean rate | Std across models |
|------------------|-----------|-------------------|
| Mesoplanet → Psychroplanet | 14.3% | 5.1% |
| Psychroplanet → Mesoplanet | 9.9% | 4.4% |
| Psychroplanet → Non-habitable | 9.8% | 4.9% |
| Non-habitable → Psychroplanet | 3.3% | 2.3% |
| Mesoplanet → Non-habitable | 3.2% | 3.1% |
| Non-habitable → Mesoplanet | 1.1% | 0.8% |

The dominant failure mode is **meso ↔ psychro confusion**, not habitable vs non-habitable. This motivates the hierarchical output head of the neural network below.

### CV-to-test gap

Cross-validation runs on the **balanced** training set (~698 samples evenly split across 3 classes), while the test set is the **original imbalanced** distribution (98.7% non-habitable). The CV-to-test gap is therefore expected and reflects the difference in evaluation regimes, not overfitting per se. All models show the same pattern; the gap should not be read as a stability problem on its own.

### Cross-model figures (`report/figures/`)

| Figure | Shows |
|--------|-------|
| `crossmodel_mcc_box.png` | Per-model MCC distribution across 50 seeds |
| `crossmodel_per_class_f1.png` | Per-class F1 bars, each panel sorted independently |
| `crossmodel_rank_heatmap.png` | Model rank on every metric -- ranking consistency |
| `crossmodel_seed42_vs_mean.png` | Seed-42 MCC vs sweep mean -- flags lucky / unlucky single splits |
| `crossmodel_wilcoxon_pvals.png` | Holm-adjusted pairwise Wilcoxon p-values |
| `crossmodel_consensus_cm.png` | Confusion matrix averaged across all 12 models |

---

## Neural Network (`NN.ipynb`)

> **Status: work in progress.** The architecture, loss and training loop are implemented and a first training run is complete. The metrics / confusion-matrix cells are still empty and the 50-seed sweep has not been run yet, so the network is **not** in the leaderboard above.

`NN.ipynb` implements **ExoNet**, a small PyTorch network built specifically for this 3-class problem rather than a generic MLP. It has three ideas:

- **Per-feature numerical embedding** -- each of the 17 scalar features gets its own learned `1 → 8` projection (no weight sharing), turning a row into 17 feature "tokens", as in FT-Transformer.
- **Cross-feature self-attention** -- one pre-norm transformer block (multi-head self-attention + GELU feed-forward, with residuals) lets every feature attend to every other, learning the feature interactions that trees find via co-splits.
- **Hierarchical output head** -- instead of one 3-way softmax, a binary **habitable vs non-habitable** head and a 2-way **mesoplanet vs psychroplanet** head. The consensus error matrix above shows that meso ↔ psychro is the hardest boundary for every model, so it gets its own dedicated capacity.

### Pipeline flowchart

```mermaid
flowchart TD
    subgraph DATA["1 · Data preparation (shared with all models)"]
        A["consolidated_exoplanets.csv"] --> B["load_and_filter()<br/>5,569 labelled planets × 17 features"]
        B --> C["impute()<br/>Tier 1–2: drops + physics formulas"]
        C --> D["split_and_balance(random_state=42)<br/>80/20 stratified split<br/>Tier 3–7 imputers fit on train only<br/>StandardScaler → undersample → SMOTE → Tomek"]
        D --> E["Balanced train<br/>698 rows"]
        D --> T["Held-out test<br/>1,114 rows, original imbalance<br/>1,100 / 6 / 8"]
        E --> F["Stratified 80/20 carve"]
        F --> TR["Train · 558 rows"]
        F --> VA["Validation · 140 rows<br/>for early stopping + LR schedule"]
    end

    subgraph MODEL["2 · ExoNet forward pass"]
        X["Input x<br/>(batch, 17)"] --> EMB["NumericalFeatureEmbedding<br/>per-feature x·W_i + b_i<br/>→ (batch, 17, 8)"]
        EMB --> G["GELU"]
        G --> ATT["CrossFeatureAttention block<br/>LayerNorm → 2-head self-attention → + residual<br/>LayerNorm → FFN 8→16→8 → + residual"]
        ATT --> POOL["Mean-pool over 17 tokens<br/>→ (batch, 8)"]
        POOL --> CAT["Concatenate with raw x<br/>→ (batch, 25)"]
        X -. skip connection .-> CAT
        CAT --> DROP["Dropout 0.3"]
        DROP --> HAB["Habitability head<br/>Linear 25→1<br/>z_hab"]
        DROP --> SUB["Subtype head<br/>Linear 25→16 → GELU → Dropout → Linear 16→2<br/>z_sub"]
    end

    subgraph OUT["3 · Hierarchical probabilities"]
        HAB --> PNH["P(non-hab) = 1 − σ(z_hab)"]
        HAB --> PM["P(meso) = σ(z_hab) · softmax(z_sub)₀"]
        SUB --> PM
        HAB --> PP["P(psychro) = σ(z_hab) · softmax(z_sub)₁"]
        SUB --> PP
    end

    subgraph TRAIN["4 · Training loop"]
        L["Loss = weighted NLL(log P, y)<br/>+ 0.5 · BCE(z_hab, y > 0)"]
        OPT["AdamW · lr 3e-4 · wd 1e-4 · batch 32"]
        VAL["Each epoch: val MCC<br/>ReduceLROnPlateau (×0.5, patience 8)"]
        ES{"No val-MCC gain<br/>for 25 epochs?"}
        L --> OPT --> VAL --> ES
        ES -- no --> L
        ES -- yes --> BEST["Restore best-val-MCC weights"]
    end

    TR --> X
    PNH & PM & PP --> L
    VA --> VAL
    BEST --> EVAL["predict() on held-out test<br/>argmax of log P → MCC, F1 macro"]
    T --> EVAL
```

### Components

| Component | Details |
|-----------|---------|
| Data | Identical pipeline to every other model (`load_and_filter` → `impute` → `split_and_balance` with `StandardScaler`, standard SMOTE). A stratified 20% validation set is carved off the **balanced** training set; it is post-SMOTE, so it is used only for monitoring/early stopping, while `X_te` stays the true held-out set. |
| `NumericalFeatureEmbedding` | Learned weight and bias per feature: `x[:, i] · W[i] + b[i]`, shape `(batch, 17) → (batch, 17, embed_dim)` |
| `CrossFeatureAttention` | Pre-norm transformer block: `LayerNorm → MultiheadAttention → residual`, then `LayerNorm → Linear → GELU → Dropout → Linear → residual` |
| `ExoNet` | Embedding → GELU → attention block(s) → mean-pool → concatenate raw features (so the heads see both learned and original signals) → dropout → two heads. Defaults: `embed_dim=8`, `n_heads=2`, `ff_dim=16`, `n_attn_blocks=1`, `head_hidden=16`, `dropout=0.3` -- **1,348 parameters** |
| `hierarchical_loss` | Combines the heads into 3-way log-probabilities, then class-weighted NLL (weights from `split_and_balance`) plus an auxiliary `α · BCE` on the habitable head (`α = 0.5`) so the binary boundary keeps getting signal even when the subtype head struggles |
| `train_exonet` | AdamW, `ReduceLROnPlateau` on validation MCC, early stopping with `patience=25`, max 300 epochs; restores the best-val-MCC weights |
| `predict` | Batched inference, returns argmax predictions and 3-way log-probabilities |

The 3-way probabilities are:

$$P(\text{non-hab}) = 1 - \sigma(z_{\text{hab}}), \quad P(\text{meso}) = \sigma(z_{\text{hab}}) \cdot \text{softmax}(z_{\text{sub}})_0, \quad P(\text{psychro}) = \sigma(z_{\text{hab}}) \cdot \text{softmax}(z_{\text{sub}})_1$$

$$\mathcal{L} = \text{NLL}(\log P, y, w) + \alpha \cdot \text{BCE}(z_{\text{hab}}, \mathbb{1}[y > 0])$$

### First training run (seed 42, default hyperparameters)

| Metric | Value |
|--------|-------|
| Early stop | epoch 88 (patience 25) |
| Best validation MCC | 0.9356 |
| Test MCC | 0.6140 |
| Test F1 macro | 0.6969 |

This is a **single split**, so it is not directly comparable to the 50-seed means in the leaderboard (see [Why a seed sweep?](#why-a-seed-sweep)). It does show that the network trains stably (train and validation loss fall together, no obvious overfitting) and lands in the same range as the top tree models, well above the sklearn MLP (0.371 mean MCC).

**Next steps:** fill in the classification report and confusion matrix cells, tune the architecture and loss hyperparameters, then run a 50-seed sweep in the same `SweepResult` format so ExoNet can be added to `cross_model_analysis.ipynb`.

---

## References

Alam, S., Ayub, M. S., Arora, S., & Khan, M. A. (2023). An investigation of the imputation techniques for missing values in ordinal data enhancing clustering and classification analysis validity. *Decision Analytics Journal*, 9, 100341. DOI: [10.1016/j.dajour.2023.100341](https://doi.org/10.1016/j.dajour.2023.100341)

Basak, S., Mathur, A., Theophilus, A. J., Deshpande, G., & Murthy, J. (2021). Habitability classification of exoplanets: a machine learning insight. *The European Physical Journal Special Topics*, 230, 2221-2251. DOI: [10.1140/epjs/s11734-021-00203-z](https://doi.org/10.1140/epjs/s11734-021-00203-z)

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321-357. DOI: [10.1613/jair.953](https://doi.org/10.1613/jair.953)

Chen, J., & Kipping, D. (2017). Probabilistic forecasting of the masses and radii of other worlds. *The Astrophysical Journal*, 834(1), 17. DOI: [10.3847/1538-4357/834/1/17](https://doi.org/10.3847/1538-4357/834/1/17)

Cockell, C. S., Bush, T., Bryce, C., Direito, S., Fox-Powell, M., Harrison, J. P., ... & Zorzano, M. P. (2016). Habitability: A Review. *Astrobiology*, 16(1), 89-117. DOI: [10.1089/ast.2015.1295](https://doi.org/10.1089/ast.2015.1295)

Gaidos, E., Deschenes, B., Dundon, L., Fagan, K., McNaughton, C., Menviel-Hessler, L., Moskovitz, N., & Workman, M. (2005). Beyond the Principle of Plentitude: A Review of Terrestrial Planet Habitability. *Astrobiology*, 5(2), 100-126. DOI: [10.1089/ast.2005.5.100](https://doi.org/10.1089/ast.2005.5.100)

Lammer, H., Bredehoft, J. H., Coustenis, A., Khodachenko, M. L., Kaltenegger, L., Grasset, O., ... & Rauer, H. (2009). What makes a planet habitable? *Astronomy and Astrophysics Review*, 17, 181-249. DOI: [10.1007/s00159-009-0019-z](https://doi.org/10.1007/s00159-009-0019-z)

Kopparapu, R. K., Ramirez, R., Kasting, J. F., Eymet, V., Robinson, T. D., Mahadevan, S., ... & Deshpande, R. (2013). Habitable zones around main-sequence stars: new estimates. *The Astrophysical Journal*, 765(2), 131. DOI: [10.1088/0004-637X/765/2/131](https://doi.org/10.1088/0004-637X/765/2/131)

Gaia Collaboration, Vallenari, A., Brown, A. G. A., Prusti, T., et al. (2023). Gaia Data Release 3: Summary of the content and survey properties. *Astronomy & Astrophysics*, 674, A1. DOI: [10.1051/0004-6361/202243940](https://doi.org/10.1051/0004-6361/202243940)

Wenger, M., Ochsenbein, F., Egret, D., Dubois, P., Bonnarel, F., Borde, S., ... & Monier, R. (2000). The SIMBAD astronomical database. *Astronomy & Astrophysics Supplement Series*, 143(1), 9-22. DOI: [10.1051/aas:2000332](https://doi.org/10.1051/aas:2000332)

NASA Exoplanet Archive. Planetary Systems Table. NASA Exoplanet Science Institute, California Institute of Technology. https://exoplanetarchive.ipac.caltech.edu/

Mendez, A. (2018). PHL's Exoplanet Catalog. Planetary Habitability Laboratory, University of Puerto Rico at Arecibo. http://phl.upr.edu/projects/habitable-exoplanets-catalog
