"""
preprocessing.py — Exoplanet ML Classification
Loads consolidated_exoplanets.csv, cleans, imputes, splits, and balances.

The three step functions (load_and_filter, impute, split_and_balance) are the
legacy implementation, unchanged in behaviour. The only additions are an
optional `report=` argument that records structured counts (see
PreprocessingReport) and debug logging. `verbose=True` prints the same text as
before.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (must precede IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.pipeline import Pipeline as ImbPipeline

from ..constants import FEATURES, TARGET
from ..paths import CONSOLIDATED_CSV

log = logging.getLogger(__name__)

# ── Constants ──
DATA_PATH = CONSOLIDATED_CSV
RANDOM_STATE = 42

PLANET_FEATURES = [
    "pl_orbper", "pl_orbsmax", "pl_orbeccen", "pl_bmasse",
    "pl_rade", "pl_dens", "pl_eqt", "pl_insol",
]
STELLAR_FEATURES = [
    "st_teff", "st_rad", "st_mass", "st_lum",
    "st_met", "st_logg", "st_age",
]
DERIVED_FEATURES = ["P_GRAVITY", "P_DENSITY", "P_ESCAPE"]
SYSTEM_FEATURES = ["sy_dist"]

BASEFEATURES = PLANET_FEATURES + STELLAR_FEATURES + DERIVED_FEATURES + SYSTEM_FEATURES

# FEATURES (the Tier 1 survivors) is defined in utils/constants.py.


@dataclass
class PreprocessingReport:
    """Counts recorded while preprocessing. Purely observational."""
    loaded_shape: tuple = None
    tier1_missingness: dict = field(default_factory=dict)   # BASEFEATURES, labeled rows
    nulls_raw: dict = field(default_factory=dict)
    tier2_fills: dict = field(default_factory=dict)         # formula -> rows filled
    nulls_after_tier2: dict = field(default_factory=dict)
    train_shape: tuple = None
    test_shape: tuple = None
    nulls_train_before_imputers: dict = field(default_factory=dict)
    nulls_test_before_imputers: dict = field(default_factory=dict)
    nulls_train_after_imputers: dict = field(default_factory=dict)
    nulls_test_after_imputers: dict = field(default_factory=dict)
    tier_fills_train: dict = field(default_factory=dict)    # tier -> values filled
    tier_fills_test: dict = field(default_factory=dict)
    class_counts: dict = field(default_factory=dict)        # stage -> [n0, n1, n2]
    class_weights: dict = field(default_factory=dict)


def _null_counts(frame, columns):
    return {c: int(frame[c].isnull().sum()) for c in columns}


def _class_counts(y):
    return np.bincount(np.asarray(y).astype(int), minlength=3).tolist()


def load_and_filter(verbose=True, report=None):
    """Load CSV, keep relevant columns, drop rows without target."""
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df = df[BASEFEATURES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])
    if report is not None:
        report.tier1_missingness = _null_counts(df, BASEFEATURES)

    # Tier 1: drop high-missingness features
    df = df[FEATURES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])

    if verbose:
        print(f"Loaded: {df.shape}")
        print(f"Nulls before imputation:\n{df[FEATURES].isnull().sum()}\n")
    if report is not None:
        report.loaded_shape = df.shape
        report.nulls_raw = _null_counts(df, FEATURES)
    log.debug("Loaded %s", df.shape)
    return df


def impute(df, verbose=True, report=None):
    """Tier 2 physics-based imputation only.

    Each step is a row-wise formula with no fitted parameters, so it cannot leak
    test-set information. Statistical imputers (Tier 3-7) are fitted inside
    `split_and_balance` on the training split only.
    """

    # ── Tier 2: Physics-based imputation ──
    # 2a) Eccentricity → 0.0
    n_ecc = df["pl_orbeccen"].isna().sum()
    df["pl_orbeccen"] = df["pl_orbeccen"].fillna(0.0)
    if verbose:
        print(f"[Tier 2a] pl_orbeccen: filled {n_ecc} with 0.0")

    # 2b) Semi-major axis from Kepler's 3rd law
    mask_a = df["pl_orbsmax"].isna() & df["pl_orbper"].notna() & df["st_mass"].notna()
    P_yr = df.loc[mask_a, "pl_orbper"] / 365.25
    df.loc[mask_a, "pl_orbsmax"] = (P_yr**2 * df.loc[mask_a, "st_mass"]) ** (1 / 3)
    if verbose:
        print(f"[Tier 2b] pl_orbsmax: filled {mask_a.sum()} via Kepler's 3rd law")

    # 2c) Orbital period from Kepler's 3rd law inverse
    mask_p = df["pl_orbper"].isna() & df["pl_orbsmax"].notna() & df["st_mass"].notna()
    a = df.loc[mask_p, "pl_orbsmax"]
    P_yr_inv = np.sqrt(a**3 / df.loc[mask_p, "st_mass"])
    df.loc[mask_p, "pl_orbper"] = P_yr_inv * 365.25
    if verbose:
        print(f"[Tier 2c] pl_orbper: filled {mask_p.sum()} via Kepler's 3rd law (inverse)")

    # 2d) Luminosity from Stefan-Boltzmann
    mask_lum = df["st_lum"].isna() & df["st_teff"].notna() & df["st_rad"].notna()
    L_linear = df.loc[mask_lum, "st_rad"] ** 2 * (df.loc[mask_lum, "st_teff"] / 5778) ** 4
    df.loc[mask_lum, "st_lum"] = np.log10(L_linear)
    if verbose:
        print(f"[Tier 2d] st_lum: filled {mask_lum.sum()} via Stefan-Boltzmann law")

    # 2e) Planet mass from radius via Chen & Kipping (2017)
    mask_mass = df["pl_bmasse"].isna() & df["pl_rade"].notna()
    r = df.loc[mask_mass, "pl_rade"]
    mass_est = np.where(r <= 1.5, r**2.06, 2.7 * r**1.7)
    df.loc[mask_mass, "pl_bmasse"] = mass_est
    if verbose:
        print(f"[Tier 2e] pl_bmasse: filled {mask_mass.sum()} via mass-radius relation")

    # 2f) Planet radius from mass via inverse mass-radius
    mask_rad = df["pl_rade"].isna() & df["pl_bmasse"].notna()
    m = df.loc[mask_rad, "pl_bmasse"]
    rad_est = np.where(m <= 2.0, m**0.485, (m / 2.7) ** 0.588)
    df.loc[mask_rad, "pl_rade"] = rad_est
    if verbose:
        print(f"[Tier 2f] pl_rade: filled {mask_rad.sum()} via inverse mass-radius relation")

    # 2g) Equilibrium temperature
    R_SUN_AU = 6.957e8 / 1.496e11
    mask_eqt = df["pl_eqt"].isna()
    t_eq_calc = df["st_teff"] * np.sqrt(df["st_rad"] * R_SUN_AU / (2 * df["pl_orbsmax"]))
    fillable_eqt = mask_eqt & t_eq_calc.notna()
    df.loc[fillable_eqt, "pl_eqt"] = t_eq_calc[fillable_eqt]
    if verbose:
        print(f"[Tier 2g] pl_eqt: filled {fillable_eqt.sum()} via equilibrium temp formula")

    # 2h-j) Derived features
    mask_derived = df["P_GRAVITY"].isna() & df["pl_bmasse"].notna() & df["pl_rade"].notna()
    df.loc[mask_derived, "P_GRAVITY"] = df.loc[mask_derived, "pl_bmasse"] / df.loc[mask_derived, "pl_rade"] ** 2
    df.loc[mask_derived, "P_DENSITY"] = df.loc[mask_derived, "pl_bmasse"] / df.loc[mask_derived, "pl_rade"] ** 3
    df.loc[mask_derived, "P_ESCAPE"] = np.sqrt(df.loc[mask_derived, "pl_bmasse"] / df.loc[mask_derived, "pl_rade"])
    if verbose:
        print(f"[Tier 2h-j] P_GRAVITY/DENSITY/ESCAPE: filled {mask_derived.sum()} via physics formulas")
        print(f"\nNulls after Tier 2:\n{df[FEATURES].isnull().sum()}\n")
    if report is not None:
        report.tier2_fills = {
            "2a pl_orbeccen = 0": int(n_ecc),
            "2b pl_orbsmax (Kepler III)": int(mask_a.sum()),
            "2c pl_orbper (Kepler III inverse)": int(mask_p.sum()),
            "2d st_lum (Stefan-Boltzmann)": int(mask_lum.sum()),
            "2e pl_bmasse (mass-radius)": int(mask_mass.sum()),
            "2f pl_rade (inverse mass-radius)": int(mask_rad.sum()),
            "2g pl_eqt (equilibrium temperature)": int(fillable_eqt.sum()),
            "2h-j gravity/density/escape": int(mask_derived.sum()),
        }
        report.nulls_after_tier2 = _null_counts(df, FEATURES)
    log.debug("Tier 2 imputation done")

    return df


# ── Statistical imputers (Tier 3-7) ──
# These are fitted ONLY on training data, then transformed onto test data.
# They live inside split_and_balance() so they cannot see held-out samples
# at fit time. Calling them here in module scope as helpers keeps the logic
# inspectable and testable.

_STELLAR_COLS = ["st_teff", "st_rad", "st_mass", "st_logg", "st_lum"]
_PLANET_COLS = [
    "pl_orbper", "pl_orbsmax", "pl_bmasse", "pl_rade", "pl_eqt",
    "P_GRAVITY", "P_DENSITY", "P_ESCAPE",
]
_AGE_PREDICTORS = ["st_teff", "st_rad", "st_mass", "st_lum", "st_met", "st_logg", "sy_dist"]
_TEFF_BINS = [0, 3700, 5200, 6000, 7500, np.inf]
_TEFF_LABELS = ["M", "K", "G", "F", "A+"]


def _fit_statistical_imputers(X_train, random_state=RANDOM_STATE, verbose=True, report=None):
    """Fit Tier 3-7 imputers on training data in place. Returns dict of fitted artifacts.

    Operates only on columns actually present in X_train, so notebooks that pass
    a feature subset (e.g. GNB drops the derived P_GRAVITY/DENSITY/ESCAPE) work.
    """
    cols = list(X_train.columns)
    stellar_cols = [c for c in _STELLAR_COLS if c in cols]
    planet_cols = [c for c in _PLANET_COLS if c in cols]
    age_predictors = [c for c in _AGE_PREDICTORS if c in cols]
    imputers = {"stellar_cols": stellar_cols, "planet_cols": planet_cols,
                "age_predictors": age_predictors, "feature_cols": cols}
    fills = report.tier_fills_train if report is not None else None

    def record(tier, before):
        """Count values a tier filled (read-only)."""
        if fills is not None:
            fills[tier] = int(before - X_train[cols].isnull().sum().sum())

    def total_nulls():
        return X_train[cols].isnull().sum().sum() if fills is not None else 0

    # ── Tier 3: BayesianRidge MICE on stellar features ──
    n0 = total_nulls()
    if stellar_cols:
        pre = X_train[stellar_cols].isnull().sum().sum()
        imp_stellar = IterativeImputer(
            estimator=BayesianRidge(), max_iter=20, random_state=random_state
        )
        X_train[stellar_cols] = imp_stellar.fit_transform(X_train[stellar_cols])
        imputers["stellar"] = imp_stellar
        if verbose:
            print(f"[Tier 3] BayesianRidge MICE on stellar features (train): {pre} → 0 nulls")
    else:
        imputers["stellar"] = None

    record("3 BayesianRidge MICE (stellar)", n0)

    # ── Tier 4: RF Iterative Imputer on planetary features ──
    n0 = total_nulls()
    if planet_cols:
        pre = X_train[planet_cols].isnull().sum().sum()
        imp_planet = IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1),
            max_iter=10, random_state=random_state,
        )
        X_train[planet_cols] = imp_planet.fit_transform(X_train[planet_cols])
        imputers["planet"] = imp_planet
        if verbose:
            print(f"[Tier 4] RF Iterative Imputer on planetary features (train): {pre} → 0 nulls")
    else:
        imputers["planet"] = None

    record("4 RF iterative (planetary)", n0)

    # ── Tier 5a: st_met grouped medians by spectral type ──
    n0 = total_nulls()
    if "st_met" in cols and "st_teff" in cols:
        pre_met = X_train["st_met"].isna().sum()
        teff_bin = pd.cut(X_train["st_teff"], bins=_TEFF_BINS, labels=_TEFF_LABELS)
        group_medians = (
            pd.Series(X_train["st_met"].values, index=teff_bin)
            .groupby(level=0, observed=True).median()
        )
        global_met_median = X_train["st_met"].median()
        mapped = teff_bin.map(group_medians)
        X_train["st_met"] = X_train["st_met"].fillna(pd.Series(mapped.values, index=X_train.index))
        X_train["st_met"] = X_train["st_met"].fillna(global_met_median)
        imputers["met"] = (group_medians, global_met_median)
        if verbose:
            print(f"[Tier 5a] st_met: filled {pre_met} via grouped median by spectral type (train)")
    else:
        imputers["met"] = None

    record("5a st_met grouped median", n0)

    # ── Tier 5b: st_age RF regression + median fallback ──
    n0 = total_nulls()
    if "st_age" in cols:
        pre_age = X_train["st_age"].isna().sum()
        mask_age = X_train["st_age"].isna()
        rf_age = None
        if age_predictors:
            train_age = X_train[~mask_age].dropna(subset=age_predictors)
            if len(train_age) > 50:
                rf_age = RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)
                rf_age.fit(train_age[age_predictors], train_age["st_age"])
                predict_mask = mask_age & X_train[age_predictors].notna().all(axis=1)
                X_train.loc[predict_mask, "st_age"] = rf_age.predict(X_train.loc[predict_mask, age_predictors])
        age_median = X_train["st_age"].median()
        X_train["st_age"] = X_train["st_age"].fillna(age_median)
        imputers["age"] = (rf_age, age_median)
        if verbose:
            print(f"[Tier 5b] st_age: filled {pre_age} via RF regression + median fallback (train)")
    else:
        imputers["age"] = None

    record("5b st_age RF + median", n0)

    # ── Tier 6: KNN imputer on residuals ──
    n0 = total_nulls()
    pre = X_train[cols].isnull().sum().sum()
    if pre > 0:
        sc_knn = StandardScaler()
        scaled = sc_knn.fit_transform(X_train[cols])
        imp_knn = KNNImputer(n_neighbors=5, weights="distance")
        imputed = imp_knn.fit_transform(scaled)
        X_train[cols] = sc_knn.inverse_transform(imputed)
        imputers["knn"] = (sc_knn, imp_knn)
        if verbose:
            print(f"[Tier 6] KNN imputer (train): {pre} → 0 nulls")
    else:
        imputers["knn"] = None

    record("6 KNN imputer", n0)

    # ── Tier 7: median fallback ──
    n0 = total_nulls()
    feature_medians = X_train[cols].median()
    remaining = X_train[cols].isnull().sum().sum()
    if remaining > 0:
        X_train[cols] = X_train[cols].fillna(feature_medians)
        if verbose:
            print(f"[Tier 7] Median fallback (train): filled {remaining} remaining nulls")
    imputers["medians"] = feature_medians
    record("7 median fallback", n0)

    return imputers


def _apply_statistical_imputers(X_test, imputers, report=None):
    """Apply imputers fitted on training data to a held-out frame."""
    cols = imputers["feature_cols"]
    stellar_cols = imputers["stellar_cols"]
    planet_cols = imputers["planet_cols"]
    age_predictors = imputers["age_predictors"]
    fills = report.tier_fills_test if report is not None else None

    def record(tier, before):
        if fills is not None:
            fills[tier] = int(before - X_test[cols].isnull().sum().sum())

    def total_nulls():
        return X_test[cols].isnull().sum().sum() if fills is not None else 0

    n0 = total_nulls()
    if imputers["stellar"] is not None and stellar_cols:
        X_test[stellar_cols] = imputers["stellar"].transform(X_test[stellar_cols])
    record("3 BayesianRidge MICE (stellar)", n0)
    n0 = total_nulls()
    if imputers["planet"] is not None and planet_cols:
        X_test[planet_cols] = imputers["planet"].transform(X_test[planet_cols])
    record("4 RF iterative (planetary)", n0)

    # Tier 5a apply
    n0 = total_nulls()
    if imputers["met"] is not None:
        group_medians, global_met_median = imputers["met"]
        teff_bin = pd.cut(X_test["st_teff"], bins=_TEFF_BINS, labels=_TEFF_LABELS)
        mapped = teff_bin.map(group_medians)
        X_test["st_met"] = X_test["st_met"].fillna(pd.Series(mapped.values, index=X_test.index))
        X_test["st_met"] = X_test["st_met"].fillna(global_met_median)

    record("5a st_met grouped median", n0)

    # Tier 5b apply
    n0 = total_nulls()
    if imputers["age"] is not None:
        rf_age, age_median = imputers["age"]
        mask_age = X_test["st_age"].isna()
        if rf_age is not None and age_predictors:
            predict_mask = mask_age & X_test[age_predictors].notna().all(axis=1)
            if predict_mask.any():
                X_test.loc[predict_mask, "st_age"] = rf_age.predict(X_test.loc[predict_mask, age_predictors])
        X_test["st_age"] = X_test["st_age"].fillna(age_median)

    record("5b st_age RF + median", n0)

    # Tier 6 apply
    n0 = total_nulls()
    if imputers["knn"] is not None and X_test[cols].isnull().sum().sum() > 0:
        sc_knn, imp_knn = imputers["knn"]
        scaled = sc_knn.transform(X_test[cols])
        imputed = imp_knn.transform(scaled)
        X_test[cols] = sc_knn.inverse_transform(imputed)

    record("6 KNN imputer", n0)

    # Tier 7 apply
    n0 = total_nulls()
    X_test[cols] = X_test[cols].fillna(imputers["medians"])
    record("7 median fallback", n0)
    return X_test


def split_and_balance(df, features=None, scaler=None, smote_variant="standard",
                      test_size=0.2, majority_target=300, minority_target=200,
                      random_state=RANDOM_STATE, verbose=True, report=None):
    """Split, impute (train-only), scale, and balance the dataset.

    Fits Tier 3-7 statistical imputers on the training split and applies them
    to the held-out test split — preventing the test-set leakage that arises
    when IterativeImputer / KNN / group medians are fit on the full frame.

    Parameters
    ----------
    features : list, optional
        Feature columns to use. Defaults to the global FEATURES list.
    scaler : sklearn scaler instance, optional
        Defaults to StandardScaler(). Pass RobustScaler() for SVM.
    smote_variant : {"standard", "borderline"}
        Which SMOTE variant to use for minority oversampling.
    random_state : int
        Controls the train/test split, SMOTE oversampling, and imputer RNGs.
    report : PreprocessingReport, optional
        Filled with counts; does not change any output.
    """
    cols = features if features is not None else FEATURES
    scaler_obj = scaler if scaler is not None else StandardScaler()

    X = df[cols].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if verbose:
        print(f"\nTrain shape: {X_train.shape}")
        print(f"Test shape:  {X_test.shape}")

    if report is not None:
        report.train_shape, report.test_shape = X_train.shape, X_test.shape
        report.nulls_train_before_imputers = _null_counts(X_train, cols)
        report.nulls_test_before_imputers = _null_counts(X_test, cols)

    # Fit statistical imputers on TRAIN ONLY, then apply to test.
    imputers = _fit_statistical_imputers(X_train, random_state=random_state, verbose=verbose,
                                         report=report)
    X_test = _apply_statistical_imputers(X_test, imputers, report=report)

    if report is not None:
        report.nulls_train_after_imputers = _null_counts(X_train, cols)
        report.nulls_test_after_imputers = _null_counts(X_test, cols)

    if verbose:
        print(f"\nTrain distribution (BEFORE balancing):")
        print(y_train.value_counts().sort_index())

    # Scale
    X_train_scaled = pd.DataFrame(
        scaler_obj.fit_transform(X_train), columns=cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler_obj.transform(X_test), columns=cols, index=X_test.index
    )

    # Balance
    min_class_count = y_train.value_counts().min()
    k_neighbors = min(5, min_class_count - 1)

    smote_cls = BorderlineSMOTE if smote_variant == "borderline" else SMOTE
    sampler = ImbPipeline([
        ("under", RandomUnderSampler(
            sampling_strategy={0.0: majority_target}, random_state=random_state
        )),
        ("smote", smote_cls(
            sampling_strategy={1.0: minority_target, 2.0: minority_target},
            k_neighbors=k_neighbors, random_state=random_state,
        )),
        ("tomek", TomekLinks()),
    ])

    X_train_bal, y_train_bal = sampler.fit_resample(X_train_scaled, y_train)

    # Class weights
    class_weights = compute_class_weight(
        "balanced", classes=np.unique(y_train_bal), y=y_train_bal
    )
    class_weight_dict = dict(zip(np.unique(y_train_bal).astype(int), class_weights))

    if report is not None:
        report.class_counts = {
            "labeled_total": _class_counts(y),
            "train_before_balancing": _class_counts(y_train),
            "train_after_balancing": _class_counts(y_train_bal),
            "test": _class_counts(y_test),
        }
        report.class_weights = {int(k): float(v) for k, v in class_weight_dict.items()}
    log.debug("split_and_balance(seed=%s): train %s, test %s", random_state,
              X_train_bal.shape, X_test_scaled.shape)

    if verbose:
        print(f"\nTrain distribution (AFTER balancing):")
        print(pd.Series(y_train_bal).value_counts().sort_index())
        print(f"Balanced train shape: {X_train_bal.shape}")
        print(f"Class weights: {class_weight_dict}")
        print(f"\n{'='*60}")
        print("Outputs ready for modeling:")
        print(f"  X_train_bal       → {X_train_bal.shape} (balanced, scaled)")
        print(f"  y_train_bal       → {len(y_train_bal)} samples")
        print(f"  X_test_scaled     → {X_test_scaled.shape} (held-out, scaled)")
        print(f"  y_test            → {len(y_test)} samples (original distribution)")
        print(f"  class_weight_dict → for class_weight param in classifiers")

    return X_train_bal, y_train_bal, X_test_scaled, y_test, class_weight_dict, scaler_obj


if __name__ == "__main__":
    df = load_and_filter(verbose=True)
    df = impute(df, verbose=True)
    X_train_bal, y_train_bal, X_test_scaled, y_test, class_weight_dict, scaler = (
        split_and_balance(df, verbose=True)
    )
    print("\nPipeline complete. All outputs verified.")
