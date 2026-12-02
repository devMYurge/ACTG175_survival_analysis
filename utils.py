"""Reusable helpers for the ACTG 175 survival analysis project.

Keep the notebook readable: anything used more than once (loading, checks,
splitting, plots, metrics) belongs here. Every function is deterministic given
its inputs and seed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# Column roles (single source of truth; edit here, not across the notebook)
# --------------------------------------------------------------------------
TIME_COL = "time"    # days from randomisation to event or censoring
EVENT_COL = "cid"    # 1 = event (AIDS, >=50% CD4 drop or death), 0 = censored
ID_COL = "subject_id"  # added on load: the CSV has no patient identifier

# Measured after time zero or derived from the outcome -> never a predictor
LEAKAGE_COLS = {
    "cd420": "CD4 at week 20, measured after randomisation",
    "cd820": "CD8 at week 20, measured after randomisation",
    "offtrt": "went off study treatment during follow-up",
    "time": "outcome (follow-up time)",
    "cid": "outcome (event indicator)",
}
# Carry no information or duplicate another column -> dropped
REDUNDANT_COLS = {
    "zprior": "constant (all subjects = 1)",
    "treat": "deterministic function of trt (ZDV only vs other)",
    "strat": "duplicates str2 + preanti",
}


# Treatment arm labels (trt); ZDV monotherapy is the reference arm
ARM_LABELS = {0: "ZDV", 1: "ZDV+ddI", 2: "ZDV+Zal", 3: "ddI"}

# Data dictionary: column -> (description, coding / unit, role)
# Source: UCI ML Repository dataset 890 (ACTG 175) variable descriptions
DATA_DICTIONARY = {
    "time": ("Days from randomisation to event or censoring", "days", "outcome"),
    "cid": ("Event indicator: >=50% CD4 decline, AIDS-defining event or death", "1 = event, 0 = censored", "outcome"),
    "trt": ("Randomised treatment arm", "0 ZDV, 1 ZDV+ddI, 2 ZDV+Zal, 3 ddI", "predictor (randomised)"),
    "age": ("Age at baseline", "years", "predictor"),
    "wtkg": ("Weight at baseline", "kg", "predictor"),
    "hemo": ("Haemophilia", "0 no, 1 yes", "predictor"),
    "homo": ("Homosexual activity", "0 no, 1 yes", "predictor"),
    "drugs": ("History of intravenous drug use", "0 no, 1 yes", "predictor"),
    "karnof": ("Karnofsky performance score", "0-100 (higher = better function)", "predictor"),
    "oprior": ("Non-ZDV antiretroviral therapy before the trial", "0 no, 1 yes", "predictor"),
    "z30": ("ZDV in the 30 days before the trial", "0 no, 1 yes", "predictor"),
    "zprior": ("ZDV before the trial", "0 no, 1 yes", "dropped (constant)"),
    "preanti": ("Days of antiretroviral therapy before the trial", "days", "predictor"),
    "race": ("Race", "0 white, 1 non-white", "predictor + fairness attribute"),
    "gender": ("Gender", "0 female, 1 male", "predictor + fairness attribute"),
    "str2": ("Antiretroviral history", "0 naive, 1 experienced", "predictor"),
    "strat": ("Antiretroviral history stratum", "1 naive, 2 <=52 weeks, 3 >52 weeks", "dropped (redundant)"),
    "symptom": ("Symptomatic HIV at baseline", "0 asymptomatic, 1 symptomatic", "predictor"),
    "treat": ("Any regimen other than ZDV monotherapy", "0 ZDV only, 1 other", "dropped (redundant)"),
    "offtrt": ("Went off study treatment before 96 +/- 5 weeks", "0 no, 1 yes", "dropped (post-baseline)"),
    "cd40": ("CD4 count at baseline", "cells/mm3", "predictor"),
    "cd420": ("CD4 count at 20 +/- 5 weeks", "cells/mm3", "dropped (post-baseline)"),
    "cd80": ("CD8 count at baseline", "cells/mm3", "predictor"),
    "cd820": ("CD8 count at 20 +/- 5 weeks", "cells/mm3", "dropped (post-baseline)"),
}

# Plausibility ranges for baseline values (trial eligibility in brackets).
# Values outside are reported, not silently dropped.
PLAUSIBLE_RANGES = {
    "age": (12, 90),        # eligibility: >= 12 years
    "wtkg": (30, 200),
    "karnof": (70, 100),    # eligibility: Karnofsky >= 70
    "cd40": (50, 1500),     # eligibility screening CD4 200-500; baseline value may drift
    "cd80": (40, 6000),
    "preanti": (0, 5000),
    "time": (0, 1500),
}

CONTINUOUS = ["age", "wtkg", "karnof", "preanti", "cd40", "cd80"]
CATEGORICAL = ["trt"]


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Return the sha256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: str | Path, expected: str | None = None) -> str:
    """Check a file against its recorded checksum (``<path>.sha256`` by default)."""
    path = Path(path)
    actual = sha256_file(path)
    if expected is None:
        sidecar = path.with_name(path.name + ".sha256")
        if sidecar.exists():
            expected = sidecar.read_text().split()[0]
    if expected is not None and actual != expected:
        raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected}")
    return actual


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------
def load_actg175(path: str | Path) -> pd.DataFrame:
    """Load ACTG 175, add a stable subject id and recode implausible values.

    - ``subject_id`` is the row position in the checksummed CSV (no ID in source)
    - baseline CD4 (``cd40``) of 0 is physiologically implausible for trial
      entry (eligibility required CD4 200-500) -> recoded to NaN before imputation
    """
    df = pd.read_csv(path)
    df.insert(0, ID_COL, np.arange(len(df)))
    df["cd40"] = df["cd40"].replace(0, np.nan)
    return df


def validate_survival_data(df: pd.DataFrame) -> pd.Series:
    """Run basic integrity checks; raise on failure, return a summary otherwise."""
    assert df[ID_COL].is_unique, "duplicate subject ids"
    assert (df[TIME_COL] >= 0).all(), "negative follow-up times"
    assert set(df[EVENT_COL].unique()) <= {0, 1}, "unexpected event codes"
    return pd.Series(
        {
            "n_subjects": len(df),
            "n_events": int(df[EVENT_COL].sum()),
            "event_rate": round(df[EVENT_COL].mean(), 3),
            "median_follow_up_days": float(df[TIME_COL].median()),
            "n_missing_cells": int(df.isna().sum().sum()),
        }
    )


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Data dictionary with observed range and missingness for each column."""
    rows = []
    for col in df.columns:
        if col == ID_COL:
            continue
        desc, coding, role = DATA_DICTIONARY.get(col, ("", "", ""))
        s = df[col]
        rows.append(
            {
                "column": col,
                "description": desc,
                "coding / unit": coding,
                "role": role,
                "n_unique": s.nunique(),
                "min": s.min(),
                "max": s.max(),
                "n_missing": int(s.isna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def plausibility_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count values outside the plausible range for each checked column."""
    rows = []
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        s = df[col].dropna()
        rows.append(
            {
                "column": col,
                "plausible range": f"{lo}-{hi}",
                "n_below": int((s < lo).sum()),
                "n_above": int((s > hi).sum()),
                "observed min": s.min(),
                "observed max": s.max(),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def cohort_flow(df: pd.DataFrame, min_age: int | None = 18) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cohort exclusions in order; return (cohort, flow table)."""
    flow = [("Randomised subjects in source file", len(df), 0, int(df[EVENT_COL].sum()))]
    cohort = df.copy()
    if min_age is not None:
        keep = cohort["age"] >= min_age
        flow.append(
            (f"Exclude age < {min_age} (target population: adults)", int(keep.sum()), int((~keep).sum()),
             int(cohort.loc[keep, EVENT_COL].sum()))
        )
        cohort = cohort[keep]
    keep = cohort[TIME_COL] > 0
    flow.append(("Exclude zero or missing follow-up", int(keep.sum()), int((~keep).sum()),
                 int(cohort.loc[keep, EVENT_COL].sum())))
    cohort = cohort[keep]
    table = pd.DataFrame(flow, columns=["step", "n_remaining", "n_excluded", "events_remaining"])
    return cohort, table


def outcome_by_horizon(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Events, censoring and subjects at risk per horizon (follow-up adequacy).

    ``censored_before`` subjects have an UNKNOWN fixed-horizon label at that horizon.
    ``km_risk`` is 1 - KM at the horizon, a valid absolute risk here because no
    competing event exists (death is part of the composite event).
    """
    from lifelines import KaplanMeierFitter

    km = KaplanMeierFitter().fit(df[TIME_COL], df[EVENT_COL])
    rows = []
    for h in horizons:
        t, e = df[TIME_COL], df[EVENT_COL]
        rows.append(
            {
                "horizon_days": h,
                "events_by_h": int(((t <= h) & (e == 1)).sum()),
                "censored_before_h": int(((t < h) & (e == 0)).sum()),
                "at_risk_at_h": int((t >= h).sum()),
                "known_label_n": int(((t <= h) & (e == 1)).sum() + (t > h).sum()),
                "km_risk": round(1 - float(km.predict(h)), 3),
            }
        )
    return pd.DataFrame(rows).set_index("horizon_days")


def table_one(df: pd.DataFrame, by: str = EVENT_COL) -> pd.DataFrame:
    """Baseline characteristics by outcome with standardised mean differences (SMD).

    Continuous: median [IQR]; binary / categorical: n (%). |SMD| > 0.1 flags a
    meaningful imbalance (descriptive only, not a test).
    """
    groups = {g: d for g, d in df.groupby(by)}
    labels = {0: "No event", 1: "Event"}
    rows = []

    def smd_cont(a, b):
        s = np.sqrt((a.var() + b.var()) / 2)
        return (b.mean() - a.mean()) / s if s > 0 else 0.0

    def smd_prop(p0, p1):
        s = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 2)
        return (p1 - p0) / s if s > 0 else 0.0

    for col in CONTINUOUS:
        r = {"variable": f"{col} ({DATA_DICTIONARY[col][1]}), median [IQR]"}
        for g, d in groups.items():
            q = d[col].quantile([0.25, 0.5, 0.75])
            r[labels.get(g, g)] = f"{q[0.5]:.0f} [{q[0.25]:.0f}-{q[0.75]:.0f}]"
        q = df[col].quantile([0.25, 0.5, 0.75])
        r["Overall"] = f"{q[0.5]:.0f} [{q[0.25]:.0f}-{q[0.75]:.0f}]"
        r["SMD"] = round(smd_cont(groups[0][col].dropna(), groups[1][col].dropna()), 2)
        rows.append(r)

    binary = ["gender", "race", "homo", "drugs", "hemo", "symptom", "str2", "oprior", "z30"]
    names = {"gender": "male", "race": "non-white", "homo": "homosexual activity", "drugs": "IV drug use",
             "hemo": "haemophilia", "symptom": "symptomatic", "str2": "ARV-experienced",
             "oprior": "prior non-ZDV ARV", "z30": "ZDV in prior 30 days"}
    for col in binary:
        r = {"variable": f"{names[col]}, n (%)"}
        for g, d in groups.items():
            r[labels.get(g, g)] = f"{int(d[col].sum())} ({100 * d[col].mean():.0f}%)"
        r["Overall"] = f"{int(df[col].sum())} ({100 * df[col].mean():.0f}%)"
        r["SMD"] = round(smd_prop(groups[0][col].mean(), groups[1][col].mean()), 2)
        rows.append(r)

    for code, arm in ARM_LABELS.items():
        r = {"variable": f"arm {arm}, n (%)"}
        for g, d in groups.items():
            r[labels.get(g, g)] = f"{int((d['trt'] == code).sum())} ({100 * (d['trt'] == code).mean():.0f}%)"
        r["Overall"] = f"{int((df['trt'] == code).sum())} ({100 * (df['trt'] == code).mean():.0f}%)"
        r["SMD"] = round(smd_prop((groups[0]["trt"] == code).mean(), (groups[1]["trt"] == code).mean()), 2)
        rows.append(r)

    n = {labels.get(g, g): len(d) for g, d in groups.items()}
    out = pd.DataFrame(rows).set_index("variable")
    out.columns = [f"{c} (n={n[c]})" if c in n else (f"Overall (n={len(df)})" if c == "Overall" else c)
                   for c in out.columns]
    return out


def predictor_columns(df: pd.DataFrame) -> list[str]:
    """Columns allowed as predictors (everything not leaky, redundant or the id)."""
    drop = set(LEAKAGE_COLS) | set(REDUNDANT_COLS) | {ID_COL}
    return [c for c in df.columns if c not in drop]


def leakage_audit() -> pd.DataFrame:
    """Table of removed columns and why, for the Step 5 leakage audit."""
    rows = [(c, "leakage", r) for c, r in LEAKAGE_COLS.items()]
    rows += [(c, "redundant", r) for c, r in REDUNDANT_COLS.items()]
    return pd.DataFrame(rows, columns=["column", "type", "reason"])


# --------------------------------------------------------------------------
# One shared split + manifest
# --------------------------------------------------------------------------
def make_split(
    df: pd.DataFrame,
    seed: int,
    val_size: float = 0.2,
    test_size: float = 0.2,
    stratify_col: str = EVENT_COL,
) -> pd.Series:
    """Assign each subject to train / validation / test, stratified on the event.

    One row per subject in ACTG 175, so a row split is already patient-aware.
    Returns a Series indexed like ``df`` with values in {train, validation, test}.
    """
    idx = df.index.to_numpy()
    strat = df[stratify_col]
    dev_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=strat, random_state=seed
    )
    rel_val = val_size / (1 - test_size)
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=rel_val, stratify=strat.loc[dev_idx], random_state=seed
    )
    split = pd.Series("train", index=df.index, name="split")
    split.loc[val_idx] = "validation"
    split.loc[test_idx] = "test"
    return split


def save_split_manifest(
    df: pd.DataFrame, split: pd.Series, path: str | Path, seed: int, data_sha256: str
) -> str:
    """Write ``subject_id,split`` to CSV plus a JSON sidecar; return the manifest sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame({ID_COL: df[ID_COL].to_numpy(), "split": split.to_numpy()})
    manifest.to_csv(path, index=False)
    digest = sha256_file(path)
    meta = {
        "seed": seed,
        "data_sha256": data_sha256,
        "manifest_sha256": digest,
        "counts": manifest["split"].value_counts().to_dict(),
        "events": df.groupby(split.to_numpy())[EVENT_COL].sum().astype(int).to_dict(),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return digest


def load_split_manifest(path: str | Path, df: pd.DataFrame) -> pd.Series:
    """Reload a saved split and align it to ``df`` by subject id."""
    manifest = pd.read_csv(path)
    split = df[ID_COL].map(manifest.set_index(ID_COL)["split"]).rename("split")
    if split.isna().any():
        raise ValueError(f"{int(split.isna().sum())} subjects missing from the split manifest")
    return split


def split_summary(df: pd.DataFrame, split: pd.Series, horizons: list[int]) -> pd.DataFrame:
    """Size, events and label availability per split, plus an overlap check."""
    ids = {s: set(df.loc[split == s, ID_COL]) for s in split.unique()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not ids[a] & ids[b], f"subjects shared between {a} and {b}"
    rows = []
    for s in ["train", "validation", "test"]:
        d = df[split == s]
        r = {"split": s, "n": len(d), "events": int(d[EVENT_COL].sum()),
             "event_rate": round(d[EVENT_COL].mean(), 3)}
        for h in horizons:
            r[f"censored_before_{h}d"] = int(((d[TIME_COL] < h) & (d[EVENT_COL] == 0)).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("split")


# --------------------------------------------------------------------------
# One preprocessing pipeline (fitted on training data only, inside each model)
# --------------------------------------------------------------------------
def build_preprocessor(predictors: list[str], scale: bool = True):
    """ColumnTransformer shared by every model.

    - continuous: median imputation (cd40 has recoded missing values) + scaling
      (``scale=False`` for trees, so split thresholds stay in clinical units)
    - treatment arm: one-hot, ZDV (code 0) as the dropped reference
    - binary flags: most-frequent imputation, passed through as 0/1
    Fit it only on training data, as the first step of a model Pipeline.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cont = [c for c in CONTINUOUS if c in predictors]
    cat = [c for c in CATEGORICAL if c in predictors]
    binary = [c for c in predictors if c not in cont + cat]
    return ColumnTransformer(
        [
            ("cont", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler() if scale else "passthrough")]), cont),
            ("arm", OneHotEncoder(categories=[sorted(ARM_LABELS)], drop="first", sparse_output=False,
                                  handle_unknown="error"), cat),
            ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


# --------------------------------------------------------------------------
# Descriptive survival (Step 6)
# --------------------------------------------------------------------------
def rmst_with_ci(kmf, t: float) -> tuple[float, float, float]:
    """Restricted mean survival time up to ``t`` (area under the KM curve) with a 95% CI.

    Variance: Greenwood-type formula (Klein and Moeschberger), sum over event
    times t_i <= t of A_i^2 * d_i / (n_i * (n_i - d_i)), where A_i is the area
    under the KM curve between t_i and t.
    """
    times = kmf.survival_function_.index.to_numpy()
    grid = np.append(times[times < t], t)
    s_left = kmf.predict(grid[:-1]).to_numpy()
    areas = s_left * np.diff(grid)
    rmst = float(areas.sum())
    et = kmf.event_table
    et = et[(et.index > 0) & (et.index <= t) & (et["observed"] > 0)]
    var = 0.0
    for ti, row in et.iterrows():
        n, d = row["at_risk"], row["observed"]
        if n > d:
            var += areas[grid[:-1] >= ti].sum() ** 2 * d / (n * (n - d))
    se = float(np.sqrt(var))
    return rmst, rmst - 1.96 * se, rmst + 1.96 * se


def km_risk_with_ci(kmf, t: float) -> tuple[float, float, float]:
    """Absolute risk 1 - S(t) with its 95% CI from the KM confidence band."""
    s = float(kmf.predict(t))
    ci = kmf.confidence_interval_survival_function_
    ci_t = ci[ci.index <= t].iloc[-1]
    lo_s, hi_s = float(ci_t.iloc[0]), float(ci_t.iloc[1])
    return 1 - s, 1 - hi_s, 1 - lo_s


def km_summary(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Risk and RMST at each horizon for one group of subjects."""
    from lifelines import KaplanMeierFitter

    kmf = KaplanMeierFitter().fit(df[TIME_COL], df[EVENT_COL])
    rows = []
    for h in horizons:
        r, rlo, rhi = km_risk_with_ci(kmf, h)
        m, mlo, mhi = rmst_with_ci(kmf, h)
        rows.append({
            "horizon_days": h,
            "at_risk": int((df[TIME_COL] >= h).sum()),
            "risk (1 - KM)": f"{r:.1%} ({rlo:.1%} to {rhi:.1%})",
            "RMST days": f"{m:.0f} ({mlo:.0f} to {mhi:.0f})",
            "event-free days lost": f"{h - m:.0f}",
        })
    return pd.DataFrame(rows).set_index("horizon_days")


def group_survival_table(df: pd.DataFrame, col: str, labels: dict, horizon: int) -> pd.DataFrame:
    """n, events, risk and RMST at ``horizon`` per group, plus the log-rank p-value."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    rows = []
    for code, label in labels.items():
        d = df[df[col] == code]
        if len(d) == 0:
            continue
        kmf = KaplanMeierFitter().fit(d[TIME_COL], d[EVENT_COL])
        r, rlo, rhi = km_risk_with_ci(kmf, horizon)
        m, mlo, mhi = rmst_with_ci(kmf, horizon)
        rows.append({"variable": col, "group": label, "n": len(d), "events": int(d[EVENT_COL].sum()),
                     f"risk at {horizon} d": f"{r:.1%} ({rlo:.1%} to {rhi:.1%})",
                     f"RMST {horizon} d": f"{m:.0f} ({mlo:.0f} to {mhi:.0f})"})
    out = pd.DataFrame(rows)
    p = multivariate_logrank_test(df[TIME_COL], df[col], df[EVENT_COL]).p_value
    out["log-rank p"] = f"{p:.2g}"
    return out.set_index(["variable", "group"])


def plot_km_by_group(ax, df: pd.DataFrame, col: str, labels: dict, horizons=None, title=None):
    """Overlay KM curves (95% CI bands) for each group on one axis."""
    from lifelines import KaplanMeierFitter

    for code, label in labels.items():
        d = df[df[col] == code]
        if len(d):
            KaplanMeierFitter(label=f"{label} (n={len(d)})").fit(d[TIME_COL], d[EVENT_COL]).plot_survival_function(
                ax=ax, ci_show=True)
    for h in horizons or []:
        ax.axvline(h, color="grey", ls=":", lw=1)
    ax.set(xlabel="Days since randomisation", ylabel="Event-free probability", ylim=(0.5, 1.0),
           title=title or col)
    ax.legend(fontsize=8, loc="lower left")
    return ax


def cd4_group(cd4: pd.Series) -> pd.Series:
    """Baseline CD4 band: 0 = <250, 1 = 250-349, 2 = >=350 cells/mm3 (missing stays NaN)."""
    return pd.cut(cd4, [-np.inf, 250, 350, np.inf], right=False, labels=[0, 1, 2]).astype(float)


CD4_LABELS = {0: "CD4 <250", 1: "CD4 250-349", 2: "CD4 >=350"}


# --------------------------------------------------------------------------
# Cox models in clinical units (Step 7)
# --------------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402

# column -> (new name, divisor) so hazard ratios read "per clinical unit"
CLINICAL_UNITS = {
    "age": ("age_per_10y", 10),
    "wtkg": ("weight_per_10kg", 10),
    "karnof": ("karnofsky_per_10pts", 10),
    "preanti": ("prior_ARV_per_year", 365.25),
    "cd40": ("CD4_per_100", 100),
    "cd80": ("CD8_per_100", 100),
}


class ClinicalUnits(BaseEstimator, TransformerMixin):
    """Impute (median learned on fit data), rescale to clinical units, one-hot the arm.

    Used for Cox models so hazard ratios are per 10 years, per 100 CD4 cells, etc.
    Fitted on training data only, like every other preprocessing step.
    """

    def __init__(self, predictors: list[str] | None = None):
        self.predictors = predictors

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.predictors or list(X.columns)
        self.medians_ = X[[c for c in cols if c in CLINICAL_UNITS]].median()
        self.binary_modes_ = X[[c for c in cols if c not in CLINICAL_UNITS and c != "trt"]].mode().iloc[0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = self.predictors or list(X.columns)
        out = pd.DataFrame(index=X.index)
        for c in cols:
            if c in CLINICAL_UNITS:
                name, div = CLINICAL_UNITS[c]
                out[name] = X[c].fillna(self.medians_[c]) / div
            elif c == "trt":
                for code, arm in ARM_LABELS.items():
                    if code != 0:
                        out[f"arm_{arm}"] = (X[c] == code).astype(int)
            else:
                out[c] = X[c].fillna(self.binary_modes_[c]).astype(int)
        return out


def cox_risk_at(cph, X: pd.DataFrame, horizon: float) -> np.ndarray:
    """Predicted absolute risk 1 - S(horizon | x) from a fitted lifelines Cox model."""
    surv = cph.predict_survival_function(X, times=[horizon])
    return 1 - surv.T.iloc[:, 0].to_numpy()


def split_at(df: pd.DataFrame, cut: float, start_col="start", stop_col="stop") -> pd.DataFrame:
    """Episode-split survival data at ``cut`` days (counting-process format).

    Each subject gets one row for [0, min(time, cut)] and, if still at risk, one
    for [cut, time]; the event sits on the last row. ``late`` = 1 on the second row.
    """
    early = df.copy()
    early[start_col] = 0.0
    early[stop_col] = np.minimum(df[TIME_COL], cut)
    early[EVENT_COL] = np.where(df[TIME_COL] <= cut, df[EVENT_COL], 0)
    early["late"] = 0
    late = df[df[TIME_COL] > cut].copy()
    late[start_col] = float(cut)
    late[stop_col] = late[TIME_COL]
    late["late"] = 1
    return pd.concat([early, late]).sort_values([ID_COL, start_col]).reset_index(drop=True)


def hr_table(cph, title: str | None = None) -> pd.DataFrame:
    """Hazard ratios with 95% CI and p-value from a lifelines Cox model."""
    s = cph.summary
    out = pd.DataFrame({
        "HR": s["exp(coef)"], "95% CI low": s["exp(coef) lower 95%"],
        "95% CI high": s["exp(coef) upper 95%"], "p": s["p"],
    }).round(3)
    if title:
        out.columns = pd.MultiIndex.from_product([[title], out.columns])
    return out


def plt_ticker():
    import matplotlib.ticker as mticker

    return mticker


def plot_forest(ax, hr: pd.DataFrame, title="Multivariable Cox model"):
    """Forest plot of hazard ratios (log scale) with 95% CIs."""
    hr = hr.iloc[::-1]
    y = np.arange(len(hr))
    sig = (hr["95% CI low"] > 1) | (hr["95% CI high"] < 1)
    ax.errorbar(hr["HR"], y, xerr=[hr["HR"] - hr["95% CI low"], hr["95% CI high"] - hr["HR"]],
                fmt="none", ecolor="grey", capsize=2)
    ax.scatter(hr["HR"], y, c=np.where(sig, "C3", "C0"), zorder=3)
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ticks = [0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3]
    lo, hi = hr["95% CI low"].min(), hr["95% CI high"].max()
    ax.set_xticks([t for t in ticks if lo / 1.2 <= t <= hi * 1.2] or [1])
    ax.get_xaxis().set_major_formatter(plt_ticker().ScalarFormatter())
    ax.minorticks_off()
    ax.set_yticks(y, hr.index)
    ax.set(xlabel="Hazard ratio (log scale, 95% CI)", title=title)
    return ax


# --------------------------------------------------------------------------
# Fixed-horizon labels and metrics (Step 8)
# --------------------------------------------------------------------------
def fixed_horizon_labels(df: pd.DataFrame, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Binary label at ``horizon`` using no information after the horizon.

    - 1: event on or before the horizon
    - 0: followed beyond the horizon without the event
    - unknown (mask False): censored before the horizon -> excluded, never set to 0
    Returns (known mask, label for known rows).
    """
    t, e = df[TIME_COL], df[EVENT_COL]
    event = (t <= horizon) & (e == 1)
    known = event | (t > horizon)
    return known, event[known].astype(int)


def binary_metrics(y: np.ndarray, p: np.ndarray, base_rate: float) -> dict:
    """AUROC, AUPRC (vs prevalence), Brier score and Brier skill score vs ``base_rate``."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y, p = np.asarray(y), np.asarray(p)
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, np.full_like(p, base_rate, dtype=float))
    return {"n": len(y), "events": int(y.sum()), "prevalence": round(y.mean(), 3),
            "AUROC": round(roc_auc_score(y, p), 3), "AUPRC": round(average_precision_score(y, p), 3),
            "Brier": round(brier, 4), "BSS": round(1 - brier / brier_ref, 3)}


def leaf_rules(tree_pipeline) -> dict[int, str]:
    """Plain-language rule (path from the root) for every leaf of a fitted tree pipeline."""
    tree = tree_pipeline[-1].tree_
    names = list(tree_pipeline[:-1].get_feature_names_out())
    rules = {}

    def walk(node, conds):
        if tree.children_left[node] == -1:
            rules[node] = " AND ".join(conds) or "all subjects"
            return
        f, thr = names[tree.feature[node]], tree.threshold[node]
        walk(tree.children_left[node], conds + [f"{f} <= {thr:g}"])
        walk(tree.children_right[node], conds + [f"{f} > {thr:g}"])

    walk(0, [])
    return rules


def leaf_table(tree_pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """For each tree leaf: its rule, the risk learned on training data, and validation n, events, observed rate."""
    pre, tree = tree_pipeline[:-1], tree_pipeline[-1]
    leaves = tree.apply(pre.transform(X))
    value = tree.tree_.value[:, 0, :]
    pred = value[:, 1] / value.sum(axis=1)
    t = pd.DataFrame({"leaf": leaves, "y": y.to_numpy()}).groupby("leaf")["y"].agg(["size", "sum", "mean"])
    t.columns = ["validation n", "validation events", "observed rate"]
    t.insert(0, "predicted risk (train)", pred[t.index].round(3))
    t.insert(0, "rule", pd.Series(leaf_rules(tree_pipeline)).reindex(t.index))
    t["observed rate"] = t["observed rate"].round(3)
    return t.sort_values("predicted risk (train)", ascending=False)


# --------------------------------------------------------------------------
# Explanation (Step 9)
# --------------------------------------------------------------------------
# Clinically related inputs are shuffled together, so correlated measurements
# cannot hide each other's importance
PREDICTOR_GROUPS = {
    "treatment arm": ["trt"],
    "CD4 count": ["cd40"],
    "CD8 count": ["cd80"],
    "disease stage (symptoms, Karnofsky)": ["symptom", "karnof"],
    "treatment history (ARV, ZDV, duration)": ["str2", "z30", "preanti", "oprior"],
    "demographics (age, weight, gender, race)": ["age", "wtkg", "gender", "race"],
    "risk group (sex, drugs, haemophilia)": ["homo", "drugs", "hemo"],
}


def grouped_permutation_importance(predict_fn, X: pd.DataFrame, y, groups: dict, n_repeats: int = 30,
                                   seed: int = 0, metric=None) -> pd.DataFrame:
    """Drop in ``metric`` (default AUROC) when each group of columns is shuffled together (same row order)."""
    from sklearn.metrics import roc_auc_score

    metric = metric or roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = metric(y, predict_fn(X))
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - metric(y, predict_fn(Xp)))
        drops = np.array(drops)
        rows.append({"group": name, "mean AUROC drop": drops.mean(),
                     "2.5%": np.percentile(drops, 2.5), "97.5%": np.percentile(drops, 97.5)})
    out = pd.DataFrame(rows).set_index("group").sort_values("mean AUROC drop", ascending=False)
    out.attrs["baseline"] = base
    return out.round(4)


# --------------------------------------------------------------------------
# Discrimination and uncertainty (Step 10)
# --------------------------------------------------------------------------
def surv_array(df: pd.DataFrame):
    """scikit-survival structured array (event, time)."""
    from sksurv.util import Surv

    return Surv.from_arrays(df[EVENT_COL].astype(bool).to_numpy(), df[TIME_COL].to_numpy())


def survival_metrics(train_df: pd.DataFrame, eval_df: pd.DataFrame, risk_by_h: dict, lp: np.ndarray,
                     horizons: list[int]) -> pd.DataFrame:
    """Censoring-aware metrics for a survival model on ``eval_df``.

    - Harrell's and Uno's C-index (Uno: inverse-probability-of-censoring weighted, truncated at max horizon)
    - cumulative/dynamic time-dependent AUC at each horizon
    - IPCW Brier score at each horizon, and Brier skill score vs the KM (average-risk) baseline
    ``risk_by_h`` maps horizon -> predicted risk 1 - S(h | x); ``lp`` is the linear predictor (higher = riskier).
    """
    from lifelines import KaplanMeierFitter
    from sksurv.metrics import brier_score, concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc

    y_tr, y_ev = surv_array(train_df), surv_array(eval_df)
    harrell = concordance_index_censored(y_ev["event"], y_ev["time"], lp)[0]
    uno = concordance_index_ipcw(y_tr, y_ev, lp, tau=max(horizons))[0]
    km = KaplanMeierFitter().fit(train_df[TIME_COL], train_df[EVENT_COL])
    rows = []
    for h in horizons:
        auc, _ = cumulative_dynamic_auc(y_tr, y_ev, risk_by_h[h], [h])
        _, bs = brier_score(y_tr, y_ev, 1 - risk_by_h[h], [h])
        _, bs_km = brier_score(y_tr, y_ev, np.full(len(eval_df), float(km.predict(h))), [h])
        rows.append({"horizon (days)": h, "Harrell C": round(harrell, 3), "Uno C": round(uno, 3),
                     "time-dependent AUC": round(float(auc[0]), 3), "IPCW Brier": round(float(bs[0]), 4),
                     "KM-baseline Brier": round(float(bs_km[0]), 4),
                     "Brier skill score": round(1 - float(bs[0]) / float(bs_km[0]), 3)})
    return pd.DataFrame(rows).set_index("horizon (days)")


def paired_bootstrap(y, preds: dict, reference: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap of metric differences (model - reference) on the same patients.

    Each resample draws patients once and scores every model on that same resample.
    A 95% interval that crosses 0 is not evidence that one model is better.
    """
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    metrics = {"AUROC": roc_auc_score, "AUPRC": average_precision_score, "Brier": brier_score_loss}
    diffs = {(m, k): [] for m in preds if m != reference for k in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        ref = {k: f(y[idx], preds[reference][idx]) for k, f in metrics.items()}
        for m, p in preds.items():
            if m == reference:
                continue
            for k, f in metrics.items():
                diffs[(m, k)].append(f(y[idx], p[idx]) - ref[k])
    rows = []
    for (m, k), d in diffs.items():
        d = np.array(d)
        full = metrics[k](y, preds[m]) - metrics[k](y, preds[reference])
        lo, hi = np.percentile(d, [2.5, 97.5])
        better = (lo > 0) if k != "Brier" else (hi < 0)
        worse = (hi < 0) if k != "Brier" else (lo > 0)
        rows.append({"model": m, "metric": k, f"difference vs {reference}": round(full, 4),
                     "95% CI low": round(lo, 4), "95% CI high": round(hi, 4),
                     "verdict": "better" if better else ("worse" if worse else "no clear difference")})
    return pd.DataFrame(rows).set_index(["model", "metric"])


def bootstrap_ci(y, p, metric, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile 95% CI of ``metric(y, p)``."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(metric(y[idx], p[idx]))
    return float(metric(y, p)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------
# Calibration (Step 11)
# --------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_summary(y, p) -> dict:
    """Calibration-in-the-large, calibration slope (logistic recalibration) and ECE (10 quantile bins)."""
    import statsmodels.api as sm

    y, p = np.asarray(y), np.asarray(p)
    fit = sm.GLM(y, sm.add_constant(_logit(p)), family=sm.families.Binomial()).fit()
    slope = float(fit.params[1])
    lo, hi = fit.conf_int()[1]
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    ece = float((d["n"] * (d["y"] - d["p"]).abs()).sum() / d["n"].sum())
    return {"mean predicted": round(p.mean(), 3), "observed rate": round(y.mean(), 3),
            "calibration-in-the-large": round(y.mean() - p.mean(), 3),
            "calibration slope": round(slope, 2), "slope 95% CI": f"{lo:.2f} to {hi:.2f}", "ECE": round(ece, 3)}


def reliability_table(y, p, n_bins: int = 5) -> pd.DataFrame:
    """Observed vs predicted risk per quantile bin, with Wilson 95% CI for the observed rate."""
    from statsmodels.stats.proportion import proportion_confint

    y, p = np.asarray(y), np.asarray(p)
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    rows = []
    for b in sorted(np.unique(bins)):
        m = bins == b
        lo, hi = proportion_confint(y[m].sum(), m.sum(), method="wilson")
        rows.append({"bin": int(b) + 1, "n": int(m.sum()), "events": int(y[m].sum()),
                     "mean predicted": p[m].mean(), "observed": y[m].mean(), "CI low": lo, "CI high": hi})
    return pd.DataFrame(rows).set_index("bin")


def plot_reliability(ax, tables: dict, title: str):
    """Reliability diagram: observed rate (Wilson 95% CI) against mean predicted risk per bin."""
    lim = max(max(t["CI high"].max(), t["mean predicted"].max()) for t in tables.values()) * 1.05
    ax.plot([0, lim], [0, lim], color="black", ls="--", lw=1, label="perfect calibration")
    for i, (name, t) in enumerate(tables.items()):
        ax.errorbar(t["mean predicted"] + i * 0.004, t["observed"],
                    yerr=[t["observed"] - t["CI low"], t["CI high"] - t["observed"]],
                    fmt="o-", capsize=3, label=name)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted risk", ylabel="Observed rate (95% CI)", title=title)
    ax.legend(fontsize=8)
    return ax


class PlattRecalibrator:
    """Logistic recalibration of a risk score: p' = sigmoid(a + b * logit(p)). Fit on validation only."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression

        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), np.asarray(y))
        return self

    def transform(self, p):
        return self.lr_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def cv_recalibration_gain(y, p, n_splits: int = 5, seed: int = 0) -> dict:
    """Does Platt recalibration help? Fit on 4/5 of validation, score on the held-out 1/5, repeat.

    Returns pooled out-of-fold Brier score before and after; recalibration is kept only if it lowers it.
    """
    from sklearn.metrics import brier_score_loss
    from sklearn.model_selection import StratifiedKFold

    y, p = np.asarray(y), np.asarray(p)
    out = np.empty_like(p, dtype=float)
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(p, y):
        out[te] = PlattRecalibrator().fit(p[tr], y[tr]).transform(p[te])
    before, after = brier_score_loss(y, p), brier_score_loss(y, out)
    return {"Brier before": round(before, 4), "Brier after (out-of-fold)": round(after, 4),
            "keep recalibration": bool(after < before)}


# --------------------------------------------------------------------------
# Decisions (Step 12)
# --------------------------------------------------------------------------
def net_benefit(y, p, thresholds) -> np.ndarray:
    """Net benefit = TP/n - FP/n * pt/(1-pt) at each threshold probability pt."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    out = []
    for pt in thresholds:
        flag = p >= pt
        tp, fp = (flag & (y == 1)).sum(), (flag & (y == 0)).sum()
        out.append(tp / n - fp / n * pt / (1 - pt))
    return np.array(out)


def decision_curve(y, preds: dict, thresholds) -> pd.DataFrame:
    """Net benefit of each model, 'monitor everyone' and 'monitor no one' across thresholds."""
    y = np.asarray(y)
    prev = y.mean()
    d = {"monitor no one": np.zeros(len(thresholds)),
         "monitor everyone": np.array([prev - (1 - prev) * pt / (1 - pt) for pt in thresholds])}
    for name, p in preds.items():
        d[name] = net_benefit(y, p, thresholds)
    return pd.DataFrame(d, index=pd.Index(np.round(thresholds, 3), name="threshold"))


def workload(y, p, threshold: float, per: int = 100) -> dict:
    """Alerts, failures found and missed per ``per`` patients at a threshold, plus PPV and sensitivity."""
    y, p = np.asarray(y), np.asarray(p)
    flag = p >= threshold
    n = len(y)
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    return {"threshold": round(threshold, 3), f"alerts per {per}": round(per * flag.mean(), 1),
            f"failures found per {per}": round(per * tp / n, 1), f"failures missed per {per}": round(per * fn / n, 1),
            "sensitivity": round(tp / max(tp + fn, 1), 3), "PPV": round(tp / max(tp + fp, 1), 3),
            "alerts per failure found": round(flag.sum() / max(tp, 1), 1)}


# --------------------------------------------------------------------------
# Subgroups (Step 13)
# --------------------------------------------------------------------------
def subgroup_report(df: pd.DataFrame, y, p, threshold: float, groups: dict, min_events: int = 10) -> pd.DataFrame:
    """Per subgroup: n, events, observed vs predicted risk, AUROC, sensitivity and alert rate at the threshold.

    Groups with fewer than ``min_events`` events are flagged as too small to judge, never as fair.
    """
    from sklearn.metrics import roc_auc_score
    from statsmodels.stats.proportion import proportion_confint

    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for col, labels in groups.items():
        for code, label in labels.items():
            m = (df[col] == code).to_numpy()
            if m.sum() == 0:
                continue
            ys, ps = y[m], p[m]
            ev = int(ys.sum())
            flag = ps >= threshold
            lo, hi = proportion_confint(ev, m.sum(), method="wilson")
            rows.append({
                "variable": col, "group": label, "n": int(m.sum()), "events": ev,
                "observed (95% CI)": f"{ys.mean():.1%} ({lo:.1%}-{hi:.1%})",
                "mean predicted": f"{ps.mean():.1%}",
                "AUROC": round(roc_auc_score(ys, ps), 3) if 0 < ev < m.sum() else np.nan,
                "sensitivity": round((flag & (ys == 1)).sum() / ev, 2) if ev else np.nan,
                "alerts per 100": round(100 * flag.mean(), 1),
                "flag": "too few events to judge" if ev < min_events else "",
            })
    return pd.DataFrame(rows).set_index(["variable", "group"])


# --------------------------------------------------------------------------
# Saving the final model (Step 14)
# --------------------------------------------------------------------------
class SavedRiskModel:
    """Self-contained final model: preprocessing + Cox model + optional recalibration + agreed threshold.

    ``predict_risk(X_raw)`` returns the probability of failure by ``horizon`` days for raw predictor rows.
    """

    def __init__(self, preprocessor, cox, horizon, threshold, recalibrator=None, metadata=None):
        self.preprocessor, self.cox, self.horizon = preprocessor, cox, horizon
        self.threshold, self.recalibrator, self.metadata = threshold, recalibrator, metadata or {}

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        p = cox_risk_at(self.cox, self.preprocessor.transform(X), self.horizon)
        return self.recalibrator.transform(p) if self.recalibrator is not None else p

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_risk(X) >= self.threshold


# --------------------------------------------------------------------------
# Revision additions: PH remedy for prediction, IPCW, subgroup trade-offs,
# placeholder scan (Steps 3, 7.5, 9.5, 10.3, 12.3, 13.1, 14.5, 15)
# --------------------------------------------------------------------------
def out_of_range_counts(df: pd.DataFrame, col: str, low: float, high: float) -> pd.Series:
    """How many subjects fall below / inside / above a screening range (e.g. CD4 200-500 at trial entry)."""
    v = df[col]
    return pd.Series({f"{col} < {low}": int((v < low).sum()),
                      f"{low} <= {col} <= {high}": int(v.between(low, high).sum()),
                      f"{col} > {high}": int((v > high).sum()),
                      "missing": int(v.isna().sum())}, name="subjects")


def piecewise_cox_risk(ctv, ep_train: pd.DataFrame, X_new: pd.DataFrame, var: str, inter: str,
                       cut: float, horizon: float) -> np.ndarray:
    """Absolute risk by ``horizon`` from a Cox model whose ``var`` effect changes at ``cut`` days.

    ``ctv`` is a lifelines CoxTimeVaryingFitter fitted on episode-split training data ``ep_train``
    (from ``split_at``) with the interaction column ``inter`` = var x (time > cut). The Breslow baseline
    hazard is recomputed here from the uncentred linear predictor so that prediction is self-consistent.
    Returns 1 - exp(-H(horizon | x)) for each row of ``X_new`` (clinical units, no interaction column).
    """
    b = ctv.params_
    cols = list(b.index)
    eta_ep = ep_train[cols].to_numpy() @ b.to_numpy()
    start, stop = ep_train["start"].to_numpy(), ep_train["stop"].to_numpy()
    ev = ep_train[EVENT_COL].to_numpy() == 1
    times = np.unique(stop[ev & (stop <= horizon)])
    dH0 = np.array([ev[stop == t].sum() / np.exp(eta_ep[(start < t) & (stop >= t)]).sum() for t in times])
    base_cols = [c for c in cols if c != inter]
    eta_early = X_new[base_cols].to_numpy() @ b[base_cols].to_numpy()
    eta_late = eta_early + X_new[var].to_numpy() * b[inter]
    H = np.exp(eta_early)[:, None] * dH0[times <= cut].sum() + np.exp(eta_late)[:, None] * dH0[times > cut].sum()
    return 1 - np.exp(-H[:, 0])


def ipcw_weights(train_df: pd.DataFrame, eval_df: pd.DataFrame, horizon: float) -> pd.Series:
    """Inverse-probability-of-censoring weights for fixed-horizon labels.

    Patients with a known label get weight 1 / G(min(T, horizon)), where G is the Kaplan-Meier
    estimate of *remaining uncensored*, fitted on the training set. Patients censored before the
    horizon get weight 0 (they are excluded, but the others are up-weighted to represent them).
    """
    from lifelines import KaplanMeierFitter

    km_c = KaplanMeierFitter().fit(train_df[TIME_COL], 1 - train_df[EVENT_COL])
    known, _ = fixed_horizon_labels(eval_df, horizon)
    t_eval = np.minimum(eval_df[TIME_COL], horizon)
    # G evaluated just before the event time for events, at the horizon for survivors
    g = km_c.survival_function_at_times(np.where(eval_df[TIME_COL] <= horizon, t_eval - 1e-6, horizon)).to_numpy()
    w = np.where(known, 1 / np.clip(g, 1e-3, None), 0.0)
    return pd.Series(w, index=eval_df.index)


def sensitivity_gaps(sub: pd.DataFrame, overall_sens: float, min_events: int = 10, gap: float = 0.10) -> pd.DataFrame:
    """Subgroups whose sensitivity is more than ``gap`` below the overall value (success criterion 4)."""
    out = sub[["n", "events", "sensitivity", "alerts per 100"]].copy()
    out["gap vs overall (points)"] = (100 * (out["sensitivity"] - overall_sens)).round(0)
    out["judgeable"] = out["events"] >= min_events
    out["breach (> 10 points below)"] = out["judgeable"] & (out["sensitivity"] < overall_sens - gap)
    return out


def gap_mitigation_tradeoff(y, p, group_mask, threshold: float, per: int = 100) -> dict:
    """Cost of closing one group's sensitivity gap with a group-specific threshold.

    Starting point: one threshold for everyone (``threshold``), which uses the available alerts.
    A. Lower the group's threshold until its sensitivity reaches the overall value and keep everyone
       else at ``threshold``: how many extra alerts (capacity overrun) and failures found?
    B. Same group threshold, but raise everyone else's threshold so the total number of alerts stays
       the same: how many failures are caught overall compared with the single threshold?
    """
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(group_mask, bool)
    n = len(y)
    base_flag = p >= threshold
    k = int(base_flag.sum())
    overall_sens = (base_flag & (y == 1)).sum() / y.sum()
    group_sens = (base_flag[g] & (y[g] == 1)).sum() / max(y[g].sum(), 1)
    cand = np.sort(np.unique(p[g]))[::-1]
    t_g = next((t for t in cand if ((p[g] >= t) & (y[g] == 1)).sum() / max(y[g].sum(), 1) >= overall_sens), cand[-1])
    t_g = min(t_g, threshold)
    flag_a = np.where(g, p >= t_g, base_flag)
    n_g_alerts = int((p[g] >= t_g).sum())
    rest = np.sort(p[~g])[::-1]
    k_rest = max(k - n_g_alerts, 0)
    t_rest = rest[k_rest - 1] if k_rest > 0 else np.inf
    flag_b = np.where(g, p >= t_g, p >= t_rest)
    found = lambda f: round(per * (f & (y == 1)).sum() / n, 1)
    return {"group n (events)": f"{int(g.sum())} ({int(y[g].sum())})",
            "group sensitivity now": round(group_sens, 2), "overall sensitivity now": round(overall_sens, 2),
            "group threshold needed": round(float(t_g), 3),
            "single threshold: alerts per 100": round(per * base_flag.mean(), 1),
            "single threshold: failures found per 100": found(base_flag),
            "A: alerts per 100 (capacity overrun)": round(per * flag_a.mean(), 1),
            "A: failures found per 100": found(flag_a),
            "B: threshold for everyone else": round(float(t_rest), 3),
            "B: alerts per 100 (capacity kept)": round(per * flag_b.mean(), 1),
            "B: failures found per 100": found(flag_b)}


PLACEHOLDER_PATTERN = r"TODO|TBD|X/Y/Z|\?\?\?|<model name>|\be\.g\. v1\.0|Group number, names|lorem"


def placeholder_hits(text: str) -> list[str]:
    """Lines of a document that still contain template placeholders."""
    import re

    return [line.strip() for line in text.splitlines() if re.search(PLACEHOLDER_PATTERN, line)]


# --------------------------------------------------------------------------
# Revision v3 additions: baselines, landmarking, pseudo-external validation,
# censoring tipping point, decision-curve uncertainty, staff workload, run log
# --------------------------------------------------------------------------
def sentinel_scan(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Look for typical 'unknown' codes: negative values, 99/999/9999, and non-0/1 values in binary flags."""
    cols = cols or [c for c in df.columns if c != ID_COL]
    rows = []
    for c in cols:
        v = df[c]
        binary = set(v.dropna().unique()) <= {0, 1}
        rows.append({"column": c, "negative values": int((v < 0).sum()),
                     "999 or 9999": int(v.isin([999, 9999]).sum()),
                     "exactly 99 (check plausibility)": int((v == 99).sum()),
                     "binary flag": binary, "missing (NaN)": int(v.isna().sum())})
    return pd.DataFrame(rows).set_index("column")


def rmst_difference_bootstrap(df: pd.DataFrame, col: str, labels: dict, ref_code, horizon: float,
                              n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """RMST (days, up to ``horizon``) of each group minus the reference group, with a bootstrap 95% CI."""
    from lifelines import KaplanMeierFitter
    from lifelines.utils import restricted_mean_survival_time

    def rmst(d):
        return restricted_mean_survival_time(KaplanMeierFitter().fit(d[TIME_COL], d[EVENT_COL]), t=horizon)

    rng = np.random.default_rng(seed)
    out = []
    for code, lab in labels.items():
        if code == ref_code:
            continue
        g, r = df[df[col] == code], df[df[col] == ref_code]
        point = rmst(g) - rmst(r)
        boots = [rmst(g.iloc[rng.integers(0, len(g), len(g))]) - rmst(r.iloc[rng.integers(0, len(r), len(r))])
                 for _ in range(n_boot)]
        out.append({"group": lab, f"RMST difference vs {labels[ref_code]} (days)": round(point, 1),
                    "95% CI low": round(np.percentile(boots, 2.5), 1), "95% CI high": round(np.percentile(boots, 97.5), 1)})
    return pd.DataFrame(out).set_index("group")


def split_at_many(df: pd.DataFrame, cuts: list[float], start_col="start", stop_col="stop") -> pd.DataFrame:
    """Episode-split at several cut points; adds ``period`` = 0, 1, ... for [0,c1], (c1,c2], ..."""
    edges = [0.0] + list(cuts) + [np.inf]
    parts = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        d = df[df[TIME_COL] > a].copy()
        d[start_col] = a
        d[stop_col] = np.minimum(d[TIME_COL], b)
        d[EVENT_COL] = np.where(d[TIME_COL] <= b, d[EVENT_COL], 0)
        d["period"] = k
        parts.append(d)
    return pd.concat(parts).sort_values([ID_COL, start_col]).reset_index(drop=True)


def hr_by_period(ctv, var: str, n_periods: int) -> pd.DataFrame:
    """Hazard ratio of ``var`` in each period from a model with var x period-indicator interactions."""
    b = ctv.params_
    V = pd.DataFrame(np.asarray(ctv.variance_matrix_), index=b.index, columns=b.index)
    rows = []
    for k in range(n_periods):
        names = [var] + ([f"{var}_x_p{k}"] if k > 0 else [])
        w = pd.Series(1.0, index=names)
        est = float(b[names].sum())
        se = float(np.sqrt(w @ V.loc[names, names] @ w))
        rows.append({"period": k, "HR": np.exp(est), "95% CI low": np.exp(est - 1.96 * se), "95% CI high": np.exp(est + 1.96 * se)})
    return pd.DataFrame(rows).set_index("period")


def conditional_cox_risk(cph, X: pd.DataFrame, landmark: float, horizon: float) -> np.ndarray:
    """P(T <= horizon | T > landmark, x) = 1 - S(horizon|x) / S(landmark|x) from a day-0 Cox model."""
    s = cph.predict_survival_function(X, times=[landmark, horizon]).T.to_numpy()
    return 1 - s[:, 1] / s[:, 0]


def rule_strategy(y, flag, per: int = 100) -> dict:
    """Workload of a yes/no rule (e.g. CD4 < 250), in the same format as ``workload``."""
    return workload(y, np.asarray(flag, float), 0.5, per=per) | {"threshold": "rule"}


def capacity_curve(y, score, capacities, per: int = 100, higher_is_riskier: bool = True) -> pd.DataFrame:
    """Failures found per ``per`` patients when the top-k% by score are flagged, for each capacity k."""
    y, s = np.asarray(y), np.asarray(score, float) * (1 if higher_is_riskier else -1)
    n, order = len(y), np.argsort(-s, kind="stable")
    rows = []
    for cap in capacities:
        k = int(round(n * cap / 100))
        flag = np.zeros(n, bool)
        flag[order[:k]] = True
        rows.append({"alerts per 100": round(per * k / n, 1), "failures found per 100": round(per * (flag & (y == 1)).sum() / n, 2),
                     "sensitivity": round((flag & (y == 1)).sum() / y.sum(), 3)})
    return pd.DataFrame(rows, index=pd.Index(list(capacities), name="capacity per 100"))


def net_benefit_bootstrap(y, strategies: dict, thresholds, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Net benefit with a percentile 95% band. ``strategies`` maps name -> risk score, or name -> ('flag', bool array)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    def nb(yy, s, pt):
        if isinstance(s, tuple):
            flag = s[1]
        else:
            flag = s >= pt
        n = len(yy)
        return (flag & (yy == 1)).sum() / n - (flag & (yy == 0)).sum() / n * pt / (1 - pt)

    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for name, s in strategies.items():
        for pt in thresholds:
            point = nb(y, s, pt)
            bs = [nb(y[i], (s[0], s[1][i]) if isinstance(s, tuple) else s[i], pt) for i in idx]
            rows.append({"strategy": name, "threshold": round(pt, 2), "net benefit": point,
                         "95% low": np.percentile(bs, 2.5), "95% high": np.percentile(bs, 97.5)})
    return pd.DataFrame(rows)


def censoring_tipping_point(train_df, eval_df, scores: dict, threshold_scores: dict, thresholds: dict,
                            horizon: float, factors=(1, 2, 3, 5), n_draws: int = 500, seed: int = 0) -> pd.DataFrame:
    """Informative-censoring scenarios for patients censored before ``horizon``.

    Their probability of failing between censoring and the horizon is taken from the training Kaplan-Meier
    curve (model-free, so no model is favoured), then made k times riskier: q_k = 1 - (1 - q)^k.
    Outcomes are drawn ``n_draws`` times; known outcomes stay as observed. ``scores`` hold each model's risk for
    ALL eval patients; flags use ``thresholds`` (fixed, from the main analysis).
    """
    from lifelines import KaplanMeierFitter
    from sklearn.metrics import roc_auc_score

    km = KaplanMeierFitter().fit(train_df[TIME_COL], train_df[EVENT_COL])
    t, e = eval_df[TIME_COL].to_numpy(), eval_df[EVENT_COL].to_numpy()
    known = (t > horizon) | (e == 1) & (t <= horizon)
    y_obs = ((e == 1) & (t <= horizon)).astype(int)
    cens = ~known
    s_c = km.survival_function_at_times(t[cens]).to_numpy()
    q = 1 - km.predict(horizon) / np.clip(s_c, 1e-6, None)
    rng = np.random.default_rng(seed)
    rows = []
    for k in factors:
        qk = 1 - (1 - q) ** k
        res = {f"AUROC {n}": [] for n in scores} | {f"found per 100 {n}": [] for n in thresholds} | {"2-year failure rate": []}
        for _ in range(n_draws):
            y = y_obs.copy()
            y[cens] = rng.random(cens.sum()) < qk
            res["2-year failure rate"].append(y.mean())
            for n, s in scores.items():
                res[f"AUROC {n}"].append(roc_auc_score(y, s))
            for n, thr in thresholds.items():
                flag = threshold_scores[n] >= thr
                res[f"found per 100 {n}"].append(100 * (flag & (y == 1)).sum() / len(y))
        rows.append({"censored fail k times as often": k, "censored patients": int(cens.sum()),
                     **{key: f"{np.mean(v):.3f} ({np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f})"
                        for key, v in res.items()}})
    return pd.DataFrame(rows).set_index("censored fail k times as often")


def recalibration_hierarchy(y, p, threshold: float, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """External-set recalibration options, cross-fitted (fit on 4/5, apply to 1/5):
    none, intercept only (logit shift), logistic (intercept + slope), isotonic.
    Reports Brier, calibration summary and the decision impact at a FIXED threshold."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from scipy.optimize import brentq

    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    lp = _logit(p)
    out = {k: np.zeros(len(y)) for k in ["none", "intercept only", "intercept + slope", "isotonic"]}
    out["none"] = p
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(lp, y):
        # intercept only: shift a so mean predicted equals observed rate on the fitting folds
        a = brentq(lambda a: (1 / (1 + np.exp(-(lp[tr] + a)))).mean() - y[tr].mean(), -10, 10)
        out["intercept only"][te] = 1 / (1 + np.exp(-(lp[te] + a)))
        lr = LogisticRegression(C=1e6).fit(lp[tr].reshape(-1, 1), y[tr])
        out["intercept + slope"][te] = lr.predict_proba(lp[te].reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p[tr], y[tr])
        out["isotonic"][te] = iso.predict(p[te])
    rows = []
    for name, q in out.items():
        c = calibration_summary(y, q)
        w = workload(y, q, threshold)
        rows.append({"recalibration": name, "AUROC": round(roc_auc_score(y, q), 3), "Brier": round(brier_score_loss(y, q), 4),
                     "mean predicted": c["mean predicted"], "observed": c["observed rate"],
                     "calibration slope": c["calibration slope"], "ECE": c["ECE"],
                     "alerts per 100": w["alerts per 100"], "failures found per 100": w["failures found per 100"],
                     "failures missed per 100": w["failures missed per 100"]})
    return pd.DataFrame(rows).set_index("recalibration")


def staff_workload(alerts_per_100: float, found_per_100: float, weeks: int = 104, standard_every: int = 12,
                   intensified_every: int = 4, minutes_per_visit: float = 20, per: int = 1000) -> dict:
    """Translate alerts into extra monitoring visits and staff hours per ``per`` patients over ``weeks``."""
    extra_visits_per_alert = weeks / intensified_every - weeks / standard_every
    alerts = alerts_per_100 * per / 100
    visits = alerts * extra_visits_per_alert
    return {f"alerts per {per} patients": round(alerts),
            f"failures found per {per}": round(found_per_100 * per / 100),
            "extra visits per flagged patient": round(extra_visits_per_alert, 1),
            f"extra visits per {per} patients": round(visits),
            f"extra staff hours per {per} patients": round(visits * minutes_per_visit / 60),
            "extra visits per failure found": round(visits / max(found_per_100 * per / 100, 1), 1)}


class RunLog:
    """Lightweight experiment tracking: every logged run gets the data, split and environment fingerprints,
    and the whole log is written once (overwritten) as JSON lines and CSV at the end of the notebook."""

    def __init__(self, path: str | Path, **base):
        self.path, self.base, self.runs = Path(path), base, []

    def log(self, step: str, name: str, **metrics):
        self.runs.append({"step": step, "run": name, **self.base,
                          **{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in metrics.items()}})

    def save(self) -> pd.DataFrame:
        import json

        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text("\n".join(json.dumps(r, default=str) for r in self.runs) + "\n", encoding="utf-8")
        table = pd.DataFrame(self.runs)
        table.to_csv(self.path.with_suffix(".csv"), index=False)
        return table
