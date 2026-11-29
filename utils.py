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
def build_preprocessor(predictors: list[str]):
    """ColumnTransformer shared by every model.

    - continuous: median imputation (cd40 has recoded missing values) + scaling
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
                               ("scale", StandardScaler())]), cont),
            ("arm", OneHotEncoder(categories=[sorted(ARM_LABELS)], drop="first", sparse_output=False,
                                  handle_unknown="error"), cat),
            ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
