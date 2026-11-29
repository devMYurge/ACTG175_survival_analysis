# ACTG 175 survival analysis: time to HIV treatment failure

AI for Healthcare (AI4HC) final group project. Survival analysis and fixed-horizon risk prediction of HIV disease progression or death in the AIDS Clinical Trials Group Study 175 (ACTG 175).

> **Disclaimer:** coursework on a 1990s randomised trial. Not validated for clinical use; modern antiretroviral therapy makes the model clinically obsolete without revalidation.

## Introduction and purpose

_TODO (Step 1):_ motivation, clinical question, the decision the model supports, intended users, success criteria.

## Project structure

| Path | Role |
|---|---|
| `ACTG175_survival_analysis.ipynb` | Main notebook, Steps 1 to 15 |
| `utils.py` | Reusable helpers: checksums, loading and recoding, leakage audit, split and manifest (extend with plots and metrics) |
| `MODEL_CARD.md` | Model card for the final model (Step 15) |
| `environment.yml` | Conda environment with pinned versions |
| `data/ACTG175.csv` (+ `.sha256`) | Source data and its checksum |
| `splits/` | Saved train / validation / test manifest |
| `models/` | Saved final pipeline |
| `figures/` | Figures used in the slides |
| `CONTRIBUTING.md` | Branching, notebook rules and step ownership |

## Install and environment

```bash
conda env create -f environment.yml
conda activate actg175_survival
python -m ipykernel install --user --name actg175_survival
nbstripout --install
```

Python 3.11; key packages: lifelines 0.29, scikit-survival 0.24, scikit-learn 1.6, shap 0.46 (full pins in `environment.yml`).

## Quickstart

```bash
conda activate actg175_survival
jupyter lab
```

Open `ACTG175_survival_analysis.ipynb`, select the `actg175_survival` kernel, then *Restart kernel and run all*.

## Data description

| Item | Value |
|---|---|
| Source | ACTG 175 (Hammer et al., *NEJM* 1996), UCI Machine Learning Repository dataset 890 |
| Cohort | 2,139 HIV-infected adults (and 26 adolescents) with CD4 200 to 500 cells/mm³, randomised 1991 to 1992 to ZDV, ZDV+ddI, ZDV+zalcitabine or ddI |
| Time origin | Randomisation (day 0) |
| Event (`cid` = 1) | Composite: ≥50% CD4 decline, AIDS-defining event, or death. 521 events (24.4%) |
| End of follow-up without event | Censoring (end of study or loss to follow-up). No competing event: death is part of the composite |
| Follow-up (`time`) | Days, 14 to 1,231 |
| Predictors | Baseline only: demographics, history, Karnofsky score, CD4/CD8 at baseline, treatment arm |
| Excluded | `cd420`, `cd820`, `offtrt` (post-baseline), `zprior` (constant), `treat`, `strat` (redundant) |
| Caveats | _TODO:_ see limitations in Step 1 and the model card |

## Model evaluation

_TODO (Steps 10 to 14):_ metrics, calibration, threshold and its trade-offs.

## Reproducibility

| Item | Value |
|---|---|
| Random seed | _set in the Step 2 configuration cell_ |
| Data sha256 | `efa9781d9c06a7a105085219986a66ed8df44761a82306529e099e387f8c7d33` |
| Split manifest | `splits/split_manifest.csv` (sha256 in `splits/split_manifest.json`) |
| Saved model | `models/final_model.joblib` _(Step 14)_ |

## Team

_TODO:_ names and roles (see `CONTRIBUTING.md`).
