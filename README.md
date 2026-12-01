# ACTG 175 survival analysis: time to HIV treatment failure

AI for Healthcare (AI4HC) final group project. Survival analysis and fixed-horizon risk prediction of HIV disease progression or death in the AIDS Clinical Trials Group Study 175 (ACTG 175).

> **Disclaimer:** coursework on a 1990s randomised trial. Not validated for clinical use; modern antiretroviral therapy makes the model clinically obsolete without revalidation.

## Introduction and purpose

- **Motivation:** in HIV care, a few patients fail treatment early (CD4 decline, AIDS-defining event or death), and clinics can only intensify monitoring for some of them. We ask whether baseline information can tell the clinic who to prioritise.
- **Clinical question:** at the start of antiretroviral therapy, which adults with HIV and CD4 200 to 500 cells/mm³ are at high risk of treatment failure within 2 years?
- **Decision supported:** flag patients for intensified monitoring (CD4 every 4 weeks instead of 12, adherence counselling, early regimen review), with an assumed capacity of 20 slots per 100 patients. The model never decides to withhold or change treatment.
- **Intended users:** HIV clinicians and nurse case managers, with the clinic manager who plans capacity.
- **Success criteria:** ranking at least as good as a reference Cox model; calibration slope within 0.8 to 1.2; positive net benefit over "monitor everyone" and "monitor no one"; no subgroup with sensitivity more than 10 points below the overall value without a documented mitigation (Step 1).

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

Final model: **Cox proportional hazards on 16 baseline predictors**, 2-year horizon with no recalibration. The test set opened once in Step 14 (383 patients with a known 2-year outcome, 67 failures).
 
| Metric (2 years) | Value (95% CI) |
|---|---|
| AUROC | 0.749 (0.685 to 0.808) |
| AUPRC (prevalence 0.175) | 0.390 (0.291 to 0.502) |
| Brier score / skill score | 0.1289 (0.1069 to 0.1521) / 0.108 |
| Harrell's C / Uno's C (423 patients) | 0.695 (0.645 to 0.745) / 0.729 |
| Calibration | predicted 17.7% vs observed 17.5%, slope 1.08 (0.72 to 1.44) |
 
- **Model comparison:** logistic regression is indistinguishable (AUROC +0.003, CI −0.014 to 0.022); random forest and decision tree are worse. We keep the Cox model: it is simpler, handles censoring and gives hazard ratios.
- **Decision threshold:** predicted 2-year risk ≥ 0.256, which flags 20 per 100 patients (the assumed capacity). It was fixed on validation before the test set was opened.
- **Trade-offs at the threshold (per 100 patients):** 19.8 alerts, 7.8 failures found, 9.7 missed (sensitivity 0.45, PPV 0.40, 2.5 alerts per failure found). The alert catches fewer than half of the failures, so it adds to routine CD4 monitoring and cannot replace it.
- **Subgroups:** women (6 events) and ZDV+zalcitabine (9 events) are too small to judge; sensitivity is lower under age 40 (0.34) and with IV drug use (0.30). Details in Step 13 and `MODEL_CARD.md`.
## Reproducibility

| Item | Value |
|---|---|
| Random seed | _set in the Step 2 configuration cell_ |
| Data sha256 | `efa9781d9c06a7a105085219986a66ed8df44761a82306529e099e387f8c7d33` |
| Split manifest | `splits/split_manifest.csv` (sha256 in `splits/split_manifest.json`) |
| Saved model | `models/final_model.joblib` _(Step 14)_ |

## Team

Group 4: Gonzalo Jimenez, Maxim Khodzhaev, David Velasco and Miguel Yu
