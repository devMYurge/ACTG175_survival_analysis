# ACTG 175 survival analysis: time to HIV treatment failure

AI for Healthcare (AI4HC) final group project, Group 4. Survival analysis and fixed-horizon risk prediction of HIV treatment failure (disease progression or death) in the AIDS Clinical Trials Group Study 175 (ACTG 175).

> **Disclaimer:** coursework on a 1990s randomised trial. Not validated for clinical use; modern antiretroviral therapy makes the model clinically obsolete without revalidation.

## Introduction and purpose

- **Motivation:** in HIV care, some patients fail treatment within two years (CD4 decline, AIDS-defining event or death), and clinics can only intensify monitoring for some of them. We ask whether information available on day 0 can tell the clinic whom to prioritise.
- **Clinical question:** at the start of antiretroviral therapy, which adults with HIV and CD4 200 to 500 cells/mm³ are at high risk of treatment failure within 2 years?
- **Decision supported:** flag patients for intensified monitoring (CD4 every 4 weeks instead of 12, adherence counselling, early regimen review), with an assumed capacity of 20 slots per 100 patients. The model never decides to withhold or change treatment and never compares regimens: the regimen is already chosen when a patient is scored (Step 9.5).
- **Intended users:** HIV clinicians and nurse case managers, with the clinic manager who plans capacity.
- **Success criteria (Step 1, scored in Step 14.5):** (1) a candidate model ranks better than the reference Cox model on baseline CD4 and treatment arm, with a paired-bootstrap CI that excludes 0, otherwise the simpler model is kept (see the protocol deviation below); (2) calibration slope within 0.8 to 1.2 and calibration-in-the-large within ±2 points; (3) positive net benefit over "monitor everyone" and "monitor no one"; (4) no gender, race or IV-drug-use group with sensitivity more than 10 points below the overall value without a documented mitigation.

## Project structure

| Path | Role |
|---|---|
| `ACTG175_survival_analysis.ipynb` | Main notebook, Steps 1 to 15, each ending with a plain-language "So what!?" |
| `utils.py` | Reusable helpers: checksums, sentinel scan, loading and recoding, cohort flow, leakage audit, split and manifest, survival summaries, Cox in clinical units and piecewise-CD4 prediction, fixed-horizon labels and IPCW, metrics, bootstrap, calibration, decision curves, workload, subgroup gaps and their trade-offs, the saved-model class |
| `MODEL_CARD.md` | Model card for the final model (Step 15); checked against the notebook on every run |
| `presentation/ACTG175_Group4_final_presentation.pptx` | 20-minute presentation for non-technical stakeholders |
| `environment.yml` | Conda environment with pinned versions |
| `data/ACTG175.csv` (+ `.sha256`) | Source data and its checksum |
| `splits/` | Saved train / validation / test manifest (`.csv`) and its metadata (`.json`) |
| `models/final_model.joblib` | Saved final model (preprocessing + Cox model + threshold), reload-checked in Step 14.4 |
| `figures/` | Figures saved by the notebook and used in the slides |
| `experiments/runs.jsonl` (+ `.csv`) | Experiment log: every model comparison from Steps 8 to 14 with data and split fingerprints, written by Step 15 |
| `CONTRIBUTING.md` | Branching, notebook rules and step ownership |

## Install and environment

```bash
conda env create -f environment.yml
conda activate actg175_survival
python -m ipykernel install --user --name actg175_survival
nbstripout --install
```

Python 3.11; key packages: lifelines 0.29.0, scikit-survival 0.24.1, scikit-learn 1.6.1, shap 0.46.0 (full pins in `environment.yml`).

## Quickstart

Interactive:

```bash
conda activate actg175_survival
jupyter lab
```

Open `ACTG175_survival_analysis.ipynb`, select the `actg175_survival` kernel, then *Restart kernel and run all* (about 3 minutes on a laptop).

Headless, top to bottom:

```bash
jupyter nbconvert --to notebook --execute ACTG175_survival_analysis.ipynb --output executed.ipynb
```

## Data description

| Item | Value |
|---|---|
| Source | ACTG 175 (Hammer et al., *NEJM* 1996), UCI Machine Learning Repository dataset 890 |
| Source file | 2,139 randomised patients, 521 events; enrolled 1991 to 1992 in the USA, randomised to ZDV, ZDV+ddI, ZDV+zalcitabine or ddI |
| Analysis cohort | **2,113 adults with 515 events (24.4%)** after excluding 26 patients under 18 (6 events) (Step 3.3) |
| Time origin | Randomisation (day 0) |
| Event (`cid` = 1) | Composite: ≥ 50% CD4 decline, AIDS-defining event, or death |
| End of follow-up without event | Censoring (end of study or loss to follow-up). No competing event: death is part of the composite, so 1 − Kaplan-Meier is a valid absolute risk (Step 6.2) |
| Follow-up (`time`) | Days, 14 to 1,231; 2-year risk 17.3% by 1 − KM (Step 4.1) |
| Predictors | 16, all known at randomisation: demographics, history, Karnofsky score, CD4 and CD8 at baseline, symptoms, treatment arm |
| Excluded columns | `cd420`, `cd820`, `offtrt` (measured after randomisation), `zprior` (constant), `treat`, `strat` (redundant) (Step 5.1) |
| Missing values | Three impossible baseline CD4 values of 0 set to missing before imputation, then imputed with the training median inside the pipeline (Step 3.1) |
| Caveats | 1990s nucleoside regimens, not modern therapy; healthy trial population (Karnofsky ≥ 70, 59% at 100); 17% women and 29% non-white, so subgroup estimates are wide; composite endpoint dominated by a laboratory marker; 194 patients (9%) censored before 2 years (Steps 1, 4 and the model card) |

## Model evaluation

Final model: **Cox proportional hazards on 16 baseline predictors**, 2-year horizon, no recalibration. The test set was opened once, in Step 14 (383 patients with a known 2-year outcome, 67 failures).

| Metric (2 years, test) | Value (95% CI) |
|---|---|
| AUROC | 0.749 (0.685 to 0.808) |
| AUPRC (prevalence 0.175) | 0.390 (0.291 to 0.502) |
| Brier score / skill score | 0.1289 (0.1069 to 0.1521) / 0.108 |
| Harrell's C / Uno's C (423 patients) | 0.695 (0.645 to 0.745) / 0.729 |
| Calibration | predicted 17.7% vs observed 17.5%, slope 1.08 (0.72 to 1.44) |

- **Model comparison:** logistic regression is indistinguishable (test AUROC +0.003, CI −0.014 to 0.022); random forest and decision tree are worse, and a censoring-aware random survival forest is no better on validation (Step 10.4). We keep the Cox model: it is simpler, handles censoring and gives hazard ratios.
- **Protocol deviation (Steps 8.2, 14.5):** success criterion 1 named a Cox model on CD4 and treatment arm as the reference, but the full 16-predictor Cox was used as the reference and became the final model. Against the two-variable model, the 16-predictor model is not clearly better on validation (AUROC +0.029, 95% CI −0.013 to 0.071), so the written tie-break would have kept the simpler model. The deviation was found after the test set was opened, so the locked model stays and the deviation is reported rather than corrected with test data.
- **Model vs a clinical rule (Steps 8.2, 12.4):** at 20 slots per 100, flagging CD4 < 250 finds as many failures as the model on validation (7.0 vs 6.5 per 100; no clear difference at 10, 20 or 30 slots). The model's added value is calibrated individual risks, flexibility when capacity changes and the week-25 update.
- **Decision threshold:** predicted 2-year risk ≥ 0.256, which flags 20 per 100 patients (the assumed capacity). It was fixed on validation before the test set was opened. The agreed harm judgement (4:1) would point to 0.20: on validation that would catch 62% instead of 37% of failures but needs 34 instead of 20 slots per 100 (Step 12.3).
- **Trade-offs at the threshold (test, per 100 patients):** 19.8 alerts, 7.8 failures found, 9.7 missed (sensitivity 0.45, PPV 0.40, 2.5 alerts per failure found). The alert catches fewer than half of the failures, so it adds to routine CD4 monitoring and cannot replace it.
- **Success criteria (Step 14.5):** criterion 1 not met: no candidate beat the 16-predictor Cox, and that model did not beat the CD4 + arm reference named in Step 1 (protocol deviation above); criteria 2 and 3 met (calibration on point estimates only); criterion 4 met on validation but **breached on test for IV drug use** (sensitivity 0.30 vs 0.45, 10 failures), with mitigations documented in Step 13.1.
- **Subgroups:** women (6 events) and ZDV+zalcitabine (9 events) are too small to judge. The flag is weakest for patients who look low-risk on paper (CD4 ≥ 350, combination arms). Closing those gaps within capacity would catch fewer failures overall (Step 13.1). Details in Steps 13 to 14 and `MODEL_CARD.md`.
- **Staff time (Steps 12.4, 14.5):** on test, the locked flag means about 3,430 extra visits, or 1,144 staff hours, per 1,000 patients over 2 years: 44 visits per failure found (assumptions: CD4 every 4 instead of 12 weeks, 20 minutes per visit).
- **Week-25 re-score (Step 12.5, validation):** adding the week-20 CD4 count at a day-175 landmark raises AUROC from 0.734 to 0.831 (+0.097, 95% CI 0.046 to 0.149); with the same 20 slots it finds 11.2 instead of 6.2 failures per 100. Partly mechanical, because a CD4 drop is part of the event definition; not yet tested on held-out patients.
- **Transport (Step 13.2):** developed on ARV-experienced and applied to ARV-naive patients, ranking holds (AUROC 0.716) but a carried-over threshold uses only 4.7 of 20 slots. Recalibrate the intercept and re-set the cut-off to local capacity before use elsewhere.
- **Censoring (Steps 10.3, 10.5):** re-weighting for censoring and an informative-censoring tipping point (dropouts failing up to 5 times as often) change no decision.

## Reproducibility

| Item | Value |
|---|---|
| Random seed | `SEED = 42`, set once in the Step 2 configuration cell and passed to every split, model, bootstrap and permutation |
| Data sha256 | `efa9781d9c06a7a105085219986a66ed8df44761a82306529e099e387f8c7d33`, verified on load (Step 2) |
| Split manifest | `splits/split_manifest.csv`, sha256 `4797f69ed0dc9fe1ea447cbc9732faed2b32851d0643ecd829a24492ec603c82`; seed, counts and data checksum in `splits/split_manifest.json` (Step 5.2) |
| Saved model | `models/final_model.joblib`, reloaded and checked to reproduce every test prediction (Step 14.4) |
| Model card check | Step 15 stops the notebook if `MODEL_CARD.md` disagrees with the notebook's fingerprints, test metrics, threshold or workload |
| Experiment tracking | Lightweight local log: `experiments/runs.jsonl` and `experiments/runs.csv` (Step 15), each run tagged with data and split fingerprints, seed and library versions |
| Verified | *Restart and run all* on macOS and Linux gives identical tables. If a `TqdmWarning: IProgress not found` appears in Step 2, update the environment: `conda env update -f environment.yml --prune` |

## Team

Group 4: Gonzalo Jimenez, Maxim Khodzhaev, David Velasco and Miguel Yu
