# Model card: <model name>

A light model card focused on Responsible AI. Keep it to one or two pages. Write for a clinician who has five minutes, not for a data scientist. Every number must point to the notebook step that produced it, with its 95 % confidence interval (CI) and sample size where it applies.

| Field | Value |
|---|---|
| Version and date | e.g. v1.0, 2026-12-01 |
| Authors and contact | Group number, names, one contact email |
| Notebook and saved model | `ACTG175_survival_analysis.ipynb`, `models/final_model.joblib` |
| Data and split fingerprints | data sha256 `4797f69ed0dc9fe1ea447cbc9732faed2b32851d0643ecd829a24492ec603c82`, split manifest sha256 (Step 5) |

## 1. Model details (Transparency)
 
- Model type and inputs: Cox proportional hazards model on 16 baseline variables in clinical units (age, weight, Karnofsky score, CD4 and CD8 at baseline, treatment arm, symptoms, prior therapy and risk-group flags). Median imputation and scaling are learned on the training set only. No recalibration (it did not improve the Brier score on validation).
- Outcome and horizon: Treatment failure within 2 years (730 days) of randomisation. Failure is a composite: CD4 decline of at least 50 %, an AIDS-defining event, or death. It is not a mortality model.
- Time origin and what ends follow-up: randomisation (day 0). End of study or loss to follow-up is censoring. There is no competing event, because death is part of the composite, so 1 − S(t | x) is the absolute risk.
- Output: Each patient's predicted probability of failure within 2 years, and a flag if it is 0.256 or higher.
Notebook source: Steps 1, 2, 5 and 7
 
## 2. Intended use (Usefulness)
 
- Decision supported and action triggered: Flag a patient for intensified monitoring (CD4 every 4 weeks instead of every 12, adherence counselling, early regimen review). It is a prioritisation aid.
- Intended users and setting: HIV clinicians and nurse case managers who schedule follow-up, and the clinic manager who plans capacity. Outpatient HIV clinic, adults starting or switching nucleoside therapy.
- Out-of-scope uses: Withholding or reducing care; choosing a regimen; predicting mortality; patients under 18; patients on modern therapy; any other population without local validation.
- **Human oversight: A clinician confirms extreme laboratory values before acting on an alert.
Notebook source: Steps 1 and 13
 
## 3. Data (Security and privacy, Transparency)
 
- Source, time frame and access conditions: ACTG 175 randomised trial (Hammer et al., NEJM 1996), enrolled 1991 to 1992 in the USA. Public, de-identified, from the UCI Machine Learning Repository (dataset 890).
- Cohort after exclusions: 2,139 patients, minus 26 under 18 (6 events), gives 2,113 patients with 515 events (24.4 %). Three baseline CD4 values of 0 were impossible and set to missing (0.14 %), then imputed with the training median (340).
- Split (one shared, stratified on the event): Train 1,267 (309 events), validation 423 (103), test 423 (103).
- Patients with a known 2-year outcome: Train 1,147 (211 events), validation 387 (68), test 383 (67). Patients censored before 2 years were excluded from fixed-horizon labels, never labelled 0.
- Known gaps: 17 % women (367 patients), 29 % non-white, 59 % with Karnofsky 100, everyone on 1990s nucleoside regimens. The cohort is healthier and more homogeneous than a routine clinic.
Notebook source: Steps 3, 4 and 5
 
## 4. Performance (Usefulness)
 
Test set, opened once, primary horizon 2 years, 383 patients with a known outcome (67 failures).
 
| Metric | Value (95 % CI) | Baseline or reference |
|---|---|---|
| AUROC | 0.749 (0.685 to 0.808) | Logistic regression 0.753 (0.691 to 0.812); paired difference +0.003 (−0.014 to 0.022), no clear difference |
| AUPRC | 0.390 (0.291 to 0.502) | Prevalence 0.175 |
| Brier score | 0.1289 (0.1069 to 0.1521) | Brier skill score 0.108 against the average-risk baseline |
| Harrell's C, all 423 test patients | 0.695 (0.645 to 0.745) | Uno's C 0.729; time-dependent AUC 0.748 at 2 years |
| Calibration | Mean predicted 17.7 % vs observed 17.5 %; slope 1.08 (0.72 to 1.44); ECE 0.051 | Perfect calibration: slope 1, no gap |
 
- Survival view: IPCW Brier score 0.1256 against 0.1399 for the Kaplan-Meier baseline (skill 0.102).
- Top-risk fifth: Predicted 37.6 %, observed 40.3 % (30.0 to 51.4 %).
- 1 year (secondary): AUROC 0.815 (0.706 to 0.906) on only 20 failures, too few to rely on.
- Other models, same test patients: The random forest is worse (AUROC −0.068, CI −0.121 to −0.011), and so is the decision tree.
Notebook source: Steps 10, 11 and 14.1 to 14.2
 
## 5. Fairness and subgroups (Fairness)
 
Cox model at the locked threshold, 2 years, test set. "Observed vs predicted" is the failure rate against the mean predicted risk. Wilson 95 % CIs for the observed rates are in the notebook table.
 
| Subgroup | n | Events | Observed vs predicted risk | AUROC / sensitivity | Flag |
|---|---|---|---|---|---|
| Women | 62 | 6 | 9.7 % vs 15.1 % | 0.747 / 0.50 | Too few events to judge |
| Men | 321 | 61 | 19.0 % vs 18.2 % | 0.746 / 0.44 | |
| White | 278 | 54 | 19.4 % vs 18.7 % | 0.729 / 0.43 | |
| Non-white | 105 | 13 | 12.4 % vs 15.2 % | 0.786 / 0.54 | Small group |
| No IV drug use | 324 | 57 | 17.6 % vs 18.5 % | 0.739 / 0.47 | |
| IV drug use | 59 | 10 | 16.9 % vs 13.2 % | 0.810 / 0.30 | Borderline (10 events); lowest sensitivity |
| Age < 40 | 265 | 38 | 14.3 % vs 16.3 % | 0.705 / 0.34 | Sensitivity gap against age 40 or more |
| Age ≥ 40 | 118 | 29 | 24.6 % vs 21.0 % | 0.806 / 0.59 | |
| CD4 < 250 | 78 | 21 | 26.9 % vs 30.1 % | 0.606 / 0.62 | 51 alerts per 100; weak ranking inside the group |
| CD4 250 to 349 | 130 | 31 | 23.8 % vs 19.2 % | 0.689 / 0.42 | |
| CD4 ≥ 350 | 175 | 15 | 8.6% vs 11.1% | 0.803 | 0.27 |

 
- Where performance is worse: Sensitivity is lowest for IV drug use (0.30, 10 events) and for age under 40 (0.34, 38 events). Ranking is weakest for CD4 under 250 (AUROC 0.606, 21 events).
- Calibration gaps are point estimates whose intervals overlap the predicted value. They are not evidence of fairness or unfairness.
- Stability: The direction of the CD4 calibration gap and of the race gap in sensitivity reversed between validation (Step 13) and test (Step 14.3). Treat none of these patterns as stable.
- Groups with fewer than 10 events are flagged as too small to judge, never as "fair".
Notebook source: Step 13 and 14.3
 
## 6. Decision threshold and workload (Safety)
 
- Threshold and why: 2-year predicted risk of 0.256 or higher. It flags exactly 20 per 100 validation patients, the assumed monitoring capacity. It was set on validation before the test set was opened and is close to the harm-based cut-off of 0.20 (a missed failure judged about 4 times as costly as an unnecessary monitoring episode).
- On the test set, 19.6 % of all 423 patients are flagged. Per 100 patients with a known outcome: **19.8 alerts, 7.8 failures found, 9.7 missed. Sensitivity 0.448, PPV 0.395, 2.5 alerts per failure found.
- Per 1,000 patients: About 198 alerts, 78 failures found, 97 missed and 120 false alerts.
- Net benefit versus treat all and treat none: On validation, the model beat both default strategies across thresholds 0.10 to 0.30.
Notebook source: Steps 12 and 14.3
 
## 7. Limitations and risks (Safety, Transparency)
 
- Population and era: Pre-HAART regimens and a selected, healthy trial population (Karnofsky 70 or more, 17 % women). Treatment-arm effects describe 1990s drugs.
- Endpoint: A composite dominated by a laboratory marker (CD4 decline). The model is not a mortality model.
- Time-varying CD4 effect: the proportional-hazards test fails for baseline CD4 (hazard ratio 0.46 per 100 cells in year 1, 0.72 after). The single-effect model misestimates risk in low-CD4 patients, and its direction changed between validation and test.
- Misses more than half of failures: 9.7 of 17.5 failures per 100 patients are not flagged. "Not flagged" must never mean "safe".
- Censoring: 194 patients (9 %) were censored before 2 years. Informative censoring was not tested.
- Associations, not causes: Hazard ratios and importances describe the model. Only the treatment arm is randomised.
- Potential harms and mitigation: Missed failures (keep routine CD4 monitoring for everyone), alert fatigue and unneeded visits (cap at 20 per 100), unequal performance (report sensitivity by group), a "low risk" label misread as permission to reduce care (never use it to withhold care).
Notebook source: Steps 6, 7, 9, 13 and 14
 
## 8. Monitoring and maintenance (Safety)
 
- What to track: mMonthly alert rate (target 20 %, review if outside 15 to 25 % for 3 months); calibration-in-the-large; case mix (CD4 distribution, regimens); sensitivity by gender and race every 6 months.
- Triggers: Recalibrate the intercept if observed and predicted risk differ by more than 5 percentage points; retrain if the calibration slope falls below 0.8.
- Next validation step: External or temporal validation on a cohort treated with modern antiretroviral therapy, before any pilot.
Notebook source: Step 14
 
---
Based on Mitchell et al. (2019) Model Cards for Model Reporting, Sendak et al. (2020) Model Facts labels, and the CHAI Applied Model Card (2024 draft). Adapted for the AI for Healthcare group assignment.