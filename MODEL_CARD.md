# Model card: ACTG 175 two-year treatment-failure risk (Cox proportional hazards)

A light model card focused on Responsible AI, written for a clinician who has five minutes. Every number points to the notebook step that produced it, with its 95% confidence interval (CI) and sample size where it applies.

| Field | Value |
|---|---|
| Version and date | v1.2, 2026-12-02 (v1.0, 2026-12-01: first locked model; v1.1 and v1.2 add the revision analyses in Steps 7.5-7.6, 8.2, 9.5, 10.3-10.5, 12.3-12.5, 13.1-13.2 and 14.5 without changing the model) |
| Authors and contact | AI4HC Group 4: Gonzalo Jimenez, Maxim Khodzhaev, David Velasco and Miguel Yu. Contact: Miguel Yu, repository owner (github.com/devMYurge/ACTG175_survival_analysis) |
| Notebook and saved model | `ACTG175_survival_analysis.ipynb`, `models/final_model.joblib` |
| Data and split fingerprints | data sha256 `efa9781d9c06a7a105085219986a66ed8df44761a82306529e099e387f8c7d33` (Step 2); split manifest sha256 `4797f69ed0dc9fe1ea447cbc9732faed2b32851d0643ecd829a24492ec603c82` (Step 5) |

## 1. Model details (Transparency)

- **Model type and inputs:** Cox proportional hazards model on 16 baseline variables in clinical units: age, weight, Karnofsky score, CD4 and CD8 at baseline, treatment arm, symptoms, prior therapy and risk-group flags. Median imputation is learned on the training set only. No recalibration, because it did not improve the Brier score on validation.
- **Outcome and horizon:** treatment failure within 2 years (730 days) of randomisation. Failure is a composite: CD4 decline of at least 50%, an AIDS-defining event, or death. It is not a mortality model.
- **Time origin and what ends follow-up:** randomisation (day 0). End of study or loss to follow-up is censoring. There is no competing event, because death is part of the composite, so 1 − S(t | x) is the absolute risk.
- **Output:** each patient's predicted probability of failure within 2 years, and a flag if it is 0.256 or higher.

Notebook source: Steps 1, 2, 5 and 7

## 2. Intended use (Usefulness)

- **Decision supported and action triggered:** flag a patient for intensified monitoring (CD4 every 4 weeks instead of every 12, adherence counselling, early regimen review). It is a prioritisation aid.
- **Intended users and setting:** HIV clinicians and nurse case managers who schedule follow-up, and the clinic manager who plans capacity. Outpatient HIV clinic, adults starting or switching nucleoside therapy.
- **Role of the treatment arm:** the regimen is an input because it is known on day 0. With it, 46.8% of patients on ZDV alone are flagged, against 8.2-15.7% on the other arms (Step 9.5). The flag therefore partly reflects the regimen and **is not a regimen recommendation**: the comparison of regimens comes from the trial's randomisation, not from this model. A version without the arm ranks about as well (AUROC −0.012, 95% CI −0.058 to 0.031) and is the option for a clinic that wants the flag to depend only on the patient's condition, after local validation.
- **Simpler alternative:** at 20 slots per 100, flagging baseline CD4 < 250 finds as many failures as this model on validation (7.0 vs 6.5 per 100; no clear difference at 10, 20 or 30 slots, Step 12.4). Use the rule where a model cannot be deployed. The model adds a calibrated individual risk and adapts when capacity changes.
- **Planned extension (not part of this model):** a week-25 re-score with the week-20 CD4 count roughly doubled the failures found with the same slots on validation (11.2 vs 6.2 per 100, Step 12.5). It needs held-out testing before use.
- **Out-of-scope uses:** withholding or reducing care; choosing a regimen; predicting mortality; patients under 18; patients on modern therapy; any other population without local validation.
- **Human oversight:** a clinician reviews every alert and confirms extreme laboratory values before acting (Step 9.2).

Notebook source: Steps 1, 8.2, 9.5, 12.4, 12.5 and 13

## 3. Data (Security and privacy, Transparency)

- **Source, time frame and access conditions:** ACTG 175 randomised trial (Hammer et al., NEJM 1996), enrolled 1991 to 1992 in the USA. Public, de-identified, from the UCI Machine Learning Repository (dataset 890).
- **Cohort after exclusions:** 2,139 patients, minus 26 under 18 (6 events), gives 2,113 patients with 515 events (24.4%). Three baseline CD4 values of 0 were impossible and set to missing (0.14%), then imputed with the training median (340).
- **Split (one shared split, stratified on the event):** train 1,267 (309 events), validation 423 (103), test 423 (103).
- **Patients with a known 2-year outcome:** train 1,147 (211 events), validation 387 (68), test 383 (67). Patients censored before 2 years were excluded from fixed-horizon labels, never labelled 0. Re-weighting them back in (IPCW) moved validation AUROC by −0.002 (Step 10.3).
- **Known gaps:** 17% women (367 patients), 29% non-white, 59% with Karnofsky 100, everyone on 1990s nucleoside regimens. The cohort is healthier and more homogeneous than a routine clinic.

Notebook source: Steps 3, 4, 5 and 10.3

## 4. Performance (Usefulness)

Test set, opened once, primary horizon 2 years, 383 patients with a known outcome (67 failures).

| Metric | Value (95% CI) | Baseline or reference |
|---|---|---|
| AUROC | 0.749 (0.685 to 0.808) | Logistic regression 0.753 (0.691 to 0.812); paired difference +0.003 (−0.014 to 0.022), no clear difference |
| AUPRC | 0.390 (0.291 to 0.502) | Prevalence 0.175 |
| Brier score | 0.1289 (0.1069 to 0.1521) | Brier skill score 0.108 against the average-risk baseline |
| Harrell's C, all 423 test patients | 0.695 (0.645 to 0.745) | Uno's C 0.729; time-dependent AUC 0.748 at 2 years |
| Calibration | Mean predicted 17.7% vs observed 17.5%; slope 1.08 (0.72 to 1.44); ECE 0.051 | Perfect calibration: slope 1, no gap |

- **Survival view:** IPCW Brier score 0.1256 against 0.1399 for the Kaplan-Meier baseline (skill 0.102).
- **Top-risk fifth:** predicted 37.6%, observed 40.3% (30.0% to 51.4%).
- **1 year (secondary):** AUROC 0.815 (0.706 to 0.906) on only 20 failures, too few to rely on.
- **Other models, same test patients:** the random forest is worse (AUROC −0.068, CI −0.121 to −0.011), and so is the decision tree.
- **Protocol deviation (Steps 8.2, 14.5):** success criterion 1 named a Cox model on CD4 and treatment arm as the reference. This model was used as the reference instead, and on validation it is not clearly better than that two-variable model (AUROC +0.029, 95% CI −0.013 to 0.071), so the written tie-break would have kept the simpler model. Found after the test set was opened; reported, not corrected with test data.
- **Success criteria (Step 14.5):** (1) not met: no candidate beat this model, and this model did not beat the CD4 + arm reference (deviation above); (2) calibration met on point estimates, CI too wide to confirm the slope; (3) net benefit above monitor-everyone and monitor-no-one, met on validation and test; (4) met on validation, **breached on test for IV drug use** (section 5).

Notebook source: Steps 8.2, 10, 11, 14.1, 14.2 and 14.5

## 5. Fairness and subgroups (Fairness)

Cox model at the locked threshold, 2 years, test set. "Observed vs predicted" is the failure rate against the mean predicted risk. Wilson 95% CIs for the observed rates are in the notebook table (Step 14.3).

| Subgroup | n | Events | Observed vs predicted risk | AUROC / sensitivity | Flag |
|---|---|---|---|---|---|
| Women | 62 | 6 | 9.7% vs 15.1% | 0.747 / 0.50 | Too few events to judge |
| Men | 321 | 61 | 19.0% vs 18.2% | 0.746 / 0.44 | |
| White | 278 | 54 | 19.4% vs 18.7% | 0.729 / 0.43 | |
| Non-white | 105 | 13 | 12.4% vs 15.2% | 0.786 / 0.54 | Small group |
| No IV drug use | 324 | 57 | 17.6% vs 18.5% | 0.739 / 0.47 | |
| IV drug use | 59 | 10 | 16.9% vs 13.2% | 0.810 / 0.30 | **Breaches success criterion 4** (−15 points vs 0.45 overall; 3 of 10 caught, 95% CI 11-60%) |
| Age < 40 | 265 | 38 | 14.3% vs 16.3% | 0.705 / 0.34 | Sensitivity gap against age 40 or more |
| Age ≥ 40 | 118 | 29 | 24.6% vs 21.0% | 0.806 / 0.59 | |
| CD4 < 250 | 78 | 21 | 26.9% vs 30.1% | 0.606 / 0.62 | 51 alerts per 100; weak ranking inside the group |
| CD4 250 to 349 | 130 | 31 | 23.8% vs 19.2% | 0.689 / 0.42 | |
| CD4 ≥ 350 | 175 | 15 | 8.6% vs 11.1% | 0.803 / 0.27 | Low sensitivity: rarely flagged (3.4 alerts per 100) |

- **Success criterion 4 (gender, race, IV drug use):** met on validation (women 0.36, non-white 0.33 vs 0.37 overall; IV drug use had 6 failures, too few to judge). Breached on test for IV drug use. Mitigations: routine monitoring for everyone and sensitivity review by group at every monitoring review (section 8).
- **Clinical groups:** on validation, CD4 ≥ 350 (0.18), ZDV+ddI (0.22) and ZDV+zalcitabine (0.07) are all more than 10 points below overall (0.37). A group-specific threshold would close the gap only with extra alerts (for CD4 ≥ 350: 25.1 alerts per 100 instead of 19.9). Within capacity, it would catch *fewer* failures overall (6.2 instead of 6.5 per 100) (Step 13.1). No group threshold is used.
- **Who is missed on test:** 37 of 67 failures; 29 had CD4 ≥ 250 and 30 were on combination therapy or ddI (Step 14.5).
- **Calibration gaps** are point estimates whose intervals overlap the predicted value. They are not evidence of fairness or unfairness.
- **Stability:** the direction of the CD4 calibration gap and of the race gap in sensitivity reversed between validation (Step 13) and test (Step 14.3). Treat none of these patterns as stable.
- Groups with fewer than 10 events are flagged as too small to judge, never as "fair".

Notebook source: Steps 13, 13.1, 14.3 and 14.5

## 6. Decision threshold and workload (Safety)

- **Threshold and why:** 2-year predicted risk of 0.256 or higher. It flags 20 per 100 validation patients, the assumed monitoring capacity, and was set on validation before the test set was opened.
- **Capacity versus harm:** the agreed harm judgement (a missed failure about 4 times as costly as an unnecessary monitoring episode) points to 0.20. The capacity cut-off of 0.256 implies a ratio of only 2.9. On validation, 0.20 would flag 33.6% of patients and catch 62% of failures instead of 37%, at the same PPV (33%) (Step 12.3). Capacity, not clinical judgement, sets the threshold.
- **On the test set:** 19.6% of all 423 patients are flagged. Per 100 patients with a known outcome: **19.8 alerts, 7.8 failures found, 9.7 missed**. Sensitivity 0.448, PPV 0.395, 2.5 alerts per failure found.
- **Per 1,000 patients:** about 198 alerts, 78 failures found, 97 missed and 120 false alerts.
- **Staff time per 1,000 patients over 2 years:** about 3,430 extra visits, or 1,144 staff hours, i.e. 44 extra visits per failure found (assumptions: CD4 every 4 instead of every 12 weeks, 20 minutes per visit; Step 14.5).
- **Net benefit versus treat all and treat none:** at the locked threshold, 0.018 vs −0.107 and 0 on validation, and 0.037 vs −0.108 and 0 on test (Step 14.5). On validation the model beat both default strategies across thresholds 0.10 to 0.30 (Step 12.1).

Notebook source: Steps 12, 12.3, 12.4, 14.3 and 14.5

## 7. Limitations and risks (Safety, Transparency)

- **Population and era:** pre-HAART regimens and a selected, healthy trial population (Karnofsky 70 or more, 17% women). Treatment-arm effects describe 1990s drugs.
- **Endpoint:** a composite dominated by a laboratory marker (CD4 decline). The model is not a mortality model.
- **CD4 effect and calibration:** the proportional-hazards test fails for baseline CD4 (hazard ratio 0.46 per 100 cells in year 1, 0.72 after; Step 7.3). Calibration across CD4 bands is unstable: CD4 < 250 was under-predicted on validation (27.4% vs 34.6%) and over-predicted on test (30.1% vs 26.9%). A piecewise CD4 model did not help (Step 7.5).
- **Unproven added value:** the 14 predictors beyond CD4 and treatment arm are not shown to improve ranking or workload (protocol deviation, section 4), and no absolute performance floor was set in advance.
- **Harm ratio:** the 4:1 ratio behind the 0.20 harm-based threshold is a team judgement, not a cost study.
- **Transport:** developed on ARV-experienced and applied to ARV-naive patients, ranking held (AUROC 0.716) but a carried-over threshold used only 4.7 of 20 slots (Step 13.2).
- **Misses more than half of failures:** 9.7 of 17.5 failures per 100 patients are not flagged. "Not flagged" must never mean "safe".
- **Censoring:** 194 patients (9%) were censored before 2 years. IPCW re-weighting changed nothing material (Step 10.3). In a tipping-point analysis where dropouts fail up to 5 times as often, no decision changes (Step 10.5), though such informative censoring cannot be confirmed or ruled out with these data.
- **Associations, not causes:** hazard ratios and importances describe the model. Only the treatment arm is randomised.
- **Potential harms and mitigations:** missed failures (keep routine CD4 monitoring for everyone); alert fatigue and unneeded visits (cap at 20 per 100); unequal performance (report sensitivity by group); a "low risk" label misread as permission to reduce care (never use it to withhold care); the flag read as a drug recommendation (section 2, Step 9.5).

Notebook source: Steps 6, 7, 7.5, 7.6, 8.2, 9, 9.5, 10.3, 10.5, 13, 13.2 and 14

## 8. Monitoring and maintenance (Safety)

- **What to track:** monthly alert rate (target 20%, review if outside 15 to 25% for 3 months); calibration-in-the-large; case mix (CD4 distribution, regimens); sensitivity by gender, race and IV drug use every 6 months.
- **Triggers:** recalibrate the intercept if observed and predicted risk differ by more than 5 percentage points; retrain if the calibration slope falls below 0.8; review the threshold or add capacity if any group with 10 or more failures has sensitivity more than 10 points below overall.
- **Before use in a new population:** recalibrate the intercept (the simplest option that worked in Step 13.2) and re-set the cut-off to fill local capacity.
- **Next model version:** test the week-25 landmark re-score on held-out patients (Step 12.5); recalibration within CD4 bands (a CD4 spline did not help, Step 7.6); consider the regimen-free version (Step 9.5) or the CD4 + arm model (Step 8.2).
- **Next validation step:** external or temporal validation on a cohort treated with modern antiretroviral therapy, before any pilot.

Notebook source: Steps 7.6, 8.2, 9.5, 12.5, 13.1, 13.2 and 14

---
Based on Mitchell et al. (2019) Model Cards for Model Reporting, Sendak et al. (2020) Model Facts labels, and the CHAI Applied Model Card (2024 draft). Adapted for the AI for Healthcare group assignment.
