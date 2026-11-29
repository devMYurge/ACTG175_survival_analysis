# Model card: <model name>

A light model card focused on Responsible AI. Keep it to one or two pages. Write for a clinician who has five minutes, not for a data scientist. Every number must point to the notebook step that produced it, with its 95 % confidence interval (CI) and sample size where it applies.

| Field | Value |
|---|---|
| Version and date | e.g. v1.0, 2026-12-01 |
| Authors and contact | Group number, names, one contact email |
| Notebook and saved model | `ACTG175_survival_analysis.ipynb`, `models/final_model.joblib` |
| Data and split fingerprints | data sha256 `efa9781d9c06a7a105085219986a66ed8df44761a82306529e099e387f8c7d33`, split manifest sha256 (Step 5) |

## 1. Model details (Transparency)

- Model type and inputs: e.g. random forest on 30 admission variables, recalibrated on validation
- Outcome and horizon: e.g. in-hospital death within 7 days of ICU admission
- Time origin and what ends follow-up: e.g. ICU admission; discharge alive is a competing event

Notebook source: Steps 2, 5 and 8

## 2. Intended use (Usefulness)

- Decision supported and action triggered: e.g. flag for senior review
- Intended users and setting: e.g. ICU clinicians in an adult mixed ICU
- Out-of-scope uses: what the model must NOT be used for, e.g. triage refusal, paediatrics, other hospitals without local validation
- Human oversight: who reviews an alert, and who can override it

Notebook source: Step 1

## 3. Data (Security and privacy, Transparency)

- Source, time frame and access conditions: e.g. public, de-identified dataset, licence
- Cohort after exclusions, with counts at each step
- Event rate, and train, validation and test sizes
- Known gaps: missingness, under-represented groups, measurement differences

Notebook source: Steps 3, 4 and 5

## 4. Performance (Usefulness)

Report on the test set, opened once, at the primary horizon.

| Metric | Value (95 % CI) | Baseline or reference |
|---|---|---|
| Discrimination, e.g. AUROC or C-index | | e.g. Cox model |
| AUPRC versus prevalence | | prevalence |
| Brier score and Brier skill score | | average-risk baseline |
| Calibration: observed versus predicted, slope or ECE | | perfect calibration |

Notebook source: Steps 10, 11 and 14

## 5. Fairness and subgroups (Fairness)

| Subgroup | n | Events | Observed vs predicted risk | AUROC or sensitivity | Flag |
|---|---|---|---|---|---|
| e.g. Age >= 71 | | | | | |

- Say where performance or calibration is worse, and how many patients support the estimate
- Flag groups with fewer than 10 events as too small to judge, never as "fair"

Notebook source: Step 13

## 6. Decision threshold and workload (Safety)

- Threshold and why: costs, capacity, agreed before seeing test results
- Per 100 patients: alerts, events found, events missed
- Net benefit versus treat all and treat none

Notebook source: Steps 12 and 14

## 7. Limitations and risks (Safety, Transparency)

- Known failure modes and shortcuts, e.g. a variable that proxies care intensity
- What the model does not show: associations, not causes
- Potential harms and their mitigation, e.g. missed deaths, alert fatigue, unequal performance

Notebook source: Steps 6, 7, 9 and 14

## 8. Monitoring and maintenance (Safety)

- What to track: event rate, case mix, calibration-in-the-large, alert rate
- Triggers for recalibration or retraining, and who decides
- Next validation step, e.g. temporal or external validation before any pilot

Notebook source: Step 14

---
Based on Mitchell et al. (2019) Model Cards for Model Reporting, Sendak et al. (2020) Model Facts labels, and the CHAI Applied Model Card (2024 draft). Adapted for the AI for Healthcare group assignment.
