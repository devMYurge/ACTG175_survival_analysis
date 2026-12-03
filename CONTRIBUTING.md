# Contributing

How the group works together on this repository.

## One-time setup (each member)

```bash
git clone https://github.com/devMYurge/ACTG175_survival_analysis.git
cd ACTG175_survival_analysis
conda env create -f environment.yml
conda activate actg175_survival
python -m ipykernel install --user --name actg175_survival
nbstripout --install          # strips notebook outputs on every commit
```

## Branches and pull requests

- `main` always runs top to bottom. Nobody commits to it directly.
- Work on a branch named after you and the step: `miguel/step-06-km`, `gonzalo/step-08-rf`.
- Open a pull request into `main`; one other member reviews it using the PR checklist.
- Pull often to keep conflicts small:

```bash
git switch main && git pull
git switch -c <name>/<step>
# ... work, commit ...
git push -u origin <name>/<step>     # then open the PR on GitHub
```

## Notebook rules (to avoid merge conflicts)

- Only edit the cells of the steps you own (table below). Need a change elsewhere? Ask the owner.
- Outputs are stripped automatically by `nbstripout`, so diffs show code and text only.
- Shared code goes in `utils.py`, not copied between cells.
- Configuration (paths, seed, horizons) lives only in the Step 2 configuration cell.
- Never look at test-set results before Step 14.

## Step ownership

Fill in names. The rubric weight shows where effort pays off.

| Notebook steps | Rubric row (weight) | Owner | Reviewer |
|---|---|---|---|
| 1. Clinical framing, 3. Data and cohort | 1 (12%) | Miguel | Gonzalo |
| 2. Setup, 5. Leakage and split | 2 (16%) | Miguel | Gonzalo |
| 4. EDA, 6. Descriptive survival | 3 (13%) | Miguel | Gonzalo |
| 7. Cox, 8. Fixed-horizon models, 9. Explainability | 4 (16%) | Miguel | Gonzalo |
| 10. Discrimination, 11. Calibration | 5 (15%) | Miguel | Gonzalo |
| 12. Thresholds and DCA, 13. Fairness | 6 (12%) | Miguel | Gonzalo |
| 14. Final test, 15. Model card, slides | 7 (16%) | Miguel; Gonzalo, David | Gonzalo, Miguel |

## Data and split integrity

- `data/ACTG175.csv` is never edited. Its sha256 is in `data/ACTG175.csv.sha256` and is checked when the notebook loads it.
- The train / validation / test split is created **once** (Step 5) and saved to `splits/split_manifest.csv` with a JSON sidecar (seed, counts, checksums). Everyone reloads that file rather than re-splitting.
- If the split must change, do it in a dedicated PR and tell the group: all downstream numbers will change.
