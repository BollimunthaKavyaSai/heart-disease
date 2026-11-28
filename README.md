# Heart-disease ensemble: leakage-free revision code

Reproducible code for the revised manuscript *"Adaptive Weighted Hybrid Ensemble Model for
Clinically Reliable Heart Disease Prediction"* (Physical and Engineering Sciences in Medicine,
revision). Every number, table and figure in the revised manuscript comes from this code.

## Data (`data/raw`)
| Source | File | Use |
|---|---|---|
| UCI Heart Disease (Janosi, Steinbrunn, Pfisterer, Detrano, 1989), doi:10.24432/C52P4X | `uci/processed.{cleveland,hungarian,switzerland,va}.data` | D1 = Cleveland (303 x 13); external centres |
| Kaggle / IEEE DataPort "Heart Disease Dataset (Comprehensive)" (M. Siddhartha, 2020) | `kaggle/heart_statlog_cleveland_hungary_final.csv` | D2 (1190 rows; 918 after removing exact duplicates) |

The audit (`python -m src.audit`) shows that **all 1190 Kaggle rows come from the four UCI centres**
(Cleveland 303 + Statlog re-coding of Cleveland 270 + Hungary 294 + Switzerland 123 + VA 200).
It contains 272 exact duplicates and every Cleveland patient. So D1 and D2 are *not* independent
samples. Genuine external validation is done across the UCI centres instead.

## Protocol (leakage-free)
* All imputation, SMOTENC resampling, scaling and one-hot encoding is fitted inside each training fold (`src/pipeline.py`).
* **Nested** evaluation: the outer loop is 10 x stratified 5-fold CV (50 test folds). The inner loop is stratified 5-fold CV on the development data only. It is used for hyper-parameter selection (grid, OOF log-loss), ensemble weights, the stacking meta-learner, the local-competence neighbourhoods and the decision threshold (`src/core.py`).
* The locked 80/20 hold-out (seed 42, the same split as the original submission) is evaluated once.
* Cross-institution validation: train on Cleveland and test on Hungary, Switzerland and VA, plus leave-one-centre-out.
* Statistics: Nadeau-Bengio corrected resampled t-test with Holm correction (CV); DeLong, McNemar, Wilson and bootstrap CIs (hold-out / external).

## Run
```
pip install -r requirements.txt
python main.py               # audit -> experiments (~1.5 h on 12 cores) -> analysis
python main.py analysis      # rebuild tables/figures from results/raw
# (manuscript build scripts are kept private until publication)
```
Outputs: `results/tables/*.csv`, `results/figures/*.png|pdf` (600 dpi), `results/audit/`.

## Modules
`src/data.py` loading/harmonisation · `src/audit.py` dataset audit and provenance ·
`src/pipeline.py` preprocessing, models and search spaces · `src/ensembles.py` hard/soft/fixed/metric-weighted/
optimised/stacking/AHEM-LC · `src/core.py` one nested development-evaluation cycle ·
`src/experiments.py` protocols · `src/stats.py` statistical tests · `src/analysis.py`, `src/analysis_extra.py` tables and figures ·
`src/dynamic.py` dynamic-selection baselines (OLA, LCA, KNORA-E, KNORA-U), AHEM-LC ablations, seven-learner AHEM-LC and adaptivity diagnostics. `src/diverse.py`, `src/diverse_external_ci.py` diversity-enhanced AHEM-LC with view-specialist members and its external bootstrap.

## Getting the Kaggle file
Download heart_statlog_cleveland_hungary_final.csv from IEEE DataPort (doi:10.21227/dz4t-cm36) or Kaggle (Heart Disease Dataset (Comprehensive)) and place it in data/raw/kaggle/.
