"""Central configuration: paths, seeds and experimental protocol constants.

Every number reported in the revised manuscript is produced by code that reads
these constants, so the protocol is fixed in one place and documented.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UCI_DIR = RAW / "uci"
KAGGLE_CSV = RAW / "kaggle" / "heart_statlog_cleveland_hungary_final.csv"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"

SEED = 42                      # master seed (same as the original manuscript)
OUTER_FOLDS = 5                # outer stratified folds
OUTER_REPEATS = 10             # repetitions of the outer CV (5 x 10 = 50 evaluations)
INNER_FOLDS = 5                # inner folds: tuning, weights, stacking, threshold
TEST_SIZE = 0.20               # locked hold-out proportion (as in the original paper)

# Pre-specified clinical operating constraint for the proposed method:
# choose the decision threshold on OUT-OF-FOLD development predictions so that
# sensitivity >= SENS_TARGET while specificity is maximised.  The value is fixed
# a priori (screening/rule-out use case) and is never tuned on test data.
SENS_TARGET = 0.90

# Local-competence (patient-level adaptive) weighting: neighbourhood size.
LC_K = 20

N_JOBS = 12                    # parallel outer folds (models themselves use 1 thread)

# Number of bootstrap resamples for confidence intervals on hold-out sets.
N_BOOT = 2000

for p in (RESULTS, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)
