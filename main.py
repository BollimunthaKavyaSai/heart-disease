"""Reproduce every table and figure of the revised manuscript.

    python main.py            # audit -> all experiments -> analysis  (~1-2 h on 12 cores)
    python main.py analysis   # re-run only the analysis on saved raw results
"""
import sys
import time

from src import audit, analysis, experiments

if __name__ == "__main__":
    steps = sys.argv[1:] or ["audit", "experiments", "analysis"]
    for s in steps:
        t = time.time()
        if s == "audit":
            audit.run()
        elif s == "experiments":
            for p in ["holdout", "original", "external", "cv", "resampling"]:
                getattr(experiments, f"protocol_{p}")()
        elif s == "analysis":
            analysis.run()
        print(f"== {s}: {time.time() - t:.0f}s")
