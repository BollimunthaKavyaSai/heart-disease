"""Reproduce every table and figure of the revised manuscript.

    python main.py            # audit -> all experiments -> analysis  (~1-2 h on 12 cores)
    python main.py analysis   # re-run only the analysis on saved raw results
"""
import sys
import time

from src import audit, analysis, analysis_extra, diverse, diverse_external_ci, dynamic, experiments, optimised, protocol_figure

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
            protocol_figure.run()
            analysis.run()
            analysis_extra.run()
            dynamic.run()          # dynamic-selection baselines, ablations, adaptivity diagnostics
            diverse.run()          # diversity-enhanced AHEM-LC (view-specialist members)
            diverse_external_ci.run()
            optimised.run()        # Optuna-tuned and full-pool AHEM-LC
            dynamic.external_robustness()   # robustness summary over every externally evaluated method
        print(f"== {s}: {time.time() - t:.0f}s")
