"""
Make all figures without Jupyter: post-processes the runs and executes notebooks/results.ipynb headless.

    python make_plots.py                                   # every finished run in runs/ (has result.json)
    python make_plots.py runs/test1_seed0 runs/test1_ref_seed0
Figures -> figures/, tables/metrics -> each run directory (params_table.csv, summary.json).
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

runs = sys.argv[1:] or sorted(os.path.dirname(f) for f in glob.glob("runs/*_seed*/result.json"))
if not runs:
    sys.exit("no finished runs (runs/*/result.json) found")
print("runs:", *runs, sep="\n  ")

import postprocess  # noqa: E402

for r in runs:                     # always refresh tables / forecast
    postprocess.process(r)

os.environ["SBINN_RUNS"] = " ".join(runs)
nb = json.load(open("notebooks/results.ipynb", encoding="utf-8"))
g = {"__name__": "__main__"}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"results.ipynb cell {i}", "exec"), g)

if "table" in g:                   # parameter table of all inverse runs vs the paper
    g["table"].round(4).to_csv("figures/param_table_all.csv")
print("\nfigures written to", os.path.join(ROOT, "figures"))
for f in sorted(os.listdir("figures")):
    print("  ", f)
