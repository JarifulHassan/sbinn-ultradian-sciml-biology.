"""
Multi-start selection: among several runs of one case (different random initial parameters), pick the one with the
lowest final training loss (G data + ODE residual). Uses only observed data, never the true parameters.

    python pick_best.py runs_rand/test1_seed*
Prints final losses and median |param error| per seed, the chosen seed, and its parameter table
(also written to <parent>/best_<case>.csv).
"""
import os
import sys

import numpy as np
import pandas as pd

rows = []
for d in sys.argv[1:]:
    if not os.path.exists(os.path.join(d, "params_table.csv")):
        print(f"skip {d} (not post-processed)")
        continue
    L = np.load(os.path.join(d, "loss_history.npz"))
    names, last = list(L["names"]), L["loss_train"][-1]
    data = float(sum(v for n, v in zip(names, last) if n.startswith("data")))
    ode = float(sum(v for n, v in zip(names, last) if n.startswith("ode")))
    t = pd.read_csv(os.path.join(d, "params_table.csv"), index_col=0)
    rows.append(dict(run=d, data_loss=data, ode_loss=ode, total=data + ode,
                     median_err=t["rel_error_percent"].abs().median(), table=t))
if not rows:
    sys.exit("no post-processed runs given")

df = pd.DataFrame(rows).sort_values("total")
print(df[["run", "data_loss", "ode_loss", "total", "median_err"]].to_string(index=False,
      float_format=lambda x: f"{x:.3g}"))
best = df.iloc[0]
print(f"\nchosen (lowest total loss): {best.run}   median |param err| = {best.median_err:.1f}%")
print(best.table.to_string(float_format=lambda x: f"{x:.4g}"))
case = os.path.basename(os.path.normpath(best.run)).rsplit("_seed", 1)[0]
out = os.path.join(os.path.dirname(os.path.normpath(best.run)), f"best_{case}.csv")
best.table.to_csv(out)
print("->", out)
