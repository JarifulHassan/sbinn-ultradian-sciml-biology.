"""
Post-process one or more SBINN runs produced by forward.py or inverse.py.

    python postprocess.py runs/test1_seed0
    python postprocess.py runs/forward_seed0 runs/test1_seed0 runs/test1_ref_seed0

For each run directory it writes:
    params_table.csv   parameter | true | initial guess | inferred | rel. error (%)
    results.npz        truth vs SBINN prediction on [0, 1800], and the forecast to t = 3000
                       (true model vs ODE solved with the inferred parameters, extra meal at t = 2000)
    summary.json       error metrics (prediction and forecast), printed to screen as well
"""
import json
import os
import sys

import numpy as np

from sbinn.physics import (MEAL_Q_FORECAST, MEAL_T_FORECAST, NOMINAL, STATE_NAMES, T_END, T_FORECAST, intake,
                           simulate)


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def process(run_dir):
    with open(os.path.join(run_dir, "result.json")) as fh:
        res = json.load(fh)
    unknown, truth, init, inferred = res["unknown"], res["truth"], res["init"], res["inferred"]

    # ---------------- parameter table ----------------
    rows = ["parameter,true,initial,inferred,rel_error_percent"]
    for n in unknown:
        rows.append(f"{n},{truth[n]:.6g},{init[n]:.6g},{inferred[n]:.6g},"
                    f"{100 * (inferred[n] / truth[n] - 1):.2f}")
    with open(os.path.join(run_dir, "params_table.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # ---------------- inferred parameter set ----------------
    p_inf = dict(NOMINAL)
    p_inf.update({n: v for n, v in inferred.items() if n in NOMINAL})
    meal_q_inf, meal_t_inf = MEAL_Q_FORECAST.copy(), MEAL_T_FORECAST.copy()
    for j in range(3):
        if f"m{j+1}" in inferred:
            meal_q_inf[j] = inferred[f"m{j+1}"]
        if f"t{j+1}" in inferred:
            meal_t_inf[j] = inferred[f"t{j+1}"]

    # ---------------- training window: NN vs truth ----------------
    nn = np.load(os.path.join(run_dir, "nn_prediction.npz"))
    t, x_nn = nn["t"], nn["x"]
    x_true = simulate(NOMINAL, t)

    # ---------------- forecast: ODE with inferred params, unseen meal at t = 2000 ----------------
    t_fc = np.linspace(0, T_FORECAST, 3001)
    x_fc_true = simulate(NOMINAL, t_fc, MEAL_T_FORECAST, MEAL_Q_FORECAST)
    x_fc_inf = simulate(p_inf, t_fc, meal_t_inf, meal_q_inf)
    IG_true = intake(t_fc, NOMINAL["k"], MEAL_T_FORECAST, MEAL_Q_FORECAST)
    IG_inf = intake(t_fc, p_inf["k"], meal_t_inf, meal_q_inf)

    data_path = os.path.join(run_dir, "data.npz")   # the forward problem has no measurements
    data = np.load(data_path) if os.path.exists(data_path) else dict(t_obs=np.array([]), G_obs=np.array([]))
    np.savez(os.path.join(run_dir, "results.npz"), t=t, x_true=x_true, x_nn=x_nn,
             t_fc=t_fc, x_fc_true=x_fc_true, x_fc_inf=x_fc_inf, IG_true=IG_true, IG_inf=IG_inf,
             t_obs=data["t_obs"], G_obs=data["G_obs"], Vp=p_inf["Vp"], Vi=p_inf["Vi"])

    fc = t_fc > T_END
    summary = dict(
        run=run_dir, test=res.get("test") or res["args"]["test"], train_minutes=res["train_seconds"] / 60,
        median_abs_param_err_pct=(float(np.median([abs(inferred[n] / truth[n] - 1) * 100 for n in unknown])) if unknown else None),
        nn_rel_l2={s: rel_l2(x_nn[:, i], x_true[:, i]) for i, s in enumerate(STATE_NAMES)},
        forecast_rel_l2_G_1800_3000=rel_l2(x_fc_inf[fc, 2], x_fc_true[fc, 2]),
        forecast_rel_l2_G_0_3000=rel_l2(x_fc_inf[:, 2], x_fc_true[:, 2]),
    )
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n=== {run_dir}  ({summary['test']}, {summary['train_minutes']:.1f} min) ===")
    print(f"{'param':8s}{'true':>12s}{'init':>12s}{'inferred':>12s}{'err %':>9s}")
    for n in unknown:
        print(f"{n:8s}{truth[n]:12.5g}{init[n]:12.5g}{inferred[n]:12.5g}{100 * (inferred[n] / truth[n] - 1):+9.1f}")
    print("NN relative L2 error on [0,1800]: " +
          ", ".join(f"{s} {v:.3f}" for s, v in summary["nn_rel_l2"].items()))
    print(f"Forecast G rel. L2 error, t in (1800,3000]: {summary['forecast_rel_l2_G_1800_3000']:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        process(d)
