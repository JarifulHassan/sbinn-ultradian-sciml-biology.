"""
INVERSE problem: only glucose G is measured. The SBINN learns
  - the unknown model parameters (numbers, as dde.Variable), and
  - the full trajectories of all 6 states, 5 of them never observed (functions, the network output).

    python inverse.py --case test1                         # our setup        (configs/inverse.yaml)
    python inverse.py --case test1 --setup reference       # reference code   (+ configs/reference.yaml)
    python inverse.py --case test1 --quick                 # smoke test
    python inverse.py --case hidden3 --device cuda --seed 1
    python inverse.py --case test1 --set training.iters2=100000 --set data.noise=0.05

Cases (configs/cases.yaml): test1, test2 (paper Table 5), hidden1..hidden4 (paper S4 Table).
Loss = ODE residuals + IC + G data + all states at t_end (aux); stage 1 Adam without the ODE terms,
stage 2 Adam on everything, stage 3 L-BFGS.
Results: runs/<case>[_ref]_seed<seed>/  (resolved settings in config.yaml; then: python postprocess.py <run dir>)
"""
import argparse
import json
import os
import time

import numpy as np

from sbinn.config import ROOT, apply_overrides, load_yaml, merge, save_yaml
from sbinn.model import (LOSS_AUX, LOSS_IC, LOSS_ODE, STOP, S, ParamLogger, apply_hard_constraint, dde,
                         install_stop_handler, lbfgs_polish, make_checkpointer, make_ics, make_net, make_ode,
                         save_outputs, setup, torch)
from sbinn.physics import BOUNDS, MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, X0, simulate


def get_config(argv=None):
    cases = load_yaml("cases.yaml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=list(cases), default="test1")
    ap.add_argument("--setup", choices=["ours", "reference"], default="ours")
    ap.add_argument("--quick", action="store_true", help="short smoke test (the `quick` section of the config)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, help="cpu | cuda")
    ap.add_argument("--out", default=None, help="output directory (default runs/<case>[_ref]_seed<seed>)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = ap.parse_args(argv)

    cfg = load_yaml("inverse.yaml")
    if args.setup == "reference":
        cfg = merge(cfg, load_yaml("reference.yaml"))
    quick = cfg.pop("quick", {})
    cfg = merge(dict(case=args.case, setup=args.setup, unknown=list(cases[args.case]["unknown"])), cfg)
    if cfg["training"].get("iters2") is None:
        cfg["training"]["iters2"] = cases[args.case]["iters2"]
    if args.quick:
        cfg = merge(cfg, quick)
    apply_overrides(cfg, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    cfg["name"] = args.case + ("_ref" if args.setup == "reference" else "")
    out = args.out or str(ROOT / "runs" / f"{cfg['name']}_seed{cfg['seed']}")
    return cfg, out


def main():
    cfg, out = get_config()
    D, C, N, P, M, L, TR = (cfg[k] for k in ("data", "collocation", "network", "params", "model", "loss", "training"))
    setup(cfg["seed"], cfg["device"])
    rng = np.random.default_rng(cfg["seed"])
    os.makedirs(out, exist_ok=True)
    save_yaml(cfg, os.path.join(out, "config.yaml"))
    T1 = float(cfg["domain"]["t_end"])
    hard, aux_end = bool(N["hard_constraint"]), bool(D["aux_end"])

    # ---------------- synthetic measurements of G (and all states at t_end)
    if D["sampling"] == "integer_grid":      # reference code: whole minutes 1..t_end-1, plus both ends
        t_obs = np.append(rng.choice(np.arange(1, int(T1)), size=D["n_obs"], replace=False), [0, T1])
        t_obs = np.sort(t_obs).astype(float)
    else:
        t_obs = np.sort(rng.uniform(0, T1, D["n_obs"]))
    t_sim = np.unique(np.concatenate([[0.0], t_obs, [T1]]))
    x_sim = simulate(NOMINAL, t_sim)
    G_obs = x_sim[np.searchsorted(t_sim, t_obs), 2].copy()
    if D["noise"] > 0:
        G_obs += D["noise"] * G_obs.std() * rng.standard_normal(G_obs.shape)
    x_T1 = x_sim[-1]
    np.savez(os.path.join(out, "data.npz"), t_obs=t_obs, G_obs=G_obs, x_T1=x_T1)

    # ---------------- unknown parameters: dde.Variable z, p = lo + (hi - lo) * map(z)
    unknown = cfg["unknown"]
    w = P["meal_time_window"]
    bounds = {**BOUNDS, **{f"m{j + 1}": tuple(P["meal_size_bounds"]) for j in range(3)},
              **{f"t{j + 1}": (tj - w, tj + w) for j, tj in enumerate(MEAL_T_TRAIN)}}
    truth = {**NOMINAL, **{f"m{j + 1}": q for j, q in enumerate(MEAL_Q_TRAIN)},
             **{f"t{j + 1}": tj for j, tj in enumerate(MEAL_T_TRAIN)}}
    tanh_map = P["map"] == "tanh"
    raw, init = {}, {}
    for name in unknown:
        lo, hi = bounds[name]
        frac = {"random": lambda: rng.uniform(*P["init_range"]), "mid": lambda: 0.5,
                "nominal": lambda: (truth[name] - lo) / (hi - lo)}[P["init"]]()
        init[name] = lo + frac * (hi - lo)
        raw[name] = dde.Variable(float(np.log(frac / (1 - frac)) / (2 if tanh_map else 1)))

    p_known = {k: torch.tensor(v, dtype=torch.float32) for k, v in NOMINAL.items()}
    meal_q_known = torch.tensor(MEAL_Q_TRAIN, dtype=torch.float32)
    meal_t_known = torch.tensor(MEAL_T_TRAIN, dtype=torch.float32)

    def params():
        p = dict(p_known)
        for name, z in raw.items():
            lo, hi = bounds[name]
            p[name] = lo + (hi - lo) * ((torch.tanh(z) + 1) / 2 if tanh_map else torch.sigmoid(z))
        return p

    def meals(p):
        tj = torch.stack([p[f"t{j + 1}"] for j in range(3)]) if "t1" in p else meal_t_known
        mj = torch.stack([p[f"m{j + 1}"] for j in range(3)]) if "m1" in p else meal_q_known
        return tj, mj

    # ---------------- DeepXDE problem
    # c_s = volume_s / 100: converts concentrations to the reference code's units (amount / 100)
    c = np.array([NOMINAL[v] for v in ("Vp", "Vi")] + [10 * NOMINAL["Vg"]] + [NOMINAL["Vp"]] * 3) / 100
    ref_units = L["residual_units"] == "reference"
    ode_system = make_ode(params, meals,
                          smooth_step=M["smooth_onset_width"] if "t1" in unknown else 0.0,
                          res_scale=c * S if ref_units else None,
                          half_step=M["meal_onset"] == "half", kI_min=M["kI_min"])
    geom = dde.geometry.TimeDomain(0, T1)
    data_bc = dde.icbc.PointSetBC(t_obs[:, None], (G_obs / S[2])[:, None], component=2)
    aux_bcs = [dde.icbc.PointSetBC(np.array([[T1]]), np.array([[x_T1[i] / S[i]]]), component=i)
               for i in range(6)] if aux_end else []
    conds = ([] if hard else make_ics(geom)) + [data_bc] + aux_bcs
    if C["points"] == "integer":
        data = dde.data.PDE(geom, ode_system, conds, num_domain=0, num_boundary=0,
                            anchors=np.arange(0, int(T1) + 1, dtype=float)[:, None])
    else:
        data = dde.data.PDE(geom, ode_system, conds, num_domain=C["n_ode"], num_boundary=2,
                            train_distribution="uniform")
    net = make_net(N["width"], N["depth"], feat_scale=N["feature_scale"] or 1.0 / T1)
    if hard:   # reference: network output scaled by [1, 1, 100, 1, 1, 1] in its units
        apply_hard_constraint(net, T1, X0, x_T1, np.array([1, 1, 100, 1, 1, 1]) / (c * S))
    model = dde.Model(data, net)
    loss_names = LOSS_ODE + ([] if hard else LOSS_IC) + ["data_G"] + (LOSS_AUX if aux_end else [])

    # ---------------- loss weights (order = ODE | IC | data | aux)
    Wt = L["weights"]
    w_data = Wt["data"] * (S[2] ** 2 if ref_units else 1.0)   # ref: data loss is the MSE of G [mg/dl]
    rest = ([] if hard else [Wt["ic"]] * 6) + [w_data] + ([Wt["aux"]] * 6 if aux_end else [])
    w1 = [0.0] * 6 + rest
    w2 = [float(v) for v in Wt["ode"]] + rest

    # ---------------- training
    hist_path = os.path.join(out, "params_history.csv")
    with open(hist_path, "w") as fh:
        fh.write("step," + ",".join(unknown) + "\n")
        fh.write("0," + ",".join(f"{init[n]:.8g}" for n in unknown) + "\n")
    callbacks = [ParamLogger(hist_path, unknown, params, TR["log_every"],
                             make_checkpointer(out, net, raw), TR["ckpt_every"])]
    variables = list(raw.values())
    install_stop_handler()
    t0 = time.time()

    if TR["iters1"] > 0:   # stage 1: supervised terms only
        model.compile("adam", lr=TR["lr"], loss_weights=w1, external_trainable_variables=variables)
        model.train(iterations=TR["iters1"], display_every=TR["log_every"], callbacks=callbacks)
    nh = TR["lr_halvings"]
    decay = ("step", max(1, TR["iters2"] // (nh + 1)), 0.5) if nh > 0 else None
    model.compile("adam", lr=TR["lr"], loss_weights=w2, external_trainable_variables=variables, decay=decay)
    losshistory, _ = model.train(iterations=TR["iters2"], display_every=TR["log_every"], callbacks=callbacks)
    loss_adam, lbfgs_used = float(np.sum(model.train_state.loss_train)), False
    if TR["lbfgs"] > 0 and not STOP["flag"]:    # stage 3
        losshistory, loss_adam, lbfgs_used = lbfgs_polish(model, net, raw, w2, TR["lbfgs"], out,
                                                          callbacks, TR["log_every"])
    elapsed = time.time() - t0

    # ---------------- save
    save_outputs(out, model, net, losshistory, loss_names)
    with torch.no_grad():
        p = params()
        inferred = {n: float(p[n]) for n in unknown}
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(dict(test=cfg["name"], case=cfg["case"], setup=cfg["setup"], unknown=unknown, init=init,
                       inferred=inferred, truth={n: truth[n] for n in unknown}, train_seconds=elapsed,
                       final_loss_adam=loss_adam, lbfgs_used=lbfgs_used,
                       stopped_early=STOP["flag"], final_step=int(model.train_state.step)), fh, indent=2)
    if STOP["flag"]:
        print(f"\nSTOPPED EARLY at step {model.train_state.step} (time limit); results saved")
    print(f"\nDone in {elapsed / 60:.1f} min -> {out}")
    for n in unknown:
        print(f"  {n:6s} true {truth[n]:10.5g}  init {init[n]:10.5g}  inferred {inferred[n]:10.5g}"
              f"  err {100 * (inferred[n] / truth[n] - 1):+6.1f}%")


if __name__ == "__main__":
    main()
