"""
FORWARD problem: all 20 parameters and the meals are known; the SBINN must solve the ODE system
on [0, 1800] min from the initial condition alone (no measurements).

    loss = sum_s w_ode_s * L_ode_s  +  w_ic * sum_s L_ic_s

    python forward.py                      # settings: configs/forward.yaml
    python forward.py --device cuda
    python forward.py --quick              # smoke test
    python forward.py --set training.iters=50000
Results: runs/forward_seed<seed>/  (then: python postprocess.py runs/forward_seed0)
"""
import argparse
import json
import os
import time

from sbinn.config import ROOT, apply_overrides, load_yaml, merge, save_yaml
from sbinn.model import (LOSS_IC, LOSS_ODE, STOP, ParamLogger, dde, install_stop_handler, lbfgs_polish,
                         make_checkpointer, make_ics, make_net, make_ode, save_outputs, setup, torch)
from sbinn.physics import MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, T_END


def get_config(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short smoke test (the `quick` section of the config)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, help="cpu | cuda")
    ap.add_argument("--out", default=None, help="output directory (default runs/forward_seed<seed>)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = ap.parse_args(argv)
    cfg = load_yaml("forward.yaml")
    quick = cfg.pop("quick", {})
    if args.quick:
        cfg = merge(cfg, quick)
    apply_overrides(cfg, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    cfg["name"] = "forward"
    return cfg, args.out or str(ROOT / "runs" / f"forward_seed{cfg['seed']}")


def main():
    cfg, out = get_config()
    N, Wt, TR = cfg["network"], cfg["loss"]["weights"], cfg["training"]
    setup(cfg["seed"], cfg["device"])
    os.makedirs(out, exist_ok=True)
    save_yaml(cfg, os.path.join(out, "config.yaml"))

    # All parameters known
    p_known = {k: torch.tensor(v, dtype=torch.float32) for k, v in NOMINAL.items()}
    meals = (torch.tensor(MEAL_T_TRAIN, dtype=torch.float32), torch.tensor(MEAL_Q_TRAIN, dtype=torch.float32))

    geom = dde.geometry.TimeDomain(0, T_END)
    ode_system = make_ode(lambda: p_known, lambda _: meals)
    data = dde.data.PDE(geom, ode_system, make_ics(geom), num_domain=cfg["collocation"]["n_ode"], num_boundary=2,
                        train_distribution="uniform")
    net = make_net(N["width"], N["depth"], feat_scale=N["feature_scale"] or 1.0 / T_END)
    model = dde.Model(data, net)

    weights = [float(v) for v in Wt["ode"]] + [Wt["ic"]] * 6
    callbacks = [ParamLogger(None, [], None, TR["log_every"], make_checkpointer(out, net, {}), TR["ckpt_every"])]
    install_stop_handler()
    t0 = time.time()
    nh = TR["lr_halvings"]
    decay = ("step", max(1, TR["iters"] // (nh + 1)), 0.5) if nh > 0 else None
    model.compile("adam", lr=TR["lr"], loss_weights=weights, decay=decay)
    losshistory, _ = model.train(iterations=TR["iters"], display_every=TR["log_every"], callbacks=callbacks)
    loss_adam, lbfgs_used = float("nan"), False
    if TR["lbfgs"] > 0 and not STOP["flag"]:
        losshistory, loss_adam, lbfgs_used = lbfgs_polish(model, net, {}, weights, TR["lbfgs"], out,
                                                          callbacks, TR["log_every"])
    elapsed = time.time() - t0

    save_outputs(out, model, net, losshistory, LOSS_ODE + LOSS_IC)
    with open(os.path.join(out, "params_history.csv"), "w") as fh:
        fh.write("step\n")
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(dict(test="forward", case="forward", setup="ours", unknown=[], init={}, inferred={}, truth={},
                       train_seconds=elapsed, final_loss_adam=loss_adam, lbfgs_used=lbfgs_used,
                       stopped_early=STOP["flag"], final_step=int(model.train_state.step)), fh, indent=2)
    print(f"\nDone in {elapsed / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
