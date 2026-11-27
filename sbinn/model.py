"""
DeepXDE building blocks for the ultradian SBINN (used by forward.py and inverse.py).

    make_net        dde.nn.FNN with input scaling t/T and the feature layer (t/T, sin(k t/T), k = 1..5)
    make_ode        ODE residuals of the 6 equations, written with dde.grad.jacobian
    make_ics        dde.icbc.IC for the 6 states at t = 0
    ParamLogger     callback: physical parameter values -> params_history.csv, periodic checkpoints
    lbfgs_polish    final L-BFGS stage, reverted if it does not lower the loss
    save_outputs    loss history, network prediction, weights
"""
import os
import signal

os.environ["DDE_BACKEND"] = "pytorch"   # the code below is written for the PyTorch backend

import deepxde as dde  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .physics import STATE_NAMES, STATE_SCALE, T_END, X0, rhs_terms  # noqa: E402

S = STATE_SCALE


def setup(seed, device):
    if device != "cpu":
        torch.set_default_device(device)
    dde.config.set_random_seed(seed)


def make_net(width=128, depth=4, feat_scale=1.0 / T_END):
    """x_tilde(t) = FNN(e(c t)), c = feat_scale (default 1/T; reference code: 0.01); outputs are x / S."""
    net = dde.nn.FNN([6] + [width] * depth + [6], "swish", "Glorot normal")
    net.apply_feature_transform(
        lambda t: torch.cat([t * feat_scale] + [torch.sin(k * t * feat_scale) for k in range(1, 6)], dim=1))
    return net


def apply_hard_constraint(net, t_end, x_start, x_end, mult):
    """Reference-code output transform (scaled units y = x / S):
    y(t) = linear(y(0) -> y(t_end)) + tanh(t) tanh(t_end - t) * mult * NN(t), so y(0), y(t_end) are exact."""
    y0 = torch.tensor(x_start / S, dtype=torch.float32)
    y1 = torch.tensor(x_end / S, dtype=torch.float32)
    m = torch.tensor(mult, dtype=torch.float32)
    net.apply_output_transform(
        lambda t, y: y0 + (y1 - y0) * t / t_end + torch.tanh(t) * torch.tanh(t_end - t) * m * y)


def make_ode(params_fn, meal_fn, smooth_step=0.0, res_scale=None, half_step=False, kI_min=1e-6):
    """Return ode_system(t, y) for dde.data.PDE.

    params_fn()  -> dict of the 20 model parameters (torch scalars; unknowns depend on dde.Variable)
    meal_fn(p)   -> (meal times [min], meal sizes [mg]), tensors of length 3
    smooth_step  -> if > 0, the meal onset 1[t >= t_j] is replaced by sigmoid((t - t_j)/smooth_step) so that
                    the loss has a gradient w.r.t. unknown meal times t_j (hidden3, hidden4)
    res_scale    -> per-state factor c_s of the residual (default T for all states)
    half_step    -> onset 0.5*(sign(t - t_j) + 1), i.e. 1/2 exactly at t = t_j (reference code)
    kI_min       -> lower clamp of kappa*Ii inside f3 (reference code: 1e-3)
    Residual of state s, in scaled units:  r_s = c_s * ( d y_s/dt - f_s(S*y; p) / S_s ).
    """
    scale = torch.tensor(S, dtype=torch.float32)
    rs = [T_END] * 6 if res_scale is None else [float(c) for c in res_scale]

    def ode_system(t, y):
        p = params_fn()
        x = y * scale
        meal_t, meal_q = meal_fn(p)
        dt = t - meal_t[None, :]
        decay = meal_q * p["k"] * torch.exp(-p["k"] * dt.clamp(min=0))
        if smooth_step > 0:
            onset = torch.sigmoid(dt / smooth_step)
        elif half_step:
            onset = 0.5 * (torch.sign(dt) + 1)
        else:
            onset = (dt >= 0).to(decay.dtype)
        IG = torch.sum(onset * decay, dim=1, keepdim=True)
        f = rhs_terms([x[:, i:i + 1] for i in range(6)], p, IG, lib=torch, kI_min=kI_min)
        return [rs[i] * (dde.grad.jacobian(y, t, i=i, j=0) - f[i] / scale[i]) for i in range(6)]

    return ode_system


def make_ics(geom):
    """x_s(0) = X0_s for all 6 states (in scaled units)."""
    def on_initial(_, on_initial):
        return on_initial

    def ic_value(i):  # one-argument function (DeepXDE reads a 2-argument func as (x, aux_var))
        return lambda t: np.full((len(t), 1), X0[i] / S[i])

    return [dde.icbc.IC(geom, ic_value(i), on_initial, component=i) for i in range(6)]


STOP = {"flag": False}   # set by SIGUSR1 / SIGTERM (job time limit): training ends early, results are saved


def install_stop_handler():
    """On SIGUSR1 or SIGTERM: finish the current step, skip the remaining training, save the results as usual."""
    def handler(signum, _frame):
        if not STOP["flag"]:
            print(f"\n*** signal {signum}: stopping training early, saving results", flush=True)
        STOP["flag"] = True
    for name in ("SIGUSR1", "SIGTERM"):
        if hasattr(signal, name):   # SIGUSR1 does not exist on Windows
            signal.signal(getattr(signal, name), handler)


class ParamLogger(dde.callbacks.Callback):
    """Every `every` steps: append physical parameter values to CSV; every `ckpt_every` steps: checkpoint.
    Also ends training at once when STOP is set (see install_stop_handler)."""

    def __init__(self, path, names, params_fn, every, ckpt_fn=None, ckpt_every=50000):
        super().__init__()
        self.path, self.names, self.params_fn = path, names, params_fn
        self.every, self.ckpt_fn, self.ckpt_every = every, ckpt_fn, ckpt_every

    def on_epoch_end(self):
        if STOP["flag"]:
            self.model.stop_training = True
        step = self.model.train_state.step
        if self.names and step % self.every == 0:
            with torch.no_grad():
                p = self.params_fn()
                vals = ",".join(f"{float(p[n]):.8g}" for n in self.names)
            with open(self.path, "a") as fh:
                fh.write(f"{step},{vals}\n")
        if self.ckpt_fn and step > 0 and step % self.ckpt_every == 0:
            self.ckpt_fn(step)


def make_checkpointer(out, net, raw):
    def save(step, name="checkpoint.pt"):
        torch.save(dict(step=step, net=net.state_dict(),
                        raw={k: v.detach().clone() for k, v in raw.items()}), os.path.join(out, name))
    return save


def total_loss(model):
    return float(np.sum(model.train_state.loss_train))


def lbfgs_polish(model, net, raw, weights, iters, out, callbacks, display_every):
    """Stage 3: L-BFGS from the Adam solution; reverted to the Adam result if the loss does not decrease."""
    loss_adam = total_loss(model)
    make_checkpointer(out, net, raw)(model.train_state.step, "checkpoint_adam.pt")
    dde.optimizers.set_LBFGS_options(maxiter=iters)
    model.compile("L-BFGS", loss_weights=weights, external_trainable_variables=list(raw.values()) or None)
    losshistory, _ = model.train(display_every=display_every, callbacks=callbacks)
    loss_lbfgs = total_loss(model)
    used = bool(np.isfinite(loss_lbfgs) and loss_lbfgs < loss_adam)
    print(f"L-BFGS: total loss {loss_adam:.3e} -> {loss_lbfgs:.3e} "
          f"({'kept' if used else 'reverted to the Adam result'})")
    if not used:
        ck = torch.load(os.path.join(out, "checkpoint_adam.pt"))
        net.load_state_dict(ck["net"])
        with torch.no_grad():
            for k, v in ck["raw"].items():
                raw[k].copy_(v)
    return losshistory, loss_adam, used


def save_outputs(out, model, net, losshistory, loss_names):
    np.savez(os.path.join(out, "loss_history.npz"), steps=np.array(losshistory.steps),
             loss_train=np.array(losshistory.loss_train), names=np.array(loss_names))
    t_grid = np.linspace(0, T_END, 1801)
    np.savez(os.path.join(out, "nn_prediction.npz"), t=t_grid, x=model.predict(t_grid[:, None]) * S)
    torch.save(net.state_dict(), os.path.join(out, "net.pt"))


LOSS_ODE = [f"ode_{s}" for s in STATE_NAMES]
LOSS_IC = [f"ic_{s}" for s in STATE_NAMES]
LOSS_AUX = [f"aux_{s}" for s in STATE_NAMES]
