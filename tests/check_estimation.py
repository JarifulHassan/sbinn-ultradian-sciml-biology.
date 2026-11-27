"""
Step-by-step verification of the SBINN estimation pipeline (no training).

    python tests/check_estimation.py      (from the repository root)

Checks
 1. Model: rhs f(x; p) equals the time derivative of the exact solution (finite differences).
 2. ODE residual (DeepXDE, sbinn.model.make_ode): plugging the exact solution and the true parameters into the
    residual gives ~0 (sharp meal onset; and smoothed onset used when meal times are unknown).
 3. Meal input: torch IG inside the residual == numpy intake() used for the data.
 4. Parameter mapping: lo + (hi-lo)*sigmoid(z) == authors' l*tanh(z/2) + l + lo, stays inside bounds.
 5. Loss assembly: targets of IC / data / aux conditions, and the order of the loss terms
    (6 ODE, 6 IC, data, 6 aux) matching the loss_weights used in inverse.py.
 6. Gradients: every unknown of every test case receives a gradient from the ODE loss only.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from sbinn.physics import (MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, STATE_NAMES, STATE_SCALE, T_END, X0, intake,
                     rhs_terms, simulate)
from sbinn.model import S, dde, make_ics, make_net, make_ode, torch  # noqa: E402

ok_all = True


def report(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


# ---------------------------------------------------------------- 1. model vs exact derivative
h = 0.01
t_fine = np.arange(0, T_END + h / 2, h)
x_fine = simulate(NOMINAL, t_fine)
dxdt_fd = np.gradient(x_fine, h, axis=0)
IG_fine = intake(t_fine, NOMINAL["k"], MEAL_T_TRAIN, MEAL_Q_TRAIN)
f_fine = np.stack(rhs_terms([x_fine[:, i] for i in range(6)], NOMINAL, IG_fine), axis=1)
away = np.all(np.abs(t_fine[:, None] - MEAL_T_TRAIN[None, :]) > 0.05, axis=1)  # skip the IG jumps
err1 = np.abs(dxdt_fd - f_fine)[away].max(axis=0) / np.abs(f_fine).max(axis=0)
report("1. rhs f(x;p) = dx/dt of the exact solution (FD accuracy ~1e-4)", err1.max() < 1e-3,
       "max rel. err per state: " + ", ".join(f"{n} {e:.1e}" for n, e in zip(STATE_NAMES, err1)))

# ---------------------------------------------------------------- 2. DeepXDE residual at the exact solution
# y(t) = exact scaled solution, piecewise-linear in t (differentiable through torch) -> d y/dt = FD slope
tf_ = torch.tensor(t_fine, dtype=torch.float64)
yf = torch.tensor(x_fine / STATE_SCALE, dtype=torch.float64)


def exact_y(t):
    idx = torch.clamp(torch.searchsorted(tf_, t.detach()[:, 0].double()) - 1, 0, len(tf_) - 2)
    w = ((t[:, 0].double() - tf_[idx]) / h)[:, None]
    return ((1 - w) * yf[idx] + w * yf[idx + 1]).float()


p_true = {k: torch.tensor(v, dtype=torch.float32) for k, v in NOMINAL.items()}
meals = (torch.tensor(MEAL_T_TRAIN, dtype=torch.float32), torch.tensor(MEAL_Q_TRAIN, dtype=torch.float32))
t_test = np.linspace(0.5, T_END - 0.5, 3000)
t_test = t_test[np.all(np.abs(t_test[:, None] - MEAL_T_TRAIN[None, :]) > 10, axis=1)]  # away from meals
for smooth, label in [(0.0, "sharp meal onset"), (2.0, "smoothed onset (unknown t_j)")]:
    ode = make_ode(lambda: p_true, lambda _: meals, smooth_step=smooth)
    t_t = torch.tensor(t_test[:, None], dtype=torch.float32, requires_grad=True)
    y_t = exact_y(t_t)
    res = torch.cat(ode(t_t, y_t), dim=1).detach().numpy()
    dde.grad.clear()
    # compare with the size of each scaled term T*f_s/S_s
    xs = simulate(NOMINAL, t_test)
    fs = np.stack(rhs_terms([xs[:, i] for i in range(6)], NOMINAL,
                            intake(t_test, NOMINAL["k"], MEAL_T_TRAIN, MEAL_Q_TRAIN)), axis=1)
    rel = np.abs(res).max(axis=0) / (T_END * np.abs(fs).max(axis=0) / STATE_SCALE)
    tol = 1e-3 if smooth == 0 else 2 * np.exp(-10 / smooth)  # smoothed onset: sigmoid tail 10 min from a meal
    report(f"2. residual(exact solution, true p) ~ 0, {label}", rel.max() < tol,
           "max rel.: " + ", ".join(f"{n} {e:.1e}" for n, e in zip(STATE_NAMES, rel)))

# ---------------------------------------------------------------- 3. meal input torch vs numpy
t_chk = torch.linspace(0, T_END, 1801)[:, None]
dt = t_chk - meals[0][None, :]
IG_torch = torch.sum((dt >= 0).float() * meals[1] * p_true["k"] * torch.exp(-p_true["k"] * dt.clamp(min=0)),
                     dim=1).numpy()
IG_np = intake(t_chk[:, 0].numpy(), NOMINAL["k"], MEAL_T_TRAIN, MEAL_Q_TRAIN)
report("3. IG(t) in the residual == IG(t) used to generate data",
       np.allclose(IG_torch, IG_np, rtol=1e-5, atol=1e-3), f"max |diff| {np.abs(IG_torch - IG_np).max():.1e} mg/min")

# ---------------------------------------------------------------- 4. parameter mapping
z = torch.linspace(-20, 20, 401)
lo, hi = 0.2 * 6.6, 1.8 * 6.6
ours = lo + (hi - lo) * torch.sigmoid(z)
l = (hi - lo) / 2
authors = l * torch.tanh(z / 2) + l + lo
report("4. sigmoid bound map == authors' tanh map, inside bounds",
       torch.allclose(ours, authors, atol=1e-5) and bool((ours >= lo).all() and (ours <= hi).all()),
       f"max |diff| {float((ours - authors).abs().max()):.1e}")

# ---------------------------------------------------------------- 5. loss assembly (targets + order)
rng = np.random.default_rng(0)
t_obs = np.sort(rng.uniform(0, T_END, 360))
x_ref = simulate(NOMINAL, np.concatenate([[0.0], t_obs, [T_END]]))
G_obs, x_T1 = x_ref[1:-1, 2], x_ref[-1]
geom = dde.geometry.TimeDomain(0, T_END)
ics = make_ics(geom)
data_bc = dde.icbc.PointSetBC(t_obs[:, None], (G_obs / S[2])[:, None], component=2)
aux = [dde.icbc.PointSetBC(np.array([[T_END]]), np.array([[x_T1[i] / S[i]]]), component=i) for i in range(6)]
ode = make_ode(lambda: p_true, lambda _: meals)
data = dde.data.PDE(geom, ode, ics + [data_bc] + aux, num_domain=2000, num_boundary=2, train_distribution="uniform")
ic_vals = np.array([float(np.asarray(ic.func(np.zeros((1, 1)), 0, 1, None)).ravel()[0]) for ic in ics])
ok5 = (np.allclose(ic_vals, X0 / S) and np.allclose(data_bc.values.numpy().ravel() if hasattr(data_bc.values, "numpy")
                                                    else np.asarray(data_bc.values).ravel(), G_obs / S[2])
       and all(np.isclose(float(np.asarray(a.values if not hasattr(a.values, "numpy") else a.values.numpy()).ravel()[0]),
                          x_T1[i] / S[i]) for i, a in enumerate(aux))
       and np.isclose(data.train_x_all.min(), 0) and np.isclose(data.train_x_all.max(), T_END))
report("5a. IC / data / aux targets are x0/S, G_obs/S_G, x(1800)/S; t=0 and t=1800 are training points", ok5)
# order: with a zero network output, IC losses are (x0_s/S_s)^2, data loss mean((G/S)^2), aux (x_T1/S)^2
net = make_net()
for prm in net.parameters():
    torch.nn.init.zeros_(prm)
model = dde.Model(data, net)
model.compile("adam", lr=1e-3)
model.train(iterations=0, display_every=1, verbose=0)
L = np.asarray(model.train_state.loss_train)
expect_ic = (X0 / S) ** 2
expect_data = np.mean((G_obs / S[2]) ** 2)
expect_aux = (x_T1 / S) ** 2
ok5b = (len(L) == 19 and np.allclose(L[6:12], expect_ic, rtol=1e-4) and np.isclose(L[12], expect_data, rtol=1e-4)
        and np.allclose(L[13:19], expect_aux, rtol=1e-4))
report("5b. loss order = [6 ODE | 6 IC | data | 6 aux] (matches loss_weights in inverse.py)", ok5b,
       f"IC {np.round(L[6:12], 3)}, data {L[12]:.3f}, aux {np.round(L[13:19], 3)}")

# ---------------------------------------------------------------- 6. gradients for every unknown
from sbinn.config import load_yaml  # noqa: E402

CASES = {k: v["unknown"] for k, v in load_yaml("cases.yaml").items()}

t_g = torch.tensor(t_test[::10, None], dtype=torch.float32, requires_grad=True)
y_g = exact_y(t_g) * 1.02  # slightly off the solution so the residual is not exactly zero
missing = {}
for case, names in CASES.items():
    z = {n: torch.tensor(0.3, requires_grad=True) for n in names}

    def params(z=z):
        p = dict(p_true)
        for n, v in z.items():
            if n in p:
                p[n] = p[n] * (1 + 0.1 * torch.tanh(v))
        return p

    def meal_fn(p, z=z):
        tj = torch.stack([meals[0][j] + z[f"t{j+1}"] for j in range(3)]) if "t1" in z else meals[0]
        mj = torch.stack([meals[1][j] * (1 + 0.1 * torch.tanh(z[f"m{j+1}"])) for j in range(3)]) if "m1" in z \
            else meals[1]
        return tj, mj

    ode = make_ode(params, meal_fn, smooth_step=2.0 if "t1" in names else 0.0)
    loss = sum((r ** 2).mean() for r in ode(t_g, y_g))
    grads = torch.autograd.grad(loss, list(z.values()), allow_unused=True)
    dde.grad.clear()
    missing[case] = [n for n, g in zip(names, grads) if g is None or g.abs() == 0]
report("6. every unknown of every case gets a gradient from the ODE loss",
       all(len(v) == 0 for v in missing.values()),
       "; ".join(f"{c}: {len(CASES[c])} unknowns" + (f" MISSING {v}" if v else "") for c, v in missing.items()))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
