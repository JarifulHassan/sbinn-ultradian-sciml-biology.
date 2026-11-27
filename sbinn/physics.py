"""
Ultradian glucose-insulin model (Sturis et al. 1991; Yazdani et al. 2020, S4 Text) — physics only, no DeepXDE.
All values come from configs/model.yaml.

States in concentration form (all O(10-100)):
    Ip, Ii  : plasma / interstitial insulin   [uU/ml]  (= amount / volume)
    G       : glucose                          [mg/dl]
    h1..h3  : delay filter of Ip               [uU/ml]
Meal sizes m_j in mg (60 g -> 60e3), IG(t) in mg/min.
The paper's Fig 8 plots insulin *amounts* (Ip*Vp, Ii*Vi).
Mathematically identical to the amount form of the reference code (checked to ~1e-8).
"""
import numpy as np
from scipy.integrate import solve_ivp

from .config import load_yaml

_M = load_yaml("model.yaml")

NOMINAL = {k: float(v) for k, v in _M["nominal"].items()}      # "true" parameter values
PARAM_ORDER = list(NOMINAL.keys())
_lo, _hi = _M["bounds_default_factor"]
BOUNDS = {p: (_lo * v, _hi * v) for p, v in NOMINAL.items()}    # inverse-problem search ranges
BOUNDS.update({p: tuple(float(b) for b in v) for p, v in _M["bounds"].items()})

MEAL_T_TRAIN = np.array(_M["meals"]["train"]["times"], dtype=float)
MEAL_Q_TRAIN = np.array(_M["meals"]["train"]["sizes"], dtype=float)
MEAL_T_FORECAST = np.array(_M["meals"]["forecast"]["times"], dtype=float)
MEAL_Q_FORECAST = np.array(_M["meals"]["forecast"]["sizes"], dtype=float)

X0 = np.array(_M["initial_state"], dtype=float)
STATE_NAMES = list(_M["state_names"])
STATE_SCALE = np.array(_M["state_scale"], dtype=float)
T_END = float(_M["t_end"])
T_FORECAST = float(_M["t_forecast"])


def rhs_terms(x, p, IG, lib=np, kI_min=1e-6):
    """Right-hand side f(x; p) for x = [Ip, Ii, G, h1, h2, h3] (arrays). Works with numpy or torch."""
    Ip, Ii, G, h1, h2, h3 = x

    def exp(z):  # clamped argument: no inf/NaN if a network output is briefly unphysical
        return np.exp(np.clip(z, -60, 60)) if lib is np else lib.exp(z.clamp(-60, 60))

    f1 = p["Rm"] / (1 + exp(-10 * G / p["C1"] + p["a1"]))              # G/Vg [mg/L] = 10 * G [mg/dl]
    f2 = p["Ub"] * (1 - exp(-10 * G / p["C2"]))
    kI = Ii * (1 + p["Vi"] / (p["E"] * p["ti"])) / p["C4"]                 # kappa * Ii(amount)
    kI = lib.clip(kI, kI_min, None) if lib is np else kI.clamp(min=kI_min)
    f3G = (p["U0C3"] + p["UmC3"] / (1 + kI ** (-p["beta"]))) * 10 * G      # f3(Ii) * G(amount) / Vg
    f4 = p["Rg"] / (1 + exp(p["alpha"] * (h3 / p["C5"] - 1)))
    ex = p["E"] * (Ip - Ii)
    return [
        (f1 - ex) / p["Vp"] - Ip / p["tp"],
        ex / p["Vi"] - Ii / p["ti"],
        (f4 + IG - f2 - f3G) / (10 * p["Vg"]),
        (Ip - h1) / p["td"],
        (h1 - h2) / p["td"],
        (h2 - h3) / p["td"],
    ]


def intake(t, k, meal_t, meal_q):
    """Nutritional driver IG(t) = sum_j m_j k exp(k (t_j - t)) for t >= t_j  [mg/min] (numpy)."""
    t = np.atleast_1d(t)[:, None]
    on = t >= meal_t[None, :]
    return np.sum(np.where(on, meal_q * k * np.exp(np.minimum(k * (meal_t - t), 0)), 0.0), axis=1)


def simulate(p, t_eval, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN, x0=X0):
    """Reference solution with scipy LSODA (ground truth / forecasting). Returns (len(t_eval), 6)."""
    def f(t, x):
        return rhs_terms(x, p, intake(t, p["k"], meal_t, meal_q)[0])
    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method="LSODA",
                    max_step=1.0, rtol=1e-8, atol=1e-8)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T
