# SBINN for the ultradian glucose-insulin model

A **scientific machine learning (SciML)** project: a systems-biology-informed neural network (SBINN), the ODE
version of a physics-informed neural network (PINN), for the ultradian endocrine model of Sturis et al. (1991).
The network is trained on the model equations and a few glucose measurements, and recovers the unknown
physiological parameters and the unmeasured insulin dynamics.

This repository reproduces the ultradian test cases of

> A. Yazdani, L. Lu, M. Raissi, G. E. Karniadakis, *Systems biology informed deep learning for inferring
> parameters and hidden dynamics*, PLoS Comput Biol 16(11): e1007575, 2020.

- **Forward problem:** all parameters are known; the network solves the 6 ODEs from the initial state alone.
- **Inverse problem:** only glucose `G` is measured (360 points in 0-1800 min); the network infers up to 20 model
  parameters together with the 5 unobserved states. In the paper's hidden-nutrition tests the meal sizes (and times)
  are unknown as well.

Built with [DeepXDE](https://github.com/lululxvi/deepxde) (PyTorch backend).
All plots and tables are in [`notebooks/results.ipynb`](notebooks/results.ipynb).

Author: Jariful Hassan, Junior Research Fellow (JRF), Scientific Machine Learning, IIT Bombay.

## Results

Median |relative parameter error| over the inferred parameters, glucose data only, noise-free, as in the paper.
All parameters start at **random** values (the paper's setup starts at the true values, see below).

| Case (paper name) | Code name | Inferred | Paper | This work | Hidden states, max rel. L2 | Forecast G, rel. L2 |
|---|---|---|---|---|---|---|
| Forward problem | `forward` | 0 | - | all 6 states within 0.16-0.65 % | - | - |
| Test 1 (Table 5) | `test1` | 17 | 5.2 % | **1.7 %** | 2.0 % | 0.12 % |
| Test 2 (Table 5) | `test2` | 20 | 5.6 % | 16.7 % | 19 % | 1.1 % |
| HN Test 1 (S4 Table, hidden nutrition) | `hidden1` | 17 + 3 meal sizes | 2.4 % | **1.8 %** | 3.5 % | 0.28 % |
| HN Test 2 (S4 Table, hidden nutrition) | `hidden2` | 20 + 3 meal sizes | 28 % | **3.0 %** | 4.9 % | 0.28 % |
| HN Test 3 (S4 Table, hidden nutrition) * | `hidden3` | 12 + 3 meal times + 3 sizes | 0.2 % | 46 % | 54 % | 13 % |
| HN Test 4 (S4 Table, hidden nutrition) * | `hidden4` | 12 + 3 meal times + 3 sizes | 69 % (fails) | 14.5 % | 26 % | 3.3 % |

Tests 1, 2 and HN Tests 1, 2: best of 4 (Tests) or 2 (HN Tests) random starts, chosen by the lowest final
training loss. \* HN Tests 3 and 4: single run with an earlier training setup, no multi-start yet.
Forecast: the ODE is solved with the inferred parameters for an unseen 100 g meal at t = 2000 min (paper Fig 8).

### Main findings

1. **The time scaling of the feature layer matters.** The paper's text uses t/T (T = 1800 min) for the input
   features sin(k t/T); the authors' code uses 0.01 t. With t/T the fastest feature has a period of about 2260 min,
   longer than the training window, and the network cannot fit `G` (data loss stuck at 2.0). With 0.01 t the
   fastest period is 126 min and the data loss drops to 0.008.
2. **The published setup starts at the answer.** With search ranges (0.2 p, 1.8 p) and a tanh map, the initial
   value (middle of the range) is the true value. Weakly identifiable parameters then stay there. Started at the
   true values, the same training gives 5.1 / 8.6 / 5.7 / 19 % (Test 1, Test 2, HN Tests 1, 2).
3. **From random starts a single run often ends in a wrong local minimum** (Test 1: 1.7-19 % over 4 seeds).
   Running several seeds and keeping the one with the lowest final loss (data + ODE residual) fixes this. The
   selection uses only the measured glucose, never the true parameters.
4. **C2 is not identifiable from glucose.** The term f2 = Ub (1 - exp(-G/(C2 Vg))) is saturated, so C2 hardly
   changes `G`: every run gives C2 = 51-54 (true 144); the paper reports 52.6. The volumes enter only as ratios
   (Rg/Vg, Ub/Vg, m/Vg), which makes Test 2 harder: the lowest-loss seed is not the most accurate one.

## Model

```
dIp/dt = f1(G) - E (Ip/Vp - Ii/Vi) - Ip/tp              f1 = Rm / (1 + exp(-G/(Vg C1) + a1))
dIi/dt = E (Ip/Vp - Ii/Vi) - Ii/ti                      f2 = Ub (1 - exp(-G/(Vg C2)))
dG/dt  = f4(h3) + IG(t) - f2(G) - f3(Ii) G              f3 = (U0 + Um / (1 + (kappa Ii)^-beta)) / (Vg C3)
dh1/dt = (Ip - h1)/td                                   f4 = Rg / (1 + exp(alpha (h3/(Vp C5) - 1)))
dh2/dt = (h1 - h2)/td                                   kappa = (1/Vi + 1/(E ti)) / C4
dh3/dt = (h2 - h3)/td                                   IG(t) = sum_j m_j k exp(k (t_j - t)),  t >= t_j
```

States: plasma insulin Ip, interstitial insulin Ii, glucose G and a three-stage delay h1, h2, h3. Meals
(t_j, m_j) = (300 min, 60 g), (650 min, 40 g), (1100 min, 50 g); initial state x(0) = (12, 4, 110, 0, 0, 0).
The code uses the equivalent concentration form (Ip, Ii in uU/ml, G in mg/dl); it agrees with the authors' amount
form to about 1e-8.

## Method

```
t -> features (0.01 t, sin(0.01 k t), k = 1..5) -> FNN (swish) -> output scaling / transform -> x(t) = (Ip, Ii, G, h1, h2, h3)
```

- **ODE residual:** r_s = dx_s/dt - f_s(x, t; p), with dx_s/dt from automatic differentiation of each output
  separately, on collocation points in [0, T].
- **Forward:** loss = ODE residual + 10 x initial condition; only the network weights are trained.
- **Inverse:** loss = ODE residual + glucose data. Each unknown parameter is trained as
  p_i = l_i + (u_i - l_i) (1 + tanh z_i) / 2, so it always stays inside its search range [l_i, u_i].
  x(0) and x(T) are built into the network output (hard constraint, as in the authors' code):
  x(t) = x(0) + t/T (x(T) - x(0)) + tanh(t) tanh(T - t) NN(t).
- **Training:** Adam, learning rate 0.001. Inverse: 2,000 iterations on the data loss only, then 600,000
  (Tests) or 1,500,000 (HN Tests) iterations on the full loss, as in paper Table 1. Forward: 100,000 Adam
  iterations (learning rate halved 6 times) + 10,000 L-BFGS iterations.

| | Forward | Inverse, final (Tests 1, 2; HN Tests 1, 2) | Inverse, HN Tests 3, 4 |
|---|---|---|---|
| Network | 4 x 128 | 3 x 128 | 4 x 128 |
| x(0), x(T) | x(0) as loss term (weight 10) | hard constraint | loss terms (weight 10) |
| Collocation points | 2000 equispaced | 1800 (every minute) | 2000 equispaced |
| Data | none | 362 G values | 360 G values |
| Loss weights | ODE 1, IC 10 | ODE (1, 1, 0.01, 1, 1, 1), data 0.01 | ODE 1, IC/aux 10, data 100 |
| Learning rate | 0.001, halved 6 times | 0.001 constant | 0.001, halved 6 times |
| L-BFGS | 10,000 iterations | none | 10,000 iterations |
| Initial parameters | - | random, middle 80 % of the range | random, middle 80 % of the range |
| Seeds | 1 | 4 (Tests) / 2 (HN Tests), lowest loss kept | 1 |

## Repository layout

```
configs/                 all settings (YAML)
  model.yaml             parameters (nominal values, units, search ranges), meals, initial state, scaling
  forward.yaml           forward problem: network, loss weights, training
  inverse.yaml           inverse problem, shared by all cases ("ours" setup)
  reference.yaml         overrides for the authors' training recipe ("reference" setup, used for the final runs)
  cases.yaml             the six inverse test cases: which parameters are unknown
sbinn/                   library code
  physics.py             model equations, reference ODE solver (SciPy LSODA)
  model.py               DeepXDE parts: network + feature layer, ODE residual, ICs, hard constraint, logging, L-BFGS
  config.py              YAML loading, merging, --set overrides
forward.py               forward problem
inverse.py               inverse problems
postprocess.py           parameter tables, forecast (unseen meal at t = 2000), error metrics
pick_best.py             multi-start: choose the seed with the lowest final loss
make_plots.py            postprocess + all figures without Jupyter (runs the notebook headless)
notebooks/
  results.ipynb          all results: states, forecasts, parameters vs the paper, training curves
tests/
  check_estimation.py    checks of the pipeline without training (residual = 0 at the exact solution, ...)
runs/                    results of every training run (settings, inferred parameters, loss and parameter histories)
runs_rand/               all multi-start seeds of the final runs + the selection (best_<case>.csv)
hpc/                     SLURM job script and all logs of the runs (see below)
```

## Training runs and HPC logs

All runs were trained on a SLURM cluster with NVIDIA H100 GPUs (several runs per GPU, 12 h job limit), in three
rounds. Every run folder contains the exact settings (`config.yaml`), the inferred parameters (`result.json`,
`params_table.csv`) and the loss and parameter histories; network weights are not included.

| Round | Date (2026) | Run folders | What changed |
|---|---|---|---|
| 1 | Nov 21-22 | `hpc/logs/rounds_1_2/`, `hpc/slurm/job_1..4.*` | first full runs, features t/T (paper text): `G` could not be fitted; results overwritten in round 2 |
| 2 | Nov 23-24 | `runs/<case>_seed0`, `hpc/slurm/job_tests.*`, `job_hidden_a/b.*` | features 0.01 t; single random start: wrong local minima (11-62 %) |
| reference | Nov 21-22 | `runs/<case>_ref_seed0` | authors' training recipe started at the true values (for comparison) |
| 3 (final) | Nov 24-25 | `runs_rand/<case>_seed<s>`, `hpc/logs/round_3_multistart/`, `hpc/slurm/job_rand_*`, `slurm_1007*` | authors' recipe + random starts, 4 or 2 seeds, lowest loss kept |

Results in the table above: `runs/forward_seed0`; the best seeds `runs/test1_rand_seed3`, `runs/test2_rand_seed3`,
`runs/hidden1_rand_seed0`, `runs/hidden2_rand_seed0` (copies of the chosen folders in `runs_rand/`, see
`runs_rand/best_<case>.csv`); `runs/hidden3_seed0`, `runs/hidden4_seed0` (round 2).
In the logs, cluster account names, home paths and device IDs are replaced by placeholders such as `<user>`.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9 or newer. A GPU is strongly recommended: the inverse runs take 600,000-1,500,000 iterations
(0.1-0.2 s per iteration on a laptop CPU, i.e. days; 4.5-7 h on one NVIDIA H100).

## Usage

```bash
python tests/check_estimation.py                   # sanity checks, no training (~1 min)

python forward.py --device cuda                    # forward problem
python inverse.py --case test1 --device cuda       # one inverse case: test1, test2, hidden1 ... hidden4

# options for both scripts
--device cuda      --seed 1      --quick (smoke test)      --out <dir>
--set KEY=VALUE    e.g. --set training.iters2=100000 --set data.noise=0.05 --set network.depth=3
```

### Reproduce the results

```bash
# forward problem
python forward.py --device cuda

# Tests 1, 2 and HN Tests 1, 2: authors' training recipe with random initial parameters, several seeds
for s in 0 1 2 3; do
  python inverse.py --case test1 --setup reference --set params.init=random --seed $s \
                    --out runs_rand/test1_seed$s --device cuda
done
python postprocess.py runs_rand/test1_seed*
python pick_best.py runs_rand/test1_seed*          # lowest final loss -> runs_rand/best_test1.csv
# same for test2 (seeds 0-3), hidden1 and hidden2 (seeds 0-1); on SLURM: sbatch hpc/job.sh rand_t1 (rand_t2, rand_h1, rand_h2)

# HN Tests 3 and 4 (single runs)
python inverse.py --case hidden3 --device cuda
python inverse.py --case hidden4 --device cuda

# all plots and tables
jupyter notebook notebooks/results.ipynb           # set RUNS in the first cell to the chosen runs
```

## Outputs (`runs/<run>/`)

| File | Content |
|---|---|
| `config.yaml` | the exact settings of the run |
| `result.json` | inferred parameters, truth, initial guess, training time |
| `params_history.csv` | parameter values during training |
| `loss_history.npz`, `nn_prediction.npz`, `data.npz` | losses, network solution on [0, 1800], training data |
| `params_table.csv`, `results.npz`, `summary.json` | written by `postprocess.py` |
| `net.pt`, `checkpoint*.pt` | network weights (not in this repository) |

## References

1. A. Yazdani, L. Lu, M. Raissi, G. E. Karniadakis. Systems biology informed deep learning for inferring
   parameters and hidden dynamics. *PLoS Comput Biol* 16(11): e1007575, 2020.
2. J. Sturis, K. S. Polonsky, E. Mosekilde, E. Van Cauter. Computer model for mechanisms underlying ultradian
   oscillations of insulin and glucose. *Am J Physiol Endocrinol Metab* 260(5): E801-E809, 1991.
3. L. Lu, X. Meng, Z. Mao, G. E. Karniadakis. DeepXDE: A deep learning library for solving differential
   equations. *SIAM Review* 63(1): 208-228, 2021.
