#!/bin/bash
#SBATCH --job-name=sbinn
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@1200
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
#
# The 13 trainings (forward + 6 inverse cases x 2 setups) in 4 groups, one GPU each, ~3.6M iterations
# per group (~10 h; measured 2026-11-21: 13 runs on one H100 = ~90 it/s in total -> all in one job > 12 h).
# Run from the project folder:
#   sbatch job.sh 1 ; sbatch job.sh 2 ; sbatch job.sh 3 ; sbatch job.sh 4      the 4 groups (in parallel)
#   sbatch job.sh all          all 13 in one job (only if 12 h is enough)
#   sbatch job.sh 1 quick      short smoke test of a group
#   sbatch job.sh tests        forward + test1 + test2 ("ours" setup) only, ~4 h
#   sbatch job.sh hidden_a     hidden1 + hidden2 ("ours"), ~8 h;  sbatch job.sh hidden_b: hidden3 + hidden4
#   sbatch job.sh rand_t1      test1, reference setup with random init, 4 seeds (~5-6 h); rand_t2 = test2
#   sbatch job.sh rand_h1      hidden1, random init, 2 seeds (~7-8 h); rand_h2 = hidden2
#   cat job_1.out / job_1.err  progress (every 10 min) + results / errors of group 1 (job_all.*, ...)
# Per-run training logs: logs/<run>.log    Results: runs/<run>_seed0/    Figures: figures/
# 20 min before the 12 h limit every unfinished run gets SIGUSR1: it stops training, saves its result as
# usual (result.json has stopped_early / final_step). Each job ends with make_plots.py over ALL finished runs,
# so the job that finishes last produces the complete set of figures.

cd "$SLURM_SUBMIT_DIR"
GROUP=${1:-all}
[ "$GROUP" = quick ] && { GROUP=all; set -- all quick; }
MODE=${2:-full}
EXTRA=""; [ "$MODE" = quick ] && EXTRA="--quick"
exec > "job_${GROUP}.out" 2> "job_${GROUP}.err"

module purge
source ~/pytorch_gpu_venv/bin/activate
export DDE_BACKEND=pytorch MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1      # 13 processes share the CPUs

echo "===== SBINN ultradian: job $SLURM_JOB_ID, group $GROUP, mode $MODE, node $(hostname), $(date) ====="
echo "env: ${VIRTUAL_ENV:-$CONDA_DEFAULT_ENV}   python: $(which python) ($(python --version 2>&1))"
nvidia-smi -L
python -c "import torch, deepxde, yaml; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| deepxde', deepxde.__version__)" \
  || { echo "ERROR: torch / deepxde / pyyaml missing in ${VIRTUAL_ENV:-$CONDA_DEFAULT_ENV}" >&2; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "ERROR: no CUDA GPU visible to torch" >&2; exit 1; }

NAMES=(forward test1 test1_ref test2 test2_ref hidden1 hidden1_ref hidden2 hidden2_ref
       hidden3 hidden3_ref hidden4 hidden4_ref)
ARGS=("forward.py"
      "inverse.py --case test1"   "inverse.py --case test1 --setup reference"
      "inverse.py --case test2"   "inverse.py --case test2 --setup reference"
      "inverse.py --case hidden1" "inverse.py --case hidden1 --setup reference"
      "inverse.py --case hidden2" "inverse.py --case hidden2 --setup reference"
      "inverse.py --case hidden3" "inverse.py --case hidden3 --setup reference"
      "inverse.py --case hidden4" "inverse.py --case hidden4 --setup reference")

# Multi-start runs (2026-11-24): reference training setup but RANDOM initial parameters (not the truth),
# several seeds per case; the seed with the lowest final data loss is the answer (uses only observed G).
# Output: runs_rand/<case>_seed<s>/ (kept out of runs/ so make_plots.py tables stay as they are).
case "$GROUP" in
  rand_t1|rand_t2|rand_h1|rand_h2)
    c=${GROUP#rand_}; c=${c/t/test}; c=${c/h/hidden}
    case "$GROUP" in rand_t*) SEEDS="0 1 2 3" ;; *) SEEDS="0 1" ;; esac
    NAMES=(); ARGS=()
    for s in $SEEDS; do
      NAMES+=("${c}_rand_seed$s")
      ARGS+=("inverse.py --case $c --setup reference --set params.init=random --seed $s --out runs_rand/${c}_seed$s")
    done
    KEEP="${NAMES[*]}" ;;
esac

case "$GROUP" in   # balanced: 2 hidden runs (1.5M it each) + 1 test run (0.6M) per group
  1) KEEP="hidden1 hidden1_ref test1 forward" ;;
  2) KEEP="hidden2 hidden2_ref test1_ref" ;;
  3) KEEP="hidden3 hidden3_ref test2" ;;
  4) KEEP="hidden4 hidden4_ref test2_ref" ;;
  tests) KEEP="forward test1 test2" ;;   # rerun of the "ours" tests after feature_scale fix (2026-11-23)
  hidden_a) KEEP="hidden1 hidden2" ;;    # rerun "ours" hidden-meal cases (~8 h)
  hidden_b) KEEP="hidden3 hidden4" ;;    # rerun "ours" hidden-meal cases (~8 h)
  all) KEEP="${NAMES[*]}" ;;
  rand_*) ;;
  *) echo "ERROR: unknown group '$GROUP' (use 1, 2, 3, 4, tests, hidden_a, hidden_b or all)" >&2; exit 1 ;;
esac
SEL_N=(); SEL_A=()
for i in "${!NAMES[@]}"; do
  [[ " $KEEP " == *" ${NAMES[$i]} "* ]] && { SEL_N+=("${NAMES[$i]}"); SEL_A+=("${ARGS[$i]}"); }
done
NAMES=("${SEL_N[@]}"); ARGS=("${SEL_A[@]}")

IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p logs
PIDS=()
echo; echo "----- starting ${#NAMES[@]} runs on ${#GPUS[@]} GPU(s) -----"
for i in "${!NAMES[@]}"; do
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  CUDA_VISIBLE_DEVICES=$gpu python -u ${ARGS[$i]} --device cuda $EXTRA > "logs/${NAMES[$i]}.log" 2>&1 &
  PIDS+=($!)
  printf "  %-12s gpu %s  pid %-8s python %s --device cuda %s\n" "${NAMES[$i]}" "$gpu" "$!" "${ARGS[$i]}" "$EXTRA"
done

status() {   # one line per run: last iteration printed by DeepXDE, or done / error
  echo; echo "----- progress $(date '+%H:%M') -----"
  for i in "${!NAMES[@]}"; do
    f="logs/${NAMES[$i]}.log"
    if grep -q "^Done in" "$f"; then line="DONE  $(grep '^Done in' "$f" | head -1)"
    elif grep -q "Traceback" "$f"; then line="ERROR (see $f)"
    else line="iter $(grep -E '^[0-9]+ ' "$f" | tail -1 | awk '{print $1}')"; fi
    printf "  %-12s %s\n" "${NAMES[$i]}" "$line"
  done
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu /'
}

TIMEUP=0
trap 'TIMEUP=1; echo; echo "!!! time limit close: telling unfinished runs to stop and save (SIGUSR1)"; kill -USR1 ${PIDS[@]} 2>/dev/null' USR1

running() { for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
minutes=0
while [ $TIMEUP = 0 ] && running; do
  sleep 60 & wait $!                       # interruptible, so the time-limit trap fires at once
  minutes=$((minutes + 1))
  [ $TIMEUP = 0 ] && [ $((minutes % 10)) = 0 ] && status
done
wait "${PIDS[@]}" 2>/dev/null
status

echo; echo "----- trainings finished $(date) -----"
FAILED=0
for i in "${!NAMES[@]}"; do
  f="logs/${NAMES[$i]}.log"
  if grep -q "^Done in" "$f"; then
    early=""; grep -q "^STOPPED EARLY" "$f" && early="  [$(grep '^STOPPED EARLY' "$f" | head -1)]"
    printf "  %-12s OK      %s%s\n" "${NAMES[$i]}" "$(grep '^Done in' "$f" | head -1)" "$early"
  else
    printf "  %-12s FAILED  (see %s)\n" "${NAMES[$i]}" "$f"; FAILED=1
    { echo "===== ${NAMES[$i]}: last lines of $f ====="; tail -n 25 "$f"; } >&2
  fi
done

echo; echo "----- post-processing + figures -----"
if [[ "$GROUP" == rand_* ]]; then
  python -u postprocess.py runs_rand/${c}_seed* || echo "ERROR: postprocess.py failed" >&2
  python -u pick_best.py runs_rand/${c}_seed*  || echo "ERROR: pick_best.py failed" >&2
else
  python -u make_plots.py || echo "ERROR: make_plots.py failed" >&2
fi
echo; echo "===== finished $(date) ====="
