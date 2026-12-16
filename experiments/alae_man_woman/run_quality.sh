#!/usr/bin/env bash
# Run from the repository root after the pilot training, evaluation and FID jobs.
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-3}"
py=.venv/bin/python
dir=experiments/alae_man_woman
"$py" "$dir/attributes.py"
"$py" "$dir/tune.py"
"$py" "$dir/validation.py" screen
extra=$("$py" "$dir/choose.py" extra)
if (( extra > 0 )); then
    "$py" "$dir/tune.py" --taus "$extra"
    "$py" "$dir/validation.py" screen --taus "$extra"
fi
longer=$("$py" "$dir/choose.py" longer)
if (( longer > 0 )); then
    "$py" "$dir/tune.py" --taus "$longer" --steps 40000
    "$py" "$dir/validation.py" screen --taus "$longer" --steps 30000 40000
fi
"$py" "$dir/validation.py" confirm
"$py" "$dir/tune.py" --recipe decay --taus 256 --steps 30000
"$py" "$dir/validation.py" screen --recipe decay --taus 256 --steps 10000 20000 30000
"$py" "$dir/validation.py" confirm --recipe decay
"$py" "$dir/tune.py" --recipe cooldown --taus 256 --steps 40000
"$py" "$dir/validation.py" screen --recipe cooldown --taus 256 --steps 30000 40000
"$py" "$dir/validation.py" confirm --recipe cooldown
choice=$("$py" "$dir/choose.py" freeze)
read -r tau updates <<< "$choice"
"$py" "$dir/selection_uncertainty.py"
"$py" "$dir/tune.py" --taus "$tau" --steps "$updates" --seeds 42 137 271 --full
"$py" "$dir/final_test.py"
"$py" "$dir/report_quality.py"
