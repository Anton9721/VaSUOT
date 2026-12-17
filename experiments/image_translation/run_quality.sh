#!/usr/bin/env bash
# Run from the repository root after the pilot training, evaluation and FID jobs.
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-3}"
ffhq() {
    module=$1
    shift
    uv run --locked --extra image-translation python -m "experiments.image_translation.$module" "$@"
}
ffhq attributes
ffhq tune
ffhq validation screen
extra=$(ffhq choose extra)
if (( extra > 0 )); then
    ffhq tune --taus "$extra"
    ffhq validation screen --taus "$extra"
fi
longer=$(ffhq choose longer)
if (( longer > 0 )); then
    ffhq tune --taus "$longer" --steps 40000
    ffhq validation screen --taus "$longer" --steps 30000 40000
fi
ffhq validation confirm
ffhq tune --recipe decay --taus 256 --steps 30000
ffhq validation screen --recipe decay --taus 256 --steps 10000 20000 30000
ffhq validation confirm --recipe decay
ffhq tune --recipe cooldown --taus 256 --steps 40000
ffhq validation screen --recipe cooldown --taus 256 --steps 30000 40000
ffhq validation confirm --recipe cooldown
choice=$(ffhq choose freeze)
read -r tau updates <<< "$choice"
ffhq selection_uncertainty
ffhq tune --taus "$tau" --steps "$updates" --seeds 42 137 271 --full
ffhq final_test
ffhq report_quality
