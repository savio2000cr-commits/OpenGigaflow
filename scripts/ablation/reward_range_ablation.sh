#!/bin/bash
# Matched-seed reward-range ablation: collision and offroad U(0,3) vs U(1,3) at equal steps, each run evaluated on
# selfplay_fast (fixed coefficient vector, inside every arm's range) and by coefficient-binned crash attribution.
# Usage: TOTAL_TIMESTEPS=<steps> scripts/ablation/reward_range_ablation.sh [extra Hydra train overrides...]
# Settings: SEEDS, ARMS, OUT_DIR, PHASES (train eval attribution), ATTRIBUTION_STEPS, DRY_RUN=1 to print only.
set -euo pipefail

: "${TOTAL_TIMESTEPS:?set TOTAL_TIMESTEPS: every arm trains for exactly this many agent steps}"
SEEDS=${SEEDS:-"1000 2000 3000"}
ARMS=${ARMS:-"baseline collision_1_3 offroad_1_3"}
OUT_DIR=${OUT_DIR:-experiments/reward_range_ablation}
PHASES=${PHASES:-"train eval attribution"}
ATTRIBUTION_STEPS=${ATTRIBUTION_STEPS:-2000}
DRY_RUN=${DRY_RUN:-0}

arm_override() {
    case "$1" in
        baseline) echo "" ;;
        collision_1_3) echo "+env.reward_randomization_ranges.collision=[1.0,3.0]" ;;
        offroad_1_3) echo "+env.reward_randomization_ranges.offroad=[1.0,3.0]" ;;
        *) echo "unknown arm '$1'" >&2; exit 1 ;;
    esac
}

run() {
    echo "+ $*"
    if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

for arm in $ARMS; do
    override=$(arm_override "$arm")
    for seed in $SEEDS; do
        run_dir="$OUT_DIR/${arm}_seed${seed}"
        model="$run_dir/final_model.pt"
        if [[ " $PHASES " == *" train "* ]]; then
            run python -m opengigaflow.rl train train.data_dir="$run_dir" train.seed="$seed" vec.seed="$seed" \
                train.total_timesteps="$TOTAL_TIMESTEPS" ${override:+"$override"} "$@"
        fi
        if [[ " $PHASES " == *" eval "* ]]; then
            run python -m opengigaflow.rl eval selfplay_fast load_model_path="$model"
        fi
        if [[ " $PHASES " == *" attribution "* ]]; then
            # every arm is attributed in the same full-REWARD_BOUNDS population, so the shares stay comparable
            run python scripts/ablation/crash_attribution.py --checkpoint "$model" --seed "$seed" \
                --steps "$ATTRIBUTION_STEPS" --output "$run_dir/crash_attribution.json"
        fi
    done
done
