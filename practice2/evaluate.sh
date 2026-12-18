#!/bin/bash
set -eu

logs=${1:-logs}
mkdir -p results
for name in baseline max_iters_500 box_target_strong qpos_strong no_gripper_box envs_32; do
    iter=1000
    if [[ "$name" == max_iters_500 ]]; then iter=499; fi
    python3 inference.py --device cpu --episodes 10 --seed 42 \
        --checkpoint "$logs/$name/model_$iter.pt" --csv "results/$name.csv"
done
