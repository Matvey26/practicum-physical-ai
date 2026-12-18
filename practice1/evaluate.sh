#!/bin/bash
set -eu

logs=${1:-logs/my_first_run}
out=${2:-results_panda}
mkdir "$out"

run() {
    local checkpoint=$1 episodes=$2 name=$3
    shift 3
    if [[ "$name" == "x0.3175" ]]; then
        set -- "$@" --record "$out/exp2_cube.mp4"
    elif [[ "$name" == "noise0.013" ]]; then
        set -- "$@" --record "$out/exp3_noise.mp4"
    fi
    python3 inference.py --device cpu --seed 42 --checkpoint "$logs/$checkpoint.pt" \
        --episodes "$episodes" --csv "$out/$name.csv" "$@"
}

run model_50 3 iter50 --record "$out/video_iter50.mp4"
run model_500 3 iter500 --record "$out/video_iter500.mp4"
run model_1000 3 iter1000 --record "$out/video.mp4"
run model_1000 10 baseline --record "$out/ppo.mp4"
run model_1000 10 ppo_cube --cube_x 0.15 --cube_y 0.10
run model_1000 10 ppo_noise --obs_noise 0.02

run bc9 10 indomain --record "$out/exp1_indomain.mp4"
for x in 0.50 0.45 0.40 0.35 0.30 0.25 0.15 0.325 0.31 0.32 0.33 0.34 0.315 0.3175 0.316 0.317 0.318 0.319; do
    run bc9 10 "x$x" --cube_x "$x" --cube_y 0.10
done

for sigma in 0.005 0.01 0.02 0.05 0.10 0.20 0.015 0.012 0.014 0.016 0.018 0.013; do
    run bc9 10 "noise$sigma" --obs_noise "$sigma"
done
