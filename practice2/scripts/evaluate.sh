#!/bin/bash
set -eu

logs=${1:-logs}
results=${2:-results}
mkdir -p "$results/episodes" "$results/extra"

evaluate() {
    local name=$1
    local iter=1000
    if [[ "$name" == max_iters_500 ]]; then iter=499; fi
    local model="$logs/$name/model_$iter.pt"
    local video="$results/video/$name.mp4"
    if [[ -e "$results/episodes/$name.csv" || -e "$results/extra/$name.csv" || -e "$video" ]]; then
        echo "Уже есть результаты $name" >&2
        exit 1
    fi

    shift
    if [[ ${VIDEO:-0} == 1 ]]; then
        mkdir -p "$results/video"
        set -- --record "$video"
    fi
    python3 inference.py --device cpu --checkpoint "$model" --episodes 10 --seed 42 \
        --csv "$results/episodes/$name.csv" "$@"
    python3 inference.py --device cpu --checkpoint "$model" --episodes 100 --seed 1000 \
        --csv "$results/extra/$name.csv"
}

if [[ $# -gt 2 ]]; then
    shift 2
    for name in "$@"; do evaluate "$name"; done
else
    for name in baseline max_iters_500 box_target_strong qpos_strong no_gripper_box envs_32; do
        if [[ -d "$logs/$name" ]]; then evaluate "$name"; fi
    done
fi
