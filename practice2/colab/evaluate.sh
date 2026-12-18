#!/bin/bash
set -eu

# Инференс на той же машине и в тех же сценах, что и для CPU.
dir=$(cd "$(dirname "$0")" && pwd)
logs=${1:-"$dir/logs"}
results=${2:-results}
mkdir -p "$results/extra"
if [[ $# -gt 2 ]]; then
    shift 2
else
    set -- baseline max_iters_500 box_target_strong
    for name in qpos_strong no_gripper_box; do
        if [[ -d "$logs/$name" ]]; then set -- "$@" "$name"; fi
    done
fi
for name in "$@"; do
    iter=1000
    if [[ "$name" == max_iters_500 ]]; then iter=499; fi
    model="$logs/$name/model_$iter.pt"
    result="$results/$name"
    if [[ -e "$result.csv" || -e "$result.mp4" || -e "$results/extra/$name.csv" ]]; then
        echo "Уже есть результаты $name" >&2
        exit 1
    fi
    python3 inference.py --device cpu --episodes 10 --seed 42 --checkpoint "$model" \
        --csv "$result.csv" --record "$result.mp4"
    python3 inference.py --device cpu --episodes 100 --seed 1000 --checkpoint "$model" \
        --csv "$results/extra/$name.csv"
done
