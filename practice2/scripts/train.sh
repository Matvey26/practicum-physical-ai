#!/bin/bash
set -eu

train() {
    local name=$1
    shift
    mkdir -p logs
    if [[ -e logs/$name || -e logs/$name.log ]]; then
        echo "Запуск $name уже есть в logs" >&2
        exit 1
    fi
    python3 -u train.py --device cpu --exp_name "$name" "$@" > "logs/$name.log" 2>&1
    tail -4 "logs/$name.log"
}

train baseline
train max_iters_500 --max_iters 500
train box_target_strong
train qpos_strong
train no_gripper_box
train envs_32 --num_envs 32
