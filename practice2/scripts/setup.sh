#!/bin/bash
set -eu

root=$(cd "$(dirname "$0")/../.." && pwd)
dir=${1:-ap-physicalai-1}
mkdir "$dir"
cd "$dir"

git init -q
git remote add origin https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git
git fetch --depth 1 origin 70ea0fe0e039846126bd0f87f38738b710a0d515
git checkout -q FETCH_HEAD
git apply "$root/practice2/patches/train.patch" "$root/practice2/patches/inference.patch" "$root/practice1/docker.patch"
cp "$root/practice2/requirements.txt" .

uv venv --python 3.12.13
source .venv/bin/activate
uv pip install -r requirements.txt

# Из Menagerie для PandaPickCube нужна только Panda.
cd .venv/lib/python3.12/site-packages/mujoco_playground
mkdir -p external_deps
git init -q external_deps/mujoco_menagerie
cd external_deps/mujoco_menagerie
git remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
git sparse-checkout set franka_emika_panda
git fetch --depth 1 --filter=blob:none origin 1b86ece576591213e2b666ebf59508454200ca97
git checkout -q FETCH_HEAD
