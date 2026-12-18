import csv
import sys
from pathlib import Path

import jax
import numpy as np

from inference import ENV_NAME, build_runner, registry, rollout_single_episode


def check(model, env, reset, step):
    runner = build_runner(str(model), "cpu")
    policy = runner.get_inference_policy(device="cpu")
    for seed in range(42, 52):
        trajectory, _, _, success, distance = rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed), 150, False, reset, step,
        )
        states = trajectory[1:]
        qpos = np.stack([s.data.qpos for s in states])
        ctrl = np.stack([s.data.ctrl for s in states])
        # Два ползуна пальцев, одна команда на захват.
        width = qpos[:, 7] + qpos[:, 8]
        box = np.stack([s.metrics["box_target"] for s in states])
        yield dict(
            model=model.parent.name, seed=seed,
            min_ctrl=ctrl[:, 7].min(), min_width=width.min(), final_width=width[-1],
            max_z=qpos[:, 11].max(), distance=distance, success=int(success),
            box_target=box.sum(),
        )


def main(logs):
    env = registry.load(ENV_NAME)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    for name in ["baseline", "box_target_strong"]:
        rows.extend(check(logs / name / "model_1000.pt", env, reset, step))
    with open("gripper.csv", "x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
