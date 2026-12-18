import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parent

CHANGES = {
    "baseline": {},
    "max_iters_500": {"max_iterations": 500},
    "box_target_strong": {"reward_config.scales.box_target": 40.0},
    "qpos_strong": {"reward_config.scales.robot_target_qpos": 30.0},
    "no_gripper_box": {"reward_config.scales.gripper_box": 0.0},
    "envs_32": {"num_envs": 32},
}


def flatten(config, prefix=""):
    for key, value in config.items():
        if isinstance(value, dict):
            yield from flatten(value, f"{prefix}{key}.")
        else:
            yield prefix + key, value


def read_config(path):
    config = json.loads((path / "config.json").read_text())
    config.update(json.loads((path / "env.json").read_text()))
    return dict(flatten(config))


def read_curve(path):
    events = EventAccumulator(str(path)).Reload()
    points = events.Scalars("Training/mean_reward")
    return np.array([p.step for p in points]), np.array([p.value for p in points])


def read_episodes(path, seed=42, count=10):
    rows = np.genfromtxt(path, delimiter=",", names=True)
    for field in rows.dtype.names:
        assert np.isfinite(rows[field]).all(), (path, field)
    np.testing.assert_array_equal(rows["seed"], np.arange(seed, seed + count))
    assert np.all(rows["noise"] == 0)
    np.testing.assert_array_equal(rows["reached"], rows["min_gap"] < .012)
    np.testing.assert_array_equal(rows["grasp"], rows["max_z"] > .2)
    np.testing.assert_array_equal(rows["success"], rows["distance"] < .05)
    return rows


def summarize(directory):
    logs = directory / "logs"
    results = directory / "results"
    base = read_config(logs / "baseline")
    episodes = read_episodes(results / "baseline.csv")
    gpu = base["device"].startswith("cuda")
    if gpu:
        cpu = read_config(ROOT / "logs" / "baseline")
        assert base == cpu | {"device": "cuda:0", "num_envs": 4096}
        control = read_episodes(ROOT / "results" / "baseline.csv")
        for field in ["x", "y"]:
            np.testing.assert_array_equal(episodes[field], control[field])
    extra = None
    if (results / "extra").exists():
        extra = read_episodes(results / "extra" / "baseline.csv", 1000, 100)
        if (results / "cpu").exists():
            for name in CHANGES:
                control = read_episodes(results / "cpu" / f"{name}.csv", 1000, 100)
                for field in ["x", "y"]:
                    np.testing.assert_array_equal(control[field], extra[field])
                print("CPU", name, int(control["success"].sum()), "/ 100")
    curves = {}
    table = []
    for name, changes in CHANGES.items():
        if gpu and name == "envs_32":
            continue
        config = read_config(logs / name)
        assert config == base | changes, name
        steps, rewards = read_curve(logs / name)
        assert steps[-1] + 1 == config["max_iterations"]
        assert (logs / name / f"model_{steps[-1]}.pt").is_file()
        curves[name] = steps, rewards
        log_path = logs / name / "train.txt"
        if not log_path.exists():
            log_path = logs / f"{name}.log"
        log = log_path.read_text()
        seconds = int(re.search(r"Обучение завершено за (\d+) с", log)[1])
        assert np.isfinite(rewards).all(), name
        last_reward = re.findall(r"Mean reward:\s*(\S+)", log)[-1]
        assert last_reward == f"{rewards[-1]:.2f}", name
        data = read_episodes(results / f"{name}.csv")
        for field in ["x", "y", "noise"]:
            np.testing.assert_array_equal(data[field], episodes[field])
        row = dict(
            experiment=name,
            transitions=config["max_iterations"] * config["num_envs"] * config["num_steps_per_env"],
            seconds=seconds,
            mean_reward=round(rewards[-1], 2),
            delta_reward=round(rewards[-1] - curves["baseline"][1][-1], 2),
            success=int(data["success"].sum()),
            delta_success=int(data["success"].sum() - episodes["success"].sum()),
            reached=int(data["reached"].sum()),
            grasp=int(data["grasp"].sum()),
            eval_reward=round(data["reward"].mean(), 2),
            min_gap_cm=round(100 * data["min_gap"].mean(), 2),
            max_qpos_shift=round(data["max_qpos_shift"].mean(), 3),
            distance_cm=round(100 * data["distance"].mean(), 2),
        )
        if extra is not None:
            test = read_episodes(results / "extra" / f"{name}.csv", 1000, 100)
            for field in ["x", "y"]:
                np.testing.assert_array_equal(test[field], extra[field])
            row["extra_grasp"] = int(test["grasp"].sum())
            row["extra_success"] = int(test["success"].sum())
        table.append(row)
        print(name, row["mean_reward"], row["success"], row["distance_cm"])
    with (results / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    return curves


def plot(curves, results):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, layout="constrained")
    groups = [
        ("Масштаб обучения", ["baseline", "max_iters_500", "envs_32"]),
        ("Награда за перенос и подход", ["baseline", "box_target_strong", "no_gripper_box"]),
        ("Награда за исходную позу", ["baseline", "qpos_strong"]),
    ]
    for ax, (title, names) in zip(axes, groups):
        for name, color in zip(names, ["#22547d", "#c64b26", "#17806d"]):
            if name not in curves:
                continue
            x, y = curves[name]
            ax.plot(x, y, color=color, alpha=.2, lw=.7)
            # Скользящее среднее только для графика.
            ax.plot(x[19:], np.convolve(y, np.ones(20) / 20, "valid"), color=color, label=name)
        ax.set(title=title, xlabel="Итерация", xlim=(0, 1000), ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0].set_ylabel("mean_reward")
    fig.savefig(results / "reward.png", dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    plot(summarize(args.directory), args.directory / "results")
