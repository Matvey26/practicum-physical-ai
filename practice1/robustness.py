from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


RESULTS = Path(__file__).resolve().parent / "results"


def load(path):
    rows = np.genfromtxt(path, names=True, delimiter=",")
    np.testing.assert_array_equal(rows["seed"], np.arange(42, 52))
    np.testing.assert_array_equal(rows["grasp"], rows["max_z"] > .2)
    np.testing.assert_array_equal(rows["success"], rows["distance"] < .05)
    assert (rows["grasp"] >= rows["success"]).all()
    return rows


def plot(ax, prefix, title):
    paths = sorted(RESULTS.glob(f"{prefix}*.csv"),
                   key=lambda p: float(p.stem[len(prefix):]), reverse=prefix == "x")
    labels = ["без изменений"] + [p.stem[len(prefix):] for p in paths]
    episodes = [load(RESULTS / "indomain.csv")] + [load(p) for p in paths]
    values = np.array([e["grasp"] + e["success"] for e in episodes])
    ax.imshow(values, cmap=ListedColormap(["#e7ebee", "#96c9ca", "#145765"]),
              vmin=0, vmax=2, aspect="auto")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(10), range(42, 52))
    ax.set_xlabel("Seed")
    ax.set_title(title, loc="left", pad=12)
    ax.set_xticks(np.arange(-.5, 10), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for i, (label, e) in enumerate(zip(labels, episodes)):
        n, k = int(e["grasp"].sum()), int(e["success"].sum())
        ax.text(9.75, i, f"{n} / {k}", va="center")
        if label in ["0.3175", "0.013"]:
            ax.get_yticklabels()[i].set_weight("bold")
        print(prefix, label, n, k, round(e["reward"].mean(), 2))


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.3))
    fig.subplots_adjust(left=.13, right=.94, wspace=.65, bottom=.18, top=.91)
    plot(axes[0], "x", "Положение кубика, x (м) при y = 0.1 м")
    plot(axes[1], "noise", "Стандартное отклонение шума")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in [
        ("#e7ebee", "Без подъёма"), ("#96c9ca", "Только подъём"), ("#145765", "Перенос к цели")
    ]], loc="lower center", ncol=3, frameon=False)
    fig.savefig(RESULTS / "robustness.png", dpi=170)
