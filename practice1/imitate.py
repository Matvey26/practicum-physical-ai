import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco_playground import registry
from torch import nn

MODEL = registry.load("PandaPickCube").mj_model
DOWN = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
RNG = np.random.default_rng(1234)


def observation(data):
    grip = data.site("gripper")
    box = data.body("box")
    return np.concatenate([
        data.qpos, data.qvel, grip.xpos, grip.xmat[3:], box.xmat[3:],
        box.xpos - grip.xpos, data.mocap_pos[0] - box.xpos,
        np.eye(3).ravel()[:6] - box.xmat[:6], data.ctrl - data.qpos[:8],
    ]).astype(np.float32)


def teacher(data):
    grip = data.site("gripper")
    box = data.body("box")
    gap = box.xpos - grip.xpos
    close = data.ctrl[7] < .02 or np.linalg.norm(gap - [0., 0., -.008]) < .014
    # Сначала сводим пальцы и только потом двигаемся к цели.
    if close and data.qpos[7] < .024:
        delta = data.mocap_pos[0] - box.xpos
    else:
        height = np.clip(.8 * np.linalg.norm(gap[:2]) - .021, 0., .13)
        delta = gap + [0, 0, .008 + height]
    rot = DOWN @ grip.xmat.reshape(3, 3).T
    dr = (rot - rot.T)[[2, 0, 1], [1, 2, 0]] * .5

    # Решаем обратную задачу кинематики с регуляризацией.
    jac = np.empty((6, MODEL.nv))
    mj.mj_jacSite(MODEL, data, jac[:3], jac[3:], grip.id)
    j = jac[:, :7]
    dq = j.T @ np.linalg.solve(j @ j.T + .009 * np.eye(6), np.r_[delta, dr])
    dq *= min(.25, .088 / (abs(dq).max() + 1e-8))
    ctrl = data.qpos[:7] + data.qfrc_bias[:7] / MODEL.actuator_gainprm[:7, 0] + dq
    return np.r_[np.clip((ctrl - data.ctrl[:7]) / .04, -1., 1.), -1. if close else 1.]


@torch.no_grad()
def collect(n, policy, share):
    xs, ys = [], []
    lifted = success = 0
    for _ in range(n):
        data = mj.MjData(MODEL)
        mj.mj_resetDataKeyframe(MODEL, data, 0)
        data.qpos[9:11] += RNG.uniform(-.2, .2, 2)
        target = RNG.uniform([.5, -.2, .23], [.9, .2, .43])
        data.mocap_pos[0] = target
        mj.mj_forward(MODEL, data)
        z = 0.
        for step in range(150):
            x = torch.from_numpy(observation(data)) * SCALE
            y = teacher(data)
            xs.append(x)
            ys.append(y)
            a = y.copy()
            if RNG.random() < share:
                a = policy(x).numpy().clip(-1., 1.)
            if share < 1:
                a[:7] += RNG.normal(0, .055, 7)
            data.ctrl[:] = np.clip(data.ctrl + .04 * a, *MODEL.actuator_ctrlrange.T)
            mj.mj_step(MODEL, data, nstep=4)
            z = max(z, data.qpos[11])
            if data.qpos[11] < 0 or np.max(np.abs(data.qpos[9:12])) > 1:
                break
        lifted += z > .2
        success += np.linalg.norm(target-data.qpos[9:12]) < .05
    print(f"Доля действий модели {share:.0%}, подъёмов {lifted}/{n}, переносов {success}/{n}")
    return torch.stack(xs), torch.tensor(np.array(ys), dtype=torch.float32)


SCALE = torch.ones(66)
SCALE[7:9] = 50
SCALE[16:31] = .15
SCALE[25:31] = 0
SCALE[46:49] = 25
SCALE[49:52] = 6
SCALE[58:] = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy = nn.Sequential(nn.Linear(66, 512), nn.ELU(), nn.Linear(512, 256),
                           nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 8))
    actor = checkpoint["actor_state_dict"]
    policy.load_state_dict({k[4:]: v for k, v in actor.items() if k.startswith("mlp.")})
    opt = torch.optim.Adam(policy.parameters(), lr=.0006)
    batches = []
    for i, share in enumerate([0., .45, .8] + [1.] * 7):
        batches.append(collect(256 if i == 0 else 96, policy, share))
        x, y = [torch.cat(t) for t in zip(*batches)]
        for epoch in range(18 if i == 0 else 10):
            for ids in torch.randperm(len(x)).split(512):
                loss = ((policy(x[ids]) - y[ids])**2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(f"Раунд {i}, MSE на последнем батче {loss.item():.5f}")
        actor.update({"mlp." + k: v for k, v in policy.state_dict().items()})
        # Включаем масштабирование входа в первый слой для штатного inference.py.
        actor["mlp.0.weight"] = actor["mlp.0.weight"] * SCALE
        with (args.output / f"bc{i}.pt").open("xb") as file:
            torch.save(checkpoint, file)


if __name__ == "__main__":
    main()
