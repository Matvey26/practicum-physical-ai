import jax
import jax.numpy as jnp
import numpy as np
from mujoco_playground import registry, wrapper


def check_reset(full_reset):
    env = wrapper.wrap_for_brax_training(
        registry.load("PandaPickCube"), episode_length=1, full_reset=full_reset
    )
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(1), 1))
    start = state.data.qpos[0, 9:12]
    # Имитируем уже состоявшееся сближение в заканчивающемся эпизоде.
    state.info["reached_box"] = jnp.ones_like(state.info["reached_box"])
    step = jax.jit(env.step)
    action = jnp.zeros((1, 8))
    state = step(state, action)
    assert state.done[0]
    repeated = np.array_equal(start, state.data.qpos[0, 9:12])
    reached = int(state.info["reached_box"][0])
    state = step(state, action)
    reward = float(state.metrics["box_target"][0])
    print(f"{full_reset=}, {repeated=}, {reached=}, box_target={reward:.5f}")


if __name__ == "__main__":
    check_reset(False)
    check_reset(True)
