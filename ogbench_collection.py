from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_COLLECTION_EPISODES = 10_000
DEFAULT_COLLECTION_STEPS = 200
RGB_IMAGE_SIZE = (224, 224)


class OracleCollectionPolicy:
    def __init__(self, oracle: Any, name: str):
        self._oracle = oracle
        self.name = name

    @property
    def done(self) -> bool:
        return bool(getattr(self._oracle, "done", False))

    def reset(self, observation: Any, info: dict[str, Any]) -> None:
        self._oracle.reset(observation, info)

    def select_action(self, observation: Any, info: dict[str, Any]) -> Any:
        return self._oracle.select_action(observation, info)


class CubeBiasedRandomPolicy:
    def __init__(self, action_space: Any, noise_scale: float = 0.25):
        self._action_space = action_space
        self._noise_scale = noise_scale
        self.name = "cube-biased-random"

    @property
    def done(self) -> bool:
        return False

    def reset(self, observation: Any, info: dict[str, Any]) -> None:
        del observation, info

    def select_action(self, observation: Any, info: dict[str, Any]) -> Any:
        del observation
        import numpy as np

        sampled_action = np.asarray(self._action_space.sample(), dtype=float)
        if sampled_action.shape == ():
            sampled_action = np.array([float(sampled_action)])
        action = np.zeros_like(sampled_action, dtype=float)
        action[: min(len(action), len(sampled_action))] = sampled_action[: len(action)] * 0.2

        effector_pos = _maybe_array(info.get("proprio/effector_pos"))
        effector_yaw = _maybe_scalar(info.get("proprio/effector_yaw"))
        target_block = int(_maybe_scalar(info.get("privileged/target_block"), default=0))
        block_pos = _maybe_array(info.get(f"privileged/block_{target_block}_pos"))
        block_yaw = _maybe_scalar(info.get(f"privileged/block_{target_block}_yaw"))
        target_pos = _maybe_array(info.get("privileged/target_block_pos"))
        target_yaw = _maybe_scalar(info.get("privileged/target_block_yaw"))
        gripper_contact = _maybe_scalar(info.get("proprio/gripper_contact"), default=0.0)

        if len(action) >= 3 and effector_pos is not None and block_pos is not None:
            block_offset = block_pos - effector_pos
            lift_offset = np.array([0.0, 0.0, 0.18])
            cube_distance = float(np.linalg.norm(block_offset))
            target_distance = (
                float(np.linalg.norm(target_pos - block_pos))
                if target_pos is not None
                else float("inf")
            )

            if cube_distance > 0.05:
                desired_delta = block_offset + lift_offset
            elif target_pos is not None and target_distance > 0.04 and gripper_contact > 0.5:
                desired_delta = target_pos - effector_pos
            elif target_pos is not None and target_distance <= 0.04:
                desired_delta = target_pos - effector_pos
            else:
                desired_delta = block_offset

            action[:3] = 0.75 * _normalize_direction(desired_delta) + 0.25 * action[:3]

        if len(action) >= 4 and effector_yaw is not None:
            yaw_target = block_yaw if block_yaw is not None else target_yaw
            if yaw_target is not None:
                action[3] = max(-1.0, min(1.0, yaw_target - effector_yaw))

        if len(action) >= 5:
            if block_pos is not None and effector_pos is not None:
                cube_distance = float(np.linalg.norm(block_pos - effector_pos))
            else:
                cube_distance = float("inf")
            target_distance = (
                float(np.linalg.norm(target_pos - block_pos))
                if target_pos is not None and block_pos is not None
                else float("inf")
            )

            if cube_distance <= 0.03 and gripper_contact < 0.5:
                action[4] = 1.0
            elif target_distance <= 0.04 and gripper_contact > 0.5:
                action[4] = -1.0
            else:
                action[4] = sampled_action[4] if len(sampled_action) >= 5 else -1.0

        action = action + np.random.normal(0.0, self._noise_scale, size=action.shape)
        return np.clip(action, -1.0, 1.0)


def _maybe_array(value: Any) -> Any:
    if value is None:
        return None

    import numpy as np

    array = np.asarray(value, dtype=float)
    if array.size == 0:
        return None
    return array.reshape(-1)


def _maybe_scalar(value: Any, default: float | None = None) -> float | None:
    array = _maybe_array(value)
    if array is None:
        return default
    return float(array[0])


def _normalize_direction(delta: Any) -> Any:
    import numpy as np

    norm = float(np.linalg.norm(delta))
    if norm < 1e-8:
        return np.zeros_like(delta)
    return delta / max(1.0, norm)


def normalize_collection_env_name(dataset_name: str) -> str:
    suffixes = ("-play-v0", "-noisy-v0")
    for suffix in suffixes:
        if dataset_name.endswith(suffix):
            return f"{dataset_name[:-len(suffix)]}-v0"
    return dataset_name


def default_collection_output_path(
    dataset_name: str, num_episodes: int, episode_steps: int
) -> Path:
    return Path("data") / f"{dataset_name}-collected-{num_episodes}x{episode_steps}.npz"


def make_collection_env(dataset_name: str, episode_steps: int):
    try:
        import gymnasium  # type: ignore
        import ogbench.manipspace  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Collection mode requires OGBench manipulation dependencies. Create a Python 3.11 virtualenv and install dependencies with `uv pip install -r requirements.txt`."
        ) from exc

    env_name = normalize_collection_env_name(dataset_name)
    return gymnasium.make(
        env_name,
        terminate_at_goal=False,
        mode="data_collection",
        max_episode_steps=episode_steps,
    )


def build_ogbench_oracle_policy(env: Any, policy_name: str):
    try:
        if policy_name == "markov":
            from ogbench.manipspace.oracles.markov.cube_markov import (  # type: ignore
                CubeMarkovOracle,
            )

            return OracleCollectionPolicy(
                CubeMarkovOracle(env=env, max_step=DEFAULT_COLLECTION_STEPS),
                "ogbench-cube-markov",
            )
        if policy_name == "plan":
            from ogbench.manipspace.oracles.plan.cube_plan import (  # type: ignore
                CubePlanOracle,
            )

            return OracleCollectionPolicy(
                CubePlanOracle(env=env, noise=0.1, noise_smoothing=0.5),
                "ogbench-cube-plan",
            )
    except Exception:
        return None
    return None


def make_collection_policy(env: Any, dataset_name: str, policy_name: str):
    preferred_policy = policy_name
    if preferred_policy == "auto":
        preferred_policy = "markov" if dataset_name.endswith("-noisy-v0") else "plan"
    if preferred_policy == "heuristic":
        preferred_policy = "plan"

    oracle_policy = build_ogbench_oracle_policy(env=env, policy_name=preferred_policy)
    if oracle_policy is not None:
        return oracle_policy
    return CubeBiasedRandomPolicy(env.action_space)


def stack_episode_values(values: list[Any]) -> Any:
    import numpy as np

    try:
        return np.stack(values)
    except Exception:
        return np.asarray(values, dtype=object)


def finalize_episode(episode: dict[str, list[Any]]) -> dict[str, Any]:
    return {key: stack_episode_values(values) for key, values in episode.items()}


def _to_uint8_rgb(frame: Any):
    import numpy as np

    array = np.asarray(frame)
    if array.ndim != 3:
        raise ValueError(
            f"Expected an RGB frame with 3 dimensions, got shape {array.shape}."
        )

    if array.shape[-1] == 4:
        array = array[..., :3]
    elif array.shape[-1] != 3:
        if array.shape[0] in (3, 4):
            array = np.moveaxis(array, 0, -1)
            if array.shape[-1] == 4:
                array = array[..., :3]
        else:
            raise ValueError(
                f"Expected the last dimension to contain RGB channels, got shape {array.shape}."
            )

    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def resize_and_crop_rgb_frame(frame: Any, size: tuple[int, int] = RGB_IMAGE_SIZE):
    rgb_frame = _to_uint8_rgb(frame)
    image = Image.fromarray(rgb_frame, mode="RGB")
    width, height = image.size
    crop_size = min(width, height)
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    image = image.crop((left, top, left + crop_size, top + crop_size))
    image = image.resize(size, Image.Resampling.BICUBIC)

    import numpy as np

    return np.asarray(image, dtype=np.uint8)


def capture_rgb_frame(env: Any):
    try:
        frame = env.render()
    except TypeError:
        frame = env.render(camera="front")

    if frame is None:
        raise RuntimeError(
            "The environment did not return an RGB frame from `render()`."
        )

    return _to_uint8_rgb(frame)


def run_collection_episode(env: Any, policy: Any, episode_steps: int) -> dict[str, Any]:
    import numpy as np

    observation, info = env.reset()
    rgb_observation_raw = capture_rgb_frame(env)
    rgb_observation_224 = resize_and_crop_rgb_frame(rgb_observation_raw)
    policy.reset(observation, info)

    episode: dict[str, list[Any]] = {
        "observations": [],
        "actions": [],
        "rewards": [],
        "terminated": [],
        "truncated": [],
        "next_observations": [],
        "rgb_observations_raw": [],
        "rgb_observations_224": [],
        "rgb_next_observations_raw": [],
        "rgb_next_observations_224": [],
    }

    for step_index in range(episode_steps):
        action = np.asarray(policy.select_action(observation, info), dtype=float)
        next_observation, reward, terminated, truncated, next_info = env.step(action)
        rgb_next_observation_raw = capture_rgb_frame(env)
        rgb_next_observation_224 = resize_and_crop_rgb_frame(rgb_next_observation_raw)

        episode["observations"].append(observation)
        episode["actions"].append(action)
        episode["rewards"].append(float(reward))
        episode["terminated"].append(bool(terminated))
        episode["truncated"].append(bool(truncated))
        episode["next_observations"].append(next_observation)
        episode["rgb_observations_raw"].append(rgb_observation_raw)
        episode["rgb_observations_224"].append(rgb_observation_224)
        episode["rgb_next_observations_raw"].append(rgb_next_observation_raw)
        episode["rgb_next_observations_224"].append(rgb_next_observation_224)

        if step_index < episode_steps - 1 and (terminated or truncated):
            raise RuntimeError(
                f"Episode ended after {step_index + 1} steps, expected exactly {episode_steps}."
            )

        observation = next_observation
        info = next_info
        rgb_observation_raw = rgb_next_observation_raw
        rgb_observation_224 = rgb_next_observation_224

        if (
            step_index < episode_steps - 1
            and getattr(policy, "done", False)
            and hasattr(env.unwrapped, "set_new_target")
        ):
            try:
                observation, info = env.unwrapped.set_new_target(p_stack=0.0)
            except TypeError:
                observation, info = env.unwrapped.set_new_target()
            rgb_observation_raw = capture_rgb_frame(env)
            rgb_observation_224 = resize_and_crop_rgb_frame(rgb_observation_raw)
            policy.reset(observation, info)

    finalized_episode = finalize_episode(episode)
    finalized_episode["success"] = int(_maybe_scalar(info.get("success"), default=0.0) or 0.0)
    finalized_episode["episode_length"] = episode_steps
    return finalized_episode


def collect_dataset(
    dataset_name: str,
    num_episodes: int,
    episode_steps: int,
    collection_policy_name: str,
    output_path: str | None,
) -> dict[str, Any]:
    if num_episodes <= 0:
        raise ValueError("`num_episodes` must be positive.")
    if episode_steps <= 0:
        raise ValueError("`episode_steps` must be positive.")

    env = make_collection_env(dataset_name=dataset_name, episode_steps=episode_steps)
    policy = make_collection_policy(
        env=env,
        dataset_name=dataset_name,
        policy_name=collection_policy_name,
    )
    destination = Path(output_path) if output_path else default_collection_output_path(
        dataset_name=dataset_name,
        num_episodes=num_episodes,
        episode_steps=episode_steps,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"Collection dataset/environment: {dataset_name}")
    print(f"Collection environment id: {normalize_collection_env_name(dataset_name)}")
    print(f"Collection policy: {policy.name}")
    print(f"Episodes: {num_episodes}")
    print(f"Steps per episode: {episode_steps}")

    progress_interval = max(1, num_episodes // 10)
    episodes: list[dict[str, Any]] = []
    try:
        for episode_index in range(num_episodes):
            episode = run_collection_episode(
                env=env,
                policy=policy,
                episode_steps=episode_steps,
            )
            episodes.append(episode)
            completed = episode_index + 1
            if completed == 1 or completed % progress_interval == 0 or completed == num_episodes:
                print(f"Collected {completed}/{num_episodes} episodes")
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    import numpy as np

    observations = stack_episode_values([episode["observations"] for episode in episodes])
    actions = stack_episode_values([episode["actions"] for episode in episodes])
    rewards = stack_episode_values([episode["rewards"] for episode in episodes])
    terminated = stack_episode_values([episode["terminated"] for episode in episodes])
    truncated = stack_episode_values([episode["truncated"] for episode in episodes])
    next_observations = stack_episode_values([episode["next_observations"] for episode in episodes])
    rgb_observations_raw = stack_episode_values([episode["rgb_observations_raw"] for episode in episodes])
    rgb_observations_224 = stack_episode_values([episode["rgb_observations_224"] for episode in episodes])
    rgb_next_observations_raw = stack_episode_values(
        [episode["rgb_next_observations_raw"] for episode in episodes]
    )
    rgb_next_observations_224 = stack_episode_values(
        [episode["rgb_next_observations_224"] for episode in episodes]
    )
    successes = np.asarray([episode["success"] for episode in episodes], dtype=int)
    episode_lengths = np.asarray([episode["episode_length"] for episode in episodes], dtype=int)
    metadata = np.asarray(
        [
            {
                "dataset_name": dataset_name,
                "environment_name": normalize_collection_env_name(dataset_name),
                "num_episodes": num_episodes,
                "episode_steps": episode_steps,
                "policy": policy.name,
                "rgb_image_size": RGB_IMAGE_SIZE,
            }
        ],
        dtype=object,
    )

    np.savez_compressed(
        destination,
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        next_observations=next_observations,
        rgb_observations_raw=rgb_observations_raw,
        rgb_observations_224=rgb_observations_224,
        rgb_next_observations_raw=rgb_next_observations_raw,
        rgb_next_observations_224=rgb_next_observations_224,
        episode_lengths=episode_lengths,
        successes=successes,
        metadata=metadata,
    )

    mean_success = float(successes.mean()) if len(successes) else 0.0
    print(f"Saved collection to: {destination}")
    print(f"Mean final-step success: {mean_success:.3f}")
    return {
        "output_path": str(destination),
        "num_episodes": num_episodes,
        "episode_steps": episode_steps,
        "policy": policy.name,
    }