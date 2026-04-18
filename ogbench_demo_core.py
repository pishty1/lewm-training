from __future__ import annotations

import argparse
from typing import Any

from ogbench_collection import DEFAULT_COLLECTION_EPISODES, DEFAULT_COLLECTION_STEPS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal OGBench demo: create an environment and run a random rollout."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "collect"),
        default="demo",
        help="Run a short interactive demo or collect a fixed-length dataset.",
    )
    parser.add_argument(
        "--dataset",
        default="pointmaze-medium-navigate-v0",
        help="OGBench dataset/environment name.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=25,
        help="Maximum random interaction steps to run.",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Optional evaluation task id for goal-conditioned environments (1-5).",
    )
    parser.add_argument(
        "--load-datasets",
        action="store_true",
        help="Load train/validation datasets instead of creating the environment only.",
    )
    parser.add_argument(
        "--render-goal",
        action="store_true",
        help="Request a rendered goal image during reset when supported.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=DEFAULT_COLLECTION_EPISODES,
        help="Number of episodes to collect in `collect` mode.",
    )
    parser.add_argument(
        "--episode-steps",
        type=int,
        default=DEFAULT_COLLECTION_STEPS,
        help="Exact number of steps per episode in `collect` mode.",
    )
    parser.add_argument(
        "--collection-policy",
        choices=("auto", "heuristic", "plan", "markov", "cube-biased-random"),
        default="auto",
        help="Collection policy to use in `collect` mode.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional `.npz` output path for collected episodes.",
    )
    return parser


def make_demo_objects(dataset_name: str, load_datasets: bool):
    try:
        import ogbench  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OGBench is not installed. Create a Python 3.11 virtualenv and install dependencies with `uv pip install -r requirements.txt`."
        ) from exc

    if load_datasets:
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(dataset_name)
    else:
        env_result = ogbench.make_env_and_datasets(
            dataset_name,
            env_only=True,
        )
        if isinstance(env_result, tuple):
            env, train_dataset, val_dataset = env_result
        else:
            env, train_dataset, val_dataset = env_result, None, None
    return env, train_dataset, val_dataset


def build_reset_options(task_id: int | None, render_goal: bool) -> dict[str, Any] | None:
    options: dict[str, Any] = {}
    if task_id is not None:
        if not 1 <= task_id <= 5:
            raise ValueError("`task_id` must be between 1 and 5.")
        options["task_id"] = task_id
    if render_goal:
        options["render_goal"] = True
    return options or None


def summarize_datasets(train_dataset: Any, val_dataset: Any) -> None:
    if train_dataset is None or val_dataset is None:
        print("Datasets: skipped (`env_only=True`).")
        return

    train_keys = sorted(train_dataset.keys())
    val_keys = sorted(val_dataset.keys())
    train_size = len(next(iter(train_dataset.values()))) if train_dataset else 0
    val_size = len(next(iter(val_dataset.values()))) if val_dataset else 0
    print(f"Train dataset keys: {train_keys}")
    print(f"Validation dataset keys: {val_keys}")
    print(f"Train samples: {train_size}")
    print(f"Validation samples: {val_size}")


def run_random_episode(env: Any, task_id: int | None, render_goal: bool, max_steps: int) -> int:
    reset_kwargs: dict[str, Any] = {}
    options = build_reset_options(task_id=task_id, render_goal=render_goal)
    if options is not None:
        reset_kwargs["options"] = options

    observation, info = env.reset(**reset_kwargs)
    print(f"Initial observation type: {type(observation).__name__}")
    if "goal" in info:
        print("Goal information is available in `info['goal']`.")
    if "goal_rendered" in info:
        print("Rendered goal image returned in `info['goal_rendered']`.")

    for step_index in range(1, max_steps + 1):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        print(
            f"step={step_index:03d} reward={reward} terminated={terminated} truncated={truncated}"
        )
        if terminated or truncated:
            break

    success = int(info.get("success", 0))
    print(f"Episode success: {success}")
    return success