from __future__ import annotations

from .collection import (
    DEFAULT_COLLECTION_EPISODES,
    DEFAULT_COLLECTION_STEPS,
    CubeBiasedRandomPolicy,
    OracleCollectionPolicy,
    build_ogbench_oracle_policy,
    collect_dataset,
    default_collection_output_path,
    finalize_episode,
    make_collection_env,
    make_collection_policy,
    normalize_collection_env_name,
    run_collection_episode,
    stack_episode_values,
)
from .demo_core import (
    build_parser,
    build_reset_options,
    make_demo_objects,
    run_random_episode,
    summarize_datasets,
)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "collect":
        collect_dataset(
            dataset_name=args.dataset,
            num_episodes=args.num_episodes,
            episode_steps=args.episode_steps,
            collection_policy_name=args.collection_policy,
            output_path=args.output,
        )
        return 0

    env, train_dataset, val_dataset = make_demo_objects(
        dataset_name=args.dataset,
        load_datasets=args.load_datasets,
    )

    print(f"Dataset/environment: {args.dataset}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    summarize_datasets(train_dataset, val_dataset)
    run_random_episode(
        env=env,
        task_id=args.task_id,
        render_goal=args.render_goal,
        max_steps=args.max_steps,
    )
    return 0


__all__ = [
    "DEFAULT_COLLECTION_EPISODES",
    "DEFAULT_COLLECTION_STEPS",
    "CubeBiasedRandomPolicy",
    "OracleCollectionPolicy",
    "build_ogbench_oracle_policy",
    "build_parser",
    "build_reset_options",
    "collect_dataset",
    "default_collection_output_path",
    "finalize_episode",
    "main",
    "make_collection_env",
    "make_collection_policy",
    "make_demo_objects",
    "normalize_collection_env_name",
    "run_collection_episode",
    "run_random_episode",
    "stack_episode_values",
    "summarize_datasets",
]
