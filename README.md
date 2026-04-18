# Simple OGBench Demo

This workspace contains a tiny Python program that shows the core OGBench flow:

- create an environment with `ogbench.make_env_and_datasets`
- optionally load train/validation datasets
- reset the environment with an optional goal-conditioned `task_id`
- run a short random-policy episode and print basic results

When `env_only=True`, current OGBench versions return just the environment object, and the demo handles that directly.

## Files

- `demo_ogbench.py` — CLI demo program
- `test_demo_ogbench.py` — small `unittest` suite using mocks
- `requirements.txt` — runtime dependency list

## Install

```zsh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Use Python `3.11` for this workspace. On this macOS arm64 setup, Python `3.13` falls back to building `labmaze` from source, which requires `bazel` and breaks the install path for `ogbench`.

If MuJoCo or rendering dependencies are missing on your machine, the runtime setup may still need extra local configuration.

## Run

Environment only, no dataset download:

```zsh
python demo_ogbench.py --dataset pointmaze-medium-navigate-v0 --max-steps 10
```

Load datasets too:

```zsh
python demo_ogbench.py --dataset cube-double-play-singletask-task2-v0 --load-datasets --max-steps 10
```

Goal-conditioned task selection:

```zsh
python demo_ogbench.py --dataset humanoidmaze-large-navigate-v0 --task-id 1 --max-steps 10
```

## Test

```zsh
python -m unittest -v test_demo_ogbench.py
```
