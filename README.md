# Simple OGBench Demo

This workspace contains a tiny Python program that shows the core OGBench flow:

- create an environment with `ogbench.make_env_and_datasets`
- optionally load train/validation datasets
- reset the environment with an optional goal-conditioned `task_id`
- run a short random-policy episode and print basic results
- collect fixed-length single-cube datasets with an OGBench heuristic oracle when available, otherwise a noisy cube-biased random policy
- capture raw RGB frames during collection and save center-cropped `224x224` versions for vision pipelines

When `env_only=True`, current OGBench versions return just the environment object, and the demo handles that directly.

Collection mode uses OGBench's manipulation data-collection environment (`mode="data_collection"`) and normalizes names like `cube-single-play-v0` to the underlying environment id `cube-single-v0` automatically.

## Files

- `demo_ogbench.py` — CLI demo program
- `view_ogbench_dataset.py` — preview saved RGB frames from a collected dataset
- `ogbench_dataloader.py` — frame-skipped action-chunked PyTorch dataset utilities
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

## Collect data

Collect `10,000` single-cube episodes with exactly `200` steps each:

```zsh
python demo_ogbench.py \
	--mode collect \
	--dataset cube-single-play-v0 \
	--num-episodes 10000 \
	--episode-steps 200 \
	--output data/cube-single-play-collected-10000x200.npz
```

Policy selection notes:

- `--collection-policy auto` uses the upstream OGBench cube oracle when it can be imported.
- `--collection-policy plan` prefers the OGBench non-Markovian cube plan oracle.
- `--collection-policy markov` prefers the OGBench closed-loop Markov oracle.
- If the oracle modules are unavailable, the script falls back to a noisy random policy biased toward the cube.

The collector enforces exact episode length. If an episode ends before the requested horizon, the run fails instead of silently producing shorter trajectories.

Each collected step also stores rendered RGB images:

- `rgb_observations_raw` and `rgb_next_observations_raw` keep the uncropped `render()` frames.
- `rgb_observations_224` and `rgb_next_observations_224` store center-cropped, resized `224x224` RGB images.

This uses `Pillow` for image preprocessing.

## View collected frames

Generate a contact sheet from the saved `224x224` RGB observations:

```zsh
python view_ogbench_dataset.py \
	data/cube-single-play-collected-10000x200.npz \
	--image-key rgb_observations_224 \
	--episode-index 0 \
	--max-frames 16 \
	--columns 4
```

This writes a preview image next to the dataset by default. You can also pick raw frames instead:

```zsh
python view_ogbench_dataset.py \
	data/cube-single-play-collected-10000x200.npz \
	--image-key rgb_observations_raw \
	--episode-index 0 \
	--max-frames 9 \
	--columns 3 \
	--output data/cube-single-raw-preview.png
```

## PyTorch dataloader

The action loader applies a frame skip of `5` and groups every 5 consecutive actions into one action block.
Each dataset item returns `4` consecutive frames and `4` consecutive action blocks.

```python
from ogbench_dataloader import OGBenchSubTrajectoryDataset, create_dataloader

dataset = OGBenchSubTrajectoryDataset(
	dataset_path="data/cube-single-play-collected-10000x200.npz",
	image_key="rgb_observations_224",
	frame_skip=5,
	sub_trajectory_length=4,
)

item = dataset[0]
print(item["frames"].shape)
print(item["action_blocks"].shape)

dataloader = create_dataloader(
	dataset_path="data/cube-single-play-collected-10000x200.npz",
	batch_size=8,
	image_key="rgb_observations_224",
	frame_skip=5,
	sub_trajectory_length=4,
)

batch = next(iter(dataloader))
print(batch["frames"].shape)
print(batch["action_blocks"].shape)
```

## Test

```zsh
python -m unittest -v test_demo_ogbench.py test_view_ogbench_dataset.py test_ogbench_dataloader.py
```
