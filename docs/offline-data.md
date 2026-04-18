# Offline Data

This guide combines the dataset format, collection workflow, and PyTorch dataloader details for the OGBench offline training pipeline.

## Dataset Format

The collected dataset is saved as a compressed NumPy archive (`.npz`).

### File Layout

A typical file is written to something like:

- `data/cube-single-play-collected-10000x200.npz`

### Array Overview

The most important arrays are:

- `observations`: environment observations for each step
- `next_observations`: next-step observations
- `actions`: low-level action at every environment step
- `rewards`: scalar reward at every step
- `terminated`: episode termination flags
- `truncated`: episode truncation flags
- `episode_lengths`: one length per episode
- `successes`: one success indicator per episode
- `metadata`: object array with run metadata

### Image Arrays

Per-step rendered RGB data is stored in four arrays:

- `rgb_observations_raw`
- `rgb_next_observations_raw`
- `rgb_observations_224`
- `rgb_next_observations_224`

### Shapes

The image arrays use this layout:

- `[episodes, steps, height, width, channels]`

Example:

- `rgb_observations_224.shape == (10000, 200, 224, 224, 3)`

The raw rendered size depends on the environment renderer, while the processed `224` arrays are always center-cropped and resized to `224x224`.

### Action Chunking View

The PyTorch dataloader does not use every micro-step directly.

With frame skip `5`:

- Every 5 consecutive actions are grouped into one action block.
- Every 5th frame is sampled to align with those blocks.

That converts per-episode data from:

- `200` low-level frames and `200` low-level actions

into:

- `40` sampled frames
- `40` action blocks of shape `(5, action_dim)`

## Collection

Collection mode builds an offline dataset from OGBench manipulation environments.

### Current Behavior

- Uses the single-cube environment flow already wired into the demo CLI
- Supports OGBench oracle policies when available
- Falls back to a noisy cube-biased random policy if the oracle cannot be loaded
- Enforces fixed-length episodes
- Captures rendered RGB observations at every environment step
- Saves both raw frames and processed `224x224` frames

### Run

```zsh
python demo_ogbench.py \
  --mode collect \
  --dataset cube-single-play-v0 \
  --num-episodes 10000 \
  --episode-steps 200 \
  --output data/cube-single-play-collected-10000x200.npz
```

### Naming

Collection mode normalizes OGBench dataset names like:

- `cube-single-play-v0`
- `cube-single-noisy-v0`

into the underlying environment id:

- `cube-single-v0`

## Dataloader

The project includes a PyTorch dataset for frame-skipped, action-chunked offline training.

### Frame Skip and Action Blocks

- Frame skip: `5`
- One action block: 5 consecutive low-level actions
- One sampled frame: every 5th RGB frame aligned with those actions

### Item Layout

`OGBenchSubTrajectoryDataset` yields sub-trajectories.

Each item contains:

- `frames`: 4 consecutive sampled frames
- `action_blocks`: 4 consecutive action blocks
- `episode_index`: source episode index
- `start_block`: start block within the chunked episode

### Shapes

Typical item shapes:

- `frames.shape == (4, 3, 224, 224)`
- `action_blocks.shape == (4, 5, action_dim)`

Typical batch shapes:

- `frames.shape == (batch, 4, 3, 224, 224)`
- `action_blocks.shape == (batch, 4, 5, action_dim)`

### Example

```python
from lewm_training.dataloader import OGBenchSubTrajectoryDataset, create_dataloader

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
    shuffle=True,
)

batch = next(iter(dataloader))
print(batch["frames"].shape)
print(batch["action_blocks"].shape)
```