# Dataloader

## Goal

The project already includes a PyTorch dataset for frame-skipped, action-chunked offline training.

## Frame Skip and Action Blocks

- Frame skip: `5`
- One action block: 5 consecutive low-level actions
- One sampled frame: every 5th RGB frame aligned with those actions

## Item Layout

`OGBenchSubTrajectoryDataset` yields sub-trajectories.

Each item contains:

- `frames`: 4 consecutive sampled frames
- `action_blocks`: 4 consecutive action blocks
- `episode_index`: source episode index
- `start_block`: start block within the chunked episode

## Shapes

Typical item shapes:

- `frames.shape == (4, 3, 224, 224)`
- `action_blocks.shape == (4, 5, action_dim)`

Typical batch shapes:

- `frames.shape == (batch, 4, 3, 224, 224)`
- `action_blocks.shape == (batch, 4, 5, action_dim)`

## Example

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
