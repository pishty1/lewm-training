# Dataset Format

The collected dataset is saved as a compressed NumPy archive (`.npz`).

## File Layout

A typical file is written to something like:

- `data/cube-single-play-collected-10000x200.npz`

## Array Overview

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

## Image Arrays

Per-step rendered RGB data is stored in four arrays:

- `rgb_observations_raw`
- `rgb_next_observations_raw`
- `rgb_observations_224`
- `rgb_next_observations_224`

## Shapes

The image arrays use this layout:

- `[episodes, steps, height, width, channels]`

Example:

- `rgb_observations_224.shape == (10000, 200, 224, 224, 3)`

The raw rendered size depends on the environment renderer, while the processed `224` arrays are always center-cropped and resized to `224x224`.

## Action Chunking View

The PyTorch dataloader does not use every micro-step directly.

With frame skip `5`:

- Every 5 consecutive actions are grouped into one action block.
- Every 5th frame is sampled to align with those blocks.

That converts per-episode data from:

- `200` low-level frames and `200` low-level actions

into:

- `40` sampled frames
- `40` action blocks of shape `(5, action_dim)`
