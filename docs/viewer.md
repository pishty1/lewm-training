# Viewer

## Goal

The viewer creates a contact sheet from saved RGB trajectories in a collected `.npz` dataset.

## Default Use

```zsh
python view_ogbench_dataset.py \
  data/cube-single-play-collected-10000x200.npz \
  --image-key rgb_observations_224 \
  --episode-index 0 \
  --max-frames 16 \
  --columns 4
```

## Useful Keys

- `rgb_observations_224`
- `rgb_observations_raw`
- `rgb_next_observations_224`
- `rgb_next_observations_raw`

## Output

By default, the viewer writes a PNG preview next to the dataset.
You can override it with `--output`.
