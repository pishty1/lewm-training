# Collection

## Goal

Collection mode builds an offline dataset from OGBench manipulation environments.

## Current Behavior

- Uses the single-cube environment flow already wired into the demo CLI
- Supports OGBench oracle policies when available
- Falls back to a noisy cube-biased random policy if the oracle cannot be loaded
- Enforces fixed-length episodes
- Captures rendered RGB observations at every environment step
- Saves both raw frames and processed `224x224` frames

## Run

```zsh
python demo_ogbench.py \
  --mode collect \
  --dataset cube-single-play-v0 \
  --num-episodes 10000 \
  --episode-steps 200 \
  --output data/cube-single-play-collected-10000x200.npz
```

## Naming

Collection mode normalizes OGBench dataset names like:

- `cube-single-play-v0`
- `cube-single-noisy-v0`

into the underlying environment id:

- `cube-single-v0`
