# LeWM OGBench Workspace

This repository is an organized workspace for collecting OGBench manipulation data, inspecting saved trajectories, and loading chunked sub-trajectories for future world-model training.

## Project Layout

- `lewm_training/` — main Python package
- `model/` — standalone model modules, including the ViT-Tiny vision encoder, projection head, ViT-Small predictor, SIGReg loss, and training loop
- `model/forward_pass.py` — the 4-frame encoder/predictor wrapper for LeWM training setup
- `tests/` — unit tests
- `docs/` — focused project documentation
- `demo_ogbench.py` — thin CLI entrypoint for environment demo and collection
- `view_ogbench_dataset.py` — thin CLI entrypoint for dataset previews
- `lewm_training.dataloader` — package module for chunked offline data loading
- `test.ipynb` — scratch notebook for interactive checks

## Start Here

- **Setup**: `docs/setup.md`
- **Offline data guide**: `docs/offline-data.md`
- **Model flow guide**: `docs/mode.md`
- **Training guide**: `docs/train.md`
- **Viewer usage**: `docs/viewer.md`
- **Long-term roadmap**: `docs/roadmap.md`
- **Docs index**: `docs/README.md`

## The Most Important Concept: Data Layout

The offline dataset is the foundation for the rest of the project.

Each collection run saves a compressed `.npz` file containing:

- low-level step-by-step observations and actions
- per-step rendered RGB images
- processed `224x224` RGB images for vision training
- episode-level metadata such as lengths and successes

For training-oriented loading, the project also exposes a chunked view:

- frame skip = `5`
- one action block = `5` consecutive low-level actions
- one dataset item = `4` consecutive sampled frames + `4` consecutive action blocks

If you only read one extra doc, read `docs/offline-data.md`.

## Quick Commands

### Install

```zsh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Run the environment demo

```zsh
python demo_ogbench.py --dataset pointmaze-medium-navigate-v0 --max-steps 10
```

### Collect offline data

```zsh
python demo_ogbench.py \
  --mode collect \
  --dataset cube-single-play-v0 \
  --num-episodes 10000 \
  --episode-steps 200 \
  --output data/cube-single-play-collected-10000x200.npz
```

### Preview saved frames

```zsh
python view_ogbench_dataset.py \
  data/cube-single-play-collected-10000x200.npz \
  --image-key rgb_observations_224 \
  --episode-index 0 \
  --max-frames 16 \
  --columns 4
```

### Run tests

```zsh
python -m unittest discover -s tests -p 'test_*.py' -v
```

### Train for 10 epochs

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10
```

For a quick smoke run, add `--max-batches 1`.

## Current Scope

This cleanup keeps the existing implemented features intact while making the repository easier to understand and extend.

It does **not** add the future model-training or planning phases yet. Those are documented in `docs/roadmap.md` so the next development steps stay clear.

