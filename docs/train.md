# Training Guide

This guide explains exactly what happens during a training run and where to inspect the important pieces if you want to optimize it.

## Entry Point

The main training command is:

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10
```

The script:

1. builds the OGBench dataloader
2. builds the LeWM forward model
3. builds the trainer with `AdamW`
4. trains for the requested number of epochs
5. prints per-epoch loss summaries

## What Happens During Training

### 1. The Dataset Is Loaded

`train_lewm.py` calls `create_dataloader(...)` from `lewm_training/dataloader.py`.

Each dataset item contains:

- `frames`: shape `[4, 3, 224, 224]`
- `action_blocks`: shape `[4, 5, action_dim]`

Each batch therefore has:

- `frames`: `[batch, 4, 3, 224, 224]`
- `action_blocks`: `[batch, 4, 5, action_dim]`

### 2. The Device Is Chosen

`model/training.py` resolves the device in this order when `device="auto"`:

1. `cuda`
2. `mps`
3. `cpu`

You can override it:

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --device cpu
```

### 3. The Model Is Built

`build_lewm_forward_pass()` creates:

- a vision encoder
- a projection head
- a predictor

Together they form the full latent prediction pipeline.

### 4. The Trainer Is Built

`LeWMTrainer` creates:

- one `AdamW` optimizer
- one `MSELoss`
- one `SIGReg` loss module

The optimizer is attached to the forward model so all model components update together.

### 5. One Batch Is Processed

For each batch:

1. tensors are moved to the selected device
2. the forward model produces latents and predictions
3. MSE is computed between predicted and target latents
4. SIGReg is computed on the flattened latent set
5. total loss is formed as `MSE + 0.1 * SIGReg`
6. gradients are backpropagated
7. `AdamW.step()` updates the parameters

### 6. Epoch Metrics Are Averaged

At the end of each epoch, the trainer records:

- `loss`
- `mse_loss`
- `sigreg_loss`

These values are printed by `train_lewm.py`.

## Important Files to Inspect

If you want to understand or optimize training, inspect these files.

- `train_lewm.py` — command-line training setup
- `model/training.py` — loss computation, optimizer, and epoch loop
- `model/forward_pass.py` — latent sequence construction and target slicing
- `model/sigreg.py` — anti-collapse regularizer
- `lewm_training/dataloader.py` — batch construction and frame normalization
- `model/vision_encoder.py` — the most expensive visual component
- `model/predictor.py` — the temporal world-model core

## Where to Look When Optimizing

### Loss Balance

Watch whether:

- `mse_loss` falls while `sigreg_loss` explodes
- `sigreg_loss` collapses toward zero too quickly
- total loss is dominated by only one term

Start in:

- `LeWMTrainer.training_step(...)`

### Throughput

Watch whether time is mostly spent in:

- dataloader iteration
- image encoding
- predictor forward pass

Start in:

- `lewm_training/dataloader.py`
- `model/vision_encoder.py`
- `model/predictor.py`

### Memory Use

If batch size is limited, inspect:

- image tensor size
- encoder activations
- latent sequence allocations

The biggest memory users are usually the frame batch and the encoder blocks.

### Device Choice

Compare:

- `--device cpu`
- `--device mps`
- `--device cuda`

Depending on the machine, `mps` may or may not outperform `cpu` for this workload.

## Practical Inspection Commands

### Full 10-Epoch Run

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10
```

### Lightweight Run for Inspection

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10 --max-batches 1
```

### Force CPU for Comparison

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10 --device cpu --max-batches 1
```

### Increase Batch Size Carefully

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10 --batch-size 32
```

## Recommended Optimization Order

If you want to tune the system, use this order:

1. verify batch shapes and device
2. run with `--max-batches 1`
3. inspect `mse_loss` and `sigreg_loss`
4. increase batch size until runtime or memory becomes limiting
5. tune model size or SIGReg weight only after the above is stable

## Related Guides

- `offline-data.md` — explains the dataset layout and chunked dataloader
- `mode.md` — explains the exact model flow in detail
- `roadmap.md` — shows where training sits in the broader project plan