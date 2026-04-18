# Model Flow

This guide explains exactly what the current LeWM model stack does during training.

## High-Level Path

One training sample contains:

- `4` sampled RGB frames
- `4` action blocks
- each action block contains `5` low-level actions

The current forward path is:

1. Encode all `4` frames with the vision encoder.
2. Project the encoder outputs into latent vectors.
3. Keep the `4` latent states as `z1`, `z2`, `z3`, `z4`.
4. Feed the first `3` latents and first `3` action blocks into the predictor.
5. Predict the next latent states `ẑ2`, `ẑ3`, `ẑ4`.
6. Compare them against the target latents `z2`, `z3`, `z4`.

## Main Files

- `model/vision_encoder.py` — ViT-Tiny style image encoder
- `model/projection_head.py` — BatchNorm projection head
- `model/predictor.py` — ViT-Small style temporal predictor with AdaLN conditioning
- `model/forward_pass.py` — assembles the 4-frame latent prediction flow
- `model/sigreg.py` — anti-collapse regularizer
- `model/training.py` — optimizer, losses, epoch loop

## Step 1: Vision Encoding

The encoder takes frames with shape:

- `[batch, 3, 224, 224]`

For a training batch, `model/forward_pass.py` first reshapes:

- `[batch, 4, 3, 224, 224]`

into:

- `[batch * 4, 3, 224, 224]`

That lets the encoder process all 4 frames with one pass.

The encoder output is a CLS-token embedding per frame:

- shape: `[batch * 4, 192]`

## Step 2: Projection Head

The projection head is a single linear layer followed by `BatchNorm1d`.

Its job is to produce the latent vectors used by the world model:

- input: `[batch * 4, 192]`
- output: `[batch * 4, 192]`

These projected embeddings are then reshaped back to:

- `[batch, 4, 192]`

This tensor is the latent sequence:

- `z1`, `z2`, `z3`, `z4`

## Step 3: Predictor Inputs

The predictor does not consume the whole 4-step sequence as supervision inputs.

Instead it uses:

- context latents: `z1`, `z2`, `z3`
- context action blocks: `a1`, `a2`, `a3`

Shapes:

- latent context: `[batch, 3, 192]`
- action context: `[batch, 3, 5, action_dim]`

The action block is flattened inside `model/predictor.py` before projection.

## Step 4: Predictor Outputs

The predictor returns one latent prediction per context position:

- `ẑ2`, `ẑ3`, `ẑ4`

Shape:

- `[batch, 3, 192]`

These predictions are aligned against the target latent slice:

- target latents: `latents[:, 1:4]`
- target sequence: `z2`, `z3`, `z4`

## Step 5: Temporal Objective

The temporal objective is mean squared error:

$$
\mathcal{L}_{mse} = \operatorname{MSE}(\hat{z}_{2:4}, z_{2:4})
$$

This is computed in `model/training.py`.

## Step 6: Anti-Collapse Objective

`model/sigreg.py` implements SIGReg.

Current behavior:

- sample `1024` random unit directions
- project all latent embeddings onto those directions
- compute a univariate Epps-Pulley-style statistic against a standard Gaussian target
- average over all directions

The training code applies SIGReg to all latent vectors in the batch:

- `latents.reshape(-1, latent_dim)`

That means all `4` latent states per sequence contribute to the regularizer.

## Full Training Loss

The current total loss is:

$$
\mathcal{L} = \mathcal{L}_{mse} + 0.1 \cdot \mathcal{L}_{sigreg}
$$

This is the exact objective used by `LeWMTrainer`.

## Optimizer Path

`model/training.py` creates one `AdamW` optimizer over the full forward model:

- encoder parameters
- projection head parameters
- predictor parameters

That means backpropagation updates all three components together.

## What to Inspect If You Want to Optimize It

If you want to improve speed, stability, or accuracy, inspect these parts first.

### 1. Data Throughput

Check:

- `lewm_training/dataloader.py`
- `train_lewm.py` values for `--batch-size` and `--num-workers`

Questions to ask:

- Is loading becoming the bottleneck?
- Is the CPU spending too much time on frame conversion?
- Would preprocessed tensors or cached shards help?

### 2. Vision Encoder Cost

Check:

- `model/vision_encoder.py`

Questions to ask:

- Is the encoder too expensive for the batch size?
- Would mixed precision help?
- Should hidden size, depth, or patch size be adjusted?

### 3. Predictor Capacity

Check:

- `model/predictor.py`

Questions to ask:

- Is `hidden_dim=384` enough?
- Are `6` layers enough or too many?
- Is AdaLN conditioning stable for the current action representation?

### 4. Loss Balance

Check:

- `model/training.py`
- `model/sigreg.py`

Questions to ask:

- Is `0.1` the right SIGReg weight?
- Is MSE dominating the total loss?
- Is SIGReg too strong and hurting prediction quality?

### 5. Device and Runtime

Check:

- `resolve_training_device(...)` in `model/training.py`

Questions to ask:

- Are you using `cpu`, `mps`, or `cuda`?
- Is the selected device actually the fastest on your machine?

## Useful Inspection Points

If you want to instrument the run, these are the best places.

- `LeWMForwardPass.forward(...)` in `model/forward_pass.py` — inspect latent shapes and slices
- `LeWMTrainer.training_step(...)` in `model/training.py` — inspect per-batch losses
- `SIGReg.forward(...)` in `model/sigreg.py` — inspect regularizer magnitude
- `ViTSmallPredictor.forward(...)` in `model/predictor.py` — inspect predictor input/output alignment

## Practical Debug Workflow

Use this order when tuning:

1. confirm dataloader shapes
2. confirm forward-pass tensor shapes
3. inspect `mse_loss` and `sigreg_loss` separately
4. compare runtime on `cpu` vs `mps` or `cuda`
5. tune batch size before changing model depth

## Quick Run

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10
```

For a lightweight inspection run:

```zsh
python train_lewm.py data/cube-single-play-collected-10000x200.npz --epochs 10 --max-batches 1
```