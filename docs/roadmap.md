# LeWM Roadmap

This file captures the current project direction only. It is documentation, not an implementation commitment for the current cleanup task.

## Phase 1 — Offline Data Generation and Preprocessing

1. Data collection script
2. Dataset size: 10,000 episodes, 200 steps each
3. RGB image extraction and `224x224` preprocessing
4. Frame skip `5` and action chunking
5. PyTorch dataloader for 4-frame / 4-action-block sub-trajectories

## Phase 2 — Core Model Architectures

1. ViT-Tiny encoder
2. Custom projection head with BatchNorm
3. ViT-Small predictor
4. AdaLN action conditioning
5. Causal temporal masking

## Phase 3 — LeWM Training Loop

1. Forward pass over 4 latent states
2. Prediction loss with MSE
3. SIGReg anti-collapse objective
4. AdamW optimization over 10 epochs

## Phase 4 — Latent Planning with CEM

1. CEM initialization
2. Imagination rollouts in latent space
3. Goal-distance cost function
4. Elite updates over planning iterations

## Phase 5 — MPC Loop in OGBench

1. Goal embedding extraction
2. Receding-horizon execution loop
3. Evaluation over multiple random seeds
