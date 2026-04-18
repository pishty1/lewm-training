from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_FRAME_SKIP = 5
DEFAULT_SUB_TRAJECTORY_LENGTH = 4
DEFAULT_IMAGE_KEY = "rgb_observations_224"


@dataclass(frozen=True)
class ChunkedTrajectoryBatch:
    frames: np.ndarray
    action_blocks: np.ndarray


def load_npz_dataset(dataset_path: str | Path) -> dict[str, Any]:
    with np.load(dataset_path, allow_pickle=True) as dataset:
        return {key: dataset[key] for key in dataset.files}


def build_action_blocks(actions: np.ndarray, frame_skip: int = DEFAULT_FRAME_SKIP) -> np.ndarray:
    if frame_skip <= 0:
        raise ValueError("`frame_skip` must be positive.")

    actions = np.asarray(actions)
    if actions.ndim != 3:
        raise ValueError(
            f"Expected actions with shape [episodes, steps, action_dim], got {actions.shape}."
        )

    usable_steps = (actions.shape[1] // frame_skip) * frame_skip
    if usable_steps == 0:
        raise ValueError("Not enough action steps to form a single action block.")

    trimmed_actions = actions[:, :usable_steps]
    num_blocks = usable_steps // frame_skip
    return trimmed_actions.reshape(actions.shape[0], num_blocks, frame_skip, actions.shape[2])


def build_chunked_frames(
    frames: np.ndarray,
    num_blocks: int,
    frame_skip: int = DEFAULT_FRAME_SKIP,
) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.ndim != 5:
        raise ValueError(
            f"Expected frames with shape [episodes, steps, height, width, channels], got {frames.shape}."
        )

    required_steps = num_blocks * frame_skip
    if frames.shape[1] < required_steps:
        raise ValueError(
            f"Frames only provide {frames.shape[1]} steps, but {required_steps} are required for {num_blocks} blocks."
        )

    return frames[:, :required_steps:frame_skip]


def build_chunked_trajectories(
    dataset: dict[str, Any],
    image_key: str = DEFAULT_IMAGE_KEY,
    frame_skip: int = DEFAULT_FRAME_SKIP,
) -> ChunkedTrajectoryBatch:
    if "actions" not in dataset:
        raise KeyError("The dataset is missing the `actions` array required for action chunking.")
    if image_key not in dataset:
        raise KeyError(f"The dataset is missing the `{image_key}` frame array.")

    action_blocks = build_action_blocks(np.asarray(dataset["actions"]), frame_skip=frame_skip)
    frames = build_chunked_frames(
        np.asarray(dataset[image_key]),
        num_blocks=action_blocks.shape[1],
        frame_skip=frame_skip,
    )
    return ChunkedTrajectoryBatch(frames=frames, action_blocks=action_blocks)


def _normalize_frames_for_torch(frames: np.ndarray) -> torch.Tensor:
    frame_tensor = torch.from_numpy(np.asarray(frames)).float()
    frame_tensor = frame_tensor.permute(0, 3, 1, 2).contiguous()
    if frame_tensor.max().item() > 1.0:
        frame_tensor = frame_tensor / 255.0
    return frame_tensor


class OGBenchSubTrajectoryDataset(Dataset):
    def __init__(
        self,
        dataset_path: str | Path | None = None,
        dataset: dict[str, Any] | None = None,
        image_key: str = DEFAULT_IMAGE_KEY,
        frame_skip: int = DEFAULT_FRAME_SKIP,
        sub_trajectory_length: int = DEFAULT_SUB_TRAJECTORY_LENGTH,
    ):
        if dataset_path is None and dataset is None:
            raise ValueError("Provide either `dataset_path` or `dataset`.")
        if sub_trajectory_length <= 0:
            raise ValueError("`sub_trajectory_length` must be positive.")

        loaded_dataset = (
            load_npz_dataset(dataset_path) if dataset_path is not None else dict(dataset or {})
        )
        chunked = build_chunked_trajectories(
            loaded_dataset,
            image_key=image_key,
            frame_skip=frame_skip,
        )
        self.frames = chunked.frames
        self.action_blocks = chunked.action_blocks
        self.sub_trajectory_length = sub_trajectory_length
        self.image_key = image_key
        self.frame_skip = frame_skip
        self._index: list[tuple[int, int]] = []

        num_blocks = self.action_blocks.shape[1]
        if num_blocks < sub_trajectory_length:
            raise ValueError(
                f"Need at least {sub_trajectory_length} action blocks per episode, but only found {num_blocks}."
            )

        for episode_index in range(self.frames.shape[0]):
            for start_block in range(0, num_blocks - sub_trajectory_length + 1):
                self._index.append((episode_index, start_block))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        episode_index, start_block = self._index[index]
        end_block = start_block + self.sub_trajectory_length

        frames = self.frames[episode_index, start_block:end_block]
        action_blocks = self.action_blocks[episode_index, start_block:end_block]
        return {
            "frames": _normalize_frames_for_torch(frames),
            "action_blocks": torch.from_numpy(np.asarray(action_blocks)).float(),
            "episode_index": episode_index,
            "start_block": start_block,
        }


def create_dataloader(
    dataset_path: str | Path,
    batch_size: int,
    image_key: str = DEFAULT_IMAGE_KEY,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    sub_trajectory_length: int = DEFAULT_SUB_TRAJECTORY_LENGTH,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = OGBenchSubTrajectoryDataset(
        dataset_path=dataset_path,
        image_key=image_key,
        frame_skip=frame_skip,
        sub_trajectory_length=sub_trajectory_length,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
