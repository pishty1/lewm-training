from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_IMAGE_KEY = "rgb_observations_224"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preview RGB frames from an OGBench collection `.npz` dataset."
    )
    parser.add_argument("dataset_path", help="Path to the collected `.npz` dataset.")
    parser.add_argument(
        "--image-key",
        default=DEFAULT_IMAGE_KEY,
        help="Dataset key to visualize, e.g. `rgb_observations_224` or `rgb_observations_raw`.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index to preview.",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="Step offset within the selected episode.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=16,
        help="Maximum number of frames to include in the contact sheet.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Sample every Nth frame from the chosen episode.",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=4,
        help="Number of columns in the contact sheet.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output image path. Defaults to `<dataset-stem>-preview.png`.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the generated contact sheet with the platform image viewer.",
    )
    return parser


def load_dataset(dataset_path: str | Path) -> dict[str, Any]:
    with np.load(dataset_path, allow_pickle=True) as dataset:
        return {key: dataset[key] for key in dataset.files}


def summarize_dataset(dataset: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    summary: dict[str, tuple[int, ...]] = {}
    for key, value in dataset.items():
        shape = getattr(value, "shape", ())
        summary[key] = tuple(shape)
    return summary


def ensure_rgb_uint8(array: Any) -> np.ndarray:
    frame = np.asarray(array)
    if frame.ndim != 3:
        raise ValueError(f"Expected an RGB frame with 3 dimensions, got shape {frame.shape}.")
    if frame.shape[-1] != 3:
        raise ValueError(f"Expected RGB channels in the last dimension, got shape {frame.shape}.")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def extract_episode_frames(
    dataset: dict[str, Any],
    image_key: str,
    episode_index: int,
    start_step: int,
    max_frames: int,
    stride: int,
) -> np.ndarray:
    if image_key not in dataset:
        raise KeyError(f"Image key `{image_key}` is not present in the dataset.")
    if max_frames <= 0:
        raise ValueError("`max_frames` must be positive.")
    if stride <= 0:
        raise ValueError("`stride` must be positive.")

    frames = np.asarray(dataset[image_key])
    if frames.ndim != 5:
        raise ValueError(
            f"Expected `{image_key}` to have shape [episodes, steps, height, width, channels], got {frames.shape}."
        )
    num_episodes = frames.shape[0]
    if not 0 <= episode_index < num_episodes:
        raise IndexError(
            f"Episode index {episode_index} is out of range for {num_episodes} episodes."
        )

    episode_frames = frames[episode_index]
    selected = episode_frames[start_step::stride][:max_frames]
    if len(selected) == 0:
        raise ValueError("No frames were selected; adjust `start_step`, `max_frames`, or `stride`.")
    return np.stack([ensure_rgb_uint8(frame) for frame in selected])


def make_contact_sheet(
    frames: np.ndarray,
    columns: int = 4,
    padding: int = 8,
    background_color: tuple[int, int, int] = (24, 24, 24),
) -> Image.Image:
    if columns <= 0:
        raise ValueError("`columns` must be positive.")

    prepared_frames = [Image.fromarray(ensure_rgb_uint8(frame), mode="RGB") for frame in frames]
    frame_width, frame_height = prepared_frames[0].size
    rows = (len(prepared_frames) + columns - 1) // columns
    sheet_width = columns * frame_width + padding * (columns + 1)
    sheet_height = rows * frame_height + padding * (rows + 1)
    sheet = Image.new("RGB", (sheet_width, sheet_height), color=background_color)

    for index, frame in enumerate(prepared_frames):
        row = index // columns
        column = index % columns
        x = padding + column * (frame_width + padding)
        y = padding + row * (frame_height + padding)
        sheet.paste(frame, (x, y))

    return sheet


def default_output_path(dataset_path: str | Path, image_key: str, episode_index: int) -> Path:
    dataset_path = Path(dataset_path)
    return dataset_path.with_name(
        f"{dataset_path.stem}-{image_key}-episode{episode_index}-preview.png"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset_path)
    summary = summarize_dataset(dataset)
    print(f"Dataset: {args.dataset_path}")
    for key, shape in sorted(summary.items()):
        print(f"{key}: {shape}")

    frames = extract_episode_frames(
        dataset=dataset,
        image_key=args.image_key,
        episode_index=args.episode_index,
        start_step=args.start_step,
        max_frames=args.max_frames,
        stride=args.stride,
    )
    sheet = make_contact_sheet(frames, columns=args.columns)
    output_path = Path(args.output) if args.output else default_output_path(
        args.dataset_path,
        image_key=args.image_key,
        episode_index=args.episode_index,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    print(f"Saved preview: {output_path}")

    if args.show:
        sheet.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())