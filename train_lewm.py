from __future__ import annotations

import argparse

from lewm_training.dataloader import create_dataloader
from model import build_lewm_forward_pass, train_lewm_model, LeWMTrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LeWM for 10 epochs on the OGBench offline dataset.")
    parser.add_argument(
        "dataset_path",
        nargs="?",
        default="data/cube-single-play-collected-10000x200.npz",
        help="Path to the chunked OGBench .npz dataset.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-key", default="rgb_observations_224")
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--sub-trajectory-length", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dataloader = create_dataloader(
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        image_key=args.image_key,
        frame_skip=args.frame_skip,
        sub_trajectory_length=args.sub_trajectory_length,
        shuffle=True,
        num_workers=args.num_workers,
    )

    model = build_lewm_forward_pass()
    history = train_lewm_model(
        model,
        dataloader,
        LeWMTrainingConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            device=args.device,
        ),
        max_batches=args.max_batches,
    )

    for epoch_index, metrics in enumerate(history, start=1):
        print(
            f"epoch {epoch_index:02d}/{len(history)} "
            f"loss={metrics['loss']:.6f} mse={metrics['mse_loss']:.6f} sigreg={metrics['sigreg_loss']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())