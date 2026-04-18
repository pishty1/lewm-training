from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import lewm_training.dataloader as ogbench_dataloader


class OGBenchDataloaderTests(unittest.TestCase):
    def test_build_action_blocks_groups_five_actions(self):
        actions = np.arange(1 * 10 * 5, dtype=np.float32).reshape(1, 10, 5)

        blocks = ogbench_dataloader.build_action_blocks(actions, frame_skip=5)

        self.assertEqual(blocks.shape, (1, 2, 5, 5))
        np.testing.assert_array_equal(blocks[0, 0], actions[0, :5])
        np.testing.assert_array_equal(blocks[0, 1], actions[0, 5:10])

    def test_build_chunked_trajectories_skips_every_five_frames(self):
        frames = np.arange(1 * 20 * 2 * 2 * 3, dtype=np.uint8).reshape(1, 20, 2, 2, 3)
        actions = np.arange(1 * 20 * 5, dtype=np.float32).reshape(1, 20, 5)
        chunked = ogbench_dataloader.build_chunked_trajectories(
            {"rgb_observations_224": frames, "actions": actions},
            frame_skip=5,
        )

        self.assertEqual(chunked.frames.shape, (1, 4, 2, 2, 3))
        self.assertEqual(chunked.action_blocks.shape, (1, 4, 5, 5))
        np.testing.assert_array_equal(chunked.frames[0, 0], frames[0, 0])
        np.testing.assert_array_equal(chunked.frames[0, 1], frames[0, 5])
        np.testing.assert_array_equal(chunked.frames[0, 2], frames[0, 10])
        np.testing.assert_array_equal(chunked.frames[0, 3], frames[0, 15])

    def test_pytorch_dataset_returns_four_frames_and_four_action_blocks(self):
        frames = np.zeros((2, 20, 8, 8, 3), dtype=np.uint8)
        actions = np.arange(2 * 20 * 5, dtype=np.float32).reshape(2, 20, 5)
        dataset = ogbench_dataloader.OGBenchSubTrajectoryDataset(
            dataset={"rgb_observations_224": frames, "actions": actions},
            frame_skip=5,
            sub_trajectory_length=4,
        )

        item = dataset[0]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(tuple(item["frames"].shape), (4, 3, 8, 8))
        self.assertEqual(tuple(item["action_blocks"].shape), (4, 5, 5))
        self.assertEqual(item["episode_index"], 0)
        self.assertEqual(item["start_block"], 0)

    def test_create_dataloader_batches_sub_trajectories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "chunked.npz"
            frames = np.zeros((2, 20, 8, 8, 3), dtype=np.uint8)
            actions = np.zeros((2, 20, 5), dtype=np.float32)
            np.savez_compressed(dataset_path, rgb_observations_224=frames, actions=actions)

            dataloader = ogbench_dataloader.create_dataloader(
                dataset_path=dataset_path,
                batch_size=2,
                shuffle=False,
                num_workers=0,
            )
            batch = next(iter(dataloader))

        self.assertEqual(tuple(batch["frames"].shape), (2, 4, 3, 8, 8))
        self.assertEqual(tuple(batch["action_blocks"].shape), (2, 4, 5, 5))


if __name__ == "__main__":
    unittest.main()
