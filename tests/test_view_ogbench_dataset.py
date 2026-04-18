from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import lewm_training.viewer as view_ogbench_dataset


class ViewOgbbenchDatasetTests(unittest.TestCase):
    def test_extract_episode_frames_selects_requested_slice(self):
        frames = np.arange(2 * 5 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 5, 4, 4, 3)
        dataset = {"rgb_observations_224": frames}

        selected = view_ogbench_dataset.extract_episode_frames(
            dataset=dataset,
            image_key="rgb_observations_224",
            episode_index=1,
            start_step=1,
            max_frames=2,
            stride=2,
        )

        self.assertEqual(selected.shape, (2, 4, 4, 3))
        np.testing.assert_array_equal(selected[0], frames[1, 1])
        np.testing.assert_array_equal(selected[1], frames[1, 3])

    def test_make_contact_sheet_returns_expected_size(self):
        frames = np.zeros((3, 10, 20, 3), dtype=np.uint8)
        sheet = view_ogbench_dataset.make_contact_sheet(frames, columns=2, padding=5)

        self.assertEqual(sheet.size, (55, 35))

    def test_main_saves_preview_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            dataset_path = temp_path / "demo.npz"
            output_path = temp_path / "preview.png"
            frames = np.zeros((1, 4, 8, 8, 3), dtype=np.uint8)
            np.savez_compressed(dataset_path, rgb_observations_224=frames)

            exit_code = view_ogbench_dataset.main(
                [
                    str(dataset_path),
                    "--max-frames",
                    "4",
                    "--columns",
                    "2",
                    "--output",
                    str(output_path),
                ]
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
