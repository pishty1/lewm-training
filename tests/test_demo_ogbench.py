from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import lewm_training.collection as ogbench_collection
import lewm_training.demo as demo_ogbench


class FakeActionSpace:
    def sample(self):
        return [0.0, 0.0, 0.0, 0.0, -1.0]

    def __repr__(self) -> str:
        return "FakeActionSpace()"


class FakeEnv:
    def __init__(self):
        self.action_space = FakeActionSpace()
        self.observation_space = "FakeObservationSpace()"
        self.reset_calls = []
        self.step_calls = 0
        self.unwrapped = self

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        return {"state": 0}, {"goal": "demo-goal"}

    def step(self, action):
        self.step_calls += 1
        return {"state": self.step_calls}, 1.0, True, False, {"success": 1}

    def close(self):
        return None


class FakeCollectionEnv:
    def __init__(self, end_on_final_step: bool = True):
        self.action_space = FakeActionSpace()
        self.observation_space = "FakeObservationSpace()"
        self.unwrapped = self
        self.reset_calls = []
        self.step_calls = 0
        self.end_on_final_step = end_on_final_step
        self.current_step = 0

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        self.current_step = 0
        return self._observation(), self._info()

    def step(self, action):
        self.step_calls += 1
        self.current_step += 1
        terminated = False
        truncated = self.end_on_final_step and self.current_step == 3
        return self._observation(), 1.0, terminated, truncated, self._info(success=truncated)

    def set_new_target(self, p_stack=0.0):
        del p_stack
        return self._observation(), self._info()

    def close(self):
        return None

    def render(self, camera=None):
        del camera
        height = 320
        width = 240
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = 50 + self.current_step
        frame[..., 1] = 120
        frame[..., 2] = 200
        return frame

    def _observation(self):
        return [self.current_step, 0.0]

    def _info(self, success: bool = False):
        return {
            "proprio/effector_pos": [0.0, 0.0, 0.2],
            "proprio/effector_yaw": [0.0],
            "proprio/gripper_contact": 0.0,
            "privileged/target_block": 0,
            "privileged/block_0_pos": [0.1, 0.0, 0.02],
            "privileged/block_0_yaw": [0.0],
            "privileged/target_block_pos": [0.15, 0.0, 0.02],
            "privileged/target_block_yaw": [0.0],
            "success": int(success),
        }


class FixedActionPolicy:
    def __init__(self):
        self.name = "test-policy"

    @property
    def done(self):
        return False

    def reset(self, observation, info):
        del observation, info

    def select_action(self, observation, info):
        del observation, info
        return [0.0, 0.0, 0.0, 0.0, -1.0]


class DemoOgbbenchTests(unittest.TestCase):
    def test_resize_and_crop_rgb_frame_returns_224_square(self):
        frame = np.zeros((320, 240, 3), dtype=np.uint8)
        resized = ogbench_collection.resize_and_crop_rgb_frame(frame)

        self.assertEqual(resized.shape, (224, 224, 3))
        self.assertEqual(resized.dtype, np.uint8)

    def test_normalize_collection_env_name_strips_dataset_suffix(self):
        self.assertEqual(
            demo_ogbench.normalize_collection_env_name("cube-single-play-v0"),
            "cube-single-v0",
        )
        self.assertEqual(
            demo_ogbench.normalize_collection_env_name("cube-single-noisy-v0"),
            "cube-single-v0",
        )

    def test_build_reset_options_without_values(self):
        self.assertIsNone(demo_ogbench.build_reset_options(None, False))

    def test_build_reset_options_with_task_and_goal(self):
        options = demo_ogbench.build_reset_options(3, True)
        self.assertEqual(options, {"task_id": 3, "render_goal": True})

    def test_build_reset_options_rejects_invalid_task_id(self):
        with self.assertRaises(ValueError):
            demo_ogbench.build_reset_options(0, False)

    def test_make_demo_objects_uses_env_only_by_default(self):
        fake_env = FakeEnv()
        fake_ogbench = types.SimpleNamespace(make_env_and_datasets=mock.Mock(return_value=fake_env))
        with mock.patch.dict(sys.modules, {"ogbench": fake_ogbench}):
            env, train_dataset, val_dataset = demo_ogbench.make_demo_objects(
                "pointmaze-medium-navigate-v0", load_datasets=False
            )

        self.assertIs(env, fake_env)
        self.assertIsNone(train_dataset)
        self.assertIsNone(val_dataset)
        fake_ogbench.make_env_and_datasets.assert_called_once_with(
            "pointmaze-medium-navigate-v0", env_only=True
        )

    def test_make_demo_objects_accepts_tuple_env_only_result(self):
        fake_env = FakeEnv()
        fake_ogbench = types.SimpleNamespace(
            make_env_and_datasets=mock.Mock(return_value=(fake_env, None, None))
        )
        with mock.patch.dict(sys.modules, {"ogbench": fake_ogbench}):
            env, train_dataset, val_dataset = demo_ogbench.make_demo_objects(
                "pointmaze-medium-navigate-v0", load_datasets=False
            )

        self.assertIs(env, fake_env)
        self.assertIsNone(train_dataset)
        self.assertIsNone(val_dataset)

    def test_make_demo_objects_loads_datasets_when_requested(self):
        fake_env = FakeEnv()
        fake_train = {"observations": [1, 2, 3]}
        fake_val = {"observations": [4]}
        fake_ogbench = types.SimpleNamespace(
            make_env_and_datasets=mock.Mock(return_value=(fake_env, fake_train, fake_val))
        )
        with mock.patch.dict(sys.modules, {"ogbench": fake_ogbench}):
            env, train_dataset, val_dataset = demo_ogbench.make_demo_objects(
                "cube-double-play-singletask-task2-v0", load_datasets=True
            )

        self.assertIs(env, fake_env)
        self.assertEqual(train_dataset, fake_train)
        self.assertEqual(val_dataset, fake_val)
        fake_ogbench.make_env_and_datasets.assert_called_once_with(
            "cube-double-play-singletask-task2-v0"
        )

    def test_main_runs_episode_and_prints_summary(self):
        fake_env = FakeEnv()
        fake_train = {"observations": [1, 2], "actions": [0, 1]}
        fake_val = {"observations": [3], "actions": [1]}

        with mock.patch.object(
            demo_ogbench,
            "make_demo_objects",
            return_value=(fake_env, fake_train, fake_val),
        ):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exit_code = demo_ogbench.main(
                    [
                        "--dataset",
                        "pointmaze-medium-navigate-v0",
                        "--max-steps",
                        "3",
                        "--task-id",
                        "2",
                        "--load-datasets",
                    ]
                )

        output = buffer.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Dataset/environment: pointmaze-medium-navigate-v0", output)
        self.assertIn("Train samples: 2", output)
        self.assertIn("Episode success: 1", output)
        self.assertEqual(fake_env.reset_calls[0], {"options": {"task_id": 2}})
        self.assertEqual(fake_env.step_calls, 1)

    def test_run_collection_episode_enforces_exact_length(self):
        fake_env = FakeCollectionEnv(end_on_final_step=True)
        episode = demo_ogbench.run_collection_episode(
            env=fake_env,
            policy=FixedActionPolicy(),
            episode_steps=3,
        )

        self.assertEqual(fake_env.step_calls, 3)
        self.assertEqual(episode["episode_length"], 3)
        self.assertEqual(list(episode["rewards"]), [1.0, 1.0, 1.0])
        self.assertEqual(episode["rgb_observations_raw"].shape, (3, 320, 240, 3))
        self.assertEqual(episode["rgb_observations_224"].shape, (3, 224, 224, 3))
        self.assertEqual(episode["rgb_next_observations_224"].shape, (3, 224, 224, 3))

    def test_run_collection_episode_raises_on_early_termination(self):
        class EarlyDoneEnv(FakeCollectionEnv):
            def step(self, action):
                del action
                self.step_calls += 1
                self.current_step += 1
                return self._observation(), 1.0, False, self.current_step == 1, self._info()

        with self.assertRaises(RuntimeError):
            demo_ogbench.run_collection_episode(
                env=EarlyDoneEnv(),
                policy=FixedActionPolicy(),
                episode_steps=3,
            )

    def test_collect_dataset_saves_npz(self):
        fake_env = FakeCollectionEnv(end_on_final_step=True)
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = f"{temp_dir}/collection.npz"
            with mock.patch.object(ogbench_collection, "make_collection_env", return_value=fake_env):
                with mock.patch.object(
                    ogbench_collection,
                    "make_collection_policy",
                    return_value=FixedActionPolicy(),
                ):
                    result = demo_ogbench.collect_dataset(
                        dataset_name="cube-single-play-v0",
                        num_episodes=2,
                        episode_steps=3,
                        collection_policy_name="auto",
                        output_path=output_path,
                    )

            dataset = np.load(output_path, allow_pickle=True)

        self.assertEqual(result["num_episodes"], 2)
        self.assertEqual(result["episode_steps"], 3)
        self.assertEqual(fake_env.step_calls, 6)
        self.assertEqual(dataset["rgb_observations_raw"].shape, (2, 3, 320, 240, 3))
        self.assertEqual(dataset["rgb_observations_224"].shape, (2, 3, 224, 224, 3))
        self.assertEqual(dataset["rgb_next_observations_224"].shape, (2, 3, 224, 224, 3))

    def test_main_collect_mode_dispatches_to_collection(self):
        with mock.patch.object(demo_ogbench, "collect_dataset") as collect_dataset:
            exit_code = demo_ogbench.main(
                [
                    "--mode",
                    "collect",
                    "--dataset",
                    "cube-single-play-v0",
                    "--num-episodes",
                    "2",
                    "--episode-steps",
                    "3",
                ]
            )

        self.assertEqual(exit_code, 0)
        collect_dataset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
