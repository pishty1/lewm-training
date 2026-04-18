from __future__ import annotations

import contextlib
import io
import sys
import types
import unittest
from unittest import mock

import demo_ogbench


class FakeActionSpace:
    def sample(self):
        return "action"

    def __repr__(self) -> str:
        return "FakeActionSpace()"


class FakeEnv:
    def __init__(self):
        self.action_space = FakeActionSpace()
        self.observation_space = "FakeObservationSpace()"
        self.reset_calls = []
        self.step_calls = 0

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        return {"state": 0}, {"goal": "demo-goal"}

    def step(self, action):
        self.step_calls += 1
        return {"state": self.step_calls}, 1.0, True, False, {"success": 1}


class DemoOgbbenchTests(unittest.TestCase):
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
        fake_ogbench = types.SimpleNamespace(
            make_env_and_datasets=mock.Mock(return_value=fake_env)
        )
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


if __name__ == "__main__":
    unittest.main()
