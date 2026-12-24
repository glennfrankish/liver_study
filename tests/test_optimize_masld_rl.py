from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from optimize_masld_rl import train_q_learning_agent, _write_learning_curve_svg


class ReinforcementLearningFeatureSelectionTests(unittest.TestCase):
    def test_agent_prefers_feature_with_greater_validation_reward(self) -> None:
        scores = {
            0: 0.50,
            1: 0.60,
            2: 0.45,
            3: 0.55,
        }

        q_values, visits, history = train_q_learning_agent(
            ["useful", "harmful"],
            lambda state: scores[state],
            episodes=200,
            seed=17,
            initial_states=[1, 2],
        )

        self.assertGreater(q_values[0, 0], q_values[0, 1])
        self.assertIn(0, visits)
        self.assertTrue(all(state in scores for state in visits))
        self.assertEqual(len(history), 201)
        self.assertGreater(history[-1]["best_cv_average_precision"], scores[0])
        self.assertTrue(
            all(
                earlier["best_cv_average_precision"]
                <= later["best_cv_average_precision"]
                for earlier, later in zip(history, history[1:])
            )
        )

    def test_learning_curve_is_written_as_svg(self) -> None:
        history = [
            {
                "episode": 0,
                "states_evaluated": 2,
                "best_cv_average_precision": 0.55,
            },
            {
                "episode": 1,
                "states_evaluated": 3,
                "best_cv_average_precision": 0.60,
            },
        ]
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "curve.svg"
            _write_learning_curve_svg(history, 0.50, output_path)
            content = output_path.read_text(encoding="utf-8")

        self.assertIn("<svg", content)
        self.assertIn("Best development CV AP", content)


if __name__ == "__main__":
    unittest.main()
