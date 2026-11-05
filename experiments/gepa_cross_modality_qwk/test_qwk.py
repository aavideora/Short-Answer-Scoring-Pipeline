import unittest

import dspy

from continue_qwk import TARGET, qwk_metric
from run import base


class QWKMetricTests(unittest.TestCase):
    def test_mean_reward_matches_target_condition(self):
        gold = [0, 0, 1, 2, 2]
        metric = qwk_metric([{"target": y} for y in gold])
        for labels in (gold, [0, 0, 0, 1, 2], [2, 2, 1, 0, 0], [1] * len(gold)):
            with self.subTest(labels=labels):
                actual = base.cohen_kappa(
                    list(zip(gold, labels)), [0, 1, 2], "quadratic"
                )
                rewards = [
                    metric(dspy.Example(target=y), dspy.Prediction(label=str(p))).score
                    for y, p in zip(gold, labels)
                ]
                margin = sum(r * (4 + 4 * (1 - TARGET)) - 4 for r in rewards) / len(
                    gold
                )
                chance = (
                    sum((y - p) ** 2 for y in gold for p in labels) / len(gold) ** 2
                )
                self.assertAlmostEqual(margin, chance * (actual - TARGET))
