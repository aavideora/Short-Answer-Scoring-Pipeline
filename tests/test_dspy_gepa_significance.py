from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_dspy_gepa_significance import (
    EvaluationRecord,
    PROGRAMS,
    ZERO_SHOT_PROGRAM,
    bootstrap_evaluation_set,
    holm_adjust,
)


class DspyGepaSignificanceTests(unittest.TestCase):
    def test_holm_adjustment_preserves_original_order(self) -> None:
        self.assertEqual(holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])

    def test_one_sample_is_shared_by_all_programs(self) -> None:
        records = []
        for student, target, baseline in [("A", 0, 1), ("B", 1, 0), ("C", 2, 1)]:
            predictions = {ZERO_SHOT_PROGRAM: baseline}
            predictions.update({program: target for program in PROGRAMS})
            records.append(EvaluationRecord(student, target, predictions))

        first = bootstrap_evaluation_set(records, iterations=100, seed=7)
        second = bootstrap_evaluation_set(records, iterations=100, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertTrue(all(result["n_students"] == 3 for result in first))
        self.assertTrue(all(result["delta_qwk"] > 0.0 for result in first))
        self.assertEqual(
            len({result["p_value_one_sided"] for result in first}),
            1,
            "identical programs should have identical p-values under shared samples",
        )


if __name__ == "__main__":
    unittest.main()
