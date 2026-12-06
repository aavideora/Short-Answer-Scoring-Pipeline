from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_roars_matched_354 import CONDITIONS, build_outputs, normalize_question, normalize_story


def canonical_row(student: str, answer: str, target: int) -> dict[str, object]:
    return {
        "student": student,
        "story_title": "roars_story_1",
        "question_num": "Q1",
        "group_key": "roars||1.0||Q1",
        "target": target,
        "modality": "manual",
        "user": f"Story: Example\nQuestion: Why?\nStudent response: {answer}",
    }


class MatchedDatasetBuilderTests(unittest.TestCase):
    def test_normalizes_story_and_question_keys(self) -> None:
        self.assertEqual(normalize_story("roars_story_2"), "2")
        self.assertEqual(normalize_story(2.0), "2")
        self.assertEqual(normalize_question("6.0"), "Q6")

    def test_distinguishes_original_blank_from_missing_asr(self) -> None:
        train = canonical_row("A", "", 0)
        evaluation = canonical_row("B", "A real answer", 2)
        splits = {"train": [train], "eval": [evaluation]}
        workbook_rows = {
            ("A", "1", "Q1"): {
                "target": 0,
                "transcripts": {condition: "" for condition in CONDITIONS},
            },
            ("B", "1", "Q1"): {
                "target": 2,
                "transcripts": {
                    condition: ("A real answer" if condition != "whisper" else "")
                    for condition in CONDITIONS
                },
            },
        }

        outputs, audit = build_outputs(splits, workbook_rows)

        self.assertEqual(outputs[("train", "manual")][0]["transcript_status"], "original_blank")
        self.assertEqual(outputs[("eval", "whisper")][0]["transcript_status"], "asr_missing")
        self.assertTrue(outputs[("eval", "whisper")][0]["user"].endswith("Student response: "))
        self.assertEqual(
            audit["whisper"]["eval"]["transcript_status_counts"],
            {"asr_missing": 1},
        )


if __name__ == "__main__":
    unittest.main()
