from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_dynamic_gepa_significance import load_records  # noqa: E402
from validate_paper_v3_config import load_config  # noqa: E402


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


class V3ConfigTests(unittest.TestCase):
    def test_subset_training_and_separate_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_rows = [
                {"user": "train a", "target": 0, "student": "s1", "group_key": "q1"},
                {"user": "train b", "target": 2, "student": "s2", "group_key": "q1"},
            ]
            eval_rows = [
                {"user": "eval a", "target": 1, "student": "s3", "group_key": "q1"},
                {"user": "eval b", "target": 2, "student": "s4", "group_key": "q1"},
            ]
            write_jsonl(root / "train_manual.jsonl", train_rows)
            write_jsonl(root / "eval_whisper.jsonl", eval_rows)
            config = root / "conditions.tsv"
            config.write_text(
                "condition\ttrain_file\teval_file\ttrain_gepa\tevaluate\n"
                "manual\ttrain_manual.jsonl\t-\tyes\tno\n"
                "whisper\t-\teval_whisper.jsonl\tno\tyes\n",
                encoding="utf-8",
            )
            manifest = load_config(config, root)
            self.assertEqual(manifest["training_conditions"], ["manual"])
            self.assertEqual(manifest["evaluation_conditions"], ["whisper"])
            self.assertEqual(manifest["conditions"][0]["train"]["rows"], 2)
            self.assertIsNone(manifest["conditions"][0]["eval"])

    def test_train_eval_overlap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows = [
                {"user": "example", "target": 1, "student": "s1", "group_key": "q1"}
            ]
            write_jsonl(root / "train.jsonl", rows)
            write_jsonl(root / "eval.jsonl", rows)
            config = root / "conditions.tsv"
            config.write_text(
                "condition\ttrain_file\teval_file\ttrain_gepa\tevaluate\n"
                "manual\ttrain.jsonl\teval.jsonl\tyes\tyes\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "train/eval overlap"):
                load_config(config, root)


class DynamicSignificanceTests(unittest.TestCase):
    def test_unparsed_prediction_is_identified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            eval_dir = Path(temporary_directory)
            dataset_dir = eval_dir / "whisper"
            dataset_dir.mkdir()
            baseline = {
                "index": 0,
                "student": "s1",
                "group_key": "q1",
                "target": 1,
                "prediction": 1,
                "error": None,
            }
            failed = {**baseline, "prediction": None, "error": "Unparseable label"}
            write_jsonl(
                dataset_dir / "dspy_author_zero_shot_predictions.jsonl", [baseline]
            )
            write_jsonl(dataset_dir / "gepa_manual_predictions.jsonl", [failed])
            with self.assertRaisesRegex(ValueError, "Invalid or unparsed prediction"):
                load_records(eval_dir, "whisper", ["gepa_manual"])


if __name__ == "__main__":
    unittest.main()
