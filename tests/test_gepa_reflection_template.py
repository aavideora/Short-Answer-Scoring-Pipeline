from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import optimize_roars_prompt_dspy_gepa as pipeline
from dspy.teleprompt.gepa.gepa_utils import DspyAdapter


class ReflectionTemplateTests(unittest.TestCase):
    base_args = ["--input", "input.jsonl", "--output-dir", "run"]

    def test_default_uses_builtin_template(self) -> None:
        self.assertIsNone(pipeline.parse_args(self.base_args).reflection_prompt_template)

    def test_loads_exact_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "template.txt"
            text = "Custom instructions.\n<curr_param>\n<side_info>\n"
            path.write_text(text, encoding="utf-8")
            args = pipeline.parse_args(
                self.base_args + ["--reflection-prompt-template-file", str(path)]
            )
            self.assertEqual(args.reflection_prompt_template, text)

    def test_invalid_templates_fail_before_starting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "template.txt"
            for content in [b"", b"<curr_param>", b"<side_info>", b"\xff", None]:
                with self.subTest(content=content):
                    if content is not None:
                        path.write_bytes(content)
                    else:
                        path.unlink()
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as error:
                            pipeline.parse_args(self.base_args + [
                                "--reflection-prompt-template-file", str(path)
                            ])
                    self.assertEqual(error.exception.code, 2)

    def test_adapter_uses_replacement_template_with_live_data(self) -> None:
        template = "CUSTOM TEMPLATE\n<curr_param>\nEVIDENCE:\n<side_info>\nReturn instructions in ``` blocks."
        for reply in ["```\nUpdated rubric\n```", {"text": "```\nUpdated rubric\n```"}]:
            with self.subTest(reply=reply):
                reflection_lm = Mock(return_value=[reply])
                adapter = DspyAdapter(
                    student_module=pipeline.RoarsJudge(),
                    metric_fn=pipeline.gepa_metric,
                    feedback_map={},
                    reflection_lm=reflection_lm,
                    custom_instruction_proposer=pipeline.TemplateInstructionProposer(template),
                )
                candidate = {"judge": "Current rubric", "other": "Leave unchanged"}
                result = adapter.propose_new_texts(
                    candidate,
                    {"judge": [{"Inputs": {"reading_item": "Synthetic story"},
                                "Generated Outputs": {"label": "0"},
                                "Feedback": "The human label is 1."}]},
                    ["judge"],
                )
                self.assertEqual(result, {"judge": "Updated rubric"})
                self.assertEqual(candidate["judge"], "Current rubric")
                prompt = reflection_lm.call_args.args[0]
                for expected in ["Current rubric", "Synthetic story", "The human label is 1.", "CUSTOM TEMPLATE"]:
                    self.assertIn(expected, prompt)
                self.assertTrue(prompt.startswith("CUSTOM TEMPLATE\nCurrent rubric"))
                self.assertNotIn("I provided an assistant", prompt)
                self.assertNotIn("<side_info>", prompt)
                self.assertNotIn("<curr_param>", prompt)

    def test_run_wires_proposer_and_records_exact_template(self) -> None:
        for template in [None, "Replace everything.\n<curr_param>\n<side_info>\n"]:
            with self.subTest(template=template), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                input_path = root / "input.jsonl"
                input_path.write_text("synthetic input\n", encoding="utf-8")
                output_path = root / "run"
                template_path = root / "template.txt"
                if template is not None:
                    template_path.write_text(template, encoding="utf-8")
                args = pipeline.parse_args([
                    "--input", str(input_path), "--output-dir", str(output_path),
                    "--confirm-external-data",
                ] + (["--reflection-prompt-template-file", str(template_path)] if template is not None else []))
                optimized = Mock()
                optimized.judge.signature.instructions = "Updated rubric"
                optimized.detailed_results = Mock(
                    best_idx=0, candidates=[{}], val_aggregate_scores=[1.0],
                    total_metric_calls=1, num_full_val_evals=1,
                )
                optimizer = Mock()
                optimizer.compile.return_value = optimized
                row = {"target": 1, "user": "Synthetic story", "group_key": "g",
                       "_row_id": "row-0001", "_source_line": 1}
                with (
                    patch.object(pipeline, "parse_args", return_value=args),
                    patch.object(pipeline, "load_env"),
                    patch.dict(pipeline.os.environ, {"OPENAI_API_KEY": "test-key"}),
                    patch.object(pipeline, "read_jsonl", return_value=[row]),
                    patch.object(pipeline, "choose_group_split", return_value=([row], [row], ["g"])),
                    patch.object(pipeline, "make_lms", return_value=(Mock(), Mock())),
                    patch.object(pipeline.dspy, "configure"),
                    patch.object(pipeline.dspy, "GEPA", return_value=optimizer) as gepa,
                    patch.object(pipeline, "evaluate_program", return_value=({}, [])),
                    patch.object(pipeline, "summarize_history", return_value={}),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    pipeline.main()
                proposer = gepa.call_args.kwargs["instruction_proposer"]
                manifest = json.loads((output_path / "manifest.json").read_text())
                artifact = output_path / "reflection_prompt_template.txt"
                if template is None:
                    self.assertIsNone(proposer)
                    self.assertEqual(artifact.read_text(), pipeline.InstructionProposalSignature.default_prompt_template)
                    self.assertEqual(manifest["reflection_prompt_template"]["source"], "GEPA default")
                else:
                    self.assertIsInstance(proposer, pipeline.TemplateInstructionProposer)
                    self.assertEqual(proposer.template, template)
                    self.assertEqual(artifact.read_text(encoding="utf-8"), template)
                    self.assertEqual(manifest["reflection_prompt_template"]["source"], str(template_path.resolve()))
                self.assertEqual(
                    manifest["reflection_prompt_template"]["sha256"],
                    hashlib.sha256(artifact.read_bytes()).hexdigest(),
                )



if __name__ == "__main__":
    unittest.main()
