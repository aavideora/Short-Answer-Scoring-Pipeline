from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from optimize_roars_prompt_dspy_gepa import parse_label
from roars_pipeline.prompts import (
    THREE_CLASS_FEW_SHOT_SYSTEM_PROMPT,
    THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT,
    TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT,
    TWO_CLASS_ZERO_SHOT_SYSTEM_PROMPT,
    build_user_prompt,
    get_system_prompts,
)
from roars_pipeline.scoring import build_messages, extract_first_valid_label


class AuthorPromptTests(unittest.TestCase):
    def test_author_templates_are_pinned_exactly(self) -> None:
        expected_hashes = {
            TWO_CLASS_ZERO_SHOT_SYSTEM_PROMPT: "de54a76ddb7bb371b2e1fe915a82e9b235e5f8873e62a0e9b5fa3c3f4ce7690d",
            TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT: "45931d1ccaa7889a6bdc08ee1ca489d974fb8b22afca21363566bde2c94e1d68",
            THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT: "2391561e3ed4f5b64eb12fa4d54457a58435106a3ef578b36085a879fbb384be",
            THREE_CLASS_FEW_SHOT_SYSTEM_PROMPT: "1fd36e9b04614b8824831d445127ad75d32a276e12989d6a1050dc8384b3ee31",
        }
        for prompt, expected_hash in expected_hashes.items():
            self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), expected_hash)

    def test_prompt_mode_selects_author_templates(self) -> None:
        self.assertEqual(
            get_system_prompts("zero_shot"),
            (TWO_CLASS_ZERO_SHOT_SYSTEM_PROMPT, THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT),
        )
        self.assertEqual(
            get_system_prompts("few_shot"),
            (TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT, THREE_CLASS_FEW_SHOT_SYSTEM_PROMPT),
        )

    def test_request_has_only_author_system_and_user_messages(self) -> None:
        user_prompt = build_user_prompt("A story", "A question?", "An answer")
        self.assertEqual(
            user_prompt,
            "Story: A story\nQuestion: A question?\nStudent response: An answer\n    ",
        )
        self.assertEqual(
            build_messages(TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT, user_prompt),
            [
                {"role": "system", "content": TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

    def test_author_output_format_is_parsed(self) -> None:
        self.assertEqual(extract_first_valid_label("OUTPUT = 1", {"0", "1"}), "1")
        self.assertEqual(extract_first_valid_label("OUTPUT = 2", {"0", "1", "2"}), "2")
        self.assertEqual(extract_first_valid_label("OUPUT = 1", {"0", "1"}), "1")

    def test_dspy_completion_marker_is_ignored(self) -> None:
        self.assertEqual(parse_label("OUTPUT = 0\n[[ ## completed ## ] ]"), 0)

if __name__ == "__main__":
    unittest.main()
