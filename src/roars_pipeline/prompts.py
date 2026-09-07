"""Author-provided prompts used by the scoring stage."""

from __future__ import annotations


TWO_CLASS_ZERO_SHOT_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.\x20

Students have been asked to read a short story and answer reading comprehension questions.

Your task is to classify student responses as correct or incorrect.

You will be given a story, a question, and a student response.

If the student response is correct you will respond OUTPUT = 1.
If the student response is wrong you will respond OUTPUT = 0.
"""


TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.

Students have been asked to read a short story and answer reading comprehension questions.

Your task is to classify student responses as correct or incorrect.

You will be given a story, a question, and a student response.

If the student response is correct you will respond OUTPUT = 1.
If the student response is wrong you will respond OUTPUT = 0.

Here are some examples:

PASSAGE 1: “Climb up here,” called the monkey from the treetops. “The river won’t reach the high branches.”
\x20
The animals raced to the trees. But some of them could not climb up the slippery tree trunks. Their hooves and tails were not made for climbing.

Then the giraffe had an idea. He bent his knees and spoke to the animals. “Climb on to my back. The water is almost here.”  The flooded river was splashing around the animals. The monkey jumped onto the giraffe’s neck and called to the others. The hairy wart hog was next to carefully climb on. One by one the animals helped each other to safety.

QUESTION 1: Why were the animals trying to climb to the treetops?

STUDENT RESPONSE 1: "Climb up here" called the monkey from the treetops.
OUTPUT = 0

STUDENT RESPONSE 2: the river would not be able to reach where they were
OUTPUT = 1

STUDENT RESPONSE 3: The river will want to reach the treetop
OUTPUT = 0

STUDENT RESPONSE 4: they are trying to climb the tree top because the river, the flood was splashing around them
OUTPUT = 1"""


THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.\x20

Students have been asked to read a short story and answer reading comprehension questions.

Your task is to classify student responses as wrong, partially correct, or correct.

An answer is wrong if it definitely does not answer the question correctly.\x20

An answer is partially correct if it gets part of the answer, but leaves out important information.\x20

An answer is correct if it answers the question and includes the key information.

If the student's response is wrong you will respond OUTPUT = 0
If the student's response is partially correct you will respond OUTPUT = 1
If the student's response is correct you will respond OUTPUT = 2
"""


THREE_CLASS_FEW_SHOT_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.

Students have been asked to read a short story and answer reading comprehension questions.

Your task is to classify student responses as correct or incorrect.

You will be given a story, a question, and a student response.

If the student's response is wrong you will respond OUTPUT = 0
If the student's response is partially correct you will respond OUTPUT = 1
If the student's response is correct you will respond OUTPUT = 2

Here are some examples:

PASSAGE: “Climb up here,” called the monkey from the treetops. “The river won’t reach the high branches.”
\x20
The animals raced to the trees. But some of them could not climb up the slippery tree trunks. Their hooves and tails were not made for climbing.

Then the giraffe had an idea. He bent his knees and spoke to the animals. “Climb on to my back. The water is almost here.”  The flooded river was splashing around the animals. The monkey jumped onto the giraffe’s neck and called to the others. The hairy wart hog was next to carefully climb on. One by one the animals helped each other to safety.

QUESTION: Why were the animals trying to climb to the treetops?

STUDENT RESPONSE 1: "Climb up here" called the monkey from the treetops.
OUTPUT = 0

STUDENT RESPONSE 2: the river would not be able to reach where they were
OUTPUT = 1

STUDENT RESPONSE 3: Because of the flood that was racing down the valley and will soon be there.
OUTPUT = 2"""


def get_system_prompts(prompt_mode: str) -> tuple[str, str]:
    if prompt_mode == "zero_shot":
        return TWO_CLASS_ZERO_SHOT_SYSTEM_PROMPT, THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT
    if prompt_mode == "few_shot":
        return TWO_CLASS_FEW_SHOT_SYSTEM_PROMPT, THREE_CLASS_FEW_SHOT_SYSTEM_PROMPT
    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def build_user_prompt(story_text: str, question_text: str, student_answer: str) -> str:
    return f"""Story: {story_text}
Question: {question_text}
Student response: {student_answer}
    """
