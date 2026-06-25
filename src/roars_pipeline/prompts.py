"""Prompts used by the scoring stage."""

from __future__ import annotations


TWO_CLASS_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.
Students have been asked to read a short story and answer reading comprehension questions.
You will be given a story, a question, and a student response.
Your task is to classify student responses as correct or incorrect.
You will be given a story, a question, and a student response.
If the student's response is correct you will respond "1".
If the student's response is wrong you will respond "0".
Return exactly one character: 0 or 1. Do not explain your answer."""


THREE_CLASS_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.
Students have been asked to read a short story and answer reading comprehension questions.
You will be given a story, a question, and a student response.
Your task is to classify student responses as wrong, partially correct, or correct.
An answer is wrong if it does not answer the question correctly.
An answer is partially correct if it gets part of the answer, but leaves out important information.
An answer is correct if it answers the question and includes the key information.
If the student's response is wrong you will respond "0".
If the student's response is partially correct you will respond "1".
If the student's response is correct you will respond "2".
Return exactly one character: 0, 1, or 2. Do not explain your answer."""


def build_user_prompt(story_text: str, question_text: str, student_answer: str) -> str:
    return f"""Story:
{story_text}

Question:
{question_text}

Student Response:
{student_answer}"""

