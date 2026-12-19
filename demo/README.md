# What happens when a grader hears the wrong word?

[Try the interactive demo](https://aavideora.github.io/Short-Answer-Scoring-Pipeline/demo/)

The demo replays saved results in the browser. Open `index.html` locally to explore it. No credentials, model calls or student audio are required.

## Evidence

- [September grading runs](../experiments/paper_dspy_gepa/README.md) supply the six transcript sources, the original zero-shot grader and six optimized prompts. The 42 QWK and accuracy pairs come from the four September comparison CSVs. Each example joins that source’s evaluation input and predictions by student, story, question and human label, normalizing numeric story keys. Only the question, answer texts and grades appear here. Example WER uses minimum word edits divided by original word count after ignoring case and punctuation.
- The paper *The Effect of Transcription Quality on LLM-Judge Scoring* by Jhunjhunwala, Sun, Deora and colleagues reports the 17.7% gap recovery in Table 1. The wider grid includes additional experiments. Its rows have different coverage, so averaging the grid does not reproduce the paper.
- ROARS Final_Run_Summary v0 provides the separate regenerated Qwen3-TTS and StyleTTS2 corpus results. FT means fine-tuned. Source workbooks and recordings are excluded.
- [Qwen3-ASR MM follow-up](../experiments/qwen3asr_mm_gepa_test/README.md) supplies the [minibatch](../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/minibatch/comparison.csv) and [reflection](../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/reflection_prompt/comparison.csv) comparisons. The native batch-10 prompt was evaluated again in the second comparison. The two evaluations have separate baselines.

After updating results, check the example labels, prompt selections and sample counts against each run before publishing.
