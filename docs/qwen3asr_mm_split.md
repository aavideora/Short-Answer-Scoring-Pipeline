# Qwen3-ASR Multimodal Train/Evaluation Split

## Purpose

The `qwen3tts_qwen3asr_mm` files are a paired transcription-modality variant of the
existing `qwen3tts_qwen3asr` dataset. They are not a newly randomized split. The builder
preserves the exact student/story/question membership and row order of the established
train and evaluation files, then replaces only the student-response transcript with values
from this CSV column:

```text
Qwen3-ASR mm | new qwen3tts_xvec_full audio
```

This design keeps comparisons with the manual, GPT-4o, Parakeet, and existing Qwen3-ASR
conditions paired: the same 640 examples remain in training and the same 341 examples
remain in evaluation. The selected source audio rows are `tts_model=qwen3tts` and
`version=0`, matching the convention used by the existing Qwen3TTS datasets.

## Rebuild command

The comparison CSV is an external input and is not committed to this repository. From the
repository root, regenerate the files with:

```bash
python scripts/build_qwen3asr_mm_split.py \
  "/path/to/Synthetic_ROARS_ASR_Master - Qwen3TTS_Xvec_Compare_20261105_183908_307321.csv"
```

The command writes identical paired datasets under both `data/roars/` and
`data/roars_v2/`:

| Output | Rows |
|---|---:|
| `train_qwen3tts_qwen3asr_mm.jsonl` | 640 |
| `eval_qwen3tts_qwen3asr_mm.jsonl` | 341 |

## Validation and transformations

Before writing, the builder fails if:

- required CSV columns are absent;
- a selected student/story/question key is duplicated;
- CSV and source-dataset membership differ;
- train and evaluation rows overlap; or
- the `roars` and `roars_v2` source membership or ordering differs.

For each output row, the builder retains the existing prompt, human label, group key, and
split membership. It sets `modality` to `qwen3tts_qwen3asr_mm`, inserts the new transcript
after `Student response:`, and recalculates WER against the CSV's `student_answer` value.
