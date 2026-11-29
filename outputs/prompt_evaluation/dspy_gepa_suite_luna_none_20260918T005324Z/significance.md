| Evaluation condition | Author zero-shot | Manual | GPT-4o context | GPT-4o no prompt | Parakeet | Qwen3ASR | Whisper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual/original | 0.8415 | 0.8698* (p=0.0221) | 0.8813* (p=0.0155) | 0.8516 (p=0.3322) | 0.8336 (p=0.6312) | 0.8342 (p=0.6057) | 0.8323 (p=0.7153) |
| GPT-4o context | 0.6957 | 0.7338* (p=0.0185) | 0.7028 (p=0.3670) | 0.7070 (p=0.3214) | 0.7064 (p=0.2772) | 0.6980 (p=0.4462) | 0.7183 (p=0.2423) |
| GPT-4o no prompt | 0.6731 | 0.7158* (p=0.0027) | 0.6570 (p=0.7366) | 0.7061 (p=0.0856) | 0.6539 (p=0.8129) | 0.6803 (p=0.3550) | 0.6872 (p=0.3326) |
| Qwen3TTS to Parakeet | 0.6876 | 0.7003 (p=0.2448) | 0.6918 (p=0.4176) | 0.6944 (p=0.3710) | 0.7195* (p=0.0484) | 0.7112 (p=0.1176) | 0.7023 (p=0.1848) |
| Qwen3TTS to Qwen3ASR | 0.6723 | 0.6829 (p=0.3095) | 0.6675 (p=0.5516) | 0.6604 (p=0.6788) | 0.6950 (p=0.1333) | 0.6792 (p=0.3643) | 0.7016 (p=0.2334) |
| Whisper large-v3 | 0.6799 | 0.7027 (p=0.1422) | 0.6890 (p=0.3582) | 0.6919 (p=0.3265) | 0.6964 (p=0.2257) | 0.6782 (p=0.5244) | 0.7069 (p=0.2596) |

`*` Raw one-sided paired-bootstrap p < 0.05 versus author zero-shot in the same row.
Holm-adjusted values across all 36 cells are recorded in `significance.csv` and `significance.json`.
