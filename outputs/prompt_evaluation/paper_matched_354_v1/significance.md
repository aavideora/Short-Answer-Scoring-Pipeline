| Evaluation condition | Author zero-shot | Manual | GPT-4o context | GPT-4o no prompt | Parakeet | Qwen3ASR | Whisper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual/original | 0.8482 | 0.8520 (p=0.3733) | 0.8731* (p=0.0449) | 0.8578 (p=0.2914) | 0.8830* (p=0.0069) | 0.8488 (p=0.4810) | 0.8753 (p=0.0524) |
| GPT-4o context | 0.7075 | 0.7252 (p=0.0656) | 0.7582* (p=0.0008) | 0.7940* (p=0.0007) | 0.7633* (p=0.0014) | 0.7327 (p=0.0676) | 0.7899* (p=0.0095) |
| GPT-4o no prompt | 0.6948 | 0.7116 (p=0.0640) | 0.7610* (p=0.0001) | 0.7251 (p=0.1076) | 0.7362* (p=0.0102) | 0.7271* (p=0.0118) | 0.7726* (p=0.0024) |
| Qwen3TTS to Parakeet | 0.7171 | 0.7329 (p=0.1187) | 0.7441* (p=0.0450) | 0.7402 (p=0.1349) | 0.7491* (p=0.0040) | 0.7330 (p=0.1881) | 0.7461 (p=0.0533) |
| Qwen3TTS to Qwen3ASR | 0.8381 | 0.8425 (p=0.3857) | 0.8688* (p=0.0384) | 0.8872* (p=0.0033) | 0.8763* (p=0.0035) | 0.8483 (p=0.2477) | 0.8863* (p=0.0090) |
| Whisper large-v3 | 0.7176 | 0.7197 (p=0.4297) | 0.7471 (p=0.0761) | 0.7725* (p=0.0140) | 0.7235 (p=0.3669) | 0.7036 (p=0.7922) | 0.7950* (p=0.0253) |

`*` Raw one-sided paired-bootstrap p < 0.05 versus author zero-shot in the same row.
Holm-adjusted values across all 36 cells are recorded in `significance.csv` and `significance.json`.
