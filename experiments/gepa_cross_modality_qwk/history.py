"""Replay historical saved predictions for all six modalities on aligned examples."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from statistics import median
from run import ROOT, OUT, EVAL, data, save, summary
from optimize_roars_prompt_dspy_gepa import parse_label

SUITE = ROOT / "outputs/prompt_evaluation"
FIRST = SUITE / "dspy_gepa_suite_luna_none_20260918T005324Z"
WHISPER_MODEL = SUITE / "dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z"
WHISPER_FIVE = (
    SUITE / "dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z"
)
WHISPER_MANUAL = (
    SUITE / "dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z"
)
DIRS = {
    "manual": "manual_original",
    "parakeet": "qwen3tts_parakeet",
    "qwen3asr": "qwen3tts_qwen3asr",
}
PROGRAMS = {
    "author": "dspy_author_zero_shot",
    "manual": "gepa_manual",
    "gpt4o_context": "gepa_gpt4o_context",
    "gpt4o_no_prompt": "gepa_gpt4o_no_prompt",
    "parakeet": "gepa_qwen3tts_parakeet",
    "qwen3asr": "gepa_qwen3tts_qwen3asr",
    "whisper": "gepa_whisper",
}

PREVIOUS_LUNA_SUITES = (
    "dspy_gepa_v2_suite_luna_none_20260920T160849Z",
    "dspy_gepa_whisper_qwen_retry_luna_none_20260920T161918Z",
    "generalizable_manual_context_seed0",
    "generalizable_v2_mb10_manual_context_seed0",
    "generalization_three_variants_manual_context",
    "generalization_three_variants_parakeet",
)


def previous_luna_runs(history):
    names = {DIRS.get(k, k): k for k in EVAL}
    runs = {
        k: {
            "original/" + n: s["qwk"]
            for n, s in history[k].items()
            if n not in ("author", "prior_median")
        }
        for k in EVAL
    }
    for suite in PREVIOUS_LUNA_SUITES:
        with (SUITE / suite / "comparison.csv").open() as f:
            for r in csv.DictReader(f):
                key = names[r["dataset"]]
                if (
                    r["program"] == "dspy_author_zero_shot"
                    or int(r["n_scored_rows"]) != history[key]["author"]["n"]
                ):
                    continue
                runs[key][suite + "/" + r["program"]] = float(r["qwk"])
    for ds in ("manual", "gpt4o_context", "parakeet"):
        run_name = "gepa_qwen_long_seed1_paired"
        path = SUITE / run_name / DIRS.get(ds, ds) / "summary.json"
        result = next(
            r
            for r in json.loads(path.read_text())["results"]
            if r["prompt"] == "generated_train_only"
        )
        if result["n_scored_rows"] == history[ds]["author"]["n"]:
            runs[ds][run_name + "/generated_train_only"] = result["qwk"]
    return runs


def historical(name):
    rows = data(EVAL[name])
    predictions = {}
    for model, program in PROGRAMS.items():
        if name == "whisper":
            folder = WHISPER_MANUAL if model in ["manual", "author"] else WHISPER_FIVE
        else:
            folder = WHISPER_MODEL if model == "whisper" else FIRST
        path = folder / DIRS.get(name, name) / (program + "_predictions.jsonl")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        labels = []
        for i, (r, p) in enumerate(zip(rows, records, strict=True)):
            assert (r["student"], r["group_key"], r["target"], i) == (
                p["student"],
                p["group_key"],
                p["target"],
                p["index"],
            )
            y = (
                parse_label(p["raw_output"])
                if p["prediction"] is None
                else p["prediction"]
            )
            if y not in (0, 1, 2):
                raise ValueError(path)
            labels.append(y)
        predictions[model] = labels
    predictions["prior_median"] = [
        int(median(x))
        for x in zip(*(predictions[n] for n in ["manual", "gpt4o_context", "qwen3asr"]))
    ]
    return name, {n: summary(rows, p) for n, p in predictions.items()}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = dict(ex.map(historical, EVAL))
    save(OUT / "historical.json", results)
    save(OUT / "previous_luna_runs.json", previous_luna_runs(results))
    for k, v in results.items():
        print(k, {m: round(s["qwk"], 4) for m, s in v.items()})
