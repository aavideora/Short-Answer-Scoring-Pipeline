"""Run train <modality>, lock, then eval. All API traffic goes through meter.py."""

import argparse
import hashlib
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import optimize_roars_prompt_dspy_gepa as base
import dspy
from meter import Ledger, MeteredLM
from statistics import median

OUT = Path(
    os.environ.get("ROARS_GEPA_OUTPUT_DIR", ROOT / "outputs/gepa_cross_modality_qwk")
).resolve()
TRAIN = {
    "manual": "train",
    "gpt4o_context": "train_gpt4o_context",
    "qwen3asr": "train_qwen3tts_qwen3asr",
}
EVAL = {
    "manual": "eval_original",
    "gpt4o_context": "eval_gpt4o_context",
    "gpt4o_no_prompt": "eval_gpt4o_no_prompt",
    "parakeet": "eval_qwen3tts_parakeet",
    "qwen3asr": "eval_qwen3tts_qwen3asr",
    "whisper": "eval_whisper",
}
# Held out in all transcripts; cover a cause, a duration, and an action across both stories.
HOLD = ["roars||1||Q4", "roars||1||Q8", "roars||2||Q3"]
THREADS = 12
SEED = 27


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def summary(rows, labels):
    pairs = [(r["target"], p) for r, p in zip(rows, labels, strict=True)]
    return {
        "qwk": float(base.cohen_kappa(pairs, [0, 1, 2], "quadratic")),
        "accuracy": sum(a == b for a, b in pairs) / len(pairs),
        "n": len(pairs),
    }


def data(name):
    return base.read_jsonl(ROOT / "data/roars_v2" / (name + ".jsonl"))


def sample_dev(rows):
    samples = []
    for key in HOLD:
        group = [r for r in rows if base.canonical_group_key(r["group_key"]) == key]
        samples.extend(random.Random(f"{SEED}:{key}").sample(group, 32))
    return samples


def scores(program, rows, lm, blank_guard=True):
    def call(text):
        if blank_guard and not text.rsplit("\nStudent response:", 1)[-1].strip():
            return 0
        with dspy.context(lm=lm):
            value = base.parse_label(program(reading_item=text).label)
        if value is None:
            raise ValueError("Unparsed label during ranking/evaluation")
        return value

    texts = [r["user"] for r in rows]
    unique = list(dict.fromkeys(texts))
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        pred = dict(zip(unique, pool.map(call, unique)))
    return [pred[t] for t in texts]


def rank(labels, dev):
    per = {k: summary(rows, labels[k])["qwk"] for k, rows in dev.items()}
    return {
        "macro": sum(per.values()) / len(per),
        "minimum": min(per.values()),
        "by_modality": per,
    }


def train(name, ledger):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if (folder / "selected.json").exists():
        return
    sources = {k: data(v) for k, v in TRAIN.items()}
    dev = {k: sample_dev(rows) for k, rows in sources.items()}
    pool = [
        r for r in sources[name] if base.canonical_group_key(r["group_key"]) not in HOLD
    ]
    # Balance label representation for reflection only; validation retains natural frequencies.
    classes = [[r for r in pool if r["target"] == y] for y in range(3)]
    rng = random.Random(SEED)
    balanced = [
        r for group in classes for r in rng.sample(group, min(map(len, classes)))
    ]
    rng.shuffle(balanced)
    val = dev[name][::2]
    task = MeteredLM("gpt-5.6-luna", "none", "train:" + name, ledger, 8.5)
    reflect = MeteredLM("gpt-5.6-sol", "medium", "reflect:" + name, ledger, 8.5)
    dspy.configure(lm=task)
    seed = (HERE / "seed.txt").read_text()
    template = (HERE / "reflection.txt").read_text()
    save(
        folder / "config.json",
        {
            "source": name,
            "holdout": HOLD,
            "seed": SEED,
            "metric_calls": 800,
            "reflection_minibatch_size": 12,
            "strategy": "pareto",
            "merge": False,
            "reflection_rows": len(balanced),
            "gepa_val_rows": len(val),
            "dev_rows_per_modality": 96,
            "source_sha256": {
                k: base.sha256(ROOT / "data/roars_v2" / (v + ".jsonl"))
                for k, v in TRAIN.items()
            },
            "seed_instruction": seed,
            "reflection_template": template,
        },
    )
    if (folder / "pool.json").exists():
        candidates = json.loads((folder / "pool.json").read_text())
    else:
        opt = dspy.GEPA(
            metric=base.gepa_metric,
            max_metric_calls=800,
            reflection_minibatch_size=12,
            reflection_lm=reflect,
            instruction_proposer=base.TemplateInstructionProposer(template),
            candidate_selection_strategy="pareto",
            use_merge=False,
            track_stats=True,
            seed=SEED,
            num_threads=THREADS,
            log_dir=str(folder / "search"),
        )
        result = opt.compile(
            base.RoarsJudge(seed),
            trainset=base.to_examples(balanced),
            valset=base.to_examples(val),
        ).detailed_results
        candidates = [
            {"index": i, "utility": u, "instruction": c.judge.signature.instructions}
            for i, (c, u) in enumerate(
                zip(result.candidates, result.val_aggregate_scores)
            )
        ]
        save(folder / "pool.json", candidates)
    shortlist = sorted(candidates, key=lambda c: -c["utility"])[:4]
    if candidates[0] not in shortlist:
        shortlist.append(candidates[0])
    ranked = []
    for c in shortlist:
        model = base.RoarsJudge(c["instruction"])
        labels = {k: scores(model, rows, task) for k, rows in dev.items()}
        ranked.append(dict(c, effort="none", labels=labels, **rank(labels, dev)))
    winner = max(ranked, key=lambda c: (c["macro"], c["minimum"]))
    low = MeteredLM("gpt-5.6-luna", "low", "low-dev:" + name, ledger, 9.5)
    labels = {
        k: scores(base.RoarsJudge(winner["instruction"]), rows, low)
        for k, rows in dev.items()
    }
    ranked.append(dict(winner, effort="low", labels=labels, **rank(labels, dev)))
    winner = max(ranked, key=lambda c: (c["macro"], c["minimum"]))
    save(folder / "ranking.json", ranked)
    (folder / "optimized_instruction.txt").write_text(winner["instruction"] + "\n")
    base.RoarsJudge(winner["instruction"]).save(folder / "optimized_program.json")
    save(folder / "selected.json", winner)
    print(name, winner["index"], winner["effort"], winner["macro"], flush=True)


def adjudicate(rows, voters, ledger, stage, cap):
    program = base.RoarsJudge((HERE / "seed.txt").read_text())
    lm = MeteredLM("gpt-5.6-sol", "low", stage, ledger, cap)
    predictions = {}
    counts = {}
    for key, records in rows.items():
        votes = list(zip(*(candidate[key] for candidate in voters)))
        indices = [i for i, labels in enumerate(votes) if len(set(labels)) > 1]
        labels = [v[0] for v in votes]
        for i, decision in zip(
            indices, scores(program, [records[i] for i in indices], lm)
        ):
            labels[i] = decision
        predictions[key] = labels
        counts[key] = len(indices)
    return predictions, counts


def lock(ledger):
    winners = {k: json.loads((OUT / k / "selected.json").read_text()) for k in TRAIN}
    dev = {k: sample_dev(data(v)) for k, v in TRAIN.items()}
    combined = {
        k: [int(median(v)) for v in zip(*(w["labels"][k] for w in winners.values()))]
        for k in dev
    }
    choices = {k: w["macro"] for k, w in winners.items()}
    choices["median"] = rank(combined, dev)["macro"]
    first = max(choices, key=choices.get)
    reference = rank(combined, dev) if first == "median" else winners[first]
    predicted, counts = adjudicate(
        dev, [w["labels"] for w in winners.values()], ledger, "adjudicate:dev", 10.8
    )
    trial = rank(predicted, dev)
    passed = trial["macro"] - reference["macro"] >= 0.003 and all(
        trial["by_modality"][k] - reference["by_modality"][k] >= -0.02 for k in dev
    )
    save(
        OUT / "adjudication_dev.json",
        {
            "labels": predicted,
            "disagreements": counts,
            "rank": trial,
            "compared_with": first,
            "required_macro_gain": 0.003,
            "max_modality_loss": 0.02,
            "passed": passed,
        },
    )
    choices["adjudicated"] = trial["macro"]
    save(
        OUT / "lock.json",
        {
            "selected": "adjudicated" if passed else first,
            "dev_macro_qwk": choices,
            "specs": {
                k: {
                    "effort": w["effort"],
                    "prompt_sha256": hashlib.sha256(
                        w["instruction"].encode()
                    ).hexdigest(),
                }
                for k, w in winners.items()
            },
        },
    )


def evaluate(ledger):
    locked = json.loads((OUT / "lock.json").read_text())
    rows = {k: data(v) for k, v in EVAL.items()}
    specs = []
    for name in TRAIN:
        c = json.loads((OUT / name / "selected.json").read_text())
        assert (
            hashlib.sha256(c["instruction"].encode()).hexdigest()
            == locked["specs"][name]["prompt_sha256"]
        )
        specs.append((name, c["instruction"], c["effort"], True))
    specs.append(("author", base.THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT, "none", False))
    for name in TRAIN:
        old = TRAIN[name] if name != "manual" else "train_manual"
        prompt = (
            (
                ROOT
                / "outputs/dspy_gepa"
                / (old + "_author_zero_shot_seed")
                / "optimized_instruction.txt"
            )
            .read_text()
            .rstrip("\n")
        )
        specs.append(("prior_" + name, prompt, "none", False))
    results = {}
    preds = {}
    for name, prompt, effort, guard in specs:
        target = OUT / ("eval_" + name + ".json")
        if target.exists():
            pred = json.loads(target.read_text())
        else:
            lm = MeteredLM("gpt-5.6-luna", effort, "eval:" + name, ledger, 18.5)
            program = base.RoarsJudge(prompt)
            pred = {k: scores(program, rs, lm, guard) for k, rs in rows.items()}
            save(target, pred)
        preds[name] = pred
        results[name] = {k: summary(rs, pred[k]) for k, rs in rows.items()}
        print(
            name, {k: round(v["qwk"], 4) for k, v in results[name].items()}, flush=True
        )
    combined = {
        k: [int(median(v)) for v in zip(*(preds[n][k] for n in TRAIN))] for k in rows
    }
    save(OUT / "eval_median.json", combined)
    results["median"] = {k: summary(rs, combined[k]) for k, rs in rows.items()}
    if locked["selected"] == "adjudicated":
        decisions, _ = adjudicate(
            rows, [preds[n] for n in TRAIN], ledger, "adjudicate:eval", 18.5
        )
        save(OUT / "eval_adjudicated.json", decisions)
        results["adjudicated"] = {
            k: summary(rs, decisions[k]) for k, rs in rows.items()
        }
    save(
        OUT / "results.json",
        {
            "locked_primary": locked["selected"],
            "datasets": {
                k: base.sha256(ROOT / "data/roars_v2" / (v + ".jsonl"))
                for k, v in EVAL.items()
            },
            "results": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "lock", "eval", "probe"])
    parser.add_argument("name", choices=list(TRAIN), nargs="?")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    base.load_env(ROOT / ".env")
    ledger = Ledger(OUT / "usage.sqlite")
    if args.stage == "train":
        train(args.name, ledger)
    elif args.stage == "lock":
        lock(ledger)
    elif args.stage == "eval":
        evaluate(ledger)
    else:
        for model, effort in [
            ("gpt-5.6-luna", "none"),
            ("gpt-5.6-luna", "low"),
            ("gpt-5.6-sol", "medium"),
        ]:
            lm = MeteredLM(model, effort, "probe", ledger, 0.25)
            with dspy.context(lm=lm):
                print(
                    model,
                    effort,
                    base.RoarsJudge()(
                        reading_item="Story: A bell rang.\nQuestion: What rang?\nStudent response: The bell."
                    ).label,
                )
