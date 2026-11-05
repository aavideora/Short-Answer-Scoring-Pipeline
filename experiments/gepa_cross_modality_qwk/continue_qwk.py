"""Continue each GEPA search with a kappa-targeted objective. Freeze on new training items."""

import argparse
import hashlib
import json
import random
from collections import Counter
from statistics import median

from run import (
    HERE,
    ROOT,
    OUT,
    EVAL,
    HOLD,
    TRAIN,
    THREADS,
    base,
    dspy,
    data,
    scores,
    summary,
    rank,
    sample_dev,
    adjudicate,
    save,
    Ledger,
    MeteredLM,
)

FOLDER = OUT / "qwk_pass"
TARGET = 0.84
SEED = 53
EFFORT = "low"


def read(path):
    return json.loads(path.read_text())


def qwk_metric(validation):
    # QWK >= target iff observed squared loss <= (1-target) * chance squared loss.
    # For fixed gold marginals, chance loss is additive over predicted scores.
    freq = Counter(r["target"] for r in validation)
    chance = [
        sum(n * (gold - p) ** 2 for gold, n in freq.items()) / len(validation)
        for p in range(3)
    ]

    def metric(example, pred, trace=None, pred_name=None, pred_trace=None):
        original = base.gepa_metric(example, pred, trace, pred_name, pred_trace)
        label = base.parse_label(getattr(pred, "label", None))
        score = 0.0
        if label is not None:
            loss = (int(example.target) - label) ** 2
            score = (4 + (1 - TARGET) * chance[label] - loss) / (4 + 4 * (1 - TARGET))
        return dspy.Prediction(score=score, feedback=original.feedback)

    return metric


def fresh_panel(sources):
    def key(r):
        return base.canonical_group_key(r["group_key"]), r["student"]

    # Exclude an item across every modality if any transcript of it was used for first-pass ranking.
    used = {key(r) for rows in sources.values() for r in sample_dev(rows)}
    indices = {
        s: {key(r): r for r in rows if key(r)[0] in HOLD} for s, rows in sources.items()
    }
    common = sorted(
        set.intersection(*(set(by_key) for by_key in indices.values())) - used
    )
    return {s: [by_key[k] for k in common] for s, by_key in indices.items()}


def train(name, ledger):
    destination = FOLDER / name
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "selected.json").exists():
        return
    source = {s: data(f) for s, f in TRAIN.items()}
    dev = {s: sample_dev(rows) for s, rows in source.items()}
    val = dev[name][::2]
    previous = read(OUT / name / "ranking.json")
    start = max((r for r in previous if r["index"] != 0), key=lambda r: r["macro"])
    remaining = [
        r for r in source[name] if base.canonical_group_key(r["group_key"]) not in HOLD
    ]
    random.Random(SEED).shuffle(remaining)
    lm = MeteredLM("gpt-5.6-luna", EFFORT, "qwk-train:" + name, ledger, 13.0)
    sol = MeteredLM("gpt-5.6-sol", "medium", "qwk-reflect:" + name, ledger, 13.0)
    dspy.configure(lm=lm)
    template = (HERE / "reflection.txt").read_text()
    save(
        destination / "config.json",
        {
            "source": name,
            "warm_start_first_pass_index": start["index"],
            "metric_target_qwk": TARGET,
            "validation_gold_counts": dict(Counter(r["target"] for r in val)),
            "seed": SEED,
            "max_metric_calls": 400,
            "reflection_minibatch_size": 8,
            "merge": False,
            "selection": "pareto",
            "task": "gpt-5.6-luna",
            "effort": EFFORT,
            "reflection_model": "gpt-5.6-sol",
            "reflection_effort": "medium",
            "workers": THREADS,
            "reflection_rows": len(remaining),
            "holdout": HOLD,
        },
    )
    if (destination / "pool.json").exists():
        candidates = read(destination / "pool.json")
    else:
        opt = dspy.GEPA(
            metric=qwk_metric(val),
            max_metric_calls=400,
            reflection_minibatch_size=8,
            reflection_lm=sol,
            instruction_proposer=base.TemplateInstructionProposer(template),
            candidate_selection_strategy="pareto",
            use_merge=False,
            track_stats=True,
            seed=SEED,
            num_threads=THREADS,
            log_dir=str(destination / "search"),
        )
        result = opt.compile(
            base.RoarsJudge(start["instruction"]),
            trainset=base.to_examples(remaining),
            valset=base.to_examples(val),
        ).detailed_results
        candidates = [
            {"index": i, "utility": u, "instruction": c.judge.signature.instructions}
            for i, (c, u) in enumerate(
                zip(result.candidates, result.val_aggregate_scores, strict=True)
            )
        ]
        save(destination / "pool.json", candidates)
    shortlist = sorted(candidates, key=lambda c: -c["utility"])[:3]
    if candidates[0] not in shortlist:
        shortlist.append(candidates[0])
    ranked = []
    for c in shortlist:
        labels = {
            s: scores(base.RoarsJudge(c["instruction"]), rows, lm)
            for s, rows in dev.items()
        }
        ranked.append(dict(c, effort=EFFORT, **rank(labels, dev)))
    winner = max(ranked, key=lambda r: (r["macro"], r["minimum"]))
    save(destination / "ranking.json", ranked)
    (destination / "optimized_instruction.txt").write_text(winner["instruction"] + "\n")
    base.RoarsJudge(winner["instruction"]).save(destination / "optimized_program.json")
    save(destination / "selected.json", winner)


def prompt_specs():
    return {
        "seed": ((HERE / "seed.txt").read_text(), "none"),
        **{
            s: (read(FOLDER / s / "selected.json")["instruction"], EFFORT)
            for s in TRAIN
        },
    }


def score_voters(rows, specs, ledger, stage, cap):
    votes = {}
    for name, (prompt, effort) in specs.items():
        lm = MeteredLM("gpt-5.6-luna", effort, stage + ":" + name, ledger, cap)
        votes[name] = {
            k: scores(base.RoarsJudge(prompt), rs, lm) for k, rs in rows.items()
        }
    votes["median"] = {
        k: [int(median(y)) for y in zip(*(votes[s][k] for s in TRAIN), strict=True)]
        for k in rows
    }
    return votes


def lock(ledger):
    rows = fresh_panel({s: data(f) for s, f in TRAIN.items()})
    specs = prompt_specs()
    votes = score_voters(rows, specs, ledger, "qwk-dev", 14)
    ranks = {n: rank(labels, rows) for n, labels in votes.items()}
    first = max(ranks, key=lambda n: ranks[n]["macro"])
    pred, counts = adjudicate(
        rows, [votes[n] for n in TRAIN], ledger, "qwk-dev:disagreements", 14
    )
    trial = rank(pred, rows)
    reference = ranks[first]
    passed = trial["macro"] - reference["macro"] >= 0.003 and all(
        trial["by_modality"][k] - reference["by_modality"][k] >= -0.02 for k in rows
    )
    ranks["adjudicated"] = trial
    save(
        FOLDER / "lock.json",
        {
            "selected": "adjudicated" if passed else first,
            "fresh_rows_per_source": len(rows["manual"]),
            "selected_before_disagreements": first,
            "ranks": ranks,
            "disagreements": counts,
            "gate_passed": passed,
            "metric_gate": {
                "minimum_macro_gain": 0.003,
                "maximum_per_modality_loss": 0.02,
            },
            "specs": {
                s: {
                    "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "effort": effort,
                }
                for s, (prompt, effort) in specs.items()
            },
        },
    )


def evaluate(ledger):
    lock_result = read(FOLDER / "lock.json")
    specs = prompt_specs()
    assert all(
        hashlib.sha256(prompt.encode()).hexdigest() == lock_result["specs"][s]["sha256"]
        for s, (prompt, effort) in specs.items()
    )
    rows = {s: data(f) for s, f in EVAL.items()}
    votes = score_voters(rows, specs, ledger, "qwk-eval", 18.5)
    if lock_result["gate_passed"]:
        votes["adjudicated"], counts = adjudicate(
            rows, [votes[n] for n in TRAIN], ledger, "qwk-eval:disagreements", 18.5
        )
        save(FOLDER / "disagreement_counts.json", counts)
    for n, labels in votes.items():
        save(FOLDER / ("eval_" + n + ".json"), labels)
    save(
        FOLDER / "results.json",
        {
            "primary": lock_result["selected"],
            "results": {
                n: {s: summary(rs, labels[s]) for s, rs in rows.items()}
                for n, labels in votes.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "lock", "eval"])
    parser.add_argument("name", nargs="?", choices=list(TRAIN))
    args = parser.parse_args()
    base.load_env(ROOT / ".env")
    ledger = Ledger(OUT / "usage.sqlite")
    if args.stage == "train":
        train(args.name, ledger)
    elif args.stage == "lock":
        lock(ledger)
    else:
        evaluate(ledger)
